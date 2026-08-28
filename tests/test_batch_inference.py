"""GPUBatchEngine and SimulationController batched RL inference."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from src.agents import Action, RLAgent
from src.agents.base import Observation
from src.rl import GPUBatchEngine, encode_observation
from src.rl.env import ACTIONS
from src.sim import SimulationConfig, SimulationController


def _obs(**overrides: object) -> Observation:
    payload: dict[str, object] = {
        "spread": 0.2,
        "depth": {"bids": [(99.9, 10.0)], "asks": [(100.1, 8.0)]},
        "volatility": 0.01,
        "order_imbalance": 0.1,
        "inventory": 0.0,
        "mid_price": 100.0,
    }
    payload.update(overrides)
    return Observation(**payload)  # type: ignore[arg-type]


class _CountingNet(torch.nn.Module):
    """Tiny policy: Linear(5, 5) logits, counts batched ``_predict`` calls."""

    def __init__(self) -> None:
        super().__init__()
        self.linear = torch.nn.Linear(5, len(ACTIONS))
        torch.nn.init.zeros_(self.linear.weight)
        torch.nn.init.zeros_(self.linear.bias)
        self.forward_calls = 0
        self.last_batch_size: int | None = None

    def _predict(self, observation: torch.Tensor, deterministic: bool = True) -> torch.Tensor:
        del deterministic
        self.forward_calls += 1
        self.last_batch_size = int(observation.shape[0])
        return self.linear(observation).argmax(dim=-1)

    def predict(self, obs, deterministic=False):
        del deterministic
        vector = np.asarray(obs, dtype=np.float32)
        if vector.ndim == 1:
            vector = vector[None, :]
        tensor = torch.as_tensor(vector)
        with torch.no_grad():
            raw = self._predict(tensor)
        return raw.cpu().numpy(), None


def _rl_only_config(ticks: int = 3, seed: int = 7) -> SimulationConfig:
    return SimulationConfig.model_validate(
        {
            "num_agents": 1,
            "agent_mix": {
                "market_maker": 1,
                "momentum": 0,
                "liquidity": 0,
                "noise": 0,
                "institutional": 0,
            },
            "market_duration": ticks,
            "volatility_threshold": 0.05,
            "seed": seed,
        }
    )


def test_engine_one_forward_for_many_observations() -> None:
    net = _CountingNet()
    engine = GPUBatchEngine(net)
    observations = [_obs(inventory=float(i)) for i in range(8)]
    actions = engine.infer(observations)
    assert net.forward_calls == 1
    assert net.last_batch_size == 8
    assert len(actions) == 8
    assert all(isinstance(action, Action) for action in actions)
    assert engine.device.type in {"cpu", "cuda"}


def test_engine_empty_observations() -> None:
    engine = GPUBatchEngine(_CountingNet())
    assert engine.infer([]) == []


def test_engine_matches_encode_stack_shape() -> None:
    net = _CountingNet()
    engine = GPUBatchEngine(net)
    observations = [_obs(), _obs(inventory=3.0)]
    stacked = np.stack([encode_observation(obs) for obs in observations])
    assert stacked.shape == (2, 5)
    actions = engine.infer(observations)
    assert len(actions) == 2


def test_select_device_never_raises_without_cuda() -> None:
    from src.rl import select_device

    device = select_device("cuda")
    if torch.cuda.is_available():
        assert device.type == "cuda"
    else:
        assert device.type == "cpu"


def test_controller_batches_when_multiple_rl_share_policy(tmp_path: Path) -> None:
    net = _CountingNet()
    ticks = 4
    controller = SimulationController(
        run_id="batch",
        output_root=tmp_path,
        rl_agents=5,
        policy=net,
        batch_inference=True,
    )
    controller.initialize_simulation(_rl_only_config(ticks=ticks))
    controller.start_simulation()
    assert net.forward_calls == ticks
    assert net.last_batch_size == 5
    rl_agents = [agent for agent in controller.agents if isinstance(agent, RLAgent)]
    assert len(rl_agents) == 5
    assert all(agent.policy is net for agent in rl_agents)


def test_controller_per_agent_path_when_batching_disabled(tmp_path: Path) -> None:
    net = _CountingNet()
    ticks = 3
    n_rl = 4
    controller = SimulationController(
        run_id="nbatch",
        output_root=tmp_path,
        rl_agents=n_rl,
        policy=net,
        batch_inference=False,
    )
    controller.initialize_simulation(_rl_only_config(ticks=ticks))
    controller.start_simulation()
    assert net.forward_calls == ticks * n_rl
    assert net.last_batch_size == 1


def test_single_rl_agent_does_not_use_batch_engine(tmp_path: Path) -> None:
    net = _CountingNet()
    ticks = 3
    controller = SimulationController(
        run_id="one",
        output_root=tmp_path,
        rl_agents=1,
        policy=net,
        batch_inference=True,
    )
    controller.initialize_simulation(_rl_only_config(ticks=ticks))
    controller.start_simulation()
    # One agent is below the >1 shared-policy threshold, so decide() → predict().
    assert net.forward_calls == ticks
    assert net.last_batch_size == 1
