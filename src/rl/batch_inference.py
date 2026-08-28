"""Batched GPU inference for RLAgents that share a policy in one tick."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import torch

from src.agents.base import Action, Observation

from .env import ACTIONS, encode_observation


def select_device(requested: str | torch.device | None = None) -> torch.device:
    """CUDA when available (or requested); never fail solely because it is missing."""
    if requested is not None:
        device = torch.device(requested)
        if device.type == "cuda" and not torch.cuda.is_available():
            return torch.device("cpu")
        return device
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _unwrap_policy_network(policy: Any) -> Any:
    """Prefer the SB3 ``ActorCriticPolicy`` module hanging off a PPO object."""
    inner = getattr(policy, "policy", None)
    if inner is not None and (
        hasattr(inner, "_predict") or isinstance(inner, torch.nn.Module)
    ):
        return inner
    return policy


class GPUBatchEngine:
    """Stack same-tick observations, one forward pass, split actions per agent.

    Uses ``torch.cuda`` when available and otherwise CPU. Callers that want a
    specific device (e.g. the CPU-vs-GPU benchmark) pass ``device`` explicitly.
    """

    def __init__(
        self,
        policy: Any,
        *,
        device: str | torch.device | None = None,
        deterministic: bool = True,
    ) -> None:
        if policy is None:
            raise ValueError("GPUBatchEngine requires a shared policy network")
        self.policy = policy
        self.device = select_device(device)
        self.deterministic = bool(deterministic)
        self._net = _unwrap_policy_network(policy)
        self._move_network(self.device)

    def _move_network(self, device: torch.device) -> None:
        self.device = select_device(device)
        to = getattr(self._net, "to", None)
        if callable(to):
            self._net = to(self.device)

    def to(self, device: str | torch.device) -> GPUBatchEngine:
        """Move the shared policy network (used for CPU-vs-GPU comparisons)."""
        self._move_network(torch.device(device))
        return self

    def infer(self, observations: Sequence[Observation]) -> list[Action]:
        """Encode, stack, one forward pass, return one ``Action`` per observation."""
        if not observations:
            return []
        vectors = np.stack(
            [encode_observation(obs) for obs in observations],
            axis=0,
        )
        batch = torch.as_tensor(vectors, device=self.device)
        with torch.no_grad():
            indices = self._forward(batch)
        flat = np.asarray(indices, dtype=np.int64).reshape(-1)
        if flat.size != len(observations):
            raise RuntimeError(
                f"batched forward returned {flat.size} actions "
                f"for {len(observations)} observations"
            )
        n_actions = len(ACTIONS)
        return [ACTIONS[int(index) % n_actions] for index in flat]

    def _forward(self, batch: torch.Tensor) -> np.ndarray:
        """One batched forward through the policy network (not per-row predict)."""
        net = self._net
        set_mode = getattr(net, "set_training_mode", None)
        if callable(set_mode):
            set_mode(False)
        elif hasattr(net, "eval"):
            net.eval()

        predict_tensor = getattr(net, "_predict", None)
        if callable(predict_tensor):
            raw = predict_tensor(batch, deterministic=self.deterministic)
            return _to_action_indices(raw)

        if isinstance(net, torch.nn.Module):
            raw = net(batch)
            if isinstance(raw, tuple):
                raw = raw[0]
            return _to_action_indices(raw)

        # Last resort: a duck-typed ``predict`` that already accepts a batch.
        # Still one call for the whole stack — never a Python loop over agents.
        cpu_batch = batch.detach().cpu().numpy()
        raw, _ = net.predict(cpu_batch, deterministic=self.deterministic)
        return np.asarray(raw).reshape(-1)


def _to_action_indices(raw: Any) -> np.ndarray:
    if isinstance(raw, torch.Tensor):
        tensor = raw.detach()
        if tensor.ndim >= 2 and tensor.shape[-1] > 1:
            # Logits / distribution params → greedy class index.
            tensor = tensor.argmax(dim=-1)
        return tensor.reshape(-1).cpu().numpy()
    array = np.asarray(raw)
    if array.ndim >= 2 and array.shape[-1] > 1:
        array = array.argmax(axis=-1)
    return array.reshape(-1)
