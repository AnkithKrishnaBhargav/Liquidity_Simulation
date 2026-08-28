"""SimulationController: build the market, run the tick loop, log CSV."""

from __future__ import annotations

import csv
import json
import random
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd

from src.agents import (
    Action,
    InstitutionalTrader,
    LiquidityTrader,
    MarketMaker,
    MomentumTrader,
    NoiseTrader,
    RLAgent,
    TradingAgent,
)
from src.analytics import (
    FlashCrashDetector,
    LiquidityEngine,
    MetricsCalculator,
    VolatilityAnalyzer,
)
from src.market import MarketEnvironment, Side
from src.rl import GPUBatchEngine

from .config import SimulationConfig
from .scenario_manager import ScenarioManager

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_OUTPUT_ROOT = _REPO_ROOT / "data" / "runs"

TICK_COLUMNS = (
    "tick",
    "mid_price",
    "spread",
    "depth",
    "volume",
    "imbalance",
    "liquidity_index",
    "volatility",
    "crash_flag",
)

_VOL_WINDOW = 20

_AGENT_TYPES: dict[str, type[TradingAgent]] = {
    "market_maker": MarketMaker,
    "momentum": MomentumTrader,
    "liquidity": LiquidityTrader,
    "noise": NoiseTrader,
    "institutional": InstitutionalTrader,
}


class SimulationController:
    """Owns one run: population, tick loop, and buffered tick log."""

    def __init__(
        self,
        *,
        run_id: str | None = None,
        output_root: str | Path | None = None,
        scenario: str | None = None,
        scenario_manager: ScenarioManager | None = None,
        rl_agents: int = 0,
        policy: str | Path | object | None = None,
        batch_inference: bool = True,
        inference_device: str | None = None,
    ) -> None:
        self._requested_run_id = run_id
        self._output_root = Path(output_root) if output_root else _DEFAULT_OUTPUT_ROOT
        self._scenario_name = scenario
        self.scenario_manager = scenario_manager or ScenarioManager()
        self._rl_agents = int(rl_agents)
        self._rl_policy: str | Path | object | None
        if isinstance(policy, (str, Path)):
            self._rl_policy = Path(policy)
        else:
            self._rl_policy = policy
        self._batch_inference = bool(batch_inference)
        self._inference_device = inference_device
        self._batch_engines: dict[int, GPUBatchEngine] = {}
        self.config: SimulationConfig | None = None
        self.market: MarketEnvironment | None = None
        self.agents: list[TradingAgent] = []
        self.run_id: str | None = None
        self.run_dir: Path | None = None
        self.high_volatility = False
        self.liquidity_index = 0.0
        self.crash_flag = False
        self.last_metrics: dict[str, object] | None = None
        self.liquidity_engine = LiquidityEngine()
        self.volatility_analyzer = VolatilityAnalyzer(window=_VOL_WINDOW)
        self.crash_detector = FlashCrashDetector()
        self.metrics_calculator = MetricsCalculator()
        self._running = False
        self._tick_rows: list[dict[str, object]] = []
        self._mids: list[float] = []
        self._state_history: list[dict[str, object]] = []
        self._flushed = False

    def initialize_simulation(self, config: SimulationConfig) -> None:
        """Build a seeded ``MarketEnvironment`` and the agent population."""
        self.config = config
        random.seed(config.seed)
        np.random.seed(config.seed)

        self.run_id = self._requested_run_id or _make_run_id(config.seed)
        self.run_dir = self._output_root / self.run_id
        self.run_dir.mkdir(parents=True, exist_ok=True)

        self.market = MarketEnvironment()
        seed_orders = max(20, min(config.num_agents, 40))
        self.market.initialize(seed_orders=seed_orders, seed=config.seed)
        self.agents = _build_agents(config)
        if self._rl_agents:
            self.agents.extend(
                _build_rl_agents(self._rl_agents, self._rl_policy, config.seed)
            )
        self._tick_rows = []
        self._mids = []
        self._state_history = []
        self._flushed = False
        self._init_tick_csv()
        self._running = False
        self.high_volatility = False
        self.liquidity_index = 0.0
        self.crash_flag = False
        self.last_metrics = None
        self.crash_detector.reset()
        self._batch_engines = {}
        if self._scenario_name and self.scenario_manager.active is None:
            self.scenario_manager.load_scenario(self._scenario_name)
        if self.scenario_manager.shock is not None:
            self.scenario_manager.shock.bind_agents(self.agents)
        self.updateEnvironment()

    def start_simulation(self) -> Path:
        """Run the tick loop until duration elapses or ``stop_simulation``."""
        if self.market is None or self.config is None:
            raise RuntimeError("call initialize_simulation before start_simulation")

        self._running = True
        seed = self.config.seed
        for _ in range(self.config.market_duration):
            if not self._running:
                break
            self._run_tick(seed)

        self._running = False
        return self._flush_ticks()

    def stop_simulation(self) -> Path | None:
        """Request the loop to halt and flush any buffered tick rows."""
        self._running = False
        if self.run_dir is None:
            return None
        return self._flush_ticks()

    def updateEnvironment(self) -> None:
        """Per-tick bookkeeping: volatility, liquidity index, and crash flag."""
        if self.market is None or self.config is None:
            return

        mid = self.market.mid_price
        if mid is not None:
            self._mids.append(float(mid))

        measured = self.volatility_analyzer.calculate_volatility(
            self._mids, _VOL_WINDOW
        )
        boost = float(getattr(self.market, "volatility_boost", 0.0) or 0.0)
        volatility = measured + boost
        self.market.volatility = volatility
        self.high_volatility = volatility >= self.config.volatility_threshold
        self.liquidity_index = self.liquidity_engine.calculate_liquidity(self.market)
        snapshot: dict[str, object] = {
            "tick": self.market.time_step,
            "mid_price": None if mid is None else float(mid),
            "liquidity_index": self.liquidity_index,
            "volatility": volatility,
            "spread": self.market.spread,
        }
        self._state_history.append(snapshot)
        self.crash_flag = self.crash_detector.detect_crash(self._state_history)

    def _run_tick(self, seed: int) -> None:
        assert self.market is not None
        agents = list(self.agents)
        random.Random(seed + self.market.time_step).shuffle(agents)
        batched_ids = self._batch_shared_policy_rl(agents)
        makers = [agent for agent in agents if isinstance(agent, MarketMaker)]
        takers = [agent for agent in agents if not isinstance(agent, MarketMaker)]
        # Takers first so they hit the previous tick's quotes. Makers then
        # cancel/replace so the logged snapshot is two-sided unless a shock
        # (injected after quoting) or a liquidity freeze leaves a hole.
        # A mixed shuffle left MM quotes exposed to later market orders and
        # the book went one-sided at tick end (spread NaN, liquidity 1e12).
        for agent in takers:
            self._apply_agent_action(agent, batched_ids)
        for agent in agents:
            agent.sync_resting_fills(self.market)
        for agent in makers:
            self._apply_agent_action(agent, batched_ids)
        freeze = int(getattr(self.market, "liquidity_freeze_remaining", 0) or 0)
        if freeze <= 0 and not self.market.is_two_sided:
            for agent in makers:
                self._apply_agent_action(agent, batched_ids)
        self.scenario_manager.maybe_inject(self.market, self.agents)
        self.market.simulation_tick()
        remaining = int(getattr(self.market, "liquidity_freeze_remaining", 0) or 0)
        if remaining > 0:
            self.market.liquidity_freeze_remaining = remaining - 1
        self.updateEnvironment()
        self._log_state()

    def _apply_agent_action(
        self, agent: TradingAgent, batched_ids: set[int]
    ) -> None:
        if id(agent) in batched_ids:
            action = agent.last_action or Action.HOLD
        else:
            observation = agent.observe(self.market)
            action = agent.decide(observation)
        if action is Action.CANCEL:
            agent.cancel_order(self.market)
        else:
            agent.place_order(self.market)

    def _batch_shared_policy_rl(self, agents: list[TradingAgent]) -> set[int]:
        """One GPU/CPU forward pass per shared policy when that group has >1 agent."""
        if not self._batch_inference:
            return set()
        groups: dict[int, list[RLAgent]] = {}
        for agent in agents:
            if isinstance(agent, RLAgent):
                groups.setdefault(id(agent.policy), []).append(agent)
        batched_ids: set[int] = set()
        for group in groups.values():
            if len(group) <= 1:
                continue
            observations = [agent.observe(self.market) for agent in group]
            engine = self._engine_for(group[0].policy)
            actions = engine.infer(observations)
            for agent, observation, action in zip(
                group, observations, actions, strict=True
            ):
                if (
                    agent.exploration_rate > 0.0
                    and float(agent._rng.random()) < agent.exploration_rate
                ):
                    from src.rl.env import ACTIONS

                    action = ACTIONS[int(agent._rng.integers(0, len(ACTIONS)))]
                agent.apply_action(observation, action)
                batched_ids.add(id(agent))
        return batched_ids

    def _engine_for(self, policy: object) -> GPUBatchEngine:
        key = id(policy)
        engine = self._batch_engines.get(key)
        if engine is None:
            engine = GPUBatchEngine(policy, device=self._inference_device)
            self._batch_engines[key] = engine
        return engine

    def _init_tick_csv(self) -> None:
        """Create (or reset) ticks.csv with a header so live readers can poll it."""
        if self.run_dir is None:
            return
        path = self.run_dir / "ticks.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(TICK_COLUMNS))
            writer.writeheader()

    def _append_tick_csv(self, row: dict[str, object]) -> None:
        if self.run_dir is None:
            return
        path = self.run_dir / "ticks.csv"
        with path.open("a", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(TICK_COLUMNS))
            writer.writerow({key: row.get(key) for key in TICK_COLUMNS})
            handle.flush()

    def _log_state(self) -> None:
        assert self.market is not None
        row: dict[str, object] = {
            "tick": self.market.time_step,
            "mid_price": self.market.mid_price,
            "spread": self.market.spread,
            "depth": _serialize_depth(self.market.market_depth),
            "volume": self.market.market_volume,
            "imbalance": self.market.order_imbalance,
            "liquidity_index": self.liquidity_index,
            "volatility": self.market.volatility,
            "crash_flag": int(self.crash_flag),
        }
        self._tick_rows.append(row)
        self._append_tick_csv(row)

    def _flush_ticks(self) -> Path:
        if self.run_dir is None:
            raise RuntimeError("no run directory; call initialize_simulation first")
        path = self.run_dir / "ticks.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        frame = pd.DataFrame(self._tick_rows, columns=list(TICK_COLUMNS))
        frame.to_csv(path, index=False)
        self.last_metrics = self.metrics_calculator.compute_metrics(
            {"ticks": self._tick_rows, "agents": self.agents}
        )
        metrics_path = self.run_dir / "metrics.json"
        metrics_path.write_text(
            json.dumps(self.last_metrics, indent=2, default=str),
            encoding="utf-8",
        )
        self._flushed = True
        return path


def _build_agents(config: SimulationConfig) -> list[TradingAgent]:
    agents: list[TradingAgent] = []
    for kind, count in config.agent_mix.items():
        cls = _AGENT_TYPES[kind]
        for index in range(count):
            agent_id = f"{kind}-{index:03d}"
            agents.append(_make_agent(cls, kind, agent_id, index, config.seed))
    return agents


def _build_rl_agents(
    count: int,
    policy: str | Path | object | None,
    seed: int,
) -> list[TradingAgent]:
    if count < 0:
        raise ValueError("rl_agents cannot be negative")
    if count == 0:
        return []
    if policy is None:
        raise ValueError("--rl-agents requires --policy path/to/model.zip")
    model = RLAgent.load_policy(policy)
    return [
        RLAgent(f"rl-{index:03d}", policy=model, seed=seed + index + 1)
        for index in range(count)
    ]


def _make_agent(
    cls: type[TradingAgent],
    kind: str,
    agent_id: str,
    index: int,
    seed: int,
) -> TradingAgent:
    side = Side.BUY if index % 2 == 0 else Side.SELL
    if kind == "noise":
        return NoiseTrader(agent_id, seed=seed + index + 1)
    if kind == "liquidity":
        return LiquidityTrader(agent_id, side=side)
    if kind == "institutional":
        return InstitutionalTrader(agent_id, side=side)
    return cls(agent_id)


def _serialize_depth(depth: dict[str, list[tuple[float, float]]]) -> str:
    return json.dumps(
        {
            "bids": [list(level) for level in depth.get("bids", [])],
            "asks": [list(level) for level in depth.get("asks", [])],
        }
    )


def _make_run_id(seed: int) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    return f"{stamp}_{seed}_{uuid4().hex[:6]}"
