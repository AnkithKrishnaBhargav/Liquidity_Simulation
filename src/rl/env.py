"""Gymnasium wrapper around ``MarketEnvironment`` for one RL-controlled slot."""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from src.agents.base import Action, Observation, OrderIntent, TradingAgent
from src.agents.strategies import LiquidityTrader, MarketMaker
from src.analytics import VolatilityAnalyzer
from src.market import MarketEnvironment, OrderType, Side

from .reward import AgentSnapshot, RewardConfig, RewardEngine

ACTIONS: tuple[Action, ...] = (
    Action.BUY,
    Action.SELL,
    Action.LIMIT_ORDER,
    Action.CANCEL,
    Action.HOLD,
)

OBS_LOW = np.array([0.0, 0.0, 0.0, -1.0, -1.0e9], dtype=np.float32)
OBS_HIGH = np.array([1.0e9, 1.0e9, 1.0e9, 1.0, 1.0e9], dtype=np.float32)


def encode_observation(obs: Observation) -> np.ndarray:
    """Pack ``[spread, depth, volatility, order_imbalance, inventory]``."""
    spread = 0.0 if obs.spread is None else float(obs.spread)
    depth = _depth_to_scalar(obs.depth)
    vector = np.array(
        [
            spread,
            depth,
            float(obs.volatility),
            float(obs.order_imbalance),
            float(obs.inventory),
        ],
        dtype=np.float32,
    )
    return np.clip(vector, OBS_LOW, OBS_HIGH)


def intents_for_action(
    action: Action,
    obs: Observation,
    *,
    order_size: float = 1.0,
    limit_offset: float = 0.05,
) -> list[OrderIntent]:
    """Map a discrete action onto Phase-1/2 ``OrderIntent``s."""
    size = float(order_size)
    if size <= 0:
        return []
    if action is Action.BUY:
        return [OrderIntent(Side.BUY, size, OrderType.MARKET)]
    if action is Action.SELL:
        return [OrderIntent(Side.SELL, size, OrderType.MARKET)]
    if action is Action.LIMIT_ORDER:
        if obs.mid_price is None or obs.mid_price <= 0:
            return []
        bid = max(float(obs.mid_price) - float(limit_offset), 1e-6)
        ask = float(obs.mid_price) + float(limit_offset)
        if ask <= bid:
            ask = bid + 1e-6
        return [
            OrderIntent(Side.BUY, size, OrderType.LIMIT, round(bid, 10)),
            OrderIntent(Side.SELL, size, OrderType.LIMIT, round(ask, 10)),
        ]
    return []


def _depth_to_scalar(depth: dict[str, list[tuple[float, float]]] | None) -> float:
    if not isinstance(depth, dict):
        return 0.0
    total = 0.0
    for side in ("bids", "asks"):
        for level in depth.get(side) or []:
            if len(level) >= 2:
                total += float(level[1])
    return total


class _SlotAgent(TradingAgent):
    """RL-controlled slot; ``decide`` is unused — the env commits actions."""

    def decide(self, obs: Observation) -> Action:
        del obs
        return self.last_action or Action.HOLD


class LOBTradingEnv(gym.Env[np.ndarray, int]):
    """Single-agent Gymnasium env wrapping ``MarketEnvironment``."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        config: RewardConfig | None = None,
        *,
        reward_engine: RewardEngine | None = None,
        max_episode_steps: int | None = None,
        seed_orders: int | None = None,
        order_size: float | None = None,
        limit_offset: float | None = None,
    ) -> None:
        super().__init__()
        self.rl_config = config if config is not None else RewardConfig.from_file()
        self.reward_engine = reward_engine or RewardEngine(self.rl_config)
        self.max_episode_steps = int(
            max_episode_steps
            if max_episode_steps is not None
            else self.rl_config.max_episode_steps
        )
        self.seed_orders = int(
            seed_orders if seed_orders is not None else self.rl_config.seed_orders
        )
        self.order_size = float(
            order_size if order_size is not None else self.rl_config.order_size
        )
        self.limit_offset = float(
            limit_offset if limit_offset is not None else self.rl_config.limit_offset
        )
        self.starting_capital = float(self.rl_config.starting_capital)

        self.observation_space = spaces.Box(
            low=OBS_LOW, high=OBS_HIGH, dtype=np.float32
        )
        self.action_space = spaces.Discrete(len(ACTIONS))

        self.market: MarketEnvironment | None = None
        self.agent: _SlotAgent | None = None
        self._background: list[TradingAgent] = []
        self._vol = VolatilityAnalyzer()
        self._mids: list[float] = []
        self._elapsed = 0

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        del options
        super().reset(seed=seed)
        market_seed = int(self.np_random.integers(0, 2**31 - 1))
        self.market = MarketEnvironment()
        self.market.initialize(seed_orders=self.seed_orders, seed=market_seed)
        self.agent = _SlotAgent("rl-slot", capital=self.starting_capital)
        self._background = _build_background(self.max_episode_steps)
        self._vol = VolatilityAnalyzer()
        self._mids = []
        self._elapsed = 0
        self._refresh_volatility()
        return self._obs_vector(), {"tick": self.market.time_step}

    def step(
        self, action: int
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if self.market is None or self.agent is None:
            raise RuntimeError("call reset() before step()")

        action_enum = ACTIONS[int(action)]
        before = self._snapshot()
        observation = self.agent.observe(self.market)
        intents = intents_for_action(
            action_enum,
            observation,
            order_size=self.order_size,
            limit_offset=self.limit_offset,
        )
        self.agent._commit(action_enum, intents)

        if action_enum is Action.CANCEL:
            self.agent.cancel_order(self.market)
            slippage = 0.0
        else:
            self.agent.place_order(self.market)
            slippage = float(self.market.last_slippage)

        for other in self._background:
            other_obs = other.observe(self.market)
            other_action = other.decide(other_obs)
            if other_action is Action.CANCEL:
                other.cancel_order(self.market)
            else:
                other.place_order(self.market)

        maker_qty = self.agent.sync_resting_fills(self.market)
        self.market.simulation_tick()
        self._refresh_volatility()
        self._elapsed += 1

        after = self._snapshot(last_slippage=slippage, maker_fill_qty=maker_qty)
        reward = float(self.reward_engine.compute(before, after, self.market))
        truncated = self._elapsed >= self.max_episode_steps
        terminated = self.agent.capital < 0.0
        info = {
            "tick": self.market.time_step,
            "action": action_enum.value,
            "inventory": float(self.agent.inventory),
            "capital": float(self.agent.capital),
            "maker_fill_qty": maker_qty,
            "slippage": slippage,
        }
        return self._obs_vector(), reward, bool(terminated), bool(truncated), info

    def _obs_vector(self) -> np.ndarray:
        assert self.market is not None and self.agent is not None
        obs = self.agent.observe(self.market)
        return encode_observation(obs)

    def _snapshot(
        self,
        *,
        last_slippage: float = 0.0,
        maker_fill_qty: float = 0.0,
    ) -> AgentSnapshot:
        assert self.market is not None and self.agent is not None
        return AgentSnapshot(
            capital=float(self.agent.capital),
            inventory=float(self.agent.inventory),
            mid_price=self.market.mid_price,
            last_slippage=float(last_slippage),
            maker_fill_qty=float(maker_fill_qty),
        )

    def _refresh_volatility(self) -> None:
        assert self.market is not None
        mid = self.market.mid_price
        if mid is not None:
            self._mids.append(float(mid))
        self.market.volatility = self._vol.calculate_volatility(self._mids)


def _build_background(horizon: int) -> list[TradingAgent]:
    """Deterministic counterpart flow so the seeded book does not go empty."""
    agents: list[TradingAgent] = [
        MarketMaker("bg-mm-0"),
        MarketMaker("bg-mm-1"),
        LiquidityTrader(
            "bg-liq-buy",
            side=Side.BUY,
            target_quantity=float(horizon),
            horizon=max(horizon, 1),
            max_spread=10.0,
        ),
        LiquidityTrader(
            "bg-liq-sell",
            side=Side.SELL,
            target_quantity=float(horizon),
            horizon=max(horizon, 1),
            max_spread=10.0,
        ),
    ]
    return agents
