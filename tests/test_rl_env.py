"""Tests for LOBTradingEnv, RewardEngine, and a random-policy rollout."""

from __future__ import annotations

import numpy as np
from gymnasium.utils.env_checker import check_env

from src.agents import Action, RLAgent
from src.agents.base import Observation
from src.rl import AgentSnapshot, LOBTradingEnv, RewardEngine
from src.rl.env import ACTIONS
from src.rl.reward import RewardConfig


class _MarketStub:
    volatility = 0.02
    mid_price = 100.0
    last_slippage = 0.0


def test_check_env_passes() -> None:
    env = LOBTradingEnv(max_episode_steps=32)
    check_env(env)


def test_random_policy_rollout_100_steps() -> None:
    env = LOBTradingEnv(max_episode_steps=128)
    obs, info = env.reset(seed=0)
    env.action_space.seed(0)
    assert obs.shape == env.observation_space.shape
    assert isinstance(info, dict)
    for _ in range(100):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        assert obs in env.observation_space
        assert isinstance(reward, float)
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)
        assert isinstance(info, dict)
        if terminated or truncated:
            obs, info = env.reset()


def test_action_space_matches_enum() -> None:
    env = LOBTradingEnv()
    assert env.action_space.n == 5
    assert [action.value for action in ACTIONS] == [
        "BUY",
        "SELL",
        "LIMIT_ORDER",
        "CANCEL",
        "HOLD",
    ]


def test_reward_engine_combines_weighted_terms() -> None:
    config = RewardConfig(
        PNL_WEIGHT=1.0,
        INVENTORY_RISK_WEIGHT=0.01,
        SLIPPAGE_WEIGHT=1.0,
        LIQUIDITY_CONTRIBUTION_WEIGHT=0.05,
    )
    engine = RewardEngine(config)
    before = AgentSnapshot(capital=100_000.0, inventory=0.0, mid_price=100.0)
    after = AgentSnapshot(
        capital=99_900.0,
        inventory=1.0,
        mid_price=100.0,
        last_slippage=0.1,
        maker_fill_qty=2.0,
    )
    reward = engine.compute(before, after, _MarketStub())
    pnl_delta = (99_900.0 + 1.0 * 100.0) - (100_000.0 + 0.0)
    inventory_penalty = (1.0**2) * (1.0 + 0.02)
    expected = (
        1.0 * pnl_delta
        - 0.01 * inventory_penalty
        - 1.0 * 0.1
        + 0.05 * 2.0
    )
    assert abs(reward - expected) < 1e-9
    assert engine.PNL_WEIGHT == 1.0
    assert engine.INVENTORY_RISK_WEIGHT == 0.01
    assert engine.SLIPPAGE_WEIGHT == 1.0
    assert engine.LIQUIDITY_CONTRIBUTION_WEIGHT == 0.05


def test_rl_agent_decide_calls_policy_predict() -> None:
    class _FakePPO:
        def __init__(self) -> None:
            self.seen: list[object] = []

        def predict(self, obs, deterministic=False):
            self.seen.append(obs)
            del deterministic
            return np.array(4), None

    policy = _FakePPO()
    agent = RLAgent("rl-000", policy=policy)
    obs = Observation(
        spread=0.2,
        depth={"bids": [(99.9, 10.0)], "asks": [(100.1, 8.0)]},
        volatility=0.01,
        order_imbalance=0.1,
        inventory=0.0,
        mid_price=100.0,
    )
    action = agent.decide(obs)
    assert action is Action.HOLD
    assert len(policy.seen) == 1
    assert agent.reward_score == 0.0
    assert agent.exploration_rate == 0.0
