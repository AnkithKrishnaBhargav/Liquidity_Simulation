"""RL-controlled trader wrapping a trained Stable-Baselines3 PPO policy."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from stable_baselines3 import PPO

from .base import Action, Observation, TradingAgent


class RLAgent(TradingAgent):
    """``TradingAgent`` whose ``decide`` is a trained PPO ``policy.predict``."""

    def __init__(
        self,
        agent_id: str,
        policy: str | Path | Any,
        capital: float = 100_000.0,
        inventory: float = 0.0,
        *,
        exploration_rate: float = 0.0,
        order_size: float = 1.0,
        limit_offset: float = 0.05,
        seed: int | None = None,
    ) -> None:
        super().__init__(agent_id, capital, inventory)
        if not 0.0 <= exploration_rate <= 1.0:
            raise ValueError("exploration_rate must be in [0, 1]")
        self.policy = _load_policy(policy)
        self.reward_score = 0.0
        self.exploration_rate = float(exploration_rate)
        self.order_size = float(order_size)
        self.limit_offset = float(limit_offset)
        self._initial_wealth = float(capital)
        self._rng = np.random.default_rng(seed)

    def observe(self, market_state: Any) -> Observation:
        self.sync_resting_fills(market_state)
        obs = super().observe(market_state)
        mid = 0.0 if obs.mid_price is None else float(obs.mid_price)
        self.reward_score = self.capital + self.inventory * mid - self._initial_wealth
        return obs

    def decide(self, obs: Observation) -> Action:
        from src.rl.env import ACTIONS, encode_observation

        vector = encode_observation(obs)
        if self.exploration_rate > 0.0 and float(self._rng.random()) < self.exploration_rate:
            index = int(self._rng.integers(0, len(ACTIONS)))
        else:
            raw, _ = self.policy.predict(vector, deterministic=True)
            index = int(np.asarray(raw).reshape(-1)[0])
        return self.apply_action(obs, ACTIONS[index])

    def apply_action(self, obs: Observation, action: Action) -> Action:
        """Commit a precomputed action (batched inference path) onto this agent."""
        from src.rl.env import intents_for_action

        intents = intents_for_action(
            action,
            obs,
            order_size=self.order_size,
            limit_offset=self.limit_offset,
        )
        return self._commit(action, intents)

    @staticmethod
    def load_policy(policy: str | Path | Any) -> Any:
        """Load a PPO checkpoint, auto-selecting cuda when available."""
        return _load_policy(policy)


def _load_policy(policy: str | Path | Any) -> Any:
    if isinstance(policy, (str, Path)):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        return PPO.load(str(policy), device=device)
    if policy is None:
        raise ValueError("RLAgent requires a trained PPO policy or checkpoint path")
    return policy
