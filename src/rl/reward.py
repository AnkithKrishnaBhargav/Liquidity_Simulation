"""Reward for the single-agent LOB trading environment."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_CONFIG = _REPO_ROOT / "config" / "rl.json"


class RewardConfig(BaseModel):
    """Named reward weights and env knobs loaded from ``config/rl.json``."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    pnl_weight: float = Field(default=1.0, alias="PNL_WEIGHT")
    inventory_risk_weight: float = Field(default=0.01, alias="INVENTORY_RISK_WEIGHT")
    slippage_weight: float = Field(default=1.0, alias="SLIPPAGE_WEIGHT")
    liquidity_contribution_weight: float = Field(
        default=0.05, alias="LIQUIDITY_CONTRIBUTION_WEIGHT"
    )
    max_episode_steps: int = Field(default=256, gt=0)
    order_size: float = Field(default=1.0, gt=0.0)
    limit_offset: float = Field(default=0.05, gt=0.0)
    seed_orders: int = Field(default=20, ge=0)
    starting_capital: float = Field(default=100_000.0, gt=0.0)

    @classmethod
    def from_file(cls, path: str | Path | None = None) -> RewardConfig:
        file_path = Path(path) if path is not None else _DEFAULT_CONFIG
        if not file_path.is_file():
            return cls()
        data = json.loads(file_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"reward config must be a mapping: {file_path}")
        return cls.model_validate(data)


@dataclass(frozen=True)
class AgentSnapshot:
    """Agent fields the reward needs before/after a tick."""

    capital: float
    inventory: float
    mid_price: float | None = None
    last_slippage: float = 0.0
    maker_fill_qty: float = 0.0


class RewardEngine:
    """Scalar reward: P&L delta, inventory risk, slippage, liquidity provision."""

    def __init__(self, config: RewardConfig | None = None) -> None:
        self.config = config if config is not None else RewardConfig.from_file()
        self.PNL_WEIGHT = float(self.config.pnl_weight)
        self.INVENTORY_RISK_WEIGHT = float(self.config.inventory_risk_weight)
        self.SLIPPAGE_WEIGHT = float(self.config.slippage_weight)
        self.LIQUIDITY_CONTRIBUTION_WEIGHT = float(
            self.config.liquidity_contribution_weight
        )

    def compute(
        self,
        agent_state_before: Any,
        after: Any,
        market_state: Any,
    ) -> float:
        """Combine the four terms using the named config weights."""
        pnl_delta = _marked_pnl(after, market_state) - _marked_pnl(
            agent_state_before, market_state
        )
        inventory = float(getattr(after, "inventory", 0.0) or 0.0)
        volatility = float(getattr(market_state, "volatility", 0.0) or 0.0)
        inventory_penalty = (inventory**2) * (1.0 + max(volatility, 0.0))
        slippage = float(
            getattr(after, "last_slippage", None)
            or getattr(market_state, "last_slippage", 0.0)
            or 0.0
        )
        maker_qty = float(getattr(after, "maker_fill_qty", 0.0) or 0.0)
        return (
            self.PNL_WEIGHT * pnl_delta
            - self.INVENTORY_RISK_WEIGHT * inventory_penalty
            - self.SLIPPAGE_WEIGHT * slippage
            + self.LIQUIDITY_CONTRIBUTION_WEIGHT * maker_qty
        )


def _marked_pnl(state: Any, market_state: Any) -> float:
    capital = float(getattr(state, "capital", 0.0) or 0.0)
    inventory = float(getattr(state, "inventory", 0.0) or 0.0)
    mid = getattr(state, "mid_price", None)
    if mid is None:
        mid = getattr(market_state, "mid_price", None)
    mark = 0.0 if mid is None else float(mid)
    return capital + inventory * mark
