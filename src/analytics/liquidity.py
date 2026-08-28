"""Liquidity index from book price impact, plus spread measurement."""

from __future__ import annotations

from typing import Any

import numpy as np

from src.market import Side

_EPS = 1e-12


class LiquidityEngine:
    """Estimate liquidity as the inverse of price impact per unit volume."""

    def __init__(self, unit_volume: float = 1.0) -> None:
        if unit_volume <= 0:
            raise ValueError("unit_volume must be positive")
        self.unit_volume = float(unit_volume)
        self.last_liquidity = 0.0
        self.last_spread: float | None = None

    def calculate_liquidity(self, market_state: Any) -> float:
        """Return ``1 / mean(Kyle lambda)`` from walking both sides of the book.

        Kyle's lambda is ``(VWAP - mid) / filled_volume`` for a buy and
        ``(mid - VWAP) / filled_volume`` for a sell of ``unit_volume``.

        A one-sided or empty book (no bid or no ask) has no two-sided
        liquidity and returns ``0.0``. That is required: when the book is
        one-sided the environment sets ``mid`` to the remaining quote, so a
        walk of that side has ~zero impact and ``1 / max(impact, 1e-12)``
        would otherwise explode to ``1e12`` and poison every downstream mean.
        """
        bids, asks = _depth_levels(market_state)
        if not bids or not asks:
            index = 0.0
        else:
            mid = _mid_price(market_state)
            impacts: list[float] = []
            if mid is not None:
                buy_vwap, buy_filled = _walk_vwap(asks, self.unit_volume)
                if buy_filled > 0:
                    impacts.append(max(0.0, (buy_vwap - mid) / buy_filled))
                sell_vwap, sell_filled = _walk_vwap(bids, self.unit_volume)
                if sell_filled > 0:
                    impacts.append(max(0.0, (mid - sell_vwap) / sell_filled))
            if not impacts:
                index = 0.0
            else:
                mean_impact = float(np.mean(impacts))
                index = 1.0 / max(mean_impact, _EPS)

        self.last_liquidity = index
        self.last_spread = self.measure_spread(market_state)
        return index

    def measure_spread(self, market_state: Any | None = None) -> float | None:
        """Bid-ask spread from ``market_state``, or the last measured spread."""
        if market_state is None:
            return self.last_spread

        spread = _get(market_state, "spread")
        if spread is None:
            spread = _get(market_state, "bid_ask_spread")
        if spread is not None:
            return float(spread)

        bids, asks = _depth_levels(market_state)
        if bids and asks:
            return float(asks[0][0] - bids[0][0])
        return None


def _get(state: Any, name: str, default: Any = None) -> Any:
    if isinstance(state, dict):
        return state.get(name, default)
    return getattr(state, name, default)


def _mid_price(market_state: Any) -> float | None:
    mid = _get(market_state, "mid_price")
    if mid is not None:
        return float(mid)
    bids, asks = _depth_levels(market_state)
    if bids and asks:
        return (float(bids[0][0]) + float(asks[0][0])) / 2.0
    return None


def _depth_levels(
    market_state: Any,
) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    book = _get(market_state, "book")
    if book is not None and hasattr(book, "levels"):
        return list(book.levels(Side.BUY)), list(book.levels(Side.SELL))

    depth = _get(market_state, "market_depth")
    if depth is None:
        depth = _get(market_state, "depth")
    if not isinstance(depth, dict):
        return [], []
    return list(depth.get("bids") or []), list(depth.get("asks") or [])


def _walk_vwap(
    levels: list[tuple[float, float]],
    volume: float,
) -> tuple[float, float]:
    remaining = float(volume)
    notional = 0.0
    filled = 0.0
    for price, quantity in levels:
        if quantity <= 0 or remaining <= 0:
            continue
        take = min(remaining, float(quantity))
        notional += take * float(price)
        filled += take
        remaining -= take
        if remaining <= _EPS:
            break
    if filled <= 0:
        return 0.0, 0.0
    return notional / filled, filled
