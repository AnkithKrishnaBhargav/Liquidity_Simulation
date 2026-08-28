"""Abstract trading agent, action space, and market observation."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import Any

from src.market import Order, OrderType, Side, Trade


class Action(str, Enum):
    """Discrete actions an agent may take on a tick."""

    BUY = "BUY"
    SELL = "SELL"
    LIMIT_ORDER = "LIMIT_ORDER"
    CANCEL = "CANCEL"
    HOLD = "HOLD"


@dataclass(frozen=True)
class Observation:
    """Agent view of the market for one tick.

    Spread, depth, volatility, and imbalance are copied from market state.
    ``inventory`` is the agent's own position. ``mid_price`` is included
    because quoting and trend rules need the mid already computed by the
    environment — it is not recomputed here.
    """

    spread: float | None
    depth: dict[str, list[tuple[float, float]]]
    volatility: float
    order_imbalance: float
    inventory: float
    mid_price: float | None = None


@dataclass
class OrderIntent:
    """Concrete order implied by the last ``decide()`` call."""

    side: Side
    quantity: float
    order_type: OrderType
    price: float | None = None


class TradingAgent(ABC):
    """Base class for every simulated trader.

    Subclasses implement ``decide``. ``observe`` pulls derived fields from
    ``MarketEnvironment`` (or a duck-typed mock) rather than recalculating
    spread, depth, or imbalance. ``place_order`` / ``cancel_order`` submit
    the last intent to that same market object.
    """

    def __init__(
        self,
        agent_id: str,
        capital: float = 100_000.0,
        inventory: float = 0.0,
    ) -> None:
        if not agent_id:
            raise ValueError("agent_id must be non-empty")
        self.agent_id = agent_id
        self.capital = float(capital)
        self.inventory = float(inventory)
        self.last_action: Action | None = None
        self._market: Any | None = None
        self._intents: list[OrderIntent] = []
        self._live_order_ids: list[str] = []
        self._live_resting: dict[str, tuple[Side, float, float]] = {}
        self._seq = 0

    def observe(self, market_state: Any) -> Observation:
        """Copy spread, depth, volatility, imbalance, and own inventory."""
        self._market = market_state
        spread = getattr(market_state, "spread", None)
        if spread is None:
            spread = getattr(market_state, "bid_ask_spread", None)
        return Observation(
            spread=spread,
            depth=_pull_depth(market_state),
            volatility=_pull_float(market_state, "volatility"),
            order_imbalance=_pull_float(market_state, "order_imbalance"),
            inventory=self.inventory,
            mid_price=getattr(market_state, "mid_price", None),
        )

    @abstractmethod
    def decide(self, obs: Observation) -> Action:
        """Choose an action from ``obs``. Must tolerate empty-book fields."""

    def place_order(self, market: Any | None = None) -> list[Trade]:
        """Submit orders implied by the last ``decide()`` call.

        ``BUY`` / ``SELL`` become market orders. ``LIMIT_ORDER`` first
        cancels this agent's live quotes, then rests the new limit(s).
        ``HOLD`` and ``CANCEL`` submit nothing.
        """
        market = market if market is not None else self._market
        if (
            market is None
            or self.last_action in (Action.HOLD, Action.CANCEL, None)
            or not self._intents
        ):
            return []
        if not hasattr(market, "process_order"):
            return []

        if self.last_action is Action.LIMIT_ORDER:
            self.cancel_order(market)

        trades: list[Trade] = []
        timestamp = float(getattr(market, "time_step", 0) or 0)
        for intent in self._intents:
            if intent.quantity <= 0:
                continue
            order = Order(
                id=self._next_order_id(),
                agent_id=self.agent_id,
                side=intent.side,
                price=intent.price,
                quantity=intent.quantity,
                timestamp=timestamp,
                type=intent.order_type,
            )
            fills = market.process_order(order)
            trades.extend(fills)
            self._apply_fills(intent.side, fills)
            if intent.order_type is OrderType.LIMIT and order.quantity > 0:
                assert order.price is not None
                self._live_order_ids.append(order.id)
                self._live_resting[order.id] = (
                    intent.side,
                    float(order.price),
                    float(order.quantity),
                )
        return trades

    def cancel_order(
        self,
        market: Any | None = None,
        order_id: str | None = None,
    ) -> bool:
        """Cancel one live order, or every live order if ``order_id`` is omitted."""
        market = market if market is not None else self._market
        book = getattr(market, "book", None) if market is not None else None
        if book is None or not hasattr(book, "cancel_order"):
            return False

        if order_id is not None:
            cancelled = bool(book.cancel_order(order_id))
            if order_id in self._live_order_ids:
                self._live_order_ids.remove(order_id)
            self._live_resting.pop(order_id, None)
            return cancelled

        any_cancelled = False
        for live_id in list(self._live_order_ids):
            if book.cancel_order(live_id):
                any_cancelled = True
        self._live_order_ids.clear()
        self._live_resting.clear()
        return any_cancelled

    def sync_resting_fills(self, market: Any | None = None) -> float:
        """Credit inventory/capital when resting limits are filled by others.

        Returns the filled quantity (used as a liquidity-provision signal).
        """
        market = market if market is not None else self._market
        book = getattr(market, "book", None) if market is not None else None
        if book is None:
            return 0.0

        by_id = {order.id: order for order in book}
        filled = 0.0
        remaining: dict[str, tuple[Side, float, float]] = {}
        live_ids: list[str] = []
        for order_id, (side, price, qty_before) in list(self._live_resting.items()):
            current = by_id.get(order_id)
            if current is None:
                fill_qty = qty_before
            else:
                fill_qty = max(0.0, qty_before - current.quantity)
                remaining[order_id] = (side, price, float(current.quantity))
                live_ids.append(order_id)
            if fill_qty > 1e-12:
                self._apply_fills(
                    side,
                    [Trade(price=price, qty=fill_qty, buy_id=order_id, sell_id="resting")],
                )
                filled += fill_qty
        self._live_resting = remaining
        self._live_order_ids = live_ids
        return filled

    def _commit(
        self,
        action: Action,
        intents: list[OrderIntent] | None = None,
    ) -> Action:
        self.last_action = action
        self._intents = list(intents or [])
        return action

    def _next_order_id(self) -> str:
        order_id = f"{self.agent_id}-{self._seq}"
        self._seq += 1
        return order_id

    def _apply_fills(self, side: Side, trades: list[Trade]) -> None:
        for trade in trades:
            notional = trade.price * trade.qty
            if side is Side.BUY:
                self.inventory += trade.qty
                self.capital -= notional
            else:
                self.inventory -= trade.qty
                self.capital += notional


def _pull_depth(market_state: Any) -> dict[str, list[tuple[float, float]]]:
    raw = getattr(market_state, "market_depth", None)
    if raw is None:
        raw = getattr(market_state, "depth", None)
    if not isinstance(raw, dict):
        return {"bids": [], "asks": []}
    return {
        "bids": list(raw.get("bids") or []),
        "asks": list(raw.get("asks") or []),
    }


def _pull_float(market_state: Any, name: str, default: float = 0.0) -> float:
    value = getattr(market_state, name, default)
    if value is None:
        return default
    return float(value)
