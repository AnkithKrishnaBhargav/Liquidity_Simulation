"""Price-time-priority limit order book."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import Deque, Iterator


class Side(str, Enum):
    """Order side."""

    BUY = "BUY"
    SELL = "SELL"


class OrderType(str, Enum):
    """Supported order types."""

    LIMIT = "LIMIT"
    MARKET = "MARKET"


@dataclass
class Order:
    """An order submitted to the market."""

    id: str
    agent_id: str
    side: Side
    price: float | None
    quantity: float
    timestamp: float
    type: OrderType

    def __post_init__(self) -> None:
        self.side = Side(self.side)
        self.type = OrderType(self.type)
        if self.quantity <= 0:
            raise ValueError("order quantity must be positive")
        if self.type is OrderType.LIMIT and self.price is None:
            raise ValueError("limit orders require a price")
        if self.type is OrderType.MARKET and self.price is not None:
            raise ValueError("market orders must have price=None")
        if self.price is not None:
            self.price = float(self.price)
            if self.price <= 0:
                raise ValueError("order price must be positive")
        self.quantity = float(self.quantity)


class OrderBook:
    """Bid and ask price levels with FIFO queues at each price."""

    def __init__(self) -> None:
        self.bids: dict[float, Deque[Order]] = {}
        self.asks: dict[float, Deque[Order]] = {}
        self._orders: dict[str, Order] = {}

    def add_order(self, order: Order) -> None:
        """Add a resting limit order while preserving time priority."""
        if order.type is not OrderType.LIMIT or order.price is None:
            raise ValueError("only limit orders can rest in the order book")
        if order.quantity <= 0:
            raise ValueError("order quantity must be positive")
        if order.id in self._orders:
            raise ValueError(f"duplicate order id: {order.id}")

        levels = self.bids if order.side is Side.BUY else self.asks
        queue = levels.setdefault(order.price, deque())

        # Usually timestamps arrive in order. Handle out-of-order insertion so
        # priority remains defined by timestamp (and insertion order on ties).
        if not queue or queue[-1].timestamp <= order.timestamp:
            queue.append(order)
        else:
            position = next(
                index
                for index, resting in enumerate(queue)
                if resting.timestamp > order.timestamp
            )
            queue.insert(position, order)
        self._orders[order.id] = order

    def cancel_order(self, order_id: str) -> bool:
        """Remove an order by id, returning whether it was present."""
        order = self._orders.pop(order_id, None)
        if order is None:
            return False

        levels = self.bids if order.side is Side.BUY else self.asks
        queue = levels[order.price]  # type: ignore[index]
        queue.remove(order)
        if not queue:
            del levels[order.price]  # type: ignore[index]
        return True

    def best_bid(self) -> Order | None:
        """Return the oldest order at the highest bid."""
        if not self.bids:
            return None
        return self.bids[max(self.bids)][0]

    def best_ask(self) -> Order | None:
        """Return the oldest order at the lowest ask."""
        if not self.asks:
            return None
        return self.asks[min(self.asks)][0]

    def is_two_sided(self) -> bool:
        """True when both the bid and ask sides have resting quantity."""
        return bool(self.bids) and bool(self.asks)

    def remove_filled(self, order: Order) -> None:
        """Remove a fully filled resting order."""
        if order.quantity > 0:
            raise ValueError("cannot remove an order with remaining quantity")
        self.cancel_order(order.id)

    def levels(self, side: Side, depth: int | None = None) -> list[tuple[float, float]]:
        """Return price and aggregate quantity for ordered price levels."""
        side = Side(side)
        levels = self.bids if side is Side.BUY else self.asks
        prices = sorted(levels, reverse=side is Side.BUY)
        if depth is not None:
            prices = prices[:depth]
        return [
            (price, sum(order.quantity for order in levels[price]))
            for price in prices
        ]

    def __len__(self) -> int:
        return len(self._orders)

    def __iter__(self) -> Iterator[Order]:
        return iter(self._orders.values())
