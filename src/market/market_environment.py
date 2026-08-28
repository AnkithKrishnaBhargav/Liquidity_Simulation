"""Stateful market environment built around the order book."""

from __future__ import annotations

import random
from collections.abc import Iterable

from .matching_engine import MatchingEngine, Trade
from .order_book import Order, OrderBook, OrderType, Side


class MarketEnvironment:
    """Owns market state and processes orders one simulation tick at a time."""

    def __init__(self, depth_levels: int = 5, reference_price: float = 100.0) -> None:
        if depth_levels <= 0:
            raise ValueError("depth_levels must be positive")
        self.depth_levels = depth_levels
        self.reference_price = float(reference_price)
        self.book = OrderBook()
        self.matching_engine = MatchingEngine()
        self.time_step = 0
        self.mid_price = self.reference_price
        self.market_volume = 0.0
        self.bid_ask_spread: float | None = None
        self.market_depth: dict[str, list[tuple[float, float]]] = {
            "bids": [],
            "asks": [],
        }
        self.order_imbalance = 0.0
        self.last_slippage = 0.0
        self.volatility = 0.0
        self.volatility_boost = 0.0
        self.liquidity_freeze_remaining = 0
        self.sell_shock_remaining = 0
        self.sell_shock_spread_mult = 1.0
        self.sell_shock_pin_price: float | None = None
        self.sell_shock_ask_price: float | None = None

    def initialize(
        self,
        seed_orders: int | Iterable[Order] = 20,
        seed: int | None = None,
    ) -> None:
        """Reset and seed the book with supplied or synthetic limit orders."""
        self.book = OrderBook()
        self.matching_engine = MatchingEngine()
        self.time_step = 0
        self.market_volume = 0.0
        self.last_slippage = 0.0
        self.mid_price = self.reference_price
        self.volatility = 0.0
        self.volatility_boost = 0.0
        self.liquidity_freeze_remaining = 0
        self.sell_shock_remaining = 0
        self.sell_shock_spread_mult = 1.0
        self.sell_shock_pin_price = None
        self.sell_shock_ask_price = None

        if isinstance(seed_orders, int):
            if seed_orders < 0:
                raise ValueError("seed_orders cannot be negative")
            orders = self._synthetic_orders(seed_orders, seed)
        else:
            orders = list(seed_orders)

        for order in orders:
            self.book.add_order(order)
        self._recompute_state()

    def process_order(self, order: Order) -> list[Trade]:
        """Match an order and rest any unfilled limit quantity."""
        trades = self.matching_engine.match(order, self.book)
        self.market_volume += sum(trade.qty for trade in trades)
        self.last_slippage = self.matching_engine.last_slippage

        if order.quantity > 0 and order.type is OrderType.LIMIT:
            self.book.add_order(order)

        self._recompute_state()
        return trades

    def simulation_tick(self) -> None:
        """Advance simulation time and refresh all derived market state."""
        self.time_step += 1
        self._recompute_state()

    @property
    def spread(self) -> float | None:
        """Current bid-ask spread. ``None`` when the book is one-sided or empty."""
        return self.bid_ask_spread

    @property
    def is_two_sided(self) -> bool:
        """True when both bid and ask sides have resting quantity."""
        return self.book.is_two_sided()

    def _recompute_state(self) -> None:
        best_bid = self.book.best_bid()
        best_ask = self.book.best_ask()

        if best_bid is not None and best_ask is not None:
            assert best_bid.price is not None and best_ask.price is not None
            self.mid_price = (best_bid.price + best_ask.price) / 2.0
            self.bid_ask_spread = best_ask.price - best_bid.price
        elif best_bid is not None:
            assert best_bid.price is not None
            self.mid_price = best_bid.price
            self.bid_ask_spread = None
        elif best_ask is not None:
            assert best_ask.price is not None
            self.mid_price = best_ask.price
            self.bid_ask_spread = None
        else:
            self.bid_ask_spread = None

        bids = self.book.levels(Side.BUY, self.depth_levels)
        asks = self.book.levels(Side.SELL, self.depth_levels)
        self.market_depth = {"bids": bids, "asks": asks}

        bid_qty = sum(quantity for _, quantity in bids)
        ask_qty = sum(quantity for _, quantity in asks)
        total_qty = bid_qty + ask_qty
        self.order_imbalance = (
            (bid_qty - ask_qty) / total_qty if total_qty > 0 else 0.0
        )

    def _synthetic_orders(self, count: int, seed: int | None) -> list[Order]:
        rng = random.Random(seed)
        orders: list[Order] = []
        for index in range(count):
            side = Side.BUY if index % 2 == 0 else Side.SELL
            distance = rng.randint(1, max(2, self.depth_levels)) * 0.1
            price = (
                self.reference_price - distance
                if side is Side.BUY
                else self.reference_price + distance
            )
            orders.append(
                Order(
                    id=f"seed-{index}",
                    agent_id="seed",
                    side=side,
                    price=round(price, 10),
                    quantity=float(rng.randint(1, 10)),
                    timestamp=float(index),
                    type=OrderType.LIMIT,
                )
            )
        return orders
