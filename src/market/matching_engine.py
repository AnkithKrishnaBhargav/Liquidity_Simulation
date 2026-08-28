"""Order matching using price-time priority."""

from __future__ import annotations

from dataclasses import dataclass

from .order_book import Order, OrderBook, OrderType, Side


@dataclass(frozen=True)
class Trade:
    """A single execution between two orders."""

    price: float
    qty: float
    buy_id: str
    sell_id: str


class MatchingEngine:
    """Matches incoming orders against the opposite side of an order book."""

    def __init__(self) -> None:
        self.last_slippage = 0.0

    def match(self, order: Order, book: OrderBook) -> list[Trade]:
        """Execute as much of ``order`` as possible and mutate remaining sizes.

        For a market order, ``last_slippage`` is the adverse difference between
        its volume-weighted execution price and the best quote before matching.
        """
        trades: list[Trade] = []
        reference_order = book.best_ask() if order.side is Side.BUY else book.best_bid()
        reference_price = reference_order.price if reference_order else None

        while order.quantity > 0:
            resting = book.best_ask() if order.side is Side.BUY else book.best_bid()
            if resting is None or not self._prices_cross(order, resting):
                break

            executed = min(order.quantity, resting.quantity)
            execution_price = resting.price
            if execution_price is None:  # Resting market orders are forbidden.
                raise RuntimeError("resting order has no execution price")

            buy = order if order.side is Side.BUY else resting
            sell = order if order.side is Side.SELL else resting
            trades.append(
                Trade(
                    price=execution_price,
                    qty=executed,
                    buy_id=buy.id,
                    sell_id=sell.id,
                )
            )

            order.quantity -= executed
            resting.quantity -= executed
            if abs(order.quantity) < 1e-12:
                order.quantity = 0.0
            if abs(resting.quantity) < 1e-12:
                resting.quantity = 0.0
                book.remove_filled(resting)

        self.last_slippage = self._slippage(
            order.side, order.type, reference_price, trades
        )
        return trades

    @staticmethod
    def _prices_cross(incoming: Order, resting: Order) -> bool:
        if incoming.type is OrderType.MARKET:
            return True
        if incoming.price is None or resting.price is None:
            return False
        if incoming.side is Side.BUY:
            return incoming.price >= resting.price
        return incoming.price <= resting.price

    @staticmethod
    def _slippage(
        side: Side,
        order_type: OrderType,
        reference_price: float | None,
        trades: list[Trade],
    ) -> float:
        if (
            order_type is not OrderType.MARKET
            or reference_price is None
            or not trades
        ):
            return 0.0
        total_qty = sum(trade.qty for trade in trades)
        vwap = sum(trade.price * trade.qty for trade in trades) / total_qty
        if side is Side.BUY:
            return max(0.0, vwap - reference_price)
        return max(0.0, reference_price - vwap)
