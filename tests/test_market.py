"""Tests for order-book matching and derived market state."""

import pytest

from src.market import (
    MarketEnvironment,
    MatchingEngine,
    Order,
    OrderBook,
    OrderType,
    Side,
    Trade,
)


def limit(
    order_id: str,
    side: Side,
    price: float,
    quantity: float,
    timestamp: float = 0,
) -> Order:
    return Order(
        id=order_id,
        agent_id=f"agent-{order_id}",
        side=side,
        price=price,
        quantity=quantity,
        timestamp=timestamp,
        type=OrderType.LIMIT,
    )


def market(order_id: str, side: Side, quantity: float) -> Order:
    return Order(
        id=order_id,
        agent_id=f"agent-{order_id}",
        side=side,
        price=None,
        quantity=quantity,
        timestamp=10,
        type=OrderType.MARKET,
    )


def test_full_fill() -> None:
    book = OrderBook()
    book.add_order(limit("sell", Side.SELL, 100, 5))

    incoming = limit("buy", Side.BUY, 101, 5, timestamp=1)
    trades = MatchingEngine().match(incoming, book)

    assert trades == [Trade(price=100, qty=5, buy_id="buy", sell_id="sell")]
    assert incoming.quantity == 0
    assert book.best_ask() is None


def test_partial_fill_leaves_resting_quantity() -> None:
    book = OrderBook()
    resting = limit("sell", Side.SELL, 100, 8)
    book.add_order(resting)

    incoming = limit("buy", Side.BUY, 100, 3, timestamp=1)
    trades = MatchingEngine().match(incoming, book)

    assert [trade.qty for trade in trades] == [3]
    assert incoming.quantity == 0
    assert resting.quantity == 5
    assert book.best_ask() is resting


def test_price_time_priority() -> None:
    book = OrderBook()
    later_at_best = limit("later", Side.SELL, 99, 2, timestamp=2)
    earlier_at_best = limit("earlier", Side.SELL, 99, 2, timestamp=1)
    book.add_order(later_at_best)
    book.add_order(limit("worse", Side.SELL, 100, 2, timestamp=0))
    book.add_order(earlier_at_best)

    trades = MatchingEngine().match(market("buyer", Side.BUY, 5), book)

    assert [trade.sell_id for trade in trades] == ["earlier", "later", "worse"]
    assert [trade.price for trade in trades] == [99, 99, 100]
    assert [trade.qty for trade in trades] == [2, 2, 1]


def test_spread_depth_and_imbalance() -> None:
    environment = MarketEnvironment(depth_levels=2)
    environment.initialize(
        seed_orders=[
            limit("b1", Side.BUY, 99, 4),
            limit("b2", Side.BUY, 98, 2),
            limit("b3", Side.BUY, 97, 100),
            limit("a1", Side.SELL, 101, 3),
            limit("a2", Side.SELL, 102, 1),
            limit("a3", Side.SELL, 103, 100),
        ]
    )
    environment.simulation_tick()

    assert environment.mid_price == 100
    assert environment.spread == 2
    assert environment.market_depth == {
        "bids": [(99, 4), (98, 2)],
        "asks": [(101, 3), (102, 1)],
    }
    assert environment.order_imbalance == pytest.approx(0.2)
    assert environment.time_step == 1
    assert environment.is_two_sided is True
    assert environment.book.is_two_sided() is True


def test_one_sided_book_has_undefined_spread() -> None:
    environment = MarketEnvironment()
    environment.initialize(seed_orders=[limit("b1", Side.BUY, 99, 4)])
    assert environment.book.best_ask() is None
    assert environment.is_two_sided is False
    assert environment.spread is None
    assert environment.mid_price == 99


def test_market_order_walks_book_and_calculates_slippage() -> None:
    book = OrderBook()
    book.add_order(limit("ask-1", Side.SELL, 100, 2))
    book.add_order(limit("ask-2", Side.SELL, 102, 3))
    engine = MatchingEngine()

    trades = engine.match(market("buyer", Side.BUY, 5), book)

    assert [(trade.price, trade.qty) for trade in trades] == [(100, 2), (102, 3)]
    assert engine.last_slippage == pytest.approx(1.2)
    assert book.best_ask() is None
