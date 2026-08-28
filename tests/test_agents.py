"""Tests for rule-based trading agents against mock and edge market states."""

from dataclasses import dataclass, field

import pytest

from src.agents import (
    Action,
    InstitutionalTrader,
    LiquidityTrader,
    MarketMaker,
    MomentumTrader,
    NoiseTrader,
    TradingAgent,
)
from src.market import MarketEnvironment, Order, OrderType, Side


AGENT_TYPES = (
    MarketMaker,
    MomentumTrader,
    LiquidityTrader,
    NoiseTrader,
    InstitutionalTrader,
)

VALID_ACTIONS = set(Action)


@dataclass
class MockMarket:
    """Duck-typed stand-in for ``MarketEnvironment`` observation fields."""

    spread: float | None = 0.2
    market_depth: dict[str, list[tuple[float, float]]] = field(
        default_factory=lambda: {
            "bids": [(99.9, 10.0)],
            "asks": [(100.1, 8.0)],
        }
    )
    volatility: float = 0.01
    order_imbalance: float = 0.1
    mid_price: float | None = 100.0
    time_step: int = 1


def populated_market() -> MockMarket:
    return MockMarket()


def empty_book_market() -> MockMarket:
    return MockMarket(
        spread=None,
        market_depth={"bids": [], "asks": []},
        volatility=0.0,
        order_imbalance=0.0,
        mid_price=None,
    )


def make_agent(cls: type[TradingAgent], inventory: float = 0.0) -> TradingAgent:
    kwargs: dict = {"agent_id": cls.__name__.lower(), "inventory": inventory}
    if cls is NoiseTrader:
        kwargs["seed"] = 0
    return cls(**kwargs)


@pytest.mark.parametrize("cls", AGENT_TYPES)
def test_decide_returns_valid_action(cls: type[TradingAgent]) -> None:
    agent = make_agent(cls)
    obs = agent.observe(populated_market())
    action = agent.decide(obs)
    assert action in VALID_ACTIONS
    assert isinstance(action, Action)


@pytest.mark.parametrize("cls", AGENT_TYPES)
def test_decide_empty_book_does_not_crash(cls: type[TradingAgent]) -> None:
    agent = make_agent(cls)
    obs = agent.observe(empty_book_market())
    assert obs.spread is None
    assert obs.depth == {"bids": [], "asks": []}
    assert obs.volatility == 0.0
    assert obs.order_imbalance == 0.0
    assert obs.inventory == 0.0
    action = agent.decide(obs)
    assert action in VALID_ACTIONS


@pytest.mark.parametrize("cls", AGENT_TYPES)
def test_decide_zero_inventory_does_not_crash(cls: type[TradingAgent]) -> None:
    agent = make_agent(cls, inventory=0.0)
    obs = agent.observe(populated_market())
    assert obs.inventory == 0.0
    action = agent.decide(obs)
    assert action in VALID_ACTIONS


def test_trading_agent_is_abstract() -> None:
    with pytest.raises(TypeError):
        TradingAgent("abstract")  # type: ignore[abstract]


def test_observe_pulls_environment_fields_without_recomputing() -> None:
    environment = MarketEnvironment(depth_levels=2)
    environment.initialize(
        seed_orders=[
            Order(
                id="b1",
                agent_id="seed",
                side=Side.BUY,
                price=99,
                quantity=4,
                timestamp=0,
                type=OrderType.LIMIT,
            ),
            Order(
                id="a1",
                agent_id="seed",
                side=Side.SELL,
                price=101,
                quantity=6,
                timestamp=0,
                type=OrderType.LIMIT,
            ),
        ]
    )
    agent = MarketMaker("mm")
    obs = agent.observe(environment)
    assert obs.spread == environment.spread
    assert obs.depth == environment.market_depth
    assert obs.order_imbalance == environment.order_imbalance
    assert obs.mid_price == environment.mid_price
    assert obs.volatility == 0.0


def test_market_maker_quotes_when_mid_exists() -> None:
    agent = MarketMaker("mm")
    action = agent.decide(agent.observe(populated_market()))
    assert action is Action.LIMIT_ORDER


def test_market_maker_holds_on_empty_book() -> None:
    agent = MarketMaker("mm")
    action = agent.decide(agent.observe(empty_book_market()))
    assert action is Action.HOLD


def test_momentum_trader_buys_uptrend_and_sells_downtrend() -> None:
    buyer = MomentumTrader("mom-up", lookback=2)
    action = Action.HOLD
    for mid in (100.0, 101.0, 102.0):
        market = MockMarket(mid_price=mid)
        action = buyer.decide(buyer.observe(market))
    assert action is Action.BUY

    seller = MomentumTrader("mom-down", lookback=2)
    for mid in (102.0, 101.0, 100.0):
        action = seller.decide(seller.observe(MockMarket(mid_price=mid)))
    assert action is Action.SELL


def test_liquidity_trader_holds_when_spread_is_missing() -> None:
    agent = LiquidityTrader("liq", target_quantity=10, horizon=5)
    action = agent.decide(agent.observe(empty_book_market()))
    assert action is Action.HOLD


def test_liquidity_trader_buys_slice_when_spread_is_tight() -> None:
    agent = LiquidityTrader("liq", target_quantity=10, horizon=5, side=Side.BUY)
    action = agent.decide(agent.observe(populated_market()))
    assert action is Action.BUY


def test_institutional_parent_and_child_actions() -> None:
    aggressive = InstitutionalTrader("inst-mkt", period=1, n_children=1, side=Side.BUY)
    assert aggressive.decide(aggressive.observe(populated_market())) is Action.BUY

    sliced = InstitutionalTrader("inst-lim", period=1, n_children=3, side=Side.BUY)
    assert sliced.decide(sliced.observe(populated_market())) is Action.LIMIT_ORDER


def test_place_and_cancel_against_live_environment() -> None:
    environment = MarketEnvironment()
    environment.initialize(seed_orders=10, seed=1)
    agent = MarketMaker("mm")
    action = agent.decide(agent.observe(environment))
    assert action is Action.LIMIT_ORDER
    trades = agent.place_order(environment)
    assert isinstance(trades, list)
    agent.cancel_order(environment)


def test_market_maker_requotes_after_one_side_is_filled() -> None:
    environment = MarketEnvironment()
    environment.initialize(
        seed_orders=[
            Order(
                id="b1",
                agent_id="seed",
                side=Side.BUY,
                price=99.0,
                quantity=10.0,
                timestamp=0,
                type=OrderType.LIMIT,
            ),
            Order(
                id="a1",
                agent_id="seed",
                side=Side.SELL,
                price=101.0,
                quantity=1.0,
                timestamp=0,
                type=OrderType.LIMIT,
            ),
        ]
    )
    agent = MarketMaker("mm")
    agent.decide(agent.observe(environment))
    agent.place_order(environment)
    environment.process_order(
        Order(
            id="sweep",
            agent_id="taker",
            side=Side.BUY,
            price=None,
            quantity=100.0,
            timestamp=1,
            type=OrderType.MARKET,
        )
    )
    assert environment.book.best_ask() is None
    assert environment.spread is None
    action = agent.decide(agent.observe(environment))
    assert action is Action.LIMIT_ORDER
    agent.place_order(environment)
    assert environment.book.best_bid() is not None
    assert environment.book.best_ask() is not None
    assert environment.spread is not None
    assert environment.spread > 0


def test_place_and_cancel_tolerate_empty_environment() -> None:
    environment = MarketEnvironment()
    environment.initialize(seed_orders=0)
    for cls in AGENT_TYPES:
        agent = make_agent(cls)
        action = agent.decide(agent.observe(environment))
        assert action in VALID_ACTIONS
        assert isinstance(agent.place_order(environment), list)
        agent.cancel_order(environment)
