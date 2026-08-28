"""Tests for liquidity, volatility, flash-crash detection, and run metrics."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.analytics import (
    FlashCrashDetector,
    LiquidityEngine,
    MetricsCalculator,
    VolatilityAnalyzer,
)
from src.market import MarketEnvironment, Order, OrderType, Side
from src.sim import SimulationConfig, SimulationController
from src.sim.controller import TICK_COLUMNS

# Crash pattern: 8% peak-to-trough drop within 5 ticks and collapsed liquidity.
_CRASH_PRICES = [100.0, 100.0, 99.5, 97.0, 94.0, 92.0]
_CRASH_LIQUIDITY = [12.0, 11.0, 0.8, 0.4, 0.2, 0.1]

# Stable tape: tiny noise, deep book.
_STABLE_PRICES = [100.0, 100.05, 99.97, 100.02, 100.01, 99.99, 100.03, 100.00]
_STABLE_LIQUIDITY = [15.0] * len(_STABLE_PRICES)


def _history(prices: list[float], liquidity: list[float]) -> list[dict[str, float]]:
    return [
        {"mid_price": price, "liquidity_index": liq}
        for price, liq in zip(prices, liquidity, strict=True)
    ]


def _limit(order_id: str, side: Side, price: float, quantity: float) -> Order:
    return Order(
        id=order_id,
        agent_id="seed",
        side=side,
        price=price,
        quantity=quantity,
        timestamp=0.0,
        type=OrderType.LIMIT,
    )


def test_detect_crash_fires_on_known_pattern() -> None:
    detector = FlashCrashDetector(
        price_drop_pct=0.05,
        lookback_ticks=5,
        liquidity_threshold=1.0,
    )
    history = _history(_CRASH_PRICES, _CRASH_LIQUIDITY)
    assert detector.detect_crash(history) is True
    assert detector.last_alert is not None
    assert detector.last_alert["event"] == "flash_crash"
    assert detector.last_alert["price_drop_pct"] > 0.05
    assert detector.last_alert["liquidity_index"] < 1.0


def test_detect_crash_stable_series_does_not_fire() -> None:
    detector = FlashCrashDetector(
        price_drop_pct=0.05,
        lookback_ticks=5,
        liquidity_threshold=1.0,
    )
    history = _history(_STABLE_PRICES, _STABLE_LIQUIDITY)
    assert detector.detect_crash(history) is False
    assert detector.last_alert is None
    assert detector.alerts == []


def test_detect_crash_requires_both_drop_and_thin_liquidity() -> None:
    detector = FlashCrashDetector(
        price_drop_pct=0.05,
        lookback_ticks=5,
        liquidity_threshold=1.0,
    )
    drop_but_deep = _history(_CRASH_PRICES, [20.0] * len(_CRASH_PRICES))
    thin_but_stable = _history(_STABLE_PRICES, [0.1] * len(_STABLE_PRICES))
    assert detector.detect_crash(drop_but_deep) is False
    assert detector.detect_crash(thin_but_stable) is False


def test_liquidity_index_is_inverse_price_impact() -> None:
    market = MarketEnvironment()
    market.initialize(
        seed_orders=[
            _limit("bid", Side.BUY, 99.0, 10.0),
            _limit("ask", Side.SELL, 101.0, 10.0),
        ]
    )
    engine = LiquidityEngine(unit_volume=1.0)
    index = engine.calculate_liquidity(market)
    # mid=100; buy VWAP=101; sell VWAP=99; lambda=1.0 on each side → index=1
    assert market.mid_price == 100.0
    assert engine.measure_spread(market) == 2.0
    assert index == pytest.approx(1.0)


def test_one_sided_book_liquidity_is_zero_not_sentinel() -> None:
    """Empty bid or ask is 'no liquidity', not 1/eps = 1e12.

    A one-sided book sets mid to the remaining quote, so walking that side
    has ~zero Kyle lambda. Using 1/max(lambda, 1e-12) produced 1e12 and
    corrupted every mean/aggregate downstream.
    """
    engine = LiquidityEngine(unit_volume=1.0)
    bids_only = MarketEnvironment()
    bids_only.initialize(seed_orders=[_limit("bid", Side.BUY, 99.0, 10.0)])
    asks_only = MarketEnvironment()
    asks_only.initialize(seed_orders=[_limit("ask", Side.SELL, 101.0, 10.0)])
    empty = MarketEnvironment()
    empty.initialize(seed_orders=0)

    for market in (bids_only, asks_only, empty):
        index = engine.calculate_liquidity(market)
        assert market.spread is None
        assert index == 0.0
        assert index != 1e12
        assert engine.last_liquidity == 0.0

    assert (
        engine.calculate_liquidity(
            {"mid_price": 99.0, "depth": {"bids": [(99.0, 10.0)], "asks": []}}
        )
        == 0.0
    )


def test_measure_spread_from_depth_dict() -> None:
    engine = LiquidityEngine()
    spread = engine.measure_spread(
        {"depth": {"bids": [(99.5, 1.0)], "asks": [(100.5, 1.0)]}}
    )
    assert spread == 1.0


def test_volatility_zero_on_flat_series() -> None:
    analyzer = VolatilityAnalyzer(window=10)
    assert analyzer.calculate_volatility([100.0] * 15, window=10) == 0.0


def test_volatility_matches_std_of_simple_returns() -> None:
    prices = [100.0, 101.0, 99.0, 102.0, 100.0]
    analyzer = VolatilityAnalyzer(window=5)
    got = analyzer.calculate_volatility(prices, window=5)
    arr = np.asarray(prices, dtype=float)
    returns = np.diff(arr) / arr[:-1]
    assert got == pytest.approx(float(np.std(returns, ddof=0)))


def test_analyze_trend_up_and_down() -> None:
    analyzer = VolatilityAnalyzer()
    up = analyzer.analyze_trend([100.0, 101.0, 102.0, 104.0])
    down = analyzer.analyze_trend([100.0, 99.0, 97.0, 95.0])
    assert up["direction"] == "up"
    assert up["total_return"] > 0
    assert down["direction"] == "down"
    assert down["total_return"] < 0


def test_compute_metrics_aggregates_pnl_and_risk() -> None:
    @dataclass
    class _Agent:
        agent_id: str
        capital: float
        inventory: float

    ticks = pd.DataFrame(
        {
            "mid_price": [100.0, 100.0, 90.0],
            "volatility": [0.01, 0.02, 0.04],
            "crash_flag": [0, 0, 1],
        }
    )
    agents = [
        _Agent("market_maker-000", capital=101_000.0, inventory=0.0),
        _Agent("market_maker-001", capital=99_000.0, inventory=0.0),
        _Agent("noise-000", capital=90_000.0, inventory=100.0),
    ]
    calc = MetricsCalculator(starting_wealth=100_000.0)
    metrics = calc.compute_metrics({"ticks": ticks, "agents": agents})
    assert metrics["pnl_by_agent_type"]["market_maker"] == 0.0
    # noise: 90_000 + 100*90 - 100_000 = -1_000
    assert metrics["pnl_by_agent_type"]["noise"] == -1_000.0
    assert metrics["crash_ticks"] == 1
    assert 0.0 <= metrics["risk_score"] <= 1.0
    assert metrics["risk"]["level"] in {"low", "medium", "high"}
    assert calc.evaluate_risk(metrics)["risk_score"] == metrics["risk_score"]


def test_controller_tick_csv_includes_analytics_columns(tmp_path: Path) -> None:
    config = SimulationConfig.model_validate(
        {
            "num_agents": 5,
            "agent_mix": {
                "market_maker": 1,
                "momentum": 1,
                "liquidity": 1,
                "noise": 1,
                "institutional": 1,
            },
            "market_duration": 6,
            "volatility_threshold": 0.05,
            "seed": 3,
        }
    )
    controller = SimulationController(run_id="analytics", output_root=tmp_path)
    controller.initialize_simulation(config)
    path = controller.start_simulation()
    frame = pd.read_csv(path)
    assert list(frame.columns) == list(TICK_COLUMNS)
    for column in ("liquidity_index", "volatility", "crash_flag"):
        assert column in frame.columns
    assert (frame["liquidity_index"] >= 0).all()
    assert (frame["volatility"] >= 0).all()
    assert set(frame["crash_flag"].unique()).issubset({0, 1})
    assert controller.last_metrics is not None
    assert "risk_score" in controller.last_metrics
    assert "pnl_by_agent_type" in controller.last_metrics
