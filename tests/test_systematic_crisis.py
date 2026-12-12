import os
import sys
import pytest
import numpy as np

# Ensure project root in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from python.scenarios.systematic_crisis_research import (
    SystematicCrisisResearcher, wilson_score_interval, bootstrap_confidence_interval,
    RegimeSummary
)

def test_wilson_score_interval():
    # Boundary test: 0 successes
    p, low, high = wilson_score_interval(0, 10)
    assert p == 0.0
    assert low == 0.0
    assert high > 0.0

    # Boundary test: all successes
    p, low, high = wilson_score_interval(10, 10)
    assert p == 1.0
    assert low < 1.0
    assert high == 1.0

    # Intermediate test
    p, low, high = wilson_score_interval(5, 10)
    assert p == 0.5
    assert 0.0 < low < 0.5
    assert 0.5 < high < 1.0

def test_bootstrap_confidence_interval():
    data = [10.0, 12.0, 11.0, 9.0, 10.5, 11.5]
    mean, ci_low, ci_high = bootstrap_confidence_interval(data, n_boot=500, confidence=0.95, seed=42)
    assert ci_low <= mean <= ci_high
    assert 9.0 <= ci_low <= 11.0
    assert 10.0 <= ci_high <= 13.0

def test_systematic_crisis_single_episode():
    researcher = SystematicCrisisResearcher(output_dir="research/results")
    telemetry, logs = researcher.run_single_episode(
        scenario="SELL_SHOCK",
        num_market_makers=3,
        num_noise=50,
        num_momentum=10,
        num_liquidity=10,
        num_institutional=1,
        market_duration=150,
        shock_tick=50,
        shock_intensity=1.5,
        seed=12345
    )

    assert telemetry.scenario == "SELL_SHOCK"
    assert telemetry.num_market_makers == 3
    assert telemetry.market_duration == 150
    assert telemetry.shock_tick == 50
    assert telemetry.peak_spread >= telemetry.baseline_spread
    assert telemetry.depth_depletion_pct >= 0.0
    assert len(logs) == 150

def test_critical_threshold_identification():
    researcher = SystematicCrisisResearcher(output_dir="research/results")
    dummy_summaries = [
        RegimeSummary(
            scenario="SELL_SHOCK",
            num_market_makers=1,
            shock_intensity=2.0,
            sample_size=5,
            collapse_prob=0.80,
            collapse_ci_lower=0.37,
            collapse_ci_upper=0.96,
            mean_peak_spread=50.0,
            mean_spread_expansion=5.0,
            mean_depth_depletion_pct=85.0,
            mean_max_drawdown_pct=8.5,
            price_recovery_rate=0.4,
            liquidity_recovery_rate=0.2,
            mean_price_rec_ticks=15.0,
            mean_liq_rec_ticks=45.0,
            mean_recovery_divergence_gap=30.0,
            gap_ci_lower=20.0,
            gap_ci_upper=40.0,
            mean_kyles_lambda=0.005,
            mean_amihud=0.00001
        ),
        RegimeSummary(
            scenario="SELL_SHOCK",
            num_market_makers=4,
            shock_intensity=2.0,
            sample_size=5,
            collapse_prob=0.05,
            collapse_ci_lower=0.01,
            collapse_ci_upper=0.24,
            mean_peak_spread=15.0,
            mean_spread_expansion=1.5,
            mean_depth_depletion_pct=25.0,
            mean_max_drawdown_pct=2.1,
            price_recovery_rate=1.0,
            liquidity_recovery_rate=1.0,
            mean_price_rec_ticks=5.0,
            mean_liq_rec_ticks=8.0,
            mean_recovery_divergence_gap=3.0,
            gap_ci_lower=1.0,
            gap_ci_upper=5.0,
            mean_kyles_lambda=0.001,
            mean_amihud=0.000002
        )
    ]
    thresholds = researcher.identify_critical_thresholds(dummy_summaries)
    assert "SELL_SHOCK_int_2.0" in thresholds
    assert thresholds["SELL_SHOCK_int_2.0"]["critical_mm_threshold"] == 4
    assert 1 in thresholds["SELL_SHOCK_int_2.0"]["sub_critical_mm"]
    assert 4 in thresholds["SELL_SHOCK_int_2.0"]["super_critical_mm"]
