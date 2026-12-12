"""
Full Detailed Scenario Execution Runner: test_1.0
Scalable Multi-Agent Limit Order Book & Liquidity Crisis Simulation

Executes:
1. Full 5-scenario market crisis battery (BASELINE, SELL_SHOCK, LIQUIDITY_FREEZE, VOLATILITY_SPIKE, MARKET_PANIC)
2. Market Maker resilience sweep across population densities (1, 2, 5, 10, 15, 20 MMs)
3. Full econometric analysis (VPIN, Tail Risk VaR/CVaR, Critical Slowing Down, Price Impact)
4. Full publication visualization suite (PNG & interactive HTML dashboards)
5. Comprehensive detailed reporting and artifact persistence under data/results/test_1.0/
"""

import os
import sys
import json
import time
import numpy as np
import pandas as pd

# Add project root to sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from python.scenarios import ScenarioRunner
from python.analytics import run_full_econometric_suite
from python.visualization import generate_all_reports_and_plots

def run_test_1_0():
    output_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "data", "results", "test_1.0"))
    os.makedirs(output_dir, exist_ok=True)

    model_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "data", "results", "research", "best_research_ppo.pt"))
    if not os.path.exists(model_path):
        model_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "data", "results", "ppo_market_maker.pt"))

    print("=" * 85)
    print("           SCALABLE LOB CRISIS SIMULATION: FULL DETAILED SCENARIO TEST_1.0")
    print("=" * 85)
    print(f"Target Directory:  {output_dir}")
    print(f"Agent Model:       {model_path}")
    print(f"Scenarios:         BASELINE, SELL_SHOCK, LIQUIDITY_FREEZE, VOLATILITY_SPIKE, MARKET_PANIC")
    print(f"Ticks per run:     100 ticks (Shock injected at tick 40)")
    print("=" * 85 + "\n")

    start_time = time.perf_counter()

    # 1. Initialize ScenarioRunner
    runner = ScenarioRunner(model_path=model_path, output_dir=output_dir)

    # 2. Run All 5 Scenarios in Detail
    print(">>> [Phase 1/4] Running 5 Full Crisis Scenarios...")
    batch_res = runner.run_all_scenarios(shock_intensity=2.5)

    with open(batch_res["json_path"]) as f:
        summaries = json.load(f)

    telemetry_df = pd.read_csv(batch_res["csv_path"])

    print("\nDetailed Scenario Outcomes:")
    print(f"{'Scenario':<26} {'Initial':<10} {'Final':<10} {'Min Price':<10} {'Max DD %':<10} {'Avg Spread':<12} {'Min Liq':<10} {'Crashes':<9} {'Trades':<8} {'Volume':<8}")
    print("-" * 115)
    for s in summaries:
        print(f"{s['scenario']:<26} "
              f"${s['initial_price']:<9.2f} "
              f"${s['final_price']:<9.2f} "
              f"${s['min_price']:<9.2f} "
              f"{s['max_drawdown_percent']:<9.2f}% "
              f"${s['avg_spread']:<11.2f} "
              f"{s['min_liquidity_index']:<10.3f} "
              f"{s['crash_ticks']:<9d} "
              f"{s.get('total_trades', 0):<8d} "
              f"{s.get('total_volume', 0):<8d}")

    # 3. Market Maker Resilience Sweep under Market Panic
    print("\n>>> [Phase 2/4] Running Market Maker Population Resilience Sweep...")
    mm_counts = [1, 2, 5, 10, 15, 20]
    sweep_results = runner.run_market_maker_resilience_sweep(mm_counts=mm_counts)

    print("\nMarket Maker Resilience Outcomes (MARKET_PANIC, Intensity 2.0x):")
    print(f"{'MM Count':<12} {'Max Drawdown %':<18} {'Min Liquidity':<16} {'Avg Spread ($)':<16} {'Crash Ticks':<12}")
    print("-" * 75)
    for sw in sweep_results:
        print(f"{sw['num_market_makers']:<12d} "
              f"{sw['max_drawdown_percent']:<18.2f}% "
              f"{sw['min_liquidity_index']:<16.3f} "
              f"${sw['avg_spread']:<15.2f} "
              f"{sw['crash_ticks']:<12d}")

    # 4. Advanced Econometric Analysis
    print("\n>>> [Phase 3/4] Computing Advanced Econometrics (VPIN, Tail Risk, CSD, Price Impact)...")
    econ_json_path = os.path.join(output_dir, "econometric_analysis.json")
    econ_results = run_full_econometric_suite(csv_path=batch_res["csv_path"], output_json=econ_json_path)

    print("\nEconometric Overview Across Scenarios:")
    print(f"{'Scenario':<26} {'Mean VPIN':<12} {'VaR 95%':<12} {'CVaR 95%':<12} {'Max AR(1)':<12} {'Bifurcation':<12}")
    print("-" * 88)
    for sc, metrics in econ_results.items():
        vpin = metrics["vpin"]["mean_vpin"]
        var95 = metrics["tail_risk"]["var_95"]
        cvar95 = metrics["tail_risk"]["cvar_95"]
        ar1 = metrics["critical_slowing_down"]["max_ar1"]
        bif = str(metrics["critical_slowing_down"]["bifurcation_risk"])
        print(f"{sc:<26} {vpin:<12.3f} {var95:<12.4f} {cvar95:<12.4f} {ar1:<12.3f} {bif:<12}")

    # 5. Visualizations & Publication Dashboards
    print("\n>>> [Phase 4/4] Generating Visual Reports and Interactive Dashboards...")
    report_artifacts = generate_all_reports_and_plots(data_dir=output_dir)

    print("\nGenerated Artifacts in data/results/test_1.0/:")
    for name, path in report_artifacts.items():
        print(f"  * {name}: {path}")

    total_elapsed = time.perf_counter() - start_time
    print("\n" + "=" * 85)
    print(f"TEST_1.0 COMPLETED IN {total_elapsed:.2f} SECONDS")
    print(f"All Telemetry, Econometrics, and Visual Dashboards persisted to: {output_dir}")
    print("=" * 85 + "\n")

    return {
        "output_dir": output_dir,
        "summaries": summaries,
        "sweep_results": sweep_results,
        "econ_results": econ_results,
        "report_artifacts": report_artifacts,
        "total_elapsed": total_elapsed
    }

if __name__ == "__main__":
    run_test_1_0()
