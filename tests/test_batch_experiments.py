import os
import sys
import json
import pandas as pd

# Ensure project root in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from python.scenarios import ScenarioRunner

def test_single_scenario_experiment():
    print("[TEST] Running test_single_scenario_experiment...")
    runner = ScenarioRunner(model_path="data/results/ppo_market_maker.pt", output_dir="data/results")

    res = runner.run_single_experiment(
        scenario_name="SELL_SHOCK",
        shock_tick=25,
        shock_intensity=1.5,
        market_duration=50
    )

    summary = res["summary"]
    history = res["history"]

    assert summary["scenario"] == "SELL_SHOCK"
    assert len(history) == 50
    assert summary["avg_spread"] > 0
    assert summary["min_liquidity_index"] >= 0.0

    print(f"  -> Scenario: {summary['scenario']} | Max Drawdown: {summary['max_drawdown_percent']:.2f}% "
          f"| Avg Spread: ${summary['avg_spread']:.3f} | Min LiqIdx: {summary['min_liquidity_index']:.3f}")
    print("[PASSED] test_single_scenario_experiment\n")

def test_batch_all_scenarios():
    print("[TEST] Running test_batch_all_scenarios across 5 scenarios...")
    runner = ScenarioRunner(model_path="data/results/ppo_market_maker.pt", output_dir="data/results")

    batch_res = runner.run_all_scenarios(shock_intensity=1.8)

    assert os.path.exists(batch_res["json_path"])
    assert os.path.exists(batch_res["csv_path"])

    with open(batch_res["json_path"]) as f:
        summaries = json.load(f)
    assert len(summaries) == 5

    df = pd.read_csv(batch_res["csv_path"])
    assert len(df) == 500 # 5 scenarios * 100 ticks
    assert "liquidity_index" in df.columns
    assert "spread" in df.columns
    assert "is_crash" in df.columns

    print(f"  -> Successfully generated {len(summaries)} scenario summaries.")
    print(f"  -> CSV Telemetry rows: {len(df)} entries.")
    print("[PASSED] test_batch_all_scenarios\n")

def test_market_maker_resilience_sweep():
    print("[TEST] Running test_market_maker_resilience_sweep...")
    runner = ScenarioRunner(model_path="data/results/ppo_market_maker.pt", output_dir="data/results")

    sweep = runner.run_market_maker_resilience_sweep(mm_counts=[2, 5, 10])
    assert len(sweep) == 3

    for item in sweep:
        print(f"  -> MM Count: {item['num_market_makers']:2d} | Avg Spread: ${item['avg_spread']:.3f} "
              f"| Min LiqIdx: {item['min_liquidity_index']:.3f} | Drawdown: {item['max_drawdown_percent']:.2f}%")

    assert os.path.exists("data/results/market_maker_resilience_sweep.json")
    print("[PASSED] test_market_maker_resilience_sweep\n")

if __name__ == "__main__":
    print("=================================================================")
    print("        PHASE 5: AUTOMATED BATCH SCENARIO & SWEEP TESTS          ")
    print("=================================================================\n")

    test_single_scenario_experiment()
    test_batch_all_scenarios()
    test_market_maker_resilience_sweep()

    print(">>> ALL PHASE 5 BATCH EXPERIMENT TESTS PASSED SUCCESSFULLY! <<<")
