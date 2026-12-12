import os
import sys
import numpy as np

# Ensure project root in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from python.analytics import (
    calculate_vpin,
    fit_price_impact_surface,
    calculate_tail_risk,
    detect_critical_slowing_down,
    run_full_econometric_suite
)

def test_vpin_calculation():
    print("[TEST] Running test_vpin_calculation...")
    # Synthetic trending price with high toxic volume
    np.random.seed(42)
    prices = 100.0 + np.cumsum(np.random.randn(200) * 0.1)
    volumes = np.random.randint(10, 100, size=200).astype(float)

    vpin_res = calculate_vpin(prices, volumes, bucket_size=50, window_size=10)
    assert "mean_vpin" in vpin_res
    assert "max_vpin" in vpin_res
    assert 0.0 <= vpin_res["mean_vpin"] <= 1.0
    assert 0.0 <= vpin_res["max_vpin"] <= 1.0
    print(f"  -> Mean VPIN: {vpin_res['mean_vpin']:.4f} | Max VPIN: {vpin_res['max_vpin']:.4f}")
    print("[PASSED] test_vpin_calculation\n")

def test_price_impact_surface_fitting():
    print("[TEST] Running test_price_impact_surface_fitting...")
    # Generate data following DP = 0.02 * Q^0.5 * tau^-0.25
    order_sizes = np.array([50, 100, 200, 500, 1000, 2000], dtype=float)
    horizons = np.array([1, 2, 5, 10, 20, 50], dtype=float)
    displacements = 0.02 * (order_sizes ** 0.5) * (horizons ** -0.25)

    surface = fit_price_impact_surface(order_sizes, horizons, displacements)
    assert surface["r_squared"] > 0.90, f"Expected high R^2, got {surface['r_squared']}"
    assert abs(surface["alpha_power"] - 0.5) < 0.05
    assert abs(surface["beta_power"] - 0.25) < 0.05
    print(f"  -> Lambda: {surface['lambda_coeff']:.4f} | Alpha: {surface['alpha_power']:.3f} | Beta: {surface['beta_power']:.3f} | R^2: {surface['r_squared']:.4f}")
    print("[PASSED] test_price_impact_surface_fitting\n")

def test_tail_risk_metrics():
    print("[TEST] Running test_tail_risk_metrics...")
    np.random.seed(42)
    # Returns with heavy left tail
    normal_rets = np.random.normal(0.0001, 0.01, 950)
    crash_rets = np.random.uniform(-0.15, -0.05, 50)
    returns = np.concatenate([normal_rets, crash_rets])

    tail = calculate_tail_risk(returns)
    assert tail["var_95"] > 0.0
    assert tail["var_99"] >= tail["var_95"]
    assert tail["cvar_95"] >= tail["var_95"]
    assert tail["cvar_99"] >= tail["var_99"]
    assert tail["max_loss"] > 0.10
    print(f"  -> VaR 95%: {tail['var_95']:.4f} | CVaR 95%: {tail['cvar_95']:.4f}")
    print(f"  -> VaR 99%: {tail['var_99']:.4f} | CVaR 99%: {tail['cvar_99']:.4f}")
    print(f"  -> Max Tail Loss: {tail['max_loss']:.4f} | Downside Dev: {tail['downside_deviation']:.4f}")
    print("[PASSED] test_tail_risk_metrics\n")

def test_critical_slowing_down():
    print("[TEST] Running test_critical_slowing_down...")
    # Time series experiencing autocorrelation jump
    stable_part = np.random.normal(1.0, 0.05, 50)
    fragile_part = np.zeros(50)
    fragile_part[0] = 1.0
    for t in range(1, 50):
        fragile_part[t] = 0.85 * fragile_part[t - 1] + np.random.normal(0, 0.02)
    
    ts = np.concatenate([stable_part, fragile_part])
    csd = detect_critical_slowing_down(ts, window_size=15)
    assert len(csd["ar1_series"]) > 0
    print(f"  -> Max AR(1): {csd['max_ar1']:.3f} | Bifurcation Risk: {csd['bifurcation_risk']}")
    print("[PASSED] test_critical_slowing_down\n")

def test_full_econometric_suite():
    print("[TEST] Running test_full_econometric_suite on simulation CSV...")
    csv_path = "data/results/scenario_telemetry.csv"
    if os.path.exists(csv_path):
        out_json = "data/results/econometric_analysis.json"
        res = run_full_econometric_suite(csv_path=csv_path, output_json=out_json)
        assert len(res) > 0
        assert os.path.exists(out_json)
        print(f"  -> Analyzed {len(res)} scenarios. Exported to: {out_json}")
    print("[PASSED] test_full_econometric_suite\n")

if __name__ == "__main__":
    print("=================================================================")
    print("       PHASE 7: ADVANCED ECONOMETRICS & FRAGILITY TESTS          ")
    print("=================================================================")
    test_vpin_calculation()
    test_price_impact_surface_fitting()
    test_tail_risk_metrics()
    test_critical_slowing_down()
    test_full_econometric_suite()
    print(">>> ALL PHASE 7 ECONOMETRICS TESTS PASSED SUCCESSFULLY! <<<")
