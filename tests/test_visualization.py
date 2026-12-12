import os
import sys

# Ensure project root in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from python.visualization import generate_all_reports_and_plots

def test_plot_generation():
    print("=================================================================")
    print("           PHASE 6: VISUALIZATION PIPELINE TEST SUITE            ")
    print("=================================================================")

    data_dir = "data/results"
    assert os.path.exists(data_dir), "data/results directory must exist"

    print("[TEST] Running generate_all_reports_and_plots...")
    res = generate_all_reports_and_plots(data_dir=data_dir)

    expected_files = [
        "spread_expansion_time_series.png",
        "spread_expansion_time_series.html",
        "depth_decay_curves.png",
        "depth_decay_curves.html",
        "market_maker_resilience_curve.png",
        "market_maker_resilience_curve.html",
        "crisis_simulation_dashboard.png",
        "crisis_simulation_dashboard.html"
    ]

    for fname in expected_files:
        fpath = os.path.join(data_dir, fname)
        assert os.path.exists(fpath), f"Expected generated file missing: {fpath}"
        size = os.path.getsize(fpath)
        assert size > 0, f"Generated file is empty: {fpath}"
        print(f"  -> Generated: {fname} ({size:,} bytes)")

    print("[PASSED] test_plot_generation\n")
    print(">>> ALL PHASE 6 VISUALIZATION TESTS PASSED SUCCESSFULLY! <<<")

if __name__ == "__main__":
    test_plot_generation()
