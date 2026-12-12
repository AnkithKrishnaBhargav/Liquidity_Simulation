import os
import sys
import subprocess

# Ensure project root in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

def test_cli_subcommands():
    print("=================================================================")
    print("                PHASE 7: CLI INTERFACE TEST SUITE                ")
    print("=================================================================")

    python_exe = sys.executable

    # 1. Test CLI Help
    print("[TEST] Running cli.py --help...")
    res = subprocess.run([python_exe, "cli.py", "--help"], capture_output=True, text=True)
    assert res.returncode == 0
    assert "usage: lob_sim" in res.stdout
    print("  -> Help menu verified.")
    print("[PASSED] cli.py --help\n")

    # 2. Test scale-bench subcommand
    print("[TEST] Running cli.py scale-bench...")
    res = subprocess.run([
        python_exe, "cli.py", "scale-bench",
        "--batch-size", "5000",
        "--num-batches", "2",
        "--parallel-envs", "2",
        "--ticks", "5"
    ], capture_output=True, text=True)
    assert res.returncode == 0
    assert "Actions / Second:" in res.stdout
    assert "Decisions / Second:" in res.stdout
    print("  -> Scalability benchmark verified.")
    print("[PASSED] cli.py scale-bench\n")

    # 3. Test run subcommand
    print("[TEST] Running cli.py run...")
    res = subprocess.run([
        python_exe, "cli.py", "run",
        "--scenario", "BASELINE",
        "--duration", "15",
        "--shock-tick", "10"
    ], capture_output=True, text=True)
    assert res.returncode == 0
    assert "Final Price:" in res.stdout
    print("  -> Single run command verified.")
    print("[PASSED] cli.py run\n")

    # 4. Test analyze subcommand
    print("[TEST] Running cli.py analyze...")
    res = subprocess.run([
        python_exe, "cli.py", "analyze",
        "--telemetry-csv", "data/results/scenario_telemetry.csv",
        "--output-json", "data/results/test_cli_econometrics.json"
    ], capture_output=True, text=True)
    assert res.returncode == 0
    assert "SCENARIO ECONOMETRICS OVERVIEW:" in res.stdout
    assert os.path.exists("data/results/test_cli_econometrics.json")
    print("  -> Advanced econometrics analysis verified.")
    print("[PASSED] cli.py analyze\n")

    # 5. Test report subcommand
    print("[TEST] Running cli.py report...")
    res = subprocess.run([
        python_exe, "cli.py", "report",
        "--data-dir", "data/results"
    ], capture_output=True, text=True)
    assert res.returncode == 0
    assert "Artifacts Generated:" in res.stdout
    print("  -> Report and visualization generation verified.")
    print("[PASSED] cli.py report\n")

    print(">>> ALL PHASE 7 CLI TESTS PASSED SUCCESSFULLY! <<<")

if __name__ == "__main__":
    test_cli_subcommands()
