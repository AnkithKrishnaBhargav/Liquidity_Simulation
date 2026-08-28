"""Cross-run analytics engine, HTML report, and generate_report CLI."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest

from src.analytics import AnalysisResult, AnalyticsEngine, ReportGenerator

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _depth(bids: list[list[float]], asks: list[list[float]]) -> str:
    return json.dumps({"bids": bids, "asks": asks})


def _ticks(
    *,
    run_id: str,
    n: int,
    crash_every: int | None = None,
    spread0: float = 0.2,
    spread_step: float = 0.0,
    scenario: str | None = None,
) -> pd.DataFrame:
    rows = []
    for i in range(n):
        tick = i + 1
        crash = 0
        if crash_every and tick % crash_every == 0:
            crash = 1
        bid_qty = 10.0 if not crash else 2.0
        ask_qty = 8.0 if not crash else 1.0
        rows.append(
            {
                "run_id": run_id,
                "tick": tick,
                "mid_price": 100.0 - 0.1 * i,
                "spread": spread0 + spread_step * i,
                "depth": _depth(
                    [[99.9, bid_qty], [99.8, bid_qty * 0.5], [99.7, bid_qty * 0.25]],
                    [[100.1, ask_qty], [100.2, ask_qty * 0.5], [100.3, ask_qty * 0.25]],
                ),
                "volume": float(tick),
                "imbalance": 0.0,
                "liquidity_index": 12.0 if not crash else 0.4,
                "volatility": 0.01 * tick,
                "crash_flag": crash,
            }
        )
        if scenario is not None:
            rows[-1]["scenario"] = scenario
    return pd.DataFrame(rows)


def test_collapse_probability_ticks_and_runs() -> None:
    run_a = _ticks(run_id="a", n=10, crash_every=2)  # 5/10
    run_b = _ticks(run_id="b", n=10, crash_every=None)  # 0/10
    engine = AnalyticsEngine()
    result = engine.perform_analysis([{"ticks": run_a, "run_id": "a"}, {"ticks": run_b, "run_id": "b"}])
    assert result.collapse_probability["crash_ticks"] == 5
    assert result.collapse_probability["n_ticks"] == 20
    assert result.collapse_probability["tick_fraction"] == pytest.approx(0.25)
    assert result.collapse_probability["runs_with_crash"] == 1
    assert result.collapse_probability["run_fraction"] == pytest.approx(0.5)
    assert result.collapse_probability["per_run"]["a"]["tick_fraction"] == pytest.approx(0.5)
    assert result.collapse_probability["per_run"]["b"]["crashed"] is False


def test_spread_widening_vs_baseline() -> None:
    # First 5 ticks at 0.2; later ticks climb to 0.8 (4×).
    ticks = _ticks(run_id="wide", n=10, spread0=0.2, spread_step=0.2 / 3)
    # Reconstruct a cleaner series: 0.2 for 5 ticks, then 0.8.
    ticks.loc[:4, "spread"] = 0.2
    ticks.loc[5:, "spread"] = 0.8
    engine = AnalyticsEngine(baseline_window=5)
    result = engine.perform_analysis(ticks)
    overall = result.spread_widening["overall"]
    assert overall["baseline_spread"] == pytest.approx(0.2)
    assert overall["max_spread"] == pytest.approx(0.8)
    assert overall["widening_ratio"] == pytest.approx(4.0)
    assert overall["widened_ticks"] == 5
    assert overall["widened_tick_fraction"] == pytest.approx(0.5)


def test_depth_decay_curve_and_crash_split() -> None:
    ticks = _ticks(run_id="d", n=4, crash_every=2)
    result = AnalyticsEngine().perform_analysis(ticks)
    depth = result.depth_decay
    assert depth["levels"] == [1, 2, 3]
    # Calm: bid 10+ask 8 = 18 at L1; crash: 2+1 = 3 at L1. Mean of 2+2 ticks.
    assert depth["mean_total_qty"][0] == pytest.approx((18.0 + 3.0) / 2)
    assert depth["mean_total_qty"][1] == pytest.approx(depth["mean_total_qty"][0] * 0.5)
    assert depth["calm_mean_total_qty"][0] == pytest.approx(18.0)
    assert depth["crash_mean_total_qty"][0] == pytest.approx(3.0)


def test_generate_insights_mentions_collapse_and_spread() -> None:
    ticks = _ticks(run_id="i", n=6, crash_every=3, spread0=0.1, spread_step=0.1)
    engine = AnalyticsEngine()
    analysis = engine.perform_analysis(ticks)
    insights = engine.generate_insights()
    assert insights == analysis.insights
    blob = " ".join(insights).lower()
    assert "collapse probability" in blob
    assert "spread widening" in blob
    assert "depth decay" in blob


def test_missing_crash_flag_is_zero_collapse() -> None:
    ticks = pd.DataFrame(
        {
            "tick": [1, 2],
            "mid_price": [100.0, 100.1],
            "spread": [0.2, 0.2],
        }
    )
    result = AnalyticsEngine().perform_analysis(ticks)
    assert result.collapse_probability["tick_fraction"] == 0.0
    assert result.collapse_probability["run_fraction"] == 0.0


def test_empty_ticks_do_not_raise() -> None:
    result = AnalyticsEngine().perform_analysis(pd.DataFrame())
    assert result.collapse_probability["n_ticks"] == 0
    assert result.depth_decay["levels"] == []
    assert isinstance(result, AnalysisResult)


def test_generate_report_writes_html_figures_and_exports(tmp_path: Path) -> None:
    run_dir = tmp_path / "run_html"
    run_dir.mkdir()
    ticks = _ticks(run_id="run_html", n=8, crash_every=4, scenario="sell_shock")
    ticks.to_csv(run_dir / "ticks.csv", index=False)
    analysis = AnalyticsEngine().perform_analysis(run_dir)
    report_path = ReportGenerator().generate_report(analysis, format="html")
    assert report_path == run_dir / "report.html"
    html = report_path.read_text(encoding="utf-8")
    assert "Collapse probability" in html
    assert "data:image/png;base64," in html
    assert "run_html" in html
    for name in (
        "price_liquidity_volatility.png",
        "spread_heatmap.png",
        "depth_decay.png",
    ):
        png = run_dir / "figures" / name
        assert png.is_file()
        assert png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert (run_dir / "analysis.json").is_file()
    assert (run_dir / "analysis.csv").is_file()
    assert (run_dir / "depth_decay.csv").is_file()
    payload = json.loads((run_dir / "analysis.json").read_text(encoding="utf-8"))
    assert "collapse_probability" in payload
    assert "insights" in payload
    summary = pd.read_csv(run_dir / "analysis.csv")
    assert "OVERALL" in set(summary["run_id"].astype(str))
    decay = pd.read_csv(run_dir / "depth_decay.csv")
    assert list(decay["level"]) == [1, 2, 3]


def test_export_results_json_and_csv_paths(tmp_path: Path) -> None:
    ticks = _ticks(run_id="x", n=4)
    analysis = AnalyticsEngine().perform_analysis(ticks)
    generator = ReportGenerator(output_dir=tmp_path / "out")
    generator.generate_report(analysis)
    json_path = tmp_path / "custom.json"
    csv_path = tmp_path / "custom.csv"
    assert generator.export_results(json_path) == [json_path]
    assert generator.export_results(csv_path) == [csv_path]
    assert json.loads(json_path.read_text(encoding="utf-8"))["n_ticks"] == 4
    exported = pd.read_csv(csv_path)
    assert not exported.empty


def test_perform_analysis_from_ticks_csv_path(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "ticks.csv"
    path.parent.mkdir()
    _ticks(run_id="file_run", n=3, crash_every=3).to_csv(path, index=False)
    result = AnalyticsEngine().perform_analysis(path)
    assert result.run_ids == ["file_run"]
    assert result.collapse_probability["crash_ticks"] == 1


def test_generate_report_cli(tmp_path: Path) -> None:
    run_dir = tmp_path / "cli_run"
    run_dir.mkdir()
    _ticks(run_id="cli_run", n=5, crash_every=5).to_csv(run_dir / "ticks.csv", index=False)
    spec = importlib.util.spec_from_file_location(
        "generate_report_cli",
        _REPO_ROOT / "scripts" / "generate_report.py",
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    code = module.main(
        ["--run-id", "cli_run", "--output-root", str(tmp_path)]
    )
    assert code == 0
    assert (run_dir / "report.html").is_file()
    assert (run_dir / "analysis.json").is_file()


def test_cli_missing_run_exits() -> None:
    spec = importlib.util.spec_from_file_location(
        "generate_report_cli_missing",
        _REPO_ROOT / "scripts" / "generate_report.py",
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    with pytest.raises(SystemExit):
        module.main(["--run-id", "does-not-exist", "--output-root", str(_REPO_ROOT / "data" / "runs")])
