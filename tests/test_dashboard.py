"""Dashboard helpers: scenario/run listing, live CSV reads, background runner."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd
import pytest

from src.analytics import AnalyticsEngine
from src.dashboard.charts import live_figures, overlay_figure
from src.dashboard.io import (
    LIVE_SERIES,
    NONE_SCENARIO,
    list_policy_checkpoints,
    list_run_ids,
    list_scenarios,
    read_ticks,
)
from src.dashboard.runner import comparison_rows, comparison_table, start_run
from src.sim import SimulationConfig

REPO_ROOT = Path(__file__).resolve().parents[1]
SCENARIOS = REPO_ROOT / "config" / "scenarios"


def _tiny_config(**overrides: object) -> SimulationConfig:
    payload: dict[str, object] = {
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
        "seed": 7,
    }
    payload.update(overrides)
    return SimulationConfig.model_validate(payload)


def test_list_scenarios_includes_bundled_shocks() -> None:
    names = list_scenarios(SCENARIOS)
    assert "sell_shock" in names
    assert "liquidity_freeze" in names
    assert "volatility_spike" in names
    assert "market_panic" in names
    assert NONE_SCENARIO not in names


def test_list_policy_checkpoints_empty_dir(tmp_path: Path) -> None:
    assert list_policy_checkpoints(tmp_path) == []
    (tmp_path / "ppo_demo.zip").write_bytes(b"not-a-real-zip")
    found = list_policy_checkpoints(tmp_path)
    assert len(found) == 1
    assert found[0].endswith("ppo_demo.zip")


def test_list_run_ids_newest_first(tmp_path: Path) -> None:
    older = tmp_path / "old_run"
    newer = tmp_path / "new_run"
    older.mkdir()
    newer.mkdir()
    (older / "ticks.csv").write_text("tick\n1\n", encoding="utf-8")
    time.sleep(0.05)
    (newer / "ticks.csv").write_text("tick\n1\n", encoding="utf-8")
    (tmp_path / "empty").mkdir()
    assert list_run_ids(tmp_path)[0] == "new_run"
    assert "empty" not in list_run_ids(tmp_path)


def test_read_ticks_drops_partial_last_line(tmp_path: Path) -> None:
    path = tmp_path / "ticks.csv"
    path.write_text(
        "tick,mid_price,spread,depth,volume,imbalance,liquidity_index,volatility,crash_flag\n"
        "1,100.0,0.2,\"{}\",10,0.0,1.0,0.01,0\n"
        "2,100.1,0.2,\"{unclosed",
        encoding="utf-8",
    )
    frame = read_ticks(path)
    assert list(frame["tick"]) == [1]


def test_read_ticks_empty_header_only(tmp_path: Path) -> None:
    path = tmp_path / "ticks.csv"
    path.write_text(
        "tick,mid_price,spread,depth,volume,imbalance,liquidity_index,volatility,crash_flag\n",
        encoding="utf-8",
    )
    frame = read_ticks(path)
    assert frame.empty


def test_live_figures_have_all_series() -> None:
    ticks = pd.DataFrame(
        {
            "tick": [1, 2, 3],
            "mid_price": [100.0, 100.1, 99.9],
            "spread": [0.2, 0.21, 0.19],
            "liquidity_index": [5.0, 4.5, 4.0],
            "volatility": [0.01, 0.02, 0.015],
        }
    )
    figures = live_figures(ticks)
    assert set(figures) == set(LIVE_SERIES)
    overlay = overlay_figure({"a": ticks, "b": ticks}, "mid_price")
    assert len(overlay.data) == 2


def test_background_run_writes_status_and_csv(tmp_path: Path) -> None:
    config = _tiny_config(market_duration=4)
    run_id = start_run(config, output_root=tmp_path, run_id="dash-bg")
    dest = tmp_path / "dash-bg"
    deadline = time.time() + 60
    status: dict[str, object] = {}
    while time.time() < deadline:
        status_path = dest / "status.json"
        if status_path.is_file():
            status = json.loads(status_path.read_text(encoding="utf-8"))
            if status.get("status") in {"done", "error"}:
                break
        time.sleep(0.05)
    assert status.get("status") == "done", status
    frame = pd.read_csv(dest / "ticks.csv")
    assert len(frame) == 4
    assert (dest / "metrics.json").is_file()
    meta = json.loads((dest / "run_meta.json").read_text(encoding="utf-8"))
    assert meta["run_id"] == run_id
    assert meta["config"]["market_duration"] == 4


def test_comparison_table_side_by_side(tmp_path: Path) -> None:
    def _write(run_id: str, crash: bool) -> Path:
        dest = tmp_path / run_id
        dest.mkdir()
        rows = []
        for tick in range(1, 6):
            rows.append(
                {
                    "tick": tick,
                    "mid_price": 100.0 - (2.0 if crash and tick == 5 else 0.0),
                    "spread": 0.2,
                    "depth": json.dumps({"bids": [[99.9, 10]], "asks": [[100.1, 8]]}),
                    "volume": tick,
                    "imbalance": 0.0,
                    "liquidity_index": 0.4 if crash and tick == 5 else 8.0,
                    "volatility": 0.01,
                    "crash_flag": 1 if crash and tick == 5 else 0,
                }
            )
        pd.DataFrame(rows).to_csv(dest / "ticks.csv", index=False)
        (dest / "metrics.json").write_text(
            json.dumps(
                {
                    "risk_score": 0.8 if crash else 0.1,
                    "risk": {"level": "high" if crash else "low", "risk_score": 0.8 if crash else 0.1},
                }
            ),
            encoding="utf-8",
        )
        return dest

    left = _write("crashy", True)
    right = _write("calm", False)
    analysis, rows = comparison_table([left, right])
    assert set(analysis.run_ids) == {"crashy", "calm"}
    by_id = {row["run_id"]: row for row in rows}
    assert by_id["crashy"]["crashed"] is True
    assert by_id["calm"]["crashed"] is False
    assert by_id["crashy"]["risk_score"] == pytest.approx(0.8)
    assert by_id["calm"]["risk_level"] == "low"
    assert by_id["crashy"]["collapse_probability"] == pytest.approx(0.2)


def test_comparison_rows_compute_risk_without_metrics() -> None:
    ticks = pd.DataFrame(
        {
            "run_id": ["a"] * 4,
            "tick": [1, 2, 3, 4],
            "mid_price": [100.0, 99.0, 98.0, 97.0],
            "spread": [0.2, 0.2, 0.2, 0.2],
            "liquidity_index": [5.0, 5.0, 5.0, 5.0],
            "volatility": [0.01, 0.01, 0.01, 0.01],
            "crash_flag": [0, 0, 0, 0],
        }
    )
    engine = AnalyticsEngine()
    analysis = engine.perform_analysis({"ticks": ticks, "run_id": "a"})
    rows = comparison_rows(analysis)
    assert len(rows) == 1
    assert 0.0 <= rows[0]["risk_score"] <= 1.0
    assert rows[0]["risk_level"] in {"low", "medium", "high"}
