"""Cross-run summaries: collapse probability, spread widening, depth decay."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

_BASELINE_WINDOW = 5
_WIDEN_MULTIPLE = 2.0
_RUN_COL = "run_id"
_SCENARIO_COL = "scenario"


@dataclass
class AnalysisResult:
    """Serializable cross-run analysis plus the tick frame used for figures."""

    run_ids: list[str]
    ticks: pd.DataFrame
    collapse_probability: dict[str, Any]
    spread_widening: dict[str, Any]
    depth_decay: dict[str, Any]
    metrics: dict[str, Any] = field(default_factory=dict)
    insights: list[str] = field(default_factory=list)
    source_dirs: list[Path] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe payload (tick rows omitted; series live in the summaries)."""
        return {
            "run_ids": list(self.run_ids),
            "n_runs": len(self.run_ids),
            "n_ticks": int(len(self.ticks)),
            "collapse_probability": _json_safe(self.collapse_probability),
            "spread_widening": _json_safe(self.spread_widening),
            "depth_decay": _json_safe(self.depth_decay),
            "metrics": _json_safe(self.metrics),
            "insights": list(self.insights),
        }


class AnalyticsEngine:
    """Collapse tick logs from one or more runs into cross-run summaries."""

    def __init__(self, *, baseline_window: int = _BASELINE_WINDOW) -> None:
        if baseline_window < 1:
            raise ValueError("baseline_window must be at least 1")
        self.baseline_window = int(baseline_window)
        self.last_analysis: AnalysisResult | None = None

    def perform_analysis(self, run_data: Any) -> AnalysisResult:
        """Compute collapse probability, spread-widening stats, and depth-decay.

        ``run_data`` may be a tick DataFrame, a mapping with ``ticks``, a path to
        a run directory / ``ticks.csv``, an object with a ``ticks`` attribute
        (e.g. aggregated output), or a list of any of those.
        """
        ticks, metrics, source_dirs = _normalize_run_data(run_data)
        ticks = _ensure_run_id(ticks)
        run_ids = _run_ids(ticks)

        collapse = _collapse_probability(ticks, run_ids)
        spread = _spread_widening(ticks, run_ids, self.baseline_window)
        depth = _depth_decay(ticks, run_ids)

        result = AnalysisResult(
            run_ids=run_ids,
            ticks=ticks,
            collapse_probability=collapse,
            spread_widening=spread,
            depth_decay=depth,
            metrics=metrics,
            source_dirs=source_dirs,
        )
        result.insights = self.generate_insights(result)
        self.last_analysis = result
        return result

    def generate_insights(self, analysis: AnalysisResult | None = None) -> list[str]:
        """Turn the last (or provided) analysis into short human-readable notes."""
        payload = analysis if analysis is not None else self.last_analysis
        if payload is None:
            return []

        collapse = payload.collapse_probability
        spread = payload.spread_widening.get("overall") or {}
        depth = payload.depth_decay
        n_runs = max(len(payload.run_ids), 1)
        insights: list[str] = []

        tick_frac = float(collapse.get("tick_fraction", 0.0) or 0.0)
        run_frac = float(collapse.get("run_fraction", 0.0) or 0.0)
        insights.append(
            "Collapse probability: "
            f"{tick_frac:.1%} of ticks had crash_flag set; "
            f"{run_frac:.1%} of runs ({int(collapse.get('runs_with_crash', 0))}/{n_runs}) "
            "fired at least once."
        )

        baseline = spread.get("baseline_spread")
        max_spread = spread.get("max_spread")
        ratio = spread.get("widening_ratio")
        if baseline is not None and max_spread is not None and ratio is not None:
            insights.append(
                "Spread widening: baseline "
                f"{float(baseline):.4f} → max {float(max_spread):.4f} "
                f"({float(ratio):.2f}×); "
                f"{float(spread.get('widened_tick_fraction', 0.0)):.1%} of ticks "
                f"were at least {_WIDEN_MULTIPLE:.0f}× baseline."
            )

        levels = depth.get("levels") or []
        mean_total = depth.get("mean_total_qty") or []
        if len(levels) >= 2 and len(mean_total) >= 2 and mean_total[0]:
            last_frac = float(mean_total[-1]) / float(mean_total[0])
            insights.append(
                "Depth decay: mean quantity at level "
                f"{int(levels[-1])} is {last_frac:.1%} of the touch "
                f"(level {int(levels[0])})."
            )
        elif not levels:
            insights.append("Depth decay: no parseable book-depth snapshots.")

        crash_qty = depth.get("crash_mean_total_qty") or []
        calm_qty = depth.get("calm_mean_total_qty") or []
        if crash_qty and calm_qty and calm_qty[0]:
            insights.append(
                "On crash ticks, touch depth is "
                f"{float(crash_qty[0]) / float(calm_qty[0]):.1%} of calm-tick touch depth."
            )

        payload.insights = insights
        return insights


def _normalize_run_data(
    run_data: Any,
) -> tuple[pd.DataFrame, dict[str, Any], list[Path]]:
    if isinstance(run_data, AnalysisResult):
        return run_data.ticks.copy(), dict(run_data.metrics), list(run_data.source_dirs)

    if isinstance(run_data, (list, tuple)):
        frames: list[pd.DataFrame] = []
        metrics: dict[str, Any] = {}
        dirs: list[Path] = []
        for index, item in enumerate(run_data):
            frame, item_metrics, item_dirs = _normalize_run_data(item)
            if _RUN_COL not in frame.columns:
                frame = frame.copy()
                frame.insert(0, _RUN_COL, f"run_{index}")
            frames.append(frame)
            metrics.update(item_metrics)
            dirs.extend(item_dirs)
        if not frames:
            return pd.DataFrame(), {}, []
        return pd.concat(frames, ignore_index=True), metrics, dirs

    if isinstance(run_data, (str, Path)):
        return _load_path(Path(run_data))

    if hasattr(run_data, "ticks") and not isinstance(run_data, Mapping):
        frame = _as_tick_frame(getattr(run_data, "ticks"))
        metrics = dict(getattr(run_data, "metrics", {}) or {})
        dirs: list[Path] = []
        ticks_path = getattr(run_data, "ticks_path", None)
        if ticks_path:
            dirs.append(Path(ticks_path).parent)
        return frame, metrics, dirs

    if isinstance(run_data, Mapping):
        frame = _as_tick_frame(run_data.get("ticks", run_data))
        if _RUN_COL not in frame.columns and run_data.get(_RUN_COL):
            frame = frame.copy()
            frame.insert(0, _RUN_COL, str(run_data[_RUN_COL]))
        if _SCENARIO_COL not in frame.columns and run_data.get(_SCENARIO_COL):
            frame = frame.copy()
            frame[_SCENARIO_COL] = str(run_data[_SCENARIO_COL])
        metrics: dict[str, Any] = {}
        raw_metrics = run_data.get("metrics")
        run_id = str(run_data.get(_RUN_COL) or "")
        if isinstance(raw_metrics, Mapping):
            if run_id:
                metrics[run_id] = dict(raw_metrics)
            elif all(isinstance(v, Mapping) for v in raw_metrics.values()):
                metrics = {str(k): dict(v) for k, v in raw_metrics.items()}
            else:
                metrics[run_id or "run"] = dict(raw_metrics)
        dirs = []
        for key in ("run_dir", "source_dir"):
            if run_data.get(key):
                dirs.append(Path(run_data[key]))
        return frame, metrics, dirs

    return _as_tick_frame(run_data), {}, []


def _load_path(path: Path) -> tuple[pd.DataFrame, dict[str, Any], list[Path]]:
    path = path.resolve()
    if path.is_file():
        frame = pd.read_csv(path)
        run_dir = path.parent
        if _RUN_COL not in frame.columns:
            frame.insert(0, _RUN_COL, run_dir.name)
        metrics = _load_metrics_file(run_dir / "metrics.json", run_dir.name)
        return frame, metrics, [run_dir]

    if not path.is_dir():
        raise FileNotFoundError(f"run data not found: {path}")

    ticks_path = path / "ticks.csv"
    if not ticks_path.is_file():
        aggregated = path / "aggregated" / "ticks.csv"
        if aggregated.is_file():
            ticks_path = aggregated
        else:
            raise FileNotFoundError(f"ticks.csv not found under {path}")

    frame = pd.read_csv(ticks_path)
    if _RUN_COL not in frame.columns:
        frame.insert(0, _RUN_COL, path.name)
    metrics = _load_metrics_file(path / "metrics.json", path.name)
    agg_metrics = path / "aggregated" / "metrics.json"
    if agg_metrics.is_file():
        metrics.update(_load_metrics_file(agg_metrics, path.name))
    return frame, metrics, [path]


def _load_metrics_file(path: Path, run_id: str) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(data, dict):
        return {}
    if data and all(isinstance(v, dict) for v in data.values()):
        keyed = {str(k): dict(v) for k, v in data.items()}
        if any(k in {"risk_score", "pnl_by_agent_type", "risk"} for k in data):
            return {run_id: dict(data)}
        return keyed
    return {run_id: dict(data)}


def _ensure_run_id(ticks: pd.DataFrame) -> pd.DataFrame:
    if ticks.empty:
        frame = ticks.copy()
        if _RUN_COL not in frame.columns:
            frame[_RUN_COL] = pd.Series(dtype=str)
        return frame
    if _RUN_COL not in ticks.columns:
        frame = ticks.copy()
        frame.insert(0, _RUN_COL, "run")
        return frame
    frame = ticks.copy()
    frame[_RUN_COL] = frame[_RUN_COL].astype(str)
    return frame


def _run_ids(ticks: pd.DataFrame) -> list[str]:
    if _RUN_COL not in ticks.columns or ticks.empty:
        return []
    return list(dict.fromkeys(ticks[_RUN_COL].astype(str).tolist()))


def _as_tick_frame(ticks: Any) -> pd.DataFrame:
    if ticks is None:
        return pd.DataFrame()
    if isinstance(ticks, pd.DataFrame):
        return ticks.copy()
    if isinstance(ticks, Mapping) and "tick" not in ticks and "mid_price" not in ticks:
        return pd.DataFrame()
    return pd.DataFrame(ticks)


def _crash_mask(frame: pd.DataFrame) -> pd.Series:
    if "crash_flag" not in frame.columns or frame.empty:
        return pd.Series(False, index=frame.index)
    flags = frame["crash_flag"]
    if pd.api.types.is_bool_dtype(flags):
        return flags.fillna(False)
    numeric = pd.to_numeric(flags, errors="coerce").fillna(0.0)
    return numeric != 0.0


def _numeric(frame: pd.DataFrame, column: str) -> pd.Series:
    if column not in frame.columns or frame.empty:
        return pd.Series(dtype=float)
    return pd.to_numeric(frame[column], errors="coerce")


def _collapse_probability(ticks: pd.DataFrame, run_ids: Sequence[str]) -> dict[str, Any]:
    mask = _crash_mask(ticks)
    n_ticks = int(len(ticks))
    crash_ticks = int(mask.sum())
    tick_fraction = (crash_ticks / n_ticks) if n_ticks else 0.0
    per_run: dict[str, Any] = {}
    runs_with_crash = 0
    for run_id in run_ids:
        subset = ticks[ticks[_RUN_COL] == run_id]
        run_mask = _crash_mask(subset)
        n = int(len(subset))
        c = int(run_mask.sum())
        crashed = c > 0
        if crashed:
            runs_with_crash += 1
        per_run[run_id] = {
            "n_ticks": n,
            "crash_ticks": c,
            "tick_fraction": (c / n) if n else 0.0,
            "crashed": crashed,
        }
    n_runs = len(run_ids)
    return {
        "tick_fraction": float(tick_fraction),
        "run_fraction": (runs_with_crash / n_runs) if n_runs else 0.0,
        "runs_with_crash": runs_with_crash,
        "crash_ticks": crash_ticks,
        "n_ticks": n_ticks,
        "n_runs": n_runs,
        "per_run": per_run,
    }


def _spread_stats(spreads: pd.Series, baseline_window: int) -> dict[str, Any]:
    clean = spreads.dropna()
    if clean.empty:
        return {
            "baseline_spread": 0.0,
            "mean_spread": 0.0,
            "median_spread": 0.0,
            "max_spread": 0.0,
            "min_spread": 0.0,
            "widening_ratio": 0.0,
            "mean_widening_ratio": 0.0,
            "widened_ticks": 0,
            "widened_tick_fraction": 0.0,
            "n_obs": 0,
        }
    window = min(int(baseline_window), int(len(clean)))
    baseline = float(clean.iloc[:window].mean())
    mean_spread = float(clean.mean())
    median_spread = float(clean.median())
    max_spread = float(clean.max())
    min_spread = float(clean.min())
    if baseline > 0:
        widening_ratio = max_spread / baseline
        mean_widening_ratio = mean_spread / baseline
        widened = int((clean >= _WIDEN_MULTIPLE * baseline).sum())
    else:
        widening_ratio = 0.0
        mean_widening_ratio = 0.0
        widened = 0
    return {
        "baseline_spread": baseline,
        "mean_spread": mean_spread,
        "median_spread": median_spread,
        "max_spread": max_spread,
        "min_spread": min_spread,
        "widening_ratio": float(widening_ratio),
        "mean_widening_ratio": float(mean_widening_ratio),
        "widened_ticks": widened,
        "widened_tick_fraction": (widened / int(len(clean))) if len(clean) else 0.0,
        "n_obs": int(len(clean)),
    }


def _spread_widening(
    ticks: pd.DataFrame,
    run_ids: Sequence[str],
    baseline_window: int,
) -> dict[str, Any]:
    overall = _spread_stats(_numeric(ticks, "spread"), baseline_window)
    per_run: dict[str, Any] = {}
    for run_id in run_ids:
        subset = ticks[ticks[_RUN_COL] == run_id]
        per_run[run_id] = _spread_stats(_numeric(subset, "spread"), baseline_window)
    return {"overall": overall, "per_run": per_run}


def _parse_depth(raw: Any) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        return [], []
    payload = raw
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return [], []
        try:
            payload = json.loads(text)
        except json.JSONDecodeError:
            return [], []
    if not isinstance(payload, Mapping):
        return [], []
    return _as_levels(payload.get("bids")), _as_levels(payload.get("asks"))


def _as_levels(raw: Any) -> list[tuple[float, float]]:
    levels: list[tuple[float, float]] = []
    if not raw:
        return levels
    for item in raw:
        try:
            price, qty = item[0], item[1]
        except (TypeError, ValueError, IndexError):
            continue
        levels.append((float(price), float(qty)))
    return levels


def _pad(values: list[float], length: int) -> list[float]:
    if length <= 0:
        return []
    padded = list(values[:length])
    if len(padded) < length:
        padded.extend([0.0] * (length - len(padded)))
    return padded


def _column_means(rows: list[list[float]], n_levels: int) -> list[float]:
    if not rows or n_levels <= 0:
        return []
    matrix = np.asarray([_pad(row, n_levels) for row in rows], dtype=float)
    return [float(v) for v in matrix.mean(axis=0)]


def _depth_decay(ticks: pd.DataFrame, run_ids: Sequence[str]) -> dict[str, Any]:
    if ticks.empty or "depth" not in ticks.columns:
        empty = _empty_depth()
        empty["per_run"] = {run_id: _empty_depth() for run_id in run_ids}
        return empty

    parsed: list[tuple[Any, list[float], list[float], float, bool]] = []
    crash = _crash_mask(ticks)
    for idx, raw in ticks["depth"].items():
        bids, asks = _parse_depth(raw)
        bid_qty = [qty for _, qty in bids]
        ask_qty = [qty for _, qty in asks]
        total = float(sum(bid_qty) + sum(ask_qty))
        parsed.append((idx, bid_qty, ask_qty, total, bool(crash.loc[idx])))

    n_levels = max(
        (max(len(b), len(a)) for _, b, a, _, _ in parsed),
        default=0,
    )
    overall = _summarize_depth(ticks, parsed, n_levels)
    overall["per_run"] = {}
    for run_id in run_ids:
        subset = ticks[ticks[_RUN_COL] == run_id]
        run_parsed = [row for row in parsed if row[0] in subset.index]
        overall["per_run"][run_id] = _summarize_depth(subset, run_parsed, n_levels)
    return overall


def _empty_depth() -> dict[str, Any]:
    return {
        "levels": [],
        "mean_bid_qty": [],
        "mean_ask_qty": [],
        "mean_total_qty": [],
        "crash_mean_total_qty": [],
        "calm_mean_total_qty": [],
        "mean_total_depth_by_tick": [],
    }


def _summarize_depth(
    ticks: pd.DataFrame,
    parsed: list[tuple[Any, list[float], list[float], float, bool]],
    n_levels: int,
) -> dict[str, Any]:
    if n_levels <= 0 or not parsed:
        return _empty_depth()

    bids = [row[1] for row in parsed]
    asks = [row[2] for row in parsed]
    level_totals = [
        [(_pad(b, n_levels)[i] + _pad(a, n_levels)[i]) for i in range(n_levels)]
        for b, a in zip(bids, asks)
    ]
    crash_rows = [level_totals[i] for i, row in enumerate(parsed) if row[4]]
    calm_rows = [level_totals[i] for i, row in enumerate(parsed) if not row[4]]

    by_tick: list[dict[str, Any]] = []
    if "tick" in ticks.columns:
        tick_vals = _numeric(ticks, "tick")
        depth_vals = pd.Series([row[3] for row in parsed], index=[row[0] for row in parsed])
        aligned = pd.DataFrame({"tick": tick_vals, "depth": depth_vals.reindex(ticks.index)})
        grouped = aligned.dropna(subset=["tick"]).groupby("tick", sort=True)["depth"].mean()
        by_tick = [
            {"tick": int(tick) if float(tick).is_integer() else float(tick), "depth": float(depth)}
            for tick, depth in grouped.items()
        ]
    else:
        by_tick = [
            {"tick": i + 1, "depth": float(row[3])} for i, row in enumerate(parsed)
        ]

    return {
        "levels": list(range(1, n_levels + 1)),
        "mean_bid_qty": _column_means(bids, n_levels),
        "mean_ask_qty": _column_means(asks, n_levels),
        "mean_total_qty": _column_means(level_totals, n_levels),
        "crash_mean_total_qty": _column_means(crash_rows, n_levels) if crash_rows else [],
        "calm_mean_total_qty": _column_means(calm_rows, n_levels) if calm_rows else [],
        "mean_total_depth_by_tick": by_tick,
    }


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        number = float(value)
        return None if np.isnan(number) else number
    if isinstance(value, float) and np.isnan(value):
        return None
    return value
