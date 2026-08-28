"""Matplotlib figures plus a self-contained HTML report of an analysis."""

from __future__ import annotations

import base64
import csv
import json
from html import escape
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np
import pandas as pd

from src.analytics.engine import AnalysisResult, AnalyticsEngine, _json_safe

_FIGURE_NAMES = (
    "price_liquidity_volatility",
    "spread_heatmap",
    "depth_decay",
)


class ReportGenerator:
    """Render analysis summaries to HTML, PNG figures, and CSV/JSON exports."""

    def __init__(self, output_dir: str | Path | None = None) -> None:
        self.output_dir = Path(output_dir) if output_dir is not None else None
        self.last_analysis: AnalysisResult | None = None
        self.last_report_path: Path | None = None
        self.last_figure_paths: dict[str, Path] = {}

    def generate_report(
        self,
        analysis: AnalysisResult | dict[str, Any],
        format: str = "html",
        *,
        output_dir: str | Path | None = None,
    ) -> Path:
        """Write figures and an HTML report under ``data/runs/<run_id>/``.

        CSV/JSON exports of the underlying metrics are written alongside.
        """
        result = self._coerce(analysis)
        self.last_analysis = result
        dest = self._resolve_output_dir(result, output_dir)
        dest.mkdir(parents=True, exist_ok=True)
        figures_dir = dest / "figures"
        figures_dir.mkdir(parents=True, exist_ok=True)

        figure_paths = self._render_figures(result, figures_dir)
        self.last_figure_paths = figure_paths

        if format.lower() != "html":
            raise ValueError(f"unsupported report format: {format!r}")

        html = _render_html(result, figure_paths)
        report_path = dest / "report.html"
        report_path.write_text(html, encoding="utf-8")
        self.last_report_path = report_path
        self.export_results(dest)
        return report_path

    def export_results(self, path: str | Path) -> list[Path]:
        """Write JSON and/or CSV of the last analysis to ``path``.

        A directory receives ``analysis.json``, ``analysis.csv``, and
        ``depth_decay.csv``. A ``.json`` / ``.csv`` suffix writes that format only.
        """
        if self.last_analysis is None:
            raise RuntimeError("no analysis to export; call generate_report first")
        target = Path(path)
        written: list[Path] = []
        payload = self.last_analysis.to_dict()

        if target.suffix.lower() == ".json":
            target.parent.mkdir(parents=True, exist_ok=True)
            _write_json(target, payload)
            return [target]
        if target.suffix.lower() == ".csv":
            target.parent.mkdir(parents=True, exist_ok=True)
            _write_summary_csv(target, self.last_analysis)
            return [target]

        target.mkdir(parents=True, exist_ok=True)
        json_path = target / "analysis.json"
        csv_path = target / "analysis.csv"
        depth_path = target / "depth_decay.csv"
        _write_json(json_path, payload)
        _write_summary_csv(csv_path, self.last_analysis)
        _write_depth_csv(depth_path, self.last_analysis)
        written.extend([json_path, csv_path, depth_path])
        return written

    def _coerce(self, analysis: AnalysisResult | dict[str, Any]) -> AnalysisResult:
        if isinstance(analysis, AnalysisResult):
            if not analysis.insights:
                AnalyticsEngine().generate_insights(analysis)
            return analysis
        if isinstance(analysis, dict) and "ticks" in analysis:
            engine = AnalyticsEngine()
            return engine.perform_analysis(analysis)
        raise TypeError("analysis must be an AnalysisResult or a mapping with ticks")

    def _resolve_output_dir(
        self,
        result: AnalysisResult,
        output_dir: str | Path | None,
    ) -> Path:
        if output_dir is not None:
            return Path(output_dir)
        if self.output_dir is not None:
            return Path(self.output_dir)
        if result.source_dirs:
            return Path(result.source_dirs[0])
        run_id = result.run_ids[0] if result.run_ids else "report"
        return Path("data") / "runs" / run_id

    def _render_figures(
        self,
        result: AnalysisResult,
        figures_dir: Path,
    ) -> dict[str, Path]:
        paths: dict[str, Path] = {}
        paths["price_liquidity_volatility"] = _plot_time_series(
            result, figures_dir / "price_liquidity_volatility.png"
        )
        paths["spread_heatmap"] = _plot_spread_heatmap(
            result, figures_dir / "spread_heatmap.png"
        )
        paths["depth_decay"] = _plot_depth_decay(
            result, figures_dir / "depth_decay.png"
        )
        return paths


def _plot_time_series(result: AnalysisResult, path: Path) -> Path:
    ticks = result.ticks
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    grouped = _mean_by_tick(ticks)

    _line(axes[0], grouped, "mid_price", "Mid price", "#1f77b4")
    _line(axes[1], grouped, "liquidity_index", "Liquidity index", "#2ca02c")
    _line(axes[2], grouped, "volatility", "Volatility", "#d62728")
    axes[2].set_xlabel("Tick")
    fig.suptitle("Price, liquidity, and volatility")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def _plot_spread_heatmap(result: AnalysisResult, path: Path) -> Path:
    ticks = result.ticks
    fig, ax = plt.subplots(figsize=(10, 4))
    matrix, row_labels, col_labels = _spread_matrix(ticks)
    if matrix.size == 0:
        ax.text(0.5, 0.5, "No spread observations", ha="center", va="center")
        ax.set_axis_off()
    else:
        masked = np.ma.masked_invalid(matrix)
        image = ax.imshow(masked, aspect="auto", cmap="YlOrRd", interpolation="nearest")
        fig.colorbar(image, ax=ax, label="Spread")
        ax.set_yticks(range(len(row_labels)))
        ax.set_yticklabels(row_labels)
        ax.set_xlabel("Tick")
        if len(col_labels) <= 20:
            ax.set_xticks(range(len(col_labels)))
            ax.set_xticklabels([str(c) for c in col_labels], rotation=45, ha="right")
        else:
            step = max(1, len(col_labels) // 8)
            idx = list(range(0, len(col_labels), step))
            ax.set_xticks(idx)
            ax.set_xticklabels([str(col_labels[i]) for i in idx], rotation=45, ha="right")
        ax.set_title("Spread heatmap across scenarios")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def _plot_depth_decay(result: AnalysisResult, path: Path) -> Path:
    depth = result.depth_decay
    levels = depth.get("levels") or []
    fig, ax = plt.subplots(figsize=(8, 4.5))
    if not levels:
        ax.text(0.5, 0.5, "No depth snapshots", ha="center", va="center")
        ax.set_axis_off()
    else:
        ax.plot(levels, depth.get("mean_total_qty") or [], marker="o", label="All ticks")
        crash_qty = depth.get("crash_mean_total_qty") or []
        calm_qty = depth.get("calm_mean_total_qty") or []
        if crash_qty:
            ax.plot(levels[: len(crash_qty)], crash_qty, marker="s", label="Crash ticks")
        if calm_qty:
            ax.plot(levels[: len(calm_qty)], calm_qty, marker="^", label="Calm ticks")
        ax.set_xlabel("Book level (1 = best bid/ask)")
        ax.set_ylabel("Mean quantity")
        ax.set_title("Depth-decay curve")
        ax.grid(True, alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def _mean_by_tick(ticks: pd.DataFrame) -> pd.DataFrame:
    if ticks.empty:
        return pd.DataFrame()
    if "tick" not in ticks.columns:
        frame = ticks.copy()
        frame["tick"] = np.arange(1, len(frame) + 1)
        return frame
    numeric_cols = [
        col
        for col in ("mid_price", "spread", "liquidity_index", "volatility", "volume")
        if col in ticks.columns
    ]
    if not numeric_cols:
        return ticks
    work = ticks[["tick", *numeric_cols]].copy()
    for col in numeric_cols:
        work[col] = pd.to_numeric(work[col], errors="coerce")
    work["tick"] = pd.to_numeric(work["tick"], errors="coerce")
    return work.groupby("tick", sort=True)[numeric_cols].mean()


def _line(ax: Any, grouped: pd.DataFrame, column: str, ylabel: str, color: str) -> None:
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)
    if grouped.empty or column not in grouped.columns:
        ax.text(0.5, 0.5, f"No {ylabel.lower()} data", ha="center", va="center", transform=ax.transAxes)
        return
    series = grouped[column].dropna()
    ax.plot(series.index, series.values, color=color, linewidth=1.4)


def _spread_matrix(ticks: pd.DataFrame) -> tuple[np.ndarray, list[str], list[Any]]:
    if ticks.empty or "spread" not in ticks.columns:
        return np.empty((0, 0)), [], []
    frame = ticks.copy()
    frame["spread"] = pd.to_numeric(frame["spread"], errors="coerce")
    if "tick" not in frame.columns:
        frame["tick"] = np.arange(1, len(frame) + 1)
    row_col = "scenario" if "scenario" in frame.columns else "run_id"
    if row_col not in frame.columns:
        frame[row_col] = "run"
    pivot = frame.pivot_table(index=row_col, columns="tick", values="spread", aggfunc="mean")
    pivot = pivot.sort_index(axis=1)
    return pivot.to_numpy(dtype=float), [str(i) for i in pivot.index], list(pivot.columns)


def _render_html(result: AnalysisResult, figure_paths: dict[str, Path]) -> str:
    collapse = result.collapse_probability
    spread = result.spread_widening.get("overall") or {}
    title = "Liquidity-sim report"
    if result.run_ids:
        title = f"Liquidity-sim report — {', '.join(result.run_ids)}"

    insight_items = "".join(f"<li>{escape(text)}</li>" for text in result.insights)
    collapse_rows = _kv_rows(
        {
            "Tick crash fraction": _pct(collapse.get("tick_fraction")),
            "Run crash fraction": _pct(collapse.get("run_fraction")),
            "Runs with crash": f"{collapse.get('runs_with_crash', 0)} / {collapse.get('n_runs', 0)}",
            "Crash ticks": str(collapse.get("crash_ticks", 0)),
            "Tick rows": str(collapse.get("n_ticks", 0)),
        }
    )
    spread_rows = _kv_rows(
        {
            "Baseline spread": _num(spread.get("baseline_spread")),
            "Mean spread": _num(spread.get("mean_spread")),
            "Median spread": _num(spread.get("median_spread")),
            "Max spread": _num(spread.get("max_spread")),
            "Widening ratio (max / baseline)": _num(spread.get("widening_ratio"), digits=3),
            "Ticks ≥ 2× baseline": (
                f"{spread.get('widened_ticks', 0)} "
                f"({_pct(spread.get('widened_tick_fraction'))})"
            ),
        }
    )
    per_run_table = _per_run_table(result)
    figures = "".join(
        _figure_block(name.replace("_", " ").title(), figure_paths[name])
        for name in _FIGURE_NAMES
        if name in figure_paths
    )
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8"/>
  <title>{escape(title)}</title>
  <style>
    body {{ font-family: Segoe UI, Helvetica, Arial, sans-serif; margin: 2rem; color: #1a1a1a; }}
    h1, h2 {{ color: #111; }}
    table {{ border-collapse: collapse; margin: 1rem 0; min-width: 20rem; }}
    th, td {{ border: 1px solid #ccc; padding: 0.4rem 0.7rem; text-align: left; }}
    th {{ background: #f4f4f4; }}
    figure {{ margin: 1.5rem 0; }}
    figcaption {{ color: #555; font-size: 0.9rem; }}
    ul.insights {{ max-width: 50rem; }}
    img {{ max-width: 100%; height: auto; border: 1px solid #ddd; }}
  </style>
</head>
<body>
  <h1>{escape(title)}</h1>
  <p>Runs analysed: {escape(", ".join(result.run_ids) or "none")}.</p>
  <h2>Insights</h2>
  <ul class="insights">{insight_items or "<li>No insights.</li>"}</ul>
  <h2>Collapse probability</h2>
  <table>{collapse_rows}</table>
  <h2>Spread widening</h2>
  <table>{spread_rows}</table>
  <h2>Per-run summary</h2>
  {per_run_table}
  <h2>Figures</h2>
  {figures}
</body>
</html>
"""


def _figure_block(caption: str, path: Path) -> str:
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return (
        f"<figure><img alt=\"{escape(caption)}\" "
        f"src=\"data:image/png;base64,{encoded}\"/>"
        f"<figcaption>{escape(caption)}</figcaption></figure>\n"
    )


def _kv_rows(rows: dict[str, str]) -> str:
    return "".join(
        f"<tr><th>{escape(str(key))}</th><td>{escape(str(value))}</td></tr>"
        for key, value in rows.items()
    )


def _per_run_table(result: AnalysisResult) -> str:
    collapse = result.collapse_probability.get("per_run") or {}
    spread = result.spread_widening.get("per_run") or {}
    if not result.run_ids:
        return "<p>No runs.</p>"
    header = (
        "<tr><th>Run</th><th>Ticks</th><th>Crash ticks</th>"
        "<th>Crash fraction</th><th>Baseline spread</th>"
        "<th>Max spread</th><th>Widening ratio</th></tr>"
    )
    body = []
    for run_id in result.run_ids:
        c = collapse.get(run_id) or {}
        s = spread.get(run_id) or {}
        body.append(
            "<tr>"
            f"<td>{escape(run_id)}</td>"
            f"<td>{c.get('n_ticks', 0)}</td>"
            f"<td>{c.get('crash_ticks', 0)}</td>"
            f"<td>{_pct(c.get('tick_fraction'))}</td>"
            f"<td>{_num(s.get('baseline_spread'))}</td>"
            f"<td>{_num(s.get('max_spread'))}</td>"
            f"<td>{_num(s.get('widening_ratio'), digits=3)}</td>"
            "</tr>"
        )
    return f"<table>{header}{''.join(body)}</table>"


def _pct(value: Any) -> str:
    if value is None:
        return "—"
    return f"{float(value) * 100:.2f}%"


def _num(value: Any, digits: int = 4) -> str:
    if value is None:
        return "—"
    return f"{float(value):.{digits}f}"


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(_json_safe(payload), indent=2), encoding="utf-8")


def _summary_rows(result: AnalysisResult) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    collapse = result.collapse_probability
    overall_spread = result.spread_widening.get("overall") or {}
    rows.append(
        _flatten_row(
            "OVERALL",
            collapse,
            overall_spread,
            n_ticks=collapse.get("n_ticks", 0),
            crash_ticks=collapse.get("crash_ticks", 0),
            tick_fraction=collapse.get("tick_fraction", 0.0),
        )
    )
    per_c = collapse.get("per_run") or {}
    per_s = result.spread_widening.get("per_run") or {}
    for run_id in result.run_ids:
        c = per_c.get(run_id) or {}
        s = per_s.get(run_id) or {}
        rows.append(
            _flatten_row(
                run_id,
                c,
                s,
                n_ticks=c.get("n_ticks", 0),
                crash_ticks=c.get("crash_ticks", 0),
                tick_fraction=c.get("tick_fraction", 0.0),
            )
        )
    return rows


def _flatten_row(
    run_id: str,
    collapse: MappingLike,
    spread: MappingLike,
    *,
    n_ticks: Any,
    crash_ticks: Any,
    tick_fraction: Any,
) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "n_ticks": n_ticks,
        "crash_ticks": crash_ticks,
        "tick_crash_fraction": tick_fraction,
        "run_crashed": bool(collapse.get("crashed", crash_ticks)),
        "baseline_spread": spread.get("baseline_spread"),
        "mean_spread": spread.get("mean_spread"),
        "median_spread": spread.get("median_spread"),
        "max_spread": spread.get("max_spread"),
        "widening_ratio": spread.get("widening_ratio"),
        "widened_tick_fraction": spread.get("widened_tick_fraction"),
    }


def _write_summary_csv(path: Path, result: AnalysisResult) -> None:
    rows = _summary_rows(result)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(_json_safe(row))


def _write_depth_csv(path: Path, result: AnalysisResult) -> None:
    depth = result.depth_decay
    levels = depth.get("levels") or []
    fieldnames = [
        "level",
        "mean_bid_qty",
        "mean_ask_qty",
        "mean_total_qty",
        "crash_mean_total_qty",
        "calm_mean_total_qty",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        crash = depth.get("crash_mean_total_qty") or []
        calm = depth.get("calm_mean_total_qty") or []
        bid = depth.get("mean_bid_qty") or []
        ask = depth.get("mean_ask_qty") or []
        total = depth.get("mean_total_qty") or []
        for index, level in enumerate(levels):
            writer.writerow(
                {
                    "level": level,
                    "mean_bid_qty": bid[index] if index < len(bid) else "",
                    "mean_ask_qty": ask[index] if index < len(ask) else "",
                    "mean_total_qty": total[index] if index < len(total) else "",
                    "crash_mean_total_qty": crash[index] if index < len(crash) else "",
                    "calm_mean_total_qty": calm[index] if index < len(calm) else "",
                }
            )


# Local alias so flatten helpers accept dicts without importing Mapping in the
# public surface.
MappingLike = dict[str, Any]
