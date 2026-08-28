"""Plotly figures for live run monitoring and cross-run overlays."""

from __future__ import annotations

from collections.abc import Mapping

import pandas as pd
import plotly.graph_objects as go

from src.dashboard.io import LIVE_SERIES, LIVE_TITLES

_LAYOUT = dict(
    height=280,
    margin=dict(l=40, r=16, t=48, b=40),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
)


def live_figure(ticks: pd.DataFrame, column: str) -> go.Figure:
    """Single-run time series for one of the live dashboard columns."""
    title = LIVE_TITLES.get(column, column.replace("_", " ").title())
    fig = go.Figure()
    if not ticks.empty and "tick" in ticks.columns and column in ticks.columns:
        fig.add_trace(
            go.Scatter(
                x=pd.to_numeric(ticks["tick"], errors="coerce"),
                y=pd.to_numeric(ticks[column], errors="coerce"),
                mode="lines",
                name=title,
                line=dict(width=1.6),
            )
        )
    fig.update_layout(title=title, xaxis_title="Tick", yaxis_title=title, **_LAYOUT)
    return fig


def live_figures(ticks: pd.DataFrame) -> dict[str, go.Figure]:
    return {column: live_figure(ticks, column) for column in LIVE_SERIES}


def overlay_figure(
    frames: Mapping[str, pd.DataFrame],
    column: str,
    title: str | None = None,
) -> go.Figure:
    """Overlay the same series from several past runs."""
    label = title or LIVE_TITLES.get(column, column.replace("_", " ").title())
    fig = go.Figure()
    for run_id, ticks in frames.items():
        if ticks.empty or "tick" not in ticks.columns or column not in ticks.columns:
            continue
        fig.add_trace(
            go.Scatter(
                x=pd.to_numeric(ticks["tick"], errors="coerce"),
                y=pd.to_numeric(ticks[column], errors="coerce"),
                mode="lines",
                name=str(run_id),
                line=dict(width=1.6),
            )
        )
    fig.update_layout(
        title=label,
        xaxis_title="Tick",
        yaxis_title=label,
        height=360,
        margin=dict(l=40, r=16, t=48, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
    )
    return fig
