"""Post-run risk score and P&L aggregates by agent type."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

import pandas as pd

_DEFAULT_STARTING_WEALTH = 100_000.0
_VOL_SCALE = 0.05


class MetricsCalculator:
    """Summarize a run: risk score, per-type P&L, and a discrete risk level."""

    def __init__(self, starting_wealth: float = _DEFAULT_STARTING_WEALTH) -> None:
        self.starting_wealth = float(starting_wealth)
        self.last_metrics: dict[str, Any] | None = None

    def compute_metrics(self, run_data: Any) -> dict[str, Any]:
        """Return risk score, drawdown, crash counts, and P&L by agent type.

        ``run_data`` may be a tick DataFrame/list, or a mapping with ``ticks``
        and optional ``agents``.
        """
        ticks = _as_tick_frame(_extract_ticks(run_data))
        agents = _extract_agents(run_data)
        last_mid = _last_mid(ticks)

        mean_volatility = _series_mean(ticks, "volatility")
        crash_ticks = _crash_count(ticks)
        n_ticks = int(len(ticks))
        crash_rate = (crash_ticks / n_ticks) if n_ticks else 0.0
        max_drawdown = _max_drawdown(ticks)
        pnl_by_agent_type = self._pnl_by_type(agents, last_mid)

        vol_term = min(mean_volatility / _VOL_SCALE, 1.0) if _VOL_SCALE else 0.0
        risk_score = float(
            min(1.0, max(0.0, 0.5 * max_drawdown + 0.3 * vol_term + 0.2 * crash_rate))
        )
        metrics: dict[str, Any] = {
            "risk_score": risk_score,
            "pnl_by_agent_type": pnl_by_agent_type,
            "mean_volatility": mean_volatility,
            "max_drawdown": max_drawdown,
            "crash_ticks": crash_ticks,
            "crash_rate": crash_rate,
            "n_ticks": n_ticks,
        }
        metrics["risk"] = self.evaluate_risk(metrics)
        self.last_metrics = metrics
        return metrics

    def evaluate_risk(self, metrics: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """Map a risk score in ``[0, 1]`` to ``low`` / ``medium`` / ``high``."""
        payload = dict(metrics) if metrics is not None else dict(self.last_metrics or {})
        score = float(payload.get("risk_score", 0.0) or 0.0)
        if score < 0.33:
            level = "low"
        elif score < 0.66:
            level = "medium"
        else:
            level = "high"
        return {"risk_score": score, "level": level}

    def _pnl_by_type(self, agents: Sequence[Any], last_mid: float | None) -> dict[str, float]:
        totals: dict[str, float] = defaultdict(float)
        mark = 0.0 if last_mid is None else float(last_mid)
        for agent in agents:
            capital = float(getattr(agent, "capital", self.starting_wealth))
            inventory = float(getattr(agent, "inventory", 0.0))
            pnl = capital + inventory * mark - self.starting_wealth
            totals[_agent_type(agent)] += pnl
        return dict(totals)


def _extract_ticks(run_data: Any) -> Any:
    if isinstance(run_data, Mapping) and "ticks" in run_data:
        return run_data["ticks"]
    return run_data


def _extract_agents(run_data: Any) -> Sequence[Any]:
    if isinstance(run_data, Mapping):
        agents = run_data.get("agents") or run_data.get("population") or []
        return list(agents)
    return []


def _as_tick_frame(ticks: Any) -> pd.DataFrame:
    if ticks is None:
        return pd.DataFrame()
    if isinstance(ticks, pd.DataFrame):
        return ticks
    return pd.DataFrame(list(ticks))


def _series_mean(frame: pd.DataFrame, column: str) -> float:
    if column not in frame.columns or frame.empty:
        return 0.0
    series = pd.to_numeric(frame[column], errors="coerce").dropna()
    if series.empty:
        return 0.0
    return float(series.mean())


def _crash_count(frame: pd.DataFrame) -> int:
    if "crash_flag" not in frame.columns or frame.empty:
        return 0
    flags = pd.to_numeric(frame["crash_flag"], errors="coerce").fillna(0)
    return int((flags.astype(float) != 0).sum())


def _last_mid(frame: pd.DataFrame) -> float | None:
    if "mid_price" not in frame.columns or frame.empty:
        return None
    series = pd.to_numeric(frame["mid_price"], errors="coerce").dropna()
    if series.empty:
        return None
    return float(series.iloc[-1])


def _max_drawdown(frame: pd.DataFrame) -> float:
    if "mid_price" not in frame.columns or frame.empty:
        return 0.0
    prices = pd.to_numeric(frame["mid_price"], errors="coerce").dropna().to_numpy()
    if prices.size == 0:
        return 0.0
    peak = prices[0]
    max_dd = 0.0
    for price in prices:
        peak = max(peak, price)
        if peak > 0:
            max_dd = max(max_dd, (peak - price) / peak)
    return float(max_dd)


def _agent_type(agent: Any) -> str:
    agent_id = getattr(agent, "agent_id", None)
    if isinstance(agent_id, str) and "-" in agent_id:
        return agent_id.rsplit("-", 1)[0]
    name = type(agent).__name__
    return name
