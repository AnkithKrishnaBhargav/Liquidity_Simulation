"""Background SimulationController jobs for the Streamlit Run tab."""

from __future__ import annotations

import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from src.analytics import AnalyticsEngine, MetricsCalculator
from src.dashboard.io import (
    RUNS_DIR,
    read_status,
    resolve_policy_path,
    write_run_meta,
    write_status,
)
from src.sim import SimulationConfig, SimulationController

_JOBS: dict[str, threading.Thread] = {}


def make_run_id(seed: int) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    return f"{stamp}_{seed}_{uuid4().hex[:6]}"


def is_run_active(run_id: str | None, output_root: str | Path | None = None) -> bool:
    if not run_id:
        return False
    thread = _JOBS.get(run_id)
    if thread is not None and thread.is_alive():
        return True
    root = Path(output_root) if output_root is not None else RUNS_DIR
    status = read_status(root / run_id)
    return str(status.get("status") or "") == "running"


def start_run(
    config: SimulationConfig,
    *,
    scenario: str | None = None,
    rl_agents: int = 0,
    policy: str | Path | None = None,
    output_root: str | Path | None = None,
    run_id: str | None = None,
) -> str:
    """Spawn a daemon thread that runs ``SimulationController`` and returns ``run_id``."""
    if rl_agents < 0:
        raise ValueError("rl_agents cannot be negative")
    policy_path = resolve_policy_path(str(policy) if policy else None)
    if rl_agents > 0 and policy_path is None:
        raise ValueError("RL agents require a policy checkpoint")

    root = Path(output_root) if output_root is not None else RUNS_DIR
    root.mkdir(parents=True, exist_ok=True)
    ident = run_id or make_run_id(config.seed)
    dest = root / ident
    dest.mkdir(parents=True, exist_ok=True)

    meta = {
        "run_id": ident,
        "scenario": scenario,
        "rl_agents": int(rl_agents),
        "policy": None if policy_path is None else str(policy_path),
        "config": config.model_dump(),
        "output_root": str(root),
    }
    write_run_meta(dest, meta)
    write_status(
        dest,
        {
            "run_id": ident,
            "status": "running",
            "tick": 0,
            "duration": config.market_duration,
            "error": None,
        },
    )

    payload: dict[str, Any] = {
        "run_id": ident,
        "output_root": root,
        "config": config,
        "scenario": scenario,
        "rl_agents": int(rl_agents),
        "policy": policy_path,
    }
    thread = threading.Thread(
        target=_run_worker,
        args=(payload,),
        name=f"sim-{ident}",
        daemon=True,
    )
    _JOBS[ident] = thread
    thread.start()
    return ident


def _run_worker(payload: dict[str, Any]) -> None:
    run_id = str(payload["run_id"])
    dest = Path(payload["output_root"]) / run_id
    config: SimulationConfig = payload["config"]
    try:
        controller = SimulationController(
            run_id=run_id,
            output_root=payload["output_root"],
            scenario=payload.get("scenario"),
            rl_agents=int(payload.get("rl_agents") or 0),
            policy=payload.get("policy"),
        )
        controller.initialize_simulation(config)
        controller.start_simulation()
        write_status(
            dest,
            {
                "run_id": run_id,
                "status": "done",
                "tick": config.market_duration,
                "duration": config.market_duration,
                "error": None,
            },
        )
    except Exception as exc:  # noqa: BLE001 — surface any worker failure to the UI
        write_status(
            dest,
            {
                "run_id": run_id,
                "status": "error",
                "duration": config.market_duration,
                "error": str(exc),
            },
        )


def comparison_table(
    run_dirs: list[Path],
) -> tuple[Any, list[dict[str, Any]]]:
    """Run AnalyticsEngine over 2+ runs and attach per-run risk scores."""
    engine = AnalyticsEngine()
    analysis = engine.perform_analysis(run_dirs)
    rows = comparison_rows(analysis)
    return analysis, rows


def comparison_rows(analysis: Any) -> list[dict[str, Any]]:
    """One row per run: collapse probability + risk score."""
    collapse = analysis.collapse_probability.get("per_run") or {}
    metrics = analysis.metrics or {}
    calculator = MetricsCalculator()
    ticks = analysis.ticks
    rows: list[dict[str, Any]] = []
    for run_id in analysis.run_ids:
        per = collapse.get(run_id) or {}
        payload = metrics.get(run_id) or {}
        if "risk_score" in payload:
            score = float(payload["risk_score"])
            level = str((payload.get("risk") or {}).get("level") or "")
            if not level:
                level = str(calculator.evaluate_risk(payload)["level"])
        else:
            subset = ticks[ticks["run_id"] == run_id] if "run_id" in ticks.columns else ticks
            computed = calculator.compute_metrics({"ticks": subset})
            score = float(computed["risk_score"])
            level = str(computed["risk"]["level"])
        rows.append(
            {
                "run_id": run_id,
                "n_ticks": int(per.get("n_ticks") or 0),
                "crash_ticks": int(per.get("crash_ticks") or 0),
                "collapse_probability": float(per.get("tick_fraction") or 0.0),
                "crashed": bool(per.get("crashed")),
                "risk_score": score,
                "risk_level": level,
            }
        )
    return rows
