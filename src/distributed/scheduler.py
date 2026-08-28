"""ScenarioScheduler and ComputeNode Ray actors for batched simulation runs."""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any
from uuid import uuid4

import ray

from src.distributed.load_balancer import LoadBalancer
from src.distributed.retry import remote_with_retries
from src.sim import SimulationConfig, SimulationController

_ACTOR_OPTIONS = {
    "max_restarts": 2,
    "max_task_retries": 2,
    "num_cpus": 0,
}


def run_simulation_job(job: dict[str, Any]) -> dict[str, Any]:
    """Execute one ``SimulationConfig`` via ``SimulationController``."""
    config = SimulationConfig.model_validate(job["config"])
    run_id = str(job["run_id"])
    output_root = Path(job["output_root"])
    scenario = job.get("scenario")
    controller = SimulationController(
        run_id=run_id,
        output_root=output_root,
        scenario=scenario,
    )
    controller.initialize_simulation(config)
    ticks_path = controller.start_simulation()
    metrics = controller.last_metrics or {}
    run_dir = Path(controller.run_dir)
    metrics_path = run_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, default=str), encoding="utf-8")
    return {
        "run_id": run_id,
        "ticks_path": str(ticks_path),
        "metrics_path": str(metrics_path),
        "metrics": metrics,
        "seed": config.seed,
    }


@remote_with_retries
def execute_run(job: dict[str, Any]) -> dict[str, Any]:
    """Retryable Ray task (``max_retries=2``) wrapping one simulation run."""
    return run_simulation_job(job)


@ray.remote(**_ACTOR_OPTIONS)
class ComputeNode:
    """Ray actor wrapping ``SimulationController`` for one worker process."""

    def run_job(self, job: dict[str, Any]) -> dict[str, Any]:
        """Run a single scenario/seed and return ticks/metrics paths."""
        return run_simulation_job(job)

    def drain(self, balancer: Any) -> list[dict[str, Any]]:
        """Pull jobs from the shared ``LoadBalancer`` until the queue is empty."""
        results: list[dict[str, Any]] = []
        while True:
            job = ray.get(balancer.pull.remote())
            if job is None:
                break
            results.append(self.run_job(job))
        return results


@ray.remote(**_ACTOR_OPTIONS)
class ScenarioScheduler:
    """Assign a batch of ``SimulationConfig`` runs to available ComputeNodes."""

    def __init__(
        self,
        num_workers: int | None = None,
        output_root: str | None = None,
    ) -> None:
        requested = num_workers if num_workers is not None else _cpu_count()
        self._num_workers = max(1, int(requested))
        self._output_root = output_root
        self._nodes = [ComputeNode.remote() for _ in range(self._num_workers)]

    def submit(self, jobs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Enqueue jobs and wait until every worker has drained the queue."""
        if not jobs:
            return []
        prepared: list[dict[str, Any]] = []
        for job in jobs:
            item = dict(job)
            if self._output_root is not None:
                item.setdefault("output_root", self._output_root)
            prepared.append(item)
        balancer = LoadBalancer.remote(prepared)
        n_workers = min(self._num_workers, len(prepared))
        futures = [self._nodes[i].drain.remote(balancer) for i in range(n_workers)]
        nested = ray.get(futures)
        results: list[dict[str, Any]] = []
        for group in nested:
            results.extend(group)
        return results


def available_worker_count(requested: int | None = None) -> int:
    """Worker actors to launch: ``requested`` or available Ray CPUs."""
    if requested is not None:
        return max(1, int(requested))
    return max(1, _cpu_count())


def build_jobs(
    configs: Sequence[SimulationConfig | dict[str, Any]],
    *,
    output_root: str | Path,
    run_ids: Sequence[str] | None = None,
    scenarios: Sequence[str | None] | None = None,
) -> list[dict[str, Any]]:
    """Serialize configs into LoadBalancer job payloads."""
    jobs: list[dict[str, Any]] = []
    root = str(output_root)
    for index, config in enumerate(configs):
        payload = (
            config.model_dump()
            if isinstance(config, SimulationConfig)
            else dict(config)
        )
        run_id = (
            str(run_ids[index])
            if run_ids is not None and index < len(run_ids)
            else f"run_{payload.get('seed', index)}_{uuid4().hex[:6]}"
        )
        scenario = None
        if scenarios is not None and index < len(scenarios):
            scenario = scenarios[index]
        jobs.append(
            {
                "config": payload,
                "run_id": run_id,
                "output_root": root,
                "scenario": scenario,
            }
        )
    return jobs


def run_scenario_batch(
    configs: Sequence[SimulationConfig | dict[str, Any]],
    *,
    output_root: str | Path,
    num_workers: int | None = None,
    run_ids: Sequence[str] | None = None,
    scenarios: Sequence[str | None] | None = None,
) -> list[dict[str, Any]]:
    """Driver helper: create a ``ScenarioScheduler`` actor, submit, wait."""
    jobs = build_jobs(
        configs,
        output_root=output_root,
        run_ids=run_ids,
        scenarios=scenarios,
    )
    workers = min(len(jobs), available_worker_count(num_workers)) if jobs else 1
    scheduler = ScenarioScheduler.remote(
        num_workers=workers,
        output_root=str(output_root),
    )
    return ray.get(scheduler.submit.remote(jobs))


def _cpu_count() -> int:
    try:
        if ray.is_initialized():
            cpus = ray.available_resources().get("CPU", 1)
            return max(1, int(cpus))
    except Exception:
        pass
    return max(1, int(os.cpu_count() or 1))
