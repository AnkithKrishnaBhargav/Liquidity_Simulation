"""Shared job queue: workers pull the next pending run when they finish."""

from __future__ import annotations

from collections import deque
from typing import Any

import ray

_ACTOR_OPTIONS = {
    "max_restarts": 2,
    "max_task_retries": 2,
    "num_cpus": 0,
}


@ray.remote(**_ACTOR_OPTIONS)
class LoadBalancer:
    """Dynamic assignment: each idle worker pulls one pending job."""

    def __init__(self, jobs: list[dict[str, Any]]) -> None:
        self._pending: deque[dict[str, Any]] = deque(jobs)
        self._completed = 0

    def pull(self) -> dict[str, Any] | None:
        """Return the next pending run, or ``None`` when the queue is empty."""
        if not self._pending:
            return None
        return self._pending.popleft()

    def pending_count(self) -> int:
        return len(self._pending)

    def mark_completed(self) -> int:
        self._completed += 1
        return self._completed
