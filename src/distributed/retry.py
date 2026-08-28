"""Retry wrapper around Ray remote calls."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, TypeVar

import ray

DEFAULT_MAX_RETRIES = 2

F = TypeVar("F", bound=Callable[..., Any])


def remote_with_retries(fn: F | None = None, **kwargs: Any):
    """``ray.remote(max_retries=2)`` wrapper for task-style remote calls.

    Use as ``@remote_with_retries`` or ``@remote_with_retries(num_cpus=1)``.
    Actor classes should use ``max_restarts`` / ``max_task_retries`` instead —
    ``max_retries`` is a remote-function option.
    """
    kwargs.setdefault("max_retries", DEFAULT_MAX_RETRIES)

    def decorator(func: F):
        return ray.remote(**kwargs)(func)

    if fn is not None:
        return decorator(fn)
    return decorator
