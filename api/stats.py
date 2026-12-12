"""Small, dependency-free statistics helpers used during ingestion.

Mirrored by ``frontend/src/data/stats.ts``; both are tested against the same values.
"""
from __future__ import annotations

import math
import statistics
from typing import Sequence

Z_95 = 1.959963984540054


def wilson_interval(k: int, n: int, z: float = Z_95) -> tuple[float, float]:
    """Wilson score interval for k successes in n trials (clamped to [0, 1])."""
    if n <= 0:
        raise ValueError("n must be positive")
    if not 0 <= k <= n:
        raise ValueError(f"k={k} outside [0, n={n}]")
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def infer_k(p: float, n: int, tol: float = 1e-6) -> int:
    """Recover the integer count k from a probability p = k/n, or raise."""
    k = round(p * n)
    if abs(p * n - k) > tol * max(1, n):
        raise ValueError(f"collapse_prob={p} is not k/n for n={n} (p*n={p * n})")
    return int(k)


def mean(xs: Sequence[float]) -> float:
    return float(statistics.fmean(xs))


def sample_sd(xs: Sequence[float]) -> float:
    return float(statistics.stdev(xs)) if len(xs) > 1 else 0.0


def population_sd(xs: Sequence[float]) -> float:
    return float(statistics.pstdev(xs)) if xs else 0.0


def median(xs: Sequence[float]) -> float:
    return float(statistics.median(xs))


def close(a: float, b: float, rel: float = 1e-9, abs_: float = 1e-12) -> bool:
    return abs(a - b) <= max(abs_, rel * max(abs(a), abs(b)))
