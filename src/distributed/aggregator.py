"""Merge per-node ticks.csv / metrics into one run-level dataset."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from src.sim.controller import TICK_COLUMNS


@dataclass
class AggregatedDataset:
    """Combined ticks and per-run metrics from a batch of ComputeNode results."""

    ticks: pd.DataFrame
    metrics: dict[str, dict[str, Any]] = field(default_factory=dict)
    ticks_path: Path | None = None
    metrics_path: Path | None = None

    @property
    def run_ids(self) -> list[str]:
        if "run_id" in self.ticks.columns:
            return list(dict.fromkeys(self.ticks["run_id"].astype(str).tolist()))
        return list(self.metrics.keys())


class ResultAggregator:
    """Concatenate node-level tick logs and index metrics by ``run_id``."""

    def collect(
        self,
        node_results: list[Any],
        *,
        output_dir: str | Path | None = None,
    ) -> AggregatedDataset:
        """Merge per-node ``ticks.csv`` / metrics into one dataset.

        Each item may be a result dict or a nested list of results (one list
        per worker). Combined ticks include a ``run_id`` column.
        """
        rows: list[pd.DataFrame] = []
        metrics: dict[str, dict[str, Any]] = {}
        for result in _flatten(node_results):
            run_id = str(result.get("run_id", ""))
            frame = _load_ticks(result)
            if "run_id" not in frame.columns:
                frame = frame.copy()
                frame.insert(0, "run_id", run_id)
            rows.append(frame)
            payload = _load_metrics(result)
            if run_id:
                metrics[run_id] = payload

        if rows:
            ticks = pd.concat(rows, ignore_index=True)
        else:
            ticks = pd.DataFrame(columns=["run_id", *TICK_COLUMNS])

        dataset = AggregatedDataset(ticks=ticks, metrics=metrics)
        if output_dir is not None:
            out = Path(output_dir)
            out.mkdir(parents=True, exist_ok=True)
            dataset.ticks_path = out / "ticks.csv"
            dataset.metrics_path = out / "metrics.json"
            dataset.ticks.to_csv(dataset.ticks_path, index=False)
            dataset.metrics_path.write_text(
                json.dumps(metrics, indent=2, default=str),
                encoding="utf-8",
            )
        return dataset


def _flatten(node_results: list[Any]) -> list[dict[str, Any]]:
    flat: list[dict[str, Any]] = []
    for item in node_results:
        if isinstance(item, list):
            flat.extend(_flatten(item))
        elif isinstance(item, dict):
            flat.append(item)
        else:
            raise TypeError(f"unexpected node result type: {type(item)!r}")
    return flat


def _load_ticks(result: dict[str, Any]) -> pd.DataFrame:
    path = result.get("ticks_path")
    if path:
        frame = pd.read_csv(path)
        return frame
    ticks = result.get("ticks")
    if ticks is None:
        return pd.DataFrame(columns=list(TICK_COLUMNS))
    if isinstance(ticks, pd.DataFrame):
        return ticks
    return pd.DataFrame(ticks)


def _load_metrics(result: dict[str, Any]) -> dict[str, Any]:
    if isinstance(result.get("metrics"), dict):
        return result["metrics"]
    path = result.get("metrics_path")
    if path:
        raw = Path(path).read_text(encoding="utf-8")
        data = json.loads(raw)
        if isinstance(data, dict):
            return data
    return {}
