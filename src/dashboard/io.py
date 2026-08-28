"""Filesystem helpers for the Streamlit dashboard: scenarios, runs, ticks."""

from __future__ import annotations

import json
from io import StringIO
from pathlib import Path
from typing import Any

import pandas as pd

from src.sim.config import SimulationConfig
from src.sim.controller import TICK_COLUMNS

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = REPO_ROOT / "config" / "default_scenario.yaml"
SCENARIOS_DIR = REPO_ROOT / "config" / "scenarios"
RUNS_DIR = REPO_ROOT / "data" / "runs"
MODELS_DIR = REPO_ROOT / "data" / "models"

NONE_SCENARIO = "(none)"

MIX_ORDER = (
    "market_maker",
    "momentum",
    "liquidity",
    "noise",
    "institutional",
)
MIX_LABELS = {
    "market_maker": "Market makers",
    "momentum": "Momentum traders",
    "liquidity": "Liquidity traders",
    "noise": "Noise traders",
    "institutional": "Institutional traders",
}

LIVE_SERIES = (
    "mid_price",
    "spread",
    "liquidity_index",
    "volatility",
)
LIVE_TITLES = {
    "mid_price": "Mid-price",
    "spread": "Spread",
    "liquidity_index": "Liquidity index",
    "volatility": "Volatility",
}

STATUS_FILENAME = "status.json"
META_FILENAME = "run_meta.json"


def default_config() -> SimulationConfig:
    """Load ``config/default_scenario.yaml`` (fallback to a tiny in-code mix)."""
    if DEFAULT_CONFIG_PATH.is_file():
        return SimulationConfig.from_file(DEFAULT_CONFIG_PATH)
    return SimulationConfig(
        num_agents=50,
        agent_mix={
            "market_maker": 10,
            "momentum": 10,
            "liquidity": 10,
            "noise": 15,
            "institutional": 5,
        },
        market_duration=500,
        volatility_threshold=0.05,
        seed=42,
    )


def list_scenarios(directory: str | Path | None = None) -> list[str]:
    """Stem names of YAML/JSON files under ``config/scenarios/``."""
    root = Path(directory) if directory is not None else SCENARIOS_DIR
    if not root.is_dir():
        return []
    names: list[str] = []
    for path in sorted(root.iterdir()):
        if path.suffix.lower() in {".yaml", ".yml", ".json"} and path.is_file():
            names.append(path.stem)
    return names


def list_policy_checkpoints(directory: str | Path | None = None) -> list[str]:
    """Relative paths of SB3 ``.zip`` checkpoints under ``data/models/``."""
    root = Path(directory) if directory is not None else MODELS_DIR
    if not root.is_dir():
        return []
    found: list[str] = []
    for path in sorted(root.glob("*.zip")):
        try:
            found.append(str(path.resolve().relative_to(REPO_ROOT)))
        except ValueError:
            found.append(str(path))
    return found


def list_run_ids(output_root: str | Path | None = None) -> list[str]:
    """Run directory names that already contain ``ticks.csv`` (newest first)."""
    root = Path(output_root) if output_root is not None else RUNS_DIR
    if not root.is_dir():
        return []
    runs: list[tuple[float, str]] = []
    for path in root.iterdir():
        ticks = path / "ticks.csv"
        if path.is_dir() and ticks.is_file():
            runs.append((ticks.stat().st_mtime, path.name))
    runs.sort(reverse=True)
    return [name for _, name in runs]


def run_dir(run_id: str, output_root: str | Path | None = None) -> Path:
    root = Path(output_root) if output_root is not None else RUNS_DIR
    return root / run_id


def read_ticks(path: str | Path) -> pd.DataFrame:
    """Read a tick CSV, dropping a trailing partial line if a writer is mid-flush."""
    file_path = Path(path)
    empty = pd.DataFrame(columns=list(TICK_COLUMNS))
    if not file_path.is_file() or file_path.stat().st_size == 0:
        return empty
    try:
        frame = pd.read_csv(file_path)
    except (pd.errors.EmptyDataError, pd.errors.ParserError, OSError):
        try:
            text = file_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return empty
        lines = [line for line in text.splitlines() if line.strip()]
        if len(lines) < 2:
            return empty
        try:
            frame = pd.read_csv(StringIO("\n".join(lines[:-1]) + "\n"))
        except (pd.errors.EmptyDataError, pd.errors.ParserError):
            return empty
    if frame.empty:
        return empty
    return frame


def read_status(directory: str | Path) -> dict[str, Any]:
    path = Path(directory) / STATUS_FILENAME
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def write_status(directory: str | Path, payload: dict[str, Any]) -> Path:
    dest = Path(directory)
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / STATUS_FILENAME
    existing = read_status(dest)
    existing.update(payload)
    path.write_text(json.dumps(existing, indent=2, default=str), encoding="utf-8")
    return path


def read_run_meta(directory: str | Path) -> dict[str, Any]:
    path = Path(directory) / META_FILENAME
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def write_run_meta(directory: str | Path, payload: dict[str, Any]) -> Path:
    dest = Path(directory)
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / META_FILENAME
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    return path


def resolve_policy_path(raw: str | None) -> Path | None:
    if not raw:
        return None
    path = Path(raw)
    if path.is_file():
        return path
    candidate = REPO_ROOT / path
    if candidate.is_file():
        return candidate
    raise FileNotFoundError(f"policy checkpoint not found: {raw}")
