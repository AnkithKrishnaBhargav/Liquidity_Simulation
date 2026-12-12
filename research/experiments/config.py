"""
Central Experiment Configuration & Provenance Framework
Major Project: Multi-Agent Simulation of Systemic Liquidity Crises
Department of Machine Learning / BMS College of Engineering
"""

import os
import json
import time
import subprocess
from dataclasses import dataclass, field, asdict
from typing import Dict, Any, List, Optional
from datetime import datetime, timezone

def get_git_commit_hash() -> str:
    """Retrieves current git commit hash if in a git repository."""
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            cwd=os.path.dirname(os.path.abspath(__file__))
        )
        return res.stdout.strip()
    except Exception:
        return "git-commit-unavailable"

@dataclass
class ExperimentConfig:
    experiment_id: str
    scenario: str
    random_seed: int = 42
    shock_intensity: float = 2.0
    shock_injection_tick: int = 40
    market_maker_count: int = 5
    noise_trader_count: int = 100
    momentum_trader_count: int = 20
    liquidity_trader_count: int = 15
    institutional_trader_count: int = 2
    initial_mid_price: float = 10000.0  # In fixed-point cents ($100.00)
    initial_bid_depth: int = 500
    initial_ask_depth: int = 500
    simulation_duration: int = 100
    rl_checkpoint: Optional[str] = "data/results/research/best_research_ppo.pt"
    software_version: str = "1.0.0-research-audited"
    git_commit_hash: str = field(default_factory=get_git_commit_hash)
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    metadata: Dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        """Validates configuration bounds and consistency."""
        valid_scenarios = {"BASELINE", "SELL_SHOCK", "LIQUIDITY_FREEZE", "VOLATILITY_SPIKE", "MARKET_PANIC"}
        if self.scenario not in valid_scenarios:
            raise ValueError(f"Invalid scenario '{self.scenario}'. Must be one of {valid_scenarios}")
        if self.market_maker_count < 1:
            raise ValueError(f"Market maker count must be >= 1, got {self.market_maker_count}")
        if self.simulation_duration <= self.shock_injection_tick:
            raise ValueError(f"Simulation duration ({self.simulation_duration}) must exceed shock tick ({self.shock_injection_tick})")
        if self.shock_intensity < 0.0:
            raise ValueError(f"Shock intensity must be >= 0.0, got {self.shock_intensity}")
        if self.initial_mid_price <= 0.0:
            raise ValueError(f"Initial price must be > 0.0, got {self.initial_mid_price}")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def save_json(self, filepath: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        with open(filepath, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load_json(cls, filepath: str) -> "ExperimentConfig":
        with open(filepath, "r") as f:
            data = json.load(f)
        return cls(**data)


@dataclass
class ExperimentManifest:
    manifest_id: str
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    git_commit: str = field(default_factory=get_git_commit_hash)
    experiments: List[Dict[str, Any]] = field(default_factory=list)
    artifacts: Dict[str, str] = field(default_factory=dict)
    summary_metrics: Dict[str, Any] = field(default_factory=dict)

    def add_experiment(self, config: ExperimentConfig, status: str = "COMPLETED", metrics: Optional[Dict[str, Any]] = None):
        exp_entry = {
            "config": config.to_dict(),
            "status": status,
            "metrics": metrics or {}
        }
        self.experiments.append(exp_entry)

    def register_artifact(self, name: str, relative_path: str):
        self.artifacts[name] = relative_path

    def save_manifest(self, filepath: str):
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        with open(filepath, "w") as f:
            json.dump(asdict(self), f, indent=2)
