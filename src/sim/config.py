"""Pydantic simulation config, loadable from YAML (and JSON) under config/."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

AGENT_MIX_KEYS = frozenset(
    {
        "market_maker",
        "momentum",
        "liquidity",
        "noise",
        "institutional",
    }
)


class SimulationConfig(BaseModel):
    """Scenario parameters for one simulation run."""

    model_config = ConfigDict(extra="forbid")

    num_agents: int = Field(gt=0)
    agent_mix: dict[str, int]
    market_duration: int = Field(gt=0, description="Simulation length in ticks")
    volatility_threshold: float = Field(ge=0.0)
    seed: int

    @field_validator("agent_mix")
    @classmethod
    def _agent_mix_keys_and_counts(cls, value: dict[str, int]) -> dict[str, int]:
        if not value:
            raise ValueError("agent_mix must not be empty")
        unknown = sorted(set(value) - AGENT_MIX_KEYS)
        if unknown:
            allowed = ", ".join(sorted(AGENT_MIX_KEYS))
            raise ValueError(
                f"unknown agent_mix keys: {unknown}; allowed: {allowed}"
            )
        for name, count in value.items():
            if count < 0:
                raise ValueError(f"agent_mix[{name!r}] cannot be negative")
        return value

    @model_validator(mode="after")
    def _mix_matches_num_agents(self) -> SimulationConfig:
        total = sum(self.agent_mix.values())
        if total != self.num_agents:
            raise ValueError(
                f"sum(agent_mix)={total} does not match num_agents={self.num_agents}"
            )
        return self

    @classmethod
    def from_yaml(cls, path: str | Path) -> SimulationConfig:
        """Load and validate a YAML scenario file."""
        return cls.from_file(path)

    @classmethod
    def from_file(cls, path: str | Path) -> SimulationConfig:
        """Load YAML (``.yaml``/``.yml``) or JSON (``.json``) into a config."""
        file_path = Path(path)
        raw = file_path.read_text(encoding="utf-8")
        suffix = file_path.suffix.lower()
        data: Any
        if suffix in {".yaml", ".yml"}:
            data = yaml.safe_load(raw)
        elif suffix == ".json":
            data = json.loads(raw)
        else:
            raise ValueError(f"unsupported config suffix {suffix!r}: {file_path}")
        if not isinstance(data, dict):
            raise ValueError(f"config must be a mapping: {file_path}")
        return cls.model_validate(data)
