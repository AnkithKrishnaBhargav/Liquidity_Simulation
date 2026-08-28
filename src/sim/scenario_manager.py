"""Load named shock scenarios and fire them from the simulation loop."""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.shocks.market_shock import MarketShock

from .config import SimulationConfig

logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_SCENARIOS_DIR = _REPO_ROOT / "config" / "scenarios"

_TICK_RE = re.compile(r"^\s*at\s+tick\s+(\d+)\s*$", re.IGNORECASE)
_VOL_RE = re.compile(
    r"^\s*if\s+volatility\s*>\s*([0-9]*\.?[0-9]+)\s*$",
    re.IGNORECASE,
)


class TriggerCondition(BaseModel):
    """When to inject the scenario's shock during the tick loop."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["tick", "volatility"]
    at_tick: int | None = Field(default=None, ge=1)
    volatility_gt: float | None = Field(default=None, ge=0.0)

    def matches(self, tick: int, volatility: float) -> bool:
        if self.kind == "tick":
            return self.at_tick is not None and tick == self.at_tick
        return self.volatility_gt is not None and volatility > self.volatility_gt


def parse_trigger(raw: str | dict[str, Any] | TriggerCondition) -> TriggerCondition:
    """Parse ``'at tick 200'`` / ``'if volatility > X'`` or a mapping."""
    if isinstance(raw, TriggerCondition):
        return raw
    if isinstance(raw, dict):
        return TriggerCondition.model_validate(raw)
    if not isinstance(raw, str):
        raise TypeError(f"trigger must be a string or mapping, got {type(raw)!r}")

    tick_match = _TICK_RE.match(raw)
    if tick_match:
        return TriggerCondition(kind="tick", at_tick=int(tick_match.group(1)))
    vol_match = _VOL_RE.match(raw)
    if vol_match:
        return TriggerCondition(kind="volatility", volatility_gt=float(vol_match.group(1)))
    raise ValueError(
        f"unrecognized trigger {raw!r}; expected 'at tick N' or 'if volatility > X'"
    )


class ScenarioSpec(BaseModel):
    """One named shock plus optional ``SimulationConfig`` overrides."""

    model_config = ConfigDict(extra="forbid")

    name: str
    shock_type: Literal[
        "sell_shock",
        "liquidity_freeze",
        "volatility_spike",
        "market_panic",
    ]
    shock_intensity: float = Field(ge=0.0)
    trigger: TriggerCondition
    freeze_ticks: int = Field(default=10, ge=1)
    simulation: SimulationConfig | None = None

    @field_validator("trigger", mode="before")
    @classmethod
    def _coerce_trigger(cls, value: Any) -> Any:
        if isinstance(value, (str, dict, TriggerCondition)):
            return parse_trigger(value)
        return value

    @classmethod
    def from_file(cls, path: str | Path) -> ScenarioSpec:
        file_path = Path(path)
        raw = file_path.read_text(encoding="utf-8")
        suffix = file_path.suffix.lower()
        if suffix in {".yaml", ".yml"}:
            data = yaml.safe_load(raw)
        elif suffix == ".json":
            data = json.loads(raw)
        else:
            raise ValueError(f"unsupported scenario suffix {suffix!r}: {file_path}")
        if not isinstance(data, dict):
            raise ValueError(f"scenario must be a mapping: {file_path}")
        return cls.model_validate(data)

    @classmethod
    def from_name(cls, name: str, directory: str | Path) -> ScenarioSpec:
        directory = Path(directory)
        stem = name
        for suffix in (".yaml", ".yml", ".json"):
            if name.endswith(suffix):
                stem = name[: -len(suffix)]
                break
        candidates = [
            directory / f"{stem}.yaml",
            directory / f"{stem}.yml",
            directory / f"{stem}.json",
            directory / name,
        ]
        for path in candidates:
            if path.is_file():
                return cls.from_file(path)
        raise FileNotFoundError(
            f"scenario not found: {name!r} (looked in {directory})"
        )


class ScenarioManager:
    """Map a scenario name + trigger onto ``MarketShock.inject_shock``."""

    def __init__(self, scenarios_dir: str | Path | None = None) -> None:
        self.scenarios_dir = Path(scenarios_dir) if scenarios_dir else _DEFAULT_SCENARIOS_DIR
        self.active: ScenarioSpec | None = None
        self.shock: MarketShock | None = None
        self._fired = False
        self.last_trigger_eval: dict[str, Any] | None = None

    def load_scenario(self, name: str) -> ScenarioSpec:
        """Load ``config/scenarios/<name>.yaml`` (or json) and arm its trigger."""
        spec = ScenarioSpec.from_name(name, self.scenarios_dir)
        return self._arm(spec)

    def switch_scenario(self, name: str) -> ScenarioSpec:
        """Replace the active scenario and reset the one-shot trigger."""
        spec = self.load_scenario(name)
        trigger = spec.trigger
        expected_tick = trigger.at_tick if trigger.kind == "tick" else None
        logger.info(
            "switch_scenario name=%s shock=%s intensity=%.4f trigger_kind=%s "
            "at_tick=%s (tick triggers match CSV tick via time_step+1)",
            spec.name,
            spec.shock_type,
            spec.shock_intensity,
            trigger.kind,
            expected_tick,
        )
        return spec

    def maybe_inject(self, market_env: Any, agents: Sequence[Any] | None = None) -> bool:
        """If the active trigger matches this tick, inject once and return True.

        Tick triggers fire on the upcoming logged tick (``time_step + 1``),
        matching ``at tick N`` to CSV row ``tick == N``. Volatility triggers
        use the current ``market_env.volatility``. ``sell_shock`` then
        continues for ``freeze_ticks`` (remaining countdown on the env)
        so MM re-quotes cannot heal the book on the next tick.
        """
        if self.active is None or self.shock is None:
            return False

        remaining = int(getattr(market_env, "sell_shock_remaining", 0) or 0)
        if remaining > 0 and self.active.shock_type == "sell_shock":
            if agents is not None:
                self.shock.bind_agents(agents)
            logger.info(
                "sell_shock continuation remaining=%s time_step=%s",
                remaining,
                getattr(market_env, "time_step", None),
            )
            self.shock.inject_shock(market_env, "sell_shock")
            return True

        if self._fired:
            if self.active.shock_type == "sell_shock":
                self.shock.decay_sell_pressure(market_env)
            return False

        clock = int(getattr(market_env, "time_step", 0) or 0)
        volatility = float(getattr(market_env, "volatility", 0.0) or 0.0)
        # Phase 5: tick triggers match the upcoming logged CSV tick.
        # inject runs before simulation_tick() increments time_step, so
        # tick_for_match = time_step + 1. A raw time_step == at_tick compare
        # would fire one logged tick late (or miss a last-tick trigger).
        tick_for_match = clock + 1 if self.active.trigger.kind == "tick" else clock
        matched = self.active.trigger.matches(tick_for_match, volatility)
        self.last_trigger_eval = {
            "time_step": clock,
            "tick_for_match": tick_for_match,
            "at_tick": self.active.trigger.at_tick,
            "kind": self.active.trigger.kind,
            "volatility": volatility,
            "matches": matched,
        }
        if not matched:
            return False

        if self.active.trigger.kind == "tick":
            expected = self.active.trigger.at_tick
            logger.info(
                "trigger matched: time_step=%s tick_for_match=%s expected at_tick=%s "
                "shock=%s (off-by-one map is time_step+1)",
                clock,
                tick_for_match,
                expected,
                self.active.shock_type,
            )
            assert tick_for_match == expected, (
                f"tick trigger off-by-one: time_step={clock} mapped to "
                f"{tick_for_match}, expected at_tick={expected}"
            )

        if agents is not None:
            self.shock.bind_agents(agents)
        self.shock.inject_shock(market_env, self.active.shock_type)
        self._fired = True
        return True

    def _arm(self, spec: ScenarioSpec) -> ScenarioSpec:
        self.active = spec
        self._fired = False
        self.last_trigger_eval = None
        self.shock = MarketShock(
            shock_intensity=spec.shock_intensity,
            freeze_ticks=spec.freeze_ticks,
        )
        trigger = spec.trigger
        logger.info(
            "armed scenario=%s shock=%s intensity=%.4f trigger=%s at_tick=%s "
            "(tick match uses time_step+1 so CSV tick == at_tick)",
            spec.name,
            spec.shock_type,
            spec.shock_intensity,
            trigger.kind,
            trigger.at_tick,
        )
        return spec
