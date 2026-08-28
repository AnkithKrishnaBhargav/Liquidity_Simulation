"""Tests for SimulationConfig and SimulationController."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from src.agents import (
    InstitutionalTrader,
    LiquidityTrader,
    MarketMaker,
    MomentumTrader,
    NoiseTrader,
)
from src.sim import SimulationConfig, SimulationController
from src.sim.controller import TICK_COLUMNS

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SCENARIO = REPO_ROOT / "config" / "default_scenario.yaml"


def tiny_config(**overrides: object) -> SimulationConfig:
    payload: dict[str, object] = {
        "num_agents": 5,
        "agent_mix": {
            "market_maker": 1,
            "momentum": 1,
            "liquidity": 1,
            "noise": 1,
            "institutional": 1,
        },
        "market_duration": 8,
        "volatility_threshold": 0.05,
        "seed": 7,
    }
    payload.update(overrides)
    return SimulationConfig.model_validate(payload)


def test_default_scenario_yaml_loads() -> None:
    config = SimulationConfig.from_yaml(DEFAULT_SCENARIO)
    assert config.num_agents == 50
    assert config.agent_mix == {
        "market_maker": 10,
        "momentum": 10,
        "liquidity": 10,
        "noise": 15,
        "institutional": 5,
    }
    assert config.market_duration == 500
    assert config.volatility_threshold == 0.05
    assert config.seed == 42


def test_agent_mix_must_match_num_agents() -> None:
    with pytest.raises(ValidationError, match="does not match num_agents"):
        tiny_config(num_agents=4)


def test_unknown_agent_mix_key_rejected() -> None:
    with pytest.raises(ValidationError, match="unknown agent_mix keys"):
        tiny_config(
            num_agents=1,
            agent_mix={"market_maker": 1, "hft": 0},
        )


def test_json_round_trip(tmp_path: Path) -> None:
    config = tiny_config()
    path = tmp_path / "scenario.json"
    path.write_text(config.model_dump_json(), encoding="utf-8")
    loaded = SimulationConfig.from_file(path)
    assert loaded == config


def test_initialize_builds_population(tmp_path: Path) -> None:
    config = tiny_config()
    controller = SimulationController(run_id="pop", output_root=tmp_path)
    controller.initialize_simulation(config)
    assert controller.market is not None
    assert len(controller.agents) == 5
    types = {type(agent) for agent in controller.agents}
    assert types == {
        MarketMaker,
        MomentumTrader,
        LiquidityTrader,
        NoiseTrader,
        InstitutionalTrader,
    }


def test_start_writes_tick_csv(tmp_path: Path) -> None:
    config = tiny_config(market_duration=6)
    controller = SimulationController(run_id="ticks", output_root=tmp_path)
    controller.initialize_simulation(config)
    path = controller.start_simulation()
    assert path == tmp_path / "ticks" / "ticks.csv"
    frame = pd.read_csv(path)
    assert list(frame.columns) == list(TICK_COLUMNS)
    assert len(frame) == 6
    assert (frame["tick"] == list(range(1, 7))).all()
    assert controller.market is not None
    assert controller.market.volatility >= 0.0
    assert "liquidity_index" in frame.columns
    assert "volatility" in frame.columns
    assert "crash_flag" in frame.columns
    assert (frame["liquidity_index"] >= 0).all()
    assert set(frame["crash_flag"].unique()).issubset({0, 1})


def test_same_seed_is_deterministic(tmp_path: Path) -> None:
    config = tiny_config(seed=11, market_duration=5)
    first = SimulationController(run_id="a", output_root=tmp_path)
    first.initialize_simulation(config)
    path_a = first.start_simulation()
    second = SimulationController(run_id="b", output_root=tmp_path)
    second.initialize_simulation(config)
    path_b = second.start_simulation()
    left = pd.read_csv(path_a)
    right = pd.read_csv(path_b)
    pd.testing.assert_frame_equal(left, right)


def test_stop_flushes_partial_buffer(tmp_path: Path) -> None:
    config = tiny_config(market_duration=3)
    controller = SimulationController(run_id="stop", output_root=tmp_path)
    controller.initialize_simulation(config)
    controller._run_tick(config.seed)  # noqa: SLF001 — one tick without start()
    path = controller.stop_simulation()
    assert path is not None
    frame = pd.read_csv(path)
    assert len(frame) == 1
    assert frame.loc[0, "tick"] == 1


def test_ticks_csv_appends_each_tick(tmp_path: Path) -> None:
    config = tiny_config(market_duration=3)
    controller = SimulationController(run_id="live", output_root=tmp_path)
    controller.initialize_simulation(config)
    path = tmp_path / "live" / "ticks.csv"
    assert path.is_file()
    assert len(pd.read_csv(path)) == 0
    controller._run_tick(config.seed)  # noqa: SLF001
    frame = pd.read_csv(path)
    assert len(frame) == 1
    assert frame.loc[0, "tick"] == 1


def test_flush_writes_metrics_json(tmp_path: Path) -> None:
    config = tiny_config(market_duration=3)
    controller = SimulationController(run_id="metrics", output_root=tmp_path)
    controller.initialize_simulation(config)
    controller.start_simulation()
    payload = json.loads((tmp_path / "metrics" / "metrics.json").read_text(encoding="utf-8"))
    assert "risk_score" in payload
    assert payload["n_ticks"] == 3


def test_normal_run_not_one_sided_after_startup(tmp_path: Path) -> None:
    """A non-shock run must not log NaN spread / empty bid or ask after startup.

    Seed 42 matches the sell_shock diagnosis run; that tape went one-sided
    at tick 7 (before the shock) because takers ate MM quotes after the
    makers had already acted in the shuffled walk.
    """
    config = SimulationConfig.model_validate(
        {
            "num_agents": 50,
            "agent_mix": {
                "market_maker": 10,
                "momentum": 10,
                "liquidity": 10,
                "noise": 15,
                "institutional": 5,
            },
            "market_duration": 80,
            "volatility_threshold": 0.05,
            "seed": 42,
        }
    )
    controller = SimulationController(run_id="two-sided", output_root=tmp_path)
    controller.initialize_simulation(config)
    path = controller.start_simulation()
    frame = pd.read_csv(path)
    startup = 5
    after = frame.loc[frame["tick"] > startup]
    assert len(after) > 0
    assert after["spread"].notna().all()
    assert np.isfinite(after["spread"].to_numpy(dtype=float)).all()
    assert (after["liquidity_index"] != 1e12).all()
    assert (after["liquidity_index"] > 0).all()
    for raw in after["depth"]:
        depth = json.loads(raw)
        assert depth["bids"], raw
        assert depth["asks"], raw
