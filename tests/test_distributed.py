"""Distributed scheduler, load balancer, aggregator, and RLlib PPO wiring."""

from __future__ import annotations

import os
from pathlib import Path

import gymnasium as gym
import pandas as pd
import pytest
import ray
from gymnasium.envs.registration import registry as gym_registry
from ray.air.config import CheckpointConfig

from src.distributed import (
    LOB_ENV_ID,
    ResultAggregator,
    build_ppo_config,
    execute_run,
    register_lob_env,
    run_scenario_batch,
)
from src.sim import SimulationConfig

_REPO_ROOT = Path(__file__).resolve().parents[1]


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
        "market_duration": 4,
        "volatility_threshold": 0.05,
        "seed": 1,
    }
    payload.update(overrides)
    return SimulationConfig.model_validate(payload)


def _ensure_repo_pythonpath() -> str:
    pythonpath = os.environ.get("PYTHONPATH", "")
    root = str(_REPO_ROOT)
    parts = [p for p in pythonpath.split(os.pathsep) if p]
    if root not in parts:
        pythonpath = os.pathsep.join([root, *parts]) if parts else root
        os.environ["PYTHONPATH"] = pythonpath
    return pythonpath


@pytest.fixture
def ray_local():
    pythonpath = _ensure_repo_pythonpath()
    if ray.is_initialized():
        ray.shutdown()
    init_kwargs = {
        "num_cpus": 2,
        "ignore_reinit_error": True,
        "include_dashboard": False,
        "runtime_env": {"env_vars": {"PYTHONPATH": pythonpath}},
    }
    # Spec asks for local_mode=True; Ray 2.58 raises and a 2-CPU cluster is used.
    try:
        ray.init(local_mode=True, **init_kwargs)
    except RuntimeError:
        ray.init(**init_kwargs)
    try:
        yield
    finally:
        if ray.is_initialized():
            ray.shutdown()


def test_aggregate_two_tiny_scenarios(ray_local, tmp_path: Path) -> None:
    configs = [
        tiny_config(seed=11),
        tiny_config(seed=22),
    ]
    run_ids = ["run_seed_11", "run_seed_22"]
    results = run_scenario_batch(
        configs,
        output_root=tmp_path,
        num_workers=2,
        run_ids=run_ids,
    )
    assert {item["run_id"] for item in results} == set(run_ids)

    combined_dir = tmp_path / "aggregated"
    dataset = ResultAggregator().collect(results, output_dir=combined_dir)

    present = set(dataset.ticks["run_id"].astype(str).unique())
    assert present == set(run_ids)
    assert set(dataset.metrics) == set(run_ids)
    assert set(dataset.run_ids) == set(run_ids)
    assert len(dataset.ticks) == 8
    assert (tmp_path / "run_seed_11" / "ticks.csv").is_file()
    assert (tmp_path / "run_seed_22" / "ticks.csv").is_file()
    assert combined_dir.joinpath("ticks.csv").is_file()
    written = pd.read_csv(combined_dir / "ticks.csv")
    assert set(written["run_id"].astype(str).unique()) == set(run_ids)


def test_execute_run_retries_twice() -> None:
    options = getattr(execute_run, "_default_options", {}) or {}
    assert int(options.get("max_retries", -1)) == 2


def test_rllib_ppo_config_registers_env_and_checkpoints() -> None:
    register_lob_env()
    assert LOB_ENV_ID in gym_registry
    assert LOB_ENV_ID in gym.envs.registry
    config = build_ppo_config(num_env_runners=0, checkpoint_frequency=3)
    assert config.env == LOB_ENV_ID
    assert config.num_env_runners == 0
    assert isinstance(config.checkpoint_config, CheckpointConfig)
    assert config.checkpoint_config.checkpoint_frequency == 3
    assert config.checkpoint_config.checkpoint_at_end is True
