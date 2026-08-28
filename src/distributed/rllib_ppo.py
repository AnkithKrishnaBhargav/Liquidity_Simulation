"""Distributed PPO via RLlib (``PPOConfig``), separate from the SB3 local path."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import gymnasium as gym
import torch
from gymnasium.envs.registration import registry as gym_registry
from ray.air.config import CheckpointConfig
from ray.rllib.algorithms.ppo import PPOConfig
from ray.tune.registry import register_env

from src.rl.env import LOBTradingEnv

LOB_ENV_ID = "LOBTradingEnv-v0"
DEFAULT_CHECKPOINT_FREQUENCY = 5

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_CHECKPOINT_ROOT = _REPO_ROOT / "data" / "models"


def _make_lob_env(env_config: dict[str, Any] | None = None) -> LOBTradingEnv:
    """RLlib env-registry creator; strips EnvContext bookkeeping keys."""
    kwargs: dict[str, Any] = {}
    if env_config:
        for key in ("max_episode_steps", "seed_orders", "order_size", "limit_offset"):
            if key in env_config:
                kwargs[key] = env_config[key]
    return LOBTradingEnv(**kwargs)


def register_lob_env() -> str:
    """Register ``LOBTradingEnv`` with Gymnasium and RLlib's env registry."""
    if LOB_ENV_ID not in gym_registry:
        gym.register(id=LOB_ENV_ID, entry_point="src.rl.env:LOBTradingEnv")
    register_env(LOB_ENV_ID, _make_lob_env)
    return LOB_ENV_ID


def available_cpu_count() -> int:
    """CPUs visible to this Ray session, else ``os.cpu_count()``."""
    try:
        import ray

        if ray.is_initialized():
            cpus = ray.available_resources().get("CPU", 1)
            return max(1, int(cpus))
    except Exception:
        pass
    return max(1, int(os.cpu_count() or 1))


def scale_num_env_runners(requested: int | None = None) -> int:
    """``num_env_runners`` scaled to available CPUs (leave one for the learner)."""
    cpus = available_cpu_count()
    if requested is not None:
        return max(0, min(int(requested), max(cpus - 1, 0)))
    return max(0, cpus - 1)


def build_ppo_config(
    *,
    num_env_runners: int | None = None,
    checkpoint_frequency: int = DEFAULT_CHECKPOINT_FREQUENCY,
    env_config: dict[str, Any] | None = None,
    seed: int | None = None,
) -> PPOConfig:
    """Build an RLlib ``PPOConfig`` for ``LOBTradingEnv``.

    ``checkpoint_config`` is attached for fault-tolerant saves every ``K``
    training iterations. GPU is used when ``torch.cuda.is_available()``.
    """
    register_lob_env()
    runners = scale_num_env_runners(num_env_runners)
    use_gpu = torch.cuda.is_available()
    config = (
        PPOConfig()
        .environment(env=LOB_ENV_ID, env_config=env_config or {})
        .env_runners(num_env_runners=runners)
        .framework("torch")
        .learners(num_gpus_per_learner=1 if use_gpu else 0)
        .checkpointing(export_native_model_files=True)
    )
    if seed is not None:
        config.debugging(seed=seed)
    config.checkpoint_config = CheckpointConfig(
        checkpoint_frequency=max(0, int(checkpoint_frequency)),
        checkpoint_at_end=True,
    )
    return config


def train_rllib_ppo(
    *,
    iterations: int,
    checkpoint_frequency: int = DEFAULT_CHECKPOINT_FREQUENCY,
    checkpoint_dir: str | Path | None = None,
    num_env_runners: int | None = None,
    env_config: dict[str, Any] | None = None,
    seed: int | None = None,
) -> str | None:
    """Run ``iterations`` of RLlib PPO and checkpoint every ``K`` iters.

    Returns the last checkpoint directory, or ``None`` if checkpointing is off.
    """
    if iterations < 1:
        raise ValueError("iterations must be positive")

    config = build_ppo_config(
        num_env_runners=num_env_runners,
        checkpoint_frequency=checkpoint_frequency,
        env_config=env_config,
        seed=seed,
    )
    checkpoint_root = Path(checkpoint_dir) if checkpoint_dir else _DEFAULT_CHECKPOINT_ROOT
    checkpoint_root.mkdir(parents=True, exist_ok=True)

    algo = config.build()
    k = int(config.checkpoint_config.checkpoint_frequency)
    last_path: str | None = None
    try:
        for step in range(1, iterations + 1):
            algo.train()
            if k and step % k == 0:
                last_path = algo.save_to_path(str(checkpoint_root / f"iter_{step:04d}"))
        if config.checkpoint_config.checkpoint_at_end:
            last_path = algo.save_to_path(str(checkpoint_root / "final"))
    finally:
        algo.stop()
    return last_path
