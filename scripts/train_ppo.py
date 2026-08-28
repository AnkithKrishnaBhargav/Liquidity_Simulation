"""Train Stable-Baselines3 PPO on LOBTradingEnv and save a checkpoint."""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch
from stable_baselines3 import PPO

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.rl import LOBTradingEnv  # noqa: E402

_MODELS_DIR = _REPO_ROOT / "data" / "models"
_TB_DIR = _REPO_ROOT / "data" / "tb_logs"


def _device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train PPO on LOBTradingEnv.")
    parser.add_argument(
        "--timesteps",
        type=int,
        default=10_000,
        help="Total PPO training timesteps",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--n-steps",
        type=int,
        default=2048,
        help="Rollout length per PPO update",
    )
    args = parser.parse_args(argv)
    if args.timesteps < 1:
        parser.error("--timesteps must be positive")

    _MODELS_DIR.mkdir(parents=True, exist_ok=True)
    _TB_DIR.mkdir(parents=True, exist_ok=True)

    device = _device()
    n_steps = min(max(args.n_steps, 2), max(args.timesteps, 2))
    batch_size = min(64, n_steps)
    env = LOBTradingEnv()
    model = PPO(
        "MlpPolicy",
        env,
        verbose=1,
        seed=args.seed,
        device=device,
        n_steps=n_steps,
        batch_size=batch_size,
        tensorboard_log=str(_TB_DIR),
    )
    model.learn(total_timesteps=args.timesteps, tb_log_name="ppo")

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    path = _MODELS_DIR / f"ppo_{stamp}.zip"
    model.save(str(path))
    print(f"device={device}")
    print(f"saved {path}")
    print(f"tensorboard logs {_TB_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
