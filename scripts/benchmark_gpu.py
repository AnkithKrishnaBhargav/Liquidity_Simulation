"""Wall-clock: batched vs per-agent RL inference, plus CPU vs GPU if CUDA exists."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch
from stable_baselines3 import PPO

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.rl import LOBTradingEnv, select_device  # noqa: E402
from src.sim import SimulationConfig, SimulationController  # noqa: E402

DEFAULT_COUNTS = (10, 100, 500)


def _make_policy(device: str | torch.device) -> PPO:
    """Untrained MlpPolicy with the same obs/action spaces as LOBTradingEnv."""
    env = LOBTradingEnv(max_episode_steps=8)
    n_steps = 4
    return PPO(
        "MlpPolicy",
        env,
        verbose=0,
        device=str(device),
        n_steps=n_steps,
        batch_size=n_steps,
    )


def _place_policy(policy: PPO, device: str | torch.device) -> None:
    policy.policy.to(device)


def _tiny_config(ticks: int, seed: int) -> SimulationConfig:
    return SimulationConfig.model_validate(
        {
            "num_agents": 5,
            "agent_mix": {
                "market_maker": 1,
                "momentum": 1,
                "liquidity": 1,
                "noise": 1,
                "institutional": 1,
            },
            "market_duration": ticks,
            "volatility_threshold": 0.05,
            "seed": seed,
        }
    )


def _time_simulation(
    *,
    n_rl: int,
    ticks: int,
    seed: int,
    policy: PPO,
    batch_inference: bool,
    device: str,
    output_root: Path,
) -> float:
    _place_policy(policy, device)
    if device == "cuda":
        torch.cuda.synchronize()
    controller = SimulationController(
        run_id=f"bench_{n_rl}_{int(batch_inference)}_{device}",
        output_root=output_root,
        rl_agents=n_rl,
        policy=policy,
        batch_inference=batch_inference,
        inference_device=device,
    )
    controller.initialize_simulation(_tiny_config(ticks, seed))
    start = time.perf_counter()
    controller.start_simulation()
    if device == "cuda":
        torch.cuda.synchronize()
    return time.perf_counter() - start


def _print_table(rows: list[tuple[str, ...]], headers: tuple[str, ...]) -> None:
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))
    fmt = "  ".join(f"{{:<{w}}}" for w in widths)
    print(fmt.format(*headers))
    print(fmt.format(*("-" * w for w in widths)))
    for row in rows:
        print(fmt.format(*row))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Benchmark batched vs per-agent RL inference."
    )
    parser.add_argument(
        "--counts",
        default="10,100,500",
        help="Comma-separated RL agent counts (default: 10,100,500)",
    )
    parser.add_argument("--ticks", type=int, default=20, help="Ticks per run")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--policy",
        default=None,
        help="Optional SB3 PPO .zip; otherwise an untrained MlpPolicy is used",
    )
    args = parser.parse_args(argv)
    if args.ticks < 1:
        parser.error("--ticks must be positive")
    try:
        counts = tuple(int(part.strip()) for part in args.counts.split(",") if part.strip())
    except ValueError:
        parser.error("--counts must be comma-separated integers")
    if not counts or any(n < 1 for n in counts):
        parser.error("--counts must be positive integers")

    cuda = torch.cuda.is_available()
    auto_device = str(select_device())
    print(f"torch.cuda.is_available()={cuda}")
    print(f"default_device={auto_device}")
    print(f"ticks={args.ticks} seed={args.seed}")

    if args.policy:
        path = Path(args.policy)
        if not path.is_file():
            candidate = _REPO_ROOT / path
            path = candidate if candidate.is_file() else path
        if not path.is_file():
            parser.error(f"policy not found: {args.policy}")
        policy = PPO.load(str(path), device=auto_device)
    else:
        policy = _make_policy(auto_device)

    output_root = _REPO_ROOT / "data" / "runs" / "benchmark_gpu"
    output_root.mkdir(parents=True, exist_ok=True)

    print()
    print(f"Batched vs per-agent inference ({auto_device})")
    compare_rows: list[tuple[str, ...]] = []
    for n_rl in counts:
        per_agent = _time_simulation(
            n_rl=n_rl,
            ticks=args.ticks,
            seed=args.seed,
            policy=policy,
            batch_inference=False,
            device=auto_device,
            output_root=output_root,
        )
        batched = _time_simulation(
            n_rl=n_rl,
            ticks=args.ticks,
            seed=args.seed,
            policy=policy,
            batch_inference=True,
            device=auto_device,
            output_root=output_root,
        )
        speedup = per_agent / batched if batched > 0 else float("inf")
        compare_rows.append(
            (
                str(n_rl),
                f"{per_agent:.4f}",
                f"{batched:.4f}",
                f"{speedup:.2f}x",
            )
        )
    _print_table(
        compare_rows,
        ("rl_agents", "per_agent_s", "batched_s", "speedup"),
    )

    if cuda:
        print()
        print("CPU vs GPU (batched inference)")
        device_rows: list[tuple[str, ...]] = []
        for n_rl in counts:
            cpu_s = _time_simulation(
                n_rl=n_rl,
                ticks=args.ticks,
                seed=args.seed,
                policy=policy,
                batch_inference=True,
                device="cpu",
                output_root=output_root,
            )
            gpu_s = _time_simulation(
                n_rl=n_rl,
                ticks=args.ticks,
                seed=args.seed,
                policy=policy,
                batch_inference=True,
                device="cuda",
                output_root=output_root,
            )
            speedup = cpu_s / gpu_s if gpu_s > 0 else float("inf")
            device_rows.append(
                (str(n_rl), f"{cpu_s:.4f}", f"{gpu_s:.4f}", f"{speedup:.2f}x")
            )
        _print_table(
            device_rows,
            ("rl_agents", "batched_cpu_s", "batched_gpu_s", "gpu_speedup"),
        )
    else:
        print()
        print("CPU vs GPU: skipped (no CUDA)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
