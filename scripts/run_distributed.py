"""CLI: submit N scenario runs across Ray workers (local by default)."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.distributed.aggregator import ResultAggregator  # noqa: E402
from src.distributed.rllib_ppo import train_rllib_ppo  # noqa: E402
from src.distributed.scheduler import run_scenario_batch  # noqa: E402
from src.sim import ScenarioManager, SimulationConfig  # noqa: E402

_DEFAULT_CONFIG = "config/default_scenario.yaml"
_DEFAULT_OUTPUT = _REPO_ROOT / "data" / "runs"


def _resolve_path(path: Path) -> Path:
    if path.is_file() or path.is_dir():
        return path
    candidate = _REPO_ROOT / path
    if candidate.is_file() or candidate.is_dir():
        return candidate
    raise FileNotFoundError(f"path not found: {path}")


def _init_ray(*, address: str | None, local_mode: bool, num_cpus: int | None) -> None:
    import ray

    pythonpath = os.environ.get("PYTHONPATH", "")
    root = str(_REPO_ROOT)
    parts = [p for p in pythonpath.split(os.pathsep) if p]
    if root not in parts:
        os.environ["PYTHONPATH"] = os.pathsep.join([root, *parts]) if parts else root

    kwargs: dict[str, object] = {
        "ignore_reinit_error": True,
        "runtime_env": {"env_vars": {"PYTHONPATH": os.environ["PYTHONPATH"]}},
    }
    if address:
        kwargs["address"] = address
    if num_cpus is not None:
        kwargs["num_cpus"] = num_cpus
    if local_mode:
        try:
            ray.init(**kwargs, local_mode=True)
            return
        except RuntimeError:
            # Ray 2.58+ dropped local_mode; a local cluster is the fallback.
            pass
    ray.init(**kwargs)


def _load_configs(args: argparse.Namespace) -> tuple[list[SimulationConfig], list[str | None]]:
    manager = ScenarioManager()
    configs: list[SimulationConfig] = []
    scenarios: list[str | None] = []

    if args.scenario:
        for name in args.scenario:
            spec = manager.load_scenario(name)
            if spec.simulation is None:
                raise SystemExit(f"scenario {name!r} has no simulation block")
            configs.append(spec.simulation)
            scenarios.append(name)
            manager.active = None

    if args.config:
        for raw in args.config:
            configs.append(SimulationConfig.from_file(_resolve_path(Path(raw))))
            scenarios.append(None)

    if not configs:
        configs.append(SimulationConfig.from_file(_resolve_path(Path(_DEFAULT_CONFIG))))
        scenarios.append(None)

    if len(configs) == 1 and args.num_runs > 1:
        base = configs[0]
        name = scenarios[0]
        configs = []
        scenarios = []
        for offset in range(args.num_runs):
            payload = base.model_dump()
            payload["seed"] = int(base.seed) + offset
            configs.append(SimulationConfig.model_validate(payload))
            scenarios.append(name)
    elif args.num_runs > len(configs):
        extra = args.num_runs - len(configs)
        last = configs[-1]
        last_name = scenarios[-1]
        for offset in range(1, extra + 1):
            payload = last.model_dump()
            payload["seed"] = int(last.seed) + offset
            configs.append(SimulationConfig.model_validate(payload))
            scenarios.append(last_name)

    return configs, scenarios


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run N simulation scenarios across Ray workers and aggregate."
    )
    parser.add_argument(
        "--address",
        default=None,
        help="Ray cluster address; omit to start a local Ray instance",
    )
    parser.add_argument(
        "--local-mode",
        action="store_true",
        help="Ray local_mode (single-process debug)",
    )
    parser.add_argument(
        "--num-runs",
        "-n",
        type=int,
        default=2,
        help="Number of scenario runs (seeds increment when a single config is given)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="ComputeNode actors; default is available CPUs",
    )
    parser.add_argument(
        "--config",
        action="append",
        default=None,
        help="YAML/JSON SimulationConfig (repeatable)",
    )
    parser.add_argument(
        "--scenario",
        action="append",
        default=None,
        help="Named shock scenario under config/scenarios/ (repeatable)",
    )
    parser.add_argument(
        "--output",
        default=str(_DEFAULT_OUTPUT),
        help="Root directory for per-run and aggregated outputs",
    )
    parser.add_argument(
        "--train",
        action="store_true",
        help="Run distributed RLlib PPO instead of scenario simulations",
    )
    parser.add_argument(
        "--iters",
        type=int,
        default=5,
        help="RLlib training iterations (with --train)",
    )
    parser.add_argument(
        "--checkpoint-freq",
        "-k",
        type=int,
        default=5,
        help="RLlib checkpoint every K training iterations",
    )
    parser.add_argument(
        "--num-env-runners",
        type=int,
        default=None,
        help="RLlib env runners; default scales to available CPUs",
    )
    parser.add_argument(
        "--num-cpus",
        type=int,
        default=None,
        help="CPUs for a local ray.init (ignored when --address is set)",
    )
    args = parser.parse_args(argv)
    if args.num_runs < 1:
        parser.error("--num-runs must be positive")
    if args.iters < 1:
        parser.error("--iters must be positive")

    import ray

    _init_ray(
        address=args.address,
        local_mode=args.local_mode,
        num_cpus=None if args.address else args.num_cpus,
    )
    try:
        if args.train:
            ckpt_dir = Path(args.output) / "rllib"
            path = train_rllib_ppo(
                iterations=args.iters,
                checkpoint_frequency=args.checkpoint_freq,
                checkpoint_dir=ckpt_dir,
                num_env_runners=args.num_env_runners,
            )
            print(f"rllib checkpoint: {path}")
            return 0

        configs, scenarios = _load_configs(args)
        output_root = Path(args.output)
        results = run_scenario_batch(
            configs,
            output_root=output_root,
            num_workers=args.workers,
            scenarios=scenarios,
        )
        aggregated_dir = output_root / "aggregated"
        dataset = ResultAggregator().collect(results, output_dir=aggregated_dir)
        print(f"runs={dataset.run_ids}")
        print(f"ticks={dataset.ticks_path}")
        print(f"metrics={dataset.metrics_path}")
        return 0
    finally:
        ray.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
