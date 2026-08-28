"""CLI: run a full simulation from a YAML (or JSON) scenario config."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.sim import ScenarioManager, SimulationConfig, SimulationController  # noqa: E402

_DEFAULT_CONFIG = "config/default_scenario.yaml"


def _resolve_config(path: Path) -> Path:
    if path.is_file():
        return path
    candidate = _REPO_ROOT / path
    if candidate.is_file():
        return candidate
    raise FileNotFoundError(f"config not found: {path}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run a liquidity-sim scenario.")
    parser.add_argument(
        "--config",
        default=None,
        help="Path to a YAML or JSON SimulationConfig file",
    )
    parser.add_argument(
        "--scenario",
        default=None,
        help="Named shock scenario under config/scenarios/ (e.g. sell_shock)",
    )
    parser.add_argument(
        "--run-id",
        default=None,
        help="Optional run directory name under data/runs/",
    )
    parser.add_argument(
        "--rl-agents",
        type=int,
        default=0,
        help="Number of RLAgents to mix into the rule-based population",
    )
    parser.add_argument(
        "--policy",
        default=None,
        help="Path to a trained SB3 PPO .zip checkpoint",
    )
    args = parser.parse_args(argv)
    if args.rl_agents < 0:
        parser.error("--rl-agents cannot be negative")
    policy_path = None
    if args.policy:
        try:
            policy_path = _resolve_config(Path(args.policy))
        except FileNotFoundError:
            parser.error(f"policy not found: {args.policy}")
    if args.rl_agents > 0 and policy_path is None:
        parser.error("--rl-agents requires --policy")

    manager = ScenarioManager()
    spec = None
    if args.scenario:
        spec = manager.load_scenario(args.scenario)

    if args.config is not None:
        config = SimulationConfig.from_file(_resolve_config(Path(args.config)))
    elif spec is not None and spec.simulation is not None:
        config = spec.simulation
    else:
        config = SimulationConfig.from_file(_resolve_config(Path(_DEFAULT_CONFIG)))

    controller = SimulationController(
        run_id=args.run_id,
        scenario_manager=manager,
        rl_agents=args.rl_agents,
        policy=policy_path,
    )
    controller.initialize_simulation(config)
    ticks_path = controller.start_simulation()
    print(f"run_id={controller.run_id}")
    if spec is not None:
        print(f"scenario={spec.name} shock={spec.shock_type}")
    if args.rl_agents:
        print(f"rl_agents={args.rl_agents} policy={policy_path}")
    print(f"wrote {config.market_duration} ticks to {ticks_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
