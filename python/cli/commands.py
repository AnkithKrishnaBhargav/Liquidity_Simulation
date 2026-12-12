import os
import sys
import argparse
import json
import time
import numpy as np

def build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lob_sim",
        description="Scalable Multi-Agent Limit Order Book & Liquidity Crisis Simulation Framework"
    )
    subparsers = parser.add_subparsers(dest="command", help="Available subcommands")

    # 1. run subcommand
    parser_run = subparsers.add_parser("run", help="Execute single scenario simulation")
    parser_run.add_argument("--scenario", type=str, default="BASELINE",
                            choices=["BASELINE", "SELL_SHOCK", "LIQUIDITY_FREEZE", "VOLATILITY_SPIKE", "MARKET_PANIC"],
                            help="Crisis regime to simulate")
    parser_run.add_argument("--duration", type=int, default=100, help="Market duration in ticks")
    parser_run.add_argument("--shock-tick", type=int, default=40, help="Tick when shock is triggered")
    parser_run.add_argument("--intensity", type=float, default=1.5, help="Intensity multiplier of the shock")
    parser_run.add_argument("--model", type=str, default="data/results/ppo_market_maker.pt", help="Path to trained PPO policy")
    parser_run.add_argument("--output-dir", type=str, default="data/results", help="Directory to save telemetry")

    # 2. scale-bench subcommand
    parser_bench = subparsers.add_parser("scale-bench", help="Execute massive multi-agent throughput benchmark")
    parser_bench.add_argument("--batch-size", type=int, default=100000, help="Agent batch size for policy evaluation")
    parser_bench.add_argument("--num-batches", type=int, default=10, help="Number of benchmark iterations")
    parser_bench.add_argument("--parallel-envs", type=int, default=16, help="Concurrent simulated market environments")
    parser_bench.add_argument("--ticks", type=int, default=100, help="Simulation steps per environment")
    parser_bench.add_argument("--device", type=str, default=None, help="Force device (cpu or cuda)")

    # 3. batch subcommand
    parser_batch = subparsers.add_parser("batch", help="Run automated stress testing battery across all 5 crisis regimes")
    parser_batch.add_argument("--intensity", type=float, default=1.8, help="Shock intensity")
    parser_batch.add_argument("--model", type=str, default="data/results/ppo_market_maker.pt", help="Path to policy")
    parser_batch.add_argument("--output-dir", type=str, default="data/results", help="Directory to export JSON/CSV results")

    # 4. train subcommand
    parser_train = subparsers.add_parser("train", help="Train PPO reinforcement learning agent")
    parser_train.add_argument("--steps", type=int, default=1024, help="Total environment timesteps")
    parser_train.add_argument("--rollout-steps", type=int, default=256, help="Steps per rollout buffer")
    parser_train.add_argument("--epochs", type=int, default=4, help="PPO update epochs per iteration")
    parser_train.add_argument("--batch-size", type=int, default=64, help="Mini-batch size")
    parser_train.add_argument("--save-path", type=str, default="data/results/ppo_market_maker.pt", help="Path to save weights")

    # 5. analyze subcommand
    parser_analyze = subparsers.add_parser("analyze", help="Compute advanced econometrics (VPIN, Price Impact, Tail Risk)")
    parser_analyze.add_argument("--telemetry-csv", type=str, default="data/results/scenario_telemetry.csv", help="Input CSV path")
    parser_analyze.add_argument("--output-json", type=str, default="data/results/econometric_analysis.json", help="Output JSON path")

    # 6. report subcommand
    parser_report = subparsers.add_parser("report", help="Generate publication-grade PNG diagrams and Plotly HTML dashboards")
    parser_report.add_argument("--data-dir", type=str, default="data/results", help="Directory containing telemetry data")

    return parser


def execute_run(args: argparse.Namespace) -> int:
    from python.scenarios import ScenarioRunner
    print("=================================================================")
    print("       SCALABLE LIMIT ORDER BOOK SIMULATION: SINGLE RUN          ")
    print("=================================================================")
    print(f"Scenario:       {args.scenario}")
    print(f"Duration:       {args.duration} ticks")
    print(f"Shock Tick:     {args.shock_tick}")
    print(f"Intensity:      {args.intensity}x")
    print(f"Policy Model:   {args.model}")

    runner = ScenarioRunner(model_path=args.model, output_dir=args.output_dir)
    res = runner.run_single_experiment(
        scenario_name=args.scenario,
        shock_tick=args.shock_tick,
        shock_intensity=args.intensity,
        market_duration=args.duration
    )

    summary = res["summary"]
    print("\nEXECUTION SUMMARY:")
    print(f"  Final Price:       ${summary['final_price']:.2f}")
    print(f"  Max Drawdown:      {summary['max_drawdown_percent']:.2f}%")
    print(f"  Average Spread:    ${summary['avg_spread']:.4f}")
    print(f"  Min Liquidity:     {summary['min_liquidity_index']:.3f}")
    print(f"  Flash Crash Alert: {summary['crash_ticks'] > 0}")
    print("=================================================================")
    return 0


def execute_scale_bench(args: argparse.Namespace) -> int:
    from python.rl.gpu_agent_engine import GPUVectorAgentEngine, ConcurrentMarketSimulator
    print("=================================================================")
    print("          MASSIVE SCALE & GPU THROUGHPUT BENCHMARK               ")
    print("=================================================================")

    engine = GPUVectorAgentEngine(device=args.device)
    total_evals = args.batch_size * args.num_batches
    print(f"Target Device:             {engine.device}")
    print(f"Inference Batch Size:      {args.batch_size:,} agents")
    print(f"Evaluation Iterations:     {args.num_batches}")
    print(f"Total Target Evaluations:  {total_evals:,}")
    print("Running GPU/Vectorized Policy Benchmark...")

    bench_res = engine.benchmark_throughput(batch_size=args.batch_size, num_batches=args.num_batches)

    print("\nBENCHMARK RESULTS:")
    print(f"  Device Name:             {bench_res['device']}")
    print(f"  Elapsed Duration:        {bench_res['elapsed_seconds']:.4f} seconds")
    print(f"  Inference Latency:       {bench_res['latency_ms_per_batch']:.2f} ms / batch")
    print(f"  Actions / Second:        {bench_res['throughput_actions_per_sec']:,.1f}")
    if bench_res['vram_allocated_mb'] > 0:
        print(f"  VRAM Allocated:          {bench_res['vram_allocated_mb']:.2f} MB")

    print("\nRunning Concurrent Market Simulation Benchmark...")
    sim = ConcurrentMarketSimulator(
        num_parallel_envs=args.parallel_envs,
        agents_per_env=args.batch_size // args.parallel_envs,
        agent_engine=engine
    )
    sim_res = sim.run_concurrent_steps(num_ticks=args.ticks)
    print(f"  Parallel Environments:   {sim_res['num_parallel_envs']}")
    print(f"  Concurrent Agents:       {sim_res['total_concurrent_agents']:,}")
    print(f"  Simulation Steps:        {sim_res['num_ticks']}")
    print(f"  Total Agent Decisions:   {sim_res['total_decisions_evaluated']:,}")
    print(f"  End-to-End Elapsed:      {sim_res['elapsed_seconds']:.4f} seconds")
    print(f"  Decisions / Second:      {sim_res['decisions_per_second']:,.1f}")
    print("=================================================================")
    return 0


def execute_batch(args: argparse.Namespace) -> int:
    from python.scenarios import ScenarioRunner
    print("=================================================================")
    print("      AUTOMATED STRESS TESTING BATTERY (5 SCENARIOS)             ")
    print("=================================================================")
    runner = ScenarioRunner(model_path=args.model, output_dir=args.output_dir)
    res = runner.run_all_scenarios(shock_intensity=args.intensity)

    print(f"Summary JSON: {res['json_path']}")
    print(f"Telemetry CSV: {res['csv_path']}")
    print("=================================================================")
    return 0


def execute_train(args: argparse.Namespace) -> int:
    from python.rl import train_ppo
    print("=================================================================")
    print("           PPO REINFORCEMENT LEARNING TRAINING                   ")
    print("=================================================================")
    agent = train_ppo(
        total_timesteps=args.steps,
        rollout_steps=args.rollout_steps,
        epochs=args.epochs,
        batch_size=args.batch_size,
        save_path=args.save_path
    )
    print(f"Trained policy checkpoint saved to: {args.save_path}")
    print("=================================================================")
    return 0


def execute_analyze(args: argparse.Namespace) -> int:
    from python.analytics import run_full_econometric_suite
    print("=================================================================")
    print("      ADVANCED BIG-DATA ECONOMETRICS & FRAGILITY SUITE           ")
    print("=================================================================")
    print(f"Input Telemetry CSV: {args.telemetry_csv}")
    print(f"Output Analysis JSON: {args.output_json}")

    suite_res = run_full_econometric_suite(csv_path=args.telemetry_csv, output_json=args.output_json)

    print("\nSCENARIO ECONOMETRICS OVERVIEW:")
    print(f"{'Scenario':<25} {'Mean VPIN':<12} {'VaR 95%':<12} {'CVaR 95%':<12} {'Max AR(1)':<12}")
    print("-" * 75)
    for scenario, metrics in suite_res.items():
        vpin = metrics["vpin"]["mean_vpin"]
        var95 = metrics["tail_risk"]["var_95"]
        cvar95 = metrics["tail_risk"]["cvar_95"]
        ar1 = metrics["critical_slowing_down"]["max_ar1"]
        print(f"{scenario:<25} {vpin:<12.3f} {var95:<12.4f} {cvar95:<12.4f} {ar1:<12.3f}")

    print("=================================================================")
    return 0


def execute_report(args: argparse.Namespace) -> int:
    from python.visualization import generate_all_reports_and_plots
    print("=================================================================")
    print("         GENERATING VISUAL DASHBOARDS & CHARTS                   ")
    print("=================================================================")
    plots = generate_all_reports_and_plots(data_dir=args.data_dir)
    print("Artifacts Generated:")
    for name, path in plots.items():
        print(f"  * {name}: {path}")
    print("=================================================================")
    return 0
