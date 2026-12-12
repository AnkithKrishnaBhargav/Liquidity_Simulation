"""
Research-Grade Experimental Battery: Liquidity Crisis Simulation
Scalable Multi-Agent Reinforcement Learning Simulation of Liquidity Crises
Department of Machine Learning / BMS College of Engineering

This script executes a scientifically rigorous empirical study:
1. 2D Phase Transition Grid Sweep (MM Density x Shock Intensity across 4 crisis regimes)
   - Evaluates true episode crash probabilities and Wilson score confidence intervals
   - Tracks baseline spread and rigorous recovery criteria (distinguishing right-censoring)
2. Multi-Seed PPO Reinforcement Learning Training & Convergence Analysis
3. Out-of-Sample Policy Evaluation vs No-Action Control and Rule-Based Market Maker
   - Matched held-out seed evaluation with Welch's t-test, paired t-test, KS test, and Cohen's d
4. Heavy-Tail Econometrics:
   - Volume-Synchronized Probability of Toxicity (VPIN) on genuine empirical transaction volume
   - Empirical Price Impact Surface Calibration (Lambda, Alpha, Beta) on measured market orders
   - Tail Risk: 95% & 99% Value-at-Risk (VaR) and Conditional VaR (CVaR) on empirical log-returns
   - Critical Slowing Down (CSD) rolling lag-1 autocorrelation AR(1) early warning analysis
5. Publication-grade figure exports (300 DPI) and interactive Plotly HTML dashboards.
"""

import os
import sys
import time
import json
import csv
import math
import argparse
import ctypes
import torch
import numpy as np
import scipy.stats as stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Add project root to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from python.env.market_env import MarketEnv
from python.rl.ppo import PPOAgent
from python.rl.buffer import RolloutBuffer
from python.analytics.advanced_econometrics import (
    calculate_vpin,
    fit_price_impact_surface,
    calculate_tail_risk,
    detect_critical_slowing_down
)

# Win32 Execution State to guarantee no sleep during intensive experiments
ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001
ES_AWAYMODE_REQUIRED = 0x00000040

SCENARIO_MAP = {
    "SELL_SHOCK": 0,
    "LIQUIDITY_FREEZE": 1,
    "VOLATILITY_SPIKE": 2,
    "MARKET_PANIC": 3
}

def set_sleep_prevention(enable=True):
    try:
        if sys.platform == "win32":
            if enable:
                ctypes.windll.kernel32.SetThreadExecutionState(
                    ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_AWAYMODE_REQUIRED
                )
            else:
                ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS)
    except Exception as e:
        print(f"[Warning] Could not set Windows execution state: {e}")

def compute_wilson_ci(k: int, n: int, confidence: float = 0.95):
    """
    Calculates Wilson score interval for binomial proportion k / n.
    Handles edge cases (n=0, k=0, k=n) correctly.
    Returns (p_hat, ci_lower, ci_upper).
    """
    if n <= 0:
        return 0.0, 0.0, 0.0
    p_hat = float(k) / float(n)
    z = stats.norm.ppf(1.0 - (1.0 - confidence) / 2.0)
    denom = 1.0 + (z ** 2) / n
    center = (p_hat + (z ** 2) / (2.0 * n)) / denom
    margin = (z / denom) * math.sqrt((p_hat * (1.0 - p_hat) / n) + ((z ** 2) / (4.0 * n ** 2)))
    ci_lower = max(0.0, center - margin)
    ci_upper = min(1.0, center + margin)
    return p_hat, ci_lower, ci_upper

def format_p_value(pval: float) -> str:
    """Formats p-values safely to avoid misleading 'p = 0.0' strings."""
    if pval < 1e-16:
        return "< 1e-16"
    elif pval < 1e-4:
        return f"{pval:.4e}"
    else:
        return f"{pval:.5f}"

class RuleBasedMarketMaker:
    """
    Rule-based inventory-aware liquidity provider:
    - Quotes passive limit orders (action 3: LIMIT_BUY, action 4: LIMIT_SELL) to capture spread.
    - Asymmetrically skews quotes to rebalance inventory toward 0 when exposure is elevated.
    - Cancels resting orders and stays risk-off (action 5 / action 0) during active flash crashes.
    """
    def __init__(self, inventory_limit: int = 30):
        self.inventory_limit = inventory_limit
        self.last_action = 0

    def act(self, obs: np.ndarray, info: dict) -> int:
        crash_active = bool(obs[11] > 0.5) if len(obs) > 11 else bool(info.get("is_crash_active", False))
        inv = info.get("inventory", 0)

        # Risk-off during crash: cancel resting quotes or hold
        if crash_active:
            self.last_action = 5 if self.last_action in (3, 4) else 0
            return self.last_action

        # Inventory management:
        if inv > self.inventory_limit:
            self.last_action = 4 # LIMIT_SELL to offload
            return 4
        elif inv < -self.inventory_limit:
            self.last_action = 3 # LIMIT_BUY to cover
            return 3

        # Spread capture in calm regimes (alternate quoting):
        if inv <= 0:
            self.last_action = 3 # LIMIT_BUY
            return 3
        else:
            self.last_action = 4 # LIMIT_SELL
            return 4


def run_phase_transition_sweep(out_dir: str, mm_levels: list, shock_levels: list, scenarios: list, seeds_per_config: int):
    print("=" * 80)
    print("PART 1: 2D PHASE TRANSITION GRID SWEEP (MARKET FRAGILITY & CRASH DYNAMICS)")
    print("=" * 80)

    total_configs = len(scenarios) * len(mm_levels) * len(shock_levels)
    total_runs = total_configs * seeds_per_config

    print(f"Configurations: {len(scenarios)} regimes x {len(mm_levels)} MM levels x {len(shock_levels)} shock intensities")
    print(f"Total Sweep Runs: {total_runs} episodes (1,000 ticks each, seeds_per_config={seeds_per_config})")

    start_t = time.perf_counter()
    run_idx = 0

    surface_data = {
        scen: {
            "crash_matrix": np.zeros((len(mm_levels), len(shock_levels))),
            "ci_lower_matrix": np.zeros((len(mm_levels), len(shock_levels))),
            "ci_upper_matrix": np.zeros((len(mm_levels), len(shock_levels))),
            "spread_matrix": np.zeros((len(mm_levels), len(shock_levels))),
            "recovery_matrix": np.zeros((len(mm_levels), len(shock_levels)))
        } for scen in scenarios
    }

    raw_records = []
    aggregate_records = []

    for s_idx, scen in enumerate(scenarios):
        scen_start = time.perf_counter()
        shock_code = SCENARIO_MAP[scen]

        for i, mm in enumerate(mm_levels):
            for j, shock in enumerate(shock_levels):
                crashes = []
                max_spreads = []
                recoveries = [] # Durations of successful recoveries only

                env = MarketEnv(
                    num_market_makers=mm,
                    num_momentum_traders=20,
                    num_liquidity_traders=15,
                    num_noise_traders=100,
                    num_institutional_traders=2,
                    market_duration=1000
                )

                for seed_idx in range(seeds_per_config):
                    # Deterministic, unique episode seed per trajectory
                    episode_seed = 20000 + run_idx
                    obs, info = env.reset(seed=episode_seed)

                    crash_triggered = False
                    peak_spread = 0.0
                    pre_shock_spreads = []
                    shock_tick = 300

                    consecutive_recovered_ticks = 0
                    recovered_tick = None

                    for tick in range(1, 1001):
                        if tick == shock_tick:
                            env.inject_shock(shock_type=shock_code, intensity=shock)

                        obs, reward, terminated, truncated, step_info = env.step(0) # Exogenous market evolution
                        spread = float(step_info.get("spread", 0.0))
                        is_crash = bool(step_info.get("is_crash_active", False))

                        if tick < shock_tick:
                            pre_shock_spreads.append(spread)

                        if spread > peak_spread:
                            peak_spread = spread

                        if is_crash:
                            crash_triggered = True

                        # Rigorous recovery detection:
                        # Requires spread to return within 1.5x baseline spread (or <= 15 cents)
                        # and is_crash_active == False for 5 consecutive ticks
                        if tick > shock_tick and crash_triggered and (recovered_tick is None):
                            baseline_spread = float(np.median(pre_shock_spreads[-100:])) if pre_shock_spreads else 10.0
                            recovery_thresh = max(15.0, 1.5 * baseline_spread)

                            if spread <= recovery_thresh and not is_crash:
                                consecutive_recovered_ticks += 1
                                if consecutive_recovered_ticks >= 5:
                                    recovered_tick = tick - 4 # Tick when recovery was first achieved
                            else:
                                consecutive_recovered_ticks = 0

                        if terminated or truncated:
                            break

                    baseline_spread = float(np.median(pre_shock_spreads[-100:])) if pre_shock_spreads else 10.0
                    is_recovered = (recovered_tick is not None)
                    recovery_ticks = (recovered_tick - shock_tick) if is_recovered else None

                    crashes.append(1 if crash_triggered else 0)
                    max_spreads.append(peak_spread)
                    if is_recovered:
                        recoveries.append(recovery_ticks)

                    raw_records.append({
                        "episode_id": run_idx,
                        "scenario": scen,
                        "market_makers": mm,
                        "shock_intensity": shock,
                        "seed": episode_seed,
                        "crash_triggered": 1 if crash_triggered else 0,
                        "peak_spread": peak_spread,
                        "baseline_spread": baseline_spread,
                        "recovered": is_recovered,
                        "recovery_ticks": recovery_ticks if is_recovered else ""
                    })

                    run_idx += 1

                env.close()

                # Calculate verified binomial crash probability and Wilson score confidence interval
                crash_count = sum(crashes)
                p_hat, ci_lo, ci_hi = compute_wilson_ci(crash_count, seeds_per_config)
                mean_spread = float(np.mean(max_spreads))
                mean_rec = float(np.mean(recoveries)) if len(recoveries) > 0 else float("nan")

                surface_data[scen]["crash_matrix"][i, j] = p_hat
                surface_data[scen]["ci_lower_matrix"][i, j] = ci_lo
                surface_data[scen]["ci_upper_matrix"][i, j] = ci_hi
                surface_data[scen]["spread_matrix"][i, j] = mean_spread
                surface_data[scen]["recovery_matrix"][i, j] = 0.0 if np.isnan(mean_rec) else mean_rec

                aggregate_records.append({
                    "scenario": scen,
                    "market_makers": mm,
                    "shock_intensity": shock,
                    "valid_episodes": seeds_per_config,
                    "crash_count": crash_count,
                    "crash_probability": p_hat,
                    "ci_lower_95": ci_lo,
                    "ci_upper_95": ci_hi,
                    "mean_peak_spread": mean_spread,
                    "recovery_count": len(recoveries),
                    "mean_recovery_ticks": mean_rec if not np.isnan(mean_rec) else ""
                })

        elapsed_scen = time.perf_counter() - scen_start
        print(f"[{s_idx+1}/{len(scenarios)}] Completed {scen}: {len(mm_levels)*len(shock_levels)*seeds_per_config} runs in {elapsed_scen:.1f}s")

    total_elapsed = time.perf_counter() - start_t
    print(f"Part 1 Complete: {total_runs} runs executed in {total_elapsed:.1f}s ({total_runs/total_elapsed:.1f} runs/sec)\n")

    # Persist aggregate CSV
    csv_agg_path = os.path.join(out_dir, "phase_transition_surface.csv")
    with open(csv_agg_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "scenario", "market_makers", "shock_intensity", "valid_episodes",
            "crash_count", "crash_probability", "ci_lower_95", "ci_upper_95",
            "mean_peak_spread", "recovery_count", "mean_recovery_ticks"
        ])
        writer.writeheader()
        writer.writerows(aggregate_records)

    # Persist raw episode CSV
    csv_raw_path = os.path.join(out_dir, "phase_transition_raw_episodes.csv")
    with open(csv_raw_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "episode_id", "scenario", "market_makers", "shock_intensity", "seed",
            "crash_triggered", "peak_spread", "baseline_spread", "recovered", "recovery_ticks"
        ])
        writer.writeheader()
        writer.writerows(raw_records)

    return surface_data, mm_levels, shock_levels, aggregate_records, raw_records


def run_multi_seed_rl_training(out_dir: str, num_seeds: int = 4, steps_per_seed: int = 25000, rollout_steps: int = 2048):
    print("=" * 80)
    print("PART 2: MULTI-SEED PPO REINFORCEMENT LEARNING CONVERGENCE")
    print("=" * 80)

    print(f"Training {num_seeds} independent PPO policies for {steps_per_seed:,} steps each...")

    all_seed_curves = []
    trained_agents = []

    start_t = time.perf_counter()

    for s_idx in range(num_seeds):
        seed = 42 + s_idx * 101
        seed_start = time.perf_counter()

        env = MarketEnv(
            num_market_makers=5,
            num_momentum_traders=20,
            num_liquidity_traders=15,
            num_noise_traders=100,
            num_institutional_traders=2,
            market_duration=500
        )
        obs, info = env.reset(seed=seed)

        agent = PPOAgent(
            state_dim=12,
            action_dim=6,
            hidden_dim=64,
            lr=3e-4,
            device="cpu"
        )
        buffer = RolloutBuffer(buffer_size=rollout_steps, state_dim=12, device="cpu")

        total_steps = 0
        curve_log = []

        while total_steps < steps_per_seed:
            buffer.clear()
            rewards_this_rollout = []

            for _ in range(rollout_steps):
                action, log_prob, value = agent.act(obs)
                next_obs, reward, terminated, truncated, step_info = env.step(action)
                done = terminated or truncated

                buffer.add(obs, action, log_prob, reward, value, done)
                rewards_this_rollout.append(reward)
                total_steps += 1

                if done:
                    obs, info = env.reset()
                else:
                    obs = next_obs

            # Bootstrap value for ongoing trajectory or zero for terminal transition
            last_value = torch.tensor(agent.get_value(obs), dtype=torch.float32)
            buffer.compute_returns_and_advantages(
                last_value=last_value,
                last_done=done,
                gamma=agent.gamma,
                gae_lambda=agent.gae_lambda
            )

            metrics = agent.update(buffer, num_epochs=4, batch_size=64)
            mean_r = float(np.mean(rewards_this_rollout))

            curve_log.append({
                "step": total_steps,
                "mean_reward": mean_r,
                "policy_loss": metrics.get("policy_loss", 0.0),
                "value_loss": metrics.get("value_loss", 0.0),
                "entropy": metrics.get("entropy", 0.0)
            })

        elapsed_seed = time.perf_counter() - seed_start
        print(f"  Seed {s_idx+1}/{num_seeds} (seed={seed}): {steps_per_seed} steps in {elapsed_seed:.1f}s ({steps_per_seed/elapsed_seed:.1f} steps/s) | Final Reward: {mean_r:.2f}")

        all_seed_curves.append(curve_log)
        trained_agents.append(agent)
        env.close()

    total_elapsed = time.perf_counter() - start_t
    print(f"Part 2 Complete: {num_seeds * steps_per_seed:,} steps trained in {total_elapsed:.1f}s\n")

    best_agent_idx = int(np.argmax([c[-1]["mean_reward"] for c in all_seed_curves]))
    ckpt_path = os.path.join(out_dir, "best_research_ppo.pt")
    trained_agents[best_agent_idx].save(ckpt_path)

    return all_seed_curves, trained_agents, best_agent_idx


def run_out_of_sample_evaluation(trained_agents: list, out_dir: str, num_eval_episodes: int = 100):
    print("=" * 80)
    print("PART 3: OUT-OF-SAMPLE POLICY EVALUATION & RIGOROUS STATISTICAL TESTING")
    print("=" * 80)

    print(f"Evaluating {len(trained_agents)} trained PPO policies vs No-Action Control and Rule-Based MM across {num_eval_episodes} held-out episodes...")

    hold_pnls = []
    hold_drawdowns = []

    rb_policy = RuleBasedMarketMaker(inventory_limit=30)
    rule_pnls = []
    rule_drawdowns = []

    # Episode-level records per PPO policy
    ppo_pnls = [[] for _ in trained_agents]
    ppo_drawdowns = [[] for _ in trained_agents]

    env = MarketEnv(
        num_market_makers=5,
        num_momentum_traders=20,
        num_liquidity_traders=15,
        num_noise_traders=100,
        num_institutional_traders=2,
        market_duration=1000
    )
    start_t = time.perf_counter()

    for ep in range(num_eval_episodes):
        eval_seed = 90000 + ep

        # 1. No-Action Control (Action 0 = HOLD)
        obs, info = env.reset(seed=eval_seed)
        peak_val = info.get("portfolio_value", 1000000.0)
        max_dd = 0.0

        for tick in range(1, 1001):
            if tick == 300:
                env.inject_shock(shock_type=3, intensity=2.5) # MARKET_PANIC
            obs, reward, term, trunc, step_info = env.step(0)
            val = step_info.get("portfolio_value", 1000000.0)
            if val > peak_val:
                peak_val = val
            dd = (peak_val - val) / peak_val if peak_val > 0 else 0.0
            if dd > max_dd:
                max_dd = dd
            if term or trunc:
                break
        hold_pnls.append(step_info.get("pnl", 0.0))
        hold_drawdowns.append(max_dd)

        # 2. Rule-Based Market Maker (Matched Seed)
        obs, info = env.reset(seed=eval_seed)
        peak_val = info.get("portfolio_value", 1000000.0)
        max_dd = 0.0

        for tick in range(1, 1001):
            if tick == 300:
                env.inject_shock(shock_type=3, intensity=2.5)
            act = rb_policy.act(obs, step_info if tick > 1 else info)
            obs, reward, term, trunc, step_info = env.step(act)
            val = step_info.get("portfolio_value", 1000000.0)
            if val > peak_val:
                peak_val = val
            dd = (peak_val - val) / peak_val if peak_val > 0 else 0.0
            if dd > max_dd:
                max_dd = dd
            if term or trunc:
                break
        rule_pnls.append(step_info.get("pnl", 0.0))
        rule_drawdowns.append(max_dd)

        # 3. Each PPO policy (Deterministic greedy evaluation on matched seed)
        for a_idx, agent in enumerate(trained_agents):
            obs, info = env.reset(seed=eval_seed)
            peak_val = info.get("portfolio_value", 1000000.0)
            max_dd = 0.0

            for tick in range(1, 1001):
                if tick == 300:
                    env.inject_shock(shock_type=3, intensity=2.5)
                act, _, _ = agent.act(obs, deterministic=True)
                obs, reward, term, trunc, step_info = env.step(act)
                val = step_info.get("portfolio_value", 1000000.0)
                if val > peak_val:
                    peak_val = val
                dd = (peak_val - val) / peak_val if peak_val > 0 else 0.0
                if dd > max_dd:
                    max_dd = dd
                if term or trunc:
                    break
            ppo_pnls[a_idx].append(step_info.get("pnl", 0.0))
            ppo_drawdowns[a_idx].append(max_dd)

    env.close()
    elapsed = time.perf_counter() - start_t
    print(f"Part 3 Complete: {(2 + len(trained_agents)) * num_eval_episodes} evaluation episodes executed in {elapsed:.1f}s\n")

    # Statistical hypothesis tests
    # Per-seed analysis and primary representative PPO policy (seed 0)
    primary_ppo_pnl = ppo_pnls[0]
    all_ppo_flattened = [pnl for sublist in ppo_pnls for pnl in sublist]

    # Paired t-test on matched seeds between primary PPO and Rule-Based MM
    paired_t_stat, paired_p_val = stats.ttest_rel(primary_ppo_pnl, rule_pnls)

    # Welch's t-test (unequal variances)
    welch_t_stat, welch_p_val = stats.ttest_ind(primary_ppo_pnl, rule_pnls, equal_var=False)

    # Kolmogorov-Smirnov test (distributional shift)
    ks_stat, ks_p_val = stats.ks_2samp(primary_ppo_pnl, rule_pnls)

    # Cohen's d effect size: (mean1 - mean2) / pooled_std
    s1, s2 = np.std(primary_ppo_pnl, ddof=1), np.std(rule_pnls, ddof=1)
    n1, n2 = len(primary_ppo_pnl), len(rule_pnls)
    pooled_std = math.sqrt(((n1 - 1) * (s1 ** 2) + (n2 - 1) * (s2 ** 2)) / (n1 + n2 - 2)) if (s1 > 0 or s2 > 0) else 1e-8
    cohens_d = (np.mean(primary_ppo_pnl) - np.mean(rule_pnls)) / pooled_std

    # Welch test against No-Action control
    control_welch_t, control_welch_p = stats.ttest_ind(primary_ppo_pnl, hold_pnls, equal_var=False)

    stat_summary = {
        "num_eval_episodes": num_eval_episodes,
        "no_action_mean_pnl": float(np.mean(hold_pnls)),
        "no_action_std_pnl": float(np.std(hold_pnls)),
        "no_action_mean_drawdown": float(np.mean(hold_drawdowns)),
        "rule_based_mean_pnl": float(np.mean(rule_pnls)),
        "rule_based_std_pnl": float(np.std(rule_pnls)),
        "rule_based_mean_drawdown": float(np.mean(rule_drawdowns)),
        "ppo_primary_mean_pnl": float(np.mean(primary_ppo_pnl)),
        "ppo_primary_std_pnl": float(np.std(primary_ppo_pnl)),
        "ppo_primary_mean_drawdown": float(np.mean(ppo_drawdowns[0])),
        "ppo_aggregate_mean_pnl": float(np.mean(all_ppo_flattened)),
        "ppo_aggregate_std_pnl": float(np.std(all_ppo_flattened)),
        "welch_t_stat_vs_rule_based": float(welch_t_stat),
        "welch_p_val_vs_rule_based": format_p_value(welch_p_val),
        "paired_t_stat_vs_rule_based": float(paired_t_stat),
        "paired_p_val_vs_rule_based": format_p_value(paired_p_val),
        "ks_stat_vs_rule_based": float(ks_stat),
        "ks_p_val_vs_rule_based": format_p_value(ks_p_val),
        "cohens_d_vs_rule_based": float(cohens_d),
        "welch_t_stat_vs_no_action": float(control_welch_t) if not np.isnan(control_welch_t) else 0.0,
        "welch_p_val_vs_no_action": format_p_value(control_welch_p) if not np.isnan(control_welch_p) else "1.0",
        "ppo_beats_rule_based": bool(np.mean(primary_ppo_pnl) > np.mean(rule_pnls)),
        "ppo_beats_no_action": bool(np.mean(primary_ppo_pnl) > np.mean(hold_pnls))
    }

    print("Rigorous Hypothesis Testing & Economic Performance Summary:")
    print(f"  No-Action Control Mean PnL:    {stat_summary['no_action_mean_pnl']:.2f} +/- {stat_summary['no_action_std_pnl']:.2f}")
    print(f"  Rule-Based MM Baseline Mean:   {stat_summary['rule_based_mean_pnl']:.2f} +/- {stat_summary['rule_based_std_pnl']:.2f}")
    print(f"  Primary PPO Policy Mean PnL:   {stat_summary['ppo_primary_mean_pnl']:.2f} +/- {stat_summary['ppo_primary_std_pnl']:.2f}")
    print(f"  PPO vs Rule-Based Welch t:     t = {welch_t_stat:.4f} (p = {stat_summary['welch_p_val_vs_rule_based']})")
    print(f"  PPO vs Rule-Based Paired t:    t = {paired_t_stat:.4f} (p = {stat_summary['paired_p_val_vs_rule_based']})")
    print(f"  Effect Size (Cohen's d):       d = {cohens_d:.4f}")
    print(f"  PPO Economically Outperforms Rule-Based: {stat_summary['ppo_beats_rule_based']}")
    print(f"  PPO Economically Outperforms No-Action:  {stat_summary['ppo_beats_no_action']}\n")

    return stat_summary, hold_pnls, rule_pnls, ppo_pnls


def run_econometric_tail_analysis(out_dir: str, duration_ticks: int = 5000):
    print("=" * 80)
    print("PART 4: HEAVY-TAIL ECONOMETRICS & EMPIRICAL CALIBRATION")
    print("=" * 80)

    env = MarketEnv(
        num_market_makers=3,
        num_momentum_traders=20,
        num_liquidity_traders=15,
        num_noise_traders=100,
        num_institutional_traders=2,
        market_duration=duration_ticks
    )
    obs, info = env.reset(seed=42)

    prices = []
    trade_volumes = []
    liquidity_indices = []

    shock_tick = duration_ticks // 3

    for tick in range(1, duration_ticks + 1):
        if tick == shock_tick:
            env.inject_shock(shock_type=3, intensity=3.0) # MARKET_PANIC shock
        obs, reward, term, trunc, step_info = env.step(0)

        mid_p = float(step_info.get("mid_price", 10000.0) / 100.0)
        vol = float(step_info.get("step_volume", 0.0))
        liq = float(step_info.get("liquidity_index", 1.0))

        prices.append(mid_p)
        trade_volumes.append(vol)
        liquidity_indices.append(liq)

        if term or trunc:
            break

    env.close()

    prices = np.array(prices, dtype=float)
    trade_volumes = np.array(trade_volumes, dtype=float)

    # 1. Volume-Synchronized Probability of Toxicity (VPIN) using actual trade volumes
    vpin_res = calculate_vpin(prices, trade_volumes, bucket_size=50, window_size=10)
    vpin_mean = float(vpin_res["mean_vpin"])
    vpin_max = float(vpin_res["max_vpin"])
    vpin_status = vpin_res.get("status", "unknown")

    # 2. Empirical Price Impact Surface Calibration
    # Measure actual price displacement across varying order sizes and horizons in the simulation
    test_sizes = [25, 50, 100, 250, 500]
    test_horizons = [1, 2, 5, 10, 20]
    obs_q = []
    obs_tau = []
    obs_dp = []

    for q in test_sizes:
        for h in test_horizons:
            env_calib = MarketEnv(num_market_makers=5, market_duration=100)
            env_calib.reset(seed=777 + q + h)
            for _ in range(25):
                env_calib.step(0)
            p0 = env_calib._market_state_buf.midPrice
            # Place actual market order of size q
            env_calib.default_order_qty = q
            env_calib.step(1) # MARKET_BUY
            for _ in range(h - 1):
                env_calib.step(0)
            p1 = env_calib._market_state_buf.midPrice
            dp = abs(p1 - p0) / p0 if p0 > 0 else 0.0

            obs_q.append(float(q))
            obs_tau.append(float(h))
            obs_dp.append(max(float(dp), 1e-6))
            env_calib.close()

    surface_fit = fit_price_impact_surface(np.array(obs_q), np.array(obs_tau), np.array(obs_dp))

    # 3. Value-at-Risk & Expected Shortfall on empirical log-returns
    returns = np.diff(np.log(prices[prices > 0]))
    tail_risk = calculate_tail_risk(returns)

    # 4. Critical Slowing Down: Rolling AR(1) on empirical liquidity index
    csd = detect_critical_slowing_down(np.array(liquidity_indices), window_size=20)

    print(f"  VPIN Analysis (Actual Trades): Mean={vpin_mean:.4f}, Max={vpin_max:.4f} (Status: {vpin_status})")
    print(f"  Empirical Price Impact: Lambda={surface_fit['lambda_coeff']:.5f}, Alpha={surface_fit['alpha_power']:.3f}, Beta={surface_fit['beta_power']:.3f} (R^2 = {surface_fit['r_squared']:.4f})")
    print(f"  Value-at-Risk (Loss):   95% VaR={tail_risk['var_95']:.4f}, 99% VaR={tail_risk['var_99']:.4f}")
    print(f"  Expected Shortfall:     95% CVaR={tail_risk['cvar_95']:.4f}, 99% CVaR={tail_risk['cvar_99']:.4f}")
    print(f"  CSD Indicator:          Max AR(1)={csd.get('max_ar1', 0.0):.4f} (Early Warning Risk: {csd.get('bifurcation_risk', False)})\n")

    econometric_results = {
        "vpin_mean": vpin_mean,
        "vpin_max": vpin_max,
        "vpin_status": vpin_status,
        "surface_fit": surface_fit,
        "tail_risk": tail_risk,
        "csd_summary": {
            "max_ar1": csd.get("max_ar1", 0.0),
            "bifurcation_risk": csd.get("bifurcation_risk", False)
        }
    }

    return econometric_results, vpin_res, surface_fit, tail_risk, csd


def generate_publication_visualizations(out_dir: str, surface_data: dict, mm_levels: list, shock_levels: list,
                                        all_seed_curves: list, hold_pnls: list, rule_pnls: list, ppo_pnls: list,
                                        vpin_res: dict, surface_fit: dict, csd: dict):
    print("=" * 80)
    print("PART 5: GENERATING PUBLICATION-GRADE FIGURES & HTML DASHBOARDS")
    print("=" * 80)

    # 1. 2D Phase Transition Heatmap (PNG 300 DPI, fixed bounds [0.0, 1.0], shared colorbar)
    fig, axes = plt.subplots(2, 2, figsize=(14, 11), dpi=300)
    scenarios = ["SELL_SHOCK", "LIQUIDITY_FREEZE", "VOLATILITY_SPIKE", "MARKET_PANIC"]

    im = None
    for idx, scen in enumerate(scenarios):
        ax = axes[idx // 2, idx % 2]
        mat = surface_data[scen]["crash_matrix"]

        im = ax.imshow(
            mat, cmap="YlOrRd", aspect="auto", origin="lower",
            vmin=0.0, vmax=1.0,
            extent=[min(shock_levels), max(shock_levels), min(mm_levels), max(mm_levels)]
        )
        ax.set_title(f"Crash Probability: {scen.replace('_', ' ')}", fontsize=12, fontweight="bold")
        ax.set_xlabel("Shock Intensity Multiplier", fontsize=10)
        ax.set_ylabel("Market Maker Count (N_MM)", fontsize=10)
        ax.set_xticks(shock_levels)
        ax.set_yticks(mm_levels)

    fig.subplots_adjust(right=0.88)
    cbar_ax = fig.add_axes([0.90, 0.15, 0.02, 0.7])
    fig.colorbar(im, cax=cbar_ax, label="Crash Probability [0.0 - 1.0]")

    png1_path = os.path.join(out_dir, "phase_transition_heatmap.png")
    plt.savefig(png1_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Generated: {png1_path}")

    # 2. Multi-Seed RL Learning Curves with Shaded Confidence Bands (PNG 300 DPI)
    fig, ax = plt.subplots(figsize=(10, 6), dpi=300)
    min_len = min(len(c) for c in all_seed_curves)
    steps = [all_seed_curves[0][i]["step"] for i in range(min_len)]
    rewards_matrix = np.array([[c[i]["mean_reward"] for i in range(min_len)] for c in all_seed_curves])

    mean_r = np.mean(rewards_matrix, axis=0)
    std_r = np.std(rewards_matrix, axis=0)
    p25 = np.percentile(rewards_matrix, 25, axis=0)
    p75 = np.percentile(rewards_matrix, 75, axis=0)

    ax.plot(steps, mean_r, color="#1f77b4", lw=2.5, label="Mean Policy Reward")
    ax.fill_between(steps, p25, p75, color="#1f77b4", alpha=0.25, label="Interquartile Range (IQR)")
    ax.fill_between(steps, mean_r - std_r, mean_r + std_r, color="#1f77b4", alpha=0.12, label="1-Std Dev Band")

    ax.set_title(f"Multi-Seed PPO Training Trajectories ({len(all_seed_curves)} Independent Seeds)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Environment Steps", fontsize=11)
    ax.set_ylabel("Episode Reward", fontsize=11)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="lower right", fontsize=10)

    png2_path = os.path.join(out_dir, "rl_learning_curves_bands.png")
    plt.savefig(png2_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Generated: {png2_path}")

    # 3. Policy Performance Distribution Boxplots (PNG 300 DPI)
    fig, ax = plt.subplots(figsize=(9, 5), dpi=300)
    all_ppo_flat = [pnl for sublist in ppo_pnls for pnl in sublist]

    box_data = [hold_pnls, rule_pnls, all_ppo_flat]
    box_labels = ["No-Action Control\n(HOLD)", "Rule-Based MM\n(Spread Capture)", "Trained PPO\n(Adaptive Agent)"]
    colors = ["#7f8c8d", "#2ecc71", "#3498db"]

    bplot = ax.boxplot(box_data, patch_artist=True, tick_labels=box_labels, widths=0.45)
    for patch, color in zip(bplot["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)

    ax.set_title("Out-of-Sample Net PnL Distributions Under Systemic Crisis", fontsize=13, fontweight="bold")
    ax.set_ylabel("Net Trading PnL ($)", fontsize=11)
    ax.grid(True, linestyle="--", alpha=0.4)

    png3_path = os.path.join(out_dir, "policy_comparison_boxplots.png")
    plt.savefig(png3_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Generated: {png3_path}")

    # 4. Comprehensive Plotly HTML Interactive Dashboard
    dash_fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=(
            "Crash Probability Surface (Market Panic)",
            "PPO Multi-Seed Reward Trajectories",
            "Out-of-Sample PnL Distribution (Held-Out Evaluation)",
            "Critical Slowing Down: AR(1) Early Warning Indicator"
        )
    )

    dash_fig.add_trace(
        go.Heatmap(
            z=surface_data["MARKET_PANIC"]["crash_matrix"],
            x=shock_levels,
            y=mm_levels,
            colorscale="YlOrRd",
            zmin=0.0,
            zmax=1.0,
            colorbar=dict(title="Crash Prob", len=0.45, y=0.8)
        ),
        row=1, col=1
    )

    for s_idx, c in enumerate(all_seed_curves):
        dash_fig.add_trace(
            go.Scatter(
                x=[x["step"] for x in c],
                y=[x["mean_reward"] for x in c],
                mode="lines",
                name=f"Seed {s_idx+1}",
                opacity=0.7
            ),
            row=1, col=2
        )

    dash_fig.add_trace(go.Box(y=hold_pnls, name="No-Action (HOLD)", marker_color="#7f8c8d"), row=2, col=1)
    dash_fig.add_trace(go.Box(y=rule_pnls, name="Rule-Based MM", marker_color="#2ecc71"), row=2, col=1)
    dash_fig.add_trace(go.Box(y=all_ppo_flat, name="Trained PPO", marker_color="#3498db"), row=2, col=1)

    ar1_vals = csd.get("ar1_series", [])
    if ar1_vals:
        dash_fig.add_trace(
            go.Scatter(
                y=ar1_vals[:2000],
                mode="lines",
                name="AR(1)",
                line=dict(color="#e67e22", width=1.5)
            ),
            row=2, col=2
        )
        dash_fig.add_hline(y=0.7, line_dash="dash", line_color="red", annotation_text="Bifurcation Warning", row=2, col=2)

    dash_fig.update_layout(
        title_text="Scalable Multi-Agent Crisis Simulation: Research Analytics Dashboard",
        template="plotly_dark",
        height=850,
        showlegend=False
    )

    html_path = os.path.join(out_dir, "research_dashboard.html")
    dash_fig.write_html(html_path)
    print(f"  Generated: {html_path}\n")


def parse_args():
    parser = argparse.ArgumentParser(description="Research-Grade Crisis Simulation Battery")
    parser.add_argument("--diagnostic", action="store_true", help="Run fast diagnostic mode to validate full pipeline")
    parser.add_argument("--seeds-per-config", type=int, default=None, help="Number of seeds per grid configuration")
    parser.add_argument("--rl-seeds", type=int, default=None, help="Number of independent PPO seeds to train")
    parser.add_argument("--steps-per-seed", type=int, default=None, help="Environment steps per PPO seed")
    parser.add_argument("--eval-episodes", type=int, default=None, help="Number of out-of-sample evaluation episodes")
    parser.add_argument("--output-dir", type=str, default=None, help="Target results directory")
    return parser.parse_args()


def main():
    args = parse_args()
    set_sleep_prevention(True)

    default_out_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "data", "results", "research"))
    out_dir = args.output_dir or default_out_dir
    os.makedirs(out_dir, exist_ok=True)

    overall_start = time.perf_counter()

    if args.diagnostic:
        print("=" * 80)
        print("STARTING FAST DIAGNOSTIC VALIDATION BATTERY")
        print("=" * 80)
        mm_levels = [2, 15]
        shock_levels = [1.5, 4.0]
        scenarios = ["SELL_SHOCK", "LIQUIDITY_FREEZE", "VOLATILITY_SPIKE", "MARKET_PANIC"]
        seeds_per_config = args.seeds_per_config or 3
        num_rl_seeds = args.rl_seeds or 2
        steps_per_seed = args.steps_per_seed or 5000
        rollout_steps = 1024
        eval_episodes = args.eval_episodes or 30
        econ_duration = 1000
    else:
        print("=" * 80)
        print("STARTING STATISTICALLY DEFENSIBLE RESEARCH-GRADE EXPERIMENTAL BATTERY")
        print("=" * 80)
        mm_levels = [1, 2, 4, 8, 16]
        shock_levels = [1.0, 2.0, 3.0, 4.0, 5.0]
        scenarios = ["SELL_SHOCK", "LIQUIDITY_FREEZE", "VOLATILITY_SPIKE", "MARKET_PANIC"]
        seeds_per_config = args.seeds_per_config or 5
        num_rl_seeds = args.rl_seeds or 4
        steps_per_seed = args.steps_per_seed or 25000
        rollout_steps = 2048
        eval_episodes = args.eval_episodes or 100
        econ_duration = 5000

    print(f"Target Directory: {out_dir}")
    print(f"Phase Sweep: {len(scenarios)} regimes x {len(mm_levels)} MM x {len(shock_levels)} shocks x {seeds_per_config} seeds")
    print(f"RL Training: {num_rl_seeds} seeds x {steps_per_seed} steps")
    print(f"Evaluation:  {eval_episodes} matched held-out episodes")
    print("=" * 80 + "\n")

    try:
        surface_data, mm_lvls, shk_lvls, agg_records, raw_records = run_phase_transition_sweep(
            out_dir, mm_levels, shock_levels, scenarios, seeds_per_config
        )

        all_seed_curves, trained_agents, best_agent_idx = run_multi_seed_rl_training(
            out_dir, num_seeds=num_rl_seeds, steps_per_seed=steps_per_seed, rollout_steps=rollout_steps
        )

        stat_summary, hold_pnls, rule_pnls, ppo_pnls = run_out_of_sample_evaluation(
            trained_agents, out_dir, num_eval_episodes=eval_episodes
        )

        econometric_results, vpin_res, surface_fit, tail_risk, csd = run_econometric_tail_analysis(
            out_dir, duration_ticks=econ_duration
        )

        generate_publication_visualizations(
            out_dir, surface_data, mm_lvls, shk_lvls, all_seed_curves,
            hold_pnls, rule_pnls, ppo_pnls, vpin_res, surface_fit, csd
        )

        total_time = time.perf_counter() - overall_start
        print("=" * 80)
        print(f"EXPERIMENT BATTERY COMPLETED IN {total_time/60:.2f} MINUTES ({total_time:.1f} SECONDS)")
        print("=" * 80)

        summary_payload = {
            "mode": "diagnostic" if args.diagnostic else "full_production",
            "total_execution_seconds": total_time,
            "total_execution_minutes": total_time / 60.0,
            "phase_transition_grid_points": len(agg_records),
            "raw_episodes_recorded": len(raw_records),
            "rl_seeds_trained": len(all_seed_curves),
            "hypothesis_testing": stat_summary,
            "econometrics": econometric_results
        }

        with open(os.path.join(out_dir, "research_summary.json"), "w") as f:
            json.dump(summary_payload, f, indent=2)

        print(f"Summary saved to: {os.path.join(out_dir, 'research_summary.json')}\n")

    finally:
        set_sleep_prevention(False)

if __name__ == "__main__":
    main()
