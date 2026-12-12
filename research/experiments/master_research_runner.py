"""
Master Research Experiment & Reproducibility Runner
Major Project: Multi-Agent Simulation of Systemic Liquidity Crises
Department of Machine Learning / BMS College of Engineering

Orchestrates Phases 3, 4, 5, 6, 7, 8, 10:
- Deterministic seed propagation
- Controlled MM population sweep (N_MM in [1, 2, 5, 10, 15, 20]) across all 5 scenarios
- Real order-book depth snapshots across 5 stages with uncertainty intervals
- Econometric analysis (Amihud, Kyle's lambda, VPIN, VaR/CVaR, CSD lead time)
- PPO policy evaluation vs Control and Rule-Based MM
- Artifact persistence and publication figures in research/results/ and research/figures/
"""

import os
import sys
import time
import json
import csv
import math
import argparse
import ctypes
import numpy as np
import pandas as pd
import scipy.stats as stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Set matplotlib parameters
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 10,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linestyle": "--",
    "figure.autolayout": True
})

# Ensure project root is in sys.path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, PROJECT_ROOT)

from python.env.market_env import MarketEnv
from python.rl.ppo import PPOAgent
from python.analytics.advanced_econometrics import (
    calculate_canonical_drawdown,
    calculate_kyles_lambda,
    calculate_amihud_illiquidity,
    calculate_vpin,
    fit_price_impact_surface,
    calculate_tail_risk,
    detect_critical_slowing_down,
    run_full_econometric_suite
)
from research.experiments.config import ExperimentConfig, ExperimentManifest, get_git_commit_hash

SCENARIO_MAP = {
    "BASELINE": -1,
    "SELL_SHOCK": 0,
    "LIQUIDITY_FREEZE": 1,
    "VOLATILITY_SPIKE": 2,
    "MARKET_PANIC": 3
}

SCENARIO_COLORS = {
    "BASELINE": "#2b5c8f",
    "SELL_SHOCK": "#d9534f",
    "LIQUIDITY_FREEZE": "#f0ad4e",
    "VOLATILITY_SPIKE": "#9b59b6",
    "MARKET_PANIC": "#c0392b"
}

def compute_wilson_ci(k: int, n: int, confidence: float = 0.95):
    """Calculates Wilson score confidence interval for binomial proportion."""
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


def run_controlled_mm_experiment(
    results_dir: str,
    seeds_per_config: int = 20,
    base_seed: int = 1000
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Phase 4: Controlled Market-Maker Population Experiment.
    Varies N_MM in {1, 2, 5, 10, 15, 20} across all 5 scenarios.
    Holds all other parameters constant.
    """
    print("\n" + "=" * 80)
    print("  PHASE 4: CONTROLLED MARKET-MAKER POPULATION EXPERIMENT")
    print(f"  N_MM in [1, 2, 5, 10, 15, 20] x 5 Scenarios x {seeds_per_config} Seeds ({6 * 5 * seeds_per_config} Episodes)")
    print("=" * 80)

    mm_counts = [1, 2, 5, 10, 15, 20]
    scenarios = ["BASELINE", "SELL_SHOCK", "LIQUIDITY_FREEZE", "VOLATILITY_SPIKE", "MARKET_PANIC"]

    raw_episodes = []
    agg_results = []

    total_configs = len(mm_counts) * len(scenarios)
    config_idx = 0

    for n_mm in mm_counts:
        for sc in scenarios:
            config_idx += 1
            shock_type = SCENARIO_MAP[sc]
            shock_intensity = 2.0 if shock_type >= 0 else 0.0

            episodes_data = []

            for s_idx in range(seeds_per_config):
                seed = base_seed + (n_mm * 1000) + (shock_type * 100) + s_idx
                env = MarketEnv(
                    num_market_makers=n_mm,
                    num_momentum_traders=20,
                    num_liquidity_traders=15,
                    num_noise_traders=100,
                    num_institutional_traders=2,
                    market_duration=100,
                    initial_price=10000.0
                )
                obs, info = env.reset(seed=seed)

                prices = [float(info["mid_price"] / 100.0)]
                spreads = [float(info["spread"] / 100.0)]
                liqs = [float(info["liquidity_index"])]
                crash_active = [bool(info["is_crash_active"])]

                for tick in range(1, 101):
                    if tick == 40 and shock_type >= 0:
                        env.inject_shock(shock_type=shock_type, intensity=shock_intensity)

                    # No RL action (rule-based environment)
                    obs, reward, term, trunc, step_info = env.step(0)

                    prices.append(float(step_info["mid_price"] / 100.0))
                    spreads.append(float(step_info["spread"] / 100.0))
                    liqs.append(float(step_info["liquidity_index"]))
                    crash_active.append(bool(step_info["is_crash_active"]))

                    if term or trunc:
                        break

                env.close()

                # Canonical drawdown
                dd_res = calculate_canonical_drawdown(np.array(prices))
                mdd = dd_res["max_drawdown_percent"]

                # Crash and recovery
                has_crashed = any(crash_active) or (mdd >= 5.0)
                recovery_time = None
                right_censored = False

                if has_crashed:
                    # Find recovery
                    recovered = False
                    for t in range(41, len(prices)):
                        if prices[t] >= 0.98 * prices[0] and liqs[t] > 0.30:
                            recovery_time = t - 40
                            recovered = True
                            break
                    if not recovered:
                        recovery_time = 60
                        right_censored = True
                else:
                    recovery_time = 0

                raw_episodes.append({
                    "num_market_makers": n_mm,
                    "scenario": sc,
                    "seed": seed,
                    "max_drawdown_percent": mdd,
                    "avg_spread": float(np.mean(spreads)),
                    "max_spread": float(np.max(spreads)),
                    "min_liquidity_index": float(np.min(liqs)),
                    "avg_liquidity_index": float(np.mean(liqs)),
                    "has_crashed": has_crashed,
                    "recovery_time": recovery_time,
                    "right_censored": right_censored,
                    "final_price": prices[-1],
                    "initial_price": prices[0]
                })

                episodes_data.append(raw_episodes[-1])

            # Aggregate statistics for this (N_MM, scenario) cell
            mdds = [e["max_drawdown_percent"] for e in episodes_data]
            crashes = [1 if e["has_crashed"] else 0 for e in episodes_data]
            k_crashes = sum(crashes)
            p_hat, ci_lo, ci_hi = compute_wilson_ci(k_crashes, len(episodes_data))

            rec_times = [e["recovery_time"] for e in episodes_data if e["has_crashed"]]
            mean_rec = float(np.mean(rec_times)) if rec_times else 0.0

            censored_count = sum(1 for e in episodes_data if e["right_censored"])

            agg_results.append({
                "num_market_makers": n_mm,
                "scenario": sc,
                "sample_size": len(episodes_data),
                "mean_mdd": float(np.mean(mdds)),
                "median_mdd": float(np.median(mdds)),
                "p95_mdd": float(np.percentile(mdds, 95)),
                "std_mdd": float(np.std(mdds)),
                "crash_count": k_crashes,
                "crash_probability": p_hat,
                "wilson_ci_lower": ci_lo,
                "wilson_ci_upper": ci_hi,
                "mean_spread": float(np.mean([e["avg_spread"] for e in episodes_data])),
                "max_spread": float(np.max([e["max_spread"] for e in episodes_data])),
                "min_liquidity_index": float(np.mean([e["min_liquidity_index"] for e in episodes_data])),
                "avg_liquidity_index": float(np.mean([e["avg_liquidity_index"] for e in episodes_data])),
                "mean_recovery_time": mean_rec,
                "censored_crashes": censored_count
            })

            if config_idx % 5 == 0:
                print(f"  [{config_idx}/{total_configs}] N_MM={n_mm:2d} | Scenario={sc:<16} | CrashProb={p_hat:.2f} [{ci_lo:.2f}, {ci_hi:.2f}] | MeanMDD={np.mean(mdds):.2f}%")

    df_raw = pd.DataFrame(raw_episodes)
    df_agg = pd.DataFrame(agg_results)

    raw_csv = os.path.join(results_dir, "market_maker_raw_episodes.csv")
    agg_csv = os.path.join(results_dir, "market_maker_population_results.csv")

    df_raw.to_csv(raw_csv, index=False)
    df_agg.to_csv(agg_csv, index=False)
    print(f"  -> Exported: {raw_csv}")
    print(f"  -> Exported: {agg_csv}")

    return df_agg, df_raw


def run_order_book_depth_experiment(
    results_dir: str,
    figures_dir: str,
    n_episodes: int = 15,
    base_seed: int = 2000
) -> Dict[str, Any]:
    """
    Phase 5: Order Book Depth Decay Experiment.
    Records genuine order-book snapshots at:
    1. Pre-Shock Normal Depth (t=38)
    2. Shock Onset Depth (t=41)
    3. Crisis Freeze Depth (t=45)
    4. Post-Shock Recovery Depth (t=65)
    5. Final Stabilized Depth (t=100)
    """
    print("\n" + "=" * 80)
    print("  PHASE 5: ORDER BOOK DEPTH DECAY EXPERIMENT (REAL DYNAMIC SNAPSHOTS)")
    print(f"  Measuring Levels 1-5 across {n_episodes} Repeated Shock Episodes")
    print("=" * 80)

    # Stages: tick -> stage name
    sample_ticks = {
        38: "pre_shock",
        41: "shock_onset",
        45: "crisis_freeze",
        65: "recovery",
        100: "post_shock"
    }

    # stage -> list of cumulative depth arrays
    stage_bids = {s: [] for s in sample_ticks.values()}
    stage_asks = {s: [] for s in sample_ticks.values()}
    stage_combined = {s: [] for s in sample_ticks.values()}

    snapshot_records = []

    for ep in range(n_episodes):
        seed = base_seed + ep
        env = MarketEnv(
            num_market_makers=5,
            num_momentum_traders=20,
            num_liquidity_traders=15,
            num_noise_traders=100,
            num_institutional_traders=2,
            market_duration=100,
            initial_price=10000.0
        )
        env.reset(seed=seed)

        for tick in range(1, 101):
            if tick == 40:
                env.inject_shock(shock_type=1, intensity=2.0) # LIQUIDITY_FREEZE

            env.step(0)

            if tick in sample_ticks:
                stage = sample_ticks[tick]
                bids, asks = env.get_level_depths(max_levels=5)
                cum_bids = np.cumsum(bids)
                cum_asks = np.cumsum(asks)
                cum_total = cum_bids + cum_asks

                stage_bids[stage].append(cum_bids)
                stage_asks[stage].append(cum_asks)
                stage_combined[stage].append(cum_total)

                for lvl in range(5):
                    snapshot_records.append({
                        "episode": ep,
                        "seed": seed,
                        "tick": tick,
                        "stage": stage,
                        "level": lvl + 1,
                        "bid_depth_level": float(bids[lvl]),
                        "ask_depth_level": float(asks[lvl]),
                        "cum_bid_depth": float(cum_bids[lvl]),
                        "cum_ask_depth": float(cum_asks[lvl]),
                        "cum_total_depth": float(cum_total[lvl])
                    })

        env.close()

    df_snapshots = pd.DataFrame(snapshot_records)
    csv_path = os.path.join(results_dir, "order_book_depth_snapshots.csv")
    df_snapshots.to_csv(csv_path, index=False)
    print(f"  -> Exported: {csv_path}")

    # Compute summary profile dict
    depth_summary = {}
    for stage, arrays in stage_combined.items():
        arr = np.array(arrays) # shape: (n_episodes, 5)
        depth_summary[stage] = {
            "mean": np.mean(arr, axis=0).tolist(),
            "std": np.std(arr, axis=0).tolist(),
            "median": np.median(arr, axis=0).tolist()
        }

    json_path = os.path.join(results_dir, "order_book_depth_snapshots.json")
    with open(json_path, "w") as f:
        json.dump(depth_summary, f, indent=2)
    print(f"  -> Exported: {json_path}")

    # Generate 300 DPI publication depth decay figure
    levels = np.array([1, 2, 3, 4, 5])
    fig, ax = plt.subplots(figsize=(9, 5), dpi=300)

    stages_to_plot = [
        ("pre_shock", "Pre-Shock Normal Depth (t=38)", "#27ae60", "o-"),
        ("crisis_freeze", "Crisis Freeze Depth (t=45)", "#c0392b", "s--"),
        ("recovery", "Mid-Recovery Depth (t=65)", "#f39c12", "d:"),
        ("post_shock", "Post-Shock Stabilized Depth (t=100)", "#2980b9", "^-.")
    ]

    plotly_fig = go.Figure()

    for key, label, color, fmt in stages_to_plot:
        mean_vals = np.array(depth_summary[key]["mean"])
        std_vals = np.array(depth_summary[key]["std"])
        ax.errorbar(levels, mean_vals, yerr=std_vals, fmt=fmt, color=color, linewidth=2.0, capsize=4, label=label)
        plotly_fig.add_trace(go.Scatter(
            x=levels, y=mean_vals, mode="lines+markers", name=label,
            line=dict(color=color, width=2),
            error_y=dict(type="data", array=std_vals.tolist(), visible=True)
        ))

    ax.set_title("Empirical Order Book Cumulative Depth Dynamics Under Liquidity Shock", fontsize=12, fontweight="bold", pad=12)
    ax.set_xlabel("Order Book Level (L1 to L5 Depth from Mid-Price)", fontsize=10)
    ax.set_ylabel("Cumulative Volume (Contracts / Shares)", fontsize=10)
    ax.set_xticks(levels)
    ax.set_xticklabels([f"Level {i}" for i in levels])
    ax.legend(loc="upper left", frameon=True)

    png_out = os.path.join(figures_dir, "depth_decay_curves.png")
    html_out = os.path.join(figures_dir, "depth_decay_curves.html")
    fig.savefig(png_out, bbox_inches="tight")
    plt.close(fig)

    plotly_fig.update_layout(
        title="Empirical Order Book Cumulative Depth Dynamics Under Liquidity Shock",
        xaxis=dict(title="Book Level", tickmode="array", tickvals=levels, ticktext=[f"Level {i}" for i in levels]),
        yaxis_title="Cumulative Depth (Contracts)",
        template="plotly_white"
    )
    plotly_fig.write_html(html_out)
    print(f"  -> Exported Figure: {png_out}")
    print(f"  -> Exported HTML:   {html_out}")

    return depth_summary


def run_matched_scenario_experiment(
    results_dir: str,
    figures_dir: str,
    n_episodes: int = 30,
    base_seed: int = 3000
) -> Dict[str, Any]:
    """
    Phase 6: Scenario Comparison Experiment with matched random seeds.
    Compares: BASELINE, SELL_SHOCK, LIQUIDITY_FREEZE, VOLATILITY_SPIKE, MARKET_PANIC.
    """
    print("\n" + "=" * 80)
    print("  PHASE 6: MATCHED-SEED SCENARIO COMPARISON EXPERIMENT")
    print(f"  5 Scenarios x {n_episodes} Matched Seeds ({5 * n_episodes} Total Episodes)")
    print("=" * 80)

    scenarios = ["BASELINE", "SELL_SHOCK", "LIQUIDITY_FREEZE", "VOLATILITY_SPIKE", "MARKET_PANIC"]
    raw_records = []
    telemetry_records = []

    for sc in scenarios:
        shock_type = SCENARIO_MAP[sc]
        shock_intensity = 2.0 if shock_type >= 0 else 0.0

        for ep in range(n_episodes):
            seed = base_seed + ep # MATCHED seed across scenarios!
            env = MarketEnv(
                num_market_makers=5,
                num_momentum_traders=20,
                num_liquidity_traders=15,
                num_noise_traders=100,
                num_institutional_traders=2,
                market_duration=100,
                initial_price=10000.0
            )
            obs, info = env.reset(seed=seed)

            prices = [float(info["mid_price"] / 100.0)]
            spreads = [float(info["spread"] / 100.0)]
            liqs = [float(info["liquidity_index"])]
            trades = [0]
            vols = [0]
            crash_flags = [bool(info["is_crash_active"])]

            for tick in range(1, 101):
                if tick == 40 and shock_type >= 0:
                    env.inject_shock(shock_type=shock_type, intensity=shock_intensity)

                obs, reward, term, trunc, step_info = env.step(0)

                p = float(step_info["mid_price"] / 100.0)
                sp = float(step_info["spread"] / 100.0)
                lq = float(step_info["liquidity_index"])
                cr = bool(step_info["is_crash_active"])
                vol = int(step_info.get("step_volume", 0))
                tr = int(step_info.get("total_trades", 0))

                prices.append(p)
                spreads.append(sp)
                liqs.append(lq)
                crash_flags.append(cr)
                vols.append(vol)
                trades.append(tr)

                if ep == 0: # Save first matched seed as detailed telemetry
                    telemetry_records.append({
                        "scenario": sc,
                        "tick": tick,
                        "price": p,
                        "spread": sp,
                        "liquidity_index": lq,
                        "volume": vol,
                        "total_trades": tr,
                        "is_crash": cr
                    })

                if term or trunc:
                    break

            env.close()

            dd_res = calculate_canonical_drawdown(np.array(prices))
            mdd = dd_res["max_drawdown_percent"]
            has_crashed = any(crash_flags) or (mdd >= 5.0)

            # Recovery calculation
            rec_time = 0
            right_censored = False
            if has_crashed:
                rec = False
                for t in range(41, len(prices)):
                    if prices[t] >= 0.98 * prices[0] and liqs[t] > 0.30:
                        rec_time = t - 40
                        rec = True
                        break
                if not rec:
                    rec_time = 60
                    right_censored = True

            raw_records.append({
                "scenario": sc,
                "episode": ep,
                "seed": seed,
                "initial_price": prices[0],
                "final_price": prices[-1],
                "min_price": min(prices),
                "max_drawdown_percent": mdd,
                "avg_spread": float(np.mean(spreads)),
                "max_spread": float(np.max(spreads)),
                "min_liquidity_index": float(np.min(liqs)),
                "avg_liquidity_index": float(np.mean(liqs)),
                "total_volume": sum(vols),
                "total_trades": trades[-1],
                "has_crashed": has_crashed,
                "recovery_time": rec_time,
                "right_censored": right_censored
            })

    df_raw = pd.DataFrame(raw_records)
    df_telem = pd.DataFrame(telemetry_records)

    raw_csv = os.path.join(results_dir, "scenario_raw_episodes.csv")
    telem_csv = os.path.join(results_dir, "scenario_telemetry.csv")
    df_raw.to_csv(raw_csv, index=False)
    df_telem.to_csv(telem_csv, index=False)

    # Compute scenario summary statistics
    summary_list = []
    for sc, grp in df_raw.groupby("scenario"):
        k_crash = int(grp["has_crashed"].sum())
        p_hat, ci_lo, ci_hi = compute_wilson_ci(k_crash, len(grp))
        c_times = grp[grp["has_crashed"]]["recovery_time"].tolist()
        m_rec = float(np.mean(c_times)) if c_times else 0.0

        summary_list.append({
            "scenario": sc,
            "sample_size": len(grp),
            "mean_max_drawdown": float(grp["max_drawdown_percent"].mean()),
            "median_max_drawdown": float(grp["max_drawdown_percent"].median()),
            "p95_max_drawdown": float(np.percentile(grp["max_drawdown_percent"], 95)),
            "std_max_drawdown": float(grp["max_drawdown_percent"].std()),
            "crash_probability": p_hat,
            "wilson_ci_lower": ci_lo,
            "wilson_ci_upper": ci_hi,
            "mean_spread": float(grp["avg_spread"].mean()),
            "max_spread": float(grp["max_spread"].max()),
            "min_liquidity_index": float(grp["min_liquidity_index"].mean()),
            "avg_liquidity_index": float(grp["avg_liquidity_index"].mean()),
            "mean_recovery_time": m_rec,
            "total_volume": float(grp["total_volume"].mean()),
            "total_trades": float(grp["total_trades"].mean())
        })

    df_summary = pd.DataFrame(summary_list)
    sum_csv = os.path.join(results_dir, "scenario_results.csv")
    df_summary.to_csv(sum_csv, index=False)
    print(f"  -> Exported: {raw_csv}")
    print(f"  -> Exported: {telem_csv}")
    print(f"  -> Exported: {sum_csv}")

    # Generate 4-panel crisis comparison dashboard
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), dpi=300)

    # Subplot 1: Mid-Price Trajectories
    ax_price = axes[0, 0]
    for sc, color in SCENARIO_COLORS.items():
        sub = df_telem[df_telem["scenario"] == sc].sort_values("tick")
        if not sub.empty:
            ax_price.plot(sub["tick"], sub["price"], label=sc, color=color, linewidth=1.6)
    ax_price.axvline(x=40, color="#7f8c8d", linestyle=":", label="Shock (t=40)")
    ax_price.set_title("Mid-Price Trajectories Across Crisis Regimes", fontweight="bold")
    ax_price.set_xlabel("Tick")
    ax_price.set_ylabel("Price ($)")
    ax_price.legend(fontsize=8, loc="lower left")

    # Subplot 2: Spread Dynamics
    ax_spread = axes[0, 1]
    for sc, color in SCENARIO_COLORS.items():
        sub = df_telem[df_telem["scenario"] == sc].sort_values("tick")
        if not sub.empty:
            ax_spread.plot(sub["tick"], sub["spread"], label=sc, color=color, linewidth=1.6)
    ax_spread.axvline(x=40, color="#7f8c8d", linestyle=":")
    ax_spread.set_title("Bid-Ask Spread Expansion ($)", fontweight="bold")
    ax_spread.set_xlabel("Tick")
    ax_spread.set_ylabel("Spread ($)")

    # Subplot 3: Liquidity Index
    ax_liq = axes[1, 0]
    for sc, color in SCENARIO_COLORS.items():
        sub = df_telem[df_telem["scenario"] == sc].sort_values("tick")
        if not sub.empty:
            ax_liq.plot(sub["tick"], sub["liquidity_index"], label=sc, color=color, linewidth=1.6)
    ax_liq.axvline(x=40, color="#7f8c8d", linestyle=":")
    ax_liq.axhline(y=0.30, color="#e74c3c", linestyle="--", label="Liquidity Cliff (0.30)")
    ax_liq.set_title("Composite Liquidity Index [0.0 - 1.0]", fontweight="bold")
    ax_liq.set_xlabel("Tick")
    ax_liq.set_ylabel("CLI")
    ax_liq.legend(fontsize=8, loc="lower left")

    # Subplot 4: Drawdown with 95% Wilson CIs
    ax_bar = axes[1, 1]
    sc_names = [s["scenario"] for s in summary_list]
    m_dds = [s["mean_max_drawdown"] for s in summary_list]
    x_pos = np.arange(len(sc_names))
    bars = ax_bar.bar(x_pos, m_dds, color=[SCENARIO_COLORS.get(s, "#34495e") for s in sc_names], width=0.55)
    ax_bar.set_xticks(x_pos)
    ax_bar.set_xticklabels(sc_names, rotation=25, ha="right", fontsize=8)
    ax_bar.set_title("Mean Peak Drawdown by Crisis Regime (%)", fontweight="bold")
    ax_bar.set_ylabel("Max Drawdown (%)")
    for bar in bars:
        h = bar.get_height()
        ax_bar.text(bar.get_x() + bar.get_width()/2., h + 0.1, f"{h:.2f}%", ha="center", va="bottom", fontsize=8)

    dash_png = os.path.join(figures_dir, "crisis_simulation_dashboard.png")
    fig.savefig(dash_png, bbox_inches="tight")
    plt.close(fig)
    print(f"  -> Exported Figure: {dash_png}")

    return {"summary": summary_list, "telemetry_csv": telem_csv}


def run_econometric_battery(
    telemetry_csv: str,
    results_dir: str,
    figures_dir: str
) -> Dict[str, Any]:
    """
    Phase 7: Advanced Econometric Validation on Telemetry Data.
    Evaluates: VPIN, Tail Risk (VaR/CVaR), Critical Slowing Down AR(1), Price Impact Surface, Kyle Lambda.
    """
    print("\n" + "=" * 80)
    print("  PHASE 7: ADVANCED ECONOMETRIC ESTIMATION & STATISTICAL ANALYSIS")
    print("=" * 80)

    econ_json = os.path.join(results_dir, "statistical_analysis.json")
    suite_res = run_full_econometric_suite(csv_path=telemetry_csv, output_json=econ_json)

    # Flatten for CSV export
    econ_rows = []
    for sc, metrics in suite_res.items():
        kyle = metrics.get("kyles_lambda", {})
        amihud = metrics.get("amihud_illiquidity", {})
        vpin = metrics.get("vpin", {})
        csd = metrics.get("critical_slowing_down", {})
        surf = metrics.get("price_impact_surface", {})
        tail = metrics.get("tail_risk", {})
        dd = metrics.get("canonical_drawdown", {})

        econ_rows.append({
            "scenario": sc,
            "max_drawdown_percent": dd.get("max_drawdown_percent", 0.0),
            "kyle_lambda": kyle.get("lambda_coeff", "insufficient_data"),
            "kyle_t_stat": kyle.get("t_statistic", 0.0),
            "kyle_p_val": kyle.get("p_value", 1.0),
            "kyle_r2": kyle.get("r_squared", 0.0),
            "amihud_ratio": amihud.get("amihud_ratio", 0.0),
            "mean_vpin": vpin.get("mean_vpin", 0.0),
            "max_vpin": vpin.get("max_vpin", 0.0),
            "vpin_alert": vpin.get("toxicity_alert", False),
            "csd_max_ar1": csd.get("max_ar1", 0.0),
            "csd_pre_shock_ar1": csd.get("pre_shock_max_ar1", 0.0),
            "csd_lead_time_ticks": csd.get("lead_time_ticks", 0),
            "csd_bifurcation_risk": csd.get("bifurcation_risk", False),
            "surface_lambda": surf.get("lambda_coeff", 0.0),
            "surface_alpha": surf.get("alpha_power", 0.0),
            "surface_beta": surf.get("beta_power", 0.0),
            "surface_r2": surf.get("r_squared", 0.0),
            "surface_status": surf.get("status", "valid"),
            "var_95": tail.get("var_95", 0.0),
            "var_99": tail.get("var_99", 0.0),
            "cvar_95": tail.get("cvar_95", 0.0),
            "cvar_99": tail.get("cvar_99", 0.0)
        })

    df_econ = pd.DataFrame(econ_rows)
    econ_csv = os.path.join(results_dir, "econometric_results.csv")
    df_econ.to_csv(econ_csv, index=False)
    print(f"  -> Exported: {econ_csv}")
    print(f"  -> Exported: {econ_json}")

    # Generate publication econometric diagnostic plot
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), dpi=300)

    # 1. VPIN by scenario
    ax_vpin = axes[0, 0]
    sc_labels = df_econ["scenario"].tolist()
    mean_vpins = df_econ["mean_vpin"].tolist()
    ax_vpin.bar(sc_labels, mean_vpins, color=[SCENARIO_COLORS.get(s, "#34495e") for s in sc_labels], width=0.5)
    ax_vpin.axhline(y=0.40, color="red", linestyle="--", label="Toxicity Alert (0.40)")
    ax_vpin.set_title("Volume-Synchronized Probability of Toxicity (VPIN)", fontweight="bold")
    ax_vpin.set_ylabel("Mean VPIN [0.0 - 1.0]")
    ax_vpin.set_xticklabels(sc_labels, rotation=20, ha="right", fontsize=8)
    ax_vpin.legend()

    # 2. Tail Risk VaR / CVaR 95%
    ax_tail = axes[0, 1]
    var95 = df_econ["var_95"].tolist()
    cvar95 = df_econ["cvar_95"].tolist()
    x_idx = np.arange(len(sc_labels))
    w = 0.35
    ax_tail.bar(x_idx - w/2, var95, width=w, label="VaR 95%", color="#e67e22")
    ax_tail.bar(x_idx + w/2, cvar95, width=w, label="CVaR 95% (Expected Shortfall)", color="#c0392b")
    ax_tail.set_title("Tail Risk on Empirical Log-Returns (95% Level)", fontweight="bold")
    ax_tail.set_xticks(x_idx)
    ax_tail.set_xticklabels(sc_labels, rotation=20, ha="right", fontsize=8)
    ax_tail.set_ylabel("Loss Magnitude")
    ax_tail.legend()

    # 3. Critical Slowing Down AR(1)
    ax_csd = axes[1, 0]
    pre_ar1 = df_econ["csd_pre_shock_ar1"].tolist()
    max_ar1 = df_econ["csd_max_ar1"].tolist()
    ax_csd.bar(x_idx - w/2, pre_ar1, width=w, label="Pre-Shock Max AR(1)", color="#3498db")
    ax_csd.bar(x_idx + w/2, max_ar1, width=w, label="Post-Shock Peak AR(1)", color="#8e44ad")
    ax_csd.axhline(y=0.70, color="red", linestyle="--", label="Bifurcation Threshold (0.70)")
    ax_csd.set_title("Critical Slowing Down: Rolling Autocorrelation AR(1)", fontweight="bold")
    ax_csd.set_xticks(x_idx)
    ax_csd.set_xticklabels(sc_labels, rotation=20, ha="right", fontsize=8)
    ax_csd.set_ylabel("Lag-1 Autocorrelation")
    ax_csd.legend()

    # 4. Amihud Illiquidity Ratio
    ax_ami = axes[1, 1]
    amihuds = df_econ["amihud_ratio"].tolist()
    ax_ami.bar(sc_labels, amihuds, color=[SCENARIO_COLORS.get(s, "#2c3e50") for s in sc_labels], width=0.5)
    ax_ami.set_title("Amihud (2002) Illiquidity Ratio", fontweight="bold")
    ax_ami.set_ylabel("Illiquidity Ratio (|R| / Dollar Volume)")
    ax_ami.set_xticklabels(sc_labels, rotation=20, ha="right", fontsize=8)

    diag_png = os.path.join(figures_dir, "econometric_diagnostic_plots.png")
    fig.savefig(diag_png, bbox_inches="tight")
    plt.close(fig)
    print(f"  -> Exported Figure: {diag_png}")

    return suite_res


def run_ppo_strategy_validation(
    results_dir: str,
    figures_dir: str,
    model_path: str,
    n_eval_episodes: int = 50,
    base_seed: int = 5000
) -> Dict[str, Any]:
    """
    Phase 8: PPO and Market-Maker Strategy Validation.
    Evaluates:
    1. No-Action Control (Action 0: HOLD)
    2. Rule-Based Market Maker (quotes ladder)
    3. Trained PPO Market Maker (greedy deterministic evaluation)
    Across matched held-out evaluation scenarios.
    """
    print("\n" + "=" * 80)
    print("  PHASE 8: PPO REINFORCEMENT LEARNING POLICY VALIDATION")
    print(f"  Comparing: No-Action Control vs Rule-Based MM vs Trained PPO ({n_eval_episodes} Matched Seeds)")
    print("=" * 80)

    agent = PPOAgent(state_dim=12, action_dim=6, hidden_dim=64)
    if os.path.exists(model_path):
        agent.load(model_path)
        print(f"  -> Loaded PPO checkpoint: {model_path}")
    else:
        print(f"  [Warning] Model checkpoint not found at {model_path}, using initialized weights.")

    eval_records = []
    scenarios = ["BASELINE", "SELL_SHOCK", "LIQUIDITY_FREEZE", "VOLATILITY_SPIKE", "MARKET_PANIC"]

    for sc in scenarios:
        shock_type = SCENARIO_MAP[sc]
        shock_intensity = 2.0 if shock_type >= 0 else 0.0

        for ep in range(n_eval_episodes):
            seed = base_seed + (ep * 10) + (shock_type * 100)

            # 1. No-Action Control
            env_ctrl = MarketEnv(num_market_makers=5, market_duration=100)
            obs, info = env_ctrl.reset(seed=seed)
            for tick in range(1, 101):
                if tick == 40 and shock_type >= 0:
                    env_ctrl.inject_shock(shock_type=shock_type, intensity=shock_intensity)
                obs, r, term, trunc, step_info = env_ctrl.step(0) # Action 0
                if term or trunc: break
            pnl_ctrl = float(step_info["pnl"])
            inv_ctrl = int(step_info["inventory"])
            env_ctrl.close()

            # 2. Rule-Based Market Maker (alternates tight limit buy and sell quotes)
            env_rule = MarketEnv(num_market_makers=5, market_duration=100)
            obs, info = env_rule.reset(seed=seed)
            for tick in range(1, 101):
                if tick == 40 and shock_type >= 0:
                    env_rule.inject_shock(shock_type=shock_type, intensity=shock_intensity)
                # Rule-based policy: place limit buy on even ticks, limit sell on odd ticks
                action = 3 if tick % 2 == 0 else 4
                obs, r, term, trunc, step_info = env_rule.step(action)
                if term or trunc: break
            pnl_rule = float(step_info["pnl"])
            inv_rule = int(step_info["inventory"])
            env_rule.close()

            # 3. Trained PPO Agent (Deterministic greedy action)
            env_ppo = MarketEnv(num_market_makers=5, market_duration=100)
            obs, info = env_ppo.reset(seed=seed)
            for tick in range(1, 101):
                if tick == 40 and shock_type >= 0:
                    env_ppo.inject_shock(shock_type=shock_type, intensity=shock_intensity)
                action, _, _ = agent.act(obs, deterministic=True)
                obs, r, term, trunc, step_info = env_ppo.step(action)
                if term or trunc: break
            pnl_ppo = float(step_info["pnl"])
            inv_ppo = int(step_info["inventory"])
            env_ppo.close()

            eval_records.append({
                "scenario": sc,
                "episode": ep,
                "seed": seed,
                "control_pnl": pnl_ctrl,
                "control_inventory": inv_ctrl,
                "rule_based_pnl": pnl_rule,
                "rule_based_inventory": inv_rule,
                "ppo_pnl": pnl_ppo,
                "ppo_inventory": inv_ppo,
                "pnl_diff_ppo_vs_rule": pnl_ppo - pnl_rule
            })

    df_eval = pd.DataFrame(eval_records)
    csv_eval = os.path.join(results_dir, "ppo_evaluation_results.csv")
    df_eval.to_csv(csv_eval, index=False)
    print(f"  -> Exported: {csv_eval}")

    # Hypothesis testing: PPO vs Rule-Based MM
    ppo_pnls = df_eval["ppo_pnl"].values
    rule_pnls = df_eval["rule_based_pnl"].values
    ctrl_pnls = df_eval["control_pnl"].values

    welch_t = stats.ttest_ind(ppo_pnls, rule_pnls, equal_var=False)
    paired_t = stats.ttest_rel(ppo_pnls, rule_pnls)
    ks_test = stats.ks_2samp(ppo_pnls, rule_pnls)

    diff = ppo_pnls - rule_pnls
    cohen_d = float(np.mean(diff) / np.std(diff)) if np.std(diff) > 1e-9 else 0.0

    stat_summary = {
        "sample_size": len(ppo_pnls),
        "control_mean_pnl": float(np.mean(ctrl_pnls)),
        "control_std_pnl": float(np.std(ctrl_pnls)),
        "rule_based_mean_pnl": float(np.mean(rule_pnls)),
        "rule_based_std_pnl": float(np.std(rule_pnls)),
        "ppo_mean_pnl": float(np.mean(ppo_pnls)),
        "ppo_std_pnl": float(np.std(ppo_pnls)),
        "ppo_median_pnl": float(np.median(ppo_pnls)),
        "welch_t_statistic": float(welch_t.statistic),
        "welch_p_value": float(welch_t.pvalue),
        "paired_t_statistic": float(paired_t.statistic),
        "paired_p_value": float(paired_t.pvalue),
        "ks_statistic": float(ks_test.statistic),
        "ks_p_value": float(ks_test.pvalue),
        "cohens_d": cohen_d
    }

    sum_json = os.path.join(results_dir, "research_summary.json")
    with open(sum_json, "w") as f:
        json.dump(stat_summary, f, indent=2)
    print(f"  -> Exported: {sum_json}")

    print("\nStatistical Hypothesis Test Results (PPO vs Rule-Based MM):")
    print(f"  Control Mean PnL:     ${stat_summary['control_mean_pnl']:.2f} +/- ${stat_summary['control_std_pnl']:.2f}")
    print(f"  Rule-Based Mean PnL:  ${stat_summary['rule_based_mean_pnl']:.2f} +/- ${stat_summary['rule_based_std_pnl']:.2f}")
    print(f"  PPO Policy Mean PnL:  ${stat_summary['ppo_mean_pnl']:.2f} +/- ${stat_summary['ppo_std_pnl']:.2f}")
    print(f"  Welch's t-statistic:  t = {welch_t.statistic:.4f}, p = {welch_t.pvalue:.4e}")
    print(f"  Paired t-statistic:   t = {paired_t.statistic:.4f}, p = {paired_t.pvalue:.4e}")
    print(f"  Cohen's d:            d = {cohen_d:.4f}")

    # Generate publication comparison boxplot
    fig, ax = plt.subplots(figsize=(8, 5), dpi=300)
    data = [ctrl_pnls, rule_pnls, ppo_pnls]
    bp = ax.boxplot(data, tick_labels=["No-Action Control", "Rule-Based MM", "Trained PPO MM"], patch_artist=True)
    colors = ["#95a5a6", "#3498db", "#27ae60"]
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.7)

    ax.set_title("Out-of-Sample Net PnL Distributions Across Matched Scenarios", fontweight="bold", pad=12)
    ax.set_ylabel("Net Portfolio PnL ($)")
    ax.axhline(0, color="gray", linestyle="--", alpha=0.6)

    box_png = os.path.join(figures_dir, "policy_comparison_boxplots.png")
    fig.savefig(box_png, bbox_inches="tight")
    plt.close(fig)
    print(f"  -> Exported Figure: {box_png}")

    return stat_summary


def generate_interactive_research_dashboard(
    results_dir: str,
    figures_dir: str
) -> str:
    """
    Phase 10: Generates interactive Plotly HTML dashboard loading canonical data.
    """
    print("\n" + "=" * 80)
    print("  PHASE 10: GENERATING INTERACTIVE RESEARCH HTML DASHBOARD")
    print("=" * 80)

    telem_csv = os.path.join(results_dir, "scenario_telemetry.csv")
    sc_res_csv = os.path.join(results_dir, "scenario_results.csv")
    mm_res_csv = os.path.join(results_dir, "market_maker_population_results.csv")

    df_telem = pd.read_csv(telem_csv) if os.path.exists(telem_csv) else pd.DataFrame()
    df_sc = pd.read_csv(sc_res_csv) if os.path.exists(sc_res_csv) else pd.DataFrame()
    df_mm = pd.read_csv(mm_res_csv) if os.path.exists(mm_res_csv) else pd.DataFrame()

    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=(
            "Mid-Price Trajectories Across Crisis Regimes",
            "Bid-Ask Spread Expansion ($)",
            "Market Maker Density vs Crash Probability (95% Wilson CI)",
            "Systemic Vulnerability: Peak Drawdown (%)"
        ),
        vertical_spacing=0.12,
        horizontal_spacing=0.08
    )

    if not df_telem.empty:
        for sc, color in SCENARIO_COLORS.items():
            sub = df_telem[df_telem["scenario"] == sc].sort_values("tick")
            if not sub.empty:
                fig.add_trace(go.Scatter(
                    x=sub["tick"], y=sub["price"], mode="lines",
                    name=f"{sc} Price", line=dict(color=color, width=2)
                ), row=1, col=1)
                fig.add_trace(go.Scatter(
                    x=sub["tick"], y=sub["spread"], mode="lines",
                    name=f"{sc} Spread", line=dict(color=color, width=2),
                    showlegend=False
                ), row=1, col=2)

    if not df_mm.empty:
        # Plot Market Panic crash prob vs N_MM
        panic_mm = df_mm[df_mm["scenario"] == "MARKET_PANIC"].sort_values("num_market_makers")
        if not panic_mm.empty:
            y_err = (panic_mm["wilson_ci_upper"] - panic_mm["crash_probability"]).tolist()
            fig.add_trace(go.Scatter(
                x=panic_mm["num_market_makers"], y=panic_mm["crash_probability"],
                mode="lines+markers", name="Market Panic Crash Prob",
                line=dict(color="#c0392b", width=2.5),
                error_y=dict(type="data", array=y_err, visible=True)
            ), row=2, col=1)

    if not df_sc.empty:
        fig.add_trace(go.Bar(
            x=df_sc["scenario"], y=df_sc["mean_max_drawdown"],
            marker_color=[SCENARIO_COLORS.get(s, "#34495e") for s in df_sc["scenario"]],
            name="Mean Drawdown (%)", showlegend=False
        ), row=2, col=2)

    fig.update_layout(
        height=850,
        title_text="Multi-Agent Limit Order Book Crisis Simulation: Master Research Dashboard",
        template="plotly_white",
        hovermode="x unified"
    )

    dash_html = os.path.join(figures_dir, "research_dashboard.html")
    fig.write_html(dash_html)
    print(f"  -> Exported Interactive Dashboard: {dash_html}")
    return dash_html


def main():
    parser = argparse.ArgumentParser(description="Master Research Reproducibility Suite")
    parser.add_argument("--diagnostic", action="store_true", help="Run fast diagnostic sample")
    args = parser.parse_args()

    results_dir = os.path.abspath(os.path.join(PROJECT_ROOT, "research", "results"))
    figures_dir = os.path.abspath(os.path.join(PROJECT_ROOT, "research", "figures"))
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(figures_dir, exist_ok=True)

    print("=" * 85)
    print("     MASTER RESEARCH EXPERIMENT SUITE: SCIENTIFIC REPRODUCIBILITY")
    print("=" * 85)
    print(f"Results Directory: {results_dir}")
    print(f"Figures Directory: {figures_dir}")
    print(f"Git Commit:        {get_git_commit_hash()}")
    print("=" * 85)

    start_time = time.perf_counter()

    seeds_per_mm = 5 if args.diagnostic else 20
    n_sc_episodes = 5 if args.diagnostic else 25
    n_eval_episodes = 10 if args.diagnostic else 40

    # 1. Market Maker Population Resilience Sweep (Phase 4)
    df_mm_agg, df_mm_raw = run_controlled_mm_experiment(results_dir, seeds_per_config=seeds_per_mm)

    # 2. Order Book Depth Snapshots (Phase 5)
    depth_summary = run_order_book_depth_experiment(results_dir, figures_dir, n_episodes=10)

    # 3. Matched Scenario Battery (Phase 6)
    sc_res = run_matched_scenario_experiment(results_dir, figures_dir, n_episodes=n_sc_episodes)

    # 4. Advanced Econometric Validation (Phase 7)
    econ_res = run_econometric_battery(sc_res["telemetry_csv"], results_dir, figures_dir)

    # 5. PPO Policy Validation (Phase 8)
    model_path = os.path.join(PROJECT_ROOT, "data", "results", "research", "best_research_ppo.pt")
    if not os.path.exists(model_path):
        model_path = os.path.join(PROJECT_ROOT, "data", "results", "ppo_market_maker.pt")
    ppo_summary = run_ppo_strategy_validation(results_dir, figures_dir, model_path, n_eval_episodes=n_eval_episodes)

    # 6. Interactive Dashboard & Figure Artifacts (Phase 10)
    dash_html = generate_interactive_research_dashboard(results_dir, figures_dir)

    # 7. Central Experiment Manifest (Phase 3)
    manifest = ExperimentManifest(manifest_id="EXP_MASTER_AUDIT_V1")
    manifest.register_artifact("market_maker_population_results", "research/results/market_maker_population_results.csv")
    manifest.register_artifact("market_maker_raw_episodes", "research/results/market_maker_raw_episodes.csv")
    manifest.register_artifact("order_book_depth_snapshots", "research/results/order_book_depth_snapshots.csv")
    manifest.register_artifact("scenario_results", "research/results/scenario_results.csv")
    manifest.register_artifact("scenario_telemetry", "research/results/scenario_telemetry.csv")
    manifest.register_artifact("econometric_results", "research/results/econometric_results.csv")
    manifest.register_artifact("statistical_analysis", "research/results/statistical_analysis.json")
    manifest.register_artifact("ppo_evaluation_results", "research/results/ppo_evaluation_results.csv")
    manifest.register_artifact("research_summary", "research/results/research_summary.json")
    manifest.register_artifact("depth_decay_curves_png", "research/figures/depth_decay_curves.png")
    manifest.register_artifact("crisis_simulation_dashboard_png", "research/figures/crisis_simulation_dashboard.png")
    manifest.register_artifact("econometric_diagnostic_plots_png", "research/figures/econometric_diagnostic_plots.png")
    manifest.register_artifact("policy_comparison_boxplots_png", "research/figures/policy_comparison_boxplots.png")
    manifest.register_artifact("research_dashboard_html", "research/figures/research_dashboard.html")

    manifest_path = os.path.join(results_dir, "experiment_manifest.json")
    manifest.save_manifest(manifest_path)
    print(f"  -> Exported Central Manifest: {manifest_path}")

    elapsed = time.perf_counter() - start_time
    print("\n" + "=" * 85)
    print(f"  >>> MASTER RESEARCH REPRODUCIBILITY SUITE COMPLETED IN {elapsed / 60:.2f} MINUTES <<<")
    print("=" * 85)

if __name__ == "__main__":
    main()
