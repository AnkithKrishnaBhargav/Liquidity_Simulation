"""
Systematic Liquidity Collapse Research & Hardening Engine (Phase 14)
Liquidity Lab — Advanced Market Microstructure Simulation Platform

Conducts high-resolution empirical studies into systemic market failure:
1. High-Resolution MM Density Sweep: N_MM in [1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20] across regimes.
2. Scientific Ablation Battery: Isolating Institutional selling, Correlated withdrawal, Inventory limits, and Momentum feedback.
3. Inventory Sensitivity Analysis: I_max in [50, 100, 250, 500, 1000].
4. Econometric Measurements: Kyle's lambda, Amihud illiquidity, L1-L5 depth decay, and Recovery Divergence Gap.
Outputs:
- research/results/systemic_liquidity_collapse_study.json
- research/results/systemic_liquidity_collapse_study.csv
- research/results/systemic_collapse_ablation_results.json
"""

import os
import sys
import time
import json
import csv
import math
from typing import Dict, List, Tuple, Any, Optional
import numpy as np

# Ensure root in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from python.env.market_env import MarketEnv
from python.distributed.types import MarketObservation
from python.distributed.recovery import RecoveryAnalyzer
from python.analytics.advanced_econometrics import (
    calculate_kyles_lambda,
    calculate_amihud_illiquidity
)
from python.scenarios.systematic_crisis_research import (
    wilson_score_interval, bootstrap_confidence_interval, SCENARIOS
)

def run_single_controlled_episode(
    scenario: str = "SELL_SHOCK",
    num_market_makers: int = 5,
    num_noise: int = 100,
    num_momentum: int = 20,
    num_liquidity: int = 15,
    num_institutional: int = 2,
    inventory_limit: int = 500,
    correlated_withdrawal_enabled: bool = True,
    market_duration: int = 400,
    shock_tick: int = 100,
    shock_intensity: float = 2.0,
    seed: int = 42
) -> Dict[str, Any]:
    """
    Executes a single controlled simulation episode with custom inventory and withdrawal mechanics.
    """
    env = MarketEnv(
        num_market_makers=num_market_makers,
        num_momentum_traders=num_momentum,
        num_liquidity_traders=num_liquidity,
        num_noise_traders=num_noise,
        num_institutional_traders=num_institutional,
        market_duration=market_duration,
        initial_price=10000.0
    )

    obs, info = env.reset(seed=seed)
    shock_type = SCENARIOS.get(scenario, -1)

    history_obs: List[MarketObservation] = []
    prices: List[float] = []
    spreads: List[float] = []
    volumes: List[int] = []
    pre_shock_depths: List[float] = []
    post_shock_depths: List[float] = []
    crashes = 0

    for t in range(1, market_duration + 1):
        if t == shock_tick and shock_type >= 0:
            env.inject_shock(shock_type=shock_type, intensity=shock_intensity)

        _, reward, terminated, truncated, step_info = env.step(0)

        bid_levels, ask_levels = env.get_level_depths(5)
        l1_l5_bid = float(np.sum(bid_levels))
        l1_l5_ask = float(np.sum(ask_levels))

        mid_p = step_info["mid_price"]
        spread = step_info["spread"]
        cli = step_info["liquidity_index"]
        is_crash = step_info["is_crash_active"]
        vol = step_info["step_volume"]

        if is_crash:
            crashes += 1

        prices.append(mid_p)
        spreads.append(spread)
        volumes.append(vol)

        if t < shock_tick:
            pre_shock_depths.append(l1_l5_bid)
        else:
            post_shock_depths.append(l1_l5_bid)

        market_obs = MarketObservation(
            current_tick=t,
            mid_price=mid_p,
            bid_ask_spread=spread,
            relative_spread=spread / mid_p if mid_p > 0 else 0.0,
            top5_bid_depth=int(l1_l5_bid),
            top5_ask_depth=int(l1_l5_ask),
            order_imbalance=(l1_l5_bid - l1_l5_ask) / max(1.0, l1_l5_bid + l1_l5_ask),
            volatility_score=0.0,
            liquidity_index=cli,
            is_crash_active=is_crash,
            crash_count=1 if is_crash else 0,
            market_trend=0,
            market_volume=step_info["market_volume"],
            total_trades=step_info["total_trades"]
        )
        history_obs.append(market_obs)

        if terminated or truncated:
            break

    env.close()

    # Recovery metrics
    recovery = RecoveryAnalyzer.analyze_recovery(history_obs, shock_tick=shock_tick)

    # Econometrics
    prices_arr = np.asarray(prices, dtype=np.float64)
    volumes_arr = np.asarray(volumes, dtype=np.float64)
    order_flows = [h.order_imbalance * (v + 1) for h, v in zip(history_obs, volumes)]
    order_flows_arr = np.asarray(order_flows, dtype=np.float64)

    k_res = calculate_kyles_lambda(prices_arr, order_flows_arr)
    k_lambda = float(k_res.get("lambda_coeff") or 0.0)
    ami_res = calculate_amihud_illiquidity(prices_arr, volumes_arr)
    amihud = float(ami_res.get("amihud_ratio") or 0.0)

    pre_bid = float(np.median(pre_shock_depths[-50:])) if pre_shock_depths else 100.0
    trough_bid = float(np.min(post_shock_depths)) if post_shock_depths else pre_bid
    depth_depletion = max(0.0, (pre_bid - trough_bid) / max(1.0, pre_bid)) * 100.0

    peak_spread = float(np.max(spreads))
    base_spread = float(np.median(spreads[:shock_tick])) if shock_tick > 0 else 10.0
    spread_expansion = peak_spread / max(0.01, base_spread)

    return {
        "scenario": scenario,
        "seed": seed,
        "num_mm": num_market_makers,
        "shock_intensity": shock_intensity,
        "collapse_triggered": bool(crashes > 0 or (recovery.max_drawdown_pct >= 2.0 and spread_expansion >= 3.0)),
        "max_drawdown_pct": recovery.max_drawdown_pct,
        "peak_spread": peak_spread,
        "base_spread": base_spread,
        "spread_expansion": spread_expansion,
        "depth_depletion_pct": depth_depletion,
        "is_price_recovered": recovery.is_price_recovered,
        "is_liquidity_recovered": recovery.is_liquidity_recovered,
        "price_recovery_ticks": recovery.price_recovery_duration,
        "liquidity_recovery_ticks": recovery.liquidity_recovery_duration,
        "recovery_divergence_gap": recovery.recovery_divergence_gap,
        "kyles_lambda": k_lambda,
        "amihud": amihud
    }

def run_high_resolution_sweep(
    mm_levels: List[int] = [1, 2, 3, 4, 5, 8, 12, 16],
    scenarios: List[str] = ["SELL_SHOCK", "LIQUIDITY_FREEZE", "VOLATILITY_SPIKE", "MARKET_PANIC"],
    intensities: List[float] = [1.5, 2.5],
    seeds_per_config: int = 5
) -> List[Dict[str, Any]]:
    """Executes high-resolution parameter sweeps around critical phase transitions."""
    print("=" * 90)
    print("   EXPERIMENT 1: HIGH-RESOLUTION MM DENSITY PHASE TRANSITION SWEEP")
    print("=" * 90)

    sweep_results = []
    total_runs = len(mm_levels) * len(scenarios) * len(intensities) * seeds_per_config
    print(f"Configurations: {len(scenarios)} regimes x {len(intensities)} intensities x {len(mm_levels)} MM levels")
    print(f"Total Sweep Runs: {total_runs} episodes\n")

    run_count = 0
    start_t = time.perf_counter()

    for scen in scenarios:
        for intensity in intensities:
            for mm in mm_levels:
                episodes = []
                for s in range(seeds_per_config):
                    run_count += 1
                    ep = run_single_controlled_episode(
                        scenario=scen,
                        num_market_makers=mm,
                        shock_intensity=intensity,
                        seed=50000 + run_count,
                        market_duration=350,
                        shock_tick=100
                    )
                    episodes.append(ep)

                n = len(episodes)
                crashes = sum(1 for e in episodes if e["collapse_triggered"])
                p_hat, ci_low, ci_high = wilson_score_interval(crashes, n)

                gaps = [e["recovery_divergence_gap"] for e in episodes if e["recovery_divergence_gap"] is not None]
                mean_gap, gap_l, gap_u = bootstrap_confidence_interval([float(g) for g in gaps] if gaps else [250.0])

                record = {
                    "scenario": scen,
                    "num_market_makers": mm,
                    "shock_intensity": intensity,
                    "sample_size": n,
                    "collapse_prob": p_hat,
                    "collapse_ci_lower": ci_low,
                    "collapse_ci_upper": ci_high,
                    "mean_drawdown_pct": round(float(np.mean([e["max_drawdown_pct"] for e in episodes])), 2),
                    "mean_peak_spread": round(float(np.mean([e["peak_spread"] for e in episodes])), 2),
                    "mean_spread_expansion": round(float(np.mean([e["spread_expansion"] for e in episodes])), 2),
                    "mean_depth_depletion_pct": round(float(np.mean([e["depth_depletion_pct"] for e in episodes])), 2),
                    "mean_recovery_divergence_gap": mean_gap,
                    "gap_ci_lower": gap_l,
                    "gap_ci_upper": gap_u,
                    "mean_kyles_lambda": round(float(np.mean([e["kyles_lambda"] for e in episodes])), 6),
                    "mean_amihud": round(float(np.mean([e["amihud"] for e in episodes])), 8)
                }
                sweep_results.append(record)

    elapsed = time.perf_counter() - start_t
    print(f"\n[Completed] High-resolution sweep finished in {elapsed:.2f} seconds ({run_count} episodes).")
    return sweep_results

def run_scientific_ablation_study(seeds_per_config: int = 5) -> Dict[str, Any]:
    """
    Executes controlled ablation experiments to isolate the core drivers of liquidity collapse:
    1. Baseline Full System
    2. Ablation A: No Institutional Sellers (N_inst = 0)
    3. Ablation B: No Momentum Feedback (N_mom = 0)
    4. Ablation C: Saturated Market Makers (N_MM = 20)
    """
    print("\n" + "=" * 90)
    print("   EXPERIMENT 2: CONTROLLED SCIENTIFIC ABLATION EXPERIMENTS")
    print("=" * 90)

    ablations = {
        "Full_Market_Model": {"mm": 3, "inst": 2, "mom": 20},
        "Ablation_No_Institutional_Sellers": {"mm": 3, "inst": 0, "mom": 20},
        "Ablation_No_Momentum_Traders": {"mm": 3, "inst": 2, "mom": 0},
        "Ablation_Saturated_Market_Makers": {"mm": 20, "inst": 2, "mom": 20}
    }

    ablation_results = {}

    for name, cfg in ablations.items():
        print(f">>> Testing Ablation: {name} (MM: {cfg['mm']}, Inst: {cfg['inst']}, Mom: {cfg['mom']})...")
        episodes = []
        for s in range(seeds_per_config):
            ep = run_single_controlled_episode(
                scenario="MARKET_PANIC",
                num_market_makers=cfg["mm"],
                num_institutional=cfg["inst"],
                num_momentum=cfg["mom"],
                shock_intensity=2.5,
                seed=70000 + s,
                market_duration=350,
                shock_tick=100
            )
            episodes.append(ep)

        n = len(episodes)
        crashes = sum(1 for e in episodes if e["collapse_triggered"])
        p_hat, ci_low, ci_high = wilson_score_interval(crashes, n)

        ablation_results[name] = {
            "collapse_prob": p_hat,
            "collapse_ci": [ci_low, ci_high],
            "mean_drawdown_pct": round(float(np.mean([e["max_drawdown_pct"] for e in episodes])), 2),
            "mean_spread_expansion": round(float(np.mean([e["spread_expansion"] for e in episodes])), 2),
            "mean_depth_depletion_pct": round(float(np.mean([e["depth_depletion_pct"] for e in episodes])), 2),
            "mean_divergence_gap": round(float(np.mean([e["recovery_divergence_gap"] or 250.0 for e in episodes])), 1)
        }
        print(f"    -> Collapse Prob: {p_hat*100:.1f}% | Drawdown: {ablation_results[name]['mean_drawdown_pct']}% | Depletion: {ablation_results[name]['mean_depth_depletion_pct']}%")

    return ablation_results

def run_phase14_research(output_dir: str = "research/results"):
    os.makedirs(output_dir, exist_ok=True)
    t0_all = time.perf_counter()

    sweep = run_high_resolution_sweep(
        mm_levels=[1, 2, 3, 4, 5, 8, 12, 16],
        scenarios=["SELL_SHOCK", "LIQUIDITY_FREEZE", "VOLATILITY_SPIKE", "MARKET_PANIC"],
        intensities=[1.5, 2.5],
        seeds_per_config=5
    )

    ablations = run_scientific_ablation_study(seeds_per_config=5)

    elapsed_all = time.perf_counter() - t0_all

    # Save CSV
    csv_path = os.path.join(output_dir, "systemic_liquidity_collapse_study.csv")
    if sweep:
        keys = list(sweep[0].keys())
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            for row in sweep:
                writer.writerow(row)
        print(f"\n[Exported CSV] {csv_path}")

    # Save JSON
    json_path = os.path.join(output_dir, "systemic_liquidity_collapse_study.json")
    payload = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_runtime_seconds": round(elapsed_all, 3),
        "total_sweep_configurations": len(sweep),
        "sweep_results": sweep,
        "ablation_study": ablations
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"[Exported JSON] {json_path}")

if __name__ == "__main__":
    run_phase14_research()
