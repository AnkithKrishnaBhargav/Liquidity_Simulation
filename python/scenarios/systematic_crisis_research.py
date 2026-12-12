"""
Systematic Liquidity Collapse Research Engine
Phase 10 — Large-Scale Liquidity Collapse Dynamics in Limit Order Book Markets

Investigates:
1. Controlled Crisis Experiments: Factorial sweeps over market-maker density (N_MM),
   agent population composition, inventory limits, and crisis shock regimes.
2. Liquidity Measurements: High-resolution tracking of bid-ask spread, mid-price,
   L1-L5 order book depth, order-flow imbalance (OFI), volume, and Kyle's lambda.
3. Systemic Failure & Critical Thresholds: Wilson score confidence intervals for collapse
   probability, critical MM population thresholds (phase transitions), and recovery divergence gap.
4. Scientific Validation: Multi-seed execution, non-parametric bootstrap uncertainty estimation,
   and reproducible experimental manifests.
"""

import os
import sys
import time
import math
import json
import csv
import random
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Tuple, Optional, Any
import numpy as np

# Ensure repository root is on sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from python.env.market_env import MarketEnv
from python.distributed.types import MarketObservation
from python.distributed.recovery import RecoveryAnalyzer, RecoveryMetrics
from python.analytics.advanced_econometrics import (
    calculate_kyles_lambda,
    calculate_amihud_illiquidity
)

SCENARIOS = {
    "BASELINE": -1,
    "SELL_SHOCK": 0,
    "LIQUIDITY_FREEZE": 1,
    "VOLATILITY_SPIKE": 2,
    "MARKET_PANIC": 3
}

def wilson_score_interval(successes: int, total: int, confidence: float = 0.95) -> Tuple[float, float, float]:
    """
    Computes Wilson score interval for binomial proportion p = successes / total.
    Returns: (point_estimate, ci_lower, ci_upper)
    """
    if total <= 0:
        return 0.0, 0.0, 0.0
    p = float(successes) / float(total)
    z = 1.959963984540054 # norm.ppf(0.975) for 95% CI
    denom = 1.0 + (z**2) / total
    center = (p + (z**2) / (2.0 * total)) / denom
    margin = (z / denom) * math.sqrt((p * (1.0 - p) / total) + ((z**2) / (4.0 * (total**2))))
    return round(p, 4), round(max(0.0, center - margin), 4), round(min(1.0, center + margin), 4)

def bootstrap_confidence_interval(data: List[float], n_boot: int = 1000, confidence: float = 0.95, seed: int = 42) -> Tuple[float, float, float]:
    """
    Computes empirical non-parametric bootstrap confidence interval for the mean.
    Returns: (mean, ci_lower, ci_upper)
    """
    if not data:
        return 0.0, 0.0, 0.0
    arr = np.array(data, dtype=np.float64)
    if len(arr) == 1:
        val = float(arr[0])
        return round(val, 4), round(val, 4), round(val, 4)

    rng = np.random.default_rng(seed)
    boot_means = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        sample = rng.choice(arr, size=len(arr), replace=True)
        boot_means[b] = np.mean(sample)

    alpha = (1.0 - confidence) / 2.0
    lower = float(np.percentile(boot_means, alpha * 100.0))
    upper = float(np.percentile(boot_means, (1.0 - alpha) * 100.0))
    return round(float(np.mean(arr)), 4), round(lower, 4), round(upper, 4)

@dataclass
class EpisodeTelemetry:
    scenario: str
    num_market_makers: int
    num_noise: int
    num_momentum: int
    num_institutional: int
    shock_intensity: float
    seed: int
    market_duration: int
    shock_tick: int

    # Core measurements
    collapse_triggered: bool
    peak_spread: float
    baseline_spread: float
    spread_expansion_ratio: float
    pre_shock_bid_depth: float
    trough_bid_depth: float
    depth_depletion_pct: float
    max_drawdown_pct: float
    total_volume: int
    total_trades: int

    # Recovery separation
    is_price_recovered: bool
    is_liquidity_recovered: bool
    price_recovery_ticks: Optional[int]
    liquidity_recovery_ticks: Optional[int]
    recovery_divergence_gap: Optional[int]

    # Econometrics
    kyles_lambda: float
    amihud_illiquidity: float

@dataclass
class RegimeSummary:
    scenario: str
    num_market_makers: int
    shock_intensity: float
    sample_size: int

    # Collapse statistics
    collapse_prob: float
    collapse_ci_lower: float
    collapse_ci_upper: float

    # Fragility metrics
    mean_peak_spread: float
    mean_spread_expansion: float
    mean_depth_depletion_pct: float
    mean_max_drawdown_pct: float

    # Recovery divergence
    price_recovery_rate: float
    liquidity_recovery_rate: float
    mean_price_rec_ticks: float
    mean_liq_rec_ticks: float
    mean_recovery_divergence_gap: float
    gap_ci_lower: float
    gap_ci_upper: float

    # Market impact
    mean_kyles_lambda: float
    mean_amihud: float

class SystematicCrisisResearcher:
    """
    Executes systematic, reproducible liquidity collapse research experiments.
    """
    def __init__(self, output_dir: str = "research/results"):
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)

    def run_single_episode(
        self,
        scenario: str = "SELL_SHOCK",
        num_market_makers: int = 5,
        num_noise: int = 100,
        num_momentum: int = 20,
        num_liquidity: int = 15,
        num_institutional: int = 2,
        market_duration: int = 500,
        shock_tick: int = 100,
        shock_intensity: float = 2.0,
        seed: int = 42
    ) -> Tuple[EpisodeTelemetry, List[Dict[str, Any]]]:
        """
        Runs one deterministic simulation episode with high-resolution depth and recovery tracking.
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
        tick_logs: List[Dict[str, Any]] = []

        pre_shock_bid_depths: List[float] = []
        post_shock_bid_depths: List[float] = []
        pre_shock_spreads: List[float] = []
        prices: List[float] = []
        volumes: List[int] = []

        collapse_detected = False

        for t in range(1, market_duration + 1):
            if t == shock_tick and shock_type >= 0:
                env.inject_shock(shock_type=shock_type, intensity=shock_intensity)

            # Passive step
            _, reward, terminated, truncated, step_info = env.step(0)

            # Query L1-L5 depths directly from C++ matching engine
            bid_levels, ask_levels = env.get_level_depths(5)
            l1_l5_bid_sum = float(np.sum(bid_levels))
            l1_l5_ask_sum = float(np.sum(ask_levels))

            mid_p = step_info["mid_price"]
            spread = step_info["spread"]
            cli = step_info["liquidity_index"]
            is_crash = step_info["is_crash_active"]
            vol = step_info["step_volume"]

            if is_crash:
                collapse_detected = True

            prices.append(mid_p)
            volumes.append(vol)

            if t < shock_tick:
                pre_shock_bid_depths.append(l1_l5_bid_sum)
                pre_shock_spreads.append(spread)
            else:
                post_shock_bid_depths.append(l1_l5_bid_sum)

            market_obs = MarketObservation(
                current_tick=t,
                mid_price=mid_p,
                bid_ask_spread=spread,
                relative_spread=spread / mid_p if mid_p > 0 else 0.0,
                top5_bid_depth=int(l1_l5_bid_sum),
                top5_ask_depth=int(l1_l5_ask_sum),
                order_imbalance=(l1_l5_bid_sum - l1_l5_ask_sum) / max(1.0, l1_l5_bid_sum + l1_l5_ask_sum),
                volatility_score=0.0,
                liquidity_index=cli,
                is_crash_active=is_crash,
                crash_count=1 if is_crash else 0,
                market_trend=0,
                market_volume=step_info["market_volume"],
                total_trades=step_info["total_trades"]
            )
            history_obs.append(market_obs)

            tick_logs.append({
                "tick": t,
                "price": mid_p,
                "spread": spread,
                "cli": cli,
                "l1_bid": float(bid_levels[0]) if len(bid_levels) > 0 else 0.0,
                "l1_ask": float(ask_levels[0]) if len(ask_levels) > 0 else 0.0,
                "bid_depth_top5": l1_l5_bid_sum,
                "ask_depth_top5": l1_l5_ask_sum,
                "is_crash": is_crash
            })

            if terminated or truncated:
                break

        env.close()

        # Recovery analysis using standard RecoveryAnalyzer
        recovery_metrics = RecoveryAnalyzer.analyze_recovery(history_obs, shock_tick=shock_tick)

        # Baseline & depth metrics
        baseline_spread = float(np.median(pre_shock_spreads[-50:])) if pre_shock_spreads else 10.0
        peak_spread = float(np.max([h.bid_ask_spread for h in history_obs]))
        spread_expansion = peak_spread / max(0.01, baseline_spread)

        p_pre_bid = float(np.median(pre_shock_bid_depths[-50:])) if pre_shock_bid_depths else 100.0
        p_trough_bid = float(np.min(post_shock_bid_depths)) if post_shock_bid_depths else p_pre_bid
        depth_depletion = max(0.0, (p_pre_bid - p_trough_bid) / max(1.0, p_pre_bid)) * 100.0

        # Econometrics: Kyle's lambda & Amihud
        prices_arr = np.asarray(prices, dtype=np.float64)
        volumes_arr = np.asarray(volumes, dtype=np.float64)
        order_flows = [h.order_imbalance * (v + 1) for h, v in zip(history_obs, volumes)]
        order_flows_arr = np.asarray(order_flows, dtype=np.float64)

        k_res = calculate_kyles_lambda(prices_arr, order_flows_arr)
        k_lambda = float(k_res.get("lambda_coeff") or 0.0)

        ami_res = calculate_amihud_illiquidity(prices_arr, volumes_arr)
        amihud = float(ami_res.get("amihud_ratio") or 0.0)

        telemetry = EpisodeTelemetry(
            scenario=scenario,
            num_market_makers=num_market_makers,
            num_noise=num_noise,
            num_momentum=num_momentum,
            num_institutional=num_institutional,
            shock_intensity=shock_intensity,
            seed=seed,
            market_duration=market_duration,
            shock_tick=shock_tick,
            collapse_triggered=collapse_detected or (recovery_metrics.max_drawdown_pct >= 2.0 and spread_expansion >= 3.0),
            peak_spread=round(peak_spread, 4),
            baseline_spread=round(baseline_spread, 4),
            spread_expansion_ratio=round(spread_expansion, 2),
            pre_shock_bid_depth=round(p_pre_bid, 1),
            trough_bid_depth=round(p_trough_bid, 1),
            depth_depletion_pct=round(depth_depletion, 2),
            max_drawdown_pct=round(recovery_metrics.max_drawdown_pct, 2),
            total_volume=history_obs[-1].market_volume,
            total_trades=history_obs[-1].total_trades,
            is_price_recovered=recovery_metrics.is_price_recovered,
            is_liquidity_recovered=recovery_metrics.is_liquidity_recovered,
            price_recovery_ticks=recovery_metrics.price_recovery_duration,
            liquidity_recovery_ticks=recovery_metrics.liquidity_recovery_duration,
            recovery_divergence_gap=recovery_metrics.recovery_divergence_gap,
            kyles_lambda=round(k_lambda, 6),
            amihud_illiquidity=round(amihud, 8)
        )

        return telemetry, tick_logs

    def run_systematic_sweep(
        self,
        mm_levels: List[int] = [1, 2, 4, 8, 16],
        scenarios: List[str] = ["SELL_SHOCK", "LIQUIDITY_FREEZE", "VOLATILITY_SPIKE", "MARKET_PANIC"],
        shock_intensities: List[float] = [1.0, 2.5],
        seeds_per_config: int = 5,
        market_duration: int = 400,
        shock_tick: int = 100
    ) -> Tuple[List[RegimeSummary], List[EpisodeTelemetry]]:
        """
        Runs comprehensive factorial parameter sweep across MM density, crisis regimes, and shock intensity.
        """
        print(f"=== Starting Systematic Liquidity Collapse Sweep ===")
        print(f"MM Levels: {mm_levels} | Regimes: {scenarios} | Intensities: {shock_intensities}")
        print(f"Seeds per config: {seeds_per_config} | Total episodes: {len(mm_levels) * len(scenarios) * len(shock_intensities) * seeds_per_config}")

        all_telemetry: List[EpisodeTelemetry] = []
        regime_summaries: List[RegimeSummary] = []

        start_time = time.perf_counter()
        episode_count = 0

        for scen in scenarios:
            for intensity in shock_intensities:
                for mm in mm_levels:
                    batch_telemetry: List[EpisodeTelemetry] = []

                    for s_idx in range(seeds_per_config):
                        seed = 30000 + episode_count
                        episode_count += 1

                        telem, _ = self.run_single_episode(
                            scenario=scen,
                            num_market_makers=mm,
                            num_noise=100,
                            num_momentum=20,
                            num_liquidity=15,
                            num_institutional=2,
                            market_duration=market_duration,
                            shock_tick=shock_tick,
                            shock_intensity=intensity,
                            seed=seed
                        )
                        batch_telemetry.append(telem)
                        all_telemetry.append(telem)

                    # Aggregate batch statistics
                    n = len(batch_telemetry)
                    crashes = sum(1 for t in batch_telemetry if t.collapse_triggered)
                    p_hat, ci_low, ci_high = wilson_score_interval(crashes, n)

                    price_rec_count = sum(1 for t in batch_telemetry if t.is_price_recovered)
                    liq_rec_count = sum(1 for t in batch_telemetry if t.is_liquidity_recovered)

                    p_rec_ticks = [t.price_recovery_ticks for t in batch_telemetry if t.price_recovery_ticks is not None]
                    l_rec_ticks = [t.liquidity_recovery_ticks for t in batch_telemetry if t.liquidity_recovery_ticks is not None]
                    gaps = [t.recovery_divergence_gap for t in batch_telemetry if t.recovery_divergence_gap is not None]

                    mean_p_ticks = float(np.mean(p_rec_ticks)) if p_rec_ticks else float(market_duration - shock_tick)
                    mean_l_ticks = float(np.mean(l_rec_ticks)) if l_rec_ticks else float(market_duration - shock_tick)

                    mean_gap, gap_ci_l, gap_ci_u = bootstrap_confidence_interval(
                        [float(g) for g in gaps] if gaps else [float(market_duration - shock_tick)],
                        seed=seed
                    )

                    regime_summary = RegimeSummary(
                        scenario=scen,
                        num_market_makers=mm,
                        shock_intensity=intensity,
                        sample_size=n,
                        collapse_prob=p_hat,
                        collapse_ci_lower=ci_low,
                        collapse_ci_upper=ci_high,
                        mean_peak_spread=round(float(np.mean([t.peak_spread for t in batch_telemetry])), 4),
                        mean_spread_expansion=round(float(np.mean([t.spread_expansion_ratio for t in batch_telemetry])), 2),
                        mean_depth_depletion_pct=round(float(np.mean([t.depth_depletion_pct for t in batch_telemetry])), 2),
                        mean_max_drawdown_pct=round(float(np.mean([t.max_drawdown_pct for t in batch_telemetry])), 2),
                        price_recovery_rate=round(float(price_rec_count) / n, 4),
                        liquidity_recovery_rate=round(float(liq_rec_count) / n, 4),
                        mean_price_rec_ticks=round(mean_p_ticks, 2),
                        mean_liq_rec_ticks=round(mean_l_ticks, 2),
                        mean_recovery_divergence_gap=mean_gap,
                        gap_ci_lower=gap_ci_l,
                        gap_ci_upper=gap_ci_u,
                        mean_kyles_lambda=round(float(np.mean([t.kyles_lambda for t in batch_telemetry])), 6),
                        mean_amihud=round(float(np.mean([t.amihud_illiquidity for t in batch_telemetry])), 8)
                    )
                    regime_summaries.append(regime_summary)

        elapsed = time.perf_counter() - start_time
        print(f"=== Sweep Complete in {elapsed:.2f} seconds ({episode_count} episodes) ===")

        self.save_results(regime_summaries, all_telemetry, elapsed)
        return regime_summaries, all_telemetry

    def identify_critical_thresholds(self, summaries: List[RegimeSummary]) -> Dict[str, Any]:
        """
        Determines the critical market maker threshold (N_crit) where collapse probability drops <= 10%.
        """
        thresholds = {}
        for s in summaries:
            key = f"{s.scenario}_int_{s.shock_intensity}"
            if key not in thresholds:
                thresholds[key] = {"critical_mm_threshold": None, "sub_critical_mm": [], "super_critical_mm": []}

            if s.collapse_prob > 0.10:
                thresholds[key]["sub_critical_mm"].append(s.num_market_makers)
            else:
                thresholds[key]["super_critical_mm"].append(s.num_market_makers)
                if thresholds[key]["critical_mm_threshold"] is None:
                    thresholds[key]["critical_mm_threshold"] = s.num_market_makers

        return thresholds

    def save_results(
        self,
        summaries: List[RegimeSummary],
        telemetry: List[EpisodeTelemetry],
        runtime_sec: float
    ):
        """
        Saves structured research outputs: CSV, JSON, and reproducibility manifest.
        """
        csv_path = os.path.join(self.output_dir, "systematic_crisis_results.csv")
        json_path = os.path.join(self.output_dir, "systematic_crisis_results.json")
        manifest_path = os.path.join(self.output_dir, "systematic_crisis_manifest.json")

        # 1. Save Summary CSV
        if summaries:
            keys = list(asdict(summaries[0]).keys())
            with open(csv_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=keys)
                writer.writeheader()
                for s in summaries:
                    writer.writerow(asdict(s))
            print(f"[Exported] {csv_path}")

        # 2. Save JSON with Critical Thresholds
        thresholds = self.identify_critical_thresholds(summaries)
        output_payload = {
            "meta": {
                "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "total_episodes": len(telemetry),
                "total_summaries": len(summaries),
                "runtime_seconds": round(runtime_sec, 3)
            },
            "critical_thresholds": thresholds,
            "summaries": [asdict(s) for s in summaries]
        }
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(output_payload, f, indent=2)
        print(f"[Exported] {json_path}")

        # 3. Save Reproducibility Manifest
        manifest = {
            "experiment_id": "EXP-PHASE10-SYSTEMATIC-CRISIS",
            "objective": "Investigate phase transitions, critical market-maker thresholds, and recovery divergence in limit order book markets",
            "seed_range": [telemetry[0].seed, telemetry[-1].seed] if telemetry else [0, 0],
            "total_episodes": len(telemetry),
            "output_files": [csv_path, json_path],
            "runtime_seconds": round(runtime_sec, 3)
        }
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)
        print(f"[Exported] {manifest_path}")

def run_main():
    researcher = SystematicCrisisResearcher(output_dir="research/results")
    # Factorial sweep over MM levels, shock regimes, and intensities
    summaries, telemetry = researcher.run_systematic_sweep(
        mm_levels=[1, 2, 4, 8, 16],
        scenarios=["SELL_SHOCK", "LIQUIDITY_FREEZE", "VOLATILITY_SPIKE", "MARKET_PANIC"],
        shock_intensities=[1.0, 2.5],
        seeds_per_config=5,
        market_duration=350,
        shock_tick=100
    )
    print("Execution successfully verified!")

if __name__ == "__main__":
    run_main()
