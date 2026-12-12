import time
import os
import json
import csv
from typing import List, Dict, Any, Optional
from concurrent.futures import ProcessPoolExecutor, as_completed

from python.distributed.types import DistributedSimConfig
from python.distributed.coordinator import SimulationCoordinator
from python.distributed.recovery import RecoveryAnalyzer

def run_single_market_episode(params: Dict[str, Any]) -> Dict[str, Any]:
    """Runs a single market simulation episode and extracts telemetry and recovery."""
    seed = params["seed"]
    scenario = params.get("scenario", "BASELINE")
    shock_intensity = params.get("shock_intensity", 2.0)
    market_duration = params.get("market_duration", 60)
    num_mm = params.get("num_market_makers", 5)
    num_noise = params.get("num_noise_traders", 50)
    single_process = params.get("single_process", True)

    config = DistributedSimConfig(
        num_market_makers=num_mm,
        num_momentum_traders=max(1, int(num_mm * 2)),
        num_liquidity_traders=max(1, int(num_mm * 1.5)),
        num_noise_traders=num_noise,
        num_institutional_traders=2,
        market_duration=market_duration,
        random_seed=seed,
        num_workers=1,
        single_process=single_process
    )

    t0 = time.perf_counter()
    coord = SimulationCoordinator(config)

    # Shock mapping: 1: SELL_SHOCK, 2: LIQUIDITY_FREEZE, 3: VOLATILITY_SPIKE, 4: MARKET_PANIC
    shock_type_map = {
        "BASELINE": 0,
        "SELL_SHOCK": 1,
        "LIQUIDITY_FREEZE": 2,
        "VOLATILITY_SPIKE": 3,
        "MARKET_PANIC": 4
    }
    stype = shock_type_map.get(scenario, 0)
    if stype > 0:
        coord.schedule_shock_at_tick(tick=30, shock_type=stype, intensity=shock_intensity)

    history = []
    prices = []
    for _ in range(market_duration):
        obs = coord.step()
        history.append(obs)
        prices.append(obs.mid_price)

    elapsed = time.perf_counter() - t0

    # Analyze recovery
    recovery = None
    if stype > 0 and len(history) > 30:
        try:
            recovery = RecoveryAnalyzer.analyze_recovery(history, shock_tick=30)
        except Exception:
            pass

    max_dd = 0.0
    peak = prices[0]
    for p in prices:
        if p > peak: peak = p
        dd = (peak - p) / peak if peak > 0 else 0.0
        if dd > max_dd: max_dd = dd

    coord.stop()

    return {
        "episode_id": f"{scenario}_{seed}",
        "seed": seed,
        "scenario": scenario,
        "shock_intensity": shock_intensity,
        "num_market_makers": num_mm,
        "num_noise_traders": num_noise,
        "elapsed_seconds": round(elapsed, 4),
        "final_price": round(history[-1].mid_price, 2),
        "max_drawdown_pct": round(max_dd * 100.0, 2),
        "total_orders": coord.total_orders_submitted,
        "is_crash_active": any(h.is_crash_active for h in history),
        "price_recovery_duration": recovery.price_recovery_duration if recovery else None,
        "liquidity_recovery_duration": recovery.liquidity_recovery_duration if recovery else None,
        "recovery_divergence_gap": recovery.recovery_divergence_gap if recovery else None
    }


class BatchSimulationManager:
    """
    Orchestrates batch runs of multiple independent market simulations concurrently.
    Supports multi-seed Monte Carlo and parameter sweep experiments.
    """
    def __init__(self, max_concurrent: int = 4):
        self.max_concurrent = max_concurrent

    def run_batch_experiments(
        self,
        experiment_configs: List[Dict[str, Any]],
        output_csv: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        results: List[Dict[str, Any]] = []
        print(f"\n[BATCH MANAGER] Launching {len(experiment_configs)} independent market simulations...")

        t0 = time.perf_counter()
        for idx, cfg in enumerate(experiment_configs):
            res = run_single_market_episode(cfg)
            results.append(res)
            print(f"  [{idx+1}/{len(experiment_configs)}] {res['scenario']} (Seed {res['seed']}): MDD = {res['max_drawdown_pct']}%, Orders = {res['total_orders']:,}, Runtime = {res['elapsed_seconds']:.2f}s")

        total_time = time.perf_counter() - t0
        print(f"[BATCH MANAGER] Completed {len(results)} simulations in {total_time:.2f} seconds.")

        if output_csv:
            os.makedirs(os.path.dirname(output_csv), exist_ok=True)
            fieldnames = list(results[0].keys())
            with open(output_csv, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                for r in results:
                    writer.writerow(r)
            print(f"  -> Exported batch results to {output_csv}")

        return results
