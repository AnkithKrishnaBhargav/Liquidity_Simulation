import os
import sys
import time
import json
import csv
import ctypes
from ctypes import c_size_t, c_ulong, Structure, sizeof, byref
from typing import Dict, List, Any, Optional

from .types import DistributedSimConfig
from .coordinator import SimulationCoordinator

class PROCESS_MEMORY_COUNTERS(Structure):
    _fields_ = [
        ("cb", c_ulong),
        ("PageFaultCount", c_ulong),
        ("PeakWorkingSetSize", c_size_t),
        ("WorkingSetSize", c_size_t),
        ("QuotaPeakPagedPoolUsage", c_size_t),
        ("QuotaPagedPoolUsage", c_size_t),
        ("QuotaPeakNonPagedPoolUsage", c_size_t),
        ("QuotaNonPagedPoolUsage", c_size_t),
        ("PagefileUsage", c_size_t),
        ("PeakPagefileUsage", c_size_t)
    ]

def get_process_memory_mb() -> float:
    """Returns the current process working set memory consumption in MB."""
    try:
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        pmc = PROCESS_MEMORY_COUNTERS()
        pmc.cb = sizeof(pmc)
        k32.K32GetProcessMemoryInfo.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(PROCESS_MEMORY_COUNTERS), c_ulong
        ]
        p = k32.GetCurrentProcess()
        if k32.K32GetProcessMemoryInfo(p, byref(pmc), sizeof(pmc)):
            return pmc.WorkingSetSize / (1024.0 * 1024.0)
    except Exception:
        pass
    return 0.0

def run_single_benchmark(
    num_agents: int,
    num_workers: int,
    num_ticks: int = 10,
    single_process: bool = False
) -> Dict[str, Any]:
    """
    Executes a single scalability benchmark configuration.
    Measures orders/sec, events/sec, runtime, memory, CPU, speedup, and efficiency.
    """
    print(f"\n[BENCHMARK] Running: {num_agents:,} agents | {num_workers} worker(s) | single_process={single_process}...")

    # Allocate agent counts
    if num_agents <= 100:
        n_mm = 10
        n_mom = 10
        n_liq = 10
        n_noise = 70
        n_inst = 0
    elif num_agents <= 1000:
        n_mm = 50
        n_mom = 100
        n_liq = 100
        n_noise = 750
        n_inst = 0
    else: # 10,000 agents
        n_mm = 500
        n_mom = 1000
        n_liq = 1000
        n_noise = 7500
        n_inst = 0

    actual_agents = n_mm + n_mom + n_liq + n_noise + n_inst

    config = DistributedSimConfig(
        num_market_makers=n_mm,
        num_momentum_traders=n_mom,
        num_liquidity_traders=n_liq,
        num_noise_traders=n_noise,
        num_institutional_traders=n_inst,
        market_duration=num_ticks + 5,
        random_seed=42,
        num_workers=num_workers,
        single_process=single_process,
        worker_timeout_seconds=15.0
    )

    t0_cpu = time.process_time()
    t0_wall = time.perf_counter()
    mem_before = get_process_memory_mb()

    coord = SimulationCoordinator(config)

    t_init = time.perf_counter()
    init_overhead = t_init - t0_wall

    # Run benchmark ticks
    for tick in range(num_ticks):
        coord.step()

    elapsed_sim = time.perf_counter() - t_init
    total_elapsed = time.perf_counter() - t0_wall
    cpu_elapsed = time.process_time() - t0_cpu
    mem_after = get_process_memory_mb()

    total_orders = coord.total_orders_submitted + coord.total_orders_cancelled + coord.total_orders_modified
    total_events = coord.total_actions_processed

    orders_per_sec = total_orders / elapsed_sim if elapsed_sim > 0 else 0.0
    events_per_sec = total_events / elapsed_sim if elapsed_sim > 0 else 0.0
    cpu_util = (cpu_elapsed / total_elapsed) * 100.0 if total_elapsed > 0 else 0.0
    comm_overhead_ms = (init_overhead / num_ticks) * 1000.0

    print(f"  -> Runtime: {elapsed_sim:.3f}s (sim) / {total_elapsed:.3f}s (total)")
    print(f"  -> Orders Processed: {total_orders:,} ({orders_per_sec:,.1f} orders/sec)")
    print(f"  -> Events Processed: {total_events:,} ({events_per_sec:,.1f} events/sec)")
    print(f"  -> Peak Memory: {mem_after:.1f} MB (Delta: +{mem_after - mem_before:.1f} MB)")
    print(f"  -> CPU Utilization: {cpu_util:.1f}%")

    coord.stop()

    return {
        "num_agents": actual_agents,
        "num_workers": num_workers,
        "single_process": single_process,
        "num_ticks": num_ticks,
        "simulation_runtime_seconds": round(elapsed_sim, 4),
        "total_runtime_seconds": round(total_elapsed, 4),
        "total_orders": total_orders,
        "orders_per_second": round(orders_per_sec, 1),
        "total_events": total_events,
        "events_per_second": round(events_per_sec, 1),
        "memory_mb": round(mem_after, 2),
        "cpu_utilization_pct": round(cpu_util, 1),
        "comm_overhead_ms": round(comm_overhead_ms, 2)
    }

def run_scalability_benchmark_suite(
    output_dir: str = "research/results",
    num_ticks: int = 10
) -> List[Dict[str, Any]]:
    """
    Executes the required Milestone 3 scalability benchmarks:
    - 100 agents, 1 worker
    - 1,000 agents, 1 worker
    - 10,000 agents, 1 worker
    - 10,000 agents, 2 workers
    - 10,000 agents, 4 workers
    - 10,000 agents, 8 workers
    """
    configs = [
        {"agents": 100, "workers": 1, "single_process": True},
        {"agents": 1000, "workers": 1, "single_process": True},
        {"agents": 10000, "workers": 1, "single_process": True},
        {"agents": 10000, "workers": 2, "single_process": False},
        {"agents": 10000, "workers": 4, "single_process": False},
        {"agents": 10000, "workers": 8, "single_process": False},
    ]

    results: List[Dict[str, Any]] = []

    for cfg in configs:
        res = run_single_benchmark(
            num_agents=cfg["agents"],
            num_workers=cfg["workers"],
            num_ticks=num_ticks,
            single_process=cfg["single_process"]
        )
        results.append(res)

    # Compute Speedup and Parallel Efficiency relative to 10,000 agents on 1 worker
    base_10k_time = None
    for r in results:
        if r["num_agents"] == 10000 and r["num_workers"] == 1:
            base_10k_time = r["simulation_runtime_seconds"]
            break

    for r in results:
        if r["num_agents"] == 10000 and base_10k_time and base_10k_time > 0:
            speedup = base_10k_time / r["simulation_runtime_seconds"]
            eff = (speedup / r["num_workers"]) * 100.0
            r["speedup"] = round(speedup, 3)
            r["parallel_efficiency_pct"] = round(eff, 1)
        else:
            r["speedup"] = 1.0
            r["parallel_efficiency_pct"] = 100.0

    # Ensure output dir exists
    os.makedirs(output_dir, exist_ok=True)

    # Save to JSON
    json_path = os.path.join(output_dir, "scalability_benchmark_results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "system_cpu_cores": os.cpu_count(),
            "benchmarks": results
        }, f, indent=2)

    # Save to CSV
    csv_path = os.path.join(output_dir, "scalability_benchmark_results.csv")
    fieldnames = [
        "num_agents", "num_workers", "single_process", "num_ticks",
        "simulation_runtime_seconds", "orders_per_second", "events_per_second",
        "memory_mb", "cpu_utilization_pct", "speedup", "parallel_efficiency_pct"
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for r in results:
            writer.writerow(r)

    print("\n" + "="*80)
    print("                    MILESTONE 3: SCALABILITY BENCHMARK RESULTS")
    print("="*80)
    print(f"{'Agents':<10} | {'Workers':<8} | {'Runtime (s)':<12} | {'Orders/sec':<12} | {'Events/sec':<12} | {'Speedup':<8} | {'Efficiency':<10}")
    print("-" * 80)
    for r in results:
        print(f"{r['num_agents']:<10} | {r['num_workers']:<8} | {r['simulation_runtime_seconds']:<12.3f} | {r['orders_per_second']:<12,.1f} | {r['events_per_second']:<12,.1f} | {r['speedup']:<8.2f} | {r['parallel_efficiency_pct']:<10.1f}%")
    print("="*80)
    print(f"Results successfully saved to:\n  - {json_path}\n  - {csv_path}\n")

    return results

if __name__ == "__main__":
    run_scalability_benchmark_suite(num_ticks=10)
