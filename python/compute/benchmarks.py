import os
import sys
import time
import json
import csv
import torch
import numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

try:
    from .backend import CPUBackend, GPUBackend
    from .gpu_rng import GPURandomGenerator
except ImportError:
    from python.compute.backend import CPUBackend, GPUBackend
    from python.compute.gpu_rng import GPURandomGenerator

def run_backend_comparison(
    population_sizes: List[int] = [1000, 10000, 100000],
    num_iterations: int = 10,
    output_dir: str = "research/results"
) -> List[Dict[str, Any]]:
    """
    Executes controlled Phase 7 & 12 benchmark comparing CPUBackend vs GPUBackend
    across 1,000, 10,000, and 100,000 agent populations.
    Rigorous arithmetic audit: separates total multi-iteration elapsed time from
    per-iteration decision latency and throughput.
    """
    print("=" * 95)
    print("      PHASE 7/12: CPU vs GPU ACCELERATION & AGENT COMPUTATION BENCHMARK (AUDITED)")
    print("=" * 95)

    results: List[Dict[str, Any]] = []

    for N in population_sizes:
        n_mm = int(N * 0.10)
        n_noise = int(N * 0.80)
        n_mom = N - n_mm - n_noise
        total_decisions = N * num_iterations

        print(f"\n--- Population N = {N:,} (MM: {n_mm:,}, Noise: {n_noise:,}, Mom: {n_mom:,}) ---")
        print(f"    Evaluating {num_iterations} iterations = {total_decisions:,} total decisions")

        # 1. CPU Benchmark
        cpu = CPUBackend()
        cpu.allocate_agent_buffers(n_mm, n_noise, n_mom)

        # Warm-up (not included in timing)
        _ = cpu.batch_compute_market_maker_quotes(ref_price=10000.0, volatility_score=1.5)
        _ = cpu.batch_compute_noise_orders(mid_price=10000.0)

        t0_cpu = time.perf_counter()
        for step in range(num_iterations):
            q = cpu.batch_compute_market_maker_quotes(ref_price=10000.0, volatility_score=1.5 + (step * 0.1))
            n = cpu.batch_compute_noise_orders(mid_price=10000.0)

        elapsed_cpu = time.perf_counter() - t0_cpu
        per_iter_cpu_ms = (elapsed_cpu / num_iterations) * 1000.0
        cpu_decisions_per_sec = total_decisions / elapsed_cpu if elapsed_cpu > 0 else 0.0
        cpu_mem = cpu.get_memory_stats()

        print(f"  [CPU Backend] Total ({num_iterations} iters): {elapsed_cpu:.5f}s | Per-iter: {per_iter_cpu_ms:.3f}ms | Throughput: {cpu_decisions_per_sec:,.1f} decisions/sec | RAM: {cpu_mem['backend_allocated_mb']:.3f} MB")

        # 2. GPU / Tensor Benchmark
        gpu = GPUBackend()
        gpu.allocate_agent_buffers(n_mm, n_noise, n_mom)

        # Warm-up
        _ = gpu.batch_compute_market_maker_quotes(ref_price=10000.0, volatility_score=1.5)
        _ = gpu.batch_compute_noise_orders(mid_price=10000.0)

        # Synchronize before starting timer if native CUDA
        if gpu.is_hardware_gpu:
            torch.cuda.synchronize()

        t0_gpu = time.perf_counter()
        for step in range(num_iterations):
            q = gpu.batch_compute_market_maker_quotes(ref_price=10000.0, volatility_score=1.5 + (step * 0.1))
            n = gpu.batch_compute_noise_orders(mid_price=10000.0)

        if gpu.is_hardware_gpu:
            torch.cuda.synchronize()

        elapsed_gpu = time.perf_counter() - t0_gpu
        per_iter_gpu_ms = (elapsed_gpu / num_iterations) * 1000.0
        gpu_decisions_per_sec = total_decisions / elapsed_gpu if elapsed_gpu > 0 else 0.0
        gpu_mem = gpu.get_memory_stats()

        speedup = elapsed_cpu / elapsed_gpu if elapsed_gpu > 0 else 1.0
        exec_mode = "native_cuda" if gpu.is_hardware_gpu else "cpu_tensor_emulated"

        print(f"  [GPU Backend ({exec_mode})] Total ({num_iterations} iters): {elapsed_gpu:.5f}s | Per-iter: {per_iter_gpu_ms:.3f}ms | Throughput: {gpu_decisions_per_sec:,.1f} decisions/sec | Speedup: {speedup:.2f}x")

        results.append({
            "num_agents": N,
            "num_market_makers": n_mm,
            "num_noise_traders": n_noise,
            "num_iterations": num_iterations,
            "total_decisions_evaluated": total_decisions,
            "cpu_total_runtime_seconds": round(elapsed_cpu, 5),
            "cpu_per_iteration_latency_ms": round(per_iter_cpu_ms, 3),
            "cpu_decisions_per_sec": round(cpu_decisions_per_sec, 1),
            "cpu_memory_mb": cpu_mem["backend_allocated_mb"],
            "gpu_total_runtime_seconds": round(elapsed_gpu, 5),
            "gpu_per_iteration_latency_ms": round(per_iter_gpu_ms, 3),
            "gpu_decisions_per_sec": round(gpu_decisions_per_sec, 1),
            "gpu_memory_mb": gpu_mem["backend_allocated_mb"],
            "speedup": round(speedup, 3),
            "gpu_execution_mode": exec_mode,
            "gpu_device": gpu_mem["device"],
            "d2h_transfer_time_sec": round(gpu.d2h_transfer_time_sec, 5),
            "note": "Native CUDA unavailable in Python 3.14 (PyTorch is cpu-only build); GPUBackend executes high-throughput PyTorch tensor operations on host CPU." if not gpu.is_hardware_gpu else "Native CUDA execution validated."
        })

    # Save results
    os.makedirs(output_dir, exist_ok=True)
    json_path = os.path.join(output_dir, "gpu_acceleration_results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "device": str(torch.device("cuda" if torch.cuda.is_available() else "cpu")),
            "hardware_cuda_available": torch.cuda.is_available(),
            "benchmarks": results
        }, f, indent=2)
    print(f"\n[Exported] {json_path}")

    csv_path = os.path.join(output_dir, "gpu_acceleration_results.csv")
    fieldnames = [
        "num_agents", "num_iterations", "total_decisions_evaluated",
        "cpu_total_runtime_seconds", "cpu_per_iteration_latency_ms", "cpu_decisions_per_sec",
        "gpu_total_runtime_seconds", "gpu_per_iteration_latency_ms", "gpu_decisions_per_sec",
        "speedup", "gpu_execution_mode", "gpu_memory_mb"
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for r in results:
            writer.writerow(r)
    print(f"[Exported] {csv_path}")

    print("\n" + "=" * 95)
    print("                    PHASE 7/12 SUMMARY: CPU vs GPU PERFORMANCE")
    print("=" * 95)
    print(f"{'Agents':<10} | {'CPU Latency':<14} | {'CPU Throughput':<16} | {'GPU Latency':<14} | {'GPU Throughput':<16} | {'Speedup':<8}")
    print("-" * 95)
    for r in results:
        print(f"{r['num_agents']:<10,d} | {r['cpu_per_iteration_latency_ms']:<10.3f} ms | {r['cpu_decisions_per_sec']:<12,.1f} d/s | {r['gpu_per_iteration_latency_ms']:<10.3f} ms | {r['gpu_decisions_per_sec']:<12,.1f} d/s | {r['speedup']:<6.2f}x")
    print("=" * 95)

    return results

if __name__ == "__main__":
    run_backend_comparison()
