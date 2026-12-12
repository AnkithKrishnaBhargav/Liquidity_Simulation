import os
import sys
import numpy as np
import torch

# Ensure project root in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from python.rl.gpu_agent_engine import GPUVectorAgentEngine, ConcurrentMarketSimulator

def test_engine_initialization():
    print("[TEST] Running test_engine_initialization...")
    engine = GPUVectorAgentEngine()
    assert engine.state_dim == 12
    assert engine.action_dim == 6
    print(f"  -> Successfully initialized on device: {engine.device}")
    print("[PASSED] test_engine_initialization\n")

def test_batch_action_generation():
    print("[TEST] Running test_batch_action_generation with B=10,000 agents...")
    engine = GPUVectorAgentEngine()
    batch_size = 10000
    states = np.random.randn(batch_size, 12).astype(np.float32)

    # Test deterministic
    det_actions = engine.batch_act(states, deterministic=True)
    assert det_actions.shape == (batch_size,)
    assert np.all((det_actions >= 0) & (det_actions <= 5))

    # Test stochastic
    stoch_actions = engine.batch_act(states, deterministic=False)
    assert stoch_actions.shape == (batch_size,)
    assert np.all((stoch_actions >= 0) & (stoch_actions <= 5))

    print(f"  -> Generated {batch_size:,} actions in range [0, 5]")
    print("[PASSED] test_batch_action_generation\n")

def test_throughput_benchmark_execution():
    print("[TEST] Running test_throughput_benchmark_execution...")
    engine = GPUVectorAgentEngine()
    res = engine.benchmark_throughput(batch_size=20000, num_batches=3)
    assert res["throughput_actions_per_sec"] > 100000.0
    assert res["total_actions"] == 60000
    print(f"  -> Throughput: {res['throughput_actions_per_sec']:,.1f} actions/sec | Latency: {res['latency_ms_per_batch']:.2f} ms")
    print("[PASSED] test_throughput_benchmark_execution\n")

def test_concurrent_market_simulator():
    print("[TEST] Running test_concurrent_market_simulator...")
    sim = ConcurrentMarketSimulator(num_parallel_envs=4, agents_per_env=500)
    assert sim.total_concurrent_agents == 2000

    res = sim.run_concurrent_steps(num_ticks=10)
    assert res["total_decisions_evaluated"] == 20000
    assert res["decisions_per_second"] > 50000.0
    print(f"  -> Concurrent Agents: {res['total_concurrent_agents']:,} | Decisions/sec: {res['decisions_per_second']:,.1f}")
    print("[PASSED] test_concurrent_market_simulator\n")

if __name__ == "__main__":
    print("=================================================================")
    print("      PHASE 7: GPU VECTOR AGENT ENGINE & CONCURRENCY TESTS       ")
    print("=================================================================")
    test_engine_initialization()
    test_batch_action_generation()
    test_throughput_benchmark_execution()
    test_concurrent_market_simulator()
    print(">>> ALL PHASE 7 GPU AGENT ENGINE TESTS PASSED SUCCESSFULLY! <<<")
