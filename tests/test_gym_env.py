import sys
import os
import time
import numpy as np

# Ensure project root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from python.env import MarketEnv

def test_env_initialization_and_reset():
    print("[TEST] Running test_env_initialization_and_reset...")
    env = MarketEnv(
        num_market_makers=5,
        num_momentum_traders=20,
        num_liquidity_traders=15,
        num_noise_traders=100,
        num_institutional_traders=2,
        market_duration=100
    )

    obs, info = env.reset()
    assert isinstance(obs, np.ndarray), "Observation must be a numpy ndarray"
    assert obs.shape == (12,), f"Expected observation shape (12,), got {obs.shape}"
    assert obs.dtype == np.float32, f"Expected dtype float32, got {obs.dtype}"
    assert "mid_price" in info, "Info must contain mid_price"
    assert info["mid_price"] > 0, "Initial mid price must be positive"

    print(f"  -> Initial Mid Price: ${info['mid_price'] / 100.0:.2f}")
    print(f"  -> Initial Observation vector: {obs}")
    print("[PASSED] test_env_initialization_and_reset\n")
    env.close()

def test_env_stepping_and_actions():
    print("[TEST] Running test_env_stepping_and_actions...")
    env = MarketEnv(
        num_market_makers=5,
        num_momentum_traders=20,
        num_liquidity_traders=15,
        num_noise_traders=100,
        num_institutional_traders=2,
        market_duration=50
    )

    obs, info = env.reset()
    total_reward = 0.0

    for step_idx in range(1, 31):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)

        assert obs.shape == (12,)
        assert isinstance(reward, float)
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)
        assert isinstance(info, dict)

        total_reward += reward

        if step_idx % 10 == 0:
            print(f"  -> Step {step_idx:2d} | Action: {action} | Mid: ${info['mid_price']/100.0:.2f} "
                  f"| Spread: ${info['spread']/100.0:.2f} | LiqIdx: {info['liquidity_index']:.3f} "
                  f"| Inventory: {info['inventory']:3d} | Reward: {reward:+.3f}")

    print(f"  -> Cumulative Reward over 30 steps: {total_reward:+.3f}")
    print("[PASSED] test_env_stepping_and_actions\n")
    env.close()

def test_shock_injection_in_gym():
    print("[TEST] Running test_shock_injection_in_gym...")
    env = MarketEnv(
        num_market_makers=5,
        num_momentum_traders=20,
        num_liquidity_traders=15,
        num_noise_traders=100,
        num_institutional_traders=2,
        market_duration=60
    )

    obs, info = env.reset()

    # Step normally for 15 steps
    for _ in range(15):
        env.step(0) # HOLD

    # Inject SELL SHOCK
    print("  -> Injecting SELL SHOCK at tick 15...")
    env.inject_shock(shock_type=0, intensity=2.0)

    # Step and observe crash dynamics
    post_shock_obs, reward, terminated, truncated, info = env.step(0)
    print(f"  -> Post-Shock Tick {info['tick']}: Mid: ${info['mid_price']/100.0:.2f} "
          f"| Spread: ${info['spread']/100.0:.2f} | LiqIdx: {info['liquidity_index']:.3f} "
          f"| CrashActive: {info['is_crash_active']}")

    assert info["mid_price"] < 10000.0, "Sell shock must displace price downward"
    print("[PASSED] test_shock_injection_in_gym\n")
    env.close()

def run_gym_throughput_benchmark(num_steps: int = 5000):
    print(f"[BENCHMARK] Running Gymnasium Python Step Throughput with {num_steps} steps...")
    env = MarketEnv(
        num_market_makers=5,
        num_momentum_traders=20,
        num_liquidity_traders=15,
        num_noise_traders=100,
        num_institutional_traders=2,
        market_duration=num_steps + 100
    )

    env.reset()
    start_time = time.perf_counter()

    for _ in range(num_steps):
        action = env.action_space.sample()
        env.step(action)

    elapsed = time.perf_counter() - start_time
    steps_per_sec = num_steps / elapsed

    print(f"  -> Executed {num_steps} complete market steps (142 agents per step) in {elapsed:.3f}s")
    print(f"  -> Throughput: {steps_per_sec:.1f} environment steps / second")
    print(f"  -> Equivalent agent actions processed: {steps_per_sec * 142:,.0f} agent operations / second")
    print("[PASSED] Benchmark completed successfully.\n")
    env.close()

if __name__ == "__main__":
    print("=================================================================")
    print("         PHASE 3: PYTHON GYMNASIUM INTEGRATION TESTS             ")
    print("=================================================================\n")

    test_env_initialization_and_reset()
    test_env_stepping_and_actions()
    test_shock_injection_in_gym()
    run_gym_throughput_benchmark(2000)

    print(">>> ALL PHASE 3 GYM TESTS PASSED SUCCESSFULLY! <<<")
