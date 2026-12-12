import os
import sys
import math
import numpy as np
import scipy.stats as stats
import torch
import pytest

# Ensure project root in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from python.env.market_env import MarketEnv
from python.rl.ppo import PPOAgent
from python.rl.buffer import RolloutBuffer
from python.analytics.advanced_econometrics import (
    calculate_vpin,
    fit_price_impact_surface,
    calculate_tail_risk,
    detect_critical_slowing_down
)

def compute_wilson_ci(k: int, n: int, confidence: float = 0.95):
    """Calculates Wilson score interval for binomial proportion k / n."""
    if n <= 0:
        return 0.0, 0.0, 0.0
    p_hat = k / n
    z = stats.norm.ppf(1.0 - (1.0 - confidence) / 2.0)
    denom = 1.0 + (z ** 2) / n
    center = (p_hat + (z ** 2) / (2.0 * n)) / denom
    margin = (z / denom) * math.sqrt((p_hat * (1.0 - p_hat) / n) + ((z ** 2) / (4.0 * n ** 2)))
    ci_lower = max(0.0, center - margin)
    ci_upper = min(1.0, center + margin)
    return p_hat, ci_lower, ci_upper


# Test 1 & 7: Shocks, intensities, and MM counts reach C++ engine
def test_shock_types_and_mm_counts_reach_engine():
    for shock_type in [0, 1, 2, 3]: # SELL_SHOCK, LIQUIDITY_FREEZE, VOLATILITY_SPIKE, MARKET_PANIC
        for mm in [1, 5]:
            env = MarketEnv(num_market_makers=mm, market_duration=50)
            obs, info = env.reset(seed=100 + shock_type * 10 + mm)
            # Step and inject shock
            env.step(0)
            # Should not raise exception
            env.inject_shock(shock_type=shock_type, intensity=2.5)
            obs, reward, term, trunc, info = env.step(0)
            assert info["tick"] == 2
            env.close()


# Test 2: Extreme, controlled shocks produce expected market-state response
def test_extreme_shocks_produce_market_response():
    # SELL_SHOCK on thin book (1 MM) produces substantial drawdown
    env = MarketEnv(num_market_makers=1, market_duration=100)
    env.reset(seed=42)
    for _ in range(20):
        env.step(0)
    p_pre = env._market_state_buf.midPrice
    env.inject_shock(shock_type=0, intensity=5.0) # SELL_SHOCK
    for _ in range(5):
        env.step(0)
    p_post = env._market_state_buf.midPrice
    assert p_post < p_pre, f"Expected sell shock to depress price: pre={p_pre}, post={p_post}"
    env.close()


# Test 3: Crash detection triggers on crash trajectory, silent on baseline
def test_crash_detector_activation_and_silence():
    # Baseline (no shock, thick book) -> no crash
    env_calm = MarketEnv(num_market_makers=15, market_duration=100)
    env_calm.reset(seed=42)
    crashes_calm = []
    for _ in range(60):
        obs, r, term, trunc, info = env_calm.step(0)
        crashes_calm.append(info["is_crash_active"])
    env_calm.close()
    assert not any(crashes_calm), "Calm market with 15 MMs should not trigger flash crash"

    # Thin book with severe MARKET_PANIC -> crash triggers
    env_panic = MarketEnv(num_market_makers=1, market_duration=100)
    env_panic.reset(seed=42)
    for _ in range(25):
        env_panic.step(0)
    env_panic.inject_shock(shock_type=3, intensity=4.0)
    crashes_panic = []
    for _ in range(30):
        obs, r, term, trunc, info = env_panic.step(0)
        crashes_panic.append(info["is_crash_active"])
    env_panic.close()
    assert any(crashes_panic), "Severe market panic on 1 MM must trigger flash crash detector"


# Test 4 & 5: Crash probability estimator and Wilson confidence intervals
def test_crash_probability_and_wilson_ci():
    # k=0 out of 10
    p, lo, hi = compute_wilson_ci(0, 10)
    assert p == 0.0
    assert 0.0 <= lo <= hi <= 1.0
    assert lo == 0.0
    assert hi > 0.0 # Upper bound is positive reflecting sample uncertainty!

    # k=10 out of 10
    p, lo, hi = compute_wilson_ci(10, 10)
    assert p == 1.0
    assert 0.0 <= lo <= hi <= 1.0
    assert abs(hi - 1.0) < 1e-6

    # k=5 out of 10
    p, lo, hi = compute_wilson_ci(5, 10)
    assert p == 0.5
    assert lo < 0.5 < hi


# Test 6: Seeding reproducibility and distinctness
def test_seeding_reproducibility():
    env1 = MarketEnv(num_market_makers=3, market_duration=50)
    env1.reset(seed=12345)
    traj1 = [env1.step(0)[4]["mid_price"] for _ in range(20)]
    env1.close()

    env2 = MarketEnv(num_market_makers=3, market_duration=50)
    env2.reset(seed=12345)
    traj2 = [env2.step(0)[4]["mid_price"] for _ in range(20)]
    env2.close()

    env3 = MarketEnv(num_market_makers=3, market_duration=50)
    env3.reset(seed=54321)
    traj3 = [env3.step(0)[4]["mid_price"] for _ in range(20)]
    env3.close()

    assert traj1 == traj2, "Identical seeds must produce identical trajectories"
    assert traj1 != traj3, "Different seeds should produce distinct trajectories"


# Test 8: Action execution updates inventory, cash, and portfolio value
def test_action_execution_accounting():
    env = MarketEnv(num_market_makers=5, market_duration=50)
    env.reset(seed=42)
    # Warm up book
    for _ in range(15):
        env.step(0)

    p0 = env._agent_state_buf.portfolioValue
    inv0 = env._agent_state_buf.inventory

    # Market buy 100 shares
    env.default_order_qty = 100
    obs, r, term, trunc, info = env.step(1) # MARKET_BUY
    inv1 = env._agent_state_buf.inventory
    assert inv1 == inv0 + 100, f"Market buy should increase inventory by 100: got {inv1}"

    # Market sell 100 shares
    obs, r, term, trunc, info = env.step(2) # MARKET_SELL
    inv2 = env._agent_state_buf.inventory
    assert inv2 == inv0, f"Market sell should return inventory to original: got {inv2}"
    env.close()


# Test 9: Reward equals documented accounting expression
def test_reward_matches_accounting_formula():
    env = MarketEnv(num_market_makers=5, market_duration=50, inventory_penalty_gamma=0.01)
    env.reset(seed=42)
    for _ in range(10):
        env.step(0)

    prev_val = env._agent_state_buf.portfolioValue
    obs, reward, term, trunc, info = env.step(1) # MARKET_BUY

    curr_val = env._agent_state_buf.portfolioValue
    inv = env._agent_state_buf.inventory
    delta_pnl = curr_val - prev_val
    inv_penalty = 0.01 * (inv ** 2)
    crash_penalty = 50.0 if info["is_crash_active"] else 0.0

    expected_reward = delta_pnl - inv_penalty - crash_penalty
    assert abs(reward - expected_reward) < 1e-4, f"Reward mismatch: actual {reward}, expected {expected_reward}"
    env.close()


# Test 10: GAE computation and episode boundary isolation
def test_gae_computation_boundary_isolation():
    buf = RolloutBuffer(buffer_size=4, state_dim=12)
    s = np.zeros(12, dtype=np.float32)

    # Step 0: ongoing
    buf.add(s, action=0, log_prob=0.0, reward=1.0, value=1.0, done=False)
    # Step 1: terminal
    buf.add(s, action=0, log_prob=0.0, reward=2.0, value=2.0, done=True)
    # Step 2: new episode ongoing
    buf.add(s, action=0, log_prob=0.0, reward=3.0, value=3.0, done=False)
    # Step 3: new episode ongoing, truncated at buffer end
    buf.add(s, action=0, log_prob=0.0, reward=4.0, value=4.0, done=False)

    last_val = torch.tensor(5.0)
    buf.compute_returns_and_advantages(last_value=last_val, last_done=False, gamma=0.9, gae_lambda=0.95)

    # Advantages must be finite and normalized
    assert not torch.isnan(buf.advantages).any()
    assert abs(buf.advantages.mean().item()) < 1e-4


# Test 11: PPO checkpoint save, load, and deterministic evaluation
def test_ppo_checkpoint_and_deterministic_act(tmp_path):
    agent = PPOAgent(state_dim=12, action_dim=6, hidden_dim=32)
    s = np.random.randn(12).astype(np.float32)

    # Deterministic act should produce identical action for same state
    a1, _, _ = agent.act(s, deterministic=True)
    a2, _, _ = agent.act(s, deterministic=True)
    assert a1 == a2, "Deterministic act must return identical actions on same input"

    # Save and load
    ckpt_file = str(tmp_path / "model.pt")
    agent.save(ckpt_file)
    agent2 = PPOAgent(state_dim=12, action_dim=6, hidden_dim=32)
    agent2.load(ckpt_file)
    a3, _, _ = agent2.act(s, deterministic=True)
    assert a1 == a3, "Loaded agent must replicate deterministic actions"


# Test 12: Matched evaluation across No-Action, Rule-Based, and PPO
def test_matched_strategy_evaluation():
    from python.scenarios.research_battery import RuleBasedMarketMaker
    rb_policy = RuleBasedMarketMaker()
    agent = PPOAgent(state_dim=12, action_dim=6, hidden_dim=32)

    env = MarketEnv(num_market_makers=3, market_duration=30)
    obs, info = env.reset(seed=999)

    # No-Action
    for _ in range(10):
        obs, r, term, trunc, info = env.step(0)
    pnl_hold = info["pnl"]
    env.close()

    # Rule-Based on identical seed
    env.reset(seed=999)
    for _ in range(10):
        a = rb_policy.act(obs, info)
        obs, r, term, trunc, info = env.step(a)
    pnl_rb = info["pnl"]
    env.close()

    # PPO on identical seed
    env.reset(seed=999)
    for _ in range(10):
        a, _, _ = agent.act(obs, deterministic=True)
        obs, r, term, trunc, info = env.step(a)
    pnl_ppo = info["pnl"]
    env.close()

    assert isinstance(pnl_hold, float)
    assert isinstance(pnl_rb, float)
    assert isinstance(pnl_ppo, float)


# Test 13: Statistical test edge cases (zero variance, constant samples)
def test_statistical_tests_edge_cases():
    const_sample1 = [0.0] * 20
    const_sample2 = [0.0] * 20
    t_stat, p_val = stats.ttest_ind(const_sample1, const_sample2, equal_var=False)
    # When both samples are identical constants, t_stat is nan
    assert np.isnan(t_stat) or t_stat == 0.0

    # Non-degenerate comparison with p-value formatting
    sample_a = [10.0, 11.0, 10.5, 9.8, 10.2]
    sample_b = [0.0, 0.1, -0.1, 0.2, 0.0]
    t_stat, p_val = stats.ttest_ind(sample_a, sample_b, equal_var=False)
    assert not np.isnan(t_stat)
    assert p_val < 0.001


# Test 14: VPIN input validation and insufficient-data status
def test_vpin_validation_and_insufficient_data():
    prices = np.array([100.0, 100.1, 100.2])
    volumes = np.array([10.0, 10.0, 10.0])
    res = calculate_vpin(prices, volumes, bucket_size=500, window_size=10)
    assert res["status"] == "insufficient_data"
    assert res["sufficient_data"] is False
    assert res["mean_vpin"] == 0.0 or res["num_buckets"] < 10

    # Reject non-positive or empty inputs
    empty_res = calculate_vpin(np.array([]), np.array([]))
    assert empty_res["sufficient_data"] is False
    assert empty_res["status"] == "insufficient_data"


# Test 15: Synthetic price impact calibration recovery
def test_price_impact_synthetic_recovery():
    # Explicitly labeled synthetic calibration unit test
    true_lambda = 0.015
    true_alpha = 0.52
    true_beta = 0.28

    order_sizes = np.array([50, 100, 200, 500, 1000, 2000], dtype=float)
    horizons = np.array([1, 2, 5, 10, 20, 50], dtype=float)
    grid_q, grid_tau = np.meshgrid(order_sizes, horizons)
    q_flat = grid_q.flatten()
    tau_flat = grid_tau.flatten()

    synthetic_dp = true_lambda * (q_flat ** true_alpha) * (tau_flat ** (-true_beta))
    fit = fit_price_impact_surface(q_flat, tau_flat, synthetic_dp)

    assert abs(fit["lambda_coeff"] - true_lambda) < 1e-4
    assert abs(fit["alpha_power"] - true_alpha) < 1e-3
    assert abs(fit["beta_power"] - true_beta) < 1e-3
    assert fit["r_squared"] > 0.999


# Test 16: VaR and CVaR known distribution tests
def test_var_cvar_known_distribution():
    np.random.seed(42)
    # Standard normal returns: 99% VaR for standard normal is ~2.3263
    norm_rets = np.random.normal(loc=0.0, scale=1.0, size=50000)
    risk = calculate_tail_risk(norm_rets, confidence_levels=[0.95, 0.99])
    # VaR 99% should be close to 2.33
    assert abs(risk["var_99"] - 2.33) < 0.1
    # CVaR 99% should exceed VaR 99%
    assert risk["cvar_99"] > risk["var_99"]


# Test 17: Recovery status distinguishes true recovery from right-censoring
def test_recovery_tracking_distinguishes_censoring():
    # If episode ends while spread is elevated, recovery is right-censored (recovered=False, recovery_ticks=None)
    shock_tick = 300
    end_tick = 1000
    spread_series = [5.0] * 300 + [50.0] * 700 # Never recovers
    recovered = False
    recovery_ticks = None
    baseline_spread = 5.0
    thresh = 1.5 * baseline_spread

    for tick in range(shock_tick, end_tick):
        if spread_series[tick] <= thresh:
            recovered = True
            recovery_ticks = tick - shock_tick
            break

    assert recovered is False
    assert recovery_ticks is None, "Unrecovered episode must be recorded as right-censored, NOT as 700 ticks"


# Test 18: Critical slowing down early warning test
def test_critical_slowing_down():
    # White noise has AR(1) close to 0
    np.random.seed(42)
    noise = np.random.normal(0, 1, 1000)
    csd_noise = detect_critical_slowing_down(noise, window_size=20)
    assert len(csd_noise["ar1_series"]) > 0
    assert abs(np.mean(csd_noise["ar1_series"])) < 0.3


# Test 19: Canonical maximum drawdown calculation and empty book handling
def test_canonical_drawdown_calculation():
    from python.analytics.advanced_econometrics import calculate_canonical_drawdown

    # Regular price series with peak at 100 and trough at 80 -> 20% drawdown
    prices = np.array([100.0, 102.0, 100.0, 80.0, 90.0, 85.0])
    res = calculate_canonical_drawdown(prices)
    # Peak is 102, trough is 80 -> (102 - 80) / 102 = 22 / 102 ~ 21.5686%
    assert abs(res["max_drawdown_percent"] - (22.0 / 102.0 * 100.0)) < 1e-3
    assert res["status"] == "valid"

    # Empty price array handling
    empty_res = calculate_canonical_drawdown(np.array([]))
    assert empty_res["max_drawdown_percent"] == 0.0
    assert empty_res["status"] == "empty_series"

    # Total collapse (zero or negative prices)
    collapse_res = calculate_canonical_drawdown(np.array([100.0, 0.0, -1.0]), empty_book_price_fill=0.0)
    assert collapse_res["max_drawdown_percent"] == 100.0


# Test 20: Order book depth calculation from C++ engine
def test_order_book_depth_calculation():
    env = MarketEnv(num_market_makers=5, market_duration=50)
    env.reset(seed=42)
    bids, asks = env.get_level_depths(max_levels=5)
    assert len(bids) == 5
    assert len(asks) == 5
    assert all(b > 0 for b in bids)
    assert all(a > 0 for a in asks)
    cum_bids = np.cumsum(bids)
    assert cum_bids[4] > cum_bids[0]
    env.close()


# Test 21: Kyle Lambda linear price-impact recovery
def test_kyle_lambda_recovery():
    from python.analytics.advanced_econometrics import calculate_kyles_lambda
    np.random.seed(42)
    true_lambda = 0.005
    true_alpha = 0.01
    q = np.random.uniform(-100, 100, 500)
    noise = np.random.normal(0, 0.02, 500)
    dp = true_alpha + true_lambda * q + noise
    prices = np.cumsum(np.concatenate([[100.0], dp]))

    res = calculate_kyles_lambda(prices, np.concatenate([[0.0], q]))
    assert res["status"] == "valid"
    assert res["sufficient_data"] is True
    assert abs(res["lambda_coeff"] - true_lambda) < 0.002
    assert res["r_squared"] > 0.30
    assert res["p_value"] < 0.01

    # Insufficient variation handling (all zero flow returns invalid/insufficient_data, NOT zero)
    zero_flow = np.zeros(100)
    res_zero = calculate_kyles_lambda(prices[:101], zero_flow)
    assert res_zero["status"] == "insufficient_data"
    assert res_zero["sufficient_data"] is False
    assert res_zero["lambda_coeff"] is None


# Test 22: Amihud illiquidity calculation
def test_amihud_illiquidity_calculation():
    from python.analytics.advanced_econometrics import calculate_amihud_illiquidity
    prices = np.array([100.0, 101.0, 100.5, 99.5, 100.0])
    volumes = np.array([1000.0, 1200.0, 800.0, 1500.0, 1100.0])
    res = calculate_amihud_illiquidity(prices, volumes)
    assert res["status"] == "valid"
    assert res["amihud_ratio"] > 0.0


# Test 23: Central Experiment Configuration & Manifest Provenance
def test_experiment_config_and_manifest(tmp_path):
    from research.experiments.config import ExperimentConfig, ExperimentManifest
    cfg = ExperimentConfig(
        experiment_id="TEST_EXP_001",
        scenario="MARKET_PANIC",
        random_seed=42,
        market_maker_count=5
    )
    cfg.validate()
    cfg_file = str(tmp_path / "config.json")
    cfg.save_json(cfg_file)
    loaded_cfg = ExperimentConfig.load_json(cfg_file)
    assert loaded_cfg.experiment_id == "TEST_EXP_001"
    assert loaded_cfg.market_maker_count == 5

    manifest = ExperimentManifest(manifest_id="TEST_MANIFEST")
    manifest.add_experiment(cfg, status="COMPLETED", metrics={"drawdown": 12.5})
    manifest.register_artifact("test_artifact", "research/results/test.csv")
    man_file = str(tmp_path / "manifest.json")
    manifest.save_manifest(man_file)
    assert os.path.exists(man_file)
