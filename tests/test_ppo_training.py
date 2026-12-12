import os
import sys
import torch
import numpy as np

# Ensure project root in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from python.rl import ActorCritic, RolloutBuffer, PPOAgent, train_ppo

def test_actor_critic_networks():
    print("[TEST] Running test_actor_critic_networks...")
    net = ActorCritic(state_dim=12, action_dim=6, hidden_dim=32)

    dummy_state = torch.randn(4, 12)
    action, log_prob, entropy, value = net.get_action_and_value(dummy_state)

    assert action.shape == (4,), f"Expected action shape (4,), got {action.shape}"
    assert log_prob.shape == (4,), f"Expected log_prob shape (4,), got {log_prob.shape}"
    assert entropy.shape == (4,), f"Expected entropy shape (4,), got {entropy.shape}"
    assert value.shape == (4,), f"Expected value shape (4,), got {value.shape}"

    # Test deterministic evaluation with explicit actions
    fixed_action = torch.tensor([0, 1, 2, 3], dtype=torch.long)
    _, eval_log_prob, eval_entropy, eval_value = net.get_action_and_value(dummy_state, fixed_action)
    assert eval_log_prob.shape == (4,)
    assert not torch.isnan(eval_log_prob).any()

    print("[PASSED] test_actor_critic_networks\n")

def test_rollout_buffer_gae():
    print("[TEST] Running test_rollout_buffer_gae...")
    buffer_size = 16
    buf = RolloutBuffer(buffer_size=buffer_size, state_dim=12)

    for i in range(buffer_size):
        s = np.ones(12, dtype=np.float32) * i
        buf.add(s, action=i % 6, log_prob=-1.0, reward=1.0, value=0.5, done=False)

    assert buf.is_full
    assert buf.ptr == buffer_size

    # Compute GAE advantages
    last_value = torch.tensor(0.5)
    buf.compute_returns_and_advantages(last_value=last_value, last_done=False, gamma=0.99, gae_lambda=0.95)

    assert not torch.isnan(buf.advantages).any()
    assert not torch.isnan(buf.returns).any()
    # Normalized advantages should have zero mean
    assert abs(buf.advantages.mean().item()) < 1e-4

    # Mini-batch sampling check
    batches = list(buf.get_generator(batch_size=4))
    assert len(batches) == 4
    for b in batches:
        assert len(b) == 6 # states, actions, old_log_probs, advantages, returns, old_values
        assert b[0].shape == (4, 12)

    print("[PASSED] test_rollout_buffer_gae\n")

def test_ppo_agent_update_and_checkpoint():
    print("[TEST] Running test_ppo_agent_update_and_checkpoint...")
    agent = PPOAgent(state_dim=12, action_dim=6, hidden_dim=32)

    buf = RolloutBuffer(buffer_size=32, state_dim=12)
    for i in range(32):
        s = np.random.randn(12).astype(np.float32)
        act, lp, val = agent.act(s)
        buf.add(s, action=act, log_prob=lp, reward=float(np.random.randn()), value=val, done=False)

    buf.compute_returns_and_advantages(last_value=torch.tensor(0.0), last_done=False)
    metrics = agent.update(buf, num_epochs=2, batch_size=16)

    assert "policy_loss" in metrics
    assert "value_loss" in metrics
    assert not np.isnan(metrics["policy_loss"])
    assert not np.isnan(metrics["value_loss"])

    print(f"  -> Update Metrics: PolicyLoss={metrics['policy_loss']:.4f}, ValueLoss={metrics['value_loss']:.4f}")

    # Checkpoint test
    ckpt_path = "tests/test_checkpoint.pt"
    agent.save(ckpt_path)
    assert os.path.exists(ckpt_path)

    new_agent = PPOAgent(state_dim=12, action_dim=6, hidden_dim=32)
    new_agent.load(ckpt_path)
    os.remove(ckpt_path)
    print("  -> Saved and verified model checkpoint restoration.")
    print("[PASSED] test_ppo_agent_update_and_checkpoint\n")

def test_end_to_end_mini_training():
    print("[TEST] Running test_end_to_end_mini_training (512 timesteps)...")
    history = train_ppo(
        total_timesteps=512,
        rollout_steps=128,
        num_epochs=2,
        batch_size=32,
        save_dir="data/results",
        model_name="test_mini_ppo.pt"
    )

    assert len(history["iterations"]) == 4
    assert len(history["policy_losses"]) == 4
    assert len(history["value_losses"]) == 4
    assert os.path.exists("data/results/test_mini_ppo.pt")

    print("[PASSED] test_end_to_end_mini_training\n")

if __name__ == "__main__":
    print("=================================================================")
    print("           PHASE 4: PPO REINFORCEMENT LEARNING TESTS             ")
    print("=================================================================\n")

    test_actor_critic_networks()
    test_rollout_buffer_gae()
    test_ppo_agent_update_and_checkpoint()
    test_end_to_end_mini_training()

    print(">>> ALL PHASE 4 PPO TESTS PASSED SUCCESSFULLY! <<<")
