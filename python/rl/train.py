import os
import sys
import time
import numpy as np
import torch
from typing import Dict, Any

# Ensure project root in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from python.env import MarketEnv
from python.rl.ppo import PPOAgent
from python.rl.buffer import RolloutBuffer

def train_ppo(
    total_timesteps: int = 5000,
    rollout_steps: int = 256,
    num_epochs: int = 4,
    batch_size: int = 64,
    lr: float = 3e-4,
    save_dir: str = "data/results",
    model_name: str = "ppo_market_maker.pt"
) -> Dict[str, Any]:
    """
    Executes on-policy PPO training over the C++ Limit Order Book simulation environment.
    """
    os.makedirs(save_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    env = MarketEnv(
        num_market_makers=5,
        num_momentum_traders=20,
        num_liquidity_traders=15,
        num_noise_traders=100,
        num_institutional_traders=2,
        market_duration=rollout_steps + 100,
        initial_capital=1000000.0
    )

    agent = PPOAgent(
        state_dim=12,
        action_dim=6,
        hidden_dim=64,
        lr=lr,
        device=device
    )

    buffer = RolloutBuffer(buffer_size=rollout_steps, state_dim=12, device=device)

    obs, info = env.reset()
    total_steps = 0
    iteration = 0
    start_time = time.perf_counter()

    history = {
        "iterations": [],
        "steps": [],
        "policy_losses": [],
        "value_losses": [],
        "entropies": [],
        "mean_rewards": [],
        "portfolio_values": []
    }

    print("=================================================================")
    print("                 STARTING PPO POLICY TRAINING                    ")
    print(f"  Target Timesteps: {total_timesteps} | Rollout Steps: {rollout_steps}")
    print(f"  Mini-Batch Size:  {batch_size}     | Update Epochs: {num_epochs}")
    print(f"  Execution Device: {device}")
    print("=================================================================\n")
    print(f"{'Iter':>5} | {'Steps':>6} | {'MeanRew':>9} | {'PortVal':>11} | {'PolLoss':>8} | {'ValLoss':>8} | {'Entropy':>7} | {'Speed (fps)':>11}")
    print("-" * 80)

    while total_steps < total_timesteps:
        iteration += 1
        buffer.clear()
        rewards_this_rollout = []

        # 1. Collect Rollout
        for _ in range(rollout_steps):
            action, log_prob, value = agent.act(obs)
            next_obs, reward, terminated, truncated, info = env.step(action)

            buffer.add(obs, action, log_prob, reward, value, terminated or truncated)
            rewards_this_rollout.append(reward)
            total_steps += 1

            if terminated or truncated:
                obs, info = env.reset()
            else:
                obs = next_obs

        # 2. Compute GAE Returns and Advantages
        last_value = agent.get_value(obs)
        buffer.compute_returns_and_advantages(
            last_value=last_value,
            last_done=terminated or truncated,
            gamma=agent.gamma,
            gae_lambda=agent.gae_lambda
        )

        # 3. PPO Optimization Updates
        metrics = agent.update(buffer, num_epochs=num_epochs, batch_size=batch_size)

        mean_rew = float(np.mean(rewards_this_rollout))
        port_val = float(info["portfolio_value"])
        elapsed = time.perf_counter() - start_time
        fps = total_steps / elapsed

        history["iterations"].append(iteration)
        history["steps"].append(total_steps)
        history["policy_losses"].append(metrics["policy_loss"])
        history["value_losses"].append(metrics["value_loss"])
        history["entropies"].append(metrics["entropy"])
        history["mean_rewards"].append(mean_rew)
        history["portfolio_values"].append(port_val)

        print(f"{iteration:5d} | {total_steps:6d} | {mean_rew:+9.3f} | ${port_val:10.2f} | "
              f"{metrics['policy_loss']:8.4f} | {metrics['value_loss']:8.4f} | {metrics['entropy']:7.4f} | {fps:11.1f}")

    # Save model checkpoint
    model_path = os.path.join(save_dir, model_name)
    agent.save(model_path)
    print("\n-----------------------------------------------------------------")
    print(f"Training completed successfully. Model checkpoint saved to: {model_path}")
    print(f"Total time: {time.perf_counter() - start_time:.2f}s | Average FPS: {total_steps / (time.perf_counter() - start_time):.1f}")
    print("=================================================================\n")

    env.close()
    return history

if __name__ == "__main__":
    train_ppo(total_timesteps=4000, rollout_steps=256)
