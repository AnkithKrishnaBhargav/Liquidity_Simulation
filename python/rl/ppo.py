import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from typing import Dict, Any, Optional, Tuple

from .networks import ActorCritic
from .buffer import RolloutBuffer

class PPOAgent:
    """
    Proximal Policy Optimization (PPO) agent with clipped surrogate objective,
    value clipping, entropy bonus, and Generalized Advantage Estimation (GAE).
    """
    def __init__(
        self,
        state_dim: int = 12,
        action_dim: int = 6,
        hidden_dim: int = 64,
        lr: float = 3e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_eps: float = 0.2,
        vf_coef: float = 0.5,
        ent_coef: float = 0.01,
        max_grad_norm: float = 0.5,
        target_kl: Optional[float] = 0.02,
        device: Optional[torch.device] = None
    ):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_eps = clip_eps
        self.vf_coef = vf_coef
        self.ent_coef = ent_coef
        self.max_grad_norm = max_grad_norm
        self.target_kl = target_kl

        self.network = ActorCritic(state_dim, action_dim, hidden_dim).to(self.device)
        self.optimizer = optim.Adam(self.network.parameters(), lr=lr, eps=1e-5)

    def act(self, state: np.ndarray, deterministic: bool = False) -> Tuple[int, float, float]:
        """
        Samples an action (or selects mode deterministically) and evaluates log-probability and state value.
        """
        state_tensor = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            dist = self.network.actor(state_tensor)
            value = self.network.critic(state_tensor)
            if deterministic:
                action = torch.argmax(dist.probs, dim=-1)
            else:
                action = dist.sample()
            log_prob = dist.log_prob(action)

        return action.item(), log_prob.item(), value.squeeze(-1).item()

    def get_value(self, state: np.ndarray) -> float:
        """
        Evaluates the value function V(s) for a given observation.
        """
        state_tensor = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            value = self.network.get_value(state_tensor)
        return value.item()

    def update(self, buffer: RolloutBuffer, num_epochs: int = 4, batch_size: int = 64) -> Dict[str, float]:
        """
        Executes PPO update epochs over the collected experience buffer.
        """
        policy_losses = []
        value_losses = []
        entropy_losses = []
        approx_kls = []

        for epoch in range(num_epochs):
            for states, actions, old_log_probs, advantages, returns, old_values in buffer.get_generator(batch_size):
                _, new_log_probs, entropy, new_values = self.network.get_action_and_value(states, actions)

                # Ratio: r(theta) = exp(log_pi_new - log_pi_old)
                log_ratio = new_log_probs - old_log_probs
                ratio = torch.exp(log_ratio)

                # Approximate KL divergence for early stopping check
                with torch.no_grad():
                    approx_kl = ((ratio - 1.0) - log_ratio).mean()
                    approx_kls.append(approx_kl.item())

                # Clipped surrogate policy loss
                surr1 = ratio * advantages
                surr2 = torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * advantages
                policy_loss = -torch.min(surr1, surr2).mean()

                # Value loss with clipping
                v_loss_unclipped = (new_values - returns) ** 2
                v_clipped = old_values + torch.clamp(new_values - old_values, -self.clip_eps, self.clip_eps)
                v_loss_clipped = (v_clipped - returns) ** 2
                value_loss = 0.5 * torch.max(v_loss_unclipped, v_loss_clipped).mean()

                # Entropy bonus
                entropy_loss = entropy.mean()

                # Total loss
                total_loss = policy_loss + self.vf_coef * value_loss - self.ent_coef * entropy_loss

                # Optimization step
                self.optimizer.zero_grad()
                total_loss.backward()
                nn.utils.clip_grad_norm_(self.network.parameters(), self.max_grad_norm)
                self.optimizer.step()

                policy_losses.append(policy_loss.item())
                value_losses.append(value_loss.item())
                entropy_losses.append(entropy_loss.item())

            # Early stopping check if policy deviation exceeds threshold
            if self.target_kl is not None and np.mean(approx_kls[-10:]) > 1.5 * self.target_kl:
                break

        return {
            "policy_loss": float(np.mean(policy_losses)),
            "value_loss": float(np.mean(value_losses)),
            "entropy": float(np.mean(entropy_losses)),
            "approx_kl": float(np.mean(approx_kls))
        }

    def save(self, file_path: str):
        """
        Saves policy and optimizer state dictionaries.
        """
        torch.save({
            "network_state_dict": self.network.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict()
        }, file_path)

    def load(self, file_path: str):
        """
        Loads policy and optimizer state dictionaries.
        """
        checkpoint = torch.load(file_path, map_location=self.device)
        self.network.load_state_dict(checkpoint["network_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
