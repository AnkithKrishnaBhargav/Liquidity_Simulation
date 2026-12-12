import torch
import numpy as np
from typing import Generator, Tuple

class RolloutBuffer:
    """
    Experience buffer storing transitions collected during on-policy rollouts,
    computing Generalized Advantage Estimation (GAE) and yielding mini-batches.
    """
    def __init__(self, buffer_size: int, state_dim: int = 12, device: torch.device = torch.device("cpu")):
        self.buffer_size = buffer_size
        self.state_dim = state_dim
        self.device = device

        self.states = torch.zeros((buffer_size, state_dim), dtype=torch.float32, device=device)
        self.actions = torch.zeros((buffer_size,), dtype=torch.long, device=device)
        self.log_probs = torch.zeros((buffer_size,), dtype=torch.float32, device=device)
        self.rewards = torch.zeros((buffer_size,), dtype=torch.float32, device=device)
        self.values = torch.zeros((buffer_size,), dtype=torch.float32, device=device)
        self.dones = torch.zeros((buffer_size,), dtype=torch.float32, device=device)

        self.advantages = torch.zeros((buffer_size,), dtype=torch.float32, device=device)
        self.returns = torch.zeros((buffer_size,), dtype=torch.float32, device=device)

        self.ptr = 0
        self.is_full = False

    def add(
        self,
        state: np.ndarray,
        action: int,
        log_prob: float,
        reward: float,
        value: float,
        done: bool
    ):
        if self.ptr >= self.buffer_size:
            raise IndexError("RolloutBuffer overflow: attempt to add transition beyond capacity")

        self.states[self.ptr] = torch.as_tensor(state, dtype=torch.float32, device=self.device)
        self.actions[self.ptr] = int(action)
        self.log_probs[self.ptr] = float(log_prob)
        self.rewards[self.ptr] = float(reward)
        self.values[self.ptr] = float(value)
        self.dones[self.ptr] = 1.0 if done else 0.0

        self.ptr += 1
        if self.ptr == self.buffer_size:
            self.is_full = True

    def compute_returns_and_advantages(
        self,
        last_value: torch.Tensor,
        last_done: bool,
        gamma: float = 0.99,
        gae_lambda: float = 0.95
    ):
        """
        Computes GAE advantages and target returns backwards from the trajectory tail.
        """
        last_gae_lam = 0.0
        for step in reversed(range(self.buffer_size)):
            if step == self.buffer_size - 1:
                next_non_terminal = 1.0 - float(last_done)
                next_values = last_value
            else:
                next_non_terminal = 1.0 - self.dones[step]
                next_values = self.values[step + 1]

            delta = self.rewards[step] + gamma * next_values * next_non_terminal - self.values[step]
            last_gae_lam = delta + gamma * gae_lambda * next_non_terminal * last_gae_lam
            self.advantages[step] = last_gae_lam

        self.returns = self.advantages + self.values

        # Normalize advantages across the entire rollout
        adv_mean = self.advantages.mean()
        adv_std = self.advantages.std() + 1e-8
        self.advantages = (self.advantages - adv_mean) / adv_std

    def get_generator(self, batch_size: int) -> Generator[Tuple[torch.Tensor, ...], None, None]:
        """
        Generates randomized mini-batches for PPO update epochs.
        """
        indices = np.random.permutation(self.buffer_size)
        for start_idx in range(0, self.buffer_size, batch_size):
            batch_indices = indices[start_idx : start_idx + batch_size]
            yield (
                self.states[batch_indices],
                self.actions[batch_indices],
                self.log_probs[batch_indices],
                self.advantages[batch_indices],
                self.returns[batch_indices],
                self.values[batch_indices]
            )

    def clear(self):
        self.ptr = 0
        self.is_full = False
