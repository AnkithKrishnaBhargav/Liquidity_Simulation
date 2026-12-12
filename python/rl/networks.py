import torch
import torch.nn as nn
from torch.distributions import Categorical
from typing import Tuple

def layer_init(layer: nn.Linear, std: float = 1.414, bias_const: float = 0.0) -> nn.Linear:
    """
    Initializes layer weights using orthogonal initialization.
    """
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    return layer

class ActorNetwork(nn.Module):
    """
    Policy network mapping market state observations to action probability distributions.
    """
    def __init__(self, state_dim: int = 12, action_dim: int = 6, hidden_dim: int = 64):
        super().__init__()
        self.network = nn.Sequential(
            layer_init(nn.Linear(state_dim, hidden_dim)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden_dim, hidden_dim)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden_dim, action_dim), std=0.01) # Low gain for uniform initial exploration
        )

    def forward(self, state: torch.Tensor) -> Categorical:
        logits = self.network(state)
        return Categorical(logits=logits)

class CriticNetwork(nn.Module):
    """
    Value network approximating expected discounted returns V(s).
    """
    def __init__(self, state_dim: int = 12, hidden_dim: int = 64):
        super().__init__()
        self.network = nn.Sequential(
            layer_init(nn.Linear(state_dim, hidden_dim)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden_dim, hidden_dim)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden_dim, 1), std=1.0)
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.network(state)

class ActorCritic(nn.Module):
    """
    Unified Actor-Critic module combining policy distribution and state-value estimation.
    """
    def __init__(self, state_dim: int = 12, action_dim: int = 6, hidden_dim: int = 64):
        super().__init__()
        self.actor = ActorNetwork(state_dim, action_dim, hidden_dim)
        self.critic = CriticNetwork(state_dim, hidden_dim)

    def get_action_and_value(
        self,
        state: torch.Tensor,
        action: torch.Tensor = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Computes action, log_prob, entropy, and value estimate for a state.
        If action is provided, evaluates that action under the current policy.
        """
        dist = self.actor(state)
        value = self.critic(state)

        if action is None:
            action = dist.sample()

        log_prob = dist.log_prob(action)
        entropy = dist.entropy()

        return action, log_prob, entropy, value.squeeze(-1)

    def get_value(self, state: torch.Tensor) -> torch.Tensor:
        return self.critic(state).squeeze(-1)
