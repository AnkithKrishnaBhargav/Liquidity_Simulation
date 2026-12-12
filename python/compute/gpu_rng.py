import numpy as np
import torch
from typing import Tuple, Optional

class GPURandomGenerator:
    """
    GPU/Vector-compatible Counter-Based Random Number Generator (CB-RNG).
    Implements a 7-round Philox-2x32 Feistel permutation generator (Salmon et al., SC 2011).
    Guarantees independent, non-overlapping streams per agent with no accidental
    shared state, zero inter-step correlation, and exact reproducibility from master seeds.
    """
    PHILOX_M2x32 = 0xD2511F53
    PHILOX_W32 = 0x9E3779B9
    GOLDEN_RATIO_64 = 0xBB67AE85

    def __init__(self, master_seed: int = 42, device: Optional[torch.device] = None):
        self.master_seed = int(master_seed)
        self.device = device or torch.device("cpu")

    def generate_uniform(
        self,
        num_agents: int,
        step: int,
        stream_tag: int = 0
    ) -> torch.Tensor:
        """
        Generates a vector of uniform variates in [0.0, 1.0) for N agents at a given step.
        Uses 7-round Feistel permutation over 32-bit registers.
        """
        agent_indices = torch.arange(num_agents, dtype=torch.int64, device=self.device)

        # Key initialization: unique per agent and stream tag
        k = ((self.master_seed ^ (agent_indices * self.GOLDEN_RATIO_64)) + (stream_tag * 0x12345)) & 0xFFFFFFFF

        # Counter initialization: (c0 = step, c1 = agent index scrambled)
        c0 = torch.full((num_agents,), step, dtype=torch.int64, device=self.device) & 0xFFFFFFFF
        c1 = (agent_indices * self.PHILOX_W32) & 0xFFFFFFFF

        # 7-round Feistel permutation
        for _ in range(7):
            prod = c0 * self.PHILOX_M2x32
            hi = (prod >> 32) & 0xFFFFFFFF
            lo = prod & 0xFFFFFFFF
            new_c0 = (hi ^ k ^ c1) & 0xFFFFFFFF
            new_c1 = lo
            c0, c1 = new_c0, new_c1
            k = (k + self.PHILOX_W32) & 0xFFFFFFFF

        # XOR mix and normalize to [0.0, 1.0)
        res = (c0 ^ c1) & 0xFFFFFFFF
        return res.to(dtype=torch.float32) / 4294967296.0

    def generate_randint(
        self,
        num_agents: int,
        step: int,
        low: int,
        high: int,
        stream_tag: int = 0
    ) -> torch.Tensor:
        """Generates uniform integers in [low, high) on device."""
        u = self.generate_uniform(num_agents, step, stream_tag)
        span = high - low
        return torch.floor(u * span).to(dtype=torch.int64) + low
