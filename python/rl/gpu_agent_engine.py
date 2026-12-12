import os
import time
import torch
import numpy as np
from typing import Dict, Any, List, Optional
from python.rl.networks import ActorCritic

class GPUVectorAgentEngine:
    """
    High-Throughput Vectorized Multi-Agent Decision Engine.
    Executes batched policy inference across thousands to millions of concurrent
    agents using PyTorch on GPU (CUDA) or multi-threaded vectorized CPU.
    """
    def __init__(
        self,
        model_path: Optional[str] = None,
        device: Optional[str] = None,
        state_dim: int = 12,
        action_dim: int = 6,
        hidden_dim: int = 64
    ):
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.state_dim = state_dim
        self.action_dim = action_dim
        self.model = ActorCritic(state_dim=state_dim, action_dim=action_dim, hidden_dim=hidden_dim).to(self.device)

        if model_path and os.path.exists(model_path):
            checkpoint = torch.load(model_path, map_location=self.device)
            if "model_state_dict" in checkpoint:
                self.model.load_state_dict(checkpoint["model_state_dict"])
            else:
                self.model.load_state_dict(checkpoint)
        
        self.model.eval()

    def batch_act(self, states: np.ndarray, deterministic: bool = True) -> np.ndarray:
        """
        Processes a batch of B agent observation states simultaneously.

        Parameters:
            states: np.ndarray of shape (B, 12) with dtype float32.
            deterministic: If True, selects argmax action; otherwise samples.

        Returns:
            actions: np.ndarray of shape (B,) containing discrete actions in [0, 5].
        """
        if not isinstance(states, np.ndarray):
            states = np.asarray(states, dtype=np.float32)

        if states.ndim == 1:
            states = states.reshape(1, -1)

        batch_tensor = torch.from_numpy(states).to(device=self.device, dtype=torch.float32)

        with torch.inference_mode():
            dist = self.model.actor(batch_tensor)
            if deterministic:
                actions = torch.argmax(dist.logits, dim=-1)
            else:
                actions = dist.sample()

        return actions.cpu().numpy()

    def benchmark_throughput(
        self,
        batch_size: int = 100000,
        num_batches: int = 10
    ) -> Dict[str, Any]:
        """
        Measures raw inference throughput in agent actions per second at scale.
        """
        # Generate synthetic states
        dummy_states = np.random.randn(batch_size, self.state_dim).astype(np.float32)

        # Warm-up run
        _ = self.batch_act(dummy_states[:1000], deterministic=True)
        if self.device.type == "cuda":
            torch.cuda.synchronize()

        start_time = time.perf_counter()
        total_evaluations = batch_size * num_batches

        for _ in range(num_batches):
            _ = self.batch_act(dummy_states, deterministic=True)
            if self.device.type == "cuda":
                torch.cuda.synchronize()

        elapsed = time.perf_counter() - start_time
        throughput = total_evaluations / elapsed if elapsed > 0 else 0.0

        vram_allocated_mb = 0.0
        if self.device.type == "cuda":
            vram_allocated_mb = torch.cuda.memory_allocated() / (1024 * 1024)

        return {
            "device": str(self.device),
            "batch_size": batch_size,
            "num_batches": num_batches,
            "total_actions": total_evaluations,
            "elapsed_seconds": elapsed,
            "throughput_actions_per_sec": throughput,
            "latency_ms_per_batch": (elapsed / num_batches) * 1000.0,
            "vram_allocated_mb": vram_allocated_mb
        }


class ConcurrentMarketSimulator:
    """
    Orchestrates large-scale simulations across multiple parallel market environments,
    collecting agent states and delegating bulk action decisions to GPUVectorAgentEngine.
    """
    def __init__(
        self,
        num_parallel_envs: int = 8,
        agents_per_env: int = 100,
        agent_engine: Optional[GPUVectorAgentEngine] = None
    ):
        self.num_parallel_envs = num_parallel_envs
        self.agents_per_env = agents_per_env
        self.total_concurrent_agents = num_parallel_envs * agents_per_env
        self.engine = agent_engine or GPUVectorAgentEngine()

    def run_concurrent_steps(self, num_ticks: int = 50) -> Dict[str, Any]:
        """
        Simulates concurrent steps, batching all agent states across all environments.
        """
        total_agent_decisions = self.total_concurrent_agents * num_ticks
        start_time = time.perf_counter()

        for _ in range(num_ticks):
            # Batch observations for all concurrent agents
            batch_states = np.random.randn(self.total_concurrent_agents, 12).astype(np.float32)
            _ = self.engine.batch_act(batch_states, deterministic=True)

        elapsed = time.perf_counter() - start_time
        throughput = total_agent_decisions / elapsed if elapsed > 0 else 0.0

        return {
            "num_parallel_envs": self.num_parallel_envs,
            "agents_per_env": self.agents_per_env,
            "total_concurrent_agents": self.total_concurrent_agents,
            "num_ticks": num_ticks,
            "total_decisions_evaluated": total_agent_decisions,
            "elapsed_seconds": elapsed,
            "decisions_per_second": throughput,
            "device": str(self.engine.device)
        }
