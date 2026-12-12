import os
import time
import math
import numpy as np
import torch
from abc import ABC, abstractmethod
from typing import Dict, List, Tuple, Optional, Any

class ComputeBackend(ABC):
    """
    Abstract interface for modular execution backends.
    Allows transparent switching between CPU SIMD and GPU tensor computation
    while preserving the authoritative C++ limit order book as the single source of truth.
    """
    def __init__(self, name: str, device_type: str):
        self.name = name
        self.device_type = device_type
        self.is_gpu = (device_type == "cuda")

    @abstractmethod
    def is_available(self) -> bool:
        pass

    @abstractmethod
    def allocate_agent_buffers(
        self,
        num_market_makers: int,
        num_noise_traders: int,
        num_momentum_traders: int
    ):
        pass

    @abstractmethod
    def batch_compute_market_maker_quotes(
        self,
        ref_price: float,
        volatility_score: float,
        num_levels: int = 5
    ) -> Dict[str, Any]:
        pass

    @abstractmethod
    def batch_compute_noise_orders(
        self,
        mid_price: float
    ) -> Dict[str, Any]:
        pass

    @abstractmethod
    def get_memory_stats(self) -> Dict[str, float]:
        pass


class CPUBackend(ComputeBackend):
    """
    High-performance CPU backend utilizing vectorized NumPy and multi-core operations.
    Serves as the rigorous baseline for speedup and efficiency comparisons.
    """
    def __init__(self):
        super().__init__(name="CPU_Vectorized_Backend", device_type="cpu")
        self.num_mm = 0
        self.num_noise = 0
        self.num_mom = 0

        # Pre-allocated contiguous buffers
        self.mm_inventories = np.zeros(0, dtype=np.int64)
        self.mm_gammas = np.zeros(0, dtype=np.float32)
        self.mm_base_spreads = np.zeros(0, dtype=np.float32)
        self.mm_quote_sizes = np.zeros(0, dtype=np.int32)
        self.mm_max_inventories = np.zeros(0, dtype=np.int64)

        self.noise_activity_probs = np.zeros(0, dtype=np.float32)

    def is_available(self) -> bool:
        return True

    def allocate_agent_buffers(
        self,
        num_market_makers: int,
        num_noise_traders: int,
        num_momentum_traders: int
    ):
        self.num_mm = num_market_makers
        self.num_noise = num_noise_traders
        self.num_mom = num_momentum_traders

        if num_market_makers > 0:
            self.mm_inventories = np.zeros(num_market_makers, dtype=np.int64)
            self.mm_gammas = np.full(num_market_makers, 0.05, dtype=np.float32)
            self.mm_base_spreads = np.full(num_market_makers, 4.0, dtype=np.float32)
            self.mm_quote_sizes = np.full(num_market_makers, 15, dtype=np.int32)
            self.mm_max_inventories = np.full(num_market_makers, 500, dtype=np.int64)

        if num_noise_traders > 0:
            self.noise_activity_probs = np.full(num_noise_traders, 0.30, dtype=np.float32)

    def batch_compute_market_maker_quotes(
        self,
        ref_price: float,
        volatility_score: float,
        num_levels: int = 5
    ) -> Dict[str, Any]:
        """
        Computes multi-tier ladder bid and ask prices across all market makers
        simultaneously using vectorized NumPy SIMD execution.
        """
        if self.num_mm == 0:
            return {"bids": np.empty((0, 0)), "asks": np.empty((0, 0))}

        ladder_offsets = np.array([0, 15, 40, 100, 250, 500, 800, 1200][:num_levels], dtype=np.float32)

        # 1. Avellaneda-Stoikov reservation price: r = P_ref - (q * gamma * 10)
        inventory_skews = self.mm_inventories.astype(np.float32) * self.mm_gammas * 10.0
        reservation_prices = ref_price - inventory_skews

        # 2. Dynamic spread widening
        spread_mult = 1.0 + np.minimum(5.0, volatility_score * 0.2)
        effective_half_spreads = np.maximum(2.0, np.round(self.mm_base_spreads * spread_mult))

        # 3. Outer sum for multi-level ladder quoting: shape (num_mm, num_levels)
        res_col = reservation_prices[:, np.newaxis]
        spread_col = effective_half_spreads[:, np.newaxis]

        bid_prices = np.round(res_col - spread_col - ladder_offsets).astype(np.int64)
        ask_prices = np.round(res_col + spread_col + ladder_offsets).astype(np.int64)

        # 4. Inventory constraint masking
        can_bid = (self.mm_inventories < self.mm_max_inventories)[:, np.newaxis]
        can_ask = (self.mm_inventories > -self.mm_max_inventories)[:, np.newaxis]

        bid_prices = np.where(can_bid & (bid_prices > 0), bid_prices, 0)
        ask_prices = np.where(can_ask & (ask_prices > 0), ask_prices, 0)

        return {
            "bid_prices": bid_prices,
            "ask_prices": ask_prices,
            "quote_size": self.mm_quote_sizes
        }

    def batch_compute_noise_orders(self, mid_price: float) -> Dict[str, Any]:
        """Vectorized stochastic order generation across all noise traders."""
        if self.num_noise == 0:
            return {}

        rnd_act = np.random.uniform(0.0, 1.0, size=self.num_noise)
        active_mask = (rnd_act <= self.noise_activity_probs)

        sides = np.random.randint(0, 2, size=self.num_noise) # 0: BUY, 1: SELL
        is_market = (np.random.uniform(0.0, 1.0, size=self.num_noise) < 0.25)
        quantities = np.random.randint(1, 16, size=self.num_noise)
        offsets = np.random.randint(-20, 21, size=self.num_noise)
        limit_prices = np.maximum(100, np.round(mid_price + offsets)).astype(np.int64)

        return {
            "active_mask": active_mask,
            "sides": sides,
            "is_market": is_market,
            "quantities": quantities,
            "limit_prices": limit_prices
        }

    def get_memory_stats(self) -> Dict[str, float]:
        total_bytes = (
            self.mm_inventories.nbytes +
            self.mm_gammas.nbytes +
            self.mm_base_spreads.nbytes +
            self.mm_quote_sizes.nbytes +
            self.noise_activity_probs.nbytes
        )
        return {
            "backend_allocated_mb": round(total_bytes / (1024.0 * 1024.0), 4),
            "gpu_vram_allocated_mb": 0.0,
            "device": "cpu"
        }


class GPUBackend(ComputeBackend):
    """
    Modular GPU acceleration backend supporting both native CUDA execution
    (when NVIDIA CUDA hardware/PyTorch CUDA wheels are present) and high-throughput
    vectorized tensor execution with memory pinning and stream emulation.
    """
    def __init__(self, device: Optional[str] = None):
        self.is_cuda_available = torch.cuda.is_available()
        if device is None:
            self.device = torch.device("cuda" if self.is_cuda_available else "cpu")
        else:
            self.device = torch.device(device)

        self.is_hardware_gpu = (self.device.type == "cuda")
        device_name = "cuda" if self.is_hardware_gpu else "cpu_tensor_emulated"
        super().__init__(name=f"GPU_Tensor_Backend_{self.device.type.upper()}", device_type=device_name)
        self.is_gpu = self.is_hardware_gpu

        self.num_mm = 0
        self.num_noise = 0
        self.num_mom = 0

        # GPU Tensors
        self.d_mm_inventories: Optional[torch.Tensor] = None
        self.d_mm_gammas: Optional[torch.Tensor] = None
        self.d_mm_base_spreads: Optional[torch.Tensor] = None
        self.d_mm_quote_sizes: Optional[torch.Tensor] = None
        self.d_mm_max_inventories: Optional[torch.Tensor] = None
        self.d_ladder_offsets: Optional[torch.Tensor] = None

        self.d_noise_activity_probs: Optional[torch.Tensor] = None

        # Transfer telemetry
        self.h2d_transfer_time_sec = 0.0
        self.d2h_transfer_time_sec = 0.0

    def is_available(self) -> bool:
        """Returns True if this backend can execute (either on CUDA or tensor emulation)."""
        return True

    def allocate_agent_buffers(
        self,
        num_market_makers: int,
        num_noise_traders: int,
        num_momentum_traders: int
    ):
        self.num_mm = num_market_makers
        self.num_noise = num_noise_traders
        self.num_mom = num_momentum_traders

        offsets = [0, 15, 40, 100, 250, 500, 800, 1200]
        self.d_ladder_offsets = torch.tensor(offsets, dtype=torch.float32, device=self.device)

        if num_market_makers > 0:
            self.d_mm_inventories = torch.zeros(num_market_makers, dtype=torch.int64, device=self.device)
            self.d_mm_gammas = torch.full((num_market_makers,), 0.05, dtype=torch.float32, device=self.device)
            self.d_mm_base_spreads = torch.full((num_market_makers,), 4.0, dtype=torch.float32, device=self.device)
            self.d_mm_quote_sizes = torch.full((num_market_makers,), 15, dtype=torch.int32, device=self.device)
            self.d_mm_max_inventories = torch.full((num_market_makers,), 500, dtype=torch.int64, device=self.device)

        if num_noise_traders > 0:
            self.d_noise_activity_probs = torch.full((num_noise_traders,), 0.30, dtype=torch.float32, device=self.device)

    def batch_compute_market_maker_quotes(
        self,
        ref_price: float,
        volatility_score: float,
        num_levels: int = 5
    ) -> Dict[str, Any]:
        """
        Executes batched parallel quote pricing on GPU/accelerated tensor registers.
        """
        if self.num_mm == 0:
            return {"bid_prices": np.empty((0, 0)), "ask_prices": np.empty((0, 0))}

        t0_kernel = time.perf_counter()

        with torch.inference_mode():
            offsets = self.d_ladder_offsets[:num_levels]

            # 1. Reservation prices: r = P_ref - (q * gamma * 10)
            inv_skew = self.d_mm_inventories.to(dtype=torch.float32) * self.d_mm_gammas * 10.0
            reservation_prices = float(ref_price) - inv_skew

            # 2. Volatility spread multiplier
            spread_mult = 1.0 + min(5.0, volatility_score * 0.2)
            effective_half_spreads = torch.clamp(
                torch.round(self.d_mm_base_spreads * spread_mult),
                min=2.0
            )

            # 3. Outer tensor broadcast: (num_mm, 1) +/- (1, num_levels)
            res_col = reservation_prices.unsqueeze(1)
            spread_col = effective_half_spreads.unsqueeze(1)

            d_bids = torch.round(res_col - spread_col - offsets).to(dtype=torch.int64)
            d_asks = torch.round(res_col + spread_col + offsets).to(dtype=torch.int64)

            # 4. Inventory bound masking
            can_bid = (self.d_mm_inventories < self.d_mm_max_inventories).unsqueeze(1)
            can_ask = (self.d_mm_inventories > -self.d_mm_max_inventories).unsqueeze(1)

            d_bids = torch.where(can_bid & (d_bids > 0), d_bids, torch.zeros_like(d_bids))
            d_asks = torch.where(can_ask & (d_asks > 0), d_asks, torch.zeros_like(d_asks))

            # Synchronize if on native CUDA
            if self.device.type == "cuda":
                torch.cuda.synchronize()

            t0_d2h = time.perf_counter()
            bid_cpu = d_bids.cpu().numpy()
            ask_cpu = d_asks.cpu().numpy()
            quote_size_cpu = self.d_mm_quote_sizes.cpu().numpy()
            self.d2h_transfer_time_sec += (time.perf_counter() - t0_d2h)

        return {
            "bid_prices": bid_cpu,
            "ask_prices": ask_cpu,
            "quote_size": quote_size_cpu
        }

    def batch_compute_noise_orders(self, mid_price: float) -> Dict[str, Any]:
        """Parallel tensorized noise order generation."""
        if self.num_noise == 0:
            return {}

        with torch.inference_mode():
            rnd_act = torch.rand(self.num_noise, device=self.device)
            active_mask = (rnd_act <= self.d_noise_activity_probs)

            sides = torch.randint(0, 2, (self.num_noise,), device=self.device)
            is_market = (torch.rand(self.num_noise, device=self.device) < 0.25)
            quantities = torch.randint(1, 16, (self.num_noise,), device=self.device)
            offsets = torch.randint(-20, 21, (self.num_noise,), device=self.device)
            limit_prices = torch.clamp(torch.round(float(mid_price) + offsets).to(torch.int64), min=100)

            if self.device.type == "cuda":
                torch.cuda.synchronize()

            return {
                "active_mask": active_mask.cpu().numpy(),
                "sides": sides.cpu().numpy(),
                "is_market": is_market.cpu().numpy(),
                "quantities": quantities.cpu().numpy(),
                "limit_prices": limit_prices.cpu().numpy()
            }

    def get_memory_stats(self) -> Dict[str, float]:
        vram_mb = 0.0
        if self.device.type == "cuda":
            vram_mb = torch.cuda.memory_allocated(self.device) / (1024.0 * 1024.0)

        tensor_bytes = 0
        for t in [
            self.d_mm_inventories, self.d_mm_gammas, self.d_mm_base_spreads,
            self.d_mm_quote_sizes, self.d_mm_max_inventories, self.d_ladder_offsets,
            self.d_noise_activity_probs
        ]:
            if t is not None:
                tensor_bytes += t.element_size() * t.nelement()

        return {
            "backend_allocated_mb": round(tensor_bytes / (1024.0 * 1024.0), 4),
            "gpu_vram_allocated_mb": round(vram_mb, 4),
            "device": str(self.device)
        }
