import os
import sys
import pytest
import numpy as np
import torch

# Ensure project root in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from python.compute import CPUBackend, GPUBackend, GPURandomGenerator

def test_cpu_backend_quotes_and_noise():
    backend = CPUBackend()
    backend.allocate_agent_buffers(num_market_makers=50, num_noise_traders=200, num_momentum_traders=20)
    
    quotes = backend.batch_compute_market_maker_quotes(ref_price=10000.0, volatility_score=1.5, num_levels=5)
    assert quotes["bid_prices"].shape == (50, 5)
    assert quotes["ask_prices"].shape == (50, 5)
    assert np.all(quotes["bid_prices"] > 0)
    assert np.all(quotes["ask_prices"] > quotes["bid_prices"])

    noise = backend.batch_compute_noise_orders(mid_price=10000.0)
    assert len(noise["active_mask"]) == 200
    assert len(noise["quantities"]) == 200

def test_gpu_backend_quotes_and_noise():
    backend = GPUBackend()
    backend.allocate_agent_buffers(num_market_makers=50, num_noise_traders=200, num_momentum_traders=20)
    
    quotes = backend.batch_compute_market_maker_quotes(ref_price=10000.0, volatility_score=1.5, num_levels=5)
    assert quotes["bid_prices"].shape == (50, 5)
    assert quotes["ask_prices"].shape == (50, 5)
    assert np.all(quotes["bid_prices"] > 0)
    assert np.all(quotes["ask_prices"] > quotes["bid_prices"])

    noise = backend.batch_compute_noise_orders(mid_price=10000.0)
    assert len(noise["active_mask"]) == 200

def test_gpu_random_generator_statistics():
    rng = GPURandomGenerator(master_seed=12345)
    draws = rng.generate_uniform(num_agents=10000, step=1, stream_tag=0)
    
    mean_val = float(torch.mean(draws).item())
    var_val = float(torch.var(draws).item())
    
    # Theoretical uniform(0,1): mean = 0.5, var = 1/12 ~= 0.0833
    assert abs(mean_val - 0.5) < 0.02
    assert abs(var_val - 0.0833) < 0.02
