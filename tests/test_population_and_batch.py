import os
import sys
import pytest

# Ensure project root in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from python.population.generator import PopulationConfig, PopulationGenerator
from python.population.batch_manager import BatchSimulationManager
from python.distributed.types import AgentType

def test_population_generator():
    cfg = PopulationConfig(
        total_agents=200,
        mm_ratio=0.10,
        momentum_ratio=0.15,
        liquidity_ratio=0.10,
        institutional_ratio=0.05,
        master_seed=42
    )
    agents = PopulationGenerator.generate_population(cfg)
    assert len(agents) == 200

    mms = [a for a in agents if a.agent_type == AgentType.MARKET_MAKER]
    assert len(mms) == 20
    # Check that market makers have heterogeneous spread/quote sizes
    spreads = {m.base_half_spread for m in mms}
    assert len(spreads) > 1

def test_batch_simulation_manager(tmp_path):
    mgr = BatchSimulationManager()
    configs = [
        {"seed": 101, "scenario": "BASELINE", "market_duration": 15, "num_market_makers": 2, "num_noise_traders": 10},
        {"seed": 102, "scenario": "SELL_SHOCK", "market_duration": 15, "num_market_makers": 2, "num_noise_traders": 10}
    ]
    out_csv = str(tmp_path / "batch_out.csv")
    results = mgr.run_batch_experiments(configs, output_csv=out_csv)

    assert len(results) == 2
    assert results[0]["scenario"] == "BASELINE"
    assert results[1]["scenario"] == "SELL_SHOCK"
    assert os.path.exists(out_csv)
