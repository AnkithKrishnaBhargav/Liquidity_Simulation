import random
from dataclasses import dataclass, field
from typing import List, Tuple, Dict, Any

from python.distributed.types import Side, AgentType
from python.distributed.agents import (
    DistributedAgent, DistributedMarketMaker, DistributedNoiseTrader,
    DistributedMomentumTrader, DistributedLiquidityTrader, DistributedInstitutionalTrader
)
from python.distributed.scheduler import DeterministicRNGStream

@dataclass
class PopulationConfig:
    total_agents: int = 1000
    mm_ratio: float = 0.05
    noise_ratio: float = 0.70
    momentum_ratio: float = 0.15
    liquidity_ratio: float = 0.08
    institutional_ratio: float = 0.02

    # Heterogeneous parameter ranges
    gamma_range: Tuple[float, float] = (0.01, 0.10)
    base_spread_range: Tuple[int, int] = (2, 8)
    quote_size_range: Tuple[int, int] = (5, 50)
    capital_range: Tuple[float, float] = (500000.0, 5000000.0)
    master_seed: int = 42

class PopulationGenerator:
    """
    Constructs large-scale, heterogeneous agent populations with individualized
    risk aversion, capital constraints, and quoting strategies.
    """
    @classmethod
    def generate_population(cls, config: PopulationConfig) -> List[DistributedAgent]:
        total = config.total_agents
        n_mm = max(1, int(total * config.mm_ratio))
        n_mom = max(1, int(total * config.momentum_ratio))
        n_liq = max(1, int(total * config.liquidity_ratio))
        n_inst = max(1, int(total * config.institutional_ratio))
        n_noise = total - (n_mm + n_mom + n_liq + n_inst)
        if n_noise < 1:
            n_noise = 1

        agents: List[DistributedAgent] = []
        master_rng = random.Random(config.master_seed)

        # 1. Market Makers
        for i in range(n_mm):
            aid = 1001 + i
            seed_i = DeterministicRNGStream.derive_seed(config.master_seed, aid, "mm")
            agent_rng = random.Random(seed_i)
            gamma = agent_rng.uniform(*config.gamma_range)
            base_spread = agent_rng.randint(*config.base_spread_range)
            quote_size = agent_rng.randint(*config.quote_size_range)
            cap = agent_rng.uniform(*config.capital_range)

            agents.append(DistributedMarketMaker(
                agent_id=aid,
                initial_capital=cap,
                gamma=gamma,
                base_half_spread=base_spread,
                quote_size=quote_size,
                seed=seed_i
            ))

        # 2. Momentum Traders
        for i in range(n_mom):
            aid = 2001 + i
            seed_i = DeterministicRNGStream.derive_seed(config.master_seed, aid, "mom")
            agents.append(DistributedMomentumTrader(
                agent_id=aid,
                seed=seed_i
            ))

        # 3. Liquidity Traders
        for i in range(n_liq):
            aid = 3001 + i
            seed_i = DeterministicRNGStream.derive_seed(config.master_seed, aid, "liq")
            side = Side.BUY if (i % 2 == 0) else Side.SELL
            agents.append(DistributedLiquidityTrader(
                agent_id=aid,
                side=side,
                seed=seed_i
            ))

        # 4. Noise Traders
        for i in range(n_noise):
            aid = 4001 + i
            seed_i = DeterministicRNGStream.derive_seed(config.master_seed, aid, "noise")
            agents.append(DistributedNoiseTrader(
                agent_id=aid,
                seed=seed_i
            ))

        # 5. Institutional Traders
        for i in range(n_inst):
            aid = 9001 + i
            seed_i = DeterministicRNGStream.derive_seed(config.master_seed, aid, "inst")
            agents.append(DistributedInstitutionalTrader(
                agent_id=aid,
                seed=seed_i
            ))

        return agents
