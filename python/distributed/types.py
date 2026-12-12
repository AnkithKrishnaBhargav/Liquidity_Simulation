from dataclasses import dataclass, field
from enum import IntEnum
from typing import List, Optional, Dict, Any

class Side(IntEnum):
    BUY = 0
    SELL = 1

class OrderType(IntEnum):
    LIMIT = 0
    MARKET = 1
    CANCEL = 2

class AgentType(IntEnum):
    MARKET_MAKER = 0
    MOMENTUM_TRADER = 1
    LIQUIDITY_TRADER = 2
    NOISE_TRADER = 3
    INSTITUTIONAL_TRADER = 4
    RL_AGENT = 5

class ActionPriority(IntEnum):
    CANCEL = 0
    LIQUIDITY_PROVIDER = 1
    REGULAR = 2
    AGGRESSIVE = 3

@dataclass
class TradeReport:
    trade_id: int
    maker_order_id: int
    taker_order_id: int
    maker_agent_id: int
    taker_agent_id: int
    taker_side: int
    price: int
    quantity: int
    timestamp: int

@dataclass
class MarketObservation:
    current_tick: int
    mid_price: float
    bid_ask_spread: float
    relative_spread: float
    top5_bid_depth: int
    top5_ask_depth: int
    order_imbalance: float
    volatility_score: float
    liquidity_index: float
    is_crash_active: bool
    crash_count: int
    market_trend: int
    market_volume: int
    total_trades: int
    recent_trades: List[TradeReport] = field(default_factory=list)

@dataclass
class AgentAction:
    agent_id: int
    side: int
    order_type: int
    price: int                     # Price in integer cents (e.g. 10000 = $100.00)
    quantity: int
    order_id: int                  # Globally unique OrderId
    target_cancel_id: Optional[int] = None # For cancellations
    priority: int = int(ActionPriority.REGULAR)
    step: int = 0
    action_type: int = 0           # 0: HOLD, 1: BUY_MKT, 2: SELL_MKT, 3: LIM_BUY, 4: LIM_SELL, 5: CANCEL_ALL

@dataclass
class ActionBatch:
    worker_id: str
    step: int
    actions: List[AgentAction] = field(default_factory=list)

@dataclass
class WorkerRegistration:
    worker_id: str
    pid: int
    assigned_agent_ids: List[int]
    status: str = "READY"

@dataclass
class WorkerHeartbeat:
    worker_id: str
    pid: int
    step: int
    timestamp: float
    active_agents_count: int
    healthy: bool = True

@dataclass
class DistributedSimConfig:
    num_market_makers: int = 5
    num_momentum_traders: int = 20
    num_liquidity_traders: int = 15
    num_noise_traders: int = 100
    num_institutional_traders: int = 2
    initial_price: float = 10000.0   # $100.00 in cents
    market_duration: int = 100
    random_seed: int = 42
    num_workers: int = 2
    single_process: bool = False
    worker_timeout_seconds: float = 5.0
