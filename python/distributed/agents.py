import random
import math
import numpy as np
from abc import ABC, abstractmethod
from typing import List, Optional, Dict, Any

from .types import (
    Side, OrderType, AgentType, ActionPriority,
    AgentAction, MarketObservation, TradeReport
)

class DistributedAgent(ABC):
    """
    Abstract base class for agents running within distributed worker processes.
    Maintains autonomous local state (capital, inventory, active orders) and generates
    actions based on distributed MarketObservation broadcasts.
    """
    def __init__(
        self,
        agent_id: int,
        agent_type: AgentType,
        initial_capital: float = 1000000.0,
        seed: Optional[int] = None
    ):
        self.agent_id = agent_id
        self.agent_type = agent_type
        self.capital = initial_capital
        self.initial_capital = initial_capital
        self.inventory = 0
        self.active_orders: List[int] = []
        self._order_seq = 0
        self.rng = random.Random(seed if seed is not None else (agent_id ^ 0xDEADBEEF))

    def generate_order_id(self) -> int:
        self._order_seq += 1
        return (self.agent_id * 10000000) + self._order_seq

    def on_trade(self, trade: TradeReport, is_buyer: bool):
        trade_cost = (trade.price / 100.0) * trade.quantity
        if is_buyer:
            self.inventory += trade.quantity
            self.capital -= trade_cost
        else:
            self.inventory -= trade.quantity
            self.capital += trade_cost

        # If resting order was filled, remove from active orders
        if trade.maker_agent_id == self.agent_id:
            if trade.maker_order_id in self.active_orders:
                self.active_orders.remove(trade.maker_order_id)

    def get_portfolio_value(self, current_mid_price: float) -> float:
        return self.capital + (self.inventory * (current_mid_price / 100.0))

    def get_pnl(self, current_mid_price: float) -> float:
        return self.get_portfolio_value(current_mid_price) - self.initial_capital

    @abstractmethod
    def step(self, obs: MarketObservation) -> List[AgentAction]:
        pass


class DistributedMarketMaker(DistributedAgent):
    """
    Autonomous high-frequency market maker posting two-sided multi-level ladders.
    Implements Avellaneda-Stoikov inventory skewing, volatility-adapted spread widening,
    and panic freeze handling.
    """
    LADDER_OFFSETS = [0, 15, 40, 100, 250, 500, 800, 1200]

    def __init__(
        self,
        agent_id: int,
        initial_capital: float = 1000000.0,
        gamma: float = 0.05,
        base_half_spread: int = 4,
        quote_size: int = 15,
        num_levels: int = 5,
        max_inventory: int = 500,
        correlated_withdrawal_threshold: float = 4.0,
        correlation_factor: float = 0.85,
        seed: Optional[int] = None
    ):
        super().__init__(agent_id, AgentType.MARKET_MAKER, initial_capital, seed)
        self.gamma = gamma
        self.base_half_spread = base_half_spread
        self.quote_size = quote_size
        self.num_levels = num_levels
        self.max_inventory = max_inventory
        self.correlated_withdrawal_threshold = correlated_withdrawal_threshold
        self.correlation_factor = correlation_factor
        self.frozen_ticks = 0

    def freeze(self, ticks: int):
        self.frozen_ticks = ticks

    def step(self, obs: MarketObservation) -> List[AgentAction]:
        actions: List[AgentAction] = []

        # 0. Check exogenous freeze state
        if self.frozen_ticks > 0:
            self.frozen_ticks -= 1
            for oid in list(self.active_orders):
                actions.append(AgentAction(
                    agent_id=self.agent_id,
                    side=int(Side.BUY),
                    order_type=int(OrderType.CANCEL),
                    price=0,
                    quantity=0,
                    order_id=self.generate_order_id(),
                    target_cancel_id=oid,
                    priority=int(ActionPriority.CANCEL),
                    step=obs.current_tick,
                    action_type=5 # CANCEL_ALL
                ))
            self.active_orders.clear()
            return actions

        # 0b. Endogenous correlated liquidity withdrawal under extreme volatility
        if obs.volatility_score >= self.correlated_withdrawal_threshold:
            excess_vol = obs.volatility_score - self.correlated_withdrawal_threshold
            p_withdraw = min(0.95, excess_vol * 0.15 * self.correlation_factor)
            if self.rng.random() < p_withdraw:
                # Correlated pull of resting quotes to preserve capital
                for oid in list(self.active_orders):
                    actions.append(AgentAction(
                        agent_id=self.agent_id,
                        side=int(Side.BUY),
                        order_type=int(OrderType.CANCEL),
                        price=0,
                        quantity=0,
                        order_id=self.generate_order_id(),
                        target_cancel_id=oid,
                        priority=int(ActionPriority.CANCEL),
                        step=obs.current_tick,
                        action_type=5
                    ))
                self.active_orders.clear()
                return actions

        # 1. Cancel previous resting quotes to refresh quotes
        for oid in list(self.active_orders):
            actions.append(AgentAction(
                agent_id=self.agent_id,
                side=int(Side.BUY),
                order_type=int(OrderType.CANCEL),
                price=0,
                quantity=0,
                order_id=self.generate_order_id(),
                target_cancel_id=oid,
                priority=int(ActionPriority.CANCEL),
                step=obs.current_tick,
                action_type=5
            ))
        self.active_orders.clear()

        # 2. Reference price
        ref_price = int(round(obs.mid_price)) if obs.mid_price > 0 else 10000

        # 3. Avellaneda-Stoikov inventory skew
        inventory_skew = self.inventory * self.gamma * 10.0
        reservation_price = int(round(ref_price - inventory_skew))

        # Dynamic spread widening during high volatility
        vol = obs.volatility_score
        spread_mult = 1.0 + min(5.0, vol * 0.2)
        effective_half_spread = max(2, int(round(self.base_half_spread * spread_mult)))

        # 4. Inventory bounds: limit risk if holding excessive position
        can_bid = (self.inventory < self.max_inventory)
        can_ask = (self.inventory > -self.max_inventory)

        # 5. Quote multi-tier ladder
        for level in range(self.num_levels):
            step_offset = self.LADDER_OFFSETS[level] if level < len(self.LADDER_OFFSETS) else level * 150

            # Bid quote (only if below max long inventory)
            if can_bid:
                bid_price = reservation_price - effective_half_spread - step_offset
                if bid_price > 0:
                    bid_id = self.generate_order_id()
                    self.active_orders.append(bid_id)
                    actions.append(AgentAction(
                        agent_id=self.agent_id,
                        side=int(Side.BUY),
                        order_type=int(OrderType.LIMIT),
                        price=bid_price,
                        quantity=self.quote_size,
                        order_id=bid_id,
                        priority=int(ActionPriority.LIQUIDITY_PROVIDER),
                        step=obs.current_tick,
                        action_type=3 # LIMIT_BUY
                    ))

            # Ask quote (only if above max short inventory)
            if can_ask:
                ask_price = reservation_price + effective_half_spread + step_offset
                if ask_price > reservation_price - effective_half_spread:
                    ask_id = self.generate_order_id()
                    self.active_orders.append(ask_id)
                    actions.append(AgentAction(
                        agent_id=self.agent_id,
                        side=int(Side.SELL),
                        order_type=int(OrderType.LIMIT),
                        price=ask_price,
                        quantity=self.quote_size,
                        order_id=ask_id,
                        priority=int(ActionPriority.LIQUIDITY_PROVIDER),
                        step=obs.current_tick,
                        action_type=4 # LIMIT_SELL
                    ))

        return actions



class DistributedNoiseTrader(DistributedAgent):
    """
    Simulates stochastic noise order flow. Capped at 2 active resting orders
    to prevent unphysical order accumulation.
    """
    def __init__(
        self,
        agent_id: int,
        initial_capital: float = 1000000.0,
        activity_prob: float = 0.30,
        seed: Optional[int] = None
    ):
        super().__init__(agent_id, AgentType.NOISE_TRADER, initial_capital, seed)
        self.activity_prob = activity_prob

    def step(self, obs: MarketObservation) -> List[AgentAction]:
        actions: List[AgentAction] = []
        if self.rng.random() > self.activity_prob:
            return actions

        # Cancel oldest order if >= 2 active
        if len(self.active_orders) >= 2 or (self.active_orders and self.rng.random() < 0.50):
            oldest_id = self.active_orders.pop(0)
            actions.append(AgentAction(
                agent_id=self.agent_id,
                side=int(Side.BUY),
                order_type=int(OrderType.CANCEL),
                price=0,
                quantity=0,
                order_id=self.generate_order_id(),
                target_cancel_id=oldest_id,
                priority=int(ActionPriority.CANCEL),
                step=obs.current_tick,
                action_type=5
            ))

        side = Side.BUY if self.rng.random() < 0.5 else Side.SELL
        is_market = self.rng.random() < 0.25
        qty = self.rng.randint(1, 15)

        if is_market:
            actions.append(AgentAction(
                agent_id=self.agent_id,
                side=int(side),
                order_type=int(OrderType.MARKET),
                price=0,
                quantity=qty,
                order_id=self.generate_order_id(),
                priority=int(ActionPriority.REGULAR),
                step=obs.current_tick,
                action_type=1 if side == Side.BUY else 2
            ))
        else:
            mid = int(round(obs.mid_price)) if obs.mid_price > 0 else 10000
            offset = self.rng.randint(-20, 20)
            price = max(100, mid + offset)
            oid = self.generate_order_id()
            self.active_orders.append(oid)
            actions.append(AgentAction(
                agent_id=self.agent_id,
                side=int(side),
                order_type=int(OrderType.LIMIT),
                price=price,
                quantity=qty,
                order_id=oid,
                priority=int(ActionPriority.REGULAR),
                step=obs.current_tick,
                action_type=3 if side == Side.BUY else 4
            ))

        return actions


class DistributedMomentumTrader(DistributedAgent):
    """
    Trend-following momentum agent. Submits aggressive market orders when
    10-tick price velocity exceeds threshold.
    """
    def __init__(
        self,
        agent_id: int,
        initial_capital: float = 1000000.0,
        trend_threshold: float = 0.005,
        order_qty: int = 20,
        seed: Optional[int] = None
    ):
        super().__init__(agent_id, AgentType.MOMENTUM_TRADER, initial_capital, seed)
        self.trend_threshold = trend_threshold
        self.order_qty = order_qty
        self.price_history: List[float] = []

    def step(self, obs: MarketObservation) -> List[AgentAction]:
        self.price_history.append(obs.mid_price)
        if len(self.price_history) > 10:
            self.price_history.pop(0)

        if len(self.price_history) < 5:
            return []

        p_start = self.price_history[0]
        p_now = self.price_history[-1]
        if p_start <= 0:
            return []

        trend = (p_now - p_start) / p_start
        actions: List[AgentAction] = []

        if trend > self.trend_threshold:
            # Bullish: aggressively buy
            actions.append(AgentAction(
                agent_id=self.agent_id,
                side=int(Side.BUY),
                order_type=int(OrderType.MARKET),
                price=0,
                quantity=self.order_qty,
                order_id=self.generate_order_id(),
                priority=int(ActionPriority.AGGRESSIVE),
                step=obs.current_tick,
                action_type=1
            ))
        elif trend < -self.trend_threshold:
            # Bearish: aggressively sell
            actions.append(AgentAction(
                agent_id=self.agent_id,
                side=int(Side.SELL),
                order_type=int(OrderType.MARKET),
                price=0,
                quantity=self.order_qty,
                order_id=self.generate_order_id(),
                priority=int(ActionPriority.AGGRESSIVE),
                step=obs.current_tick,
                action_type=2
            ))

        return actions


class DistributedLiquidityTrader(DistributedAgent):
    """
    Executes mandatory buy/sell mandate on a periodic schedule.
    """
    def __init__(
        self,
        agent_id: int,
        side: Side,
        initial_capital: float = 1000000.0,
        interval: int = 5,
        order_qty: int = 10,
        seed: Optional[int] = None
    ):
        super().__init__(agent_id, AgentType.LIQUIDITY_TRADER, initial_capital, seed)
        self.side = side
        self.interval = interval
        self.order_qty = order_qty

    def step(self, obs: MarketObservation) -> List[AgentAction]:
        if obs.current_tick % self.interval != 0:
            return []

        return [AgentAction(
            agent_id=self.agent_id,
            side=int(self.side),
            order_type=int(OrderType.MARKET),
            price=0,
            quantity=self.order_qty,
            order_id=self.generate_order_id(),
            priority=int(ActionPriority.REGULAR),
            step=obs.current_tick,
            action_type=1 if self.side == Side.BUY else 2
        )]


class DistributedInstitutionalTrader(DistributedAgent):
    """
    Distressed seller or institutional block liquidity taker.
    """
    def __init__(
        self,
        agent_id: int,
        initial_capital: float = 10000000.0,
        seed: Optional[int] = None
    ):
        super().__init__(agent_id, AgentType.INSTITUTIONAL_TRADER, initial_capital, seed)
        self.pending_shock_qty = 0

    def trigger_liquidation(self, qty: int):
        self.pending_shock_qty += qty

    def step(self, obs: MarketObservation) -> List[AgentAction]:
        if self.pending_shock_qty <= 0:
            return []

        qty = min(self.pending_shock_qty, 1000)
        self.pending_shock_qty -= qty
        return [AgentAction(
            agent_id=self.agent_id,
            side=int(Side.SELL),
            order_type=int(OrderType.MARKET),
            price=0,
            quantity=qty,
            order_id=self.generate_order_id(),
            priority=int(ActionPriority.AGGRESSIVE),
            step=obs.current_tick,
            action_type=2
        )]
