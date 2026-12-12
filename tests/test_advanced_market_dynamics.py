import os
import sys
import pytest

# Ensure project root in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from python.distributed import (
    DistributedMarketMaker, MarketObservation, Side, OrderType,
    RecoveryAnalyzer, SimulationCoordinator, DistributedSimConfig
)

def test_market_maker_inventory_limits():
    """
    Validates that DistributedMarketMaker enforces hard inventory bounds:
    - If long inventory exceeds max_inventory, it ceases submitting bid quotes.
    - If short inventory exceeds max_inventory, it ceases submitting ask quotes.
    """
    mm = DistributedMarketMaker(
        agent_id=1001,
        max_inventory=100,
        quote_size=10,
        num_levels=3,
        correlated_withdrawal_threshold=50.0 # disable vol withdrawal for this unit test
    )
    obs = MarketObservation(
        current_tick=5,
        mid_price=10000.0,
        bid_ask_spread=0.08,
        relative_spread=0.0008,
        top5_bid_depth=100,
        top5_ask_depth=100,
        order_imbalance=0.0,
        volatility_score=1.0,
        liquidity_index=0.85,
        is_crash_active=False,
        crash_count=0,
        market_trend=0,
        market_volume=1000,
        total_trades=50
    )

    # Normal state: quotes both bids and asks
    mm.inventory = 0
    actions = mm.step(obs)
    bids = [a for a in actions if a.order_type == int(OrderType.LIMIT) and a.side == int(Side.BUY)]
    asks = [a for a in actions if a.order_type == int(OrderType.LIMIT) and a.side == int(Side.SELL)]
    assert len(bids) == 3
    assert len(asks) == 3

    # Long limit breached: inventory = 150 > max_inventory 100
    mm.inventory = 150
    actions_long = mm.step(obs)
    bids_long = [a for a in actions_long if a.order_type == int(OrderType.LIMIT) and a.side == int(Side.BUY)]
    asks_long = [a for a in actions_long if a.order_type == int(OrderType.LIMIT) and a.side == int(Side.SELL)]
    assert len(bids_long) == 0 # Ceases bidding to protect balance sheet
    assert len(asks_long) == 3 # Continues asking to offload inventory

    # Short limit breached: inventory = -150 < -max_inventory
    mm.inventory = -150
    actions_short = mm.step(obs)
    bids_short = [a for a in actions_short if a.order_type == int(OrderType.LIMIT) and a.side == int(Side.BUY)]
    asks_short = [a for a in actions_short if a.order_type == int(OrderType.LIMIT) and a.side == int(Side.SELL)]
    assert len(bids_short) == 3 # Continues bidding to cover short
    assert len(asks_short) == 0 # Ceases asking

def test_correlated_liquidity_withdrawal():
    """
    Validates that extreme volatility triggers endogenous quote withdrawal.
    """
    mms = [
        DistributedMarketMaker(
            agent_id=1000 + i,
            correlated_withdrawal_threshold=2.0,
            correlation_factor=0.90,
            seed=42 + i
        )
        for i in range(10)
    ]
    # Extreme volatility state
    obs_panic = MarketObservation(
        current_tick=10,
        mid_price=9500.0,
        bid_ask_spread=1.50,
        relative_spread=0.015,
        top5_bid_depth=20,
        top5_ask_depth=20,
        order_imbalance=-0.80,
        volatility_score=10.0, # High volatility triggers withdrawal
        liquidity_index=0.15,
        is_crash_active=True,
        crash_count=1,
        market_trend=-1,
        market_volume=5000,
        total_trades=200
    )

    withdrew_count = 0
    for mm in mms:
        actions = mm.step(obs_panic)
        # If withdrew, it placed 0 limit quotes
        limit_orders = [a for a in actions if a.order_type == int(OrderType.LIMIT)]
        if len(limit_orders) == 0:
            withdrew_count += 1

    # Over 10 market makers, majority should withdraw quotes under extreme volatility
    assert withdrew_count >= 5

def test_price_vs_liquidity_recovery():
    """
    Validates that RecoveryAnalyzer tracks price recovery separately from liquidity recovery
    and identifies the recovery divergence gap.
    """
    # Construct synthetic episode history of 50 ticks with shock at tick 20
    history = []
    for t in range(50):
        if t < 20: # Pre-shock
            p = 10000.0
            s = 0.08
            cli = 0.85
        elif t < 25: # Shock trough
            p = 8500.0
            s = 2.50
            cli = 0.15
        elif t < 30: # Price rebounds quickly, but spread/liquidity remains damaged
            p = 9950.0 # Price recovered (>= 0.98 * 10000)
            s = 1.20 # Spread still wide
            cli = 0.35 # CLI still damaged
        else: # Full liquidity recovery at t=35
            p = 10000.0
            s = 0.08
            cli = 0.82

        history.append(MarketObservation(
            current_tick=t,
            mid_price=p,
            bid_ask_spread=s,
            relative_spread=s / p,
            top5_bid_depth=100,
            top5_ask_depth=100,
            order_imbalance=0.0,
            volatility_score=1.0,
            liquidity_index=cli,
            is_crash_active=False,
            crash_count=0,
            market_trend=0,
            market_volume=100,
            total_trades=10
        ))

    metrics = RecoveryAnalyzer.analyze_recovery(history, shock_tick=20)
    assert metrics.is_price_recovered is True
    assert metrics.is_liquidity_recovered is True
    assert metrics.price_recovery_tick == 25
    assert metrics.liquidity_recovery_tick == 30
    assert metrics.price_recovery_duration == 5
    assert metrics.liquidity_recovery_duration == 10
    assert metrics.recovery_divergence_gap == 5 # 5 ticks of "phantom recovery"

if __name__ == "__main__":
    pytest.main(["-v", __file__])
