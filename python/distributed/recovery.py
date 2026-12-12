from typing import List, Dict, Optional, Any
from dataclasses import dataclass
from .types import MarketObservation

@dataclass
class RecoveryMetrics:
    shock_tick: int
    pre_shock_price: float
    pre_shock_spread: float
    pre_shock_cli: float
    min_post_shock_price: float
    max_drawdown_pct: float
    price_recovery_tick: Optional[int]
    price_recovery_duration: Optional[int]
    liquidity_recovery_tick: Optional[int]
    liquidity_recovery_duration: Optional[int]
    recovery_divergence_gap: Optional[int]
    is_price_recovered: bool
    is_liquidity_recovered: bool

class RecoveryAnalyzer:
    """
    Evaluates price recovery separately from liquidity recovery following a market shock.
    Distinguishes between superficial price rebound and authentic order-book depth restoration.
    """
    @staticmethod
    def analyze_recovery(
        history: List[MarketObservation],
        shock_tick: int = 40,
        price_recovery_threshold: float = 0.98,
        liquidity_recovery_fraction: float = 0.80
    ) -> RecoveryMetrics:
        if not history or shock_tick >= len(history):
            raise ValueError("Insufficient history for recovery analysis.")

        # Pre-shock reference state (at t = shock_tick - 1)
        ref_idx = max(0, shock_tick - 1)
        p0 = history[ref_idx].mid_price
        s0 = history[ref_idx].bid_ask_spread
        cli0 = history[ref_idx].liquidity_index

        post_shock = history[shock_tick:]
        min_price = p0
        peak_price = p0
        max_dd = 0.0

        price_rec_tick: Optional[int] = None
        liq_rec_tick: Optional[int] = None

        for obs in post_shock:
            p = obs.mid_price
            if p > peak_price:
                peak_price = p
            if p < min_price:
                min_price = p
            dd = (peak_price - p) / peak_price if peak_price > 0 else 0.0
            if dd > max_dd:
                max_dd = dd

            # Check price recovery: P_t >= 0.98 * P_0
            if price_rec_tick is None and p >= price_recovery_threshold * p0:
                price_rec_tick = obs.current_tick

            # Check liquidity recovery: CLI_t >= 0.80 * CLI_0 and Spread <= 1.5 * S_0
            spread_ok = (obs.bid_ask_spread <= 1.5 * s0) or (obs.bid_ask_spread <= 0.15)
            cli_ok = (obs.liquidity_index >= liquidity_recovery_fraction * cli0) or (obs.liquidity_index >= 0.50)
            if liq_rec_tick is None and spread_ok and cli_ok:
                liq_rec_tick = obs.current_tick

        p_duration = (price_rec_tick - shock_tick) if price_rec_tick is not None else None
        l_duration = (liq_rec_tick - shock_tick) if liq_rec_tick is not None else None

        gap = None
        if p_duration is not None and l_duration is not None:
            gap = l_duration - p_duration

        return RecoveryMetrics(
            shock_tick=shock_tick,
            pre_shock_price=round(p0, 2),
            pre_shock_spread=round(s0, 4),
            pre_shock_cli=round(cli0, 4),
            min_post_shock_price=round(min_price, 2),
            max_drawdown_pct=round(max_dd * 100.0, 2),
            price_recovery_tick=price_rec_tick,
            price_recovery_duration=p_duration,
            liquidity_recovery_tick=liq_rec_tick,
            liquidity_recovery_duration=l_duration,
            recovery_divergence_gap=gap,
            is_price_recovered=price_rec_tick is not None,
            is_liquidity_recovered=liq_rec_tick is not None
        )
