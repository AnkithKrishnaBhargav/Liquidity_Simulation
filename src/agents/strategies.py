"""Rule-based trading agents. Heuristics only — no learned policies."""

from __future__ import annotations

import random
from collections import deque

from src.market import OrderType, Side

from .base import Action, Observation, OrderIntent, TradingAgent


class MarketMaker(TradingAgent):
    """Posts a symmetric bid and ask around the mid-price.

    Half-spread is ``base_spread / 2 * (1 + vol_scale * volatility)``,
    multiplied by ``sell_shock_spread_mult`` while that multiplier is
    elevated (dump window and decaying recovery) so quotes walk in
    instead of snapping to a tight 0.2 spread.
    Positive inventory skews quotes down (eager to sell); negative inventory
    skews them up. Returns ``LIMIT_ORDER`` when a mid exists (including a
    one-sided book, whose mid is the remaining quote), otherwise ``HOLD``.
    Quotes are clamped so they rest rather than crossing the opposite side.
    """

    def __init__(
        self,
        agent_id: str,
        capital: float = 100_000.0,
        inventory: float = 0.0,
        *,
        base_spread: float = 0.2,
        quote_size: float = 1.0,
        vol_scale: float = 1.0,
        inventory_skew: float = 0.01,
    ) -> None:
        super().__init__(agent_id, capital, inventory)
        self.base_spread = float(base_spread)
        self.quote_size = float(quote_size)
        self.vol_scale = float(vol_scale)
        self.inventory_skew = float(inventory_skew)

    def decide(self, obs: Observation) -> Action:
        if obs.mid_price is None or self.quote_size <= 0:
            return self._commit(Action.HOLD)
        freeze = int(getattr(self._market, "liquidity_freeze_remaining", 0) or 0)
        if freeze > 0:
            return self._commit(Action.HOLD)

        half = 0.5 * self.base_spread * (1.0 + self.vol_scale * max(obs.volatility, 0.0))
        # Elevated while a sell shock is decaying — not only during the dump
        # window — so quotes walk in instead of snapping to a 0.2 spread.
        spread_mult = float(getattr(self._market, "sell_shock_spread_mult", 1.0) or 1.0)
        if spread_mult > 1.0:
            half *= spread_mult
        skew = self.inventory_skew * obs.inventory
        bid = obs.mid_price - half - skew
        ask = obs.mid_price + half - skew
        bid, ask = self._clamp_passive(bid, ask, half)

        return self._commit(
            Action.LIMIT_ORDER,
            [
                OrderIntent(Side.BUY, self.quote_size, OrderType.LIMIT, round(bid, 10)),
                OrderIntent(Side.SELL, self.quote_size, OrderType.LIMIT, round(ask, 10)),
            ],
        )

    def _clamp_passive(
        self, bid: float, ask: float, half: float
    ) -> tuple[float, float]:
        """Keep quotes as resting liquidity; do not cross the opposite side.

        When the book is already one-sided, ``mid`` equals the remaining
        quote. Unclamped inventory skew can then make the new ask trade
        through the bid (or vice versa), so the intended two-sided quote
        never rests.
        """
        tick = max(half, 1e-6)
        book = getattr(self._market, "book", None) if self._market is not None else None
        best_bid = book.best_bid() if book is not None else None
        best_ask = book.best_ask() if book is not None else None
        if best_ask is not None and best_ask.price is not None and bid >= best_ask.price:
            bid = best_ask.price - tick
        if best_bid is not None and best_bid.price is not None and ask <= best_bid.price:
            ask = best_bid.price + tick
        if bid <= 0:
            bid = tick
        if ask <= bid:
            ask = bid + tick
        return bid, ask


class MomentumTrader(TradingAgent):
    """Buys an N-tick uptrend and sells an N-tick downtrend.

    After ``lookback + 1`` mid observations, ``BUY`` if every consecutive
    change is strictly positive, ``SELL`` if every change is strictly
    negative, otherwise ``HOLD``. Missing mids (empty book) do not extend
    the window and yield ``HOLD``.
    """

    def __init__(
        self,
        agent_id: str,
        capital: float = 100_000.0,
        inventory: float = 0.0,
        *,
        lookback: int = 3,
        trade_size: float = 1.0,
    ) -> None:
        super().__init__(agent_id, capital, inventory)
        if lookback < 1:
            raise ValueError("lookback must be at least 1")
        self.lookback = lookback
        self.trade_size = float(trade_size)
        self._mids: deque[float] = deque(maxlen=lookback + 1)

    def decide(self, obs: Observation) -> Action:
        if obs.mid_price is not None:
            self._mids.append(float(obs.mid_price))
        if len(self._mids) < self.lookback + 1 or self.trade_size <= 0:
            return self._commit(Action.HOLD)

        window = list(self._mids)
        diffs = [window[i + 1] - window[i] for i in range(self.lookback)]
        if all(delta > 0 for delta in diffs):
            return self._commit(
                Action.BUY,
                [OrderIntent(Side.BUY, self.trade_size, OrderType.MARKET)],
            )
        if all(delta < 0 for delta in diffs):
            return self._commit(
                Action.SELL,
                [OrderIntent(Side.SELL, self.trade_size, OrderType.MARKET)],
            )
        return self._commit(Action.HOLD)


class LiquidityTrader(TradingAgent):
    """Executes a target quantity on a TWAP-like schedule.

    Remaining size is split evenly over leftover horizon ticks. The slice
    is sent as a market ``BUY`` or ``SELL`` only when a spread exists and
    is at most ``max_spread`` — otherwise ``HOLD`` and wait for cheaper
    liquidity. Empty books therefore do not trade.
    """

    def __init__(
        self,
        agent_id: str,
        capital: float = 100_000.0,
        inventory: float = 0.0,
        *,
        target_quantity: float = 10.0,
        horizon: int = 10,
        side: Side = Side.BUY,
        max_spread: float = 1.0,
    ) -> None:
        super().__init__(agent_id, capital, inventory)
        if horizon < 1:
            raise ValueError("horizon must be at least 1")
        self.target_quantity = float(target_quantity)
        self.horizon = horizon
        self.side = Side(side)
        self.max_spread = float(max_spread)
        self.executed = 0.0
        self._ticks_seen = 0

    def decide(self, obs: Observation) -> Action:
        self._ticks_seen += 1
        remaining = self.target_quantity - self.executed
        if remaining <= 0 or self._ticks_seen > self.horizon:
            return self._commit(Action.HOLD)
        if obs.spread is None or obs.spread > self.max_spread:
            return self._commit(Action.HOLD)

        ticks_left = max(1, self.horizon - self._ticks_seen + 1)
        slice_qty = remaining / ticks_left
        if slice_qty <= 0:
            return self._commit(Action.HOLD)

        action = Action.BUY if self.side is Side.BUY else Action.SELL
        self.executed += slice_qty
        return self._commit(
            action,
            [OrderIntent(self.side, slice_qty, OrderType.MARKET)],
        )


class NoiseTrader(TradingAgent):
    """Exogenous flow: random buy, sell, or hold with random size.

    Each tick draws uniformly (unless ``weights`` is set) among
    ``BUY`` / ``SELL`` / ``HOLD``. Size is uniform in
    ``[min_size, max_size]``. Empty books and zero inventory are ignored —
    the draw still happens so this agent can inject noise on any tick.
    """

    def __init__(
        self,
        agent_id: str,
        capital: float = 100_000.0,
        inventory: float = 0.0,
        *,
        seed: int | None = None,
        min_size: float = 1.0,
        max_size: float = 5.0,
        weights: tuple[float, float, float] | None = None,
    ) -> None:
        super().__init__(agent_id, capital, inventory)
        if min_size <= 0 or max_size < min_size:
            raise ValueError("need 0 < min_size <= max_size")
        self.min_size = float(min_size)
        self.max_size = float(max_size)
        self._rng = random.Random(seed)
        self._weights = weights or (1.0, 1.0, 1.0)

    def decide(self, obs: Observation) -> Action:
        del obs  # Heuristic is independent of market state.
        action = self._rng.choices(
            (Action.BUY, Action.SELL, Action.HOLD),
            weights=self._weights,
            k=1,
        )[0]
        if action is Action.HOLD:
            return self._commit(Action.HOLD)
        quantity = self._rng.uniform(self.min_size, self.max_size)
        side = Side.BUY if action is Action.BUY else Side.SELL
        return self._commit(
            action,
            [OrderIntent(side, quantity, OrderType.MARKET)],
        )


class InstitutionalTrader(TradingAgent):
    """Large, infrequent parent orders, optionally sliced into children.

    Most ticks are ``HOLD``. Every ``period`` ticks a parent of
    ``parent_quantity`` starts. If ``n_children == 1`` it is one market
    order; otherwise equal child slices are released on consecutive ticks
    as ``LIMIT_ORDER`` at a passive offset from mid (buy below, sell above)
    to reduce impact. Missing mid while a child is due yields ``HOLD``
    and retries next tick.
    """

    def __init__(
        self,
        agent_id: str,
        capital: float = 100_000.0,
        inventory: float = 0.0,
        *,
        period: int = 10,
        parent_quantity: float = 50.0,
        n_children: int = 5,
        side: Side = Side.BUY,
        child_offset: float = 0.05,
    ) -> None:
        super().__init__(agent_id, capital, inventory)
        if period < 1:
            raise ValueError("period must be at least 1")
        if n_children < 1:
            raise ValueError("n_children must be at least 1")
        self.period = period
        self.parent_quantity = float(parent_quantity)
        self.n_children = n_children
        self.side = Side(side)
        self.child_offset = float(child_offset)
        self._ticks = 0
        self._child_queue: list[float] = []

    def decide(self, obs: Observation) -> Action:
        self._ticks += 1
        if self._child_queue:
            return self._release_child(obs, self._child_queue.pop(0))
        if self._ticks % self.period != 0 or self.parent_quantity <= 0:
            return self._commit(Action.HOLD)

        if self.n_children == 1:
            action = Action.BUY if self.side is Side.BUY else Action.SELL
            return self._commit(
                action,
                [OrderIntent(self.side, self.parent_quantity, OrderType.MARKET)],
            )

        child_qty = self.parent_quantity / self.n_children
        self._child_queue = [child_qty] * (self.n_children - 1)
        return self._release_child(obs, child_qty)

    def _release_child(self, obs: Observation, quantity: float) -> Action:
        if obs.mid_price is None or quantity <= 0:
            self._child_queue.insert(0, quantity)
            return self._commit(Action.HOLD)
        if self.side is Side.BUY:
            price = max(obs.mid_price - self.child_offset, 1e-6)
        else:
            price = obs.mid_price + self.child_offset
        return self._commit(
            Action.LIMIT_ORDER,
            [OrderIntent(self.side, quantity, OrderType.LIMIT, round(price, 10))],
        )
