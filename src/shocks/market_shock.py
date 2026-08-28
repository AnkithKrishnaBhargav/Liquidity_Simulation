"""Named market shocks that eat liquidity or freeze market-maker quotes."""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from typing import Any

from src.agents import MarketMaker
from src.market import Order, OrderType, Side

logger = logging.getLogger(__name__)

SHOCK_TYPES = (
    "sell_shock",
    "liquidity_freeze",
    "volatility_spike",
    "market_panic",
)

_AGENT_KIND_PREFIXES = (
    "market_maker",
    "momentum",
    "liquidity",
    "noise",
    "institutional",
)

_VOL_BOOST_PER_INTENSITY = 0.02


class MarketShock:
    """Inject a named shock into a live ``MarketEnvironment``.

    ``shock_intensity`` scales order size / burst count (typically 0–1).
    ``freeze_ticks`` is K for ``liquidity_freeze`` and the sell-pressure
    duration for ``sell_shock``. Bind agents with ``bind_agents`` so
    freeze/panic can target the live population.
    """

    def __init__(
        self,
        shock_intensity: float = 1.0,
        freeze_ticks: int = 10,
    ) -> None:
        if shock_intensity < 0:
            raise ValueError("shock_intensity cannot be negative")
        if freeze_ticks < 1:
            raise ValueError("freeze_ticks must be at least 1")
        self.shock_intensity = float(shock_intensity)
        self.freeze_ticks = int(freeze_ticks)
        self.agents: list[Any] = []
        self.active_type: str | None = None
        self.last_order_count = 0
        self.last_submitted_volume = 0.0
        self.last_filled_volume = 0.0
        self.inject_count = 0
        self._seq = 0
        self._last_market: Any | None = None

    def bind_agents(self, agents: Sequence[Any] | None) -> None:
        """Remember the live agent list for freeze and panic targeting."""
        self.agents = list(agents or [])

    def inject_shock(self, market_env: Any, type: str) -> None:  # noqa: A002
        """Dispatch to a shock strategy and apply it to ``market_env``."""
        name = str(type)
        strategy = SHOCK_STRATEGIES.get(name)
        if strategy is None:
            allowed = ", ".join(SHOCK_TYPES)
            raise ValueError(f"unknown shock type {name!r}; allowed: {allowed}")
        self._last_market = market_env
        self.active_type = name
        self.last_order_count = 0
        self.last_submitted_volume = 0.0
        self.last_filled_volume = 0.0
        self.inject_count += 1
        strategy(self, market_env)
        clock = int(getattr(market_env, "time_step", 0) or 0)
        logger.info(
            "inject_shock type=%s time_step=%s orders=%s submitted_qty=%.4f filled_qty=%.4f intensity=%.4f",
            name,
            clock,
            self.last_order_count,
            self.last_submitted_volume,
            self.last_filled_volume,
            self.shock_intensity,
        )
        if name == "sell_shock":
            assert self.last_submitted_volume > 0, (
                "sell_shock submitted zero volume "
                f"(orders={self.last_order_count}, intensity={self.shock_intensity})"
            )

    def amplify_volatility(self, market_env: Any | None = None) -> None:
        """Raise displayed volatility by an intensity-scaled boost.

        The boost is stored on ``market_env.volatility_boost`` so the
        controller can keep it after the next analyzer overwrite.
        """
        env = market_env if market_env is not None else self._last_market
        if env is None:
            return
        extra = _VOL_BOOST_PER_INTENSITY * self.shock_intensity
        env.volatility_boost = float(getattr(env, "volatility_boost", 0.0) or 0.0) + extra
        env.volatility = float(getattr(env, "volatility", 0.0) or 0.0) + extra

    def decay_sell_pressure(self, market_env: Any) -> None:
        """Walk the bid/ask wings in after dumps stop; do not snap the book.

        Inside quotes (MM/institutional) would otherwise become the BBO at a
        0.2 spread on the first recovery tick. Cancel those and rest the
        decaying wings so spread and liquidity improve over several ticks.
        """
        pin = getattr(market_env, "sell_shock_pin_price", None)
        ask_px = getattr(market_env, "sell_shock_ask_price", None)
        if pin is None or ask_px is None:
            return
        pin = float(pin)
        ask_px = float(ask_px)
        mid = (pin + ask_px) / 2.0
        new_pin = pin + 0.3 * (mid - pin)
        new_ask = ask_px + 0.3 * (mid - ask_px)
        if new_ask - new_pin <= 0.4:
            market_env.sell_shock_pin_price = None
            market_env.sell_shock_ask_price = None
            market_env.sell_shock_spread_mult = 1.0
            self._cancel_shock_resting(market_env)
            return
        market_env.sell_shock_pin_price = new_pin
        market_env.sell_shock_ask_price = new_ask
        self._cancel_inside_quotes(market_env, new_pin, new_ask)
        self._cancel_shock_resting(market_env)
        qty = 12.0
        self._submit_limit(
            market_env, Side.BUY, new_pin, qty, "shock:sell_shock"
        )
        self._submit_limit(
            market_env, Side.SELL, new_ask, qty, "shock:sell_shock"
        )
        market_env.sell_shock_spread_mult = max(1.0, (new_ask - new_pin) / 0.2)

    def _cancel_inside_quotes(
        self, market_env: Any, lower: float, upper: float
    ) -> None:
        book = getattr(market_env, "book", None)
        if book is None:
            return
        for order in list(book):
            price = getattr(order, "price", None)
            if price is None:
                continue
            if lower + 1e-9 < float(price) < upper - 1e-9:
                book.cancel_order(order.id)
        recompute = getattr(market_env, "_recompute_state", None)
        if callable(recompute):
            recompute()

    def _cancel_shock_resting(self, market_env: Any) -> None:
        book = getattr(market_env, "book", None)
        if book is None:
            return
        ids = [
            order.id
            for order in list(book)
            if str(getattr(order, "agent_id", "")) == "shock:sell_shock"
        ]
        for order_id in ids:
            book.cancel_order(order_id)
        recompute = getattr(market_env, "_recompute_state", None)
        if callable(recompute):
            recompute()

    def _submit_market(
        self,
        market_env: Any,
        side: Side,
        quantity: float,
        agent_id: str,
    ) -> None:
        qty = float(quantity)
        if qty <= 0 or not hasattr(market_env, "process_order"):
            return
        self._seq += 1
        order = Order(
            id=f"shock-{self.active_type or 'unknown'}-{self._seq}",
            agent_id=agent_id,
            side=side,
            price=None,
            quantity=qty,
            timestamp=float(getattr(market_env, "time_step", 0) or 0),
            type=OrderType.MARKET,
        )
        self.last_order_count += 1
        self.last_submitted_volume += qty
        trades = market_env.process_order(order)
        self.last_filled_volume += sum(getattr(trade, "qty", 0.0) for trade in trades)

    def _submit_limit(
        self,
        market_env: Any,
        side: Side,
        price: float,
        quantity: float,
        agent_id: str,
    ) -> None:
        qty = float(quantity)
        px = float(price)
        if qty <= 0 or px <= 0 or not hasattr(market_env, "process_order"):
            return
        self._seq += 1
        order = Order(
            id=f"shock-{self.active_type or 'unknown'}-{self._seq}",
            agent_id=agent_id,
            side=side,
            price=px,
            quantity=qty,
            timestamp=float(getattr(market_env, "time_step", 0) or 0),
            type=OrderType.LIMIT,
        )
        self.last_order_count += 1
        self.last_submitted_volume += qty
        trades = market_env.process_order(order)
        self.last_filled_volume += sum(getattr(trade, "qty", 0.0) for trade in trades)

    def _cancel_market_maker_quotes(self, market_env: Any) -> None:
        for agent in self.agents:
            if isinstance(agent, MarketMaker):
                agent.cancel_order(market_env)

        book = getattr(market_env, "book", None)
        if book is None:
            return
        mm_ids = [
            order.id
            for order in list(book)
            if str(getattr(order, "agent_id", "")).startswith("market_maker")
        ]
        for order_id in mm_ids:
            book.cancel_order(order_id)
        recompute = getattr(market_env, "_recompute_state", None)
        if callable(recompute):
            recompute()


def sell_shock(shock: MarketShock, market_env: Any) -> None:
    """Hold a fixed 5–10% bid hole for ``freeze_ticks``, then let MMs refill.

    Pin price is set once from the pre-shock mid. Re-pinning off the current
    mid each tick compounds into a 20%+ slide. MM quotes are pulled from the
    snapshot during the dump window so they cannot collapse the hole in one
    tick; after dumps stop, ``sell_shock_spread_mult`` is sized to the open
    spread and decayed — not snapped to 1.0 — so makers walk in.
    """
    intensity = max(shock.shock_intensity, 0.0)
    visible = _side_volume(market_env, Side.BUY)
    population_floor = 100.0 * max(intensity, 0.25)
    target = max(visible * 1.05, population_floor)
    n_orders = max(4, int(round(8 * max(intensity, 0.25))))
    piece = target / n_orders
    pre_mid = getattr(market_env, "mid_price", None)
    remaining = int(getattr(market_env, "sell_shock_remaining", 0) or 0)
    pin = getattr(market_env, "sell_shock_pin_price", None)
    ask_px = getattr(market_env, "sell_shock_ask_price", None)
    if remaining <= 0:
        remaining = max(1, int(shock.freeze_ticks))
        if pre_mid is not None and pre_mid > 0:
            drop_frac = min(0.12, max(0.10, 0.055 * intensity))
            pin = max(float(pre_mid) * (1.0 - drop_frac), 1e-6)
            ask_px = max(float(pre_mid) * 1.002, pin + 1e-6)
            market_env.sell_shock_pin_price = pin
            market_env.sell_shock_ask_price = ask_px
        market_env.sell_shock_spread_mult = 1.0 + intensity
    logger.info(
        "sell_shock sizing visible_bids=%.4f target=%.4f n_orders=%s piece=%.4f "
        "intensity=%.4f mid=%s pin=%s remaining=%s",
        visible,
        target,
        n_orders,
        piece,
        intensity,
        pre_mid,
        pin,
        remaining,
    )
    for _ in range(n_orders):
        shock._submit_market(market_env, Side.SELL, piece, "shock:sell_shock")

    shock._cancel_market_maker_quotes(market_env)
    shock._cancel_shock_resting(market_env)
    wing_qty = max(8.0, 12.0 * max(intensity, 0.25))
    if pin is not None and float(pin) > 0:
        shock._submit_limit(
            market_env, Side.BUY, float(pin), wing_qty, "shock:sell_shock"
        )
    if ask_px is not None and float(ask_px) > 0:
        shock._submit_limit(
            market_env, Side.SELL, float(ask_px), wing_qty, "shock:sell_shock"
        )

    remaining -= 1
    market_env.sell_shock_remaining = remaining
    if remaining <= 0:
        hole = getattr(market_env, "spread", None)
        if hole is None or hole <= 0:
            hole = 0.2 * (1.0 + intensity)
        market_env.sell_shock_spread_mult = max(1.0, float(hole) / 0.2)


def liquidity_freeze(shock: MarketShock, market_env: Any) -> None:
    """Pull market-maker quotes and keep them dark for K ticks."""
    market_env.liquidity_freeze_remaining = max(1, int(shock.freeze_ticks))
    shock._cancel_market_maker_quotes(market_env)


def volatility_spike(shock: MarketShock, market_env: Any) -> None:
    """Noise-trader burst: alternating market buys and sells, then boost vol."""
    intensity = max(shock.shock_intensity, 0.0)
    burst = max(4, int(round(8 * max(intensity, 0.25))))
    sell_total = _take_volume(market_env, Side.BUY, fraction=_aggressive_fraction(shock) * 0.55)
    buy_total = _take_volume(market_env, Side.SELL, fraction=_aggressive_fraction(shock) * 0.55)
    n_sell = (burst + 1) // 2
    n_buy = burst // 2
    for i in range(burst):
        if i % 2 == 0:
            shock._submit_market(
                market_env, Side.SELL, sell_total / max(n_sell, 1), "shock:noise"
            )
        else:
            shock._submit_market(
                market_env, Side.BUY, buy_total / max(n_buy, 1), "shock:noise"
            )
    shock.amplify_volatility(market_env)


def market_panic(shock: MarketShock, market_env: Any) -> None:
    """Broad simultaneous selling attributed to every agent type."""
    target = _take_volume(market_env, Side.BUY, fraction=_aggressive_fraction(shock))
    groups = _panic_groups(shock.agents)
    per_group = target / max(len(groups), 1)
    for prefix, members in groups.items():
        if members:
            piece = per_group / max(len(members), 1)
            for agent in members:
                agent_id = getattr(agent, "agent_id", prefix)
                shock._submit_market(market_env, Side.SELL, piece, str(agent_id))
        else:
            shock._submit_market(market_env, Side.SELL, per_group, f"{prefix}-panic")
    shock.amplify_volatility(market_env)


def _aggressive_fraction(shock: MarketShock) -> float:
    return min(0.95, 0.55 + 0.4 * min(shock.shock_intensity, 1.0))


def _side_volume(market_env: Any, side: Side) -> float:
    book = getattr(market_env, "book", None)
    if book is not None and hasattr(book, "levels"):
        return float(sum(qty for _, qty in book.levels(side)))
    depth = getattr(market_env, "market_depth", None) or {}
    key = "bids" if side is Side.BUY else "asks"
    return float(sum(qty for _, qty in depth.get(key, []) or []))


def _take_volume(market_env: Any, side: Side, fraction: float) -> float:
    visible = _side_volume(market_env, side)
    scaled = visible * max(fraction, 0.0)
    return max(scaled, 8.0)


def _panic_groups(agents: Sequence[Any]) -> dict[str, list[Any]]:
    if not agents:
        return {prefix: [] for prefix in _AGENT_KIND_PREFIXES}
    groups: dict[str, list[Any]] = {prefix: [] for prefix in _AGENT_KIND_PREFIXES}
    extras: dict[str, list[Any]] = {}
    for agent in agents:
        agent_id = str(getattr(agent, "agent_id", ""))
        prefix = agent_id.rsplit("-", 1)[0] if "-" in agent_id else agent_id
        if prefix in groups:
            groups[prefix].append(agent)
        else:
            extras.setdefault(prefix or "other", []).append(agent)
    populated = {key: value for key, value in groups.items() if value}
    populated.update(extras)
    return populated or {prefix: [] for prefix in _AGENT_KIND_PREFIXES}


SHOCK_STRATEGIES: dict[str, Callable[[MarketShock, Any], None]] = {
    "sell_shock": sell_shock,
    "liquidity_freeze": liquidity_freeze,
    "volatility_spike": volatility_spike,
    "market_panic": market_panic,
}
