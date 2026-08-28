"""Detect a flash crash from a mid-price drop plus a liquidity collapse."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Mapping, Sequence

logger = logging.getLogger(__name__)

DEFAULT_PRICE_DROP_PCT = 0.05
DEFAULT_LOOKBACK_TICKS = 10
DEFAULT_LIQUIDITY_THRESHOLD = 1.0


class FlashCrashDetector:
    """Flag a crash when price drops ``> X%`` within ``N`` ticks and liquidity is thin.

    Defaults: 5% drop within 10 ticks, liquidity index below ``1.0``.
    ``send_alert`` records a structured event (log + in-memory list); it does
    not page or email anyone.
    """

    def __init__(
        self,
        *,
        price_drop_pct: float = DEFAULT_PRICE_DROP_PCT,
        lookback_ticks: int = DEFAULT_LOOKBACK_TICKS,
        liquidity_threshold: float = DEFAULT_LIQUIDITY_THRESHOLD,
    ) -> None:
        if price_drop_pct <= 0:
            raise ValueError("price_drop_pct must be positive")
        if lookback_ticks < 2:
            raise ValueError("lookback_ticks must be at least 2")
        self.price_drop_pct = float(price_drop_pct)
        self.lookback_ticks = int(lookback_ticks)
        self.liquidity_threshold = float(liquidity_threshold)
        self.alerts: list[dict[str, Any]] = []
        self.last_alert: dict[str, Any] | None = None
        self._in_crash = False

    def reset(self) -> None:
        """Clear alerts and re-arm rising-edge detection."""
        self.alerts.clear()
        self.last_alert = None
        self._in_crash = False

    def detect_crash(self, market_state_history: Sequence[Any]) -> bool:
        """Return True if the lookback window shows a crash pattern.

        A crash requires both:
        - peak-to-last mid drop strictly greater than ``price_drop_pct``
        - last ``liquidity_index`` strictly below ``liquidity_threshold``
        """
        drop_pct, last_mid, last_liquidity = self._window_stats(market_state_history)
        crashed = (
            drop_pct is not None
            and last_liquidity is not None
            and drop_pct > self.price_drop_pct
            and last_liquidity < self.liquidity_threshold
        )
        if crashed and not self._in_crash:
            self.send_alert(
                {
                    "mid_price": last_mid,
                    "liquidity_index": last_liquidity,
                    "price_drop_pct": drop_pct,
                    "lookback_ticks": self.lookback_ticks,
                    "liquidity_threshold": self.liquidity_threshold,
                }
            )
        self._in_crash = crashed
        return crashed

    def send_alert(self, payload: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """Append a structured flash-crash event and log it at WARNING."""
        event: dict[str, Any] = {
            "event": "flash_crash",
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        if payload:
            event.update(dict(payload))
        self.alerts.append(event)
        self.last_alert = event
        logger.warning("flash_crash_alert %s", event)
        return event

    def _window_stats(
        self,
        history: Sequence[Any],
    ) -> tuple[float | None, float | None, float | None]:
        if not history:
            return None, None, None
        window = list(history[-self.lookback_ticks :])
        mids: list[float] = []
        for snapshot in window:
            mid = _get(snapshot, "mid_price")
            if mid is not None:
                mids.append(float(mid))
        if len(mids) < 2 or mids[-1] <= 0:
            return None, None, None
        peak = max(mids)
        if peak <= 0:
            return None, None, None
        last_mid = mids[-1]
        drop_pct = (peak - last_mid) / peak
        last_liquidity = _get(window[-1], "liquidity_index")
        if last_liquidity is not None:
            last_liquidity = float(last_liquidity)
        return drop_pct, last_mid, last_liquidity


def _get(item: Any, name: str, default: Any = None) -> Any:
    if isinstance(item, dict):
        return item.get(name, default)
    return getattr(item, name, default)
