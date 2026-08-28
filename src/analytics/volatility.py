"""Rolling-return volatility and a simple price-trend classifier."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

DEFAULT_WINDOW = 20
_FLAT_RETURN = 1e-9


class VolatilityAnalyzer:
    """Std of simple returns over a rolling window, plus trend direction."""

    def __init__(self, window: int = DEFAULT_WINDOW) -> None:
        if window < 2:
            raise ValueError("window must be at least 2")
        self.window = int(window)
        self.last_volatility = 0.0
        self.last_trend: dict[str, Any] = {
            "direction": "flat",
            "slope": 0.0,
            "total_return": 0.0,
        }

    def calculate_volatility(
        self,
        price_history: Sequence[float],
        window: int | None = None,
    ) -> float:
        """Population std of simple returns over the last ``window`` prices."""
        length = self.window if window is None else int(window)
        if length < 2:
            raise ValueError("window must be at least 2")

        series = [float(price) for price in price_history[-length:]]
        if len(series) < 2:
            self.last_volatility = 0.0
            return 0.0

        prices = np.asarray(series, dtype=float)
        previous = prices[:-1]
        with np.errstate(divide="ignore", invalid="ignore"):
            returns = np.diff(prices) / previous
        returns = returns[np.isfinite(returns)]
        if returns.size == 0:
            self.last_volatility = 0.0
            return 0.0

        volatility = float(np.std(returns, ddof=0))
        self.last_volatility = volatility
        return volatility

    def analyze_trend(
        self,
        price_history: Sequence[float],
        window: int | None = None,
    ) -> dict[str, Any]:
        """Classify recent prices as ``up``, ``down``, or ``flat``.

        Slope is the OLS fit of price on tick index over the window.
        ``total_return`` is ``(last - first) / first``.
        """
        length = self.window if window is None else int(window)
        series = [float(price) for price in price_history[-length:]]
        if len(series) < 2 or series[0] == 0.0:
            trend = {"direction": "flat", "slope": 0.0, "total_return": 0.0}
            self.last_trend = trend
            return trend

        prices = np.asarray(series, dtype=float)
        ticks = np.arange(len(prices), dtype=float)
        slope = float(np.polyfit(ticks, prices, 1)[0])
        total_return = float((prices[-1] - prices[0]) / prices[0])
        if total_return > _FLAT_RETURN:
            direction = "up"
        elif total_return < -_FLAT_RETURN:
            direction = "down"
        else:
            direction = "flat"
        trend = {
            "direction": direction,
            "slope": slope,
            "total_return": total_return,
        }
        self.last_trend = trend
        return trend
