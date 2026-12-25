"""Chandelier exit (ATR trailing stop).

long:  stop_t = max(high, period) - atr_mult * ATR(period)
short: stop_t = min(low,  period) + atr_mult * ATR(period)

This is the raw indicator series; the ratchet ("stop never moves against
the position") is position state and belongs to the caller
(a trade manager), not here; the strategy simulation does not trail stops.
"""
from __future__ import annotations

import pandas as pd

from core.validation import validate_period
from volatility.atr import atr


def chandelier_stop(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    period: int = 22,
    atr_mult: float = 3.0,
    side: str = "long",
) -> pd.Series:
    """Compute the chandelier trailing-stop level.

    Parameters
    ----------
    high, low, close : pd.Series
        OHLC price series.
    period : int, default 22
        Rolling extreme and ATR lookback.
    atr_mult : float, default 3.0
        ATR multiplier.
    side : {"long", "short"}, default "long"
        Position side the stop protects.

    Returns
    -------
    pd.Series
        Stop levels. First ``period`` values are NaN (Wilder ATR warm-up).
    """
    validate_period(period)
    if side not in ("long", "short"):
        raise ValueError(f"side must be 'long' or 'short', got {side!r}")

    band = atr_mult * atr(high, low, close, period)
    if side == "long":
        return high.rolling(period).max() - band
    return low.rolling(period).min() + band
