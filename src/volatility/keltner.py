"""Keltner Channels.

Middle = EMA(close, period). Upper/Lower = Middle +/- atr_mult * ATR(period).
Squeeze detection (S4): Bollinger Bands entirely inside Keltner Channels.

Uses Wilder ATR (see :mod:`volatility.atr`), so the first
``period`` values are NaN.
"""
from __future__ import annotations

import pandas as pd

from core.types import KeltnerResult
from core.validation import validate_period
from trend.ema import ema
from volatility.atr import atr


def keltner(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    period: int = 20,
    atr_mult: float = 1.5,
) -> KeltnerResult:
    """Compute Keltner Channels.

    Parameters
    ----------
    high, low, close : pd.Series
        OHLC price series.
    period : int, default 20
        EMA and ATR lookback.
    atr_mult : float, default 1.5
        ATR multiplier for the bands.

    Returns
    -------
    KeltnerResult
        Named result with .upper, .middle, .lower.
    """
    validate_period(period)
    middle = ema(close, period)
    band = atr_mult * atr(high, low, close, period)
    return KeltnerResult(upper=middle + band, middle=middle, lower=middle - band)
