"""Weighted and low-lag moving averages: WMA, HMA, DEMA, TEMA, ZLEMA, VWMA.

All functions are causal and return NaN (never raise) while the warm-up is
incomplete, including when the series is shorter than the required lookback.
Only invalid parameters raise ``ValueError``.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from core.rolling import rolling_sum
from core.smoothing import ema_values
from core.validation import validate_period
from trend._common import (
    FloatArray,
    as_array,
    check_aligned,
    make_series,
    wma_values,
)


def wma(close: pd.Series, period: int = 20) -> pd.Series:
    """Linearly weighted moving average.

    Parameters
    ----------
    close : pd.Series
        Price series.
    period : int, default 20
        Window length.

    Returns
    -------
    pd.Series
        ``WMA_t = sum_{k=1..n} k * x_{t-n+k} / (n (n + 1) / 2)`` — the newest
        bar has weight ``n``, the oldest weight 1. First ``period - 1`` values
        are NaN.

    Raises
    ------
    ValueError
        If ``period`` is not a positive integer.
    """
    validate_period(period)
    values = as_array(close, "close")
    return make_series(wma_values(values, period), close.index)


def hma(close: pd.Series, period: int = 20) -> pd.Series:
    """Hull moving average.

    Parameters
    ----------
    close : pd.Series
        Price series.
    period : int, default 20
        Hull length ``n``.

    Returns
    -------
    pd.Series
        ``HMA = WMA(2 * WMA(x, n // 2) - WMA(x, n), round(sqrt(n)))`` (the
        TradingView ``ta.hma`` definition; half length is floored, minimum 1).
        Warm-up: ``n - 1 + round(sqrt(n)) - 1`` NaN bars.

    Raises
    ------
    ValueError
        If ``period`` is not a positive integer.
    """
    validate_period(period)
    values = as_array(close, "close")
    half = max(1, period // 2)
    root = max(1, int(math.floor(math.sqrt(period) + 0.5)))
    raw = 2.0 * wma_values(values, half) - wma_values(values, period)
    return make_series(wma_values(raw, root), close.index)


def dema(close: pd.Series, period: int = 20) -> pd.Series:
    """Double exponential moving average (Mulloy).

    Parameters
    ----------
    close : pd.Series
        Price series.
    period : int, default 20
        EMA span.

    Returns
    -------
    pd.Series
        ``DEMA = 2 * EMA1 - EMA2`` where ``EMA2 = EMA(EMA1)``. Each EMA is
        seeded with an SMA (TA-Lib convention). Warm-up: ``2 * (period - 1)``
        NaN bars.

    Raises
    ------
    ValueError
        If ``period`` is not a positive integer.
    """
    validate_period(period)
    e1 = ema_values(as_array(close, "close"), period)
    e2 = ema_values(e1, period)
    return make_series(2.0 * e1 - e2, close.index)


def tema(close: pd.Series, period: int = 20) -> pd.Series:
    """Triple exponential moving average (Mulloy).

    Parameters
    ----------
    close : pd.Series
        Price series.
    period : int, default 20
        EMA span.

    Returns
    -------
    pd.Series
        ``TEMA = 3 * EMA1 - 3 * EMA2 + EMA3`` with ``EMA2 = EMA(EMA1)`` and
        ``EMA3 = EMA(EMA2)``, SMA-seeded. Warm-up: ``3 * (period - 1)`` NaN
        bars.

    Raises
    ------
    ValueError
        If ``period`` is not a positive integer.
    """
    validate_period(period)
    e1 = ema_values(as_array(close, "close"), period)
    e2 = ema_values(e1, period)
    e3 = ema_values(e2, period)
    return make_series(3.0 * e1 - 3.0 * e2 + e3, close.index)


def zlema(close: pd.Series, period: int = 20) -> pd.Series:
    """Zero-lag exponential moving average (Ehlers / Way).

    Parameters
    ----------
    close : pd.Series
        Price series.
    period : int, default 20
        EMA span.

    Returns
    -------
    pd.Series
        ``ZLEMA = EMA(2 * x_t - x_{t - lag}, period)`` with
        ``lag = (period - 1) // 2``, SMA-seeded. Warm-up:
        ``lag + period - 1`` NaN bars.

    Raises
    ------
    ValueError
        If ``period`` is not a positive integer.
    """
    validate_period(period)
    values = as_array(close, "close")
    lag = (period - 1) // 2
    lagged = np.full_like(values, np.nan)
    if lag == 0:
        lagged = values.copy()
    elif len(values) > lag:
        lagged[lag:] = values[:-lag]
    detrended: FloatArray = 2.0 * values - lagged
    return make_series(ema_values(detrended, period), close.index)


def vwma(close: pd.Series, volume: pd.Series, period: int = 20) -> pd.Series:
    """Volume-weighted moving average.

    Parameters
    ----------
    close, volume : pd.Series
        Price and volume, same index.
    period : int, default 20
        Window length.

    Returns
    -------
    pd.Series
        ``VWMA_t = sum(c_i * v_i) / sum(v_i)`` over the last ``period`` bars.
        NaN where the window volume sums to zero (flat metals session, halted
        feed) and for the first ``period - 1`` bars.

    Raises
    ------
    ValueError
        If ``period`` is not a positive integer or the indexes differ.
    """
    validate_period(period)
    check_aligned(close=close, volume=volume)
    c = as_array(close, "close")
    v = as_array(volume, "volume")
    num = rolling_sum(c * v, period)
    den = rolling_sum(v, period)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(den > 0.0, num / den, np.nan)
    return make_series(out, close.index)
