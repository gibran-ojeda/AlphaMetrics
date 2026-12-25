"""Stochastic Oscillator (%K, %D).

Fast %K = (Close - Lowest_Low_N) / (Highest_High_N - Lowest_Low_N) * 100
Slow %K = SMA(Fast %K, 3)
Slow %D = SMA(Slow %K, 3)
Output range: 0-100. Overbought >= 80, oversold <= 20.

Edge case: when the window range is 0 (High_N == Low_N, flat market) Fast %K
is NaN, like ``williams_r``, ``stoch_rsi`` and ``cci`` in this library. TA-Lib
returns 0 there, which reads as "oversold" and fires false signals on flat
stretches (metals at the weekend, illiquid hours). The NaN propagates to the
smoothed %K / %D through their full windows.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from core.types import StochasticResult
from core.validation import validate_series, validate_period


def _fast_k(close: pd.Series, lowest: pd.Series, hl_range: pd.Series) -> pd.Series:
    """Fast %K; NaN where the window range is 0 (flat) or not yet defined."""
    rng = hl_range.to_numpy(dtype=np.float64)
    num = (close - lowest).to_numpy(dtype=np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        k = np.where(rng > 0, num / np.where(rng > 0, rng, 1.0) * 100.0, np.nan)
    return pd.Series(k, index=close.index, dtype=np.float64)


def stochastic(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    fastk_period: int = 14,
    slowk_period: int = 3,
    slowd_period: int = 3,
) -> StochasticResult:
    """Compute Slow Stochastic Oscillator.

    Parameters
    ----------
    high, low, close : pd.Series
        OHLC price series.
    fastk_period : int, default 14
        Fast %K lookback.
    slowk_period : int, default 3
        Slow %K smoothing (SMA of Fast %K).
    slowd_period : int, default 3
        Slow %D smoothing (SMA of Slow %K).

    Returns
    -------
    StochasticResult
        Named result with .k (Slow %K) and .d (Slow %D), in [0, 100]; NaN
        while any Fast %K of the smoothing window comes from a flat window.
    """
    validate_period(fastk_period, "fastk_period")
    validate_period(slowk_period, "slowk_period")
    validate_period(slowd_period, "slowd_period")
    high = validate_series(high, "high", min_length=0)
    low = validate_series(low, "low", min_length=0)
    close = validate_series(close, "close", min_length=0)

    lowest = low.rolling(fastk_period).min()
    highest = high.rolling(fastk_period).max()
    hl_range = highest - lowest

    fast_k = _fast_k(close, lowest, hl_range)

    slow_k = fast_k.rolling(slowk_period).mean()
    slow_d = slow_k.rolling(slowd_period).mean()

    return StochasticResult(k=slow_k, d=slow_d)


def stochastic_fast(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    fastk_period: int = 14,
    fastd_period: int = 3,
) -> StochasticResult:
    """Compute Fast Stochastic Oscillator.

    Parameters
    ----------
    high, low, close : pd.Series
        OHLC price series.
    fastk_period : int, default 14
        Fast %K lookback.
    fastd_period : int, default 3
        Fast %D smoothing (SMA of Fast %K).

    Returns
    -------
    StochasticResult
        Named result with .k (Fast %K) and .d (Fast %D), in [0, 100]; %K is
        NaN on flat windows (range 0).
    """
    validate_period(fastk_period, "fastk_period")
    validate_period(fastd_period, "fastd_period")
    high = validate_series(high, "high", min_length=0)
    low = validate_series(low, "low", min_length=0)
    close = validate_series(close, "close", min_length=0)

    lowest = low.rolling(fastk_period).min()
    highest = high.rolling(fastk_period).max()
    hl_range = highest - lowest

    fast_k = _fast_k(close, lowest, hl_range)
    fast_d = fast_k.rolling(fastd_period).mean()

    return StochasticResult(k=fast_k, d=fast_d)
