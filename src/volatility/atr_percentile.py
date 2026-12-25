"""Rolling percentile of the ATR (compressed vs. expanded volatility).

pct_t = percentile rank of ATR_t inside {ATR_{t-lookback+1}, ..., ATR_t}

0 = the lowest ATR of the window (compressed), 100 = the highest (expanded),
50 = exactly in the middle (a constant ATR gives 50). See
:func:`core.rolling.rolling_percent_rank` for the exact
tie handling.
"""
from __future__ import annotations

import pandas as pd

from core.rolling import rolling_percent_rank
from core.validation import validate_period
from volatility._common import check_window, ohlc
from volatility.atr import atr


def atr_percentile(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    period: int = 14,
    lookback: int = 200,
    min_periods: int | None = None,
) -> pd.Series:
    """Rolling percentile (0..100) of the current ATR within its lookback window.

    Parameters
    ----------
    high, low, close : pd.Series
        OHLC price series aligned on the same index.
    period : int, default 14
        Wilder ATR period.
    lookback : int, default 200
        Window (in bars, current bar included) the ATR is ranked against.
    min_periods : int, optional
        Minimum number of valid ATR values in the window to publish a value.
        Defaults to ``lookback`` (no percentile from a partial window).

    Returns
    -------
    pd.Series
        Percentile rank as float64 in [0, 100]. NaN during warm-up: the first
        ``period + min_periods - 1`` bars (``period + lookback - 1`` by default).

    Raises
    ------
    ValueError
        If ``period`` is invalid, ``lookback < 2`` or ``min_periods`` is not in
        ``[2, lookback]``.

    Notes
    -----
    Causal: the window only contains bars ``<= t``. A flat ATR (e.g. a market
    closed with all-equal bars) ranks 50 (neutral), never inf/NaN-by-division.
    """
    validate_period(period)
    check_window(lookback, "lookback")
    if min_periods is not None and (
        not isinstance(min_periods, int) or min_periods < 2 or min_periods > lookback
    ):
        raise ValueError(f"min_periods must be an integer in [2, {lookback}], got {min_periods}")
    h, lo, c = ohlc(high, low, close)
    a = atr(h, lo, c, period)
    rank = rolling_percent_rank(a.to_numpy(dtype="float64"), lookback, min_periods)
    return pd.Series(rank, index=a.index, dtype="float64")
