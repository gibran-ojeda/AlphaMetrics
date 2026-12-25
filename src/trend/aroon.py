"""Aroon (Tushar Chande) trend-age indicator."""
from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from core.validation import validate_period
from trend._common import FloatArray, as_array, check_aligned, make_series
from trend.types import AroonResult

_CHUNK = 16384


def _bars_since_extreme(values: FloatArray, window: int, find_max: bool) -> FloatArray:
    """Bars elapsed since the max/min of each trailing ``window`` (0 = current bar).

    Ties resolve to the most recent bar. NaN where the window has a NaN or is
    incomplete.
    """
    n = len(values)
    out = np.full(n, np.nan, dtype=np.float64)
    m = n - window + 1
    if m <= 0:
        return out
    view = sliding_window_view(values, window)
    for start in range(0, m, _CHUNK):
        chunk = np.ascontiguousarray(view[start : start + _CHUNK, ::-1])  # col 0 = newest bar
        pos = (chunk.argmax(axis=1) if find_max else chunk.argmin(axis=1)).astype(np.float64)
        pos[np.isnan(chunk).any(axis=1)] = np.nan
        out[window - 1 + start : window - 1 + start + len(pos)] = pos
    return out


def aroon(high: pd.Series, low: pd.Series, period: int = 25) -> AroonResult:
    """Compute the Aroon indicator.

    Parameters
    ----------
    high, low : pd.Series
        High / low series on the same index.
    period : int, default 25
        Aroon lookback.

    Returns
    -------
    AroonResult
        ``.up``, ``.down`` in [0, 100] and ``.oscillator = up - down``.

    Raises
    ------
    ValueError
        On an invalid ``period`` or misaligned indexes.

    Notes
    -----
    TradingView / StockCharts definition over a window of ``period + 1`` bars
    (current bar included)::

        up   = 100 * (period - bars_since_highest_high) / period
        down = 100 * (period - bars_since_lowest_low)   / period

    ``bars_since`` is 0 when the current bar is the extreme; ties resolve to
    the most recent bar. Warm-up: first ``period`` bars are NaN. Causal.
    """
    validate_period(period)
    check_aligned(high=high, low=low)
    h = as_array(high, "high")
    lo = as_array(low, "low")
    window = period + 1
    up = 100.0 * (period - _bars_since_extreme(h, window, True)) / period
    down = 100.0 * (period - _bars_since_extreme(lo, window, False)) / period
    idx = high.index
    return AroonResult(
        up=make_series(up, idx),
        down=make_series(down, idx),
        oscillator=make_series(up - down, idx),
    )
