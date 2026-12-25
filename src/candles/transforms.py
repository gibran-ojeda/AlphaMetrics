"""Candle transformations and anatomy: Heikin-Ashi, body, wicks, range."""

from __future__ import annotations

import numpy as np
import pandas as pd

from candles._common import FloatArray, arrays, safe_ratio


def heikin_ashi(
    open_: pd.Series, high: pd.Series, low: pd.Series, close: pd.Series
) -> pd.DataFrame:
    """Heikin-Ashi candles.

    Parameters
    ----------
    open_, high, low, close : pd.Series
        Aligned OHLC series.

    Returns
    -------
    pd.DataFrame
        Columns ``ha_open, ha_high, ha_low, ha_close`` (float64) on the input
        index.

    Raises
    ------
    TypeError, ValueError
        If the inputs are not aligned Series.

    Notes
    -----
    ``ha_close = (O + H + L + C) / 4``;
    ``ha_open[0] = (O[0] + C[0]) / 2`` and
    ``ha_open[t] = (ha_open[t-1] + ha_close[t-1]) / 2``;
    ``ha_high = max(H, ha_open, ha_close)``; ``ha_low = min(L, ha_open, ha_close)``.

    The recursion is causal but PATH DEPENDENT: values depend on where the
    series starts (the effect decays geometrically, ~10 bars). After a NaN bar
    the recursion restarts from ``(O + C) / 2`` of the next valid bar. Warm-up:
    none (first bar is seeded).
    """
    _, a = arrays(open=open_, high=high, low=low, close=close)
    o, h, lo, c = a["open"], a["high"], a["low"], a["close"]
    n = len(c)
    ha_close = (o + h + lo + c) / 4.0
    ha_open = np.full(n, np.nan)
    prev_open = np.nan
    prev_close = np.nan
    for i in range(n):
        if np.isnan(ha_close[i]):
            prev_open = np.nan
            prev_close = np.nan
            continue
        if np.isnan(prev_open) or np.isnan(prev_close):
            cur = (o[i] + c[i]) / 2.0
        else:
            cur = (prev_open + prev_close) / 2.0
        ha_open[i] = cur
        prev_open = cur
        prev_close = ha_close[i]
    ha_high = np.fmax(h, np.fmax(ha_open, ha_close))
    ha_low = np.fmin(lo, np.fmin(ha_open, ha_close))
    ha_high = np.where(np.isnan(ha_close), np.nan, ha_high)
    ha_low = np.where(np.isnan(ha_close), np.nan, ha_low)
    return pd.DataFrame(
        {"ha_open": ha_open, "ha_high": ha_high, "ha_low": ha_low, "ha_close": ha_close},
        index=open_.index,
    )


def body(open_: pd.Series, close: pd.Series) -> pd.Series:
    """Absolute candle body ``|close - open|`` (float64)."""
    index, a = arrays(open=open_, close=close)
    return pd.Series(np.abs(a["close"] - a["open"]), index=index, dtype="float64")


def upper_wick(open_: pd.Series, high: pd.Series, close: pd.Series) -> pd.Series:
    """Upper shadow ``high - max(open, close)`` (float64)."""
    index, a = arrays(open=open_, high=high, close=close)
    return pd.Series(a["high"] - np.fmax(a["open"], a["close"]), index=index, dtype="float64")


def lower_wick(open_: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    """Lower shadow ``min(open, close) - low`` (float64)."""
    index, a = arrays(open=open_, low=low, close=close)
    return pd.Series(np.fmin(a["open"], a["close"]) - a["low"], index=index, dtype="float64")


def candle_range(high: pd.Series, low: pd.Series) -> pd.Series:
    """Full candle range ``high - low`` (float64)."""
    index, a = arrays(high=high, low=low)
    return pd.Series(a["high"] - a["low"], index=index, dtype="float64")


def body_ratio(open_: pd.Series, high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    """Body as a fraction of the range, ``|C - O| / (H - L)``, in ``[0, 1]``.

    NaN when the range is 0 (flat bar), never inf.
    """
    index, a = arrays(open=open_, high=high, low=low, close=close)
    rng: FloatArray = a["high"] - a["low"]
    return pd.Series(safe_ratio(np.abs(a["close"] - a["open"]), rng), index=index, dtype="float64")
