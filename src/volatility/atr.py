"""True Range and Average True Range (ATR).

True Range captures overnight gaps: TR = max(H-L, |H-PrevClose|, |L-PrevClose|).
ATR uses Wilder smoothing (alpha = 1/period), NOT SMA.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from core.smoothing import true_range_values, wilder_recursion
from core.validation import validate_series, validate_period


def true_range(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    """Compute True Range.

    Parameters
    ----------
    high, low, close : pd.Series
        OHLC price series.

    Returns
    -------
    pd.Series
        True Range. The first bar uses ``high - low`` (no previous close). An empty
        input yields an empty series.
    """
    high = validate_series(high, "high", min_length=0)
    low = validate_series(low, "low", min_length=0)
    close = validate_series(close, "close", min_length=0)

    if not (high.index.equals(close.index) and low.index.equals(close.index)):
        raise ValueError("high, low and close must share the same index")
    tr = true_range_values(
        high.to_numpy(dtype=np.float64),
        low.to_numpy(dtype=np.float64),
        close.to_numpy(dtype=np.float64),
    )
    return pd.Series(tr, index=close.index)


def atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    """Compute Average True Range with Wilder smoothing.

    Parameters
    ----------
    high, low, close : pd.Series
        OHLC price series.
    period : int, default 14
        ATR smoothing period.

    Returns
    -------
    pd.Series
        ATR values. First ``period`` values are NaN; a series with ``len <= period``
        yields an all-NaN series (it never raises).
    """
    validate_period(period)
    tr = true_range(high, low, close)

    atr_arr = np.full(len(close), np.nan, dtype=np.float64)
    if len(atr_arr) > period:
        atr_arr[period] = tr.iloc[1 : period + 1].mean()

        # Wilder recursion on ndarray (bit-exact with the element-wise formulation).
        wilder_recursion(tr.to_numpy(dtype=np.float64), atr_arr, period + 1, period)

    return pd.Series(atr_arr, index=close.index)
