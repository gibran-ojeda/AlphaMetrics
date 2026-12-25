"""Commodity Channel Index."""
from __future__ import annotations

import numpy as np
import pandas as pd

from core.rolling import FloatArray, rolling_apply, rolling_mean, safe_div
from core.validation import validate_period
from momentum._common import prepare, wrap


def _mean_abs_dev(w: FloatArray) -> FloatArray:
    """Mean absolute deviation around each window's own mean (exactly 0 if flat)."""
    mad = np.abs(w - w.mean(axis=1, keepdims=True)).mean(axis=1)
    flat = np.ptp(w, axis=1) == 0.0
    return np.asarray(np.where(flat, 0.0, mad), dtype=np.float64)


def cci(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    period: int = 20,
    constant: float = 0.015,
) -> pd.Series:
    """Commodity Channel Index (Lambert).

    Parameters
    ----------
    high, low, close : pd.Series
        OHLC series on the same index.
    period : int, default 20
        Look-back in bars.
    constant : float, default 0.015
        Lambert's scaling constant.

    Returns
    -------
    pd.Series
        ``(TP - SMA(TP, n)) / (constant * MAD)`` with ``TP = (H + L + C) / 3`` and
        ``MAD`` the mean absolute deviation of TP in the window around the
        window's own SMA (the standard / TradingView definition). NaN when the
        window is flat (``MAD == 0``). First ``period - 1`` values are NaN.

    Raises
    ------
    ValueError
        If ``period`` is not positive, ``constant <= 0`` or indexes differ.
    """
    validate_period(period)
    if not constant > 0:
        raise ValueError(f"constant must be > 0, got {constant}")
    a = prepare(close, high=high, low=low, close=close)
    tp = (a["high"] + a["low"] + a["close"]) / 3.0
    mean = rolling_mean(tp, period)
    mad = rolling_apply(tp, period, _mean_abs_dev)
    return wrap(safe_div(tp - mean, constant * mad), close.index)
