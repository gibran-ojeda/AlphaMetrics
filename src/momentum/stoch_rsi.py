"""Stochastic RSI."""
from __future__ import annotations

import numpy as np
import pandas as pd

from core.rolling import rolling_max, rolling_mean, rolling_min, safe_div
from core.smoothing import rsi_values
from core.validation import validate_period
from momentum._common import prepare, wrap
from momentum.types import StochRsiResult


def stoch_rsi(
    close: pd.Series,
    rsi_period: int = 14,
    stoch_period: int = 14,
    k_smooth: int = 3,
    d_smooth: int = 3,
) -> StochRsiResult:
    """Stochastic RSI (Chande & Kroll), TradingView-style smoothed K and D.

    Parameters
    ----------
    close : pd.Series
        Price series.
    rsi_period : int, default 14
        Wilder RSI period (numerically identical to :func:`trend.rsi.rsi`).
    stoch_period : int, default 14
        Window of the stochastic applied to the RSI.
    k_smooth : int, default 3
        SMA length applied to the raw stochastic to obtain ``%K``.
    d_smooth : int, default 3
        SMA length applied to ``%K`` to obtain ``%D``.

    Returns
    -------
    StochRsiResult
        ``.k`` and ``.d`` in ``[0, 100]``. ``raw = 100 * (RSI - min_n) / (max_n - min_n)``,
        ``K = SMA(raw, k_smooth)``, ``D = SMA(K, d_smooth)``. Raw is NaN when the
        RSI window is flat (``max == min``). Warm-up in bars (first valid index):
        ``rsi_period + stoch_period + k_smooth - 2`` for K, ``+ d_smooth - 1`` more
        for D.

    Raises
    ------
    ValueError
        If any period is not a positive integer.
    """
    validate_period(rsi_period, "rsi_period")
    validate_period(stoch_period, "stoch_period")
    validate_period(k_smooth, "k_smooth")
    validate_period(d_smooth, "d_smooth")
    c = prepare(close, close=close)["close"]
    r = rsi_values(c, rsi_period)
    lo = rolling_min(r, stoch_period)
    hi = rolling_max(r, stoch_period)
    raw = 100.0 * safe_div(r - lo, hi - lo)
    k = np.clip(rolling_mean(raw, k_smooth), 0.0, 100.0)
    d = np.clip(rolling_mean(k, d_smooth), 0.0, 100.0)
    return StochRsiResult(k=wrap(k, close.index), d=wrap(d, close.index))
