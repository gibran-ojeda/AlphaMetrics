"""Kaufman Adaptive Moving Average (KAMA)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from core.rolling import rolling_sum
from core.validation import validate_period
from trend._common import as_array, make_series


def kama(close: pd.Series, period: int = 10, fast: int = 2, slow: int = 30) -> pd.Series:
    """Kaufman Adaptive Moving Average.

    Parameters
    ----------
    close : pd.Series
        Price series.
    period : int, default 10
        Efficiency-ratio lookback.
    fast, slow : int, default 2, 30
        EMA spans bounding the adaptive smoothing constant (``fast < slow``).

    Returns
    -------
    pd.Series
        Following Kaufman (and TA-Lib)::

            ER_t   = |x_t - x_{t-period}| / sum_{i=t-period+1..t} |x_i - x_{i-1}|
            SC_t   = (ER_t * (2/(fast+1) - 2/(slow+1)) + 2/(slow+1)) ** 2
            KAMA_t = KAMA_{t-1} + SC_t * (x_t - KAMA_{t-1})

        Seed: the first output is at bar ``period`` and uses
        ``KAMA_{period-1} := x_{period-1}``. The first ``period`` bars are
        NaN. A flat window (zero path length) has ``ER = 0``. A NaN input
        yields NaN for that bar and the recursion resumes with its last state.

    Raises
    ------
    ValueError
        If a parameter is not a positive integer or ``fast >= slow``.
    """
    validate_period(period)
    validate_period(fast, "fast")
    validate_period(slow, "slow")
    if fast >= slow:
        raise ValueError(f"fast must be < slow, got fast={fast}, slow={slow}")

    x = as_array(close, "close")
    n = len(x)
    out = np.full(n, np.nan, dtype=np.float64)
    if n <= period:
        return make_series(out, close.index)

    step = np.full(n, np.nan, dtype=np.float64)
    step[1:] = np.abs(np.diff(x))
    path = rolling_sum(step, period)  # sum of |diff| over bars t-period+1..t
    change = np.full(n, np.nan, dtype=np.float64)
    change[period:] = np.abs(x[period:] - x[:-period])
    with np.errstate(divide="ignore", invalid="ignore"):
        er = np.where(path > 0.0, change / path, 0.0)
    er = np.where(np.isnan(path) | np.isnan(change), np.nan, er)

    fast_sc = 2.0 / (fast + 1.0)
    slow_sc = 2.0 / (slow + 1.0)
    sc = (er * (fast_sc - slow_sc) + slow_sc) ** 2

    prev = float("nan")
    xs = x.tolist()
    scs = sc.tolist()
    for t in range(period, n):
        s = scs[t]
        v = xs[t]
        if s != s or v != v:
            continue
        if prev != prev:
            prev = xs[t - 1]
        prev += s * (v - prev)
        out[t] = prev
    return make_series(out, close.index)
