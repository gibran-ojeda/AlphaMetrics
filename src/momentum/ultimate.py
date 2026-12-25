"""Ultimate Oscillator."""
from __future__ import annotations

import numpy as np
import pandas as pd

from core.rolling import rolling_sum, safe_div, shift
from core.validation import validate_period
from momentum._common import prepare, wrap


def ultimate_oscillator(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    p1: int = 7,
    p2: int = 14,
    p3: int = 28,
) -> pd.Series:
    """Ultimate Oscillator (Williams).

    Parameters
    ----------
    high, low, close : pd.Series
        OHLC series on the same index.
    p1, p2, p3 : int, default 7, 14, 28
        Short, medium and long windows (weights 4, 2, 1).

    Returns
    -------
    pd.Series
        ``100 * (4 A1 + 2 A2 + A3) / 7`` in ``[0, 100]`` with
        ``A_k = sum(BP, k) / sum(TR, k)``, ``BP = C - min(L, C_prev)`` and
        ``TR = max(H, C_prev) - min(L, C_prev)``. NaN where any ``sum(TR) == 0``.
        First ``max(p1, p2, p3)`` values are NaN (the first bar has no previous close).

    Raises
    ------
    ValueError
        If a period is not a positive integer or indexes differ.
    """
    validate_period(p1, "p1")
    validate_period(p2, "p2")
    validate_period(p3, "p3")
    a = prepare(close, high=high, low=low, close=close)
    prev_c = shift(a["close"], 1)
    true_low = np.minimum(a["low"], prev_c)
    true_high = np.maximum(a["high"], prev_c)
    bp = a["close"] - true_low
    tr = true_high - true_low
    avgs = [safe_div(rolling_sum(bp, p), rolling_sum(tr, p)) for p in (p1, p2, p3)]
    out = 100.0 * (4.0 * avgs[0] + 2.0 * avgs[1] + avgs[2]) / 7.0
    return wrap(np.clip(out, 0.0, 100.0), close.index)
