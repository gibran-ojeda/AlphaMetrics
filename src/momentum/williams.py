"""Williams %R."""
from __future__ import annotations

import numpy as np
import pandas as pd

from core.rolling import rolling_max, rolling_min, safe_div
from core.validation import validate_period
from momentum._common import prepare, wrap


def williams_r(
    high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14
) -> pd.Series:
    """Williams %R.

    Parameters
    ----------
    high, low, close : pd.Series
        OHLC series on the same index.
    period : int, default 14
        Look-back in bars.

    Returns
    -------
    pd.Series
        ``-100 * (HH_n - close) / (HH_n - LL_n)`` in ``[-100, 0]``. NaN where the
        window range is 0 (flat market). First ``period - 1`` values are NaN.

    Raises
    ------
    ValueError
        If ``period`` is not a positive integer or indexes differ.
    """
    validate_period(period)
    a = prepare(close, high=high, low=low, close=close)
    hh = rolling_max(a["high"], period)
    ll = rolling_min(a["low"], period)
    wr = -100.0 * safe_div(hh - a["close"], hh - ll)
    return wrap(np.clip(wr, -100.0, 0.0), close.index)
