"""Chande Momentum Oscillator."""
from __future__ import annotations

import numpy as np
import pandas as pd

from core.rolling import rolling_sum, safe_div, shift
from core.validation import validate_period
from momentum._common import prepare, wrap


def cmo(close: pd.Series, period: int = 14) -> pd.Series:
    """Chande Momentum Oscillator.

    Parameters
    ----------
    close : pd.Series
        Price series.
    period : int, default 14
        Look-back in bars.

    Returns
    -------
    pd.Series
        ``100 * (SU - SD) / (SU + SD)`` in ``[-100, 100]`` where ``SU``/``SD`` are
        the sums over ``period`` bars of the up / down 1-bar changes (simple sums,
        as in TradingView ``ta.cmo``; not Wilder-smoothed). NaN when
        ``SU + SD == 0`` (flat price). First ``period`` values are NaN.

    Raises
    ------
    ValueError
        If ``period`` is not a positive integer.
    """
    validate_period(period)
    c = prepare(close, close=close)["close"]
    d = c - shift(c, 1)
    nan = np.isnan(d)
    up = np.where(nan, np.nan, np.where(d > 0, d, 0.0))
    dn = np.where(nan, np.nan, np.where(d < 0, -d, 0.0))
    su = rolling_sum(up, period)
    sd = rolling_sum(dn, period)
    out = 100.0 * safe_div(su - sd, su + sd)
    return wrap(np.clip(out, -100.0, 100.0), close.index)
