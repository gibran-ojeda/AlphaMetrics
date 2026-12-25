"""Rate of Change and Momentum."""
from __future__ import annotations

import pandas as pd

from core.rolling import safe_div, shift
from core.validation import validate_period
from momentum._common import prepare, wrap


def roc(close: pd.Series, period: int = 12) -> pd.Series:
    """Rate of Change in percent.

    Parameters
    ----------
    close : pd.Series
        Price series.
    period : int, default 12
        Look-back in bars.

    Returns
    -------
    pd.Series
        ``100 * (close_t - close_{t-n}) / close_{t-n}``. The first ``period``
        values are NaN, as is any bar whose reference close is 0.

    Raises
    ------
    ValueError
        If ``period`` is not a positive integer.

    Notes
    -----
    Same definition as TradingView ``ta.roc``.
    """
    validate_period(period)
    c = prepare(close, close=close)["close"]
    prev = shift(c, period)
    return wrap(100.0 * safe_div(c - prev, prev), close.index)


def momentum(close: pd.Series, period: int = 10) -> pd.Series:
    """Momentum (price difference over ``period`` bars).

    Parameters
    ----------
    close : pd.Series
        Price series.
    period : int, default 10
        Look-back in bars.

    Returns
    -------
    pd.Series
        ``close_t - close_{t-n}``. The first ``period`` values are NaN.

    Raises
    ------
    ValueError
        If ``period`` is not a positive integer.
    """
    validate_period(period)
    c = prepare(close, close=close)["close"]
    return wrap(c - shift(c, period), close.index)
