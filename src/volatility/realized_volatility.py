"""Close-to-close realized volatility.

r_t   = ln(close_t / close_{t-1})
RV_t  = std(r_{t-window+1..t}, ddof=1) * sqrt(periods_per_year)

``periods_per_year`` is mandatory: this library never assumes a daily
calendar. Use :func:`periods_per_year_for` to derive it from the bar size.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from core.validation import validate_series
from volatility._common import check_positive, check_window


def periods_per_year_for(
    tf_minutes: float,
    trading_minutes_per_day: float = 1440,
    days_per_year: float = 365,
) -> float:
    """Number of bars of ``tf_minutes`` minutes in a year.

    Parameters
    ----------
    tf_minutes : float
        Bar size in minutes (e.g. 5 for 5m, 60 for 1h).
    trading_minutes_per_day : float, default 1440
        Trading minutes per day (1440 = 24/7 crypto; 390 for US equities).
    days_per_year : float, default 365
        Trading days per year (365 = 24/7 crypto; 252 for equities).

    Returns
    -------
    float
        ``days_per_year * trading_minutes_per_day / tf_minutes``.

    Raises
    ------
    ValueError
        If any argument is not a positive finite number.
    """
    check_positive(tf_minutes, "tf_minutes")
    check_positive(trading_minutes_per_day, "trading_minutes_per_day")
    check_positive(days_per_year, "days_per_year")
    return float(days_per_year * trading_minutes_per_day / tf_minutes)


def realized_volatility(
    close: pd.Series,
    window: int,
    periods_per_year: float,
) -> pd.Series:
    """Rolling annualized standard deviation of log returns.

    Parameters
    ----------
    close : pd.Series
        Close prices.
    window : int
        Number of returns in the rolling window (>= 2).
    periods_per_year : float
        Bars per year, used to annualize (no default on purpose; see
        :func:`periods_per_year_for`).

    Returns
    -------
    pd.Series
        Annualized volatility as a fraction (0.5 = 50 %), float64. The first
        ``window`` bars are NaN (``window`` returns need ``window + 1`` closes).

    Raises
    ------
    ValueError
        If ``window < 2`` or ``periods_per_year`` is not positive and finite.

    Notes
    -----
    Sample standard deviation (``ddof=1``). Non-positive closes produce NaN
    returns (and NaN volatility while they are in the window). Flat prices give
    exactly 0. Causal.
    """
    check_window(window, "window")
    check_positive(periods_per_year, "periods_per_year")
    c = validate_series(close, "close", min_length=0)
    c = c.where(c > 0)
    ret = pd.Series(np.log((c / c.shift(1)).to_numpy()), index=c.index, dtype="float64")
    return ret.rolling(window).std(ddof=1) * float(np.sqrt(periods_per_year))
