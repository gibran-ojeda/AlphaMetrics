"""Kaufman Efficiency Ratio (ER).

ER_t = |close_t - close_{t-n}| / sum_{i=t-n+1..t} |close_i - close_{i-1}|

1 = perfectly directional move, 0 = pure noise (price came back to where it
started). Also the building block of Kaufman's adaptive moving average.
"""
from __future__ import annotations

import pandas as pd

from core.validation import validate_period, validate_series


def efficiency_ratio(close: pd.Series, period: int = 10) -> pd.Series:
    """Compute Kaufman's Efficiency Ratio.

    Parameters
    ----------
    close : pd.Series
        Close prices.
    period : int, default 10
        Number of price changes in the window.

    Returns
    -------
    pd.Series
        ER in [0, 1], float64. The first ``period`` bars are NaN. When the
        path length is 0 (constant prices, e.g. a closed market) the ratio is
        0/0 and the result is NaN (not 0), so that "no information" is not
        confused with "pure noise".

    Raises
    ------
    ValueError
        If ``period`` is not a positive integer.

    Notes
    -----
    Causal: depends only on bars ``<= t``.
    """
    validate_period(period)
    c = validate_series(close, "close", min_length=0)
    change = (c - c.shift(period)).abs()
    path = c.diff().abs().rolling(period).sum()
    er = change / path.where(path > 0)
    return er.clip(lower=0.0, upper=1.0)
