"""Donchian Channels.

Upper = rolling max(high, period); Lower = rolling min(low, period);
Mid = (Upper + Lower) / 2. The window INCLUDES the current bar (same
convention as every rolling indicator here); breakout logic against the
*prior* channel must shift(1) at the call site.
"""
from __future__ import annotations

import pandas as pd

from core.types import DonchianResult
from core.validation import validate_series, validate_period


def donchian(high: pd.Series, low: pd.Series, period: int = 20) -> DonchianResult:
    """Compute Donchian Channels.

    Parameters
    ----------
    high, low : pd.Series
        Price series.
    period : int, default 20
        Rolling lookback.

    Returns
    -------
    DonchianResult
        Named result with .upper, .lower, .mid. First ``period - 1`` values
        are NaN.
    """
    validate_period(period)
    high = validate_series(high, "high", min_length=0)
    low = validate_series(low, "low", min_length=0)

    upper = high.rolling(period).max()
    lower = low.rolling(period).min()
    return DonchianResult(upper=upper, lower=lower, mid=(upper + lower) / 2.0)
