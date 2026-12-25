"""Ulcer Index (Peter Martin).

R_i  = 100 * (close_i - max(close over the n bars ending at i)) / max(...)
UI_t = sqrt( mean(R_i^2 for the last n bars ending at t) )

A downside-only volatility measure: it penalizes depth and duration of
drawdowns from the recent high instead of symmetric dispersion.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from core.validation import validate_period, validate_series


def ulcer_index(close: pd.Series, period: int = 14) -> pd.Series:
    """Compute the Ulcer Index.

    Parameters
    ----------
    close : pd.Series
        Close prices.
    period : int, default 14
        Window ``n`` for both the rolling high and the quadratic mean.

    Returns
    -------
    pd.Series
        Ulcer Index in percent points (>= 0), float64. The first
        ``2 * period - 2`` bars are NaN (``period - 1`` for the rolling high
        plus ``period - 1`` for the quadratic mean). Monotonically rising
        prices give exactly 0; non-positive highs give NaN.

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
    peak = c.rolling(period).max()
    drawdown_pct = 100.0 * (c - peak) / peak.where(peak > 0)
    msq = (drawdown_pct**2).rolling(period).mean()
    return pd.Series(np.sqrt(msq.to_numpy()), index=c.index, dtype="float64")
