"""Choppiness Index (E.W. Dreiss).

CI_t = 100 * log10( sum(TR, n) / (max(high, n) - min(low, n)) ) / log10(n)

Close to 100 = sideways / choppy market, close to 0 = strongly trending.
Common thresholds: > 61.8 choppy, < 38.2 trending.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from volatility._common import check_window, ohlc
from volatility.atr import true_range


def choppiness_index(
    high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14
) -> pd.Series:
    """Compute the Choppiness Index.

    Parameters
    ----------
    high, low, close : pd.Series
        OHLC price series aligned on the same index.
    period : int, default 14
        Window ``n`` (>= 2).

    Returns
    -------
    pd.Series
        Index in [0, 100], float64. The first ``period - 1`` bars are NaN.
        NaN when the window range is 0 (flat market) - the index is undefined
        there.

    Raises
    ------
    ValueError
        If ``period < 2`` or the inputs are misaligned.

    Notes
    -----
    Uses the package's true range (the first bar's TR is ``high - low``).
    Because a gap from the previous close can make ``sum(TR)`` exceed
    ``n`` times the window range, raw values may fall slightly outside
    [0, 100]; they are clipped. Causal.
    """
    check_window(period, "period")
    h, lo, c = ohlc(high, low, close)
    tr_sum = true_range(h, lo, c).rolling(period).sum()
    span = (h.rolling(period).max() - lo.rolling(period).min()).where(lambda s: s > 0)
    ratio = (tr_sum / span).where(lambda s: s > 0)
    ci = 100.0 * pd.Series(np.log10(ratio.to_numpy()), index=c.index) / float(np.log10(period))
    return ci.clip(lower=0.0, upper=100.0).astype("float64")
