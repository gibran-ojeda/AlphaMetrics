"""Range expansion and narrow-range (NR-n) bars.

range_expansion_t = (H_t - L_t) / mean(H - L over the ``period`` bars BEFORE t)
narrow_range_t    = (H_t - L_t) < min(H - L over the ``n - 1`` bars BEFORE t)

The baseline excludes the current bar so an expansion bar does not dilute its
own reference.
"""
from __future__ import annotations

import pandas as pd

from core.validation import validate_period, validate_series
from volatility._common import check_window


def _bar_range(high: pd.Series, low: pd.Series) -> pd.Series:
    h = validate_series(high, "high", min_length=0)
    lo = validate_series(low, "low", min_length=0)
    if not h.index.equals(lo.index):
        raise ValueError("high and low must share the same index")
    return h - lo


def range_expansion(high: pd.Series, low: pd.Series, period: int = 20) -> pd.Series:
    """Ratio of the bar's range to the average range of the previous bars.

    Parameters
    ----------
    high, low : pd.Series
        Bar extremes aligned on the same index.
    period : int, default 20
        Number of previous bars averaged as the baseline.

    Returns
    -------
    pd.Series
        ``(high - low) / mean(range of the previous `period` bars)``, float64.
        Values > 1.5-2 flag expansion bars. The first ``period`` bars are NaN;
        a zero baseline (flat market) gives NaN, not ``inf``.

    Raises
    ------
    ValueError
        If ``period`` is not a positive integer or the inputs are misaligned.

    Notes
    -----
    Causal: the baseline only uses bars ``< t``.
    """
    validate_period(period)
    rng = _bar_range(high, low)
    baseline = rng.shift(1).rolling(period).mean()
    return rng / baseline.where(baseline > 0)


def narrow_range(high: pd.Series, low: pd.Series, n: int = 7) -> pd.Series:
    """Flag NR-n bars (Toby Crabel): the narrowest range of the last ``n`` bars.

    Parameters
    ----------
    high, low : pd.Series
        Bar extremes aligned on the same index.
    n : int, default 7
        Window size including the current bar (NR7 by default); >= 2.

    Returns
    -------
    pd.Series
        ``bool``. True when the bar's range is *strictly* smaller than the
        range of each of the previous ``n - 1`` bars. False during the first
        ``n - 1`` bars and wherever a NaN is involved.

    Raises
    ------
    ValueError
        If ``n < 2`` or the inputs are misaligned.

    Notes
    -----
    Strict inequality: with ties (e.g. a flat market where every range is 0)
    nothing is flagged. Causal.
    """
    check_window(n, "n")
    rng = _bar_range(high, low)
    prev_min = rng.shift(1).rolling(n - 1).min()
    return (rng < prev_min).astype(bool)
