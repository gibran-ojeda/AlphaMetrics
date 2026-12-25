"""Rolling z-score.

z_t = (x_t - SMA_w(x)) / sigma_w(x), with SAMPLE standard deviation
(ddof=1) per the project convention for sigma_n. Note Bollinger Bands use
population std (ddof=0, TA-Lib compat) — the two are intentionally distinct.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from core.validation import validate_series, validate_period


def rolling_zscore(series: pd.Series, window: int) -> pd.Series:
    """Compute the rolling z-score of a series.

    Parameters
    ----------
    series : pd.Series
        Input series (e.g. log prices).
    window : int
        Rolling lookback (includes the current value).

    Returns
    -------
    pd.Series
        z-scores. First ``window - 1`` values are NaN; NaN where the rolling
        std is zero. A series shorter than ``window`` yields all NaN (never raises).
    """
    validate_period(window, "window")
    series = validate_series(series, "series", min_length=0)

    mean = series.rolling(window).mean()
    std = series.rolling(window).std(ddof=1)
    return (series - mean) / std.replace(0, np.nan)
