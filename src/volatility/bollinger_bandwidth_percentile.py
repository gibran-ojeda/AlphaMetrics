"""Rolling percentile of the Bollinger bandwidth.

pct_t = percentile rank of bandwidth_t inside its last ``lookback`` values,
where bandwidth = (upper - lower) / middle (see
:func:`volatility.bollinger.bollinger_bands`).

Low values (e.g. < 10-20) flag a compressed market ("squeeze" candidates);
high values flag expansion. A constant bandwidth ranks 50.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from core.rolling import rolling_percent_rank
from core.validation import validate_period, validate_series
from volatility._common import check_window
from volatility.bollinger import bollinger_bands


def bollinger_bandwidth_percentile(
    close: pd.Series,
    period: int = 20,
    num_std: float = 2.0,
    lookback: int = 120,
    min_periods: int | None = None,
) -> pd.Series:
    """Rolling percentile (0..100) of the Bollinger bandwidth.

    Parameters
    ----------
    close : pd.Series
        Close prices.
    period : int, default 20
        Bollinger SMA / standard deviation lookback.
    num_std : float, default 2.0
        Band width in standard deviations.
    lookback : int, default 120
        Window (bars, current included) the bandwidth is ranked against.
    min_periods : int, optional
        Minimum valid bandwidth values in the window to publish a value.
        Defaults to ``lookback``.

    Returns
    -------
    pd.Series
        Percentile rank as float64 in [0, 100]. NaN during warm-up: the first
        ``period + min_periods - 2`` bars (``period + lookback - 2`` by default),
        and for a series shorter than ``period``.

    Raises
    ------
    ValueError
        If ``period`` is invalid, ``lookback < 2`` or ``min_periods`` is not in
        ``[2, lookback]``.

    Notes
    -----
    Causal. Bars with a zero or negative middle band have NaN bandwidth.
    """
    validate_period(period)
    check_window(lookback, "lookback")
    if min_periods is not None and (
        not isinstance(min_periods, int) or min_periods < 2 or min_periods > lookback
    ):
        raise ValueError(f"min_periods must be an integer in [2, {lookback}], got {min_periods}")
    c = validate_series(close, "close", min_length=0)
    if len(c) < period:
        return pd.Series(np.nan, index=c.index, dtype="float64")
    bandwidth = bollinger_bands(c, period, num_std).bandwidth
    rank = rolling_percent_rank(bandwidth.to_numpy(dtype="float64"), lookback, min_periods)
    return pd.Series(rank, index=bandwidth.index, dtype="float64")
