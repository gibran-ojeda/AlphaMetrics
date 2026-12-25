"""Money Flow Index."""
from __future__ import annotations

import numpy as np
import pandas as pd

from core.rolling import rolling_sum, safe_div, shift
from core.validation import validate_period
from momentum._common import prepare, wrap


def mfi(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    volume: pd.Series,
    period: int = 14,
) -> pd.Series:
    """Money Flow Index (volume-weighted RSI).

    Parameters
    ----------
    high, low, close, volume : pd.Series
        OHLCV series on the same index.
    period : int, default 14
        Look-back in bars.

    Returns
    -------
    pd.Series
        ``100 * PMF / (PMF + NMF)`` in ``[0, 100]`` (algebraically equal to
        ``100 - 100 / (1 + PMF / NMF)``), where over the last ``period`` bars
        ``PMF``/``NMF`` sum ``TP * volume`` on bars whose typical price
        ``TP = (H + L + C) / 3`` rose / fell versus the previous bar (unchanged
        TP contributes to neither). First ``period`` values are NaN.

    Raises
    ------
    ValueError
        If ``period`` is not a positive integer or indexes differ.

    Notes
    -----
    Variant: when ``PMF + NMF == 0`` (volume 0 over the whole window, as in
    metal perpetuals with the underlying closed, or a perfectly flat TP) the
    result is NaN rather than a neutral 50, so downstream rules can tell "no
    information" apart from "balanced flow".
    """
    validate_period(period)
    a = prepare(close, high=high, low=low, close=close, volume=volume)
    tp = (a["high"] + a["low"] + a["close"]) / 3.0
    rmf = tp * a["volume"]
    d = tp - shift(tp, 1)
    undefined = np.isnan(d) | np.isnan(rmf)
    pos = np.where(undefined, np.nan, np.where(d > 0, rmf, 0.0))
    neg = np.where(undefined, np.nan, np.where(d < 0, rmf, 0.0))
    ps = rolling_sum(pos, period)
    ns = rolling_sum(neg, period)
    out = 100.0 * safe_div(ps, ps + ns)
    return wrap(np.clip(out, 0.0, 100.0), close.index)
