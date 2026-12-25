"""Normalized Average True Range (NATR).

NATR_t = 100 * ATR_t / close_t

Expresses the Wilder ATR (see :mod:`volatility.atr`) as a
percentage of the close, so volatility is comparable across symbols and price
levels. Zero or non-positive closes yield NaN (no ``inf``).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from core.validation import validate_period
from volatility._common import ohlc
from volatility.atr import atr


def natr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    """Compute the Normalized ATR (ATR as a percentage of the close).

    Parameters
    ----------
    high, low, close : pd.Series
        OHLC price series aligned on the same index.
    period : int, default 14
        Wilder ATR period.

    Returns
    -------
    pd.Series
        ``100 * ATR / close`` as float64. The first ``period`` bars are NaN
        (Wilder warm-up); a series with ``<= period`` bars is all NaN. Bars
        with ``close <= 0`` are NaN.

    Raises
    ------
    ValueError
        If ``period`` is not a positive integer or the inputs are misaligned.
    TypeError
        If an input is not a ``pd.Series``.

    Notes
    -----
    Causal: depends only on bars ``<= t``.
    """
    validate_period(period)
    h, lo, c = ohlc(high, low, close)
    a = atr(h, lo, c, period)
    return 100.0 * a / c.where(c > 0, np.nan)
