"""Volatility regime classifier based on the ATR percentile.

regime_t = +1 if ATR percentile_t >= high_pct   (expanded / high volatility)
           -1 if ATR percentile_t <= low_pct    (compressed / low volatility)
            0 otherwise                          (normal)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from core.validation import validate_period
from volatility.atr_percentile import atr_percentile


def volatility_regime(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    atr_period: int = 14,
    lookback: int = 200,
    low_pct: float = 25,
    high_pct: float = 75,
) -> pd.Series:
    """Classify each bar as low (-1), normal (0) or high (+1) volatility.

    Parameters
    ----------
    high, low, close : pd.Series
        OHLC price series aligned on the same index.
    atr_period : int, default 14
        Wilder ATR period.
    lookback : int, default 200
        Window of the ATR percentile (see
        :func:`~volatility.atr_percentile.atr_percentile`).
    low_pct : float, default 25
        Percentile at or below which the regime is low (-1).
    high_pct : float, default 75
        Percentile at or above which the regime is high (+1).

    Returns
    -------
    pd.Series
        ``int64`` with values in {-1, 0, +1}. While the ATR percentile is not
        available (warm-up: first ``atr_period + lookback - 1`` bars) the
        regime is 0 (neutral), so downstream filters never see NaN.

    Raises
    ------
    ValueError
        If ``atr_period``/``lookback`` are invalid or
        ``0 <= low_pct < high_pct <= 100`` does not hold.

    Notes
    -----
    Causal (inherits the causality of :func:`atr_percentile`). A flat ATR
    ranks 50, i.e. regime 0.
    """
    validate_period(atr_period, "atr_period")
    if not (0.0 <= low_pct < high_pct <= 100.0):
        raise ValueError(
            f"need 0 <= low_pct < high_pct <= 100, got low_pct={low_pct}, high_pct={high_pct}"
        )
    pct = atr_percentile(high, low, close, atr_period, lookback)
    regime = np.where(pct >= high_pct, 1, np.where(pct <= low_pct, -1, 0))
    return pd.Series(regime, index=pct.index, dtype="int64")
