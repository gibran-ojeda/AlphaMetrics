"""Vortex Indicator (Botes and Siepman)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from core.rolling import rolling_sum
from core.validation import validate_period
from trend._common import as_array, check_aligned, make_series
from trend.types import VortexResult


def vortex(
    high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14
) -> VortexResult:
    """Compute the Vortex Indicator.

    Parameters
    ----------
    high, low, close : pd.Series
        OHLC series on the same index.
    period : int, default 14
        Summation window.

    Returns
    -------
    VortexResult
        ``.plus`` (VI+) and ``.minus`` (VI-).

    Raises
    ------
    ValueError
        On an invalid ``period`` or misaligned indexes.

    Notes
    -----
    Standard StockCharts definition::

        VM+_t = |H_t - L_{t-1}|     VM-_t = |L_t - H_{t-1}|
        TR_t  = max(H-L, |H - C_{t-1}|, |L - C_{t-1}|)
        VI+   = sum_period(VM+) / sum_period(TR)
        VI-   = sum_period(VM-) / sum_period(TR)

    All three need a previous bar, so the first ``period`` bars are NaN (first
    valid index is ``period``). NaN where ``sum(TR) == 0`` (completely flat
    window). Causal.
    """
    validate_period(period)
    check_aligned(high=high, low=low, close=close)
    h = as_array(high, "high")
    lo = as_array(low, "low")
    c = as_array(close, "close")
    n = len(c)
    vm_plus = np.full(n, np.nan)
    vm_minus = np.full(n, np.nan)
    tr = np.full(n, np.nan)
    if n > 1:
        vm_plus[1:] = np.abs(h[1:] - lo[:-1])
        vm_minus[1:] = np.abs(lo[1:] - h[:-1])
        tr[1:] = np.maximum.reduce(
            [h[1:] - lo[1:], np.abs(h[1:] - c[:-1]), np.abs(lo[1:] - c[:-1])]
        )
    s_tr = rolling_sum(tr, period)
    with np.errstate(divide="ignore", invalid="ignore"):
        plus = np.where(s_tr > 0.0, rolling_sum(vm_plus, period) / s_tr, np.nan)
        minus = np.where(s_tr > 0.0, rolling_sum(vm_minus, period) / s_tr, np.nan)
    idx = close.index
    return VortexResult(plus=make_series(plus, idx), minus=make_series(minus, idx))
