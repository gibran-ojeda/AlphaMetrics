"""Average Directional Index (ADX).

6-step calculation chain with Wilder smoothing throughout:
1. +DM / -DM from consecutive highs/lows
2. Wilder smooth TR, +DM, -DM
3. +DI / -DI = 100 * smoothed_DM / smoothed_TR
4. DX = 100 * |+DI - -DI| / (+DI + -DI)
5. ADX = Wilder smoothing of DX

ADX measures trend STRENGTH only, not direction.
ADX > 25 = strong trend, < 20 = weak/no trend.
Lookback is ~2*period.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from core.smoothing import (
    true_range_values,
    wilder_recursion,
    wilder_sum_recursion,
)
from core.types import ADXResult
from core.validation import validate_series, validate_period


def adx(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    period: int = 14,
) -> ADXResult:
    """Compute ADX, +DI, and -DI.

    Parameters
    ----------
    high, low, close : pd.Series
        OHLC price series.
    period : int, default 14
        Smoothing period.

    Returns
    -------
    ADXResult
        Named result with .adx, .plus_di, .minus_di attributes. Warm-up bars are NaN
        (``+DI``/``-DI`` from bar ``period``, ``ADX`` from bar ``2 * period``); a series
        too short for a component yields an all-NaN series for it (never raises).
    """
    validate_period(period)
    high = validate_series(high, "high", min_length=0)
    low = validate_series(low, "low", min_length=0)
    close = validate_series(close, "close", min_length=0)
    n = len(close)

    # Step 1: Directional movement
    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = pd.Series(0.0, index=close.index)
    minus_dm = pd.Series(0.0, index=close.index)
    plus_dm[(up_move > down_move) & (up_move > 0)] = up_move
    minus_dm[(down_move > up_move) & (down_move > 0)] = down_move

    # True range (shared ndarray implementation; the first bar is H - L)
    tr = pd.Series(
        true_range_values(
            high.to_numpy(dtype=np.float64),
            low.to_numpy(dtype=np.float64),
            close.to_numpy(dtype=np.float64),
        ),
        index=close.index,
    )

    # Step 2: Wilder smoothing of TR, +DM, -DM
    tr_arr = np.full(n, np.nan, dtype=np.float64)
    plus_arr = np.full(n, np.nan, dtype=np.float64)
    minus_arr = np.full(n, np.nan, dtype=np.float64)

    if n > period:
        tr_arr[period] = tr.iloc[1 : period + 1].sum()
        plus_arr[period] = plus_dm.iloc[1 : period + 1].sum()
        minus_arr[period] = minus_dm.iloc[1 : period + 1].sum()

        # Recursions on ndarray (bit-exact with the element-wise formulation).
        wilder_sum_recursion(tr.to_numpy(dtype=np.float64), tr_arr, period + 1, period)
        wilder_sum_recursion(plus_dm.to_numpy(dtype=np.float64), plus_arr, period + 1, period)
        wilder_sum_recursion(minus_dm.to_numpy(dtype=np.float64), minus_arr, period + 1, period)

    smooth_tr = pd.Series(tr_arr, index=close.index)
    smooth_plus = pd.Series(plus_arr, index=close.index)
    smooth_minus = pd.Series(minus_arr, index=close.index)

    # Step 3: +DI / -DI
    plus_di = 100.0 * smooth_plus / smooth_tr.replace(0, np.nan)
    minus_di = 100.0 * smooth_minus / smooth_tr.replace(0, np.nan)

    # Step 4: DX
    di_sum = plus_di + minus_di
    dx = 100.0 * (plus_di - minus_di).abs() / di_sum.replace(0, np.nan)

    # Step 5: ADX = Wilder smooth of DX
    adx_arr = np.full(n, np.nan, dtype=np.float64)
    # First ADX = mean of first `period` DX values
    first_dx_idx = 2 * period
    if first_dx_idx < n:
        adx_arr[first_dx_idx] = dx.iloc[period + 1 : first_dx_idx + 1].mean()
        wilder_recursion(dx.to_numpy(dtype=np.float64), adx_arr, first_dx_idx + 1, period)
    adx_vals = pd.Series(adx_arr, index=close.index)

    return ADXResult(adx=adx_vals, plus_di=plus_di, minus_di=minus_di)
