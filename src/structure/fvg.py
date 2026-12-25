"""Fair value gaps (three-candle imbalances).

For bars ``t-2, t-1, t``:

* bullish FVG: ``low[t] > high[t-2]``  -> gap = ``[high[t-2], low[t]]``
* bearish FVG: ``high[t] < low[t-2]``  -> gap = ``[high[t], low[t-2]]``

The gap is only known once candle ``t`` (the third) has closed, so events are
published at ``t``; the middle candle ``t-1`` is the gap's origin. Both
conditions can not hold at once. Optional size filter:
``gap_top - gap_bottom >= min_size_atr * ATR_t`` (Wilder ATR of bar ``t``;
with ``min_size_atr > 0`` no gap is reported while the ATR is NaN, i.e. the
first ``atr_period`` bars). Warm-up: 2 bars.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from core.smoothing import atr_values
from core.validation import validate_period
from structure._common import (
    BoolArray,
    FloatArray,
    as_float,
    check_aligned,
    check_non_negative,
    to_np,
)
from structure.zones import build_zones


def _fvg_arrays(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    min_size_atr: float,
    atr_period: int,
) -> tuple[FloatArray, FloatArray, BoolArray, BoolArray, FloatArray, FloatArray]:
    check_non_negative(min_size_atr, "min_size_atr")
    validate_period(atr_period, "atr_period")
    high = as_float(high, "high")
    low = as_float(low, "low")
    close = as_float(close, "close")
    check_aligned(high, low=low, close=close)
    h, lo, c = to_np(high), to_np(low), to_np(close)
    n = len(h)
    bull = np.zeros(n, dtype=bool)
    bear = np.zeros(n, dtype=bool)
    top = np.full(n, np.nan)
    bottom = np.full(n, np.nan)
    if n >= 3:
        with np.errstate(invalid="ignore"):
            bull[2:] = lo[2:] > h[:-2]
            bear[2:] = h[2:] < lo[:-2]
            if min_size_atr > 0:
                min_size = min_size_atr * atr_values(h, lo, c, atr_period)
                size = np.full(n, np.nan)
                size[2:] = np.where(bull[2:], lo[2:] - h[:-2], lo[:-2] - h[2:])
                big = size >= min_size
                bull &= big
                bear &= big
        top[bull] = lo[bull]
        bottom[bull] = np.roll(h, 2)[bull]
        top[bear] = np.roll(lo, 2)[bear]
        bottom[bear] = h[bear]
    return h, lo, bull, bear, top, bottom


def fair_value_gaps(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    min_size_atr: float = 0.0,
    atr_period: int = 14,
) -> pd.DataFrame:
    """Fair value gap events, aligned to the price index.

    Parameters
    ----------
    high, low, close : pd.Series
        OHLC series (close only feeds the ATR filter).
    min_size_atr : float, default 0.0
        Minimum gap height in ATR units (0 disables the filter).
    atr_period : int, default 14
        Wilder ATR period of the filter.

    Returns
    -------
    pd.DataFrame
        ``fvg_bull`` / ``fvg_bear`` (bool, at the third candle), ``gap_top``
        / ``gap_bottom`` (NaN where there is no gap).

    Raises
    ------
    ValueError
        If ``min_size_atr < 0``, ``atr_period`` is invalid or indices differ.
    """
    _, _, bull, bear, top, bottom = _fvg_arrays(high, low, close, min_size_atr, atr_period)
    return pd.DataFrame(
        {"fvg_bull": bull, "fvg_bear": bear, "gap_top": top, "gap_bottom": bottom},
        index=high.index,
    )


def fvg_zones(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    min_size_atr: float = 0.0,
    atr_period: int = 14,
    fill: str = "touch",
) -> pd.DataFrame:
    """Fair value gaps as a "one row per zone" table, with mitigation.

    Parameters
    ----------
    high, low, close : pd.Series
        OHLC series.
    min_size_atr, atr_period
        As in :func:`fair_value_gaps`.
    fill : {"touch", "mid", "full"}, default "touch"
        Mitigation rule (see :mod:`structure.zones`).

    Returns
    -------
    pd.DataFrame
        Zone table (columns documented in :mod:`structure.zones`):
        ``created_at`` = third candle, ``origin_idx`` = middle candle,
        ``filled_at`` = first later bar that mitigates the gap (-1 = open).

    Notes
    -----
    Every column except ``filled_at`` / ``filled_time`` is prefix-stable.
    ``filled_at`` is evaluated up to the last available bar: an open zone
    (-1) is not look-ahead, it only means "not mitigated yet".
    """
    h, lo, bull, bear, top, bottom = _fvg_arrays(high, low, close, min_size_atr, atr_period)
    ev = bull | bear
    created = np.flatnonzero(ev).astype(np.int64)
    return build_zones(
        high.index,
        h,
        lo,
        created,
        created - 1,
        top[ev],
        bottom[ev],
        bull[ev],
        fill,
    )
