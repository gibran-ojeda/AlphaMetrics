"""Swing points (pivots), Williams fractals and last confirmed swing levels.

A swing high at bar ``p`` is a bar whose high dominates ``left`` bars before
and ``right`` bars after it::

    high[p] >  max(high[p-left : p])          (strictly greater on the left)
    high[p] >= max(high[p+1 : p+right+1])     (greater or equal on the right)

Swing lows mirror it (strictly lower on the left, ``<=`` on the right). The
asymmetric tie rule makes a flat top of equal highs produce exactly ONE
pivot, at its first bar. A full window is required (``p >= left``) and any
NaN inside the window disqualifies the pivot. A bar may be both a swing high
and a swing low (outside bar).

Causality: the pivot is only known after the ``right`` bars that follow it,
so every result is published at the CONFIRMATION bar ``c = p + right``. The
pivot's own position is exposed separately (``*_idx``) so it can be drawn
where it happened; its timestamp is ``index[idx]``. Warm-up: no pivot can be
confirmed before bar ``left + right``.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from core.rolling import pivot_positions
from structure._common import (
    NO_POS,
    BoolArray,
    FloatArray,
    IntArray,
    as_float,
    check_aligned,
    check_left_right,
    last_k_values,
    to_np,
)


@dataclass(frozen=True)
class _SwingArrays:
    """Swing events indexed by CONFIRMATION bar (internal)."""

    sh_mask: BoolArray
    sh_price: FloatArray
    sh_idx: IntArray
    sl_mask: BoolArray
    sl_price: FloatArray
    sl_idx: IntArray


def _pivot_mask(values: FloatArray, left: int, right: int, is_high: bool) -> BoolArray:
    """Mask indexed by confirmation bar for one side (high or low)."""
    mask = np.zeros(len(values), dtype=bool)
    pivots = pivot_positions(values, left, right, "high" if is_high else "low")
    mask[pivots + right] = True
    return mask


def swing_arrays(high: FloatArray, low: FloatArray, left: int, right: int) -> _SwingArrays:
    """Compute swing events on ndarrays (shared by every structure module)."""
    n = len(high)
    pos = np.arange(n, dtype=np.int64)

    def _side(values: FloatArray, is_high: bool) -> tuple[BoolArray, FloatArray, IntArray]:
        mask = _pivot_mask(values, left, right, is_high)
        price = np.full(n, np.nan)
        idx = np.full(n, NO_POS, dtype=np.int64)
        piv_pos = pos[mask] - right
        price[mask] = values[piv_pos]
        idx[mask] = piv_pos
        return mask, price, idx

    sh_mask, sh_price, sh_idx = _side(high, True)
    sl_mask, sl_price, sl_idx = _side(low, False)
    return _SwingArrays(sh_mask, sh_price, sh_idx, sl_mask, sl_price, sl_idx)


def _prepare(high: pd.Series, low: pd.Series, left: int, right: int) -> _SwingArrays:
    check_left_right(left, right)
    high = as_float(high, "high")
    low = as_float(low, "low")
    check_aligned(high, low=low)
    return swing_arrays(to_np(high), to_np(low), left, right)


def swing_points(
    high: pd.Series, low: pd.Series, left: int = 3, right: int = 3
) -> pd.DataFrame:
    """Detect swing highs / lows, published at their confirmation bar.

    Parameters
    ----------
    high, low : pd.Series
        Price series on the same index.
    left, right : int, default 3
        Bars required on each side of the pivot (positive integers).

    Returns
    -------
    pd.DataFrame
        Same index as ``high``. At the confirmation bar ``c = p + right``:
        ``swing_high`` / ``swing_low`` hold the pivot price (NaN elsewhere) and
        ``swing_high_idx`` / ``swing_low_idx`` (int64) the integer position
        ``p`` of the pivot bar (-1 elsewhere).

    Raises
    ------
    ValueError
        If ``left``/``right`` are not positive integers or indices differ.

    Notes
    -----
    Tie rule: strictly greater (lower) than the ``left`` bars, greater (lower)
    or equal than the ``right`` bars. Warm-up: ``left + right`` bars.
    """
    arr = _prepare(high, low, left, right)
    return pd.DataFrame(
        {
            "swing_high": arr.sh_price,
            "swing_high_idx": arr.sh_idx,
            "swing_low": arr.sl_price,
            "swing_low_idx": arr.sl_idx,
        },
        index=high.index,
    )


def fractals(high: pd.Series, low: pd.Series) -> pd.DataFrame:
    """Williams fractals: :func:`swing_points` with ``left = right = 2``.

    Same columns and tie rule as :func:`swing_points`; a fractal is published
    two bars after its middle bar (the confirmation bar).
    """
    return swing_points(high, low, left=2, right=2)


def last_swing_levels(
    high: pd.Series, low: pd.Series, left: int = 3, right: int = 3
) -> pd.DataFrame:
    """Forward-filled last and previous confirmed swing levels.

    Parameters
    ----------
    high, low : pd.Series
        Price series on the same index.
    left, right : int, default 3
        Swing window (see :func:`swing_points`).

    Returns
    -------
    pd.DataFrame
        ``last_high`` / ``last_high_idx`` (most recent confirmed swing high
        and its pivot position), ``prev_high`` / ``prev_high_idx`` (the one
        before it), and the same four columns for lows. The values change at
        confirmation bars only; NaN / -1 until enough swings are confirmed.

    Notes
    -----
    This is the causal base for market structure, sweeps and Fibonacci: at
    bar ``t`` it only reflects pivots with ``p + right <= t``.
    """
    arr = _prepare(high, low, left, right)
    lh, lh_i = last_k_values(arr.sh_mask, arr.sh_price, arr.sh_idx, 1)
    ph, ph_i = last_k_values(arr.sh_mask, arr.sh_price, arr.sh_idx, 2)
    ll, ll_i = last_k_values(arr.sl_mask, arr.sl_price, arr.sl_idx, 1)
    pl, pl_i = last_k_values(arr.sl_mask, arr.sl_price, arr.sl_idx, 2)
    return pd.DataFrame(
        {
            "last_high": lh,
            "last_high_idx": lh_i,
            "prev_high": ph,
            "prev_high_idx": ph_i,
            "last_low": ll,
            "last_low_idx": ll_i,
            "prev_low": pl,
            "prev_low_idx": pl_i,
        },
        index=high.index,
    )
