"""Market structure: trend, Break of Structure (BOS) and Change of Character (CHoCH).

Built only on CONFIRMED swings (see :mod:`structure.swings`), so
a swing becomes a reference level at its confirmation bar ``p + right``.

Reference levels: the most recent confirmed swing high (low) is the level
to break upward (downward). Each reference can be broken once; a newer
confirmed swing replaces it whether or not it was broken.

Break test at bar ``t`` (``break_on``):
``"close"`` -> ``close[t] > ref_high`` / ``close[t] < ref_low``;
``"wick"``  -> ``high[t] > ref_high`` / ``low[t] < ref_low``.

``trend`` (structural bias, int64 in {-1, 0, +1}) is a state machine:

1. Seed: while ``trend == 0``, whenever a swing is confirmed and the last two
   swing highs AND last two swing lows form HH + HL -> +1, LH + LL -> -1.
2. Breaks: an upward break when ``trend == -1`` is a CHoCH up (character
   changes); otherwise (``trend`` 0 or +1) it is a BOS up. Either way
   ``trend`` becomes +1. Mirror for downward breaks.
3. A bar that breaks both references at once (only possible with
   ``break_on="wick"``, an outside bar) is ambiguous: both references are
   consumed, no event is flagged and ``trend`` is unchanged.

``swing_trend`` is the pure swing-sequence reading, without breaks: +1 if the
last two highs and lows are HH + HL, -1 if LH + LL, 0 otherwise (mixed or
not enough swings). It lags ``trend`` but never depends on closes.

Everything is evaluated with data up to ``t`` only. Warm-up: no break can
happen before the first swing is confirmed (``left + right`` bars).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from structure._common import (
    NO_POS,
    BoolArray,
    FloatArray,
    IntArray,
    as_float,
    check_aligned,
    check_choice,
    check_left_right,
    last_k_values,
    to_np,
)
from structure.swings import swing_arrays


@dataclass(frozen=True)
class _StructureArrays:
    trend: IntArray
    swing_trend: IntArray
    bos_up: BoolArray
    bos_down: BoolArray
    choch_up: BoolArray
    choch_down: BoolArray
    broken_level: FloatArray
    broken_idx: IntArray


def structure_arrays(
    h: FloatArray,
    lo: FloatArray,
    c: FloatArray,
    left: int,
    right: int,
    break_on: str,
) -> _StructureArrays:
    """Core loop on ndarrays (shared with order blocks)."""
    n = len(c)
    sw = swing_arrays(h, lo, left, right)
    up_px = c if break_on == "close" else h
    dn_px = c if break_on == "close" else lo

    trend = np.zeros(n, dtype=np.int64)
    bos_up = np.zeros(n, dtype=bool)
    bos_dn = np.zeros(n, dtype=bool)
    ch_up = np.zeros(n, dtype=bool)
    ch_dn = np.zeros(n, dtype=bool)
    lvl = np.full(n, np.nan)
    lvl_i = np.full(n, NO_POS, dtype=np.int64)

    last_h = prev_h = last_l = prev_l = np.nan
    ref_h = ref_l = np.nan
    ref_h_i = ref_l_i = NO_POS
    live_h = live_l = False
    state = 0
    for t in range(n):
        new_swing = False
        if sw.sh_mask[t]:
            prev_h, last_h = last_h, sw.sh_price[t]
            ref_h, ref_h_i, live_h = last_h, int(sw.sh_idx[t]), True
            new_swing = True
        if sw.sl_mask[t]:
            prev_l, last_l = last_l, sw.sl_price[t]
            ref_l, ref_l_i, live_l = last_l, int(sw.sl_idx[t]), True
            new_swing = True
        if new_swing and state == 0:
            if last_h > prev_h and last_l > prev_l:
                state = 1
            elif last_h < prev_h and last_l < prev_l:
                state = -1
        up = live_h and up_px[t] > ref_h
        dn = live_l and dn_px[t] < ref_l
        if up and dn:
            live_h = live_l = False
        elif up:
            if state == -1:
                ch_up[t] = True
            else:
                bos_up[t] = True
            lvl[t], lvl_i[t] = ref_h, ref_h_i
            live_h = False
            state = 1
        elif dn:
            if state == 1:
                ch_dn[t] = True
            else:
                bos_dn[t] = True
            lvl[t], lvl_i[t] = ref_l, ref_l_i
            live_l = False
            state = -1
        trend[t] = state

    lh, _ = last_k_values(sw.sh_mask, sw.sh_price, sw.sh_idx, 1)
    ph, _ = last_k_values(sw.sh_mask, sw.sh_price, sw.sh_idx, 2)
    ll, _ = last_k_values(sw.sl_mask, sw.sl_price, sw.sl_idx, 1)
    pl, _ = last_k_values(sw.sl_mask, sw.sl_price, sw.sl_idx, 2)
    with np.errstate(invalid="ignore"):
        bull = (lh > ph) & (ll > pl)
        bear = (lh < ph) & (ll < pl)
    swing_trend = np.where(bull, 1, np.where(bear, -1, 0)).astype(np.int64)
    return _StructureArrays(trend, swing_trend, bos_up, bos_dn, ch_up, ch_dn, lvl, lvl_i)


def market_structure(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    left: int = 3,
    right: int = 3,
    break_on: str = "close",
) -> pd.DataFrame:
    """Trend, BOS and CHoCH events from confirmed swings.

    Parameters
    ----------
    high, low, close : pd.Series
        OHLC series on the same index.
    left, right : int, default 3
        Swing window (see :func:`structure.swing_points`).
    break_on : {"close", "wick"}, default "close"
        Price that must cross the reference swing level.

    Returns
    -------
    pd.DataFrame
        ``trend`` and ``swing_trend`` (int64, see module notes); bool events
        ``bos_up``, ``bos_down``, ``choch_up``, ``choch_down``;
        ``broken_level`` (price of the swing level broken on that bar, NaN
        otherwise) and ``broken_idx`` (pivot position of that swing, -1
        otherwise), so the broken level can be drawn from its pivot to the
        break bar.

    Raises
    ------
    ValueError
        On invalid ``left``/``right``/``break_on`` or misaligned inputs.
    """
    check_left_right(left, right)
    check_choice(break_on, "break_on", ("close", "wick"))
    high = as_float(high, "high")
    low = as_float(low, "low")
    close = as_float(close, "close")
    check_aligned(high, low=low, close=close)
    with np.errstate(invalid="ignore"):
        arr = structure_arrays(to_np(high), to_np(low), to_np(close), left, right, break_on)
    return pd.DataFrame(
        {
            "trend": arr.trend,
            "swing_trend": arr.swing_trend,
            "bos_up": arr.bos_up,
            "bos_down": arr.bos_down,
            "choch_up": arr.choch_up,
            "choch_down": arr.choch_down,
            "broken_level": arr.broken_level,
            "broken_idx": arr.broken_idx,
        },
        index=high.index,
    )
