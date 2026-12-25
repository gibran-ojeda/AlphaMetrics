"""Causal ZigZag.

The ZigZag tracks the running extreme of the current leg and confirms it as
a pivot once price retraces from it by at least a reversal distance ``d``:

* percentage mode: ``d = extreme * threshold_pct / 100`` (``extreme`` = the
  running extreme that the reversal would confirm as a pivot)
* ATR mode:        ``d = atr_mult * ATR_t`` (Wilder, ``atr_period``), using the
  ATR of the bar being evaluated (no future data).

Up-leg: a pivot HIGH is confirmed at the first bar ``t`` with
``low[t] <= leg_high - d``; the new down-leg starts with ``low[t]``.
Down-leg: a pivot LOW is confirmed at the first bar with
``high[t] >= leg_low + d``.

Intrabar ordering is unknown, so a bar that extends the current leg can not
also confirm its reversal (its own opposite wick is ignored for that bar).
Before the first pivot both extremes are tracked; once their spread reaches
``d`` the earlier one is confirmed (a single bar that alone spans ``d``
is ambiguous and waits for the next bars).

Every pivot is published at its CONFIRMATION bar, with the pivot price and
position exposed separately. Warm-up: in ATR mode, ``atr_period`` bars.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from core.smoothing import atr_values
from core.validation import validate_period
from structure._common import (
    NO_POS,
    FloatArray,
    as_float,
    check_aligned,
    to_np,
)


def zigzag(
    high: pd.Series,
    low: pd.Series,
    threshold_pct: float | None = None,
    atr_mult: float | None = None,
    close: pd.Series | None = None,
    atr_period: int = 14,
) -> pd.DataFrame:
    """Compute a causal ZigZag (pivots published when the reversal confirms them).

    Parameters
    ----------
    high, low : pd.Series
        Price series on the same index.
    threshold_pct : float, optional
        Reversal threshold in PERCENT of the leg extreme (``1.0`` = 1 %).
    atr_mult : float, optional
        Reversal threshold in ATR multiples. Requires ``close``. Exactly one of
        ``threshold_pct`` / ``atr_mult`` must be given.
    close : pd.Series, optional
        Close series, needed only in ATR mode (true range).
    atr_period : int, default 14
        Wilder ATR period for ATR mode.

    Returns
    -------
    pd.DataFrame
        ``zz_high`` / ``zz_low``: pivot price at the confirmation bar (NaN
        elsewhere); ``zz_high_idx`` / ``zz_low_idx``: pivot position (-1
        elsewhere); ``direction`` (int64): +1 after a confirmed low (up-leg),
        -1 after a confirmed high (down-leg), 0 before the first pivot.

    Raises
    ------
    ValueError
        If not exactly one threshold is given, it is not > 0, or ``close`` is
        missing in ATR mode.
    """
    if (threshold_pct is None) == (atr_mult is None):
        raise ValueError("give exactly one of threshold_pct or atr_mult")
    high = as_float(high, "high")
    low = as_float(low, "low")
    check_aligned(high, low=low)
    h = to_np(high)
    lo = to_np(low)
    n = len(h)
    pct = np.nan
    dist_atr: FloatArray | None = None
    if threshold_pct is not None:
        if not np.isfinite(threshold_pct) or threshold_pct <= 0:
            raise ValueError(f"threshold_pct must be > 0, got {threshold_pct}")
        pct = threshold_pct / 100.0
    else:
        assert atr_mult is not None
        if not np.isfinite(atr_mult) or atr_mult <= 0:
            raise ValueError(f"atr_mult must be > 0, got {atr_mult}")
        validate_period(atr_period, "atr_period")
        if close is None:
            raise ValueError("close is required when atr_mult is used")
        close = as_float(close, "close")
        check_aligned(high, close=close)
        dist_atr = atr_mult * atr_values(h, lo, to_np(close), atr_period)

    zz_h = np.full(n, np.nan)
    zz_l = np.full(n, np.nan)
    zz_hi = np.full(n, NO_POS, dtype=np.int64)
    zz_li = np.full(n, NO_POS, dtype=np.int64)
    direction = np.zeros(n, dtype=np.int64)

    state = 0
    ext_h = np.nan
    ext_h_i = NO_POS
    ext_l = np.nan
    ext_l_i = NO_POS
    for t in range(n):
        ht = h[t]
        lt = lo[t]
        if np.isnan(ht) or np.isnan(lt):
            direction[t] = state
            continue
        if state == 0:
            if np.isnan(ext_h) or ht > ext_h:
                ext_h, ext_h_i = ht, t
            if np.isnan(ext_l) or lt < ext_l:
                ext_l, ext_l_i = lt, t
            ref = ext_h if ext_h_i < ext_l_i else ext_l
            d = ref * pct if dist_atr is None else dist_atr[t]
            if not np.isnan(d) and ext_h - ext_l >= d and ext_h_i != ext_l_i:
                if ext_h_i < ext_l_i:
                    zz_h[t], zz_hi[t] = ext_h, ext_h_i
                    state = -1
                else:
                    zz_l[t], zz_li[t] = ext_l, ext_l_i
                    state = 1
        elif state == 1:
            if ht > ext_h:
                ext_h, ext_h_i = ht, t
            else:
                d = ext_h * pct if dist_atr is None else dist_atr[t]
                if not np.isnan(d) and lt <= ext_h - d:
                    zz_h[t], zz_hi[t] = ext_h, ext_h_i
                    state = -1
                    ext_l, ext_l_i = lt, t
        else:
            if lt < ext_l:
                ext_l, ext_l_i = lt, t
            else:
                d = ext_l * pct if dist_atr is None else dist_atr[t]
                if not np.isnan(d) and ht >= ext_l + d:
                    zz_l[t], zz_li[t] = ext_l, ext_l_i
                    state = 1
                    ext_h, ext_h_i = ht, t
        direction[t] = state

    return pd.DataFrame(
        {
            "zz_high": zz_h,
            "zz_high_idx": zz_hi,
            "zz_low": zz_l,
            "zz_low_idx": zz_li,
            "direction": direction,
        },
        index=high.index,
    )
