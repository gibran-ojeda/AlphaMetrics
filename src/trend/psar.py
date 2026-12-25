"""Parabolic SAR (J. Welles Wilder)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from trend._common import as_array, check_aligned, make_series
from trend.types import PsarResult


def psar(
    high: pd.Series,
    low: pd.Series,
    af_start: float = 0.02,
    af_step: float = 0.02,
    af_max: float = 0.2,
) -> PsarResult:
    """Compute Wilder's Parabolic SAR.

    Parameters
    ----------
    high, low : pd.Series
        High / low series on the same index.
    af_start : float, default 0.02
        Initial acceleration factor (AF), reset on every reversal.
    af_step : float, default 0.02
        AF increment each time a new extreme point (EP) is made.
    af_max : float, default 0.2
        Cap on AF. Requires ``0 < af_start <= af_max`` and ``af_step >= 0``.

    Returns
    -------
    PsarResult
        ``.sar`` (stop level of the bar; below price when long, above when
        short) and ``.direction`` (+1.0 long / -1.0 short).

    Raises
    ------
    ValueError
        On invalid acceleration parameters or misaligned indexes.

    Notes
    -----
    Classic recursion::

        SAR_{t+1} = SAR_t + AF * (EP - SAR_t)
        long : SAR_{t+1} <= min(low_t, low_{t-1});  EP = highest high of the trend
        short: SAR_{t+1} >= max(high_t, high_{t-1}); EP = lowest low of the trend

    Reversal on bar ``t`` when ``low_t < SAR_t`` (long) or ``high_t > SAR_t``
    (short) — strict penetration, TradingView style. On a reversal the SAR of
    that bar is the previous EP, AF resets to ``af_start`` and EP becomes the
    bar's extreme.

    Variants chosen (documented, TA-Lib-like): bar 0 has no value (NaN). The
    initial trend is decided from bar 1 with the TA-Lib rule: short iff
    ``low_0 - low_1 > 0`` and ``> high_1 - high_0`` (down-move dominates),
    otherwise long. The first SAR (bar 1) is ``low_0`` (long) / ``high_0``
    (short) and the initial EP is ``high_0`` / ``low_0`` with ``AF = af_start``.
    If the inputs start with NaN, the same seeding is applied to the first two
    consecutive finite bars; later NaN bars are NaN and the state is carried
    over. Causal: bar ``t`` uses only bars ``<= t``.
    """
    if not (0.0 < af_start <= af_max):
        raise ValueError(f"need 0 < af_start <= af_max, got {af_start}, {af_max}")
    if af_step < 0.0:
        raise ValueError(f"af_step must be >= 0, got {af_step}")
    check_aligned(high=high, low=low)
    h = as_array(high, "high").tolist()
    lo = as_array(low, "low").tolist()
    n = len(h)

    sar = np.full(n, np.nan)
    direction = np.full(n, np.nan)

    # First two consecutive finite bars seed the recursion.
    start = -1
    for i in range(n - 1):
        if h[i] == h[i] and lo[i] == lo[i] and h[i + 1] == h[i + 1] and lo[i + 1] == lo[i + 1]:
            start = i
            break

    if start >= 0:
        down_move = lo[start] - lo[start + 1]
        up_move = h[start + 1] - h[start]
        is_long = not (down_move > 0.0 and up_move < down_move)
        cur = lo[start] if is_long else h[start]
        ep = h[start] if is_long else lo[start]
        af = af_start
        prev_h, prev_l = h[start], lo[start]
        for t in range(start + 1, n):
            ht, lt = h[t], lo[t]
            if ht != ht or lt != lt:
                continue
            if is_long and lt < cur:
                is_long = False
                cur = ep
                ep = lt
                af = af_start
            elif (not is_long) and ht > cur:
                is_long = True
                cur = ep
                ep = ht
                af = af_start
            elif is_long and ht > ep:
                ep = ht
                af = min(af + af_step, af_max)
            elif (not is_long) and lt < ep:
                ep = lt
                af = min(af + af_step, af_max)
            sar[t] = cur
            direction[t] = 1.0 if is_long else -1.0
            nxt = cur + af * (ep - cur)
            if is_long:
                nxt = min(nxt, lt, prev_l)
            else:
                nxt = max(nxt, ht, prev_h)
            cur = nxt
            prev_h, prev_l = ht, lt
    idx = high.index
    return PsarResult(sar=make_series(sar, idx), direction=make_series(direction, idx))
