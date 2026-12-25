"""Order blocks — a minimal, candle-only HEURISTIC.

There is no order-flow information in OHLC data, so an "order block" here is
only a geometric proxy: the last opposite-colour candle before the impulse
that broke structure.

Bullish OB, for every upward structure break at bar ``t`` (BOS or CHoCH from
:func:`structure.market_structure`) of the swing high pivoted at
``p``:

1. the impulse starts at ``m`` = the bar with the lowest low in ``(p, t]``
   (first one on ties);
2. the OB is the last bearish candle (``close < open``) in ``(p, m]``;
3. zone = ``[low, high]`` of that candle (full range, wicks included).

If there is no bearish candle in ``(p, m]`` no OB is emitted. Bearish OBs
mirror it (highest high, last bullish candle). The zone becomes known at the
break bar ``t`` (``created_at``); ``origin_idx`` is the OB candle. Ambiguous
double breaks (outside bars with ``break_on="wick"``) produce no OB.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from structure._common import (
    as_float,
    check_aligned,
    check_choice,
    check_left_right,
    to_np,
)
from structure.market_structure import structure_arrays
from structure.zones import FILL_MODES, build_zones


def order_blocks(
    open: pd.Series,
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    left: int = 3,
    right: int = 3,
    break_on: str = "close",
    fill: str = "touch",
) -> pd.DataFrame:
    """Order-block zones (heuristic) created by structure breaks.

    Parameters
    ----------
    open, high, low, close : pd.Series
        OHLC series on the same index.
    left, right : int, default 3
        Swing window used by the structure.
    break_on : {"close", "wick"}, default "close"
        Break rule passed to the market-structure engine.
    fill : {"touch", "mid", "full"}, default "touch"
        Mitigation rule.

    Returns
    -------
    pd.DataFrame
        Zone table (see :mod:`structure.zones`): ``created_at`` =
        break bar, ``origin_idx`` = OB candle, ``side`` = "bull" / "bear".

    Notes
    -----
    Heuristic by construction; it is prefix-stable except ``filled_at``.
    """
    check_left_right(left, right)
    check_choice(break_on, "break_on", ("close", "wick"))
    check_choice(fill, "fill", FILL_MODES)
    o = as_float(open, "open")
    high = as_float(high, "high")
    low = as_float(low, "low")
    close = as_float(close, "close")
    check_aligned(high, open=o, low=low, close=close)
    op, h, lo, c = to_np(o), to_np(high), to_np(low), to_np(close)
    with np.errstate(invalid="ignore"):
        st = structure_arrays(h, lo, c, left, right, break_on)
        bearish = c < op
        bullish = c > op
    up = st.bos_up | st.choch_up
    created: list[int] = []
    origin: list[int] = []
    is_bull: list[bool] = []
    for t_np in np.flatnonzero(up | st.bos_down | st.choch_down):
        t = int(t_np)
        p = int(st.broken_idx[t])
        if up[t]:
            seg = lo[p + 1 : t + 1]
            if seg.size == 0 or np.all(np.isnan(seg)):
                continue
            m = p + 1 + int(np.nanargmin(seg))
            cand = np.flatnonzero(bearish[p + 1 : m + 1])
            bull = True
        else:
            seg = h[p + 1 : t + 1]
            if seg.size == 0 or np.all(np.isnan(seg)):
                continue
            m = p + 1 + int(np.nanargmax(seg))
            cand = np.flatnonzero(bullish[p + 1 : m + 1])
            bull = False
        if cand.size == 0:
            continue
        created.append(t)
        origin.append(p + 1 + int(cand[-1]))
        is_bull.append(bull)
    created_a = np.asarray(created, dtype=np.int64)
    origin_a = np.asarray(origin, dtype=np.int64)
    return build_zones(
        high.index,
        h,
        lo,
        created_a,
        origin_a,
        h[origin_a],
        lo[origin_a],
        np.asarray(is_bull, dtype=bool),
        fill,
    )
