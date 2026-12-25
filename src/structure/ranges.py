"""Ranges, breakouts and retests.

* :func:`range_breakout` — break of the PRIOR Donchian channel
  (``rolling max/min`` over ``period`` bars ending at ``t - 1``; same formula
  as :func:`trend.donchian`, shifted by one bar).
* :func:`retest` — after a cross of a level, the first pull-back that touches
  the broken level (within an ATR tolerance) and closes on the breakout side;
  each side is tracked on its own with its level frozen at the break.
* :func:`consolidation` — the ``period``-bar range is narrow in ATR units.
* :func:`inside_range` — the bar trades inside the range of the previous
  ``period`` bars (``period = 1`` is the classic inside bar).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from core.smoothing import atr_values
from core.validation import validate_period
from structure._common import (
    NO_POS,
    as_float,
    check_aligned,
    check_choice,
    check_non_negative,
    to_np,
)


def range_breakout(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    period: int = 20,
    confirm: str = "close",
) -> pd.DataFrame:
    """Breakout of the prior ``period``-bar range.

    Parameters
    ----------
    high, low, close : pd.Series
        OHLC series on the same index.
    period : int, default 20
        Donchian lookback.
    confirm : {"close", "wick"}, default "close"
        ``"close"``: ``close[t] > upper[t]``; ``"wick"``: ``high[t] > upper[t]``
        (mirror for the downside).

    Returns
    -------
    pd.DataFrame
        ``upper`` / ``lower`` (prior channel: extremes of bars
        ``t-period .. t-1``), ``break_up`` / ``break_down`` (bool).

    Notes
    -----
    Warm-up: ``period`` bars (channel NaN -> no breaks). A short series
    returns NaN / False instead of raising.
    """
    validate_period(period)
    check_choice(confirm, "confirm", ("close", "wick"))
    high = as_float(high, "high")
    low = as_float(low, "low")
    close = as_float(close, "close")
    check_aligned(high, low=low, close=close)
    upper = high.rolling(period).max().shift(1)
    lower = low.rolling(period).min().shift(1)
    up_px = close if confirm == "close" else high
    dn_px = close if confirm == "close" else low
    return pd.DataFrame(
        {
            "upper": upper,
            "lower": lower,
            "break_up": (up_px > upper).to_numpy(dtype=bool),
            "break_down": (dn_px < lower).to_numpy(dtype=bool),
        },
        index=high.index,
    )


RETEST_OUTCOMES: tuple[str, ...] = ("retest", "failed", "expired")
"""Values of ``retest(...)["end_up" / "end_down"]`` on the bar a wait ends ("" elsewhere)."""


def retest(
    close: pd.Series,
    high: pd.Series,
    low: pd.Series,
    level_series: pd.Series,
    tolerance_atr: float = 0.25,
    within: int = 10,
    atr_period: int = 14,
    *,
    level_down: pd.Series | None = None,
) -> pd.DataFrame:
    """Retest of a broken level, tracked independently per side.

    Parameters
    ----------
    close, high, low : pd.Series
        Price series on the same index.
    level_series : pd.Series
        Level to watch (a previous session high, a swing level...). May vary
        over time. With ``level_down`` it is only the level of upside breaks
        (e.g. ``range_breakout(...)["upper"]``).
    tolerance_atr : float, default 0.25
        Touch tolerance in ATR of the retest bar (0 during the ATR warm-up).
    within : int, default 10
        Maximum bars after the break to accept a retest.
    atr_period : int, default 14
        Wilder ATR period.
    level_down : pd.Series, optional
        Level of downside breaks (e.g. the channel's ``lower``). Default: the
        same ``level_series``. Pass it for channels: each side then watches
        its own boundary.

    Returns
    -------
    pd.DataFrame
        On retest bars: ``retest_up`` / ``retest_down`` (bool),
        ``retest_level`` (the broken level, frozen at the break bar) and
        ``break_idx`` (position of the break bar, -1 elsewhere). On break
        bars: ``break_up`` / ``break_down`` (bool). On the bar where a wait
        ends: ``end_up`` / ``end_down`` (``"retest"``, ``"failed"`` = close
        back beyond the level, ``"expired"`` = first bar past ``within`` or a
        new break of the same side; ``""`` elsewhere, see
        :data:`RETEST_OUTCOMES`) and ``end_up_idx`` / ``end_down_idx`` (its
        break bar, -1 elsewhere). A break with no end yet is still pending.
        Every column only depends on bars up to its own row (causal).

    Notes
    -----
    Break up at ``b``: ``close[b] > level[b]`` and NOT ``close[b-1] >
    level[b-1]`` (a run of closes above the level is one break; at the
    level's first defined bar a close above it is a break). The level
    ``L = level[b]`` is frozen for that side. Retest up at the first ``t`` in
    ``(b, b + within]`` with ``low[t] <= L + tol_t`` and ``close[t] > L``; a
    close below ``L`` first cancels it (failed breakout). Mirror for breaks
    down against ``level_down``.

    Each side has its own pending break, with its level frozen: a break on
    one side never replaces or cancels the wait of the other (only a close
    beyond its own frozen level does). With a single MOVING level shared by
    both sides (no ``level_down``) a break also needs the close beyond the
    previous bar's level: after a close above a Donchian top the top rises
    over the close on the next bar, and that jump of the level is not a
    break down (it used to replace the pending upside retest). With
    ``level_down`` each side's break is exactly a close beyond its own
    boundary (``range_breakout`` semantics).
    """
    validate_period(within, "within")
    validate_period(atr_period, "atr_period")
    check_non_negative(tolerance_atr, "tolerance_atr")
    close = as_float(close, "close")
    high = as_float(high, "high")
    low = as_float(low, "low")
    level_series = as_float(level_series, "level_series")
    check_aligned(close, high=high, low=low, level_series=level_series)
    if level_down is not None:
        level_down = as_float(level_down, "level_down")
        check_aligned(close, level_down=level_down)
    c, h, lo = to_np(close), to_np(high), to_np(low)
    lv_up = to_np(level_series)
    lv_dn = to_np(level_down) if level_down is not None else lv_up
    n = len(c)
    atr_v = atr_values(h, lo, c, atr_period)
    tol = np.where(np.isnan(atr_v), 0.0, tolerance_atr * atr_v)

    with np.errstate(invalid="ignore"):
        above = c > lv_up
        below = c < lv_dn
    prev_above = np.zeros(n, dtype=bool)
    prev_below = np.zeros(n, dtype=bool)
    prev_above[1:], prev_below[1:] = above[:-1], below[:-1]
    brk_up = above & ~prev_above
    brk_dn = below & ~prev_below
    if level_down is None and n > 1:
        # nivel compartido: el cierre debe cruzar también el nivel de la vela previa
        prev_lv = np.concatenate(([np.nan], lv_up[:-1]))
        with np.errstate(invalid="ignore"):
            brk_up &= ~(c <= prev_lv)
            brk_dn &= ~(c >= prev_lv)

    r_flag = {1: np.zeros(n, dtype=bool), -1: np.zeros(n, dtype=bool)}
    r_lvl = np.full(n, np.nan)
    r_idx = np.full(n, NO_POS, dtype=np.int64)
    e_out = {1: [""] * n, -1: [""] * n}
    e_idx = {1: np.full(n, NO_POS, dtype=np.int64), -1: np.full(n, NO_POS, dtype=np.int64)}
    pend: dict[int, tuple[int, float] | None] = {1: None, -1: None}
    for t in range(n):
        for sgn in (1, -1):
            cur = pend[sgn]
            if cur is None:
                continue
            b, lvl = cur
            if t - b > within:
                outcome = "expired"
            elif (c[t] < lvl) if sgn == 1 else (c[t] > lvl):
                outcome = "failed"
            elif (lo[t] <= lvl + tol[t] and c[t] > lvl) if sgn == 1 else (
                    h[t] >= lvl - tol[t] and c[t] < lvl):
                outcome = "retest"
                r_flag[sgn][t], r_lvl[t], r_idx[t] = True, lvl, b
            else:
                continue
            e_out[sgn][t], e_idx[sgn][t], pend[sgn] = outcome, b, None
        for sgn, flags, lv in ((1, brk_up, lv_up), (-1, brk_dn, lv_dn)):
            if flags[t]:
                old = pend[sgn]
                if old is not None:  # una ruptura nueva del mismo lado sustituye la espera
                    e_out[sgn][t], e_idx[sgn][t] = "expired", old[0]
                pend[sgn] = (t, float(lv[t]))
    return pd.DataFrame(
        {"retest_up": r_flag[1], "retest_down": r_flag[-1], "retest_level": r_lvl,
         "break_idx": r_idx, "break_up": brk_up, "break_down": brk_dn,
         "end_up": pd.array(e_out[1], dtype="str"), "end_up_idx": e_idx[1],
         "end_down": pd.array(e_out[-1], dtype="str"), "end_down_idx": e_idx[-1]},
        index=close.index,
    )


def consolidation(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    period: int = 20,
    max_range_atr: float = 2.0,
    atr_period: int = 14,
) -> pd.Series:
    """Narrow-range (consolidation) flag.

    ``True`` at ``t`` when ``max(high[t-period+1..t]) - min(low[...]) <=
    max_range_atr * ATR_t``. Warm-up: ``max(period - 1, atr_period)`` bars
    (``False`` while undefined).

    Returns
    -------
    pd.Series
        Bool series on the price index.
    """
    validate_period(period)
    validate_period(atr_period, "atr_period")
    check_non_negative(max_range_atr, "max_range_atr")
    high = as_float(high, "high")
    low = as_float(low, "low")
    close = as_float(close, "close")
    check_aligned(high, low=low, close=close)
    rng = (high.rolling(period).max() - low.rolling(period).min()).to_numpy()
    atr_v = atr_values(to_np(high), to_np(low), to_np(close), atr_period)
    with np.errstate(invalid="ignore"):
        flag = rng <= max_range_atr * atr_v
    return pd.Series(flag, index=high.index, name="consolidation")


def inside_range(high: pd.Series, low: pd.Series, period: int = 1) -> pd.Series:
    """Bar inside the range of the previous ``period`` bars.

    ``True`` when ``high[t] <= max(high[t-period..t-1])`` and
    ``low[t] >= min(low[t-period..t-1])``. ``period = 1`` is the classic
    inside bar. Warm-up: ``period`` bars (``False``).
    """
    validate_period(period)
    high = as_float(high, "high")
    low = as_float(low, "low")
    check_aligned(high, low=low)
    up = high.rolling(period).max().shift(1)
    dn = low.rolling(period).min().shift(1)
    flag = ((high <= up) & (low >= dn)).to_numpy(dtype=bool)
    return pd.Series(flag, index=high.index, name="inside_range")
