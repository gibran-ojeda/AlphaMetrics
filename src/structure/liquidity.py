"""Liquidity: stop sweeps of swing levels and equal highs / lows.

Liquidity sweep (high side; the low side mirrors it)
----------------------------------------------------
A level is any confirmed swing high (published at its confirmation bar)
whose pivot is at most ``lookback`` bars old when it is pierced. A level is
*pierced* at bar ``s`` when ``high[s] > level``. Then:

* ``close[s] < level`` -> sweep at ``s`` (wick through, close back inside);
* otherwise the level stays *pending* and a sweep is flagged at the first
  bar ``t`` in ``(s, s + reclaim_within]`` with ``close[t] < level``;
* if no close back inside happens by ``s + reclaim_within`` the level is
  considered broken (accepted above) and dropped without event.

Each level produces at most one event (swept or broken, then it is consumed).
The event is published at the bar that CONFIRMS it (the reclaim bar). If
several levels are swept on the same bar, the most extreme one (highest for
highs, lowest for lows) is reported. ``sweep_extreme_*`` is the extreme wick
between the pierce bar and the reclaim bar, a natural stop reference.

Equal highs / lows
------------------
When a swing high is confirmed at bar ``c`` it is compared with the earlier
confirmed swing highs whose pivot is within ``lookback`` bars of ``c`` (most
recent first). The first one with ``|L2 - L1| <= tolerance_atr * ATR_c``
and no high strictly between both pivots above ``max(L1, L2)`` forms an
equal-highs pair (double top: resting buy-stop liquidity above
``max(L1, L2)``). Mirror for lows with ``min``. Published at ``c``.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np
import pandas as pd

from core.smoothing import atr_values
from core.validation import validate_period
from structure._common import (
    NO_POS,
    BoolArray,
    FloatArray,
    IntArray,
    as_float,
    check_aligned,
    check_left_right,
    check_non_negative,
    labels_at,
    to_np,
)
from structure.swings import swing_arrays


class SweepResult(NamedTuple):
    """Output of :func:`sweep_levels`."""

    events: pd.DataFrame
    """One row per sweep: ``pos``, ``time``, ``side``, ``level`` (row of ``levels``),
    ``price``, ``origin``, ``extreme``, ``extreme_pos``."""
    levels: pd.DataFrame
    """The input levels plus their life: ``status``, ``pierce_pos``, ``end``,
    ``extreme``, ``extreme_pos``, ``merged_into``, ``kind_final``, ``expiry_final``."""
    pierced: pd.DataFrame
    """Per bar: ``pierce_high`` / ``pierce_low`` (a live level is pierced, or a
    pending one still beyond, on that bar)."""


_ACTIVE, _PENDING, _SWEPT, _BROKEN, _EXPIRED, _MERGED, _UNBORN = range(7)
_STATUS_NAMES = np.array(["active", "pending", "swept", "broken", "expired", "merged", "unborn"])


def _merge_key(value: object) -> str | None:
    if value is None or (isinstance(value, float) and np.isnan(value)) or value == "":
        return None
    return str(value)


def sweep_levels(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    levels: pd.DataFrame,
    reclaim_within: int = 1,
) -> SweepResult:
    """Sweeps of arbitrary liquidity levels, each with a birth and an expiry.

    The :func:`liquidity_sweep` rule generalised to any level (swings, equal
    highs / lows, previous-session extremes...). A level is live from bar
    ``birth`` (the bar where it becomes known) and can be pierced while
    ``t <= expiry``. Level above price (``side=+1``; ``-1`` mirrors it): pierced
    at ``s`` when ``high[s] > price``; a close back below at ``s`` or in the next
    ``reclaim_within`` bars is a sweep at that close, otherwise the level is
    broken. Each level gives at most one event; if several levels of a side
    are swept on the same bar the event reports the most extreme one (the
    first by row on ties) and all of them are consumed. Causal: bar ``t`` only
    uses levels born at ``<= t`` and prices ``<= t``.

    Parameters
    ----------
    high, low, close : pd.Series
        OHLC series on the same index.
    levels : pd.DataFrame
        One row per level: ``price`` (float), ``side`` (+1 above / -1 below),
        ``birth`` and ``expiry`` (int bar positions). Optional: ``origin``
        (int, where the level is drawn from; defaults to ``birth``), ``kind``
        (str label, default ``"level"``) and ``merge_into`` (str or None): a
        level whose ``merge_into`` is set is, at birth, merged into the oldest
        still-active level of the same side and exact price whose current kind
        equals ``merge_into``; the target takes this level's kind and the
        later expiry (e.g. an equal-highs level relabelling its swing).
    reclaim_within : int, default 1
        Extra bars allowed to close back inside after the pierce bar.

    Returns
    -------
    SweepResult
        ``events``, ``levels`` (input plus ``status`` in active / pending /
        swept / broken / expired / merged / unborn, ``pierce_pos`` (-1 if
        never), ``end`` (last live bar, -1 while live), ``extreme`` /
        ``extreme_pos`` (wick extreme from pierce to the end), ``merged_into``
        (row or -1), ``kind_final``, ``expiry_final``) and ``pierced``.

    Raises
    ------
    ValueError
        On missing columns, a ``side`` other than +1 / -1, negative ``birth``
        or an invalid ``reclaim_within``.
    """
    if not isinstance(reclaim_within, int) or reclaim_within < 0:
        raise ValueError(f"reclaim_within must be an integer >= 0, got {reclaim_within}")
    missing = {"price", "side", "birth", "expiry"} - set(levels.columns)
    if missing:
        raise ValueError(f"levels is missing columns: {sorted(missing)}")
    high = as_float(high, "high")
    low = as_float(low, "low")
    close = as_float(close, "close")
    check_aligned(high, low=low, close=close)
    h, lo, c = to_np(high), to_np(low), to_np(close)
    n = len(c)
    lv = levels.reset_index(drop=True)
    m = len(lv)
    price = lv["price"].to_numpy(dtype=np.float64)
    side = lv["side"].to_numpy(dtype=np.int64)
    birth = lv["birth"].to_numpy(dtype=np.int64)
    expiry = lv["expiry"].to_numpy(dtype=np.int64).copy()
    if m and not np.isin(side, (1, -1)).all():
        raise ValueError("side must be +1 or -1")
    if m and (birth < 0).any():
        raise ValueError("birth must be >= 0")
    origin = (lv["origin"].to_numpy(dtype=np.int64) if "origin" in lv.columns
              else birth.copy())
    kind = [str(k) for k in lv["kind"]] if "kind" in lv.columns else ["level"] * m
    merge = ([_merge_key(x) for x in lv["merge_into"]] if "merge_into" in lv.columns
             else [None] * m)

    status = np.full(m, _UNBORN, dtype=np.int64)
    end = np.full(m, NO_POS, dtype=np.int64)
    pierce_pos = np.full(m, NO_POS, dtype=np.int64)
    deadline = np.full(m, NO_POS, dtype=np.int64)
    extreme = np.full(m, np.nan)
    extreme_pos = np.full(m, NO_POS, dtype=np.int64)
    merged_into = np.full(m, NO_POS, dtype=np.int64)
    pierce = np.zeros((2, n), dtype=bool)
    ev_pos: list[int] = []
    ev_side: list[int] = []
    ev_row: list[int] = []
    births: dict[int, list[int]] = {}
    for r in np.argsort(birth, kind="stable").tolist():
        if birth[r] < n:
            births.setdefault(int(birth[r]), []).append(r)
    live: list[int] = []
    for t in range(n):
        for r in births.get(t, ()):
            key = merge[r]
            if key is not None:
                twin = next((x for x in live if status[x] == _ACTIVE and side[x] == side[r]
                             and price[x] == price[r] and kind[x] == key), None)
                if twin is not None:
                    kind[twin] = kind[r]
                    expiry[twin] = max(expiry[twin], expiry[r])
                    status[r], merged_into[r], end[r] = _MERGED, twin, t
                    continue
            status[r] = _ACTIVE
            live.append(r)
        hits: dict[int, list[int]] = {1: [], -1: []}
        ct = c[t]
        for r in live:
            sd = int(side[r])
            if status[r] == _ACTIVE and t > expiry[r]:
                status[r], end[r] = _EXPIRED, t - 1
                continue
            ext = h[t] if sd == 1 else lo[t]
            finite = bool(np.isfinite(ext))
            inside = bool(np.isfinite(ct)) and (ct - price[r]) * sd < 0
            row = 0 if sd == 1 else 1
            if status[r] == _PENDING:
                if finite:
                    pierce[row, t] = True
                    if (ext - extreme[r]) * sd > 0:
                        extreme[r], extreme_pos[r] = ext, t
                if inside:
                    hits[sd].append(r)
                elif t >= deadline[r]:
                    status[r], end[r] = _BROKEN, t
            elif finite and (ext - price[r]) * sd > 0:
                pierce[row, t] = True
                pierce_pos[r], extreme[r], extreme_pos[r] = t, ext, t
                if inside:
                    hits[sd].append(r)
                elif reclaim_within > 0:
                    status[r], deadline[r] = _PENDING, t + reclaim_within
                else:
                    status[r], end[r] = _BROKEN, t
        for sd, group in hits.items():
            if not group:
                continue
            best = max(group, key=lambda x: price[x] * sd)
            for r in group:
                status[r], end[r] = _SWEPT, t
            ev_pos.append(t)
            ev_side.append(sd)
            ev_row.append(best)
        live = [r for r in live if status[r] in (_ACTIVE, _PENDING)]

    pos = np.asarray(ev_pos, dtype=np.int64)
    rows = np.asarray(ev_row, dtype=np.int64)
    events = pd.DataFrame(
        {
            "pos": pos,
            "time": labels_at(high.index, pos),
            "side": np.asarray(ev_side, dtype=np.int64),
            "level": rows,
            "price": price[rows],
            "origin": origin[rows],
            "extreme": extreme[rows],
            "extreme_pos": extreme_pos[rows],
        }
    )
    out = lv.copy()
    out["status"] = pd.Series(_STATUS_NAMES[status], dtype="str")
    out["pierce_pos"] = pierce_pos
    out["end"] = end
    out["extreme"] = extreme
    out["extreme_pos"] = extreme_pos
    out["merged_into"] = merged_into
    out["kind_final"] = pd.Series(kind, dtype="str")
    out["expiry_final"] = expiry
    pierced = pd.DataFrame({"pierce_high": pierce[0], "pierce_low": pierce[1]},
                           index=high.index)
    return SweepResult(events=events, levels=out, pierced=pierced)


def liquidity_sweep(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    left: int = 3,
    right: int = 3,
    lookback: int = 50,
    reclaim_within: int = 1,
) -> pd.DataFrame:
    """Detect liquidity sweeps of confirmed swing highs / lows.

    Parameters
    ----------
    high, low, close : pd.Series
        OHLC series on the same index.
    left, right : int, default 3
        Swing window defining the levels.
    lookback : int, default 50
        Maximum age in bars (pierce bar minus pivot bar) of a sweepable level.
    reclaim_within : int, default 1
        Extra bars allowed to close back inside after the pierce bar
        (0 = the piercing bar itself must close back inside).

    Returns
    -------
    pd.DataFrame
        ``sweep_high`` / ``sweep_low`` (bool, at the confirmation bar),
        ``swept_level_high`` / ``swept_level_low`` (level price),
        ``swept_idx_high`` / ``swept_idx_low`` (pivot position of the level,
        -1 if none) and ``sweep_extreme_high`` / ``sweep_extreme_low`` (wick
        extreme from pierce to reclaim). Columns are split by side because
        an outside bar can sweep both sides at once.

    Raises
    ------
    ValueError
        On invalid parameters or misaligned inputs.

    Notes
    -----
    See the module docstring for the exact rule. Warm-up: ``left + right``
    bars (first confirmed swing). A thin wrapper over :func:`sweep_levels`
    with the confirmed swings as levels (born at confirmation, expiring
    ``lookback`` bars after the pivot).
    """
    check_left_right(left, right)
    validate_period(lookback, "lookback")
    if not isinstance(reclaim_within, int) or reclaim_within < 0:
        raise ValueError(f"reclaim_within must be an integer >= 0, got {reclaim_within}")
    high = as_float(high, "high")
    low = as_float(low, "low")
    close = as_float(close, "close")
    check_aligned(high, low=low, close=close)
    sw = swing_arrays(to_np(high), to_np(low), left, right)
    conf = [np.flatnonzero(sw.sh_mask), np.flatnonzero(sw.sl_mask)]
    pivots = np.concatenate([sw.sh_idx[conf[0]], sw.sl_idx[conf[1]]])
    levels = pd.DataFrame(
        {
            "price": np.concatenate([sw.sh_price[conf[0]], sw.sl_price[conf[1]]]),
            "side": np.repeat(np.array([1, -1], dtype=np.int64), [conf[0].size, conf[1].size]),
            "birth": np.concatenate(conf),
            "expiry": pivots + lookback,
            "origin": pivots,
        }
    )
    ev = sweep_levels(high, low, close, levels, reclaim_within).events
    n = len(high)
    cols: dict[str, np.ndarray] = {}
    for sd, name in ((1, "high"), (-1, "low")):
        e = ev[ev["side"] == sd]
        at = e["pos"].to_numpy(dtype=np.int64)
        flag = np.zeros(n, dtype=bool)
        lvl = np.full(n, np.nan)
        idx = np.full(n, NO_POS, dtype=np.int64)
        ext = np.full(n, np.nan)
        flag[at] = True
        lvl[at] = e["price"].to_numpy(dtype=np.float64)
        idx[at] = e["origin"].to_numpy(dtype=np.int64)
        ext[at] = e["extreme"].to_numpy(dtype=np.float64)
        cols |= {f"sweep_{name}": flag, f"swept_level_{name}": lvl,
                 f"swept_idx_{name}": idx, f"sweep_extreme_{name}": ext}
    order = ["sweep_high", "swept_level_high", "swept_idx_high", "sweep_extreme_high",
             "sweep_low", "swept_level_low", "swept_idx_low", "sweep_extreme_low"]
    return pd.DataFrame({k: cols[k] for k in order}, index=high.index)


def _equal_side(
    ext: FloatArray,
    mask: BoolArray,
    price: FloatArray,
    idx: IntArray,
    tol: FloatArray,
    lookback: int,
    sign: float,
) -> tuple[BoolArray, FloatArray, IntArray, IntArray]:
    n = len(ext)
    ev = np.zeros(n, dtype=bool)
    lvl = np.full(n, np.nan)
    first = np.full(n, NO_POS, dtype=np.int64)
    second = np.full(n, NO_POS, dtype=np.int64)
    e = sign * ext
    seen: list[tuple[float, int]] = []
    for c in np.flatnonzero(mask):
        l2 = sign * float(price[c])
        p2 = int(idx[c])
        tc = tol[c]
        if not np.isnan(tc):
            for l1, p1 in reversed(seen):
                if c - p1 > lookback:
                    break
                top = max(l1, l2)
                if abs(l2 - l1) <= tc:
                    between = e[p1 + 1 : p2]
                    between = between[~np.isnan(between)]
                    if between.size == 0 or not between.max() > top:
                        ev[c] = True
                        lvl[c] = sign * top
                        first[c] = p1
                        second[c] = p2
                        break
        seen.append((l2, p2))
    return ev, lvl, first, second


def _equal(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    left: int,
    right: int,
    tolerance_atr: float,
    atr_period: int,
    lookback: int,
    want_high: bool,
) -> pd.DataFrame:
    check_left_right(left, right)
    check_non_negative(tolerance_atr, "tolerance_atr")
    validate_period(atr_period, "atr_period")
    validate_period(lookback, "lookback")
    high = as_float(high, "high")
    low = as_float(low, "low")
    close = as_float(close, "close")
    check_aligned(high, low=low, close=close)
    h, lo, c = to_np(high), to_np(low), to_np(close)
    sw = swing_arrays(h, lo, left, right)
    tol = tolerance_atr * atr_values(h, lo, c, atr_period)
    with np.errstate(invalid="ignore"):
        if want_high:
            ev, lvl, first, second = _equal_side(
                h, sw.sh_mask, sw.sh_price, sw.sh_idx, tol, lookback, 1.0
            )
            name = "equal_high"
        else:
            ev, lvl, first, second = _equal_side(
                lo, sw.sl_mask, sw.sl_price, sw.sl_idx, tol, lookback, -1.0
            )
            name = "equal_low"
    return pd.DataFrame(
        {name: ev, "level": lvl, "first_idx": first, "second_idx": second}, index=high.index
    )


def equal_highs(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    left: int = 3,
    right: int = 3,
    tolerance_atr: float = 0.1,
    atr_period: int = 14,
    lookback: int = 50,
) -> pd.DataFrame:
    """Equal highs (double tops) between confirmed swing highs.

    Parameters
    ----------
    high, low, close : pd.Series
        OHLC series (close is used for the ATR tolerance).
    left, right : int, default 3
        Swing window.
    tolerance_atr : float, default 0.1
        Maximum price difference between both tops, in ATR of the
        confirmation bar.
    atr_period : int, default 14
        Wilder ATR period.
    lookback : int, default 50
        Maximum distance in bars from the confirmation bar to the first top.

    Returns
    -------
    pd.DataFrame
        ``equal_high`` (bool, at the confirmation bar of the second top),
        ``level`` (``max`` of both tops: where the liquidity rests),
        ``first_idx`` / ``second_idx`` (pivot positions, -1 if none).

    Notes
    -----
    Warm-up: ``max(left + right, atr_period)`` bars (no events while the ATR
    is NaN).
    """
    return _equal(high, low, close, left, right, tolerance_atr, atr_period, lookback, True)


def equal_lows(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    left: int = 3,
    right: int = 3,
    tolerance_atr: float = 0.1,
    atr_period: int = 14,
    lookback: int = 50,
) -> pd.DataFrame:
    """Equal lows (double bottoms); mirror of :func:`equal_highs`.

    Returns
    -------
    pd.DataFrame
        ``equal_low`` (bool), ``level`` (``min`` of both bottoms),
        ``first_idx`` / ``second_idx``.
    """
    return _equal(high, low, close, left, right, tolerance_atr, atr_period, lookback, False)
