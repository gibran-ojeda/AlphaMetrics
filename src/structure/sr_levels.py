"""Support / resistance levels by clustering confirmed swing points.

Snapshot computed with every bar available (data <= last bar):

1. take the swing highs AND lows (:func:`structure.swing_points`)
   confirmed by the last bar whose pivot lies in the last ``lookback`` bars;
2. tolerance ``tol = tolerance_atr * ATR_last`` (Wilder ATR of the last bar);
3. sort the swing prices and cluster greedily: a price joins the current
   cluster while ``price - cluster_min <= tol`` (so a cluster is never wider
   than ``tol``; no chaining drift);
4. keep clusters with at least ``min_touches`` swings. Level price = mean of
   the swing prices in the cluster.

``type`` is relative to the last close: ``"resistance"`` above it,
``"support"`` at or below it. Without a valid ATR (series shorter than
``atr_period + 1``) the table is empty. Calling it on ``df[:k]`` gives the
levels a strategy could have seen at bar ``k - 1``; :func:`sr_levels_causal`
gives all those snapshots in one pass (one per swing confirmation).
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from core.smoothing import atr_values
from core.validation import validate_period
from structure._common import (
    as_float,
    check_aligned,
    check_left_right,
    check_non_negative,
    labels_at,
    to_np,
)
from structure.swings import swing_arrays
from structure.types import NearestLevels

def sr_levels(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    left: int = 3,
    right: int = 3,
    tolerance_atr: float = 0.5,
    min_touches: int = 2,
    lookback: int = 500,
    atr_period: int = 14,
) -> pd.DataFrame:
    """Support / resistance table from clustered swing points.

    Parameters
    ----------
    high, low, close : pd.Series
        OHLC series on the same index.
    left, right : int, default 3
        Swing window.
    tolerance_atr : float, default 0.5
        Maximum cluster width in ATR of the last bar.
    min_touches : int, default 2
        Minimum number of swings in a cluster.
    lookback : int, default 500
        Only pivots within the last ``lookback`` bars are used.
    atr_period : int, default 14
        Wilder ATR period.

    Returns
    -------
    pd.DataFrame
        One row per level, sorted by ``price``: ``price``, ``n_touches``,
        ``n_highs`` / ``n_lows`` (swing kinds in the cluster),
        ``first_touch`` / ``last_touch`` (pivot positions) and their labels
        ``first_time`` / ``last_time``, ``type`` ("support"/"resistance") and
        ``distance_atr`` ((price - last close) / ATR, signed). ``attrs``
        holds ``atr`` and ``close`` of the last bar.
    """
    check_left_right(left, right)
    check_non_negative(tolerance_atr, "tolerance_atr")
    validate_period(min_touches, "min_touches")
    validate_period(lookback, "lookback")
    validate_period(atr_period, "atr_period")
    high = as_float(high, "high")
    low = as_float(low, "low")
    close = as_float(close, "close")
    check_aligned(high, low=low, close=close)
    h, lo, c = to_np(high), to_np(low), to_np(close)
    n = len(h)
    atr_last = float(atr_values(h, lo, c, atr_period)[-1]) if n else np.nan
    last_close = float(c[-1]) if n else np.nan

    sw = swing_arrays(h, lo, left, right)
    prices = np.concatenate([sw.sh_price[sw.sh_mask], sw.sl_price[sw.sl_mask]])
    pivots = np.concatenate([sw.sh_idx[sw.sh_mask], sw.sl_idx[sw.sl_mask]])
    is_high = np.concatenate(
        [np.ones(int(sw.sh_mask.sum()), dtype=bool), np.zeros(int(sw.sl_mask.sum()), dtype=bool)]
    )
    recent = pivots >= n - lookback
    prices, pivots, is_high = prices[recent], pivots[recent], is_high[recent]

    rows: list[tuple[float, int, int, int, int, int]] = []
    if np.isfinite(atr_last) and prices.size:
        rows = _cluster(prices, pivots, is_high, tolerance_atr * atr_last, min_touches)

    price = np.array([r[0] for r in rows], dtype=np.float64)
    first = np.array([r[4] for r in rows], dtype=np.int64)
    last = np.array([r[5] for r in rows], dtype=np.int64)
    with np.errstate(invalid="ignore", divide="ignore"):
        dist = (price - last_close) / atr_last if atr_last > 0 else np.full(len(rows), np.nan)
    out = pd.DataFrame(
        {
            "price": price,
            "n_touches": np.array([r[1] for r in rows], dtype=np.int64),
            "n_highs": np.array([r[2] for r in rows], dtype=np.int64),
            "n_lows": np.array([r[3] for r in rows], dtype=np.int64),
            "first_touch": first,
            "last_touch": last,
            "first_time": labels_at(high.index, first),
            "last_time": labels_at(high.index, last),
            "type": pd.Series(
                np.where(price > last_close, "resistance", "support"), dtype="str"
            ),
            "distance_atr": dist,
        }
    )
    out.attrs["atr"] = atr_last
    out.attrs["close"] = last_close
    return out


def _cluster(
    prices: np.ndarray, pivots: np.ndarray, is_high: np.ndarray, tol: float, min_touches: int,
) -> list[tuple[float, int, int, int, int, int]]:
    """Greedy clustering of sorted swing prices (see the module rule)."""
    rows: list[tuple[float, int, int, int, int, int]] = []
    order = np.lexsort((pivots, prices))
    prices, pivots, is_high = prices[order], pivots[order], is_high[order]
    start = 0
    for i in range(1, prices.size + 1):
        if i == prices.size or prices[i] - prices[start] > tol:
            if i - start >= min_touches:
                members = slice(start, i)
                rows.append(
                    (
                        float(prices[members].mean()),
                        i - start,
                        int(is_high[members].sum()),
                        int((~is_high[members]).sum()),
                        int(pivots[members].min()),
                        int(pivots[members].max()),
                    )
                )
            start = i
    return rows


def sr_levels_causal(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    left: int = 3,
    right: int = 3,
    tolerance_atr: float = 0.5,
    min_touches: int = 2,
    lookback: int = 500,
    atr_period: int = 14,
) -> pd.DataFrame:
    """:func:`sr_levels` as it could be known at every swing confirmation (causal).

    The set of touches only changes when a swing is confirmed, so the table is
    rebuilt at each confirmation bar ``c`` with exactly the rule of
    :func:`sr_levels` and data ``<= c`` (ATR of ``c``, swings confirmed by
    ``c`` with pivot in the last ``lookback`` bars). That snapshot holds until
    the next confirmation. The rows with ``asof == c`` equal
    ``sr_levels(high[:c + 1], low[:c + 1], close[:c + 1], ...)``.

    Parameters
    ----------
    high, low, close : pd.Series
        OHLC series on the same index.
    left, right, tolerance_atr, min_touches, lookback, atr_period
        As in :func:`sr_levels`.

    Returns
    -------
    pd.DataFrame
        Long format, one row per level per snapshot, sorted by ``asof`` then
        ``price``: ``asof`` (int position of the confirmation bar),
        ``asof_time`` (its label), ``price``, ``n_touches``, ``n_highs``,
        ``n_lows``, ``first_touch``, ``last_touch`` (pivot positions) and
        ``tolerance`` (absolute cluster width, ``tolerance_atr * ATR(asof)``).
        Confirmation bars without a valid ATR give no snapshot; a snapshot
        without clusters gives no rows (use the confirmation bars of
        :func:`swing_points` to tell "no levels" from "no snapshot").
    """
    check_left_right(left, right)
    check_non_negative(tolerance_atr, "tolerance_atr")
    validate_period(min_touches, "min_touches")
    validate_period(lookback, "lookback")
    validate_period(atr_period, "atr_period")
    high = as_float(high, "high")
    low = as_float(low, "low")
    close = as_float(close, "close")
    check_aligned(high, low=low, close=close)
    h, lo, c = to_np(high), to_np(low), to_np(close)
    atr = atr_values(h, lo, c, atr_period) if len(h) else np.empty(0)

    sw = swing_arrays(h, lo, left, right)
    conf = np.concatenate([np.flatnonzero(sw.sh_mask), np.flatnonzero(sw.sl_mask)])
    prices = np.concatenate([sw.sh_price[sw.sh_mask], sw.sl_price[sw.sl_mask]])
    pivots = np.concatenate([sw.sh_idx[sw.sh_mask], sw.sl_idx[sw.sl_mask]])
    is_high = np.concatenate(
        [np.ones(int(sw.sh_mask.sum()), dtype=bool), np.zeros(int(sw.sl_mask.sum()), dtype=bool)]
    )
    asof: list[int] = []
    tols: list[float] = []
    rows: list[tuple[float, int, int, int, int, int]] = []
    for bar in np.unique(conf).tolist():
        a = float(atr[bar])
        if not np.isfinite(a):
            continue
        keep = (conf <= bar) & (pivots >= bar + 1 - lookback)
        tol = tolerance_atr * a
        found = _cluster(prices[keep], pivots[keep], is_high[keep], tol, min_touches)
        rows.extend(found)
        asof.extend([int(bar)] * len(found))
        tols.extend([tol] * len(found))
    pos = np.asarray(asof, dtype=np.int64)
    return pd.DataFrame(
        {
            "asof": pos,
            "asof_time": labels_at(high.index, pos),
            "price": np.array([r[0] for r in rows], dtype=np.float64),
            "n_touches": np.array([r[1] for r in rows], dtype=np.int64),
            "n_highs": np.array([r[2] for r in rows], dtype=np.int64),
            "n_lows": np.array([r[3] for r in rows], dtype=np.int64),
            "first_touch": np.array([r[4] for r in rows], dtype=np.int64),
            "last_touch": np.array([r[5] for r in rows], dtype=np.int64),
            "tolerance": np.asarray(tols, dtype=np.float64),
        }
    )


def nearest_levels(
    price: float,
    levels: pd.DataFrame | Sequence[float],
    atr: float | None = None,
) -> NearestLevels:
    """Closest support (``<= price``) and resistance (``> price``).

    Parameters
    ----------
    price : float
        Reference price (e.g. last close).
    levels : pd.DataFrame or sequence of float
        Output of :func:`sr_levels` (its ``price`` column is used) or any
        list of level prices. NaN levels are ignored.
    atr : float, optional
        ATR used to express distances. Defaults to ``levels.attrs["atr"]``
        when ``levels`` comes from :func:`sr_levels`.

    Returns
    -------
    NearestLevels
        Support, resistance and their distances in ATR (NaN when missing).
    """
    if isinstance(levels, pd.DataFrame):
        if "price" not in levels.columns:
            raise ValueError("levels DataFrame must have a 'price' column")
        values = levels["price"].to_numpy(dtype=np.float64)
        if atr is None:
            atr = float(levels.attrs.get("atr", np.nan))
    else:
        values = np.asarray(list(levels), dtype=np.float64)
    values = values[np.isfinite(values)]
    below = values[values <= price]
    above = values[values > price]
    sup = float(below.max()) if below.size else np.nan
    res = float(above.min()) if above.size else np.nan
    a = np.nan if atr is None or not np.isfinite(atr) or atr <= 0 else float(atr)
    return NearestLevels(
        price=float(price),
        support=sup,
        resistance=res,
        support_distance_atr=(price - sup) / a,
        resistance_distance_atr=(res - price) / a,
    )
