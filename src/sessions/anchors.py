"""Calendar anchors (day / week / month), arbitrary anchors and weekend flag.

An *anchor* is a boolean Series, True on the FIRST BAR PRESENT of each period.
It is "first present", not "exactly at midnight": if the opening bar is missing
(exchange hiccup, gap) the next available bar becomes the anchor.

Index convention: a ``DatetimeIndex`` of bar open times; tz-aware indexes are
converted to UTC and naive ones are interpreted as UTC. The returned Series
keeps the index object that was passed in. The index must be sorted ascending.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import numpy.typing as npt
import pandas as pd

from intraday._time import as_utc_index
from sessions._local import (
    check_sorted,
    first_of_change,
    split_wall,
    wall_seconds,
    weekday_of,
)


_EPOCH = pd.Timestamp(0, tz="UTC")


def _shifted_wall(index: pd.Index, tz: str, offset_hours: float) -> npt.NDArray[np.int64]:
    """Wall seconds minus the day offset: the 'trading day' clock."""
    check_sorted(as_utc_index(index))
    wall = wall_seconds(index, tz)
    return wall - int(round(offset_hours * 3600))


def day_anchor(index: pd.Index, tz: str = "UTC", offset_hours: float = 0.0) -> pd.Series:
    """True on the first bar of each calendar day in zone ``tz``.

    Parameters
    ----------
    index : pd.DatetimeIndex
        Bar open times (UTC or naive-UTC), sorted ascending.
    tz : str, default "UTC"
        IANA zone whose local midnight delimits the day (``"America/New_York"``
        follows DST).
    offset_hours : float, default 0.0
        The day starts at local midnight PLUS this many hours (e.g. ``17`` for
        a trading day that rolls at 17:00 New York time).

    Returns
    -------
    pd.Series
        Boolean Series on ``index``.

    Raises
    ------
    ValueError
        If the index is not sorted.
    TypeError
        If ``index`` is not a ``DatetimeIndex``.

    Notes
    -----
    Day key = ``floor((local_wall_clock - offset) / 24h)``; the anchor is the
    first bar whose key differs from the previous bar's (and bar 0).
    """
    day, _ = split_wall(_shifted_wall(index, tz, offset_hours))
    return pd.Series(first_of_change(day), index=index, dtype=bool)


def week_anchor(
    index: pd.Index,
    tz: str = "UTC",
    offset_hours: float = 0.0,
    week_start: int = 0,
) -> pd.Series:
    """True on the first bar of each week in zone ``tz``.

    Parameters
    ----------
    index : pd.DatetimeIndex
        Bar open times, sorted ascending.
    tz : str, default "UTC"
        IANA zone of the week boundary.
    offset_hours : float, default 0.0
        Weeks start at local midnight PLUS this offset (as in :func:`day_anchor`).
    week_start : int, default 0
        First weekday of the week, Monday=0 ... Sunday=6.

    Returns
    -------
    pd.Series
        Boolean Series on ``index``.

    Raises
    ------
    ValueError
        If ``week_start`` is not in 0..6 or the index is unsorted.
    """
    if week_start not in range(7):
        raise ValueError(f"week_start must be in 0..6, got {week_start}")
    day, _ = split_wall(_shifted_wall(index, tz, offset_hours))
    # day 0 (1970-01-01) is a Thursday (weekday 3).
    week = (day + 3 - week_start) // 7
    return pd.Series(first_of_change(week), index=index, dtype=bool)


def month_anchor(index: pd.Index, tz: str = "UTC", offset_hours: float = 0.0) -> pd.Series:
    """True on the first bar of each calendar month in zone ``tz``.

    Parameters
    ----------
    index : pd.DatetimeIndex
        Bar open times, sorted ascending.
    tz : str, default "UTC"
        IANA zone of the month boundary.
    offset_hours : float, default 0.0
        Months start at local midnight of the 1st PLUS this offset.

    Returns
    -------
    pd.Series
        Boolean Series on ``index``.
    """
    shifted = _shifted_wall(index, tz, offset_hours)
    months = shifted.astype("datetime64[s]").astype("datetime64[M]").astype(np.int64)
    return pd.Series(first_of_change(months), index=index, dtype=bool)


def anchor_from_times(
    index: pd.Index,
    times: Iterable[pd.Timestamp | str],
    *,
    max_delay: pd.Timedelta | None = None,
) -> pd.Series:
    """Anchor on arbitrary instants (e.g. a swing low) for anchored VWAP.

    Each instant ``t`` marks the first bar of ``index`` whose open time is
    ``>= t``.

    Parameters
    ----------
    index : pd.DatetimeIndex
        Bar open times, sorted ascending.
    times : iterable of Timestamp or str
        Anchor instants. Naive values are interpreted as UTC. Order and
        duplicates do not matter.
    max_delay : pd.Timedelta, optional
        If given, an instant is dropped when the first bar at/after it opens
        more than ``max_delay`` later (it fell inside a data gap).

    Returns
    -------
    pd.Series
        Boolean Series on ``index``. Instants before the first bar or after
        the last bar are ignored (no anchor is invented: an anchored VWAP that
        starts before the data is not computable and stays NaN in
        ``vwap_bands``).
    """
    utc = as_utc_index(index)
    check_sorted(utc)
    out = np.zeros(len(utc), dtype=bool)
    stamps = [_to_utc_timestamp(t) for t in times]
    if len(utc) == 0 or not stamps:
        return pd.Series(out, index=index, dtype=bool)
    bars_us = np.asarray(utc.as_unit("us").asi8, dtype=np.int64)
    first_us = bars_us[0]
    for ts in stamps:
        t_us = int((ts - _EPOCH) // pd.Timedelta(microseconds=1))
        if t_us < first_us:
            continue
        pos = int(np.searchsorted(bars_us, t_us, side="left"))
        if pos >= len(bars_us):
            continue
        if max_delay is not None and (bars_us[pos] - t_us) > max_delay.total_seconds() * 1e6:
            continue
        out[pos] = True
    return pd.Series(out, index=index, dtype=bool)


def bars_since_anchor(anchor: pd.Series) -> pd.Series:
    """Bars elapsed since the last anchor: 0 on the anchor bar, 1 on the next...

    Parameters
    ----------
    anchor : pd.Series
        Boolean anchor Series (True on the first bar of each period).

    Returns
    -------
    pd.Series
        float64 counter on the same index. NaN before the first anchor.
    """
    flags = anchor.fillna(False).to_numpy(dtype=bool)
    pos = np.arange(len(flags), dtype=np.int64)
    last = np.maximum.accumulate(np.where(flags, pos, -1))
    out = np.where(last >= 0, pos - last, np.nan).astype("float64")
    return pd.Series(out, index=anchor.index, dtype="float64")


def is_weekend(index: pd.Index, tz: str = "UTC") -> pd.Series:
    """True on Saturday and Sunday (local weekday in zone ``tz``).

    Parameters
    ----------
    index : pd.DatetimeIndex
        Bar open times (UTC or naive-UTC).
    tz : str, default "UTC"
        IANA zone used to decide the weekday.

    Returns
    -------
    pd.Series
        Boolean Series on ``index``.
    """
    day, _ = split_wall(wall_seconds(index, tz))
    return pd.Series(weekday_of(day) >= 5, index=index, dtype=bool)


def _to_utc_timestamp(value: pd.Timestamp | str) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


__all__ = [
    "anchor_from_times",
    "bars_since_anchor",
    "day_anchor",
    "is_weekend",
    "month_anchor",
    "week_anchor",
]
