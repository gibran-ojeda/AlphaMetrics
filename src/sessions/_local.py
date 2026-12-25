"""Wall-clock helpers: UTC index -> local time arithmetic (DST aware)."""

from __future__ import annotations

from zoneinfo import ZoneInfo

import numpy as np
import numpy.typing as npt
import pandas as pd

from intraday._time import as_utc_index

SECONDS_PER_DAY = 86_400
# 1970-01-01 was a Thursday; Monday=0 -> weekday = (day + 3) % 7.
_EPOCH_WEEKDAY = 3


def check_sorted(index: pd.DatetimeIndex) -> None:
    """Raise if ``index`` is not sorted ascending (anchors need chronology)."""
    if not index.is_monotonic_increasing:
        raise ValueError("index must be sorted in ascending order")


def wall_seconds(index: pd.Index, tz: str) -> npt.NDArray[np.int64]:
    """Local wall-clock time as seconds since 1970-01-01T00:00 (zone-naive).

    ``index`` is normalised to UTC first (naive = UTC), then converted to the
    IANA zone ``tz``; the result is the clock reading on a wall in that zone,
    so every DST transition is honoured by the zone database.
    """
    local = as_utc_index(index).tz_convert(ZoneInfo(tz))
    return np.asarray(local.tz_localize(None).as_unit("s").asi8, dtype=np.int64)


def split_wall(wall: npt.NDArray[np.int64]) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    """Split wall seconds into (local day number, seconds since local midnight)."""
    return wall // SECONDS_PER_DAY, wall % SECONDS_PER_DAY


def weekday_of(day: npt.NDArray[np.int64]) -> npt.NDArray[np.int64]:
    """Weekday (Monday=0) of day numbers counted from 1970-01-01."""
    return (day + _EPOCH_WEEKDAY) % 7


def first_of_change(keys: npt.NDArray[np.int64]) -> npt.NDArray[np.bool_]:
    """True at position 0 and wherever ``keys`` differs from the previous value."""
    out = np.ones(len(keys), dtype=bool)
    if len(keys) > 1:
        out[1:] = keys[1:] != keys[:-1]
    return out
