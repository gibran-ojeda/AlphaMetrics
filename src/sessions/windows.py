"""Trading-session windows (Tokyo, London, New York, COMEX, ICT killzones).

Windows are defined in the LOCAL time of their venue, so the UTC hours move
with daylight saving time on their own (London switches the last Sunday of
March/October; New York the second Sunday of March and the first Sunday of
November: for ~3 weeks a year the London/New York offset is 4h instead of 5h).

Sources / conventions
---------------------
* Tokyo 09:00-18:00 JST: cash open 09:00 JST; 18:00 is used as the end of the
  "Asian day" window (the TSE closes at 15:30 since Nov-2024; the window is a
  liquidity convention, not an exchange schedule). Japan has no DST.
* London 08:00-16:30 Europe/London: LSE continuous trading hours.
* New York 09:30-16:00 America/New_York: NYSE/Nasdaq regular session.
* New York futures/metals ("ny_comex") 08:20-13:30 America/New_York: COMEX
  gold/silver open-outcry-era regular hours, still the reference liquidity
  window for metals.
* Killzones follow the usual ICT definitions, in New York time: Asian
  20:00-00:00, London 02:00-05:00, New York AM 07:00-10:00, London close
  10:00-12:00, New York PM 13:30-16:00. They are conventions; adjust with
  ``dataclasses.replace`` if you use other boundaries.

Windows are half-open ``[start, end)`` and, by default, only open Monday to
Friday (local weekday). Build a :class:`SessionSpec` with
``weekdays=(0, 1, 2, 3, 4, 5, 6)`` for 24/7 use. The Asian killzone opens
Sunday to Thursday evening (it belongs to the weekday it opens on).
"""

from __future__ import annotations

from datetime import time

import numpy as np
import numpy.typing as npt
import pandas as pd

from intraday._time import as_utc_index
from sessions._local import (
    SECONDS_PER_DAY,
    check_sorted,
    first_of_change,
    split_wall,
    wall_seconds,
    weekday_of,
)
from sessions.types import SessionSpec

SESSIONS: dict[str, SessionSpec] = {
    "tokyo": SessionSpec("tokyo", "Asia/Tokyo", time(9, 0), time(18, 0)),
    "london": SessionSpec("london", "Europe/London", time(8, 0), time(16, 30)),
    "new_york": SessionSpec("new_york", "America/New_York", time(9, 30), time(16, 0)),
    "ny_comex": SessionSpec("ny_comex", "America/New_York", time(8, 20), time(13, 30)),
}

KILLZONES: dict[str, SessionSpec] = {
    "asian_kz": SessionSpec(
        "asian_kz", "America/New_York", time(20, 0), time(0, 0), weekdays=(6, 0, 1, 2, 3)
    ),
    "london_kz": SessionSpec("london_kz", "America/New_York", time(2, 0), time(5, 0)),
    "ny_am_kz": SessionSpec("ny_am_kz", "America/New_York", time(7, 0), time(10, 0)),
    "london_close_kz": SessionSpec(
        "london_close_kz", "America/New_York", time(10, 0), time(12, 0)
    ),
    "ny_pm_kz": SessionSpec("ny_pm_kz", "America/New_York", time(13, 30), time(16, 0)),
}


def get_session(session: str | SessionSpec) -> SessionSpec:
    """Resolve a session name (from :data:`SESSIONS` or :data:`KILLZONES`) or pass a spec through.

    Raises
    ------
    KeyError
        If the name is unknown.
    """
    if isinstance(session, SessionSpec):
        return session
    key = session.lower()
    if key in SESSIONS:
        return SESSIONS[key]
    if key in KILLZONES:
        return KILLZONES[key]
    known = sorted([*SESSIONS, *KILLZONES])
    raise KeyError(f"unknown session {session!r}; known: {known}")


def _frame(
    index: pd.Index, spec: SessionSpec
) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    """Return (inside, session_day, seconds_since_open) for every bar."""
    check_sorted(as_utc_index(index))
    day, sod = split_wall(wall_seconds(index, spec.tz))
    start, end = spec.start_seconds, spec.end_seconds
    allowed = np.asarray(spec.weekdays, dtype=np.int64)
    if not spec.crosses_midnight:
        inside = (sod >= start) & (sod < end)
        session_day = day
        since = sod - start
    else:
        late = sod >= start  # evening part: belongs to today's session
        early = sod < end  # after-midnight part: belongs to yesterday's session
        inside = late | early
        session_day = np.where(late, day, day - 1)
        since = np.where(late, sod - start, sod + SECONDS_PER_DAY - start)
    inside = inside & np.isin(weekday_of(session_day), allowed)
    return inside, np.asarray(session_day, dtype=np.int64), np.asarray(since, dtype=np.int64)


def session_mask(index: pd.Index, session: str | SessionSpec) -> pd.Series:
    """True when the bar's open time lies inside the session window.

    Parameters
    ----------
    index : pd.DatetimeIndex
        Bar open times (UTC or naive-UTC), sorted ascending.
    session : str or SessionSpec
        Key of :data:`SESSIONS` / :data:`KILLZONES` or a custom spec.

    Returns
    -------
    pd.Series
        Boolean Series on ``index``. The window is ``[start, end)`` in the
        venue's local time; DST is handled by the zone database.
    """
    spec = get_session(session)
    inside, _, _ = _frame(index, spec)
    return pd.Series(inside, index=index, dtype=bool)


def session_anchor(index: pd.Index, session: str | SessionSpec) -> pd.Series:
    """True on the first bar PRESENT of each session occurrence.

    The anchor is the first bar inside the window, so it is still found when
    the exact opening bar is missing. Feed it to ``vwap_bands`` / ``opening_range``.

    Parameters
    ----------
    index : pd.DatetimeIndex
        Bar open times, sorted ascending.
    session : str or SessionSpec
        Session name or spec.

    Returns
    -------
    pd.Series
        Boolean Series on ``index``.
    """
    spec = get_session(session)
    inside, session_day, _ = _frame(index, spec)
    out = np.zeros(len(inside), dtype=bool)
    pos = np.flatnonzero(inside)
    if pos.size:
        out[pos[first_of_change(session_day[pos])]] = True
    return pd.Series(out, index=index, dtype=bool)


def session_id(index: pd.Index, session: str | SessionSpec) -> pd.Series:
    """Sequential session number: 0 for the first session in ``index``, 1, 2...

    Parameters
    ----------
    index : pd.DatetimeIndex
        Bar open times, sorted ascending.
    session : str or SessionSpec
        Session name or spec.

    Returns
    -------
    pd.Series
        int64 Series; ``-1`` for bars outside any session. Ids are relative to
        the index passed in (they count occurrences present in it) and are
        stable when the index is extended at the end.
    """
    spec = get_session(session)
    inside, session_day, _ = _frame(index, spec)
    ids = np.full(len(inside), -1, dtype=np.int64)
    pos = np.flatnonzero(inside)
    if pos.size:
        ids[pos] = np.cumsum(first_of_change(session_day[pos])) - 1
    return pd.Series(ids, index=index, dtype="int64")


def in_session_minutes(index: pd.Index, session: str | SessionSpec) -> pd.Series:
    """Minutes elapsed since the session opened (local wall-clock), NaN outside.

    Parameters
    ----------
    index : pd.DatetimeIndex
        Bar open times, sorted ascending.
    session : str or SessionSpec
        Session name or spec.

    Returns
    -------
    pd.Series
        float64: ``0.0`` at the exact opening time (even if that bar is
        missing, later bars keep counting from it), NaN outside the window.
    """
    spec = get_session(session)
    inside, _, since = _frame(index, spec)
    out = np.where(inside, since / 60.0, np.nan)
    return pd.Series(out, index=index, dtype="float64")


def session_overlap(
    index: pd.Index, session_a: str | SessionSpec, session_b: str | SessionSpec
) -> pd.Series:
    """True where both sessions are open (e.g. ``"london"`` and ``"new_york"``).

    Returns
    -------
    pd.Series
        Boolean Series on ``index``. Because each window follows its own local
        clock, the UTC overlap changes by an hour during the weeks where US and
        UK daylight saving time are out of step.
    """
    both = session_mask(index, session_a).to_numpy() & session_mask(index, session_b).to_numpy()
    return pd.Series(both, index=index, dtype=bool)


__all__ = [
    "KILLZONES",
    "SESSIONS",
    "get_session",
    "in_session_minutes",
    "session_anchor",
    "session_id",
    "session_mask",
    "session_overlap",
]
