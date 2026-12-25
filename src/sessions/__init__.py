"""Session anchors and windows for 24/7 markets.

Everything works on a ``DatetimeIndex`` of bar OPEN times. tz-aware indexes are
converted to UTC and naive ones are interpreted as UTC; local-time logic uses
``zoneinfo`` so daylight saving time is handled by the IANA database.
Anchors are boolean Series (True on the first bar present of each period) and
plug directly into ``vwap_bands`` and ``opening_range``.
"""

from __future__ import annotations

from sessions.anchors import (
    anchor_from_times,
    bars_since_anchor,
    day_anchor,
    is_weekend,
    month_anchor,
    week_anchor,
)
from sessions.types import SessionSpec
from sessions.windows import (
    KILLZONES,
    SESSIONS,
    get_session,
    in_session_minutes,
    session_anchor,
    session_id,
    session_mask,
    session_overlap,
)

__all__ = [
    "KILLZONES",
    "SESSIONS",
    "SessionSpec",
    "anchor_from_times",
    "bars_since_anchor",
    "day_anchor",
    "get_session",
    "in_session_minutes",
    "is_weekend",
    "month_anchor",
    "session_anchor",
    "session_id",
    "session_mask",
    "session_overlap",
    "week_anchor",
]
