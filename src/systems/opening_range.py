"""Opening Range (ORB systems).

The opening range is the [high, low] of the first ``minutes`` of a session.
The session start is data-driven: an ``anchor`` boolean series marks the
first bar of each session (calendar knowledge lives with the caller).

No look-ahead: bars INSIDE the opening-range window report NaN — the
completed range is only exposed on bars at or after ``anchor + minutes``
(``or_complete=True``), because only then is the window fully in the past.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from core.validation import validate_ohlcv, validate_period


def opening_range(df: pd.DataFrame, anchor: pd.Series, minutes: int) -> pd.DataFrame:
    """Compute per-session opening range over 1-minute bars.

    Parameters
    ----------
    df : pd.DataFrame
        1m OHLCV with a DatetimeIndex (volume optional).
    anchor : pd.Series
        Boolean series aligned to ``df.index``; ``True`` marks the first bar
        of each session. Its timestamp defines the window start.
    minutes : int
        Opening-range duration in minutes.

    Returns
    -------
    pd.DataFrame
        Columns ``or_high``, ``or_low``, ``or_mid``, ``or_range_pct``
        (NaN until the window has elapsed) and ``or_complete`` (bool).
        Bars before the first anchor are all-NaN / False.
    """
    validate_period(minutes, "minutes")
    df = validate_ohlcv(df, require_volume=False)
    if not anchor.index.equals(df.index):
        raise ValueError("anchor index must match df index")

    group = anchor.astype(bool).cumsum()
    ts = df.index.to_series()
    session_start = ts.groupby(group).transform("first")
    offset_min = (ts - session_start).dt.total_seconds() / 60.0

    in_session = group > 0
    in_or = in_session & (offset_min < minutes)

    or_high_final = df["high"].where(in_or).groupby(group).transform("max")
    or_low_final = df["low"].where(in_or).groupby(group).transform("min")
    has_or_bars = df["high"].where(in_or).groupby(group).transform("count") > 0

    complete = in_session & (offset_min >= minutes) & has_or_bars
    or_high = or_high_final.where(complete)
    or_low = or_low_final.where(complete)
    or_mid = (or_high + or_low) / 2.0
    or_range_pct = (or_high - or_low) / or_mid.replace(0, np.nan)

    return pd.DataFrame(
        {
            "or_high": or_high,
            "or_low": or_low,
            "or_mid": or_mid,
            "or_range_pct": or_range_pct,
            "or_complete": complete,
        },
        index=df.index,
    )
