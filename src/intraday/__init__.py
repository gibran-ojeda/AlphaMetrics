"""Intraday timeframe utilities: resampling, HTF alignment, gaps, timeframe maths.

Index convention: every ``DatetimeIndex`` holds bar OPEN times in UTC
(tz-aware UTC or naive, which is interpreted as UTC).
"""

from __future__ import annotations

from intraday.resample import (
    align_htf,
    find_gaps,
    infer_base_minutes,
    is_flat_bar,
    resample_ohlcv,
)
from intraday.timeframes import (
    EXTENDED_TF_MINUTES,
    TF_MINUTES,
    bars_per_day,
    minutes_to_tf,
    periods_per_year,
    tf_to_minutes,
)
from intraday.types import Gap

__all__ = [
    "EXTENDED_TF_MINUTES",
    "TF_MINUTES",
    "Gap",
    "align_htf",
    "bars_per_day",
    "find_gaps",
    "infer_base_minutes",
    "is_flat_bar",
    "minutes_to_tf",
    "periods_per_year",
    "resample_ohlcv",
    "tf_to_minutes",
]
