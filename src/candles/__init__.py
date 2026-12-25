"""Candle transformations (Heikin-Ashi), anatomy helpers and candlestick patterns.

Output convention: a function covering both directions returns ``int8``
(+1 bullish / -1 bearish / 0 none); direction-specific or direction-less
patterns return ``bool``; ``consecutive_candles`` returns a signed ``int64``
run length. All functions are causal and never raise on zero-range bars.
"""

from __future__ import annotations

from candles.patterns import (
    consecutive_candles,
    doji,
    engulfing,
    evening_star,
    hammer,
    inside_bar,
    marubozu,
    momentum_candle,
    morning_star,
    outside_bar,
    pin_bar,
    shooting_star,
    three_crows,
    three_soldiers,
    tweezer,
)
from candles.transforms import (
    body,
    body_ratio,
    candle_range,
    heikin_ashi,
    lower_wick,
    upper_wick,
)

__all__ = [
    "body",
    "body_ratio",
    "candle_range",
    "consecutive_candles",
    "doji",
    "engulfing",
    "evening_star",
    "hammer",
    "heikin_ashi",
    "inside_bar",
    "lower_wick",
    "marubozu",
    "momentum_candle",
    "morning_star",
    "outside_bar",
    "pin_bar",
    "shooting_star",
    "three_crows",
    "three_soldiers",
    "tweezer",
    "upper_wick",
]
