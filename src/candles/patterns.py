"""Candlestick patterns. All causal: the flag on bar t uses bars <= t only.

Output convention (single rule for the whole module)
----------------------------------------------------
* A function that covers BOTH directions returns ``int8``: ``+1`` bullish,
  ``-1`` bearish, ``0`` no pattern (``engulfing``, ``pin_bar``, ``marubozu``,
  ``tweezer``, ``momentum_candle``).
* A function whose name fixes the direction, or that has none, returns
  ``bool`` (``hammer``, ``shooting_star``, ``doji``, ``inside_bar``,
  ``outside_bar``, ``morning_star``, ``evening_star``, ``three_soldiers``,
  ``three_crows``). Bullish ones: hammer, morning_star, three_soldiers.
  Bearish: shooting_star, evening_star, three_crows.
* ``consecutive_candles`` returns a signed ``int64`` run length.

The flag is published on the bar that COMPLETES the pattern (the last candle).
Bars with NaN inputs, and the first bars lacking history, give False / 0.
A zero-range bar (high == low) never matches a ratio-based pattern (no
division by zero is performed).
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pandas as pd

from candles._common import (
    FloatArray,
    arrays,
    bool_series,
    safe_ratio,
    sign_series,
    signed,
)
from core.rolling import shift


def _check_ratio(value: float, name: str, *, upper: float | None = None) -> None:
    if not np.isfinite(value) or value < 0 or (upper is not None and value > upper):
        raise ValueError(f"{name} must be a non-negative finite number, got {value}")


def engulfing(open_: pd.Series, close: pd.Series) -> pd.Series:
    """Bullish / bearish engulfing.

    Returns
    -------
    pd.Series
        int8: ``+1`` bullish engulfing, ``-1`` bearish, ``0`` none.

    Notes
    -----
    Bullish: previous candle bearish (``C[t-1] < O[t-1]``), current bullish
    (``C > O``), ``O[t] <= C[t-1]``, ``C[t] >= O[t-1]`` and a strictly larger
    body. Bearish is the mirror image. Warm-up: 1 bar.
    """
    index, a = arrays(open=open_, close=close)
    o, c = a["open"], a["close"]
    po, pc = shift(o), shift(c)
    bull = (pc < po) & (c > o) & (o <= pc) & (c >= po) & (np.abs(c - o) > np.abs(pc - po))
    bear = (pc > po) & (c < o) & (o >= pc) & (c <= po) & (np.abs(c - o) > np.abs(pc - po))
    return sign_series(index, signed(bull, bear))


def _wick_parts(
    open_: pd.Series, high: pd.Series, low: pd.Series, close: pd.Series
) -> tuple[pd.Index, FloatArray, FloatArray, FloatArray, FloatArray]:
    index, a = arrays(open=open_, high=high, low=low, close=close)
    body_ = np.abs(a["close"] - a["open"])
    upper = a["high"] - np.fmax(a["open"], a["close"])
    lower = np.fmin(a["open"], a["close"]) - a["low"]
    rng = a["high"] - a["low"]
    return index, body_, upper, lower, rng


def pin_bar(
    open_: pd.Series,
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    wick_ratio: float = 2.0,
    max_opposite: float = 0.5,
) -> pd.Series:
    """Pin bar: a long rejection wick on one side.

    Parameters
    ----------
    wick_ratio : float, default 2.0
        The long wick must be ``>= wick_ratio * body``.
    max_opposite : float, default 0.5
        The opposite wick must be ``<= max_opposite * long wick``.

    Returns
    -------
    pd.Series
        int8: ``+1`` bullish pin (long LOWER wick), ``-1`` bearish pin (long
        UPPER wick), ``0`` none. A dragonfly/gravestone doji qualifies (body
        0). Zero-range bars never match.

    Raises
    ------
    ValueError
        If a ratio is negative or not finite.
    """
    _check_ratio(wick_ratio, "wick_ratio")
    _check_ratio(max_opposite, "max_opposite")
    index, body_, upper, lower, rng = _wick_parts(open_, high, low, close)
    ok = rng > 0
    bull = ok & (lower > 0) & (lower >= wick_ratio * body_) & (upper <= max_opposite * lower)
    bear = ok & (upper > 0) & (upper >= wick_ratio * body_) & (lower <= max_opposite * upper)
    return sign_series(index, signed(bull, bear))


def hammer(
    open_: pd.Series,
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    wick_ratio: float = 2.0,
    max_upper_ratio: float = 0.1,
) -> pd.Series:
    """Hammer: small body at the top, long lower wick (bullish shape).

    Stricter than a bullish :func:`pin_bar`: the lower wick must be
    ``>= wick_ratio * body`` and the upper wick ``<= max_upper_ratio * range``.
    Colour-agnostic (the candle may close up or down). Returns bool.
    """
    _check_ratio(wick_ratio, "wick_ratio")
    _check_ratio(max_upper_ratio, "max_upper_ratio", upper=1.0)
    index, body_, upper, lower, rng = _wick_parts(open_, high, low, close)
    flag = (
        (rng > 0) & (lower > 0) & (lower >= wick_ratio * body_) & (upper <= max_upper_ratio * rng)
    )
    return bool_series(index, flag)


def shooting_star(
    open_: pd.Series,
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    wick_ratio: float = 2.0,
    max_lower_ratio: float = 0.1,
) -> pd.Series:
    """Shooting star: small body at the bottom, long upper wick (bearish shape).

    Mirror of :func:`hammer`: upper wick ``>= wick_ratio * body`` and lower wick
    ``<= max_lower_ratio * range``. Returns bool.
    """
    _check_ratio(wick_ratio, "wick_ratio")
    _check_ratio(max_lower_ratio, "max_lower_ratio", upper=1.0)
    index, body_, upper, lower, rng = _wick_parts(open_, high, low, close)
    flag = (
        (rng > 0) & (upper > 0) & (upper >= wick_ratio * body_) & (lower <= max_lower_ratio * rng)
    )
    return bool_series(index, flag)


def doji(
    open_: pd.Series,
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    max_body_ratio: float = 0.1,
) -> pd.Series:
    """Doji: body no larger than ``max_body_ratio`` of the range.

    Returns bool. Flat bars (range 0, typical of closed-underlying metals) are
    NOT dojis: they carry no information.
    """
    _check_ratio(max_body_ratio, "max_body_ratio", upper=1.0)
    index, body_, _, _, rng = _wick_parts(open_, high, low, close)
    return bool_series(index, (rng > 0) & (body_ <= max_body_ratio * rng))


def marubozu(
    open_: pd.Series,
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    min_body_ratio: float = 0.95,
) -> pd.Series:
    """Marubozu: a body filling at least ``min_body_ratio`` of the range.

    Returns
    -------
    pd.Series
        int8: ``+1`` bullish (close > open), ``-1`` bearish, ``0`` none.
    """
    _check_ratio(min_body_ratio, "min_body_ratio", upper=1.0)
    index, a = arrays(open=open_, high=high, low=low, close=close)
    rng = a["high"] - a["low"]
    full = (rng > 0) & (np.abs(a["close"] - a["open"]) >= min_body_ratio * rng)
    return sign_series(
        index, signed(full & (a["close"] > a["open"]), full & (a["close"] < a["open"]))
    )


def inside_bar(high: pd.Series, low: pd.Series, strict: bool = True) -> pd.Series:
    """Inside bar: the range is contained in the previous bar's range.

    ``strict=True``: ``H < H[t-1]`` and ``L > L[t-1]``; ``strict=False`` uses
    ``<=`` / ``>=``. Returns bool. Warm-up: 1 bar.
    """
    index, a = arrays(high=high, low=low)
    ph, pl = shift(a["high"]), shift(a["low"])
    if strict:
        flag = (a["high"] < ph) & (a["low"] > pl)
    else:
        flag = (a["high"] <= ph) & (a["low"] >= pl)
    return bool_series(index, flag)


def outside_bar(high: pd.Series, low: pd.Series, strict: bool = True) -> pd.Series:
    """Outside bar: the range engulfs the previous bar's range.

    ``strict=True``: ``H > H[t-1]`` and ``L < L[t-1]``; ``False``: ``>=`` / ``<=``.
    Returns bool. Warm-up: 1 bar.
    """
    index, a = arrays(high=high, low=low)
    ph, pl = shift(a["high"]), shift(a["low"])
    if strict:
        flag = (a["high"] > ph) & (a["low"] < pl)
    else:
        flag = (a["high"] >= ph) & (a["low"] <= pl)
    return bool_series(index, flag)


def morning_star(
    open_: pd.Series,
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    long_body_ratio: float = 0.6,
    small_body_ratio: float = 0.3,
) -> pd.Series:
    """Morning star (3 bars, bullish reversal). Returns bool on the 3rd bar.

    Parameters
    ----------
    long_body_ratio : float, default 0.6
        Minimum body/range of the first (bearish) candle.
    small_body_ratio : float, default 0.3
        Maximum body of the middle candle relative to the first candle's body.

    Notes
    -----
    1. bar ``t-2`` bearish with ``body/range >= long_body_ratio``;
    2. bar ``t-1`` with ``body <= small_body_ratio * body[t-2]``;
    3. bar ``t`` bullish closing above the midpoint of bar ``t-2``'s body.

    No price gap is required (24/7 markets barely gap). Warm-up: 2 bars.
    """
    _check_ratio(long_body_ratio, "long_body_ratio", upper=1.0)
    _check_ratio(small_body_ratio, "small_body_ratio")
    index, a = arrays(open=open_, high=high, low=low, close=close)
    o, h, lo, c = a["open"], a["high"], a["low"], a["close"]
    o1, c1, h1, l1 = shift(o, 2), shift(c, 2), shift(h, 2), shift(lo, 2)
    o2, c2 = shift(o), shift(c)
    first = (c1 < o1) & (safe_ratio(np.abs(c1 - o1), h1 - l1) >= long_body_ratio)
    middle = np.abs(c2 - o2) <= small_body_ratio * np.abs(c1 - o1)
    last = (c > o) & (c > (o1 + c1) / 2.0)
    return bool_series(index, first & middle & last)


def evening_star(
    open_: pd.Series,
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    long_body_ratio: float = 0.6,
    small_body_ratio: float = 0.3,
) -> pd.Series:
    """Evening star (3 bars, bearish reversal). Mirror of :func:`morning_star`.

    Bar ``t-2`` bullish and long, bar ``t-1`` small, bar ``t`` bearish closing
    below the midpoint of bar ``t-2``'s body. Returns bool on the 3rd bar.
    """
    _check_ratio(long_body_ratio, "long_body_ratio", upper=1.0)
    _check_ratio(small_body_ratio, "small_body_ratio")
    index, a = arrays(open=open_, high=high, low=low, close=close)
    o, h, lo, c = a["open"], a["high"], a["low"], a["close"]
    o1, c1, h1, l1 = shift(o, 2), shift(c, 2), shift(h, 2), shift(lo, 2)
    o2, c2 = shift(o), shift(c)
    first = (c1 > o1) & (safe_ratio(np.abs(c1 - o1), h1 - l1) >= long_body_ratio)
    middle = np.abs(c2 - o2) <= small_body_ratio * np.abs(c1 - o1)
    last = (c < o) & (c < (o1 + c1) / 2.0)
    return bool_series(index, first & middle & last)


def _three_run(
    o: FloatArray,
    h: FloatArray,
    lo: FloatArray,
    c: FloatArray,
    min_body_ratio: float,
    direction: int,
) -> npt.NDArray[np.bool_]:
    """Three consecutive same-colour candles, stepping in ``direction`` (+1/-1)."""
    ok = np.ones(len(c), dtype=bool)
    for lag in (0, 1, 2):
        ol, cl, hl, ll = shift(o, lag), shift(c, lag), shift(h, lag), shift(lo, lag)
        ok &= direction * (cl - ol) > 0
        ok &= safe_ratio(np.abs(cl - ol), hl - ll) >= min_body_ratio
    for lag in (0, 1):
        ol, cl = shift(o, lag), shift(c, lag)
        op, cp = shift(o, lag + 1), shift(c, lag + 1)
        ok &= direction * (cl - cp) > 0  # each close beyond the previous close
        ok &= (direction * (ol - op) >= 0) & (direction * (ol - cp) <= 0)  # opens inside prev body
    return ok


def three_soldiers(
    open_: pd.Series,
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    min_body_ratio: float = 0.6,
) -> pd.Series:
    """Three white soldiers (bullish continuation/reversal). Returns bool on bar 3.

    Three consecutive bullish candles, each with ``body/range >= min_body_ratio``,
    each closing above the previous close and opening within the previous
    candle's body (``O[t-1] <= O[t] <= C[t-1]``). Warm-up: 2 bars.
    """
    _check_ratio(min_body_ratio, "min_body_ratio", upper=1.0)
    index, a = arrays(open=open_, high=high, low=low, close=close)
    return bool_series(
        index, _three_run(a["open"], a["high"], a["low"], a["close"], min_body_ratio, 1)
    )


def three_crows(
    open_: pd.Series,
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    min_body_ratio: float = 0.6,
) -> pd.Series:
    """Three black crows (bearish). Mirror of :func:`three_soldiers`.

    Three bearish candles, each closing below the previous close and opening
    within the previous body (``C[t-1] <= O[t] <= O[t-1]``). Returns bool on bar 3.
    """
    _check_ratio(min_body_ratio, "min_body_ratio", upper=1.0)
    index, a = arrays(open=open_, high=high, low=low, close=close)
    return bool_series(
        index, _three_run(a["open"], a["high"], a["low"], a["close"], min_body_ratio, -1)
    )


def tweezer(
    open_: pd.Series,
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    tolerance: float = 0.05,
) -> pd.Series:
    """Tweezer top / bottom.

    Parameters
    ----------
    tolerance : float, default 0.05
        Two extremes are "equal" when they differ by at most ``tolerance`` times
        the larger of the two ranges (scale-free, timeframe-agnostic).

    Returns
    -------
    pd.Series
        int8: ``+1`` tweezer bottom (bearish then bullish candle with equal
        lows), ``-1`` tweezer top (bullish then bearish candle with equal
        highs), ``0`` none. Warm-up: 1 bar.
    """
    _check_ratio(tolerance, "tolerance")
    index, a = arrays(open=open_, high=high, low=low, close=close)
    o, h, lo, c = a["open"], a["high"], a["low"], a["close"]
    po, pc, ph, pl = shift(o), shift(c), shift(h), shift(lo)
    tol = tolerance * np.fmax(h - lo, ph - pl)
    bottom = (pc < po) & (c > o) & (np.abs(lo - pl) <= tol)
    top = (pc > po) & (c < o) & (np.abs(h - ph) <= tol)
    return sign_series(index, signed(bottom, top))


def momentum_candle(
    open_: pd.Series,
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    atr: pd.Series,
    mult: float = 1.5,
) -> pd.Series:
    """Impulse candle: range above ``mult * ATR`` closing in its extreme third.

    Parameters
    ----------
    atr : pd.Series
        ATR aligned to the candles. Pass ``atr.shift(1)`` to compare against the
        volatility known BEFORE the candle (the bar's own range is part of the
        current ATR); either choice is causal.
    mult : float, default 1.5
        Range threshold in ATR multiples.

    Returns
    -------
    pd.Series
        int8: ``+1`` bullish (range > mult*ATR and close in the top third of the
        range), ``-1`` bearish (close in the bottom third), ``0`` none. NaN ATR
        gives 0.

    Raises
    ------
    ValueError
        If ``mult`` is not positive.
    """
    if not np.isfinite(mult) or mult <= 0:
        raise ValueError(f"mult must be a positive finite number, got {mult}")
    index, a = arrays(open=open_, high=high, low=low, close=close, atr=atr)
    h, lo, c = a["high"], a["low"], a["close"]
    rng = h - lo
    big = (rng > mult * a["atr"]) & (rng > 0)
    bull = big & (c >= h - rng / 3.0) & (c > a["open"])
    bear = big & (c <= lo + rng / 3.0) & (c < a["open"])
    return sign_series(index, signed(bull, bear))


def consecutive_candles(open_: pd.Series, close: pd.Series) -> pd.Series:
    """Signed run length of same-colour candles.

    Returns
    -------
    pd.Series
        int64: ``+n`` on the n-th consecutive bullish candle (``close > open``),
        ``-n`` on the n-th consecutive bearish one, ``0`` for a doji
        (``close == open``) or NaN bar, which also breaks the run.
    """
    index, a = arrays(open=open_, close=close)
    diff = a["close"] - a["open"]
    color = np.where(diff > 0, 1, np.where(diff < 0, -1, 0)).astype(np.int64)
    n = len(color)
    out = np.zeros(n, dtype=np.int64)
    if n:
        change = np.ones(n, dtype=bool)
        change[1:] = color[1:] != color[:-1]
        starts = np.flatnonzero(change)
        run_start = np.repeat(starts, np.diff(np.append(starts, n)))
        out = color * (np.arange(n) - run_start + 1)
    return pd.Series(out, index=index, dtype="int64")
