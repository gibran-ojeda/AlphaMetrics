"""Regular and hidden divergences between price and an oscillator (causal).

Pivots are detected on price with ``pivot_left`` bars to the left and
``pivot_right`` bars to the right of the candidate. A pivot at bar ``p`` is only
known at bar ``p + pivot_right`` (its *confirmation bar*), and that is where
every divergence is published, so the output at bar ``t`` depends on bars
``<= t`` only.

The pivot rule is :func:`core.rolling.pivot_positions`, the same one
used by :func:`structure.swing_points` (strict on the left, non-strict
on the right, so a plateau yields one pivot at its first bar).
"""
from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd

from core.rolling import FloatArray, nan_array, pivot_positions
from core.validation import validate_period
from momentum._common import prepare


def divergence(
    price: pd.Series,
    oscillator: pd.Series,
    pivot_left: int = 3,
    pivot_right: int = 3,
    max_bars: int = 60,
    *,
    high: pd.Series | None = None,
    low: pd.Series | None = None,
) -> pd.DataFrame:
    """Detect regular and hidden bullish / bearish divergences.

    Parameters
    ----------
    price : pd.Series
        Price series used for pivots (typically ``close``).
    oscillator : pd.Series
        Oscillator on the same index (RSI, CVD, MACD histogram...).
    pivot_left, pivot_right : int, default 3, 3
        Bars on each side required to confirm a pivot. ``pivot_right`` is the
        confirmation delay in bars.
    max_bars : int, default 60
        Maximum distance, in bars, between the two consecutive pivots of a pair.
    high, low : pd.Series, optional
        If given, pivot highs are taken on ``high`` and pivot lows on ``low``
        (wick pivots) and price comparisons use those series; ``price`` is then
        only used for index validation. Default: both use ``price``.

    Returns
    -------
    pd.DataFrame
        Same index as ``price``. Boolean columns, True on the confirmation bar
        of the second pivot of a pair of consecutive same-side pivots no more
        than ``max_bars`` apart:

        - ``bullish_regular``: pivot lows, price lower low, oscillator higher low.
        - ``bullish_hidden``: pivot lows, price higher low, oscillator lower low.
        - ``bearish_regular``: pivot highs, price higher high, oscillator lower high.
        - ``bearish_hidden``: pivot highs, price lower high, oscillator higher high.

        Float columns ``low_pivot_pos``, ``low_prev_pivot_pos``, ``high_pivot_pos``,
        ``high_prev_pivot_pos`` hold the integer *positions* (``iloc``) of the second
        and first pivot of the pair on the bars where the corresponding bullish /
        bearish flag is True, NaN elsewhere (use ``price.index[int(pos)]`` for
        labels). The oscillator is read at the price-pivot bars; comparisons are
        strict; a pair is skipped if any of the four values is NaN, but the
        second pivot still becomes the reference for the next pair.

    Raises
    ------
    ValueError
        If a parameter is not a positive integer or the indexes differ.

    Notes
    -----
    Variant: pivots are found on price and the oscillator is sampled at those same
    bars (not independent oscillator pivots), so the two extremes always refer to
    the same candle. Output at bar ``t`` uses bars ``<= t``; a divergence whose
    second pivot is at ``p`` appears at ``p + pivot_right``.
    """
    validate_period(pivot_left, "pivot_left")
    validate_period(pivot_right, "pivot_right")
    validate_period(max_bars, "max_bars")
    arrays = prepare(price, price=price, oscillator=oscillator)
    lows = arrays["price"] if low is None else prepare(price, low=low)["low"]
    highs = arrays["price"] if high is None else prepare(price, high=high)["high"]
    osc = arrays["oscillator"]
    n = osc.shape[0]

    cols = {
        name: np.zeros(n, dtype=bool)
        for name in ("bullish_regular", "bearish_regular", "bullish_hidden", "bearish_hidden")
    }
    pos_cols = {
        name: nan_array(n)
        for name in ("low_pivot_pos", "low_prev_pivot_pos", "high_pivot_pos", "high_prev_pivot_pos")
    }

    sides: list[tuple[Literal["low", "high"], FloatArray]] = [("low", lows), ("high", highs)]
    for kind, series in sides:
        pivots = pivot_positions(series, pivot_left, pivot_right, kind)
        prev = -1
        for p_ in pivots.tolist():
            p = int(p_)
            if prev >= 0 and p - prev <= max_bars:
                p0, p1 = float(series[prev]), float(series[p])
                o0, o1 = float(osc[prev]), float(osc[p])
                if not (np.isnan(o0) or np.isnan(o1)):
                    side = "bullish" if kind == "low" else "bearish"
                    sign = 1.0 if kind == "low" else -1.0  # lows: higher osc is bullish
                    price_down = sign * (p1 - p0) < 0  # lower low / (bearish) lower high
                    price_up = sign * (p1 - p0) > 0
                    osc_up = sign * (o1 - o0) > 0
                    osc_down = sign * (o1 - o0) < 0
                    # bullish regular: price lower low & osc higher low;
                    # bearish regular: price higher high & osc lower high (sign flips).
                    name = None
                    if price_down and osc_up:
                        name = f"{side}_regular"
                    elif price_up and osc_down:
                        name = f"{side}_hidden"
                    if name is not None:
                        t = p + pivot_right
                        cols[name][t] = True
                        pos_cols[f"{kind}_pivot_pos"][t] = float(p)
                        pos_cols[f"{kind}_prev_pivot_pos"][t] = float(prev)
            prev = p

    data: dict[str, np.ndarray] = {**cols, **pos_cols}
    return pd.DataFrame(data, index=price.index)
