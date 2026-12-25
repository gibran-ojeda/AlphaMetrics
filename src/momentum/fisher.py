"""Ehlers Fisher Transform."""
from __future__ import annotations

import math

import pandas as pd

from core.rolling import nan_array, rolling_max, rolling_min, shift
from core.validation import validate_period
from momentum._common import prepare, wrap
from momentum.types import FisherResult


def fisher_transform(high: pd.Series, low: pd.Series, period: int = 9) -> FisherResult:
    """Fisher Transform (Ehlers), TradingView formulation.

    Parameters
    ----------
    high, low : pd.Series
        High and low series on the same index.
    period : int, default 9
        Window of the highest / lowest median price.

    Returns
    -------
    FisherResult
        ``.fisher`` and ``.trigger`` (= fisher lagged one bar). Recursion, with
        ``MP = (H + L) / 2`` and ``x = (MP - LL_n) / (HH_n - LL_n)``::

            v_t = clamp(0.66 * (x - 0.5) + 0.67 * v_{t-1}, -0.999, 0.999)
            F_t = 0.5 * ln((1 + v_t) / (1 - v_t)) + 0.5 * F_{t-1}

        (``v`` is clamped to ±0.999 when it exceeds ±0.99, as in TradingView.)
        Both recursive states start at 0. First valid index ``period - 1`` for
        ``fisher`` and ``period`` for ``trigger``.

    Raises
    ------
    ValueError
        If ``period`` is not a positive integer or indexes differ.

    Notes
    -----
    Variant: when the window range is 0 (flat market / closed underlying) ``x`` is
    taken as the neutral 0.5, so ``v`` decays towards 0 instead of poisoning the
    recursion with NaN. A NaN input leaves NaN on that bar and keeps the state.
    """
    validate_period(period)
    a = prepare(high, high=high, low=low)
    mp = (a["high"] + a["low"]) / 2.0
    hh = rolling_max(mp, period)
    ll = rolling_min(mp, period)
    n = mp.shape[0]
    fish = nan_array(n)
    v = 0.0
    f = 0.0
    mp_l, hh_l, ll_l = mp.tolist(), hh.tolist(), ll.tolist()
    for i in range(n):
        top, bot, x = hh_l[i], ll_l[i], mp_l[i]
        if top != top or bot != bot or x != x:
            continue
        rng = top - bot
        ratio = (x - bot) / rng if rng > 0.0 else 0.5
        v = 0.66 * (ratio - 0.5) + 0.67 * v
        if v > 0.99:
            v = 0.999
        elif v < -0.99:
            v = -0.999
        f = 0.5 * math.log((1.0 + v) / (1.0 - v)) + 0.5 * f
        fish[i] = f
    return FisherResult(
        fisher=wrap(fish, high.index), trigger=wrap(shift(fish, 1), high.index)
    )
