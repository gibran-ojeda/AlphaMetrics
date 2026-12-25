"""SuperTrend (Olivier Seban) trend-following line."""
from __future__ import annotations

import numpy as np
import pandas as pd

from core.validation import validate_period
from trend._common import as_array, check_aligned, make_series
from trend.types import SuperTrendResult
from volatility.atr import atr


def supertrend(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    period: int = 10,
    multiplier: float = 3.0,
) -> SuperTrendResult:
    """Compute the SuperTrend line.

    Parameters
    ----------
    high, low, close : pd.Series
        OHLC series on the same index.
    period : int, default 10
        Wilder ATR period (:func:`volatility.atr.atr`).
    multiplier : float, default 3.0
        ATR multiplier (must be > 0).

    Returns
    -------
    SuperTrendResult
        ``.line`` (active band), ``.direction`` (+1.0 up / -1.0 down),
        ``.upper`` / ``.lower`` (final ratcheted bands).

    Raises
    ------
    ValueError
        On invalid parameters or misaligned indexes.

    Notes
    -----
    Standard TradingView / Seban definition::

        basic_upper = (H + L) / 2 + m * ATR        basic_lower = (H + L) / 2 - m * ATR
        final_upper = basic_upper if basic_upper < prev_final_upper
                                  or prev_close > prev_final_upper else prev_final_upper
        final_lower = basic_lower if basic_lower > prev_final_lower
                                  or prev_close < prev_final_lower else prev_final_lower
        uptrend   : line = final_lower; flips down when close < final_lower
        downtrend : line = final_upper; flips up   when close > final_upper

    Warm-up: everything is NaN until the Wilder ATR exists (the first ``period``
    bars; first valid bar has index ``period``). On that first valid bar the
    bands are the basic bands and the direction is ``+1`` if
    ``close >= (H + L) / 2`` else ``-1`` (documented choice; TradingView
    starts bearish). A bar with NaN input is NaN and the state is carried over.
    The bands are causal: bar ``t`` uses only bars ``<= t``.
    """
    validate_period(period)
    if not multiplier > 0.0:
        raise ValueError(f"multiplier must be > 0, got {multiplier}")
    check_aligned(high=high, low=low, close=close)
    h = as_array(high, "high")
    lo = as_array(low, "low")
    c = as_array(close, "close")
    n = len(c)

    line = np.full(n, np.nan)
    direction = np.full(n, np.nan)
    upper = np.full(n, np.nan)
    lower = np.full(n, np.nan)
    if n > period:
        a = atr(high, low, close, period).to_numpy(dtype=np.float64).tolist()
        hl2 = ((h + lo) / 2.0).tolist()
        cl = c.tolist()
        f_up = f_lo = float("nan")
        prev_close = float("nan")
        trend = 0
        for t in range(n):
            at, mid, cc = a[t], hl2[t], cl[t]
            if at != at or mid != mid or cc != cc:
                continue
            b_up = mid + multiplier * at
            b_lo = mid - multiplier * at
            if trend == 0:
                f_up, f_lo = b_up, b_lo
                trend = 1 if cc >= mid else -1
            else:
                f_up = b_up if (b_up < f_up or prev_close > f_up) else f_up
                f_lo = b_lo if (b_lo > f_lo or prev_close < f_lo) else f_lo
                if trend == -1 and cc > f_up:
                    trend = 1
                elif trend == 1 and cc < f_lo:
                    trend = -1
            prev_close = cc
            upper[t] = f_up
            lower[t] = f_lo
            direction[t] = trend
            line[t] = f_lo if trend == 1 else f_up
    idx = close.index
    return SuperTrendResult(
        line=make_series(line, idx),
        direction=make_series(direction, idx),
        upper=make_series(upper, idx),
        lower=make_series(lower, idx),
    )
