"""Connors RSI and its components (up/down streak, RSI of the streak, percent rank)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from core.rolling import CHUNK_ELEMS, FloatArray, nan_array, safe_div, shift
from core.smoothing import rsi_values
from core.validation import validate_period
from momentum._common import prepare, wrap
from momentum.types import ConnorsRsiResult


def _streak_np(c: FloatArray) -> FloatArray:
    n = c.shape[0]
    out = nan_array(n)
    if n == 0:
        return out
    vals = c.tolist()
    res = [float("nan")] * n
    if vals[0] == vals[0]:
        res[0] = 0.0
    s = 0.0
    for i in range(1, n):
        cur, prev = vals[i], vals[i - 1]
        if cur != cur or prev != prev:
            s = 0.0
            continue
        if cur > prev:
            s = s + 1.0 if s > 0 else 1.0
        elif cur < prev:
            s = s - 1.0 if s < 0 else -1.0
        else:
            s = 0.0
        res[i] = s
    return np.asarray(res, dtype=np.float64)


def _percent_rank_np(x: FloatArray, period: int) -> FloatArray:
    n = x.shape[0]
    out = nan_array(n)
    if n <= period:
        return out
    view = sliding_window_view(x, period)[: n - period]  # window j = x[j : j + period]
    cur_all = x[period:]
    step = max(1, CHUNK_ELEMS // period)
    for s in range(0, view.shape[0], step):
        e = min(s + step, view.shape[0])
        w = view[s:e]
        cur = cur_all[s:e]
        less = (w < cur[:, None]).sum(axis=1) * (100.0 / period)
        bad = np.isnan(w).any(axis=1) | np.isnan(cur)
        out[period + s : period + e] = np.where(bad, np.nan, less)
    return out


def updown_streak(close: pd.Series) -> pd.Series:
    """Consecutive up/down close streak.

    Parameters
    ----------
    close : pd.Series
        Price series.

    Returns
    -------
    pd.Series
        ``+k`` after ``k`` consecutive higher closes, ``-k`` after ``k`` consecutive
        lower closes, ``0`` when the close is unchanged (also resets the count) and
        on the first bar. A NaN close (or the bar right after one) yields NaN and
        resets the count.
    """
    c = prepare(close, close=close)["close"]
    return wrap(_streak_np(c), close.index)


def rsi_streak(close: pd.Series, period: int = 2) -> pd.Series:
    """RSI of the up/down streak (the second Connors RSI component).

    Parameters
    ----------
    close : pd.Series
        Price series.
    period : int, default 2
        Wilder RSI period applied to :func:`updown_streak`.

    Returns
    -------
    pd.Series
        Wilder RSI (0-100) of the streak series; NaN while warming up (first
        ``period`` bars) or if the series is shorter than ``period + 1``.

    Raises
    ------
    ValueError
        If ``period`` is not a positive integer.
    """
    validate_period(period)
    c = prepare(close, close=close)["close"]
    return wrap(rsi_values(_streak_np(c), period), close.index)


def percent_rank(series: pd.Series, period: int = 100) -> pd.Series:
    """Percent rank of the current value against the ``period`` previous values.

    Connors definition (current bar excluded, strictly-less count). It is NOT the
    window-inclusive mid-rank of :func:`core.rolling.rolling_percent_rank`
    used by the volatility percentile indicators; the two are kept separate on purpose.

    Parameters
    ----------
    series : pd.Series
        Input values.
    period : int, default 100
        Number of previous bars compared (the current bar is excluded).

    Returns
    -------
    pd.Series
        ``100 * count(prev_i < x_t) / period`` in ``[0, 100]`` (Connors / StockCharts:
        strictly less, ties do not count). NaN if any value in the window or the
        current value is NaN. First ``period`` values are NaN.

    Raises
    ------
    ValueError
        If ``period`` is not a positive integer.
    """
    validate_period(period)
    x = prepare(series, series=series)["series"]
    return wrap(_percent_rank_np(x, period), series.index)


def connors_rsi(
    close: pd.Series,
    rsi_period: int = 3,
    streak_period: int = 2,
    rank_period: int = 100,
) -> ConnorsRsiResult:
    """Connors RSI (Larry Connors).

    Parameters
    ----------
    close : pd.Series
        Price series.
    rsi_period : int, default 3
        Wilder RSI period of the close.
    streak_period : int, default 2
        Wilder RSI period of the up/down streak.
    rank_period : int, default 100
        Look-back of the percent rank of the 1-bar ROC.

    Returns
    -------
    ConnorsRsiResult
        ``.connors_rsi = (RSI(close) + RSI(streak) + PercentRank(ROC1)) / 3`` in
        ``[0, 100]`` plus every component: ``.rsi``, ``.streak`` (raw
        :func:`updown_streak`), ``.streak_rsi`` and ``.percent_rank``. First valid
        index: ``max(rsi_period, streak_period, rank_period + 1)``.

    Raises
    ------
    ValueError
        If a period is not a positive integer.

    Notes
    -----
    Percent rank uses strictly-less ties (see :func:`percent_rank`); a flat market
    therefore reads 0 for that component, never NaN.
    """
    validate_period(rsi_period, "rsi_period")
    validate_period(streak_period, "streak_period")
    validate_period(rank_period, "rank_period")
    c = prepare(close, close=close)["close"]
    streak = _streak_np(c)
    r = rsi_values(c, rsi_period)
    sr = rsi_values(streak, streak_period)
    prev = shift(c, 1)
    roc1 = 100.0 * safe_div(c - prev, prev)
    pr = _percent_rank_np(roc1, rank_period)
    crsi = np.clip((r + sr + pr) / 3.0, 0.0, 100.0)
    idx = close.index
    return ConnorsRsiResult(
        connors_rsi=wrap(crsi, idx),
        rsi=wrap(r, idx),
        streak=wrap(streak, idx),
        streak_rsi=wrap(sr, idx),
        percent_rank=wrap(pr, idx),
    )
