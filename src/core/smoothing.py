"""Smoothing functions: Wilder vs standard EMA.

Wilder smoothing uses alpha = 1/N (used by RSI, ATR, ADX).
Standard EMA uses alpha = 2/(N+1) (used by MACD, Bollinger).
These are NOT interchangeable — for period 14:
  Wilder alpha = 0.0714, EMA alpha = 0.1333.

The recursions run over plain Python floats extracted from the input arrays (never
per-element ``Series.iloc`` access). They perform exactly the same IEEE-754 double
operations, in the same order, as the original element-wise implementation, so the
results are bit-for-bit identical (including NaN propagation). ``Series.ewm`` and
``scipy.signal.lfilter`` are deliberately NOT used: they reorder the arithmetic and
treat NaN differently.

Two families live here. The Series API (``wilder_smooth``, ``ema_smooth`` and the
recursions behind ``rsi`` / ``atr`` / ``adx``) is the bit-exact original in which a NaN
poisons every later value. The ndarray ``*_values`` functions (``ema_values``,
``rsi_values``, ``atr_values``, ``true_range_values``) are the single NaN-tolerant
implementations shared by the momentum / trend / structure / volume subpackages: a NaN
bar gives a NaN output but the recursive state resumes on the next finite input.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from core.validation import validate_period


def wilder_recursion(values: np.ndarray, out: np.ndarray, start: int, period: int) -> None:
    """Run the Wilder recursion in place over ``out[start:]``.

    ``out[i] = (out[i - 1] * (period - 1) + values[i]) / period`` for ``i >= start``,
    where ``out[start - 1]`` already holds the seed. Internal helper shared by the
    Wilder-based indicators (RSI, ATR, ADX); NaN propagates as in the scalar recursion.

    Parameters
    ----------
    values : np.ndarray
        Input values (float64), same length as ``out``.
    out : np.ndarray
        Output buffer (float64), modified in place; ``out[start - 1]`` is the seed.
    start : int
        First position to fill (``>= 1``).
    period : int
        Smoothing period (``>= 1``).
    """
    if start >= len(out):
        return
    pm1 = period - 1
    prev = float(out[start - 1])
    res: list[float] = []
    append = res.append
    for x in values[start:].tolist():
        prev = (prev * pm1 + x) / period
        append(prev)
    out[start:] = res


def wilder_sum_recursion(values: np.ndarray, out: np.ndarray, start: int, period: int) -> None:
    """Run the Wilder *sum* recursion in place over ``out[start:]``.

    ``out[i] = out[i - 1] - out[i - 1] / period + values[i]`` for ``i >= start``,
    where ``out[start - 1]`` already holds the seed (used by ADX for TR and DM).

    Parameters
    ----------
    values : np.ndarray
        Input values (float64), same length as ``out``.
    out : np.ndarray
        Output buffer (float64), modified in place; ``out[start - 1]`` is the seed.
    start : int
        First position to fill (``>= 1``).
    period : int
        Smoothing period (``>= 1``).
    """
    if start >= len(out):
        return
    prev = float(out[start - 1])
    res: list[float] = []
    append = res.append
    for x in values[start:].tolist():
        prev = prev - prev / period + x
        append(prev)
    out[start:] = res


def wilder_smooth(series: pd.Series, period: int) -> pd.Series:
    """Wilder's smoothing method (alpha = 1/period).

    Seeds with SMA of first `period` values, then applies
    recursive smoothing: val_t = (val_{t-1} * (period-1) + x_t) / period.

    Parameters
    ----------
    series : pd.Series
        Input values (gains, losses, TR, etc.). First value should be at index 0+.
    period : int
        Smoothing period.

    Returns
    -------
    pd.Series
        Smoothed series. First `period - 1` values (after the first valid value) are
        NaN; if there is not enough data for the seed the result is all NaN.
    """
    validate_period(period)
    n = len(series)
    out = np.full(n, np.nan, dtype=np.float64)

    first_valid = series.first_valid_index()
    if first_valid is None:
        return pd.Series(out, index=series.index)

    start_pos = series.index.get_loc(first_valid)
    if start_pos + period > n:
        return pd.Series(out, index=series.index)

    seed_slice = series.iloc[start_pos : start_pos + period]
    seed_pos = start_pos + period - 1
    out[seed_pos] = seed_slice.mean()

    wilder_recursion(series.to_numpy(dtype=np.float64), out, seed_pos + 1, period)
    return pd.Series(out, index=series.index)


def ema_smooth(series: pd.Series, period: int, sma_seed: bool = True) -> pd.Series:
    """Standard EMA (alpha = 2/(period+1)).

    Parameters
    ----------
    series : pd.Series
        Input values.
    period : int
        EMA span.
    sma_seed : bool
        If True, seed with SMA of first `period` values (TA-Lib compatible).
        If False, seed with first value (pandas ewm adjust=False behavior).

    Returns
    -------
    pd.Series
        EMA values. First `period - 1` values are NaN when sma_seed=True; when the
        series is shorter than `period` the result is all NaN (never raises).
    """
    validate_period(period)
    alpha = 2.0 / (period + 1)
    n = len(series)
    out = np.full(n, np.nan, dtype=np.float64)

    if n == 0:
        return pd.Series(out, index=series.index)

    values = series.to_numpy(dtype=np.float64)
    if sma_seed:
        if n < period:
            return pd.Series(out, index=series.index)
        out[period - 1] = series.iloc[:period].mean()
        start = period
    else:
        out[0] = values[0]
        start = 1

    if start < n:
        one_minus_alpha = 1 - alpha
        prev = float(out[start - 1])
        res: list[float] = []
        append = res.append
        for x in values[start:].tolist():
            prev = alpha * x + one_minus_alpha * prev
            append(prev)
        out[start:] = res

    return pd.Series(out, index=series.index)


# ---------------------------------------------------------------------------
# ndarray counterparts used by the indicator subpackages (NaN-tolerant variants)
# ---------------------------------------------------------------------------
# The Series API above (``wilder_smooth``, ``ema_smooth`` and the ``trend.rsi`` /
# ``volatility.atr`` / ``volatility.adx`` built on ``wilder_recursion``) is the
# original bit-exact formulation: one NaN poisons every later value of the recursion.
# The ``*_values`` functions below are the NaN-tolerant ndarray counterparts used by
# the newer subpackages (momentum, trend moving averages, structure, volume): a NaN bar
# yields a NaN output but the recursive state is kept and resumes on the next finite
# input. On clean data both families agree (up to the last ulp).


def true_range_values(high: np.ndarray, low: np.ndarray, close: np.ndarray) -> np.ndarray:
    """True range on ndarrays: ``max(H-L, |H-C_{t-1}|, |L-C_{t-1}|)``.

    The first bar has no previous close and uses ``H - L``. ``fmax`` ignores NaN
    operands exactly like ``DataFrame.max(axis=1)``, so a NaN previous close degrades
    to ``H - L``. Used by :func:`volatility.atr.true_range`,
    :func:`atr_values` and ADX.

    Parameters
    ----------
    high, low, close : np.ndarray
        float64 arrays of equal length.

    Returns
    -------
    np.ndarray
        float64 true range, same length (empty in, empty out).
    """
    n = len(close)
    if n == 0:
        return np.full(0, np.nan, dtype=np.float64)
    hl = high - low
    prev_c = np.empty(n, dtype=np.float64)
    prev_c[0] = np.nan
    prev_c[1:] = close[:-1]
    with np.errstate(invalid="ignore"):
        tr: np.ndarray = np.fmax(hl, np.fmax(np.abs(high - prev_c), np.abs(low - prev_c)))
    tr[0] = hl[0]
    return tr


def atr_values(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int) -> np.ndarray:
    """NaN-tolerant Wilder ATR on ndarrays.

    ``TR_0 = H_0 - L_0``; ``ATR_period = mean(TR_1..TR_period)``;
    ``ATR_t = (TR_t + ATR_{t-1} * (period - 1)) / period``. The first ``period``
    values are NaN and a series with ``len <= period`` returns all NaN.

    Differs from :func:`volatility.atr.atr` only on non-finite input
    (robustness for live data): a NaN true range carries the previous ATR forward
    instead of poisoning the rest of the series, and the seed uses ``nanmean``. On
    clean data both give the same numbers.

    Parameters
    ----------
    high, low, close : np.ndarray
        float64 arrays of equal length.
    period : int
        Wilder smoothing period (``>= 1``).

    Returns
    -------
    np.ndarray
        float64 ATR, same length as the input.
    """
    n = len(close)
    out = np.full(n, np.nan, dtype=np.float64)
    if n <= period:
        return out
    tr = true_range_values(high, low, close)
    seed = tr[1 : period + 1]
    if np.all(np.isnan(seed)):
        prev = np.nan
    else:
        prev = float(np.nanmean(seed))
    out[period] = prev
    for i in range(period + 1, n):
        tri = tr[i]
        if np.isnan(tri) or np.isnan(prev):
            prev = prev if np.isnan(tri) else tri
        else:
            prev = (tri + prev * (period - 1)) / period
        out[i] = prev
    return out


def ema_values(values: np.ndarray, period: int) -> np.ndarray:
    """NaN-tolerant EMA (``alpha = 2 / (period + 1)``) seeded with an SMA.

    The seed is the mean of the first ``period`` *consecutive* finite values, so
    leading NaNs (e.g. the warm-up of another filter) are skipped and a NaN inside
    the seed window restarts it. After the seed, a NaN input yields a NaN output on
    that bar and leaves the state untouched (the recursion resumes when data is
    finite again). First valid output: ``first_valid + period - 1``.

    On clean data this is :func:`ema_smooth` with ``sma_seed=True``; unlike it, a NaN
    does not poison the rest of the series.

    Parameters
    ----------
    values : np.ndarray
        float64 input.
    period : int
        EMA span (``>= 1``).

    Returns
    -------
    np.ndarray
        float64 EMA, same length as ``values``.
    """
    alpha = 2.0 / (period + 1)
    one_minus_alpha = 1 - alpha
    n = len(values)
    res: list[float] = [float("nan")] * n
    state = float("nan")
    seeded = False
    count = 0
    for i, v in enumerate(values.tolist()):
        if v != v:  # NaN
            if not seeded:
                count = 0
            continue
        if not seeded:
            count += 1
            if count == period:
                state = float(values[i - period + 1 : i + 1].sum()) / period
                seeded = True
                res[i] = state
        else:
            state = alpha * v + one_minus_alpha * state
            res[i] = state
    return np.asarray(res, dtype=np.float64)


def rsi_values(values: np.ndarray, period: int) -> np.ndarray:
    """NaN-tolerant Wilder RSI on an ndarray.

    Seeded with the mean gain / loss of the first ``period`` changes, then Wilder
    smoothing (``alpha = 1 / period``). Returns NaN instead of raising on short
    input; leading NaNs are skipped and a NaN input yields a NaN bar while keeping
    the smoothing state. ``100 * AG / (AG + AL)`` is used (equal to
    ``100 - 100 / (1 + RS)``); NaN when both averages are 0 (flat price).

    Differs from :func:`trend.rsi.rsi` only on non-finite input (there a
    NaN poisons the recursion) and in the last ulp of the final formula. Used as the
    building block of Stochastic RSI and Connors RSI.

    Parameters
    ----------
    values : np.ndarray
        float64 prices (or any series, e.g. an up/down streak).
    period : int
        RSI period (``>= 1``).

    Returns
    -------
    np.ndarray
        float64 RSI in ``[0, 100]``; first valid output at ``first_valid + period``.
    """
    n = values.shape[0]
    out = np.full(n, np.nan, dtype=np.float64)
    delta = np.diff(values, prepend=np.nan)
    finite = np.flatnonzero(~np.isnan(delta))
    if finite.size == 0:
        return out
    s = int(finite[0])
    seed_end = s + period  # exclusive
    if seed_end > n or np.isnan(delta[s:seed_end]).any():
        return out
    gains = np.where(delta > 0, delta, 0.0).tolist()
    losses = np.where(delta < 0, -delta, 0.0).tolist()
    nan_mask = np.isnan(delta).tolist()
    ag = sum(gains[s:seed_end]) / period
    al = sum(losses[s:seed_end]) / period
    res = [float("nan")] * n
    tot = ag + al
    res[seed_end - 1] = 100.0 * ag / tot if tot > 0 else float("nan")
    for i in range(seed_end, n):
        if nan_mask[i]:
            continue
        ag = (ag * (period - 1) + gains[i]) / period
        al = (al * (period - 1) + losses[i]) / period
        tot = ag + al
        if tot > 0:
            res[i] = 100.0 * ag / tot
    return np.asarray(res, dtype=np.float64)
