"""Shared rolling-window utilities on ``float64`` ndarrays.

Every function is causal (output ``t`` only reads inputs ``<= t``), allocates
bounded temporaries (windows are processed in chunks) and returns NaN instead of
raising when the series is shorter than the window. The indicator subpackages
(momentum, trend, volatility, structure, ...) build on these instead of keeping
private copies.

Two deliberately different "percent rank" definitions live in the package and are
NOT interchangeable: :func:`rolling_percent_rank` (this module; window includes the
current bar, ties count half, range 0..100 with min = 0 and max = 100) and
``momentum.percent_rank`` (Connors: current bar excluded, strictly-less
count over ``period``).
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Literal

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.intp]

#: Maximum number of window elements materialised per chunk (bounds memory).
CHUNK_ELEMS = 2_000_000


def nan_array(n: int) -> FloatArray:
    """float64 array of ``n`` NaN."""
    return np.full(n, np.nan, dtype=np.float64)


def shift(x: FloatArray, k: int = 1) -> FloatArray:
    """Causal lag: ``out[t] = x[t - k]`` (NaN for the first ``k`` bars), ``k >= 0``."""
    out = nan_array(x.shape[0])
    if k < x.shape[0]:
        out[k:] = x[: x.shape[0] - k]
    return out


def safe_div(num: FloatArray, den: FloatArray) -> FloatArray:
    """Element-wise ``num / den`` with NaN where ``den == 0`` (never inf, no warnings)."""
    out = nan_array(num.shape[0])
    ok = den != 0.0
    np.divide(num, den, out=out, where=ok)
    return out


def rolling_apply(
    x: FloatArray, window: int, reducer: Callable[[FloatArray], FloatArray]
) -> FloatArray:
    """Apply ``reducer`` (2-D array -> 1-D, along axis 1) to every full window.

    Windows are computed exactly (no online add/subtract drift), in chunks to
    bound memory. The first ``window - 1`` outputs are NaN. A window containing
    NaN yields whatever ``reducer`` does with NaN (numpy reducers propagate it).
    """
    n = x.shape[0]
    out = nan_array(n)
    if n < window:
        return out
    view = sliding_window_view(x, window)
    step = max(1, CHUNK_ELEMS // window)
    for s in range(0, view.shape[0], step):
        e = min(s + step, view.shape[0])
        out[window - 1 + s : window - 1 + e] = reducer(view[s:e])
    return out


def rolling_sum(x: FloatArray, window: int) -> FloatArray:
    """Exact rolling sum over ``window`` bars (current included; NaN in window -> NaN)."""
    return rolling_apply(x, window, lambda w: np.asarray(w.sum(axis=1), dtype=np.float64))


def rolling_mean(x: FloatArray, window: int) -> FloatArray:
    """Exact rolling mean over ``window`` bars (current included; NaN in window -> NaN)."""
    return rolling_apply(x, window, lambda w: np.asarray(w.mean(axis=1), dtype=np.float64))


def rolling_max(x: FloatArray, window: int) -> FloatArray:
    """Rolling maximum over ``window`` bars (current included; NaN in window -> NaN)."""
    return rolling_apply(x, window, lambda w: np.asarray(w.max(axis=1), dtype=np.float64))


def rolling_min(x: FloatArray, window: int) -> FloatArray:
    """Rolling minimum over ``window`` bars (current included; NaN in window -> NaN)."""
    return rolling_apply(x, window, lambda w: np.asarray(w.min(axis=1), dtype=np.float64))


def rolling_linreg(
    y: FloatArray, period: int
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray, FloatArray]:
    """Rolling least-squares line over the last ``period`` values.

    Returns full-length ``(value, slope, intercept, r2, resid_std)`` arrays where,
    inside each window, ``x = 0..period-1``:

    * ``value`` - line evaluated at the last bar (TradingView ``ta.linreg(src, n, 0)``),
    * ``slope`` - per bar, ``intercept`` - line at the first bar of the window
      (``value = intercept + slope * (period - 1)``),
    * ``r2`` - coefficient of determination in ``[0, 1]`` (NaN for a constant window),
    * ``resid_std`` - population (ddof = 0) standard deviation of the residuals.

    Sums are centred (deviations from the window mean) so that price levels like
    6e4 do not cancel digits. The first ``period - 1`` outputs are NaN (all NaN when
    ``len(y) < period``); a NaN inside a window yields NaN. Requires ``period >= 2``
    (the callers validate it).
    """
    n = len(y)
    shape = (n,)
    value = np.full(shape, np.nan)
    slope = np.full(shape, np.nan)
    intercept = np.full(shape, np.nan)
    r2 = np.full(shape, np.nan)
    std = np.full(shape, np.nan)
    m = n - period + 1
    if m <= 0:
        return value, slope, intercept, r2, std

    ybar = rolling_sum(y, period)[period - 1 :] / period
    w = np.arange(period, dtype=np.float64) - (period - 1) / 2.0
    sxx = period * (period * period - 1.0) / 12.0
    sxy = np.zeros(m)
    syy = np.zeros(m)
    for k in range(period):
        d = y[k : k + m] - ybar
        sxy += w[k] * d
        syy += d * d

    half = (period - 1) / 2.0
    b = sxy / sxx
    rel_flat = 1e-12  # relative tolerance below which a window counts as constant
    flat = syy <= period * (np.abs(ybar) * rel_flat) ** 2
    resid_ss = np.where(flat, 0.0, np.maximum(syy - b * sxy, 0.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        r_sq = np.where(flat, np.nan, np.clip(sxy * sxy / (sxx * syy), 0.0, 1.0))
    sl = slice(period - 1, None)
    value[sl] = ybar + b * half
    slope[sl] = b
    intercept[sl] = ybar - b * half
    r2[sl] = r_sq
    std[sl] = np.sqrt(resid_ss / period)
    return value, slope, intercept, r2, std


def rolling_percent_rank(
    values: FloatArray, lookback: int, min_periods: int | None = None
) -> FloatArray:
    """Rolling percentile rank (0..100) of the current value in its window.

    The window holds the last ``lookback`` bars, current one included. With
    ``n`` valid values in the window, ``less`` of them strictly below the
    current value and ``equal`` (excluding itself) tied with it::

        rank = 100 * (less + 0.5 * equal) / (n - 1)

    so the window minimum is 0, the maximum is 100 and a constant window is
    exactly 50. NaN when the current value is NaN or fewer than ``min_periods``
    (default ``lookback``) valid values are in the window, or ``n < 2``.

    Not the Connors definition: see ``momentum.percent_rank``.
    """
    mp = lookback if min_periods is None else min_periods
    arr = np.asarray(values, dtype=np.float64)
    n_bars = arr.shape[0]
    out = nan_array(n_bars)
    if n_bars == 0:
        return out

    padded = np.concatenate([np.full(lookback - 1, np.nan), arr])
    windows = sliding_window_view(padded, lookback)  # (n_bars, lookback), no copy
    chunk = 20_000
    for start in range(0, n_bars, chunk):
        w = windows[start : start + chunk]
        cur = arr[start : start + chunk]
        valid = ~np.isnan(w)
        n_valid = valid.sum(axis=1)
        less = ((w < cur[:, None]) & valid).sum(axis=1)
        equal = ((w == cur[:, None]) & valid).sum(axis=1) - 1  # drop the bar itself
        with np.errstate(invalid="ignore", divide="ignore"):
            rank = 100.0 * (less + 0.5 * equal) / (n_valid - 1)
        ok = ~np.isnan(cur) & (n_valid >= max(mp, 2))
        out[start : start + chunk] = np.where(ok, rank, np.nan)
    return out


def pivot_positions(
    values: FloatArray, left: int, right: int, kind: Literal["low", "high"]
) -> IntArray:
    """Positions ``p`` of confirmed pivots (sorted); each is known at ``p + right``.

    A pivot low needs ``values[p] < values[p-left:p]`` (strict) and
    ``values[p] <= values[p+1:p+right+1]`` (non-strict); a pivot high mirrors it
    (``>`` on the left, ``>=`` on the right). Strictness on the left only means a
    plateau of equal extremes yields one pivot (its first bar). A NaN anywhere in
    the window disqualifies the candidate. Causal when the result is published at the
    confirmation bar ``p + right`` (never at ``p``).

    This is the single pivot rule of the package, shared by
    ``momentum.divergence`` and ``structure.swing_points``
    (both use the same tie convention).
    """
    n = values.shape[0]
    width = left + right + 1
    if n < width:
        return np.empty(0, dtype=np.intp)
    view = sliding_window_view(values, width)
    step = max(1, CHUNK_ELEMS // width)
    found: list[IntArray] = []
    for s in range(0, view.shape[0], step):
        w = view[s : s + step]
        centre = w[:, left : left + 1]
        if kind == "low":
            ok = (centre < w[:, :left]).all(axis=1) & (centre <= w[:, left + 1 :]).all(axis=1)
        else:
            ok = (centre > w[:, :left]).all(axis=1) & (centre >= w[:, left + 1 :]).all(axis=1)
        found.append(np.flatnonzero(ok) + s + left)
    return np.concatenate(found).astype(np.intp)
