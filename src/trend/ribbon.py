"""Moving-average ribbon and crossover helpers."""
from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd

from core.smoothing import ema_values
from core.validation import validate_period
from trend._common import as_array, check_aligned, make_series
from trend.moving_averages import dema, hma, tema, wma, zlema
from trend.sma import sma


def _ema(close: pd.Series, period: int) -> pd.Series:
    return make_series(ema_values(as_array(close, "close"), period), close.index)


_KINDS: dict[str, Callable[[pd.Series, int], pd.Series]] = {
    "ema": _ema,
    "sma": sma,
    "wma": wma,
    "hma": hma,
    "dema": dema,
    "tema": tema,
    "zlema": zlema,
}


def ma_ribbon(
    close: pd.Series,
    periods: Sequence[int] = (8, 13, 21, 34, 55),
    kind: str = "ema",
) -> pd.DataFrame:
    """Compute a ribbon of moving averages, one column per period.

    Parameters
    ----------
    close : pd.Series
        Price series.
    periods : sequence of int, default (8, 13, 21, 34, 55)
        Distinct periods (at least two). Columns are sorted fastest to slowest
        (ascending period) and named ``f"{kind}_{period}"``.
    kind : {"ema", "sma", "wma", "hma", "dema", "tema", "zlema"}, default "ema"
        Moving-average family.

    Returns
    -------
    pd.DataFrame
        float64 columns on ``close.index``; each column has its own warm-up
        of NaN bars (shorter than its period never raises).

    Raises
    ------
    ValueError
        On an unknown ``kind``, fewer than two or duplicated periods, or an
        invalid period.
    """
    if kind not in _KINDS:
        raise ValueError(f"unknown kind {kind!r}; expected one of {sorted(_KINDS)}")
    ordered = sorted(periods)
    if len(ordered) < 2:
        raise ValueError("ma_ribbon needs at least two periods")
    if len(set(ordered)) != len(ordered):
        raise ValueError("ma_ribbon periods must be distinct")
    for p in ordered:
        validate_period(p)
    fn = _KINDS[kind]
    return pd.DataFrame({f"{kind}_{p}": fn(close, p) for p in ordered}, index=close.index)


def ribbon_state(ribbon: pd.DataFrame) -> pd.Series:
    """Classify the ribbon ordering on every bar.

    Parameters
    ----------
    ribbon : pd.DataFrame
        Columns ordered fastest to slowest (as returned by :func:`ma_ribbon`).

    Returns
    -------
    pd.Series
        int8: ``+1`` when strictly ``fast > ... > slow`` (bullish stack), ``-1``
        when strictly ``fast < ... < slow`` (bearish stack), ``0`` otherwise
        (tangled ribbon, ties, or any NaN column — warm-up gives 0).
    """
    if ribbon.shape[1] < 2:
        raise ValueError("ribbon needs at least two columns")
    arr = ribbon.to_numpy(dtype=np.float64)
    diffs = arr[:, :-1] - arr[:, 1:]  # NaN where either neighbour is NaN
    bull = (diffs > 0.0).all(axis=1)
    bear = (diffs < 0.0).all(axis=1)
    state = np.where(bull, 1, np.where(bear, -1, 0)).astype(np.int8)
    return pd.Series(state, index=ribbon.index, dtype=np.int8)


def ribbon_width(ribbon: pd.DataFrame, close: pd.Series | None = None) -> pd.Series:
    """Relative width (compression / expansion) of the ribbon.

    Parameters
    ----------
    ribbon : pd.DataFrame
        Ribbon columns (any order).
    close : pd.Series, optional
        Price used as the scale. If omitted, the cross-sectional mean of the
        ribbon columns is used as the price-equivalent scale.

    Returns
    -------
    pd.Series
        ``(max_i MA_i - min_i MA_i) / |scale|`` per bar, dimensionless (0.01 = 1 %).
        NaN while any column is NaN or when the scale is 0.
    """
    arr = ribbon.to_numpy(dtype=np.float64)
    spread = arr.max(axis=1) - arr.min(axis=1)  # NaN-propagating
    if close is None:
        scale = arr.mean(axis=1)
    else:
        check_aligned(ribbon=ribbon.iloc[:, 0], close=close)
        scale = as_array(close, "close")
    scale = np.abs(scale)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(scale > 0.0, spread / scale, np.nan)
    return pd.Series(out, index=ribbon.index, dtype=np.float64)


def ma_cross(fast: pd.Series, slow: pd.Series) -> pd.Series:
    """Detect crossovers between two moving averages.

    Parameters
    ----------
    fast, slow : pd.Series
        Moving averages on the same index.

    Returns
    -------
    pd.Series
        int8 series: ``+1`` on the bar where ``fast`` crosses above ``slow``,
        ``-1`` where it crosses below, ``0`` elsewhere. The cross is decided
        causally against the last bar whose sign of ``fast - slow`` was
        non-zero, so a touch (equality) that falls back to the same side is not
        a cross, while ``-, 0, +`` is one (flagged on the ``+`` bar). A NaN bar
        (warm-up) resets the memory: the first bar after it can never be a
        cross.

    Raises
    ------
    ValueError
        If the indexes differ.
    """
    check_aligned(fast=fast, slow=slow)
    diff = as_array(fast, "fast") - as_array(slow, "slow")
    out = np.zeros(len(diff), dtype=np.int8)
    last = 0
    for t, d in enumerate(diff.tolist()):
        if d != d:
            last = 0
            continue
        s = 1 if d > 0.0 else (-1 if d < 0.0 else 0)
        if s == 0:
            continue
        if last != 0 and s != last:
            out[t] = s
        last = s
    return pd.Series(out, index=fast.index, dtype=np.int8)
