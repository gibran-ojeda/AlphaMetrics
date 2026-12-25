"""Relative volume (RVOL) and robust volume spikes.

``rvol`` compares a bar with the SAME time slot of previous days/weeks, which
removes the strong intraday seasonality of volume (session opens, funding
times, US cash open...). ``rvol_simple`` compares with the immediately
preceding bars. Both exclude the current bar from the baseline (causal).
"""
from __future__ import annotations

from typing import Literal, NamedTuple, overload

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from core.validation import validate_period, validate_series

_MAD_TO_SIGMA = 1.4826  # 1 / Phi^-1(3/4): MAD -> sigma under normality
_MEANAD_TO_SIGMA = 1.2533  # sqrt(pi / 2): mean absolute deviation -> sigma


class RvolResult(NamedTuple):
    """``rvol(..., fallback="simple")``: values and where the fallback was used."""

    rvol: pd.Series
    """RVOL by slot where defined, else the simple RVOL."""
    fallback: pd.Series
    """Bool: ``True`` where the value comes from ``rvol_simple`` (slot history short)."""


@overload
def rvol(
    volume: pd.Series,
    lookback: int = ...,
    by: Literal["time_of_day", "time_of_week"] = ...,
    min_periods: int | None = ...,
    *,
    fallback: Literal["none"] = ...,
    fallback_period: int = ...,
) -> pd.Series: ...


@overload
def rvol(
    volume: pd.Series,
    lookback: int = ...,
    by: Literal["time_of_day", "time_of_week"] = ...,
    min_periods: int | None = ...,
    *,
    fallback: Literal["simple"],
    fallback_period: int = ...,
) -> RvolResult: ...


def rvol(
    volume: pd.Series,
    lookback: int = 20,
    by: Literal["time_of_day", "time_of_week"] = "time_of_day",
    min_periods: int | None = None,
    *,
    fallback: Literal["none", "simple"] = "none",
    fallback_period: int = 20,
) -> pd.Series | RvolResult:
    """Relative volume against the same time slot of previous days/weeks.

    Parameters
    ----------
    volume : pd.Series
        Bar volume with a monotonic increasing ``DatetimeIndex`` (any
        timeframe).
    lookback : int, default 20
        Number of previous occurrences of the slot in the baseline: days for
        ``by="time_of_day"``, weeks for ``by="time_of_week"``.
    by : {"time_of_day", "time_of_week"}, default "time_of_day"
        Slot key: wall-clock hour:minute:second of the bar label, optionally
        combined with the weekday. Evaluated in the index timezone (convert
        the index first to use exchange-local slots).
    min_periods : int, optional
        Minimum valid (non-NaN) previous occurrences required; defaults to
        ``lookback``.
    fallback : {"none", "simple"}, default "none"
        ``"simple"``: where the slot RVOL is NaN (short history, zero
        baseline) use :func:`rvol_simple` over ``fallback_period`` bars, and
        return a :class:`RvolResult` with the mask of those bars.
    fallback_period : int, default 20
        Window of the simple fallback.

    Returns
    -------
    pd.Series or RvolResult
        ``volume_t / mean(volume of the previous lookback bars with the same
        slot)``. NaN during warm-up (fewer than ``min_periods`` previous
        occurrences of the slot, i.e. ~``lookback`` days/weeks), when the
        baseline is 0, or when ``volume_t`` is NaN. With ``fallback="simple"``
        a ``RvolResult(rvol, fallback)`` (both causal).

    Raises
    ------
    TypeError
        If the index is not a ``DatetimeIndex``.
    ValueError
        On invalid parameters or a non-monotonic index.

    Notes
    -----
    The baseline uses the previous *occurrences* of the slot, not calendar
    days: if a slot is missing on some days (data gaps, closed markets) the
    window reaches further back. Zero-volume bars (e.g. metals while the
    underlying is closed) are part of the baseline and lower it.
    """
    validate_period(lookback, "lookback")
    if min_periods is None:
        min_periods = lookback
    validate_period(min_periods, "min_periods")
    if min_periods > lookback:
        raise ValueError(f"min_periods ({min_periods}) must be <= lookback ({lookback})")
    if by not in ("time_of_day", "time_of_week"):
        raise ValueError(f"by must be 'time_of_day' or 'time_of_week', got {by!r}")
    if fallback not in ("none", "simple"):
        raise ValueError(f"fallback must be 'none' or 'simple', got {fallback!r}")
    validate_period(fallback_period, "fallback_period")
    volume = validate_series(volume, "volume", min_length=0)
    idx = volume.index
    if not isinstance(idx, pd.DatetimeIndex):
        raise TypeError("rvol requires a DatetimeIndex")
    if not idx.is_monotonic_increasing:
        raise ValueError("volume index must be monotonic increasing")

    n = len(volume)
    key = (
        idx.hour.to_numpy(dtype=np.int64) * 3600
        + idx.minute.to_numpy(dtype=np.int64) * 60
        + idx.second.to_numpy(dtype=np.int64)
    )
    if by == "time_of_week":
        key = key + idx.day_of_week.to_numpy(dtype=np.int64) * 86_400

    v = volume.to_numpy()
    pos = np.arange(n)
    order = np.lexsort((pos, key))  # by slot, then chronological
    k_sorted = key[order]
    v_sorted = v[order]

    new_group = np.ones(n, dtype=bool)
    new_group[1:] = k_sorted[1:] != k_sorted[:-1]
    group_start = np.maximum.accumulate(np.where(new_group, pos, 0))

    ok = np.isfinite(v_sorted)
    cs_v = np.concatenate(([0.0], np.cumsum(np.where(ok, v_sorted, 0.0))))
    cs_n = np.concatenate(([0], np.cumsum(ok)))
    lo = np.maximum(pos - lookback, group_start)  # previous `lookback` of the slot
    win_sum = cs_v[pos] - cs_v[lo]
    win_cnt = cs_n[pos] - cs_n[lo]
    base_sorted = np.full(n, np.nan)
    has = win_cnt >= min_periods
    base_sorted[has] = win_sum[has] / win_cnt[has]

    base = np.empty(n)
    base[order] = base_sorted
    base[base <= 0] = np.nan
    out = pd.Series(v / base, index=idx, name=volume.name)
    if fallback == "none":
        return out
    use = out.isna() & volume.notna()
    simple = rvol_simple(volume, fallback_period)
    mask = use & simple.notna()
    return RvolResult(rvol=out.where(~mask, simple),
                      fallback=pd.Series(mask.to_numpy(dtype=bool), index=idx, dtype=bool))


def rvol_simple(volume: pd.Series, period: int = 20) -> pd.Series:
    """Volume relative to the mean of the previous ``period`` bars.

    Parameters
    ----------
    volume : pd.Series
        Bar volume.
    period : int, default 20
        Baseline window (current bar excluded).

    Returns
    -------
    pd.Series
        ``volume_t / mean(volume_{t-period} .. volume_{t-1})``. The first
        ``period`` bars are NaN (warm-up); NaN if the baseline is 0 or has a
        NaN inside.
    """
    validate_period(period)
    volume = validate_series(volume, "volume", min_length=0)
    base = volume.shift(1).rolling(period, min_periods=period).mean()
    return volume / base.where(base > 0)


def volume_spike(volume: pd.Series, period: int = 20, z: float = 2.0) -> pd.Series:
    """Flag bars whose volume is a robust z-score outlier above recent bars.

    Parameters
    ----------
    volume : pd.Series
        Bar volume.
    period : int, default 20
        Baseline window of previous bars (current bar excluded).
    z : float, default 2.0
        Threshold (> 0) on the robust z-score.

    Returns
    -------
    pd.Series of bool
        ``True`` where ``(v_t - median) / scale >= z`` with median and scale
        of ``v_{t-period} .. v_{t-1}``. ``False`` during the ``period``-bar
        warm-up and when the bar or any baseline bar is NaN.

    Notes
    -----
    ``scale = 1.4826 * MAD`` (median absolute deviation). When the MAD is 0
    (more than half of the window identical, e.g. runs of zero volume) it
    falls back to ``1.2533 * mean absolute deviation`` from the median; if the
    window is fully constant, any volume strictly above it is a spike.
    Only upside spikes are flagged.
    """
    validate_period(period)
    if not z > 0:
        raise ValueError(f"z must be > 0, got {z}")
    volume = validate_series(volume, "volume", min_length=0)
    v = volume.to_numpy()
    n = len(v)
    out = np.zeros(n, dtype=bool)
    if n > period:
        win = sliding_window_view(v[:-1], period)  # row j -> bars j .. j+period-1
        cur = v[period:]
        med = np.median(win, axis=1)
        dev = np.abs(win - med[:, None])
        scale = _MAD_TO_SIGMA * np.median(dev, axis=1)
        mean_scale = _MEANAD_TO_SIGMA * dev.mean(axis=1)
        scale = np.where(scale > 0, scale, mean_scale)
        with np.errstate(divide="ignore", invalid="ignore"):
            zscore = (cur - med) / scale
        spike = np.where(scale > 0, zscore >= z, cur > med)
        out[period:] = spike & np.isfinite(cur) & np.isfinite(med)
    return pd.Series(out, index=volume.index, name=volume.name)
