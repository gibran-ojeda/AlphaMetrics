"""Causal OHLCV resampling, higher-timeframe alignment and gap detection."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd

from intraday._time import as_utc_index, epoch_seconds
from intraday.types import Gap

_REQUIRED = ("open", "high", "low", "close")
_SUM_COLUMNS = ("volume", "quote_volume", "trades")
_SUM_MIN_COUNT_COLUMNS = ("taker_buy_volume",)


def infer_base_minutes(index: pd.Index) -> int:
    """Infer the base timeframe (in minutes) of a bar index.

    The base step is the MOST COMMON positive difference between consecutive
    timestamps, so isolated gaps do not distort it.

    Parameters
    ----------
    index : pd.DatetimeIndex
        Bar open times (UTC or naive-UTC).

    Returns
    -------
    int
        Minutes per base bar.

    Raises
    ------
    TypeError
        If ``index`` is not a ``DatetimeIndex``.
    ValueError
        If fewer than 2 distinct timestamps exist or the step is not a whole
        number of minutes.
    """
    secs = np.unique(epoch_seconds(as_utc_index(index)))
    if secs.size < 2:
        raise ValueError("cannot infer the base timeframe from fewer than 2 bars")
    diffs = np.diff(secs)
    values, counts = np.unique(diffs, return_counts=True)
    step = int(values[np.argmax(counts)])
    if step % 60 != 0:
        raise ValueError(f"base step of {step}s is not a whole number of minutes")
    return step // 60


def resample_ohlcv(
    df: pd.DataFrame,
    minutes: int,
    *,
    origin: Literal["epoch", "start"] = "epoch",
    base_minutes: int | None = None,
    now: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Aggregate OHLCV bars into coarser bars of ``minutes`` minutes.

    Buckets are aligned to the Unix epoch like Binance klines (5m bars open at
    :00, :05, ...; 1h bars at :00; 2m and 3m also epoch-aligned). Bars are
    labelled by their OPEN time.

    Parameters
    ----------
    df : pd.DataFrame
        Bars indexed by open time (``DatetimeIndex``, UTC or naive-UTC) with
        lowercase columns ``open, high, low, close`` and optionally ``volume``,
        ``quote_volume``, ``trades``, ``taker_buy_volume``. Other columns are
        dropped. Unsorted input is sorted.
    minutes : int
        Target bar length. Must be a multiple of the base timeframe.
    origin : {"epoch", "start"}, default "epoch"
        ``"epoch"`` aligns buckets to 1970-01-01T00:00Z. ``"start"`` aligns
        them to the first timestamp of ``df``.
    base_minutes : int, optional
        Base timeframe of ``df``. Inferred with :func:`infer_base_minutes` when
        omitted (needs at least 2 bars).
    now : pd.Timestamp, optional
        Current time. When given, a bucket is only ``complete`` once its end
        (``open + minutes``) is ``<= now``. Naive values are taken as UTC.

    Returns
    -------
    pd.DataFrame
        Columns ``open, high, low, close`` (plus the volume columns present)
        and two extras: ``n_bars`` (int64, base bars present in the bucket)
        and ``complete`` (bool). Index = bucket open times (UTC-aware when the
        input was aware, naive-UTC otherwise). Buckets without any base bar
        do NOT appear: gaps are never filled or invented.

    Raises
    ------
    ValueError
        If required columns are missing, ``minutes`` is not a positive multiple
        of the base timeframe, or ``origin`` is unknown.
    TypeError
        If the index is not a ``DatetimeIndex``.

    Notes
    -----
    ``open`` = first, ``high`` = max, ``low`` = min, ``close`` = last (NaN
    values are skipped). ``volume``, ``quote_volume`` and ``trades`` are sums;
    ``taker_buy_volume`` is a sum with ``min_count=1`` so an all-NaN bucket
    stays NaN.

    ``complete`` is ``n_bars == minutes / base_minutes`` and, if ``now`` is
    given, ``bucket_end <= now``. Without ``now`` the decision is by count
    only: the last bucket is flagged complete as soon as all its base bars are
    present (the base bars are assumed closed), and incomplete if some are
    missing (still forming or gap). A first bucket that starts mid-way also has
    ``n_bars`` short and is incomplete.

    Causal and stable: resampling a prefix of ``df`` gives exactly the same
    rows as resampling the whole frame, except possibly the last bucket of the
    prefix. When ``minutes`` equals the base timeframe the result is a copy of
    the input with the two extra columns.
    """
    if not isinstance(minutes, int) or isinstance(minutes, bool) or minutes < 1:
        raise ValueError(f"minutes must be a positive integer, got {minutes!r}")
    if origin not in ("epoch", "start"):
        raise ValueError(f"origin must be 'epoch' or 'start', got {origin!r}")
    index = as_utc_index(df.index)
    missing_cols = [c for c in _REQUIRED if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    value_cols = list(_REQUIRED) + [
        c for c in (*_SUM_COLUMNS, *_SUM_MIN_COUNT_COLUMNS) if c in df.columns
    ]
    out_cols = [*value_cols, "n_bars", "complete"]
    out_index = pd.DatetimeIndex([], tz="UTC" if df.index.tz is not None else None)
    if len(df) == 0:
        empty = pd.DataFrame({c: pd.Series(dtype="float64") for c in value_cols}, index=out_index)
        empty["n_bars"] = pd.Series(dtype="int64")
        empty["complete"] = pd.Series(dtype="bool")
        return empty[out_cols]

    base = base_minutes if base_minutes is not None else infer_base_minutes(index)
    if not isinstance(base, int) or base < 1:
        raise ValueError(f"base_minutes must be a positive integer, got {base!r}")
    if minutes < base or minutes % base != 0:
        raise ValueError(f"minutes ({minutes}) must be a multiple of the base timeframe ({base}m)")
    expected = minutes // base

    data = df[value_cols].astype("float64")
    data.index = index
    if not index.is_monotonic_increasing:
        data = data.sort_index()
        index = data.index

    secs = epoch_seconds(index)
    width = minutes * 60
    anchor = 0 if origin == "epoch" else int(secs[0])
    bucket = anchor + ((secs - anchor) // width) * width

    grouped = data.groupby(bucket, sort=True)
    agg = pd.DataFrame(
        {
            "open": grouped["open"].first(),
            "high": grouped["high"].max(),
            "low": grouped["low"].min(),
            "close": grouped["close"].last(),
        }
    )
    for col in value_cols:
        if col in _SUM_COLUMNS:
            agg[col] = grouped[col].sum()
        elif col in _SUM_MIN_COUNT_COLUMNS:
            agg[col] = grouped[col].sum(min_count=1)
    agg = agg[value_cols]
    n_bars = grouped.size().astype("int64")

    bucket_secs = np.asarray(agg.index, dtype=np.int64)
    complete = np.asarray(n_bars.to_numpy() == expected, dtype=bool)
    if now is not None:
        now_ts = pd.Timestamp(now)
        now_ts = now_ts.tz_localize("UTC") if now_ts.tzinfo is None else now_ts.tz_convert("UTC")
        now_secs = int(now_ts.timestamp() // 1)
        complete &= (bucket_secs + width) <= now_secs

    unit = index.unit
    stamps = pd.DatetimeIndex(bucket_secs.astype("datetime64[s]"), tz="UTC").as_unit(unit)
    if df.index.tz is None:
        stamps = stamps.tz_localize(None)
    agg.index = stamps
    agg["n_bars"] = n_bars.to_numpy()
    agg["complete"] = complete
    return agg


def align_htf(
    series_htf: pd.Series,
    index_ltf: pd.DatetimeIndex,
    *,
    htf_minutes: int | None = None,
) -> pd.Series:
    """Project a higher-timeframe series onto a lower-timeframe index, no look-ahead.

    ``series_htf`` is indexed by the OPEN time of each higher-timeframe bar.
    A value computed on a bar is only knowable once that bar has CLOSED, i.e.
    at ``open + htf_minutes``. Each lower-timeframe bar therefore sees the
    value of the last higher-timeframe bar already closed at its own open time.
    The value of the higher-timeframe bar still forming is never exposed.

    Parameters
    ----------
    series_htf : pd.Series
        Higher-timeframe series (e.g. a 1h EMA) indexed by bar open time.
    index_ltf : pd.DatetimeIndex
        Lower-timeframe bar open times to project onto.
    htf_minutes : int, optional
        Length of a higher-timeframe bar. Inferred from ``series_htf.index``
        (needs at least 2 bars) when omitted.

    Returns
    -------
    pd.Series
        float64 series on ``index_ltf``. NaN before the first higher-timeframe
        bar has closed, and wherever the source value itself is NaN (NaN is not
        forward-filled over).

    Raises
    ------
    ValueError
        If ``htf_minutes`` cannot be determined or is not positive.
    TypeError
        If either index is not a ``DatetimeIndex``.

    Notes
    -----
    ``out[t] = htf[k]`` where ``k`` is the latest bar with
    ``open_k + htf_minutes <= t``. This is the time-based equivalent of
    ``htf.shift(1).reindex(ltf, method="ffill")`` and stays correct when
    higher-timeframe bars are missing.
    """
    htf = series_htf.astype("float64")
    htf_index = as_utc_index(htf.index)
    if not htf_index.is_monotonic_increasing:
        order = np.argsort(np.asarray(htf_index.asi8), kind="stable")
        htf = htf.iloc[order]
        htf_index = htf_index[order]
    period = htf_minutes if htf_minutes is not None else infer_base_minutes(htf_index)
    if not isinstance(period, int) or period < 1:
        raise ValueError(f"htf_minutes must be a positive integer, got {period!r}")

    available = epoch_seconds(htf_index) + period * 60
    ltf_secs = epoch_seconds(as_utc_index(index_ltf))
    pos = np.searchsorted(available, ltf_secs, side="right") - 1
    values = htf.to_numpy(dtype="float64")
    if len(values) == 0:
        out = np.full(len(ltf_secs), np.nan)
    else:
        out = np.where(pos >= 0, values[np.clip(pos, 0, None)], np.nan)
    return pd.Series(out, index=index_ltf, name=series_htf.name, dtype="float64")


def find_gaps(index: pd.Index, minutes: int) -> list[Gap]:
    """List runs of missing bars in a regular grid of ``minutes``-minute bars.

    Parameters
    ----------
    index : pd.DatetimeIndex
        Bar open times, sorted ascending.
    minutes : int
        Expected step between consecutive bars.

    Returns
    -------
    list[Gap]
        One entry per hole, in chronological order; ``start``/``end`` are the
        open times of the first and last MISSING bars. Empty when the series is
        continuous. Duplicated timestamps are ignored.

    Raises
    ------
    ValueError
        If ``minutes`` is not a positive integer.
    """
    if not isinstance(minutes, int) or isinstance(minutes, bool) or minutes < 1:
        raise ValueError(f"minutes must be a positive integer, got {minutes!r}")
    utc = as_utc_index(index)
    if len(utc) < 2:
        return []
    secs = epoch_seconds(utc)
    step = minutes * 60
    diffs = np.diff(secs)
    holes = np.flatnonzero(diffs > step)
    gaps: list[Gap] = []
    for i in holes:
        missing = int(diffs[i] // step) - (1 if diffs[i] % step == 0 else 0)
        if missing < 1:
            continue
        first = utc[i] + pd.Timedelta(minutes=minutes)
        last = first + pd.Timedelta(minutes=minutes * (missing - 1))
        gaps.append(Gap(start=first, end=last, missing=missing))
    return gaps


def is_flat_bar(
    open_: pd.Series,
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    volume: pd.Series | None = None,
) -> pd.Series:
    """Flag flat bars: ``open == high == low == close`` with zero volume.

    Typical of metals perpetuals when the underlying market is closed: the
    exchange keeps printing candles that carry no information.

    Parameters
    ----------
    open_, high, low, close : pd.Series
        Aligned price series.
    volume : pd.Series, optional
        If given, the bar must also have ``volume == 0``; if omitted only the
        price condition is checked.

    Returns
    -------
    pd.Series
        Boolean series on the input index. NaN prices give False.
    """
    flat = (open_ == high) & (high == low) & (low == close)
    if volume is not None:
        flat = flat & (volume == 0)
    return flat.astype(bool)


__all__ = ["align_htf", "find_gaps", "infer_base_minutes", "is_flat_bar", "resample_ohlcv"]
