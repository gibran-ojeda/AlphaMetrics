"""Anchored VWAP with a selectable price source.

    AVWAP_t = sum(p_i * v_i) / sum(v_i),   i from the last anchor up to t

Thin wrapper over :func:`volatility.vwap_bands.vwap_bands`
(same cumulative-sum engine): the chosen price ``p`` is passed as
high = low = close so its typical price is exactly ``p``. Unlike
``vwap_bands``, bars before the first anchor are NaN (nothing is anchored
yet). Causal: sums only run over bars <= t.
"""
from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd

from volatility.vwap_bands import vwap_bands
from volume._common import aligned, anchor_array

PriceSource = Literal["hlc3", "hl2", "ohlc4", "close"]


def _price(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    source: str,
    open_: pd.Series | None,
) -> pd.Series:
    if source == "hlc3":
        return (high + low + close) / 3.0
    if source == "hl2":
        return (high + low) / 2.0
    if source == "close":
        return close
    if source == "ohlc4":
        if open_ is None:
            raise ValueError("source='ohlc4' requires open_")
        return (open_ + high + low + close) / 4.0
    raise ValueError(f"source must be one of hlc3, hl2, ohlc4, close; got {source!r}")


def anchored_vwap(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    volume: pd.Series,
    anchor: pd.Series,
    source: PriceSource = "hlc3",
    open_: pd.Series | None = None,
) -> pd.Series:
    """VWAP that restarts on every ``True`` of ``anchor``.

    Parameters
    ----------
    high, low, close, volume : pd.Series
        OHLCV data on the same index.
    anchor : pd.Series of bool
        ``True`` on the bar where each VWAP starts (session open, event...).
    source : {"hlc3", "hl2", "ohlc4", "close"}, default "hlc3"
        Per-bar price used in the average.
    open_ : pd.Series, optional
        Bar open, only needed for ``source="ohlc4"``.

    Returns
    -------
    pd.Series
        Anchored VWAP. NaN before the first anchor and while the cumulative
        volume since the anchor is 0. No other warm-up.
    """
    if open_ is None:
        high, low, close, volume = aligned(high, "high", low=low, close=close, volume=volume)
    else:
        high, low, close, volume, open_ = aligned(
            high, "high", low=low, close=close, volume=volume, open_=open_
        )
    anc = anchor_array(anchor, close.index)
    price = _price(high, low, close, source, open_)
    # vwap_bands ignores NaN volume via cumsum (NaN propagates per bar only)
    vol = volume.where(price.notna(), 0.0).fillna(0.0)
    px = price.fillna(0.0)
    res = vwap_bands(px, px, px, vol, pd.Series(anc, index=close.index), ks=())
    started = np.cumsum(anc) > 0
    return res.vwap.where(started)


def anchored_vwap_from(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    volume: pd.Series,
    start: object,
    source: PriceSource = "hlc3",
    open_: pd.Series | None = None,
) -> pd.Series:
    """VWAP anchored at a single instant (e.g. a swing high/low or an event).

    Parameters
    ----------
    high, low, close, volume : pd.Series
        OHLCV data on the same (sorted) index.
    start : index label
        Anchor instant. If it is not in the index, the first bar with label
        ``>= start`` is used; if no bar qualifies the result is all NaN.
        For a positional anchor pass ``close.index[pos]``.
    source, open_ :
        See :func:`anchored_vwap`.

    Returns
    -------
    pd.Series
        VWAP from ``start`` onwards; NaN before it.

    Notes
    -----
    The function itself is causal, but the anchor choice may not be: a swing
    pivot is only known ``right`` bars after it happens. In a backtest, only
    use values from the swing's *confirmation* bar onwards.
    """
    (close,) = aligned(close, "close")
    idx = close.index
    if not idx.is_monotonic_increasing:
        raise ValueError("index must be monotonic increasing")
    pos = int(idx.searchsorted(start, side="left"))
    anc = np.zeros(len(idx), dtype=bool)
    if pos < len(idx):
        anc[pos] = True
    return anchored_vwap(
        high, low, close, volume, pd.Series(anc, index=idx), source=source, open_=open_
    )
