"""Bar volume delta and cumulative volume delta (CVD) from taker-buy volume.

Binance klines report, per bar, the total traded ``volume`` and the part of
it initiated by aggressive buyers (``taker_buy_volume``). With
``taker_sell = volume - taker_buy``::

    delta_t       = taker_buy_t - taker_sell_t = 2 * taker_buy_t - volume_t
    delta_ratio_t = delta_t / volume_t                       in [-1, 1]
    cvd_t         = sum(delta_i) over the current anchor period, i <= t

This is order flow *at bar resolution*: the intra-bar sequence of trades is
unknown, so footprint-style concepts (delta at price, true absorption) can
only be approximated. All functions are causal (no look-ahead, no warm-up).

``taker_buy_volume`` may be NaN on old history: delta and ratio are NaN on
those bars and the CVD handles the gap according to ``on_gap``.
"""
from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd

from volume._common import aligned, anchor_array


def volume_delta(volume: pd.Series, taker_buy_volume: pd.Series) -> pd.Series:
    """Per-bar volume delta (aggressive buys minus aggressive sells).

    Parameters
    ----------
    volume : pd.Series
        Total bar volume (base asset).
    taker_buy_volume : pd.Series
        Taker-buy volume of the bar, aligned to ``volume``. NaN allowed.

    Returns
    -------
    pd.Series
        ``2 * taker_buy_volume - volume`` (float64). NaN where either input is
        NaN. No warm-up.

    Notes
    -----
    No clipping is applied: if a vendor reports ``taker_buy > volume`` the
    delta exceeds ``volume`` and the inconsistency stays visible.
    """
    volume, taker_buy = aligned(volume, "volume", taker_buy_volume=taker_buy_volume)
    return 2.0 * taker_buy - volume


def delta_ratio(volume: pd.Series, taker_buy_volume: pd.Series) -> pd.Series:
    """Volume delta normalised by bar volume, in ``[-1, 1]``.

    Parameters
    ----------
    volume, taker_buy_volume : pd.Series
        See :func:`volume_delta`.

    Returns
    -------
    pd.Series
        ``delta / volume`` clipped to ``[-1, 1]``; +1 means every contract was
        bought aggressively. NaN where ``volume == 0`` (no trades, undefined)
        or where an input is NaN. No warm-up.
    """
    volume, taker_buy = aligned(volume, "volume", taker_buy_volume=taker_buy_volume)
    ratio = (2.0 * taker_buy - volume) / volume.replace(0.0, np.nan)
    return ratio.clip(lower=-1.0, upper=1.0)


def cvd(
    volume: pd.Series,
    taker_buy_volume: pd.Series,
    anchor: pd.Series | None = None,
    on_gap: Literal["carry", "reset"] = "carry",
) -> pd.Series:
    """Cumulative volume delta, optionally reset at session anchors.

    Parameters
    ----------
    volume, taker_buy_volume : pd.Series
        See :func:`volume_delta`.
    anchor : pd.Series of bool, optional
        ``True`` on the first bar of each session/period; the running sum
        restarts there (the anchor bar's own delta is the first term). Bars
        before the first ``True`` form their own leading period. ``None``
        accumulates over the whole series.
    on_gap : {"carry", "reset"}, default "carry"
        How to resume after bars whose delta is NaN (missing taker data):

        - ``"carry"``: NaN bars contribute nothing; the CVD resumes from the
          last valid level, as if the gap had zero net delta.
        - ``"reset"``: the first valid bar after a NaN run starts a new
          running sum from 0 (levels before and after the gap are not
          comparable).

    Returns
    -------
    pd.Series
        Running sum of the delta (float64). NaN on bars whose delta is NaN
        (the level is unknown there). No warm-up.

    Raises
    ------
    ValueError
        If ``on_gap`` is invalid or ``anchor`` is misaligned.
    """
    if on_gap not in ("carry", "reset"):
        raise ValueError(f"on_gap must be 'carry' or 'reset', got {on_gap!r}")
    delta = volume_delta(volume, taker_buy_volume)
    n = len(delta)
    valid = delta.notna().to_numpy()

    breaks = np.zeros(n, dtype=bool)
    if anchor is not None:
        breaks |= anchor_array(anchor, delta.index)
    if on_gap == "reset" and n > 1:
        # first valid bar right after an invalid one
        breaks[1:] |= valid[1:] & ~valid[:-1]
    group = np.cumsum(breaks)

    running = delta.fillna(0.0).groupby(group).cumsum()
    return running.where(valid)
