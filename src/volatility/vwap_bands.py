"""Anchored VWAP with volume-weighted standard deviation bands.

VWAP_t   = sum(p_i * v_i) / sum(v_i)          with p = (H + L + C) / 3
sigma_t  = sqrt( sum(v_i * (p_i - VWAP_t)^2) / sum(v_i) )
band_k   = VWAP +/- k * sigma

Sums run from the most recent anchor bar (session open, daily anchor) up to
``t`` inclusive — no look-ahead. The sigma identity used is the streaming
form ``E_w[p^2] - E_w[p]^2`` so everything reduces to cumulative sums.

Unlike :func:`volatility.vwap.vwap`, the reset points are an
explicit boolean series (session calendars are not derivable from the index).
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from core.types import VwapBandsResult
from core.validation import validate_series


def vwap_bands(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    volume: pd.Series,
    anchor: pd.Series,
    ks: Sequence[float] = (1.0, 2.0, 3.0),
) -> VwapBandsResult:
    """Compute anchored VWAP and volume-weighted sigma bands.

    Parameters
    ----------
    high, low, close, volume : pd.Series
        OHLCV data.
    anchor : pd.Series
        Boolean series aligned to the price index. ``True`` marks the first
        bar of a new anchor period (session open / daily anchor). Bars before
        the first ``True`` form their own leading group.
    ks : sequence of float, default (1.0, 2.0, 3.0)
        Band widths in sigmas. Result columns are named ``str(k)``.

    Returns
    -------
    VwapBandsResult
        .vwap, .sigma (NaN where cumulative volume is zero), and
        .upper/.lower DataFrames with one column per ``k``.
    """
    high = validate_series(high, "high")
    low = validate_series(low, "low")
    close = validate_series(close, "close")
    volume = validate_series(volume, "volume")
    if not anchor.index.equals(close.index):
        raise ValueError("anchor index must match price index")

    tp = (high + low + close) / 3.0
    group = anchor.astype(bool).cumsum()

    cum_v = volume.groupby(group).cumsum()
    cum_pv = (tp * volume).groupby(group).cumsum()
    cum_p2v = (tp * tp * volume).groupby(group).cumsum()

    denom = cum_v.replace(0, np.nan)
    vwap = cum_pv / denom
    var = (cum_p2v / denom - vwap * vwap).clip(lower=0.0)
    sigma = np.sqrt(var)

    upper = pd.DataFrame({str(k): vwap + k * sigma for k in ks}, index=close.index)
    lower = pd.DataFrame({str(k): vwap - k * sigma for k in ks}, index=close.index)
    return VwapBandsResult(vwap=vwap, sigma=sigma, upper=upper, lower=lower)
