"""ATR bands (volatility stops / envelopes).

basis = "close":     upper = close + mult * ATR,  lower = close - mult * ATR
basis = "hl2":       upper = (H + L)/2 + mult * ATR, lower = (H + L)/2 - mult * ATR
basis = "high_low":  upper = high + mult * ATR,   lower = low - mult * ATR

The last variant is the classic protective-stop envelope: the bands hug the
bar extremes instead of the close.
"""
from __future__ import annotations

from typing import Literal

import pandas as pd

from core.validation import validate_period
from volatility._common import check_positive, ohlc
from volatility.atr import atr
from volatility.types import AtrBandsResult

AtrBasis = Literal["close", "hl2", "high_low"]


def atr_bands(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    period: int = 14,
    mult: float = 2.0,
    basis: AtrBasis = "close",
) -> AtrBandsResult:
    """Compute bands at ``mult`` ATRs from a price basis.

    Parameters
    ----------
    high, low, close : pd.Series
        OHLC price series aligned on the same index.
    period : int, default 14
        Wilder ATR period.
    mult : float, default 2.0
        ATR multiplier (> 0).
    basis : {"close", "hl2", "high_low"}, default "close"
        Anchor of the bands: the close, the bar midpoint, or the bar
        extremes (``high`` for the upper band, ``low`` for the lower one).

    Returns
    -------
    AtrBandsResult
        ``.upper``, ``.lower`` and ``.atr`` (float64). The first ``period``
        bars are NaN (Wilder warm-up).

    Raises
    ------
    ValueError
        If ``period`` is invalid, ``mult`` is not a positive finite number,
        ``basis`` is unknown or the inputs are misaligned.

    Notes
    -----
    Causal: depends only on bars ``<= t``.
    """
    validate_period(period)
    check_positive(mult, "mult")
    if basis not in ("close", "hl2", "high_low"):
        raise ValueError(f"basis must be 'close', 'hl2' or 'high_low', got {basis!r}")
    h, lo, c = ohlc(high, low, close)
    a = atr(h, lo, c, period)
    if basis == "close":
        up_base, lo_base = c, c
    elif basis == "hl2":
        up_base = lo_base = (h + lo) / 2.0
    else:
        up_base, lo_base = h, lo
    return AtrBandsResult(upper=up_base + mult * a, lower=lo_base - mult * a, atr=a)
