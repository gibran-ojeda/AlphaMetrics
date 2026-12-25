"""Result dataclasses for the intraday volatility / regime indicators."""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class AtrBandsResult:
    """ATR bands around a price basis (useful as stop levels).

    Attributes
    ----------
    upper, lower : pd.Series
        Upper and lower band. NaN while the ATR is warming up.
    atr : pd.Series
        The ATR used to build the bands (same index).
    """

    upper: pd.Series
    lower: pd.Series
    atr: pd.Series


@dataclass(frozen=True)
class SqueezeResult:
    """TTM Squeeze state.

    Attributes
    ----------
    on : pd.Series
        ``bool``. True while the Bollinger Bands are strictly inside the
        Keltner Channels. False during warm-up.
    fired : pd.Series
        ``bool``. True only on the bar where the squeeze switches from on to
        off (the "release" bar).
    momentum : pd.Series
        ``float64``. LazyBear-style momentum histogram. NaN during warm-up.
    bars_in_squeeze : pd.Series
        ``int64``. Number of consecutive bars the squeeze has been on up to and
        including the current bar (0 when off).
    """

    on: pd.Series
    fired: pd.Series
    momentum: pd.Series
    bars_in_squeeze: pd.Series
