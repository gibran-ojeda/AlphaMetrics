"""TTM Squeeze (John Carter) with LazyBear-style momentum.

on_t        = BB_lower_t > KC_lower_t  and  BB_upper_t < KC_upper_t
fired_t     = on_{t-1} and not on_t
bars_t      = consecutive bars with ``on`` up to and including t
momentum_t  = linreg( close - mean( mean(HH_n, LL_n), SMA_n(close) ), n, 0 )

with ``n = mom_period``, ``HH_n``/``LL_n`` the Donchian extremes of the last
``n`` bars and ``linreg(.., n, 0)`` the least-squares line over the last ``n``
bars evaluated at the current bar.

Bollinger Bands and Keltner Channels are the ones in this package
(:func:`~volatility.bollinger.bollinger_bands`, population std;
:func:`~volatility.keltner.keltner`, EMA middle and Wilder ATR).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from core.rolling import rolling_linreg
from core.validation import validate_period
from volatility._common import check_positive, ohlc
from volatility.bollinger import bollinger_bands
from volatility.keltner import keltner
from volatility.types import SqueezeResult


def squeeze(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    bb_period: int = 20,
    bb_std: float = 2.0,
    kc_period: int = 20,
    kc_mult: float = 1.5,
    mom_period: int = 20,
) -> SqueezeResult:
    """Compute the TTM Squeeze state, release flag and momentum histogram.

    Parameters
    ----------
    high, low, close : pd.Series
        OHLC price series aligned on the same index.
    bb_period : int, default 20
        Bollinger lookback.
    bb_std : float, default 2.0
        Bollinger width in standard deviations.
    kc_period : int, default 20
        Keltner EMA / ATR lookback.
    kc_mult : float, default 1.5
        Keltner ATR multiplier.
    mom_period : int, default 20
        Lookback of the momentum histogram (Donchian midpoint, SMA and
        linear regression).

    Returns
    -------
    SqueezeResult
        ``.on`` (bool), ``.fired`` (bool), ``.momentum`` (float64) and
        ``.bars_in_squeeze`` (int64). ``on`` / ``fired`` are False and
        ``bars_in_squeeze`` is 0 while the bands are warming up; ``momentum``
        is NaN for the first ``mom_period - 1`` bars.

    Raises
    ------
    ValueError
        If a period is not a positive integer (``mom_period >= 2``), a
        multiplier is not positive or the inputs are misaligned.

    Notes
    -----
    Warm-up: ``on`` becomes valid at bar ``max(bb_period - 1, kc_period)``
    (the Wilder ATR needs ``kc_period`` bars). The comparison is strict, so a
    market with zero range (flat candles) has zero-width Bollinger Bands and
    zero-width Keltner Channels and is *not* flagged as squeeze. Causal.
    """
    validate_period(bb_period, "bb_period")
    validate_period(kc_period, "kc_period")
    validate_period(mom_period, "mom_period")
    if mom_period < 2:
        raise ValueError(f"mom_period must be >= 2, got {mom_period}")
    check_positive(bb_std, "bb_std")
    check_positive(kc_mult, "kc_mult")
    h, lo, c = ohlc(high, low, close)
    n = len(c)

    if n >= max(bb_period, kc_period + 1):
        bb = bollinger_bands(c, bb_period, bb_std)
        kc = keltner(h, lo, c, kc_period, kc_mult)
        on_raw = (bb.lower > kc.lower) & (bb.upper < kc.upper)  # NaN compares False
        on = on_raw.astype(bool)
    else:
        on = pd.Series(False, index=c.index, dtype=bool)

    prev_on = on.shift(1, fill_value=False).astype(bool)
    fired = (prev_on & ~on).astype(bool)

    group = (~on).cumsum()
    bars = on.astype("int64").groupby(group).cumsum().astype("int64")

    hh = h.rolling(mom_period).max()
    ll = lo.rolling(mom_period).min()
    sma = c.rolling(mom_period).mean()
    delta = c - ((hh + ll) / 2.0 + sma) / 2.0
    momentum = pd.Series(
        rolling_linreg(delta.to_numpy(dtype="float64"), mom_period)[0],
        index=delta.index,
        dtype="float64",
    )
    momentum = momentum.where(np.isfinite(momentum))

    return SqueezeResult(on=on, fired=fired, momentum=momentum, bars_in_squeeze=bars)
