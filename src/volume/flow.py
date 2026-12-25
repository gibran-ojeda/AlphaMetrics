"""Classic volume-flow oscillators: Chaikin Money Flow, Force Index, Ease of Movement."""
from __future__ import annotations

import numpy as np
import pandas as pd

from core.smoothing import ema_values
from core.validation import validate_period
from volume._common import aligned


def cmf(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    volume: pd.Series,
    period: int = 20,
) -> pd.Series:
    """Chaikin Money Flow.

    Parameters
    ----------
    high, low, close, volume : pd.Series
        OHLCV data on the same index.
    period : int, default 20
        Rolling window.

    Returns
    -------
    pd.Series
        Values in ``[-1, 1]``. First ``period - 1`` bars are NaN (warm-up);
        NaN when the window volume is 0 or contains NaN.

    Notes
    -----
    ``MFM = ((C - L) - (H - C)) / (H - L)`` (0 when ``H == L``, as in
    :func:`volatility.adl.adl`) and
    ``CMF = sum(MFM * V, period) / sum(V, period)``.
    """
    validate_period(period)
    high, low, close, volume = aligned(high, "high", low=low, close=close, volume=volume)
    mfm = ((close - low) - (high - close)) / (high - low).replace(0.0, np.nan)
    mfm = mfm.where((high - low) != 0, 0.0)
    num = (mfm * volume).rolling(period, min_periods=period).sum()
    den = volume.rolling(period, min_periods=period).sum()
    return num / den.replace(0.0, np.nan)


def force_index(close: pd.Series, volume: pd.Series, period: int = 13) -> pd.Series:
    """Elder's Force Index (EMA of price change times volume).

    Parameters
    ----------
    close, volume : pd.Series
        Close and volume on the same index.
    period : int, default 13
        EMA span (``alpha = 2 / (period + 1)``); 1 returns the raw force.

    Returns
    -------
    pd.Series
        ``EMA_period((C_t - C_{t-1}) * V_t)``. The EMA is seeded with the SMA
        of the first ``period`` raw values, so the first ``period`` bars are
        NaN (1 for the diff + ``period - 1`` for the seed). Bars with a NaN
        raw value output NaN and are skipped by the EMA (its state carries
        over the gap; a NaN inside the seed window restarts the seed, see
        :func:`core.smoothing.ema_values`).
    """
    validate_period(period)
    close, volume = aligned(close, "close", volume=volume)
    raw = (close.diff() * volume).to_numpy(dtype=np.float64)
    return pd.Series(ema_values(raw, period), index=close.index, dtype=np.float64)


def ease_of_movement(
    high: pd.Series,
    low: pd.Series,
    volume: pd.Series,
    period: int = 14,
    divisor: float = 10_000.0,
) -> pd.Series:
    """Arms' Ease of Movement (SMA-smoothed).

    Parameters
    ----------
    high, low, volume : pd.Series
        High, low and volume on the same index.
    period : int, default 14
        SMA window.
    divisor : float, default 10000
        Volume scale (``box ratio = (V / divisor) / (H - L)``). Only rescales
        the output; pick one that suits the instrument's volume units.

    Returns
    -------
    pd.Series
        ``SMA_period(divisor * (HL2_t - HL2_{t-1}) * (H_t - L_t) / V_t)``.
        First ``period`` bars are NaN (diff + window). A bar with ``V == 0``
        is NaN and makes every window containing it NaN; ``H == L`` with
        ``V > 0`` gives 0 for that bar.
    """
    validate_period(period)
    if not divisor > 0:
        raise ValueError(f"divisor must be > 0, got {divisor}")
    high, low, volume = aligned(high, "high", low=low, volume=volume)
    mid = (high + low) / 2.0
    raw = divisor * mid.diff() * (high - low) / volume.replace(0.0, np.nan)
    return raw.rolling(period, min_periods=period).mean()
