"""Awesome Oscillator and Accelerator Oscillator (Bill Williams)."""
from __future__ import annotations

import pandas as pd

from core.rolling import rolling_mean
from core.validation import validate_period
from momentum._common import prepare, wrap


def awesome_oscillator(
    high: pd.Series, low: pd.Series, fast: int = 5, slow: int = 34
) -> pd.Series:
    """Awesome Oscillator.

    Parameters
    ----------
    high, low : pd.Series
        High and low series on the same index.
    fast : int, default 5
        SMA length of the fast median-price average.
    slow : int, default 34
        SMA length of the slow median-price average.

    Returns
    -------
    pd.Series
        ``SMA(MP, fast) - SMA(MP, slow)`` with ``MP = (H + L) / 2``. First
        ``slow - 1`` values are NaN (``max(fast, slow) - 1`` in general).

    Raises
    ------
    ValueError
        If a period is not a positive integer or indexes differ.
    """
    validate_period(fast, "fast")
    validate_period(slow, "slow")
    a = prepare(high, high=high, low=low)
    mp = (a["high"] + a["low"]) / 2.0
    return wrap(rolling_mean(mp, fast) - rolling_mean(mp, slow), high.index)


def accelerator_oscillator(
    high: pd.Series,
    low: pd.Series,
    fast: int = 5,
    slow: int = 34,
    smooth: int = 5,
) -> pd.Series:
    """Accelerator Oscillator.

    Parameters
    ----------
    high, low : pd.Series
        High and low series on the same index.
    fast, slow : int
        Awesome Oscillator lengths.
    smooth : int, default 5
        SMA length subtracted from the AO.

    Returns
    -------
    pd.Series
        ``AO - SMA(AO, smooth)``. First ``slow + smooth - 2`` values are NaN.

    Raises
    ------
    ValueError
        If a period is not a positive integer or indexes differ.
    """
    validate_period(smooth, "smooth")
    ao = awesome_oscillator(high, low, fast, slow)
    ao_v = ao.to_numpy(dtype="float64")
    return wrap(ao_v - rolling_mean(ao_v, smooth), high.index)
