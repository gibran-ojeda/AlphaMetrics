"""Percentage Price Oscillator and TRIX."""
from __future__ import annotations

import pandas as pd

from core.rolling import safe_div, shift
from core.smoothing import ema_values
from core.validation import validate_period
from momentum._common import prepare, wrap
from momentum.types import PpoResult, TrixResult


def ppo(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> PpoResult:
    """Percentage Price Oscillator.

    Parameters
    ----------
    close : pd.Series
        Price series.
    fast, slow : int, default 12, 26
        EMA lengths (SMA-seeded).
    signal : int, default 9
        EMA length of the signal line.

    Returns
    -------
    PpoResult
        ``.ppo = 100 * (EMA_fast - EMA_slow) / EMA_slow`` (NaN if the slow EMA is
        0), ``.signal = EMA(ppo, signal)``, ``.histogram = ppo - signal``. First
        valid index: ``max(fast, slow) - 1`` for PPO, ``+ signal - 1`` for the rest.

    Raises
    ------
    ValueError
        If a length is not a positive integer.
    """
    validate_period(fast, "fast")
    validate_period(slow, "slow")
    validate_period(signal, "signal")
    c = prepare(close, close=close)["close"]
    ef = ema_values(c, fast)
    es = ema_values(c, slow)
    p = 100.0 * safe_div(ef - es, es)
    sig = ema_values(p, signal)
    return PpoResult(
        ppo=wrap(p, close.index),
        signal=wrap(sig, close.index),
        histogram=wrap(p - sig, close.index),
    )


def trix(close: pd.Series, period: int = 15, signal: int = 9) -> TrixResult:
    """TRIX: 1-bar percent rate of change of a triple-smoothed EMA.

    Parameters
    ----------
    close : pd.Series
        Price series.
    period : int, default 15
        Length of each of the three chained EMAs (SMA-seeded).
    signal : int, default 9
        EMA length of the signal line.

    Returns
    -------
    TrixResult
        ``.trix = 100 * (E3_t / E3_{t-1} - 1)`` with ``E3 = EMA(EMA(EMA(close)))``
        and ``.signal = EMA(trix, signal)``. First valid index:
        ``3 * (period - 1) + 1`` for TRIX, ``+ signal - 1`` for the signal.

    Raises
    ------
    ValueError
        If a length is not a positive integer.
    """
    validate_period(period)
    validate_period(signal, "signal")
    c = prepare(close, close=close)["close"]
    e3 = ema_values(ema_values(ema_values(c, period), period), period)
    prev = shift(e3, 1)
    t = 100.0 * safe_div(e3 - prev, prev)
    return TrixResult(trix=wrap(t, close.index), signal=wrap(ema_values(t, signal), close.index))
