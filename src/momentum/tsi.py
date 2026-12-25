"""True Strength Index."""
from __future__ import annotations

import numpy as np
import pandas as pd

from core.rolling import safe_div, shift
from core.smoothing import ema_values
from core.validation import validate_period
from momentum._common import prepare, wrap
from momentum.types import TsiResult


def tsi(close: pd.Series, long: int = 25, short: int = 13, signal: int = 13) -> TsiResult:
    """True Strength Index (Blau).

    Parameters
    ----------
    close : pd.Series
        Price series.
    long : int, default 25
        Length of the first EMA smoothing of the 1-bar price change.
    short : int, default 13
        Length of the second EMA smoothing.
    signal : int, default 13
        EMA length of the signal line.

    Returns
    -------
    TsiResult
        ``.tsi = 100 * EMA_s(EMA_l(dC)) / EMA_s(EMA_l(|dC|))`` in ``[-100, 100]``
        (NaN where the denominator is 0, i.e. a flat price) and ``.signal`` =
        ``EMA(tsi, signal)``. EMAs are SMA-seeded. First valid index:
        ``long + short - 1`` for TSI, ``+ signal - 1`` for the signal.

    Raises
    ------
    ValueError
        If any length is not a positive integer.
    """
    validate_period(long, "long")
    validate_period(short, "short")
    validate_period(signal, "signal")
    c = prepare(close, close=close)["close"]
    pc = c - shift(c, 1)
    num = ema_values(ema_values(pc, long), short)
    den = ema_values(ema_values(np.abs(pc), long), short)
    t = np.clip(100.0 * safe_div(num, den), -100.0, 100.0)
    sig = ema_values(t, signal)
    return TsiResult(tsi=wrap(t, close.index), signal=wrap(sig, close.index))
