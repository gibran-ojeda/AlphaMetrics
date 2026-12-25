"""Private helpers shared by the intraday volatility indicators.

Everything here is causal (value at ``t`` depends on bars ``<= t`` only) and
tolerant of short series: warm-up bars are NaN instead of raising.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from core.validation import validate_series


def ohlc(
    high: pd.Series, low: pd.Series, close: pd.Series
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Validate three aligned price series (float64 copies)."""
    h = validate_series(high, "high", min_length=0)
    lo = validate_series(low, "low", min_length=0)
    c = validate_series(close, "close", min_length=0)
    if not (h.index.equals(c.index) and lo.index.equals(c.index)):
        raise ValueError("high, low and close must share the same index")
    return h, lo, c


def check_positive(value: float, name: str) -> None:
    """Raise ``ValueError`` unless ``value`` is a finite number > 0."""
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number, got {value}")


def check_window(window: int, name: str = "window", minimum: int = 2) -> None:
    """Raise ``ValueError`` unless ``window`` is an int >= ``minimum``."""
    if not isinstance(window, int) or isinstance(window, bool) or window < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {window}")


def log_ratio(num: pd.Series, den: pd.Series) -> pd.Series:
    """``ln(num / den)``; NaN where either price is not strictly positive."""
    n = num.where(num > 0)
    d = den.where(den > 0)
    return pd.Series(np.log((n / d).to_numpy()), index=num.index, dtype="float64")
