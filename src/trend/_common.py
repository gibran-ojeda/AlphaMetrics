"""Private numeric helpers shared by the trend indicators.

Everything here works on ``float64`` ndarrays and is causal: the value at
position ``t`` only depends on positions ``<= t``. NaN handling convention:
a window / recursion that touches a NaN yields NaN for that bar (recursive
filters keep their previous state and resume when data is finite again).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from core.validation import validate_series

FloatArray = NDArray[np.float64]


def as_array(series: pd.Series, name: str) -> FloatArray:
    """Validate ``series`` and return a private float64 ndarray copy."""
    clean = validate_series(series, name)
    return np.array(clean.to_numpy(dtype=np.float64), dtype=np.float64, copy=True)


def check_aligned(**named: pd.Series) -> None:
    """Raise ``ValueError`` unless all the given series share the same index."""
    items = list(named.items())
    ref_name, ref = items[0]
    for name, other in items[1:]:
        if not other.index.equals(ref.index):
            raise ValueError(f"{name} index must match {ref_name} index")


def make_series(values: FloatArray, index: pd.Index) -> pd.Series:
    """Wrap an ndarray into a float64 Series on ``index``."""
    return pd.Series(values, index=index, dtype=np.float64)


def wma_values(values: FloatArray, period: int) -> FloatArray:
    """Linearly weighted moving average (weights 1..period, newest heaviest)."""
    n = len(values)
    out = np.full(n, np.nan, dtype=np.float64)
    m = n - period + 1
    if m <= 0:
        return out
    acc = np.zeros(m, dtype=np.float64)
    for k in range(period):
        acc += (k + 1.0) * values[k : k + m]
    out[period - 1 :] = acc / (period * (period + 1) / 2.0)
    return out
