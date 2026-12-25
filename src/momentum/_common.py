"""Private input helpers shared by the momentum indicators.

The numeric kernels (rolling windows, ``shift``, ``safe_div``, NaN-tolerant EMA / RSI)
live in :mod:`core.rolling` and :mod:`core.smoothing`.
Everything here is causal: output ``t`` only reads input ``<= t``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from core.rolling import FloatArray
from core.validation import validate_series


def prepare(index_ref: pd.Series, **series: pd.Series) -> dict[str, FloatArray]:
    """Validate Series inputs and return them as float64 ndarrays.

    All inputs must share the index of ``index_ref`` (a ``ValueError`` is raised
    otherwise). Empty and short series are allowed (indicators return NaN).
    """
    out: dict[str, FloatArray] = {}
    for name, s in series.items():
        v = validate_series(s, name, min_length=0)
        if not v.index.equals(index_ref.index):
            raise ValueError(f"{name} index must match the other inputs")
        out[name] = np.asarray(v.to_numpy(dtype=np.float64), dtype=np.float64)
    return out


def wrap(values: FloatArray, index: pd.Index, name: str | None = None) -> pd.Series:
    """Wrap an ndarray in a float64 Series over ``index``."""
    return pd.Series(values, index=index, dtype=np.float64, name=name)
