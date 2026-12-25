"""Shared helpers for the candle functions."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pandas as pd

from core.rolling import safe_div

FloatArray = npt.NDArray[np.float64]


def arrays(**series: pd.Series) -> tuple[pd.Index, dict[str, FloatArray]]:
    """Validate aligned Series and return (index, {name: float64 ndarray}).

    Raises
    ------
    TypeError
        If an input is not a ``pd.Series``.
    ValueError
        If the inputs do not share the same index.
    """
    index: pd.Index | None = None
    out: dict[str, FloatArray] = {}
    for name, s in series.items():
        if not isinstance(s, pd.Series):
            raise TypeError(f"{name} must be a pd.Series, got {type(s).__name__}")
        if index is None:
            index = s.index
        elif not s.index.equals(index):
            raise ValueError(f"{name} index must match the other inputs")
        out[name] = s.to_numpy(dtype="float64", na_value=np.nan)
    assert index is not None
    return index, out


def bool_series(index: pd.Index, values: npt.NDArray[np.bool_]) -> pd.Series:
    """Boolean Series on ``index``."""
    return pd.Series(values, index=index, dtype=bool)


def sign_series(index: pd.Index, values: npt.NDArray[np.int8]) -> pd.Series:
    """int8 Series (+1 / -1 / 0) on ``index``."""
    return pd.Series(values, index=index, dtype="int8")


def signed(bull: npt.NDArray[np.bool_], bear: npt.NDArray[np.bool_]) -> npt.NDArray[np.int8]:
    """+1 where ``bull``, -1 where ``bear``, 0 elsewhere (bull wins a tie)."""
    return np.where(bull, 1, np.where(bear, -1, 0)).astype(np.int8)


def safe_ratio(num: FloatArray, den: FloatArray) -> FloatArray:
    """``num / den`` with NaN wherever ``den`` is not strictly positive (no inf).

    Candle ranges and bodies are non-negative, so a zero, negative (malformed
    ``high < low``) or NaN denominator yields NaN. Built on
    :func:`core.rolling.safe_div`, which only masks ``den == 0``.
    """
    return safe_div(num, np.where(den > 0, den, 0.0))
