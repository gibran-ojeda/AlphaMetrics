"""Causal crossover / crossunder / threshold-cross helpers."""
from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd

from core.rolling import FloatArray


def _operands(
    a: pd.Series | float, b: pd.Series | float
) -> tuple[FloatArray, FloatArray, pd.Index]:
    series = [x for x in (a, b) if isinstance(x, pd.Series)]
    if not series:
        raise TypeError("at least one of the operands must be a pd.Series")
    index = series[0].index
    if len(series) == 2 and not series[1].index.equals(index):
        raise ValueError("operand indexes must match")
    n = len(index)

    def to_arr(x: pd.Series | float) -> FloatArray:
        if isinstance(x, pd.Series):
            return np.asarray(x.to_numpy(dtype=np.float64), dtype=np.float64)
        return np.full(n, float(x), dtype=np.float64)

    return to_arr(a), to_arr(b), index


def crossover(a: pd.Series | float, b: pd.Series | float) -> pd.Series:
    """``a`` crosses above ``b`` on this bar.

    Parameters
    ----------
    a, b : pd.Series or float
        Series on the same index, or a scalar level (at least one Series).

    Returns
    -------
    pd.Series
        Boolean: ``a_t > b_t`` and ``a_{t-1} <= b_{t-1}`` (TradingView
        ``ta.crossover``). The first bar and any bar with NaN in ``t`` or ``t-1``
        are False. Causal: depends on bars ``t`` and ``t - 1`` only.

    Raises
    ------
    TypeError
        If both operands are scalars.
    ValueError
        If the indexes differ.
    """
    x, y, index = _operands(a, b)
    out = np.zeros(len(index), dtype=bool)
    if len(index) > 1:
        out[1:] = (x[1:] > y[1:]) & (x[:-1] <= y[:-1])
    return pd.Series(out, index=index, dtype=bool)


def crossunder(a: pd.Series | float, b: pd.Series | float) -> pd.Series:
    """``a`` crosses below ``b`` on this bar.

    Parameters
    ----------
    a, b : pd.Series or float
        Series on the same index, or a scalar level (at least one Series).

    Returns
    -------
    pd.Series
        Boolean: ``a_t < b_t`` and ``a_{t-1} >= b_{t-1}`` (TradingView
        ``ta.crossunder``). The first bar and any bar with NaN in ``t`` or ``t-1``
        are False.

    Raises
    ------
    TypeError
        If both operands are scalars.
    ValueError
        If the indexes differ.
    """
    x, y, index = _operands(a, b)
    out = np.zeros(len(index), dtype=bool)
    if len(index) > 1:
        out[1:] = (x[1:] < y[1:]) & (x[:-1] >= y[:-1])
    return pd.Series(out, index=index, dtype=bool)


def threshold_cross(
    series: pd.Series,
    level: pd.Series | float,
    direction: Literal["up", "down", "both"] = "up",
) -> pd.Series:
    """Cross of ``series`` through a (possibly time-varying) ``level``.

    Parameters
    ----------
    series : pd.Series
        Oscillator values.
    level : float or pd.Series
        Threshold (e.g. 30 or 70 for RSI).
    direction : {"up", "down", "both"}, default "up"
        ``"up"`` = :func:`crossover`, ``"down"`` = :func:`crossunder`,
        ``"both"`` = either.

    Returns
    -------
    pd.Series
        Boolean, True on the bar where the cross is confirmed.

    Raises
    ------
    ValueError
        If ``direction`` is not one of the allowed values or the indexes differ.
    """
    if direction == "up":
        return crossover(series, level)
    if direction == "down":
        return crossunder(series, level)
    if direction == "both":
        return crossover(series, level) | crossunder(series, level)
    raise ValueError(f"direction must be 'up', 'down' or 'both', got {direction!r}")
