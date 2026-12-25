"""Psychological round-number levels.

:func:`auto_round_step` picks steps on the ``{1, 5} x 10^k`` ladder:
``major`` is the ladder value closest (in log scale) to ``price / 60`` and
``minor`` the next lower rung. That gives roughly 40-120 major levels
across the price, e.g.::

    100 000 -> 1000 / 500     60 000 -> 1000 / 500
      4 000 ->   50 / 10       2 600 ->   50 / 10
        150 ->    5 / 1          0.5 -> 0.01 / 0.005
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from structure.types import RoundStep

_DIVISOR = 60.0


def _check_step(step: float) -> None:
    if not np.isfinite(step) or step <= 0:
        raise ValueError(f"step must be a finite number > 0, got {step}")


def _clean(x: float, step: float) -> float:
    """Remove binary noise (0.1 + 0.2) relative to the step's precision."""
    decimals = max(0, -math.floor(math.log10(step)) + 8)
    return round(x, decimals)


def auto_round_step(price: float) -> RoundStep:
    """Psychological major / minor step for the magnitude of ``price``.

    Parameters
    ----------
    price : float
        Positive price.

    Returns
    -------
    RoundStep
        ``major`` and ``minor`` (next lower rung of the {1, 5} x 10^k ladder).

    Raises
    ------
    ValueError
        If ``price`` is not a finite positive number.
    """
    if not np.isfinite(price) or price <= 0:
        raise ValueError(f"price must be a finite number > 0, got {price}")
    target = math.log10(price / _DIVISOR)
    exp = math.floor(target)
    candidates = [m * 10.0**e for e in (exp - 1, exp, exp + 1) for m in (1.0, 5.0)]
    major = min(candidates, key=lambda s: (abs(math.log10(s) - target), s))
    mant = major / 10.0 ** math.floor(math.log10(major) + 1e-12)
    minor = major / 2.0 if round(mant) == 1 else major / 5.0
    return RoundStep(major=_clean(major, major), minor=_clean(minor, minor))


def round_levels(price: float, step: float, n: int = 5) -> list[float]:
    """Round-number levels around ``price``.

    Parameters
    ----------
    price : float
        Reference price.
    step : float
        Level spacing (> 0), e.g. ``auto_round_step(price).major``.
    n : int, default 5
        Levels on each side.

    Returns
    -------
    list of float
        ``2 * n`` multiples of ``step``, ascending: the ``n`` closest
        ``<= price`` and the ``n`` closest ``> price``.
    """
    _check_step(step)
    if not isinstance(n, int) or n < 1:
        raise ValueError(f"n must be a positive integer, got {n}")
    if not np.isfinite(price):
        raise ValueError(f"price must be finite, got {price}")
    base = math.floor(_clean(price / step, 1.0))
    return [_clean(k * step, step) for k in range(base - n + 1, base + n + 1)]


def nearest_round(price: float | pd.Series, step: float) -> float | pd.Series:
    """Nearest multiple of ``step`` (half-way values round up).

    Accepts a scalar or a Series (element-wise, same index; NaN stays NaN).
    """
    _check_step(step)
    if isinstance(price, pd.Series):
        vals = price.astype(np.float64)
        out = np.floor(vals / step + 0.5) * step
        return out.round(max(0, -math.floor(math.log10(step)) + 8))
    return _clean(math.floor(price / step + 0.5) * step, step)
