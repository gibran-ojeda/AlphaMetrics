"""Result containers for the extended trend indicators (all frozen)."""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class SuperTrendResult:
    """SuperTrend output.

    ``line`` is the active band (lower band in an uptrend, upper band in a
    downtrend); ``direction`` is +1.0 (up) / -1.0 (down), NaN during warm-up;
    ``upper`` / ``lower`` are the *final* (ratcheted) bands.
    """

    line: pd.Series
    direction: pd.Series
    upper: pd.Series
    lower: pd.Series


@dataclass(frozen=True)
class PsarResult:
    """Parabolic SAR output: ``sar`` and ``direction`` (+1.0 long / -1.0 short)."""

    sar: pd.Series
    direction: pd.Series


@dataclass(frozen=True)
class LinRegResult:
    """Rolling least-squares line fitted on the last ``period`` closes.

    ``value`` is the line at the current bar, ``intercept`` the line at the
    first bar of the window, ``slope`` is per bar and ``r_squared`` in [0, 1].
    """

    value: pd.Series
    slope: pd.Series
    intercept: pd.Series
    r_squared: pd.Series


@dataclass(frozen=True)
class LinRegChannelResult:
    """Linear-regression channel: ``middle`` +/- ``num_std`` residual sigmas."""

    middle: pd.Series
    upper: pd.Series
    lower: pd.Series


@dataclass(frozen=True)
class AroonResult:
    """Aroon Up / Down in [0, 100] and ``oscillator = up - down``."""

    up: pd.Series
    down: pd.Series
    oscillator: pd.Series


@dataclass(frozen=True)
class VortexResult:
    """Vortex indicator lines ``plus`` (VI+) and ``minus`` (VI-)."""

    plus: pd.Series
    minus: pd.Series
