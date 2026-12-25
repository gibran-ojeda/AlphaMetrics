"""Result containers for the momentum sub-package (frozen dataclasses of Series)."""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class StochRsiResult:
    """Stochastic RSI: smoothed %K and %D, both in 0-100."""

    k: pd.Series
    d: pd.Series


@dataclass(frozen=True)
class TsiResult:
    """True Strength Index and its EMA signal line (TSI is in -100..100)."""

    tsi: pd.Series
    signal: pd.Series


@dataclass(frozen=True)
class PpoResult:
    """Percentage Price Oscillator, signal line and histogram."""

    ppo: pd.Series
    signal: pd.Series
    histogram: pd.Series


@dataclass(frozen=True)
class TrixResult:
    """TRIX (1-bar % rate of change of a triple EMA) and its signal line."""

    trix: pd.Series
    signal: pd.Series


@dataclass(frozen=True)
class FisherResult:
    """Ehlers Fisher Transform and its trigger line (``fisher`` lagged one bar)."""

    fisher: pd.Series
    trigger: pd.Series


@dataclass(frozen=True)
class ConnorsRsiResult:
    """Connors RSI with every component exposed.

    ``connors_rsi`` is the mean of ``rsi``, ``streak_rsi`` and ``percent_rank``
    (all 0-100). ``streak`` is the raw consecutive up/down close streak.
    """

    connors_rsi: pd.Series
    rsi: pd.Series
    streak: pd.Series
    streak_rsi: pd.Series
    percent_rank: pd.Series
