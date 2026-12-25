"""Mean-reversion half-life via rolling AR(1).

Model:  dx_t = alpha + phi * (x_{t-1} - mu_{t-1}) + eps

phi is the OLS slope of dx on the lagged deviation from the rolling mean,
estimated over a trailing window (vectorized via rolling cov/var, same
technique as :func:`stats.regression.rolling_ols`).

half_life = -ln(2) / ln(1 + phi), defined only for -1 < phi < 0 (mean
reversion). Outside that region (trending or explosive) half_life is NaN.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from core.validation import validate_series, validate_period


@dataclass(frozen=True)
class HalfLifeResult:
    phi: pd.Series
    half_life: pd.Series


def half_life(series: pd.Series, window: int) -> HalfLifeResult:
    """Estimate rolling AR(1) phi and mean-reversion half-life.

    Parameters
    ----------
    series : pd.Series
        Input series (e.g. log prices, or a pairs spread).
    window : int
        Rolling window for both the mean and the regression.

    Returns
    -------
    HalfLifeResult
        .phi (OLS slope) and .half_life (in bars; NaN where phi is not in
        (-1, 0) or the window is not yet full). A series too short for the window
        yields all-NaN series (never raises).
    """
    validate_period(window, "window")
    series = validate_series(series, "series", min_length=0)

    mu = series.rolling(window).mean()
    dev = (series - mu).shift(1)
    dx = series.diff()

    cov = dx.rolling(window).cov(dev)
    var = dev.rolling(window).var(ddof=1)
    phi = cov / var.replace(0, np.nan)

    valid = (phi > -1.0) & (phi < 0.0)
    hl = pd.Series(np.nan, index=series.index)
    hl[valid] = -np.log(2.0) / np.log1p(phi[valid])
    return HalfLifeResult(phi=phi, half_life=hl)
