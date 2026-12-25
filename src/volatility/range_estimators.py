"""Range-based volatility estimators (Parkinson, Garman-Klass, Rogers-Satchell,
Yang-Zhang).

All use the bar's OHLC instead of close-to-close returns only, which makes them
several times more efficient for the same number of bars. Each returns the
rolling annualized volatility (a standard deviation, not a variance):

    vol_t = sqrt( variance_estimate_t * periods_per_year )

with ``l_hl = ln(H/L)``, ``l_co = ln(C/O)``, ``l_ho = ln(H/O)``,
``l_lo = ln(L/O)``, ``l_hc = ln(H/C)``, ``l_lc = ln(L/C)``:

* Parkinson:       mean( l_hl^2 ) / (4 ln 2)
* Garman-Klass:    mean( 0.5 l_hl^2 - (2 ln 2 - 1) l_co^2 )
* Rogers-Satchell: mean( l_hc * l_ho + l_lc * l_lo )
* Yang-Zhang:      var_o + k var_c + (1 - k) RS, with
  ``var_o`` = sample variance of ``ln(O_t / C_{t-1})`` over the window,
  ``var_c`` = sample variance of ``l_co``, ``RS`` = Rogers-Satchell mean and
  ``k = 0.34 / (1.34 + (n + 1) / (n - 1))``.

``periods_per_year`` is mandatory (see
:func:`volatility.realized_volatility.periods_per_year_for`).
A zero range (``high == low``, flat/closed market) gives 0 volatility, never
``inf``; non-positive prices give NaN.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from volatility._common import check_positive, check_window, log_ratio
from core.validation import validate_series

_LN2 = float(np.log(2.0))


def _ohlc4(
    open_: pd.Series, high: pd.Series, low: pd.Series, close: pd.Series
) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    o = validate_series(open_, "open_", min_length=0)
    h = validate_series(high, "high", min_length=0)
    lo = validate_series(low, "low", min_length=0)
    c = validate_series(close, "close", min_length=0)
    if not all(s.index.equals(c.index) for s in (o, h, lo)):
        raise ValueError("open_, high, low and close must share the same index")
    return o, h, lo, c


def _annualize(variance: pd.Series, periods_per_year: float) -> pd.Series:
    """sqrt(variance * ppy) clipping tiny negative rounding noise to 0."""
    return pd.Series(
        np.sqrt(variance.clip(lower=0.0).to_numpy() * periods_per_year),
        index=variance.index,
        dtype="float64",
    )


def _rs_term(o: pd.Series, h: pd.Series, lo: pd.Series, c: pd.Series) -> pd.Series:
    return log_ratio(h, c) * log_ratio(h, o) + log_ratio(lo, c) * log_ratio(lo, o)


def parkinson(
    high: pd.Series, low: pd.Series, window: int, periods_per_year: float
) -> pd.Series:
    """Rolling annualized Parkinson (high-low) volatility.

    Parameters
    ----------
    high, low : pd.Series
        Bar extremes aligned on the same index.
    window : int
        Bars in the rolling window (>= 1).
    periods_per_year : float
        Bars per year (mandatory, no default).

    Returns
    -------
    pd.Series
        Annualized volatility (fraction), float64. First ``window - 1`` bars
        are NaN.

    Raises
    ------
    ValueError
        If ``window < 1``, ``periods_per_year`` is not positive/finite or the
        inputs are misaligned.

    Notes
    -----
    ``sqrt(mean(ln(H/L)^2) / (4 ln 2) * periods_per_year)``. Assumes no drift
    and no overnight gaps (it underestimates when the market gaps). Causal.
    """
    check_window(window, "window", minimum=1)
    check_positive(periods_per_year, "periods_per_year")
    h = validate_series(high, "high", min_length=0)
    lo = validate_series(low, "low", min_length=0)
    if not h.index.equals(lo.index):
        raise ValueError("high and low must share the same index")
    term = log_ratio(h, lo) ** 2
    var = term.rolling(window).mean() / (4.0 * _LN2)
    return _annualize(var, periods_per_year)


def garman_klass(
    open_: pd.Series,
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    window: int,
    periods_per_year: float,
) -> pd.Series:
    """Rolling annualized Garman-Klass volatility.

    Parameters
    ----------
    open_, high, low, close : pd.Series
        OHLC series aligned on the same index.
    window : int
        Bars in the rolling window (>= 1).
    periods_per_year : float
        Bars per year (mandatory, no default).

    Returns
    -------
    pd.Series
        Annualized volatility (fraction), float64. First ``window - 1`` bars
        are NaN.

    Raises
    ------
    ValueError
        If ``window < 1``, ``periods_per_year`` is not positive/finite or the
        inputs are misaligned.

    Notes
    -----
    ``sqrt(mean(0.5 ln(H/L)^2 - (2 ln 2 - 1) ln(C/O)^2) * periods_per_year)``.
    The per-bar term can be negative; the windowed variance is floored at 0.
    Assumes no drift and no gaps. Causal.
    """
    check_window(window, "window", minimum=1)
    check_positive(periods_per_year, "periods_per_year")
    o, h, lo, c = _ohlc4(open_, high, low, close)
    term = 0.5 * log_ratio(h, lo) ** 2 - (2.0 * _LN2 - 1.0) * log_ratio(c, o) ** 2
    return _annualize(term.rolling(window).mean(), periods_per_year)


def rogers_satchell(
    open_: pd.Series,
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    window: int,
    periods_per_year: float,
) -> pd.Series:
    """Rolling annualized Rogers-Satchell volatility (drift-robust).

    Parameters
    ----------
    open_, high, low, close : pd.Series
        OHLC series aligned on the same index.
    window : int
        Bars in the rolling window (>= 1).
    periods_per_year : float
        Bars per year (mandatory, no default).

    Returns
    -------
    pd.Series
        Annualized volatility (fraction), float64. First ``window - 1`` bars
        are NaN.

    Raises
    ------
    ValueError
        If ``window < 1``, ``periods_per_year`` is not positive/finite or the
        inputs are misaligned.

    Notes
    -----
    ``sqrt(mean(ln(H/C) ln(H/O) + ln(L/C) ln(L/O)) * periods_per_year)``. Each
    per-bar term is >= 0 when ``L <= O, C <= H``. Unlike Parkinson and
    Garman-Klass it is unbiased under a non-zero drift. Causal.
    """
    check_window(window, "window", minimum=1)
    check_positive(periods_per_year, "periods_per_year")
    o, h, lo, c = _ohlc4(open_, high, low, close)
    return _annualize(_rs_term(o, h, lo, c).rolling(window).mean(), periods_per_year)


def yang_zhang(
    open_: pd.Series,
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    window: int,
    periods_per_year: float,
) -> pd.Series:
    """Rolling annualized Yang-Zhang volatility (drift and gap robust).

    Parameters
    ----------
    open_, high, low, close : pd.Series
        OHLC series aligned on the same index.
    window : int
        Bars in the rolling window (>= 2).
    periods_per_year : float
        Bars per year (mandatory, no default).

    Returns
    -------
    pd.Series
        Annualized volatility (fraction), float64. The first ``window`` bars
        are NaN (the overnight term needs the previous close of every bar of
        the window).

    Raises
    ------
    ValueError
        If ``window < 2``, ``periods_per_year`` is not positive/finite or the
        inputs are misaligned.

    Notes
    -----
    ``sqrt((var_o + k var_c + (1 - k) var_rs) * periods_per_year)`` with
    ``k = 0.34 / (1.34 + (n + 1) / (n - 1))``; ``var_o`` / ``var_c`` use the
    sample variance (``ddof=1``) of ``ln(O_t / C_{t-1})`` and ``ln(C_t / O_t)``.
    On 24/7 markets where ``O_t ~ C_{t-1}`` the overnight term is ~0 and the
    estimator approaches Rogers-Satchell plus the open-to-close variance.
    Causal.
    """
    check_window(window, "window", minimum=2)
    check_positive(periods_per_year, "periods_per_year")
    o, h, lo, c = _ohlc4(open_, high, low, close)
    overnight = log_ratio(o, c.shift(1))
    open_close = log_ratio(c, o)
    var_o = overnight.rolling(window).var(ddof=1)
    var_c = open_close.rolling(window).var(ddof=1)
    var_rs = _rs_term(o, h, lo, c).rolling(window).mean()
    k = 0.34 / (1.34 + (window + 1.0) / (window - 1.0))
    return _annualize(var_o + k * var_c + (1.0 - k) * var_rs, periods_per_year)
