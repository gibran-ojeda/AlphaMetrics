"""Rolling linear regression and linear-regression channel."""
from __future__ import annotations

import pandas as pd

from core.rolling import rolling_linreg
from core.validation import validate_period
from trend._common import as_array, make_series
from trend.types import LinRegChannelResult, LinRegResult

def _check_period(period: int) -> None:
    validate_period(period)
    if period < 2:
        raise ValueError(f"period must be >= 2 for a regression, got {period}")


def linreg(close: pd.Series, period: int = 20) -> LinRegResult:
    """Rolling least-squares line over the last ``period`` closes.

    Parameters
    ----------
    close : pd.Series
        Price series.
    period : int, default 20
        Window length (>= 2).

    Returns
    -------
    LinRegResult
        ``.value`` line value at the current bar (TradingView ``ta.linreg``
        with offset 0), ``.slope`` per bar, ``.intercept`` line value at the
        first bar of the window (so ``value = intercept + slope * (period - 1)``)
        and ``.r_squared`` in [0, 1].

    Raises
    ------
    ValueError
        If ``period`` is not an integer >= 2.

    Notes
    -----
    With ``x = 0..n-1`` and window means ``xbar, ybar``::

        slope = sum((x - xbar)(y - ybar)) / sum((x - xbar)^2)
        value = ybar + slope * (n - 1) / 2
        r2    = Sxy^2 / (Sxx * Syy)

    ``r_squared`` is NaN for a constant window (``Syy = 0``, slope 0).
    Warm-up: ``period - 1`` NaN bars (shorter series never raise). Causal.
    """
    _check_period(period)
    y = as_array(close, "close")
    value, slope, intercept, r2, _ = rolling_linreg(y, period)
    idx = close.index
    return LinRegResult(
        value=make_series(value, idx),
        slope=make_series(slope, idx),
        intercept=make_series(intercept, idx),
        r_squared=make_series(r2, idx),
    )


def linreg_channel(
    close: pd.Series, period: int = 20, num_std: float = 2.0
) -> LinRegChannelResult:
    """Linear-regression channel.

    Parameters
    ----------
    close : pd.Series
        Price series.
    period : int, default 20
        Window length (>= 2).
    num_std : float, default 2.0
        Half-width of the channel in residual standard deviations (>= 0).

    Returns
    -------
    LinRegChannelResult
        ``middle`` is :func:`linreg` ``.value``; ``upper`` / ``lower`` are
        ``middle +/- num_std * sigma`` where ``sigma`` is the population
        (ddof = 0) standard deviation of the window residuals
        ``y_i - line_i`` of the same fit. Warm-up: ``period - 1`` NaN bars.

    Raises
    ------
    ValueError
        If ``period`` is not an integer >= 2 or ``num_std < 0``.
    """
    _check_period(period)
    if num_std < 0.0:
        raise ValueError(f"num_std must be >= 0, got {num_std}")
    y = as_array(close, "close")
    value, _, _, _, std = rolling_linreg(y, period)
    idx = close.index
    return LinRegChannelResult(
        middle=make_series(value, idx),
        upper=make_series(value + num_std * std, idx),
        lower=make_series(value - num_std * std, idx),
    )
