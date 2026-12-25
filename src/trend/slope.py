"""ATR-normalised trend slope (trend filter)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from core.smoothing import ema_values
from core.validation import validate_period
from trend._common import as_array, check_aligned, make_series


def trend_slope_normalized(
    series: pd.Series, period: int, atr_series: pd.Series, lag: int = 1
) -> pd.Series:
    """Slope of the EMA expressed in ATR units per bar.

    Parameters
    ----------
    series : pd.Series
        Price series (usually close).
    period : int
        EMA span.
    atr_series : pd.Series
        ATR on the same index (any ATR period; e.g. from
        :func:`volatility.atr.atr`).
    lag : int, default 1
        Bars over which the EMA change is measured.

    Returns
    -------
    pd.Series
        ``(EMA_t - EMA_{t-lag}) / (lag * ATR_t)``. A reading of 0.1 means the
        EMA rises one tenth of an ATR per bar; the sign gives the direction.
        NaN during the EMA/ATR warm-up (the EMA is SMA-seeded: first
        ``period - 1 + lag`` bars) and where ``ATR <= 0``. Causal.

    Raises
    ------
    ValueError
        If ``period`` or ``lag`` is not a positive integer or the indexes differ.
    """
    validate_period(period)
    validate_period(lag, "lag")
    check_aligned(series=series, atr_series=atr_series)
    e = ema_values(as_array(series, "series"), period)
    a = as_array(atr_series, "atr_series")
    delta = np.full_like(e, np.nan)
    if len(e) > lag:
        delta[lag:] = e[lag:] - e[:-lag]
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(a > 0.0, delta / (lag * a), np.nan)
    return make_series(out, series.index)
