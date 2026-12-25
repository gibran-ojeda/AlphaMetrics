"""Price/delta divergence bars (approximate absorption).

A bar "diverges" when price closes in one direction while the aggressive
flow of that bar points the other way::

    up_bar_t   = close_t > ref_t          (ref = open_t if given, else close_{t-1})
    divergence = (up_bar & delta < 0) | (down_bar & delta > 0)

Interpretation (approximation): an up-close with net aggressive selling
suggests passive buyers absorbed the selling (and vice versa). True
absorption needs trade-by-trade / order-book data; with bar-level taker
volume this only flags candidates. Causal, no look-ahead.
"""
from __future__ import annotations

import pandas as pd

from volume._common import aligned


def delta_divergence_bars(
    close: pd.Series,
    delta: pd.Series,
    open_: pd.Series | None = None,
) -> pd.Series:
    """Flag bars whose close direction disagrees with the sign of the delta.

    Parameters
    ----------
    close : pd.Series
        Close prices.
    delta : pd.Series
        Per-bar volume delta (e.g. :func:`volume_delta`), aligned to
        ``close``.
    open_ : pd.Series, optional
        Bar open. If given, the bar direction is ``close`` vs ``open_`` (candle
        colour); otherwise ``close`` vs the previous close.

    Returns
    -------
    pd.Series of bool
        ``True`` on divergent bars. ``False`` where direction or delta is
        flat (zero) or undefined (NaN), and on the first bar when ``open_`` is
        not given (1-bar warm-up).
    """
    if open_ is None:
        close, delta = aligned(close, "close", delta=delta)
        ref = close.shift(1)
    else:
        close, delta, ref = aligned(close, "close", delta=delta, open_=open_)
    up = close > ref
    down = close < ref
    out = (up & (delta < 0)) | (down & (delta > 0))
    return out.astype(bool)
