"""Fibonacci retracements and extensions of a swing / of the last confirmed impulse.

For an impulse with extremes ``H`` (high) and ``L`` (low), ``R = H - L``:

* ``direction="up"`` (impulse L -> H): retracement ``r`` = ``H - r * R``;
  extension ``e`` = ``L + e * R`` (``e = 1`` is the impulse end ``H``).
* ``direction="down"`` (impulse H -> L): retracement ``r`` = ``L + r * R``;
  extension ``e`` = ``H - e * R``.

:func:`fib_levels_last_swing` applies it bar by bar to the last confirmed
swing high and swing low (:func:`structure.last_swing_levels`):
if the swing high pivot is more recent than the swing low pivot the last
impulse is up, otherwise down. Values change only at confirmation bars.
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from structure._common import (
    as_float,
    check_aligned,
    check_left_right,
    last_k_values,
    to_np,
)
from structure.swings import swing_arrays

RETRACEMENTS = (0.236, 0.382, 0.5, 0.618, 0.786)
EXTENSIONS = (1.272, 1.618, 2.0, 2.618)


def _direction_sign(direction: str | int) -> int:
    if direction in ("up", 1):
        return 1
    if direction in ("down", -1):
        return -1
    raise ValueError(f"direction must be 'up'/'down' or +1/-1, got {direction!r}")


def _check_swing(swing_high_price: float, swing_low_price: float) -> None:
    if not (np.isfinite(swing_high_price) and np.isfinite(swing_low_price)):
        raise ValueError("swing prices must be finite")
    if swing_high_price < swing_low_price:
        raise ValueError("swing_high_price must be >= swing_low_price")


def fib_retracement(
    swing_high_price: float,
    swing_low_price: float,
    direction: str | int,
    levels: Sequence[float] = RETRACEMENTS,
) -> dict[float, float]:
    """Retracement prices of one impulse.

    Parameters
    ----------
    swing_high_price, swing_low_price : float
        Impulse extremes (``high >= low``).
    direction : {"up", "down"} or {+1, -1}
        Impulse direction (``"up"`` = from the low to the high).
    levels : sequence of float
        Retracement ratios.

    Returns
    -------
    dict
        ``{ratio: price}``.

    Raises
    ------
    ValueError
        Non-finite prices, ``high < low`` or unknown direction.
    """
    _check_swing(swing_high_price, swing_low_price)
    sign = _direction_sign(direction)
    rng = swing_high_price - swing_low_price
    if sign == 1:
        return {r: swing_high_price - r * rng for r in levels}
    return {r: swing_low_price + r * rng for r in levels}


def fib_extensions(
    swing_high_price: float,
    swing_low_price: float,
    direction: str | int,
    levels: Sequence[float] = EXTENSIONS,
) -> dict[float, float]:
    """Extension (projection) prices of one impulse, measured from its start.

    Same parameters as :func:`fib_retracement`; ``levels`` default
    (1.272, 1.618, 2.0, 2.618). Returns ``{ratio: price}``.
    """
    _check_swing(swing_high_price, swing_low_price)
    sign = _direction_sign(direction)
    rng = swing_high_price - swing_low_price
    if sign == 1:
        return {e: swing_low_price + e * rng for e in levels}
    return {e: swing_high_price - e * rng for e in levels}


def fib_levels_last_swing(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    left: int = 3,
    right: int = 3,
    levels: Sequence[float] = RETRACEMENTS,
    extensions: Sequence[float] = EXTENSIONS,
) -> pd.DataFrame:
    """Fibonacci levels of the last confirmed impulse, aligned to the index.

    Parameters
    ----------
    high, low, close : pd.Series
        OHLC series (``close`` is only validated, kept for a uniform OHLC
        signature).
    left, right : int, default 3
        Swing window.
    levels, extensions : sequence of float
        Retracement and extension ratios.

    Returns
    -------
    pd.DataFrame
        ``direction`` (int64: +1 up impulse, -1 down, 0 undefined),
        ``swing_high`` / ``swing_high_idx`` / ``swing_low`` /
        ``swing_low_idx`` (the impulse extremes), ``fib_{r}`` per retracement
        and ``ext_{e}`` per extension. NaN while undefined (fewer than one
        swing of each kind, same pivot bar, or high <= low).
    """
    check_left_right(left, right)
    high = as_float(high, "high")
    low = as_float(low, "low")
    close = as_float(close, "close")
    check_aligned(high, low=low, close=close)
    sw = swing_arrays(to_np(high), to_np(low), left, right)
    sh, sh_i = last_k_values(sw.sh_mask, sw.sh_price, sw.sh_idx, 1)
    sl, sl_i = last_k_values(sw.sl_mask, sw.sl_price, sw.sl_idx, 1)
    with np.errstate(invalid="ignore"):
        ok = (sh_i >= 0) & (sl_i >= 0) & (sh_i != sl_i) & (sh > sl)
    sign = np.where(ok, np.where(sh_i > sl_i, 1, -1), 0).astype(np.int64)
    rng = np.where(ok, sh - sl, np.nan)
    up = sign == 1
    cols: dict[str, object] = {
        "direction": sign,
        "swing_high": np.where(ok, sh, np.nan),
        "swing_high_idx": np.where(ok, sh_i, -1).astype(np.int64),
        "swing_low": np.where(ok, sl, np.nan),
        "swing_low_idx": np.where(ok, sl_i, -1).astype(np.int64),
    }
    for r in levels:
        cols[f"fib_{r}"] = np.where(up, sh - r * rng, sl + r * rng)
    for e in extensions:
        cols[f"ext_{e}"] = np.where(up, sl + e * rng, sh - e * rng)
    return pd.DataFrame(cols, index=high.index)
