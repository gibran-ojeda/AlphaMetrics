"""JSON helpers shared by the strategy contract: epoch seconds, rounding, NaN -> None.

Every ``to_dict()`` of the contract goes through these helpers so the payload
is plain JSON (``json.dumps(..., allow_nan=False)`` works): numpy scalars
become Python scalars, NaN / inf become ``None``, times are integer epoch
seconds (UTC) and prices are rounded to the precision implied by the tick.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from decimal import Decimal
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]

DEFAULT_DECIMALS = 4
"""Decimals used for non-price series when an overlay does not set its own."""


def price_decimals(tick_size: float) -> int:
    """Number of decimals implied by a tick size (``0.1`` -> 1, ``0.25`` -> 2, ``10`` -> 0).

    Parameters
    ----------
    tick_size : float
        Exchange tick size (> 0).

    Returns
    -------
    int
        Decimals needed to print any multiple of the tick exactly.
    """
    if not (math.isfinite(tick_size) and tick_size > 0):
        return 8
    exponent = Decimal(repr(float(tick_size))).normalize().as_tuple().exponent
    return max(0, -int(exponent))


def epoch_seconds(index: pd.Index) -> NDArray[np.int64]:
    """Integer epoch seconds (UTC) of a ``DatetimeIndex`` (naive = UTC).

    Parameters
    ----------
    index : pd.DatetimeIndex
        Bar open times.

    Returns
    -------
    ndarray of int64
    """
    if not isinstance(index, pd.DatetimeIndex):
        raise TypeError(f"expected a DatetimeIndex, got {type(index).__name__}")
    idx = index.tz_convert("UTC").tz_localize(None) if index.tz is not None else index
    return np.asarray(idx.values.astype("datetime64[s]").astype(np.int64), dtype=np.int64)


def to_epoch(value: pd.Timestamp | int | np.integer[Any]) -> int:
    """Epoch seconds of a scalar timestamp (naive timestamps are UTC)."""
    if isinstance(value, pd.Timestamp):
        ts = value.tz_localize("UTC") if value.tzinfo is None else value.tz_convert("UTC")
        return int(ts.value // 1_000_000_000)
    return int(value)


def num(value: float | int | None, decimals: int | None = None) -> float | None:
    """A JSON-safe float: ``None`` for missing / non-finite, rounded if asked."""
    if value is None:
        return None
    x = float(value)
    if not math.isfinite(x):
        return None
    return round(x, decimals) if decimals is not None else x


def series_list(values: FloatArray, decimals: int) -> list[float | None]:
    """Columnar list of a float array: rounded, NaN / inf -> ``None``."""
    arr = np.asarray(values, dtype=np.float64)
    finite = np.isfinite(arr)
    rounded = np.round(np.where(finite, arr, 0.0), decimals)
    out: list[float | None] = rounded.tolist()
    if not finite.all():
        for i in np.flatnonzero(~finite).tolist():
            out[i] = None
    return out


def floats(values: Sequence[float], decimals: int | None) -> list[float | None]:
    """List version of :func:`num` for short sequences."""
    return [num(v, decimals) for v in values]
