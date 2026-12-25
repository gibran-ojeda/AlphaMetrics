"""Private helpers shared by the ``structure`` subpackage.

Everything here works on ``ndarray`` for speed (series of ~100k bars) and is
strictly causal: no helper reads a position greater than the one it writes.
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt
import pandas as pd

from core.validation import validate_period, validate_series

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]
BoolArray = npt.NDArray[np.bool_]

#: Sentinel used in integer position columns when there is no event.
NO_POS = -1


def as_float(series: pd.Series, name: str) -> pd.Series:
    """Validate a price series and return a float64 copy (empty allowed)."""
    return validate_series(series, name, min_length=0)


def check_aligned(base: pd.Series, **others: pd.Series) -> None:
    """Raise ``ValueError`` if any series index differs from ``base.index``."""
    for name, s in others.items():
        if not isinstance(s, pd.Series):
            raise TypeError(f"{name} must be a pd.Series, got {type(s).__name__}")
        if not s.index.equals(base.index):
            raise ValueError(f"{name} index must match price index")


def check_choice(value: str, name: str, choices: Sequence[str]) -> None:
    """Raise ``ValueError`` unless ``value`` is one of ``choices``."""
    if value not in choices:
        raise ValueError(f"{name} must be one of {tuple(choices)}, got {value!r}")


def check_non_negative(value: float, name: str) -> None:
    """Raise ``ValueError`` unless ``value`` is a finite number >= 0."""
    if not np.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a finite number >= 0, got {value}")


def check_left_right(left: int, right: int) -> None:
    """Validate swing window sizes (both positive integers)."""
    validate_period(left, "left")
    validate_period(right, "right")


def to_np(series: pd.Series) -> FloatArray:
    """Float64 ndarray view/copy of a validated series."""
    return np.asarray(series.to_numpy(dtype=np.float64, na_value=np.nan), dtype=np.float64)


def session_groups(anchor: pd.Series, index: pd.Index) -> IntArray:
    """Session id per bar from an ``anchor`` bool series (``True`` = first bar).

    Bars before the first ``True`` get id 0 (a leading, possibly partial,
    session); the first anchored session is 1, and so on. NaN anchors count
    as ``False``.
    """
    if not isinstance(anchor, pd.Series):
        raise TypeError(f"anchor must be a pd.Series, got {type(anchor).__name__}")
    if not anchor.index.equals(index):
        raise ValueError("anchor index must match price index")
    flags = anchor.fillna(False).astype(bool).to_numpy()
    return np.cumsum(flags, dtype=np.int64)


def first_at_or_below(values: FloatArray, starts: IntArray, thresholds: FloatArray) -> IntArray:
    """For each query, first position ``s >= start`` with ``values[s] <= threshold``.

    Vectorised binary lifting over a sparse table of running minima:
    O(n log n) build, O(log n) per query. NaN values never match. Returns
    ``NO_POS`` (-1) when no such position exists (or ``start >= n``).
    """
    n = len(values)
    q = len(starts)
    result = np.full(q, NO_POS, dtype=np.int64)
    if n == 0 or q == 0:
        return result
    base = np.where(np.isnan(values), np.inf, values)
    table = [base]
    span = 1
    while span * 2 <= n:
        prev = table[-1]
        table.append(np.minimum(prev[: n - 2 * span + 1], prev[span : span + n - 2 * span + 1]))
        span *= 2
    pos = starts.astype(np.int64).copy()
    thr = thresholds.astype(np.float64)
    for k in range(len(table) - 1, -1, -1):
        size = 1 << k
        level = table[k]
        can = (pos + size <= n) & (pos >= 0)
        idx = np.where(can, pos, 0)
        idx = np.minimum(idx, len(level) - 1)
        skip = can & (level[idx] > thr)
        pos = np.where(skip, pos + size, pos)
    inside = (pos >= 0) & (pos < n)
    hit = np.zeros(q, dtype=bool)
    hit[inside] = base[pos[inside]] <= thr[inside]
    result[hit] = pos[hit]
    return result


def labels_at(index: pd.Index, positions: IntArray) -> pd.Series:
    """Index labels at ``positions`` (``NO_POS`` -> NaT / None)."""
    valid = positions >= 0
    if isinstance(index, pd.DatetimeIndex):
        taken = index.take(np.where(valid, positions, 0))
        return pd.Series(taken.where(valid))
    values = [index[int(p)] if ok else None for p, ok in zip(positions, valid, strict=True)]
    return pd.Series(values, dtype=object)


def last_k_values(
    mask: BoolArray, values: FloatArray, positions: IntArray, k: int
) -> tuple[FloatArray, IntArray]:
    """Forward-filled k-th most recent event value/position (k=1 -> last).

    ``mask`` marks the bars where an event is published; ``values`` and
    ``positions`` hold its payload at those bars. Bars with fewer than ``k``
    events so far get NaN / ``NO_POS``.
    """
    n = len(mask)
    count = np.cumsum(mask, dtype=np.int64)
    ev_vals = values[mask]
    ev_pos = positions[mask]
    out_v = np.full(n, np.nan)
    out_p = np.full(n, NO_POS, dtype=np.int64)
    ok = count >= k
    out_v[ok] = ev_vals[count[ok] - k]
    out_p[ok] = ev_pos[count[ok] - k]
    return out_v, out_p
