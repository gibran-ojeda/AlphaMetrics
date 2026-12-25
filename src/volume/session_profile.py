"""Session volume profiles: developing (causal) and previous-session levels.

Sessions come from an ``anchor`` boolean series (``True`` on the first bar
of each session); bars before the first anchor belong to no session and are
NaN. Both functions share the same per-session price grid so that the last
developing value of a session equals the "previous session" level shown
during the next one.

Per-session grid (fixed for the whole session and CAUSAL — it never depends
on bars after ``t``): rows of height ``w`` centred on multiples of ``w`` (see
:mod:`volume.profile`), with

- ``w = tick_size`` if given (absolute row height), else
- ``w = bin_pct * reference``, ``reference`` = close of the session's first
  bar (its ``(high + low) / 2`` if the close is NaN). A session whose
  reference is not a positive number is left NaN.

Developing profile: the per-bar volume distributions are accumulated with a
cumulative sum along the session (one ``bars x bins`` matrix per chunk of
bars) and POC/VA are evaluated for every row in vectorised form (one
row-wise sort of ``2 x bins`` keys), so the cost is about
``O(bars x bins x log bins)`` with no Python loop over bars. Reference
timings for 100k 1m bars with daily sessions: ~0.4 s with the default
``bin_pct`` (~100 rows/session), ~5 s with ~1000 rows/session.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from volume._common import aligned, anchor_array
from volume.profile import (
    CHUNK_CELLS,
    ProfileMethod,
    bar_contributions,
    check_profile_params,
    histogram,
    poc_value_area_rows,
    tick_grid,
)
from volume.types import FloatArray

_COLUMNS = ["poc", "vah", "val"]


def _check_grid_params(tick_size: float | None, bin_pct: float) -> None:
    if tick_size is not None and not tick_size > 0:
        raise ValueError(f"tick_size must be > 0, got {tick_size}")
    if tick_size is None and not bin_pct > 0:
        raise ValueError(f"bin_pct must be > 0, got {bin_pct}")


def _sessions(anc: np.ndarray, n: int) -> list[tuple[int, int]]:
    starts = np.flatnonzero(anc)
    ends = np.append(starts[1:], n)
    return [(int(s), int(e)) for s, e in zip(starts, ends)]


def _session_grid(
    lo: FloatArray,
    hi: FloatArray,
    cl: FloatArray,
    tick_size: float | None,
    bin_pct: float,
    method: str,
    max_bins: int,
) -> tuple[float, float, int, FloatArray] | None:
    """Grid of one session (arrays already sliced to the session)."""
    if tick_size is not None:
        width = float(tick_size)
    else:
        ref = cl[0] if np.isfinite(cl[0]) else (lo[0] + hi[0]) / 2.0
        width = float(ref * bin_pct)
        if not (np.isfinite(width) and width > 0):
            return None
    ext = np.concatenate([lo, hi, cl] if method == "close" else [lo, hi])
    ext = ext[np.isfinite(ext)]
    if len(ext) == 0:
        return None
    # The extent only sizes the array: bins are anchored to multiples of
    # `width`, so a row's price never depends on later bars.
    return tick_grid(float(ext.min()), float(ext.max()), width, max_bins)


def _arrays(
    high: pd.Series, low: pd.Series, close: pd.Series, volume: pd.Series
) -> tuple[pd.Index, FloatArray, FloatArray, FloatArray, FloatArray]:
    high, low, close, volume = aligned(high, "high", low=low, close=close, volume=volume)
    return (
        close.index,
        low.to_numpy(),
        high.to_numpy(),
        close.to_numpy(),
        volume.to_numpy(),
    )


def session_volume_profile(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    volume: pd.Series,
    anchor: pd.Series,
    tick_size: float | None = None,
    bin_pct: float = 0.001,
    value_area: float = 0.70,
    method: ProfileMethod = "uniform",
    max_bins: int = 10_000,
) -> pd.DataFrame:
    """Developing POC / VAH / VAL of the current session (causal).

    Parameters
    ----------
    high, low, close, volume : pd.Series
        OHLCV on the same index.
    anchor : pd.Series of bool
        ``True`` on the first bar of each session.
    tick_size : float, optional
        Absolute row height (overrides ``bin_pct``).
    bin_pct : float, default 0.001
        Row height as a fraction of the session's reference price (0.1 %).
    value_area : float, default 0.70
        Value-area fraction in ``(0, 1]``.
    method : {"uniform", "close"}, default "uniform"
        Intra-bar volume distribution.
    max_bins : int, default 10000
        Safety cap on the rows of one session's grid.

    Returns
    -------
    pd.DataFrame
        Columns ``poc``, ``vah``, ``val`` aligned to the input index. The
        value at bar ``t`` uses only the session's bars ``<= t``. NaN before
        the first anchor and until the session has traded some volume.

    Raises
    ------
    ValueError
        On invalid parameters, misaligned inputs or a session grid larger
        than ``max_bins``.
    """
    check_profile_params(value_area, method, max_bins)
    _check_grid_params(tick_size, bin_pct)
    idx, lo, hi, cl, vol = _arrays(high, low, close, volume)
    anc = anchor_array(anchor, idx)
    n = len(idx)
    out = np.full((n, 3), np.nan)

    for s, e in _sessions(anc, n):
        grid = _session_grid(lo[s:e], hi[s:e], cl[s:e], tick_size, bin_pct, method, max_bins)
        if grid is None:
            continue
        e0, width, nb, centres = grid
        carry = np.zeros(nb)
        chunk = max(1, CHUNK_CELLS // (2 * nb))
        for c0 in range(s, e, chunk):
            c1 = min(c0 + chunk, e)
            contrib = bar_contributions(
                lo[c0:c1], hi[c0:c1], cl[c0:c1], vol[c0:c1], e0, width, nb, method
            )
            cum = np.cumsum(contrib, axis=0)
            cum += carry
            carry = cum[-1].copy()
            poc, vah, val, _ = poc_value_area_rows(cum, value_area)
            for col, ix in enumerate((poc, vah, val)):
                out[c0:c1, col] = np.where(ix >= 0, centres[np.maximum(ix, 0)], np.nan)

    return pd.DataFrame(out, index=idx, columns=_COLUMNS)


def prev_session_profile(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    volume: pd.Series,
    anchor: pd.Series,
    tick_size: float | None = None,
    bin_pct: float = 0.001,
    value_area: float = 0.70,
    method: ProfileMethod = "uniform",
    max_bins: int = 10_000,
    min_bars: int | None = None,
) -> pd.DataFrame:
    """POC / VAH / VAL of the previous COMPLETE session, held during the current one.

    Parameters
    ----------
    high, low, close, volume, anchor, tick_size, bin_pct, value_area, method, max_bins :
        Same as :func:`session_volume_profile` (same grid definition). The
        anchor must not mark a first bar that starts mid-session (see the
        reference-session rule of :mod:`structure.sessions`).
    min_bars : int, optional
        A previous session with fewer bars is not a reference (NaN during
        the next session); ``None`` = any length.

    Returns
    -------
    pd.DataFrame
        Columns ``poc``, ``vah``, ``val``: constant within each session and
        equal to the final profile of the session before it (i.e. the last
        row of :func:`session_volume_profile` for that session). NaN before
        the first anchor, during the first anchored session, when the
        previous session had no volume or fewer than ``min_bars`` bars.
        Causal: the previous session is complete when the current one starts.
    """
    check_profile_params(value_area, method, max_bins)
    if min_bars is not None and min_bars < 1:
        raise ValueError(f"min_bars must be >= 1, got {min_bars}")
    _check_grid_params(tick_size, bin_pct)
    idx, lo, hi, cl, vol = _arrays(high, low, close, volume)
    anc = anchor_array(anchor, idx)
    n = len(idx)
    out = np.full((n, 3), np.nan)

    sessions = _sessions(anc, n)
    for (s, e), (ns, ne) in zip(sessions[:-1], sessions[1:]):
        if min_bars is not None and e - s < min_bars:
            continue
        grid = _session_grid(lo[s:e], hi[s:e], cl[s:e], tick_size, bin_pct, method, max_bins)
        if grid is None:
            continue
        e0, width, nb, centres = grid
        hist = histogram(lo[s:e], hi[s:e], cl[s:e], vol[s:e], e0, width, nb, method)
        poc, vah, val, _ = poc_value_area_rows(hist[None, :], value_area)
        for col, ix in enumerate((poc, vah, val)):
            out[ns:ne, col] = centres[ix[0]] if ix[0] >= 0 else np.nan

    return pd.DataFrame(out, index=idx, columns=_COLUMNS)
