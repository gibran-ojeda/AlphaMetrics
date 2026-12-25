"""Session levels: previous session H/L/C, developing session O/H/L, initial balance.

Sessions come from an ``anchor`` bool series (``True`` on the first bar of
each session), exactly like :func:`volatility.vwap_bands` and
:func:`systems.opening_range`; calendars live with the caller.
Bars before the first ``True`` form a leading, possibly partial, session
(id 0): it is never used as a reference and its own outputs are NaN.

Reference-session rule (shared by every "previous session" function: here,
:func:`structure.pivot_points` and
:func:`volume.prev_session_profile`): a session is used as the
reference of the next one only if it is COMPLETE in the data. The indicator
only sees the boolean anchor, so completeness is defined as:

1. bars before the first ``True`` (leading segment) are never a reference;
2. the caller must not mark an anchor on the first bar when the data starts
   in the middle of a session (``strategies.kit.session_anchor_for
   (..., drop_partial=True)`` does it): that partial session then becomes the
   leading segment;
3. ``min_bars`` (optional) also discards reference sessions with fewer bars
   (a session cut short by a data gap, a holiday...): the next session gets
   NaN instead of levels built from a fraction of the session.
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from core.validation import validate_period
from structure._common import (
    FloatArray,
    IntArray,
    as_float,
    check_aligned,
    session_groups,
)


def prev_session_hlc(
    high: pd.Series, low: pd.Series, close: pd.Series, groups: IntArray,
    min_bars: int | None = None,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """High / low / last close of the PREVIOUS complete session, per bar.

    Session ``g`` gets the values of session ``g - 1`` when ``g - 1 >= 1``
    and, if ``min_bars`` is given, session ``g - 1`` has at least ``min_bars``
    bars; otherwise NaN. Constant inside a session, hence causal: session
    ``g - 1`` has fully ended when session ``g`` starts.
    """
    n = len(groups)
    if n == 0:
        empty = np.full(0, np.nan)
        return empty, empty.copy(), empty.copy()
    frame = pd.DataFrame(
        {"h": high.to_numpy(), "l": low.to_numpy(), "c": close.to_numpy()}, index=groups
    )
    g = frame.groupby(level=0, sort=True)
    agg = pd.DataFrame({"h": g["h"].max(), "l": g["l"].min(), "c": g["c"].last()})
    short = (g.size() < min_bars).to_numpy() if min_bars is not None else None
    size = int(groups.max()) + 2
    out: list[FloatArray] = []
    for col in ("h", "l", "c"):
        shifted = np.full(size, np.nan)
        values = agg[col].to_numpy(dtype=np.float64)
        if short is not None:
            values = np.where(short, np.nan, values)  # coverage too low: not a reference
        shifted[agg.index.to_numpy() + 1] = values
        shifted[:2] = np.nan  # session 0 (partial) is never a reference
        out.append(shifted[groups])
    return out[0], out[1], out[2]


def prev_session_levels(
    high: pd.Series, low: pd.Series, close: pd.Series, anchor: pd.Series,
    min_bars: int | None = None,
) -> pd.DataFrame:
    """Previous complete session's high, low and close.

    Parameters
    ----------
    high, low, close : pd.Series
        OHLC series on the same index.
    anchor : pd.Series
        Bool, ``True`` on the first bar of each session (no anchor on a first
        bar that starts mid-session: see the module's reference-session rule).
    min_bars : int, optional
        A previous session with fewer bars is not a reference (NaN levels
        during the next session). ``None`` = any length.

    Returns
    -------
    pd.DataFrame
        ``prev_high``, ``prev_low``, ``prev_close`` (last non-NaN close of the
        previous session); constant within each session. NaN during the
        leading partial session, the first anchored session and after a
        reference session shorter than ``min_bars``.

    Raises
    ------
    ValueError
        On misaligned inputs or ``min_bars < 1``.
    """
    if min_bars is not None:
        validate_period(min_bars, "min_bars")
    high = as_float(high, "high")
    low = as_float(low, "low")
    close = as_float(close, "close")
    check_aligned(high, low=low, close=close)
    groups = session_groups(anchor, high.index)
    ph, pl, pc = prev_session_hlc(high, low, close, groups, min_bars)
    return pd.DataFrame({"prev_high": ph, "prev_low": pl, "prev_close": pc}, index=high.index)


def session_levels(
    open: pd.Series, high: pd.Series, low: pd.Series, anchor: pd.Series
) -> pd.DataFrame:
    """Developing (running) session open, high and low.

    Parameters
    ----------
    open, high, low : pd.Series
        Price series on the same index.
    anchor : pd.Series
        Bool, ``True`` on the first bar of each session.

    Returns
    -------
    pd.DataFrame
        ``session_open`` (first non-NaN open of the session so far),
        ``session_high`` / ``session_low`` (running max / min from the session
        start up to ``t`` inclusive). NaN before the first anchor.
    """
    o = as_float(open, "open")
    high = as_float(high, "high")
    low = as_float(low, "low")
    check_aligned(high, open=o, low=low)
    groups = session_groups(anchor, high.index)
    key = pd.Series(groups, index=high.index)
    valid_o = o.notna()
    first_o = o.where(valid_o & (valid_o.astype(np.int64).groupby(key).cumsum() == 1))
    s_open = first_o.groupby(key).ffill()
    s_high = high.groupby(key).cummax().groupby(key).ffill()
    s_low = low.groupby(key).cummin().groupby(key).ffill()
    in_session = groups > 0
    return pd.DataFrame(
        {
            "session_open": s_open.where(in_session),
            "session_high": s_high.where(in_session),
            "session_low": s_low.where(in_session),
        },
        index=high.index,
    )


def initial_balance(
    high: pd.Series, low: pd.Series, anchor: pd.Series, bars: int
) -> pd.DataFrame:
    """Initial balance: range of the first ``bars`` bars of each session.

    Parameters
    ----------
    high, low : pd.Series
        Price series on the same index.
    anchor : pd.Series
        Bool, ``True`` on the first bar of each session.
    bars : int
        IB length in BARS (timeframe-agnostic).

    Returns
    -------
    pd.DataFrame
        ``ib_high``, ``ib_low`` (NaN until complete), ``ib_complete`` (bool).

    Notes
    -----
    The IB is complete at the close of its last bar (session offset
    ``bars - 1``), so it is published from that bar on — the confirmation
    bar. :func:`systems.opening_range` is the minute-based
    equivalent on 1m data (it needs a DatetimeIndex and an ``open`` column
    and publishes one bar later because its window is measured in clock
    time); it is not wrapped here because the units differ.
    """
    validate_period(bars, "bars")
    high = as_float(high, "high")
    low = as_float(low, "low")
    check_aligned(high, low=low)
    groups = session_groups(anchor, high.index)
    key = pd.Series(groups, index=high.index)
    offset = key.groupby(key).cumcount().to_numpy()
    in_ib = offset < bars
    run_h = high.where(in_ib).groupby(key).cummax().groupby(key).ffill()
    run_l = low.where(in_ib).groupby(key).cummin().groupby(key).ffill()
    complete = (groups > 0) & (offset >= bars - 1) & run_h.notna().to_numpy()
    complete &= run_l.notna().to_numpy()
    return pd.DataFrame(
        {
            "ib_high": run_h.where(complete),
            "ib_low": run_l.where(complete),
            "ib_complete": complete,
        },
        index=high.index,
    )


def ib_ext(
    ib_high: pd.Series, ib_low: pd.Series, mult: Sequence[float] = (1.5, 2.0)
) -> pd.DataFrame:
    """Initial-balance range extensions.

    Parameters
    ----------
    ib_high, ib_low : pd.Series
        Output columns of :func:`initial_balance`.
    mult : sequence of float, default (1.5, 2.0)
        Range multiples (> 0).

    Returns
    -------
    pd.DataFrame
        For each ``k``: ``ext_up_{k} = ib_low + k * R`` and
        ``ext_down_{k} = ib_high - k * R`` with ``R = ib_high - ib_low``,
        i.e. the price at which the session range would be ``k`` times the
        IB (``k = 1`` returns the IB edges; ``k = 2`` = one full IB beyond
        the edge). NaN where the IB is not complete.
    """
    if not isinstance(ib_high, pd.Series) or not isinstance(ib_low, pd.Series):
        raise TypeError("ib_high and ib_low must be pd.Series")
    check_aligned(ib_high, ib_low=ib_low)
    for k in mult:
        if not np.isfinite(k) or k <= 0:
            raise ValueError(f"mult values must be > 0, got {k}")
    hi = ib_high.astype(np.float64)
    lo = ib_low.astype(np.float64)
    rng = hi - lo
    cols: dict[str, pd.Series] = {}
    for k in mult:
        cols[f"ext_up_{k}"] = lo + k * rng
        cols[f"ext_down_{k}"] = hi - k * rng
    return pd.DataFrame(cols, index=ib_high.index)
