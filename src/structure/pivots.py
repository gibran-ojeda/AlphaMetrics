"""Floor-trader pivot points from the PREVIOUS complete session.

With ``H, L, C`` = high, low, last close of the previous session (see
:func:`structure.prev_session_levels`) and ``R = H - L``:

classic   PP = (H+L+C)/3; R1 = 2PP-L; S1 = 2PP-H; R2 = PP+R; S2 = PP-R;
          R3 = H+2(PP-L); S3 = L-2(H-PP)
fibonacci PP = (H+L+C)/3; R1/S1 = PP +/- 0.382R; R2/S2 = PP +/- 0.618R;
          R3/S3 = PP +/- R
camarilla PP = (H+L+C)/3; Rk/Sk = C +/- R*1.1/d with d = 12, 6, 4, 2 for
          k = 1..4 (adds ``r4`` / ``s4``)
woodie    PP = (H+L+2C)/4, then the classic R/S formulas with that PP
          (previous close variant; no current-open dependency)

Levels are constant during the session and NaN during the leading partial
session and the first anchored session (no complete previous session). The
reference session must be complete in the data: see the reference-session rule
of :mod:`structure.sessions` (``min_bars`` discards short ones).
"""
from __future__ import annotations

import pandas as pd

from core.validation import validate_period
from structure._common import (
    FloatArray,
    as_float,
    check_aligned,
    check_choice,
    session_groups,
)
from structure.sessions import prev_session_hlc

PIVOT_METHODS = ("classic", "fibonacci", "camarilla", "woodie")


def pivot_points(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    anchor: pd.Series,
    method: str = "classic",
    min_bars: int | None = None,
) -> pd.DataFrame:
    """Pivot points for each session from the previous session's H/L/C.

    Parameters
    ----------
    high, low, close : pd.Series
        OHLC series on the same index.
    anchor : pd.Series
        Bool, ``True`` on the first bar of each session.
    method : {"classic", "fibonacci", "camarilla", "woodie"}, default "classic"
        Formula family (see module notes).
    min_bars : int, optional
        A previous session with fewer bars is not a reference (NaN pivots for
        the next session); ``None`` = any length.

    Returns
    -------
    pd.DataFrame
        Columns ``pp, r1, r2, r3, s1, s2, s3`` (plus ``r4, s4`` for camarilla).

    Raises
    ------
    ValueError
        On unknown ``method``, misaligned inputs or ``min_bars < 1``.
    """
    check_choice(method, "method", PIVOT_METHODS)
    if min_bars is not None:
        validate_period(min_bars, "min_bars")
    high = as_float(high, "high")
    low = as_float(low, "low")
    close = as_float(close, "close")
    check_aligned(high, low=low, close=close)
    groups = session_groups(anchor, high.index)
    h, lo, c = prev_session_hlc(high, low, close, groups, min_bars)
    rng = h - lo
    cols: dict[str, FloatArray] = {}
    if method == "woodie":
        pp = (h + lo + 2.0 * c) / 4.0
    else:
        pp = (h + lo + c) / 3.0
    cols["pp"] = pp
    if method in ("classic", "woodie"):
        cols["r1"] = 2.0 * pp - lo
        cols["r2"] = pp + rng
        cols["r3"] = h + 2.0 * (pp - lo)
        cols["s1"] = 2.0 * pp - h
        cols["s2"] = pp - rng
        cols["s3"] = lo - 2.0 * (h - pp)
    elif method == "fibonacci":
        for k, ratio in ((1, 0.382), (2, 0.618), (3, 1.0)):
            cols[f"r{k}"] = pp + ratio * rng
        for k, ratio in ((1, 0.382), (2, 0.618), (3, 1.0)):
            cols[f"s{k}"] = pp - ratio * rng
    else:
        divs = (12.0, 6.0, 4.0, 2.0)
        for k, d in enumerate(divs, start=1):
            cols[f"r{k}"] = c + rng * 1.1 / d
        for k, d in enumerate(divs, start=1):
            cols[f"s{k}"] = c - rng * 1.1 / d
    return pd.DataFrame(cols, index=high.index)
