"""Price zones ("one row per zone" tables) shared by FVG and order blocks.

Zone table columns
------------------
``created_at`` (int64)   position of the bar where the zone becomes KNOWN
                         (its confirmation bar); ``created_time`` its label.
``origin_idx`` (int64)   position of the candle the zone is drawn from;
                         ``origin_time`` its label.
``top`` / ``bottom``     zone boundaries (float).
``side``                 ``"bull"`` (demand, below price) or ``"bear"``
                         (supply, above price).
``filled_at`` (int64)    first bar AFTER ``created_at`` that mitigates the zone
                         (see ``fill``), -1 while it is still open;
                         ``filled_time`` its label (NaT / None while open).

``filled_at`` is by nature only known later than ``created_at``: a zone is
"open" while ``filled_at == -1``. That is not look-ahead: the table is
computed up to the last available bar, so a prefix of the data yields the
same rows with ``filled_at`` reset to -1 wherever the fill happens after the
prefix. Use :func:`active_zones_at` to get the zones a strategy could see at
bar ``t``.

Fill rules (``fill``), bull zone / bear zone:
``"touch"`` -> ``low <= top``      / ``high >= bottom``;
``"mid"``   -> ``low <= mid``      / ``high >= mid``;
``"full"``  -> ``low <= bottom``   / ``high >= top``.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from structure._common import (
    BoolArray,
    FloatArray,
    IntArray,
    check_choice,
    first_at_or_below,
    labels_at,
)

FILL_MODES = ("touch", "mid", "full")
ZONE_COLUMNS = (
    "created_at",
    "created_time",
    "origin_idx",
    "origin_time",
    "top",
    "bottom",
    "side",
    "filled_at",
    "filled_time",
)


def build_zones(
    index: pd.Index,
    high: FloatArray,
    low: FloatArray,
    created: IntArray,
    origin: IntArray,
    top: FloatArray,
    bottom: FloatArray,
    is_bull: BoolArray,
    fill: str,
) -> pd.DataFrame:
    """Assemble a zone table and compute ``filled_at`` (vectorised)."""
    check_choice(fill, "fill", FILL_MODES)
    order = np.lexsort((~is_bull, created))
    created = created[order]
    origin = origin[order]
    top = top[order]
    bottom = bottom[order]
    is_bull = is_bull[order]
    mid = (top + bottom) / 2.0
    if fill == "touch":
        thr_bull, thr_bear = top, bottom
    elif fill == "mid":
        thr_bull, thr_bear = mid, mid
    else:
        thr_bull, thr_bear = bottom, top
    filled = np.full(len(created), -1, dtype=np.int64)
    starts = created + 1
    if is_bull.any():
        filled[is_bull] = first_at_or_below(low, starts[is_bull], thr_bull[is_bull])
    bear = ~is_bull
    if bear.any():
        filled[bear] = first_at_or_below(-high, starts[bear], -thr_bear[bear])
    return pd.DataFrame(
        {
            "created_at": created,
            "created_time": labels_at(index, created),
            "origin_idx": origin,
            "origin_time": labels_at(index, origin),
            "top": top,
            "bottom": bottom,
            "side": pd.Series(np.where(is_bull, "bull", "bear"), dtype="str"),
            "filled_at": filled,
            "filled_time": labels_at(index, filled),
        }
    )


def active_zones_at(zones: pd.DataFrame, t: Any) -> pd.DataFrame:
    """Zones known and still unmitigated at the close of bar ``t``.

    Parameters
    ----------
    zones : pd.DataFrame
        Table from :func:`fvg_zones` or :func:`order_blocks`.
    t : int or index label
        An integer is read as a bar POSITION (compared with ``created_at`` /
        ``filled_at``); anything else as an index label (compared with
        ``created_time`` / ``filled_time``).

    Returns
    -------
    pd.DataFrame
        Rows with ``created <= t`` and (open, or ``filled > t``). A zone
        filled exactly at ``t`` is already mitigated at that bar's close.
    """
    missing = [c for c in ZONE_COLUMNS if c not in zones.columns]
    if missing:
        raise ValueError(f"zones is missing columns: {missing}")
    if isinstance(t, (int, np.integer)) and not isinstance(t, (bool, np.bool_)):
        created = zones["created_at"].to_numpy()
        filled = zones["filled_at"].to_numpy()
        keep = (created <= t) & ((filled < 0) | (filled > t))
    else:
        is_open = zones["filled_time"].isna().to_numpy(dtype=bool)
        later = np.zeros(len(zones), dtype=bool)
        later[~is_open] = (zones["filled_time"][~is_open] > t).to_numpy(dtype=bool)
        known = (zones["created_time"] <= t).to_numpy(dtype=bool)
        keep = known & (is_open | later)
    return zones.loc[keep]
