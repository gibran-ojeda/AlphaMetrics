"""Index helpers shared by the intraday and sessions subpackages."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pandas as pd


def as_utc_index(index: pd.Index) -> pd.DatetimeIndex:
    """Normalise an index to a tz-aware UTC ``DatetimeIndex``.

    Naive indexes are interpreted as UTC; tz-aware indexes in another zone are
    converted to UTC. The resolution (``ns``/``us``/``s``...) is preserved.

    Raises
    ------
    TypeError
        If ``index`` is not a ``DatetimeIndex``.
    """
    if not isinstance(index, pd.DatetimeIndex):
        raise TypeError(f"index must be a pd.DatetimeIndex, got {type(index).__name__}")
    if index.tz is None:
        return index.tz_localize("UTC")
    return index.tz_convert("UTC")


def epoch_seconds(index: pd.DatetimeIndex) -> npt.NDArray[np.int64]:
    """Whole seconds since the Unix epoch (UTC) of every timestamp.

    Sub-second parts are truncated toward negative infinity. Independent of the
    index resolution.
    """
    utc = as_utc_index(index)
    return np.asarray(utc.as_unit("s").asi8, dtype=np.int64)
