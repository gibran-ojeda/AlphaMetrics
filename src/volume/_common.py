"""Private helpers shared by the volume indicators (alignment, anchors)."""
from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pandas as pd

from core.validation import validate_series


def aligned(ref: pd.Series, ref_name: str, **others: pd.Series) -> list[pd.Series]:
    """Validate ``ref`` and ``others`` as float64 Series sharing ``ref``'s index.

    Returns the validated copies in order ``[ref, *others.values()]``.
    """
    ref = validate_series(ref, ref_name, min_length=0)
    out = [ref]
    for name, s in others.items():
        s = validate_series(s, name, min_length=0)
        if not s.index.equals(ref.index):
            raise ValueError(f"{name} index must match {ref_name} index")
        out.append(s)
    return out


def anchor_array(anchor: pd.Series, index: pd.Index) -> npt.NDArray[np.bool_]:
    """Boolean ndarray of ``anchor`` (NaN -> False) after checking alignment."""
    if not isinstance(anchor, pd.Series):
        raise TypeError(f"anchor must be a pd.Series, got {type(anchor).__name__}")
    if not anchor.index.equals(index):
        raise ValueError("anchor index must match price index")
    out: npt.NDArray[np.bool_] = np.asarray(anchor.to_numpy(dtype=bool, na_value=False))
    return out
