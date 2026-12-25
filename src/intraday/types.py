"""Result types for :mod:`intraday`."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class Gap:
    """A run of consecutive missing bars in a regular time grid.

    Attributes
    ----------
    start : pd.Timestamp
        Open time of the FIRST missing bar.
    end : pd.Timestamp
        Open time of the LAST missing bar (inclusive).
    missing : int
        Number of missing bars (``(end - start) / step + 1``).
    """

    start: pd.Timestamp
    end: pd.Timestamp
    missing: int
