"""Result dataclasses for the ``volume`` subpackage."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pandas as pd

FloatArray = npt.NDArray[np.float64]


@dataclass(frozen=True, eq=False)
class VolumeProfileResult:
    """Volume-at-price histogram of a span of bars plus its key levels.

    Attributes
    ----------
    prices : ndarray
        Bin centres, ascending (length ``n_bins``).
    volumes : ndarray
        Volume allocated to each bin (same length as ``prices``).
    bin_edges : ndarray
        Bin edges, ascending (length ``n_bins + 1``).
    poc : float
        Point of control: centre of the bin with the most volume (NaN if the
        span has no volume).
    vah, val : float
        Value-area high / low: centres of the highest / lowest bins of the
        value area (NaN if the span has no volume). ``val <= poc <= vah``.
    total_volume : float
        Sum of ``volumes``.
    value_area_volume : float
        Volume inside ``[val, vah]`` (bins whose centre lies in the range).
    buy_volumes, sell_volumes : ndarray or None
        Taker-buy / taker-sell split per bin, only when ``taker_buy_volume``
        was supplied. Bars with NaN taker-buy volume are excluded from both,
        so ``buy + sell`` can be lower than ``volumes``.
    """

    prices: FloatArray
    volumes: FloatArray
    bin_edges: FloatArray
    poc: float
    vah: float
    val: float
    total_volume: float
    value_area_volume: float
    buy_volumes: FloatArray | None = None
    sell_volumes: FloatArray | None = None

    @property
    def value_area_pct(self) -> float:
        """Fraction of the total volume inside the value area (NaN if empty)."""
        if self.total_volume <= 0:
            return float("nan")
        return self.value_area_volume / self.total_volume

    def to_frame(self) -> pd.DataFrame:
        """Histogram as a DataFrame indexed by bin centre.

        Columns ``volume`` (+ ``buy_volume``/``sell_volume`` when available)
        and the boolean ``in_value_area``.
        """
        data: dict[str, FloatArray | npt.NDArray[np.bool_]] = {"volume": self.volumes}
        if self.buy_volumes is not None and self.sell_volumes is not None:
            data["buy_volume"] = self.buy_volumes
            data["sell_volume"] = self.sell_volumes
        data["in_value_area"] = (self.prices >= self.val) & (self.prices <= self.vah)
        return pd.DataFrame(data, index=pd.Index(self.prices, name="price"))
