"""High / low volume nodes (HVN / LVN) of a volume profile.

The histogram is smoothed with a centred moving average of ``smooth`` bins
(edge bins average only the bins available, so the ends are not pulled
down) and the nodes are the peaks (HVN) or valleys (LVN) of the smoothed
curve found with :func:`scipy.signal.find_peaks`, keeping those whose
prominence is at least ``min_prominence`` times the smoothed maximum. The
end bins of the profile can never be nodes (no neighbour on one side), so
LVNs always lie between two higher areas.

Smoothing across PRICE bins of a finished profile does not involve time, so
there is no look-ahead issue; causality is that of the profile passed in.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from core.validation import validate_period
from volume.types import FloatArray, VolumeProfileResult

_NODE_COLUMNS = ["price", "volume", "smoothed", "prominence"]


def _smooth(volumes: FloatArray, window: int) -> FloatArray:
    if window <= 1:
        return volumes.astype(np.float64)
    kernel = np.ones(window)
    num = np.convolve(volumes, kernel, mode="same")
    den = np.convolve(np.ones_like(volumes), kernel, mode="same")
    return np.asarray(num / den, dtype=np.float64)


def _nodes(
    profile: VolumeProfileResult,
    smooth: int,
    min_prominence: float,
    max_nodes: int | None,
    valleys: bool,
) -> pd.DataFrame:
    validate_period(smooth, "smooth")
    if smooth % 2 == 0:
        raise ValueError(f"smooth must be odd, got {smooth}")
    if not 0.0 <= min_prominence <= 1.0:
        raise ValueError(f"min_prominence must be in [0, 1], got {min_prominence}")
    if max_nodes is not None:
        validate_period(max_nodes, "max_nodes")

    empty = pd.DataFrame({c: pd.Series(dtype=np.float64) for c in _NODE_COLUMNS})
    vols = np.nan_to_num(np.asarray(profile.volumes, dtype=np.float64), nan=0.0)
    if len(vols) < 3:
        return empty
    sm = _smooth(vols, smooth)
    top = float(sm.max())
    if top <= 0:
        return empty
    signal = -sm if valleys else sm
    # prominence > 0 so flat plateaus/noise-free series yield nothing
    peaks, props = find_peaks(signal, prominence=max(min_prominence * top, 1e-12 * top))
    prom = np.asarray(props["prominences"], dtype=np.float64) / top
    if max_nodes is not None and len(peaks) > max_nodes:
        keep = np.sort(np.argsort(-prom, kind="stable")[:max_nodes])
        peaks, prom = peaks[keep], prom[keep]
    return pd.DataFrame(
        {
            "price": np.asarray(profile.prices, dtype=np.float64)[peaks],
            "volume": vols[peaks],
            "smoothed": sm[peaks],
            "prominence": prom,
        }
    )


def high_volume_nodes(
    profile: VolumeProfileResult,
    smooth: int = 3,
    min_prominence: float = 0.1,
    max_nodes: int | None = None,
) -> pd.DataFrame:
    """High volume nodes: local maxima of the smoothed profile.

    Parameters
    ----------
    profile : VolumeProfileResult
        Output of :func:`volume.volume_profile`.
    smooth : int, default 3
        Odd centred moving-average window in bins (1 = no smoothing).
    min_prominence : float, default 0.1
        Minimum peak prominence as a fraction of the smoothed maximum.
    max_nodes : int, optional
        Keep only the ``max_nodes`` most prominent nodes.

    Returns
    -------
    pd.DataFrame
        One row per node, ascending price: ``price`` (bin centre), ``volume``
        (raw bin volume), ``smoothed`` and ``prominence`` (fraction of the
        smoothed maximum). Empty if the profile has fewer than 3 bins or no
        volume.
    """
    return _nodes(profile, smooth, min_prominence, max_nodes, valleys=False)


def low_volume_nodes(
    profile: VolumeProfileResult,
    smooth: int = 3,
    min_prominence: float = 0.1,
    max_nodes: int | None = None,
) -> pd.DataFrame:
    """Low volume nodes: local minima of the smoothed profile.

    Parameters
    ----------
    profile, smooth, min_prominence, max_nodes :
        See :func:`high_volume_nodes` (prominence measured on the inverted
        curve, i.e. depth of the valley).

    Returns
    -------
    pd.DataFrame
        Same columns as :func:`high_volume_nodes`, ascending price.
    """
    return _nodes(profile, smooth, min_prominence, max_nodes, valleys=True)
