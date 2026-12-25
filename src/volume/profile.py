"""Volume profile (volume at price) of a span of bars: POC and value area.

Distribution of each bar's volume over the price grid (``method``):

- ``"uniform"`` (default): the bar volume is spread uniformly over
  ``[low, high]``; each bin receives ``V * overlap(bin, [L, H]) / (H - L)``.
  A bar with ``H == L`` puts all its volume in the bin containing that price.
- ``"close"``: all the bar volume goes to the bin containing the close.

Price grid:

- ``tick_size=None``: ``bins`` equal-width bins spanning ``[min(low),
  max(high)]`` of the span (like ``numpy.histogram``; the top edge belongs to
  the last bin).
- ``tick_size=w``: rows of height ``w`` CENTRED on multiples of ``w``
  (row ``k`` covers ``[(k - 1/2) w, (k + 1/2) w)``), so bin centres are
  "round" prices and grids of different spans line up. ``bins`` is ignored.

A price lying exactly on an internal edge goes to the upper bin.

Levels:

- POC: bin with the largest volume. Ties: the one closest to the centre of
  the traded range (first..last bin with volume); then the lower one.
- Value area (single-row expansion): start at the
  POC and repeatedly add the next bin above or the next bin below, whichever
  has more volume (ties: above), until the area holds ``>= value_area`` of
  the total. VAH/VAL are the centres of its top/bottom bins. (The CBOT
  two-row variant is not implemented.)
"""
from __future__ import annotations

from typing import Literal, NamedTuple

import numpy as np
import numpy.typing as npt
import pandas as pd

from core.validation import validate_period
from volume._common import aligned
from volume.types import FloatArray, VolumeProfileResult

ProfileMethod = Literal["uniform", "close"]
IntArray = npt.NDArray[np.int64]

_EDGE_EPS = 1e-9  # in bin units: prices on an edge go to the upper bin
_TIE_RTOL = 1e-12
CHUNK_CELLS = 2_000_000  # max cells of a (bars x bins) work matrix


def check_profile_params(value_area: float, method: str, max_bins: int) -> None:
    """Shared validation of the profile parameters."""
    if not 0.0 < value_area <= 1.0:
        raise ValueError(f"value_area must be in (0, 1], got {value_area}")
    if method not in ("uniform", "close"):
        raise ValueError(f"method must be 'uniform' or 'close', got {method!r}")
    validate_period(max_bins, "max_bins")


def tick_grid(
    lo: float, hi: float, width: float, max_bins: int
) -> tuple[float, float, int, FloatArray]:
    """Grid of rows centred on multiples of ``width`` covering ``[lo, hi]``.

    Returns ``(first_edge, width, n_bins, centres)``.
    """
    k0 = int(np.floor(lo / width + 0.5 + _EDGE_EPS))
    k1 = int(np.floor(hi / width + 0.5 + _EDGE_EPS))
    nb = k1 - k0 + 1
    if nb > max_bins:
        raise ValueError(
            f"price grid needs {nb} bins > max_bins={max_bins}; use a larger tick_size/bin_pct"
        )
    centres = (k0 + np.arange(nb)) * width
    return (k0 - 0.5) * width, width, nb, centres.astype(np.float64)


def point_index(price: FloatArray, e0: float, width: float, nb: int) -> IntArray:
    """Bin index of each price, clipped to the grid (NaN -> 0; mask them out)."""
    if width <= 0:
        return np.zeros(len(price), dtype=np.int64)
    raw = np.floor((price - e0) / width + _EDGE_EPS)
    return np.clip(np.nan_to_num(raw, nan=0.0), 0, nb - 1).astype(np.int64)


class _Parts(NamedTuple):
    """Sparse decomposition of each bar's volume on the grid.

    ``pt_*``: single-bin amounts (whole bar for points, partial end bins
    for spread bars). ``iv_*``: interior run ``[start, end)`` of full bins,
    each receiving ``iv_w``.
    """

    pt_row: IntArray
    pt_idx: IntArray
    pt_w: FloatArray
    iv_row: IntArray
    iv_start: IntArray
    iv_end: IntArray
    iv_w: FloatArray


def _parts(
    low: FloatArray,
    high: FloatArray,
    close: FloatArray,
    vol: FloatArray,
    e0: float,
    width: float,
    nb: int,
    method: str,
) -> _Parts:
    rows = np.arange(len(vol), dtype=np.int64)
    ok = np.isfinite(vol) & (vol > 0)
    empty_i = np.zeros(0, dtype=np.int64)
    empty_f = np.zeros(0)
    if method == "close":
        m = ok & np.isfinite(close)
        return _Parts(
            rows[m], point_index(close[m], e0, width, nb), vol[m],
            empty_i, empty_i, empty_i, empty_f,
        )

    ok &= np.isfinite(low) & np.isfinite(high)
    lo = np.minimum(low, high)
    hi = np.maximum(low, high)
    kl = point_index(lo, e0, width, nb)
    kh = point_index(hi, e0, width, nb)
    point = ok & ((kh <= kl) | ~(hi > lo))  # flat bar or bar inside one bin
    spread = ok & ~point

    p_rows = rows[point]
    p_idx = point_index((lo[point] + hi[point]) / 2.0, e0, width, nb)
    p_w = vol[point]

    s_rows = rows[spread]
    s_kl, s_kh = kl[spread], kh[spread]
    dens = vol[spread] / (hi[spread] - lo[spread])
    # Partial end bins; the parts add up to V algebraically:
    # d * [(e_{kl+1} - lo) + (kh - kl - 1) * w + (hi - e_kh)] = d * (hi - lo)
    lo_part = dens * (e0 + (s_kl + 1) * width - lo[spread])
    hi_part = dens * (hi[spread] - (e0 + s_kh * width))
    inner = s_kh - s_kl >= 2
    return _Parts(
        np.concatenate([p_rows, s_rows, s_rows]),
        np.concatenate([p_idx, s_kl, s_kh]),
        np.concatenate([p_w, lo_part, hi_part]),
        s_rows[inner],
        s_kl[inner] + 1,
        s_kh[inner],
        dens[inner] * width,
    )


def bar_contributions(
    low: FloatArray,
    high: FloatArray,
    close: FloatArray,
    vol: FloatArray,
    e0: float,
    width: float,
    nb: int,
    method: str,
) -> FloatArray:
    """(bars x bins) matrix with each bar's volume distributed on the grid.

    Bars with NaN/non-positive volume or NaN prices contribute nothing; each
    row sums to the bar volume.
    """
    p = _parts(low, high, close, vol, e0, width, nb, method)
    n = len(vol)
    out = np.zeros((n, nb))
    np.add.at(out, (p.pt_row, p.pt_idx), p.pt_w)
    if len(p.iv_row):
        diff = np.zeros((n, nb + 1))
        diff[p.iv_row, p.iv_start] += p.iv_w  # one run per row: no duplicates
        diff[p.iv_row, p.iv_end] -= p.iv_w
        out += np.cumsum(diff, axis=1)[:, :nb]
    return out


def poc_value_area_rows(
    hist: FloatArray, value_area: float
) -> tuple[IntArray, IntArray, IntArray, FloatArray]:
    """POC / VAH / VAL bin indices and value-area volume for each histogram row.

    Rows without volume get index ``-1`` and NaN volume.

    Notes
    -----
    The greedy expansion (compare the next bin above vs below, take the
    larger, ties above) is evaluated for all rows at once: it is equivalent
    to a stable descending merge of the two outward sequences keyed by their
    running minimum (a bin can only be taken after all bins between it and
    the POC). That turns the per-row loop into one ``argsort``.
    """
    r, nb = hist.shape
    rows = np.arange(r)
    total = hist.sum(axis=1)
    has = total > 0
    rowmax = hist.max(axis=1) if nb else np.zeros(r)

    pos = hist > 0
    first = np.argmax(pos, axis=1)
    last = nb - 1 - np.argmax(pos[:, ::-1], axis=1)
    mid = (first + last) / 2.0
    cols = np.arange(nb)
    cand = hist >= (rowmax * (1.0 - _TIE_RTOL))[:, None]
    dist = np.where(cand, np.abs(cols[None, :] - mid[:, None]), np.inf)
    poc = np.argmin(dist, axis=1).astype(np.int64)
    poc_vol = hist[rows, poc]
    target = value_area * total * (1.0 - _TIE_RTOL)

    vah = poc.copy()
    val = poc.copy()
    va_vol = poc_vol.copy()
    m = nb - 1
    if m > 0:
        steps = np.arange(m)
        up_idx = poc[:, None] + 1 + steps[None, :]
        dn_idx = poc[:, None] - 1 - steps[None, :]
        up_v = np.where(
            up_idx < nb, np.take_along_axis(hist, np.minimum(up_idx, nb - 1), axis=1), -1.0
        )
        dn_v = np.where(dn_idx >= 0, np.take_along_axis(hist, np.maximum(dn_idx, 0), axis=1), -1.0)
        keys = np.concatenate(
            [np.minimum.accumulate(up_v, axis=1), np.minimum.accumulate(dn_v, axis=1)], axis=1
        )
        order = np.argsort(-keys, axis=1, kind="stable")  # ties: up side first
        taken = np.maximum(np.take_along_axis(np.concatenate([up_v, dn_v], axis=1), order, 1), 0)
        cum = poc_vol[:, None] + np.cumsum(taken, axis=1)
        reached = cum >= target[:, None]
        k = np.where(reached.any(axis=1), np.argmax(reached, axis=1), 2 * m - 1)
        n_up = np.cumsum(order < m, axis=1)[rows, k]
        n_dn = (k + 1) - n_up
        need = poc_vol < target
        vah = np.where(need, np.minimum(poc + n_up, last), poc)
        val = np.where(need, np.maximum(poc - n_dn, first), poc)
        va_vol = np.where(need, cum[rows, k], poc_vol)

    neg = np.full(r, -1, dtype=np.int64)
    return (
        np.where(has, poc, neg),
        np.where(has, vah, neg),
        np.where(has, val, neg),
        np.where(has, va_vol, np.nan),
    )


def histogram(
    low: FloatArray,
    high: FloatArray,
    close: FloatArray,
    vol: FloatArray,
    e0: float,
    width: float,
    nb: int,
    method: str,
) -> FloatArray:
    """Total volume per bin of a span, in ``O(bars + bins)``."""
    p = _parts(low, high, close, vol, e0, width, nb, method)
    hist = np.bincount(p.pt_idx, weights=p.pt_w, minlength=nb).astype(np.float64)
    if len(p.iv_row):
        diff = np.bincount(p.iv_start, weights=p.iv_w, minlength=nb + 1) - np.bincount(
            p.iv_end, weights=p.iv_w, minlength=nb + 1
        )
        hist += np.cumsum(diff)[:nb]
    return hist


def _level(centres: FloatArray, i: int) -> float:
    return float(centres[i]) if i >= 0 else float("nan")


def volume_profile(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    volume: pd.Series,
    bins: int = 50,
    tick_size: float | None = None,
    value_area: float = 0.70,
    method: ProfileMethod = "uniform",
    taker_buy_volume: pd.Series | None = None,
    max_bins: int = 10_000,
) -> VolumeProfileResult:
    """Volume profile of the given span of bars (pass the slice you want).

    Parameters
    ----------
    high, low, close, volume : pd.Series
        OHLCV of the span, same index. NaN prices/volumes are skipped.
    bins : int, default 50
        Number of equal-width bins over the span range (ignored if
        ``tick_size`` is given).
    tick_size : float, optional
        Row height; rows are centred on multiples of it.
    value_area : float, default 0.70
        Fraction of the volume in the value area, in ``(0, 1]``.
    method : {"uniform", "close"}, default "uniform"
        Intra-bar volume distribution (see module docstring).
    taker_buy_volume : pd.Series, optional
        If given, ``buy_volumes``/``sell_volumes`` are filled with the taker
        split (``taker_buy`` clipped to ``[0, volume]``) distributed with the
        same method. Bars with NaN taker data are excluded from the split.
    max_bins : int, default 10000
        Safety cap on the grid size.

    Returns
    -------
    VolumeProfileResult
        Histogram plus ``poc``/``vah``/``val`` (NaN if the span has no
        volume; empty arrays if it has no finite price).

    Raises
    ------
    ValueError
        On invalid parameters, misaligned inputs or a grid above ``max_bins``.
    """
    validate_period(bins, "bins")
    check_profile_params(value_area, method, max_bins)
    if tick_size is not None and not tick_size > 0:
        raise ValueError(f"tick_size must be > 0, got {tick_size}")
    if taker_buy_volume is None:
        high, low, close, volume = aligned(high, "high", low=low, close=close, volume=volume)
        tb = None
    else:
        high, low, close, volume, tbs = aligned(
            high, "high", low=low, close=close, volume=volume, taker_buy_volume=taker_buy_volume
        )
        tb = tbs.to_numpy()

    lo_a, hi_a, c_a, v_a = (s.to_numpy() for s in (low, high, close, volume))
    ext = [lo_a, hi_a, c_a] if method == "close" else [lo_a, hi_a]
    prices_all = np.concatenate(ext)
    prices_all = prices_all[np.isfinite(prices_all)]
    if len(prices_all) == 0:
        empty = np.zeros(0)
        return VolumeProfileResult(
            prices=empty, volumes=empty, bin_edges=empty, poc=float("nan"),
            vah=float("nan"), val=float("nan"), total_volume=0.0, value_area_volume=0.0,
            buy_volumes=None if tb is None else empty, sell_volumes=None if tb is None else empty,
        )
    lo_ext = float(prices_all.min())
    hi_ext = float(prices_all.max())

    if tick_size is not None:
        e0, width, nb, centres = tick_grid(lo_ext, hi_ext, float(tick_size), max_bins)
    elif hi_ext > lo_ext:
        nb = bins
        width = (hi_ext - lo_ext) / bins
        e0 = lo_ext
        centres = np.asarray(e0 + width * (np.arange(nb) + 0.5), dtype=np.float64)
    else:  # every price identical: one degenerate bin
        nb, width, e0 = 1, 0.0, lo_ext
        centres = np.array([lo_ext])
    edges = np.asarray(e0 + width * np.arange(nb + 1), dtype=np.float64)

    hist = histogram(lo_a, hi_a, c_a, v_a, e0, width, nb, method)
    buy = sell = None
    if tb is not None:
        tb_ok = np.isfinite(tb) & np.isfinite(v_a)
        tb_c = np.clip(tb, 0.0, np.where(np.isfinite(v_a), v_a, 0.0))
        buy = histogram(lo_a, hi_a, c_a, np.where(tb_ok, tb_c, np.nan), e0, width, nb, method)
        sell = histogram(
            lo_a, hi_a, c_a, np.where(tb_ok, v_a - tb_c, np.nan), e0, width, nb, method
        )

    poc, vah, val, va_vol = poc_value_area_rows(hist[None, :], value_area)
    total = float(hist.sum())
    return VolumeProfileResult(
        prices=centres,
        volumes=hist,
        bin_edges=edges,
        poc=_level(centres, int(poc[0])),
        vah=_level(centres, int(vah[0])),
        val=_level(centres, int(val[0])),
        total_volume=total,
        value_area_volume=float(va_vol[0]) if total > 0 else 0.0,
        buy_volumes=buy,
        sell_volumes=sell,
    )
