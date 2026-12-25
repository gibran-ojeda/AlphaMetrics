"""Trade level helpers: tick rounding, stop capping, R-multiple targets.

Pure functions to turn a raw entry / stop / target proposal into validated,
tick-rounded levels. Prices are rounded with a single fixed rule so that the
same inputs always yield the same outputs (deterministic replay).

Edge cases: a stop that collapses onto the entry after rounding, a stop that is
tighter than the minimum distance in basis points, or levels on the wrong side
of the entry are rejected (``make_levels`` returns ``None``).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Side = Literal["long", "short"]


@dataclass(frozen=True)
class Levels:
    """Validated, tick-rounded stop / target of a trade.

    Attributes
    ----------
    stop : float
        Stop price (rounded to the tick).
    target : float
        Target price (rounded to the tick).
    risk_dist : float
        Absolute distance ``|entry - stop|`` (1R in price units).
    """

    stop: float
    target: float
    risk_dist: float


def round_to_tick(price: float, tick: float) -> float:
    """Round a price to the nearest multiple of the tick size.

    Parameters
    ----------
    price : float
        Price to round.
    tick : float
        Tick size. A non-positive tick leaves the price unchanged.

    Returns
    -------
    float
        Price rounded to the nearest tick (fixed, deterministic rule).
    """
    if tick <= 0:
        return price
    return round(round(price / tick) * tick, 12)


def clamp01(x: float) -> float:
    """Clip a score to the closed interval [0, 1].

    Parameters
    ----------
    x : float
        Input value.

    Returns
    -------
    float
        ``x`` limited to ``[0, 1]``.
    """
    return max(0.0, min(1.0, x))


def cap_stop(entry: float, structural_stop: float, side: Side, max_dist: float) -> float:
    """Cap a structural stop to a maximum distance from the entry.

    If the structural stop lies farther than ``max_dist`` (e.g. ``k * ATR``) it
    is pulled in to that distance; it is never moved away from the entry.

    Parameters
    ----------
    entry : float
        Entry price.
    structural_stop : float
        Stop price given by market structure.
    side : {"long", "short"}
        Trade direction.
    max_dist : float
        Maximum allowed distance between entry and stop.

    Returns
    -------
    float
        Capped stop price.
    """
    if side == "long":
        return max(structural_stop, entry - max_dist)
    return min(structural_stop, entry + max_dist)


def target_from_rr(entry: float, risk_dist: float, rr: float, side: Side) -> float:
    """Symmetric target: ``entry +/- rr * risk_dist``.

    Parameters
    ----------
    entry : float
        Entry price.
    risk_dist : float
        Risk distance (1R in price units).
    rr : float
        Reward-to-risk multiple.
    side : {"long", "short"}
        Trade direction.

    Returns
    -------
    float
        Target price (above the entry for long, below for short).
    """
    if side == "long":
        return entry + rr * risk_dist
    return entry - rr * risk_dist


def make_levels(
    side: Side,
    entry: float,
    stop: float,
    target: float,
    *,
    tick_size: float,
    min_stop_bps: float,
) -> Levels | None:
    """Round and validate stop / target levels.

    Validation rules: coherent sides (long: ``stop < entry < target``; short:
    ``target < entry < stop``, both checked after tick rounding), a positive
    entry, and ``risk_dist >= (min_stop_bps / 1e4) * entry``. The strict side
    inequalities also reject a stop that collapses onto the entry after
    rounding, whatever ``min_stop_bps`` is.

    Parameters
    ----------
    side : {"long", "short"}
        Trade direction. Any other value yields ``None``.
    entry : float
        Entry price (not rounded).
    stop : float
        Raw stop price.
    target : float
        Raw target price.
    tick_size : float
        Tick size used to round stop and target.
    min_stop_bps : float
        Minimum stop distance in basis points of the entry.

    Returns
    -------
    Levels or None
        Rounded levels, or ``None`` if the proposal is invalid.
    """
    if entry <= 0:
        return None
    stop_r = round_to_tick(stop, tick_size)
    target_r = round_to_tick(target, tick_size)

    if side == "long":
        if not (stop_r < entry < target_r):
            return None
    elif side == "short":
        if not (target_r < entry < stop_r):
            return None
    else:
        return None

    risk_dist = abs(entry - stop_r)
    if risk_dist < (min_stop_bps / 1e4) * entry:
        return None
    return Levels(stop=stop_r, target=target_r, risk_dist=risk_dist)
