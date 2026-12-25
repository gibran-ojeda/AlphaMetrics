"""Result dataclasses of the ``structure`` subpackage."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class NearestLevels:
    """Closest support / resistance around a price.

    ``support`` is the highest level ``<= price`` and ``resistance`` the
    lowest level ``> price`` (NaN when there is none). Distances are
    non-negative and expressed in ATR units (NaN without a valid ATR).
    """

    price: float
    support: float
    resistance: float
    support_distance_atr: float
    resistance_distance_atr: float


@dataclass(frozen=True)
class RoundStep:
    """Psychological round-number steps for a price magnitude."""

    major: float
    minor: float
