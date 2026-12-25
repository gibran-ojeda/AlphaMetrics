"""Core utilities: validation, smoothing, rolling kernels and shared result types.

The ndarray kernels (``core.rolling`` and the ``*_values`` functions of
``core.smoothing``) are internal building blocks and are imported from their modules.
"""
from __future__ import annotations

from core.smoothing import ema_smooth, wilder_smooth
from core.types import (
    ADXResult,
    BollingerResult,
    DonchianResult,
    DrawdownResult,
    IchimokuResult,
    KeltnerResult,
    MACDResult,
    StochasticResult,
    VwapBandsResult,
)
from core.validation import validate_ohlcv, validate_period, validate_series

__all__ = [
    "validate_ohlcv", "validate_period", "validate_series",
    "wilder_smooth", "ema_smooth",
    "ADXResult", "BollingerResult", "DonchianResult", "DrawdownResult", "IchimokuResult",
    "KeltnerResult", "MACDResult", "StochasticResult", "VwapBandsResult",
]
