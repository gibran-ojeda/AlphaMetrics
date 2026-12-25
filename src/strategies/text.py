"""Number formatting for panel readings, warnings and reasons.

Decimal point, no thousands separator (``1234.5``) -- the same convention the
SPA uses for the numbers it formats itself, so a card never mixes ``2.22 %``
with ``2,222 %``. ``None`` / NaN -> ``"—"``.
"""
from __future__ import annotations

import math


def fnum(value: float | int | None, decimals: int = 2) -> str:
    """Format a number with a decimal point (``1.8`` -> ``"1.80"``)."""
    if value is None or not math.isfinite(float(value)):
        return "—"
    return f"{float(value):.{decimals}f}"


def fpct(value: float | None, decimals: int = 2) -> str:
    """Format a value already in percent (``0.35`` -> ``"0.35 %"``)."""
    return "—" if value is None or not math.isfinite(value) else f"{fnum(value, decimals)} %"


def fsigned(value: float | None, decimals: int = 2) -> str:
    """Format with an explicit sign (``+1.20`` / ``-0.40``)."""
    if value is None or not math.isfinite(value):
        return "—"
    sign = "+" if value >= 0 else "-"
    return sign + fnum(abs(value), decimals)


__all__ = ["fnum", "fpct", "fsigned"]
