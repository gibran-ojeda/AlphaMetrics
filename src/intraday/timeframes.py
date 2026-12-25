"""Timeframe vocabulary: names, minutes, bars per day, annualisation factors.

All helpers assume a 24/7 market (crypto perpetuals, metals CFD-style feeds):
a day has 1440 minutes and a year has 365 days. For markets with sessions the
caller must derive its own factor.
"""

from __future__ import annotations

import re

TF_MINUTES: dict[str, int] = {
    "1m": 1,
    "2m": 2,
    "3m": 3,
    "5m": 5,
    "15m": 15,
    "30m": 30,
    "1h": 60,
}
"""Intraday timeframes from ``1m`` to ``1h`` (the original vocabulary of the product).

The longer ``2h`` / ``4h`` live in :data:`EXTENDED_TF_MINUTES`; keep this table
up to ``1h`` (the lab and the tests use it as "the intraday base").
"""

EXTENDED_TF_MINUTES: dict[str, int] = {**TF_MINUTES, "2h": 120, "4h": 240}
""":data:`TF_MINUTES` plus ``2h`` / ``4h``: every timeframe the library computes.

Valid in ``Strategy.recommended_tfs`` and in the backtest lab and, since phase 12,
served by the live app (web, API, tracker): ``core.enums.Timeframe`` mirrors this
table (a test keeps them in sync). Session strategies stop at ``1h``
(``Strategy.supports_tf``).
"""

_MINUTES_PER_DAY = 1440
_DAYS_PER_YEAR = 365
_TF_RE = re.compile(r"^(\d+)([mhd])$")
_UNIT_MINUTES = {"m": 1, "h": 60, "d": 1440}


def tf_to_minutes(tf: str) -> int:
    """Convert a timeframe name to minutes.

    Parameters
    ----------
    tf : str
        One of :data:`TF_MINUTES` (``"1m"``, ``"5m"``, ``"1h"``...). Any other
        ``<int><m|h|d>`` string (``"4h"``, ``"1d"``) is also accepted.

    Returns
    -------
    int
        Minutes per bar.

    Raises
    ------
    ValueError
        If ``tf`` cannot be parsed or is not positive.
    """
    if tf in TF_MINUTES:
        return TF_MINUTES[tf]
    match = _TF_RE.match(tf.strip().lower()) if isinstance(tf, str) else None
    if match is None:
        raise ValueError(f"unknown timeframe {tf!r}")
    minutes = int(match.group(1)) * _UNIT_MINUTES[match.group(2)]
    if minutes < 1:
        raise ValueError(f"timeframe must be positive, got {tf!r}")
    return minutes


def minutes_to_tf(minutes: int) -> str:
    """Inverse of :func:`tf_to_minutes` (``60`` -> ``"1h"``, ``5`` -> ``"5m"``).

    Standard names from :data:`TF_MINUTES` are returned verbatim; other values
    are rendered as ``"<n>d"`` (multiple of 1440), ``"<n>h"`` (multiple of 60)
    or ``"<n>m"``.

    Raises
    ------
    ValueError
        If ``minutes`` is not a positive integer.
    """
    if not isinstance(minutes, int) or isinstance(minutes, bool) or minutes < 1:
        raise ValueError(f"minutes must be a positive integer, got {minutes!r}")
    for name, value in TF_MINUTES.items():
        if value == minutes:
            return name
    if minutes % _MINUTES_PER_DAY == 0:
        return f"{minutes // _MINUTES_PER_DAY}d"
    if minutes % 60 == 0:
        return f"{minutes // 60}h"
    return f"{minutes}m"


def bars_per_day(tf: str | int) -> float:
    """Bars in a 24h day: ``1440 / minutes``.

    Parameters
    ----------
    tf : str or int
        Timeframe name or minutes per bar.

    Returns
    -------
    float
        Bars per day (not rounded: ``7m`` gives ``205.71...``).
    """
    return _MINUTES_PER_DAY / _minutes(tf)


def periods_per_year(tf: str | int) -> float:
    """Bars per year for a 24/7 market: ``365 * 1440 / minutes``.

    Use it as the explicit ``periods_per_year`` of annualised statistics.
    """
    return _DAYS_PER_YEAR * bars_per_day(tf)


def _minutes(tf: str | int) -> int:
    if isinstance(tf, str):
        return tf_to_minutes(tf)
    if isinstance(tf, bool) or not isinstance(tf, int) or tf < 1:
        raise ValueError(f"minutes must be a positive integer, got {tf!r}")
    return tf
