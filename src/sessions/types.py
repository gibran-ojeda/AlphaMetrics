"""Result types for :mod:`sessions`."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import time
from zoneinfo import ZoneInfo


@dataclass(frozen=True)
class SessionSpec:
    """A recurring trading window expressed in the LOCAL time of its venue.

    Attributes
    ----------
    name : str
        Identifier (``"london"``).
    tz : str
        IANA zone name (``"Europe/London"``). Using the local zone makes the
        window follow daylight saving time automatically.
    start : datetime.time
        Local opening time (inclusive).
    end : datetime.time
        Local closing time (exclusive). If ``end <= start`` the window crosses
        local midnight (e.g. 20:00-00:00 is written ``end=time(0, 0)``).
    weekdays : tuple[int, ...]
        Local weekdays (Monday=0 ... Sunday=6) on which a session OPENS. A
        window that crosses midnight belongs to the weekday it opened on.
    """

    name: str
    tz: str
    start: time
    end: time
    weekdays: tuple[int, ...] = (0, 1, 2, 3, 4)

    def __post_init__(self) -> None:
        ZoneInfo(self.tz)  # raises ZoneInfoNotFoundError for unknown zones
        if self.start == self.end:
            raise ValueError("session start and end must differ")
        if not self.weekdays or any(d not in range(7) for d in self.weekdays):
            raise ValueError(f"weekdays must be integers in 0..6, got {self.weekdays}")

    @property
    def start_seconds(self) -> int:
        """Opening time as seconds since local midnight."""
        return _seconds(self.start)

    @property
    def end_seconds(self) -> int:
        """Closing time as seconds since local midnight."""
        return _seconds(self.end)

    @property
    def crosses_midnight(self) -> bool:
        """True when the window wraps over local midnight."""
        return self.end_seconds <= self.start_seconds


def _seconds(t: time) -> int:
    return t.hour * 3600 + t.minute * 60 + t.second
