"""Exit-management overlay for the evaluation (lab only): trailing, breakeven, targets.

An :class:`ExitPolicy` changes HOW a signal's trade is managed after the entry
without touching the strategy (its params or ``params_version``): the entry, the
initial stop and ``1R = |entry fill - initial stop|`` stay those of the signal.
:func:`strategies.evaluate.evaluate_signals` applies it with
:func:`systems.bracket.simulate_managed` when
``EvalConfig.exit`` is set and not neutral; ``None`` or a neutral policy keep the
plain bracket simulation bit for bit.

Fields (defaults = the plain bracket):

- ``trail_r``: trailing stop at ``trail_r`` R from the best price since the entry
  (long: ``best_high - trail_r * R``; short: ``best_low + trail_r * R``).
- ``trail_activate_r``: the trailing only starts once the favourable excursion
  reaches this many R.
- ``breakeven_r``: once the favourable excursion reaches this many R the stop is at
  least the entry fill price.
- ``target``: ``"keep"`` the strategy's target, ``"none"`` (no target) or a number
  ``x`` (target at ``x`` R from the signal's planned entry:
  ``entry +/- x * |entry - stop|``).
- ``max_hold_mult``: multiplies the strategy's maximum holding time.
- ``opposite_exit``: exit at market at the first later signal of the opposite side.
- ``book_exit``: exit at market at the first later bar close where the strategy's own
  classic ("book") exit condition holds (:meth:`Strategy.book_exit`, e.g. Connors'
  close above the SMA(5)); only for strategies with a non-empty
  ``Strategy.book_exit_rule`` (see :func:`check_book_exit`). The caller computes the
  exit times and passes them as ``book_times`` to ``evaluate_signals``.
- ``update``: when the trailing / breakeven levels refresh: at each close of a bar
  of the strategy timeframe (``"tf"``) or after every 1m bar (``"1m"``).

Only the fields that differ from the default enter :meth:`ExitPolicy.canonical` (and so
the key), so adding a field never changes the key of an existing policy.
"""
from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, fields
from typing import Any, Literal

UpdateMode = Literal["tf", "1m"]
TargetMode = Literal["keep", "none"] | float

_NUMERIC_FIELDS = ("trail_r", "trail_activate_r", "breakeven_r", "max_hold_mult")
#: user-facing (Spanish) name of the ``book_exit`` field
BOOK_EXIT_TEXT = "salida clásica de la estrategia"


def _finite(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return out


@dataclass(frozen=True)
class ExitPolicy:
    """How a trade is managed after the entry (see module docstring).

    Attributes
    ----------
    trail_r : float or None, default None
        Trailing distance in R (> 0); ``None`` = no trailing stop.
    trail_activate_r : float, default 0.0
        Minimum favourable excursion (R, >= 0) before the trailing starts.
    breakeven_r : float or None, default None
        Favourable excursion (R, > 0) that moves the stop to the entry fill.
    target : {"keep", "none"} or float, default "keep"
        Strategy target, no target, or a target at ``x`` R (> 0) from the planned entry.
    max_hold_mult : float, default 1.0
        Multiplier (> 0) of the strategy's maximum holding time.
    opposite_exit : bool, default False
        Exit at market on the first later opposite-side signal.
    book_exit : bool, default False
        Exit at market on the first later bar close where the strategy's classic exit
        condition holds (``Strategy.book_exit``).
    update : {"tf", "1m"}, default "tf"
        Refresh period of the trailing / breakeven levels.
    """

    trail_r: float | None = None
    trail_activate_r: float = 0.0
    breakeven_r: float | None = None
    target: TargetMode = "keep"
    max_hold_mult: float = 1.0
    opposite_exit: bool = False
    book_exit: bool = False
    update: UpdateMode = "tf"

    def __post_init__(self) -> None:
        if self.trail_r is not None:
            trail = _finite(self.trail_r, "trail_r")
            if trail <= 0:
                raise ValueError(f"trail_r must be > 0, got {self.trail_r!r}")
            object.__setattr__(self, "trail_r", trail)
        activate = _finite(self.trail_activate_r, "trail_activate_r")
        if activate < 0:
            raise ValueError(f"trail_activate_r must be >= 0, got {self.trail_activate_r!r}")
        object.__setattr__(self, "trail_activate_r", activate)
        if self.breakeven_r is not None:
            be = _finite(self.breakeven_r, "breakeven_r")
            if be <= 0:
                raise ValueError(f"breakeven_r must be > 0, got {self.breakeven_r!r}")
            object.__setattr__(self, "breakeven_r", be)
        if isinstance(self.target, str):
            if self.target not in ("keep", "none"):
                raise ValueError(f"target must be 'keep', 'none' or a number > 0, "
                                 f"got {self.target!r}")
        else:
            tgt = _finite(self.target, "target")
            if tgt <= 0:
                raise ValueError(f"target must be > 0 R, got {self.target!r}")
            object.__setattr__(self, "target", tgt)
        mult = _finite(self.max_hold_mult, "max_hold_mult")
        if mult <= 0:
            raise ValueError(f"max_hold_mult must be > 0, got {self.max_hold_mult!r}")
        object.__setattr__(self, "max_hold_mult", mult)
        if not isinstance(self.opposite_exit, bool):
            raise ValueError(f"opposite_exit must be true or false, got {self.opposite_exit!r}")
        if not isinstance(self.book_exit, bool):
            raise ValueError(f"book_exit must be true or false, got {self.book_exit!r}")
        if self.update not in ("tf", "1m"):
            raise ValueError(f"update must be 'tf' or '1m', got {self.update!r}")

    # ------------------------------------------------------------------ (de)serialise
    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> ExitPolicy:
        """Strict constructor from a mapping (unknown keys raise ``ValueError``)."""
        if data is None:
            return cls()
        if not isinstance(data, Mapping):
            raise ValueError(f"an exit policy must be an object, got {data!r}")
        known = {f.name for f in fields(cls)}
        unknown = sorted(str(k) for k in data if k not in known)
        if unknown:
            raise ValueError(f"unknown exit policy fields {unknown}; valid: {sorted(known)}")
        return cls(**{str(k): v for k, v in data.items()})

    def canonical(self) -> dict[str, Any]:
        """Only the fields that differ from the default, numbers as ``float``, sorted keys."""
        default = ExitPolicy()
        out: dict[str, Any] = {}
        for f in sorted(fields(self), key=lambda x: x.name):
            value = getattr(self, f.name)
            if value == getattr(default, f.name):
                continue
            if f.name in _NUMERIC_FIELDS and value is not None:
                value = float(value)
            elif f.name == "target" and not isinstance(value, str):
                value = float(value)
            out[f.name] = value
        return out

    def canonical_json(self) -> str:
        """Compact JSON of :meth:`canonical` (sorted keys)."""
        return json.dumps(self.canonical(), sort_keys=True, separators=(",", ":"))

    def key(self) -> str:
        """First 8 hex chars of the sha256 of :meth:`canonical_json`."""
        return hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()[:8]

    @property
    def is_neutral(self) -> bool:
        """No field differs from the default (the plain bracket)."""
        return not self.canonical()

    # ------------------------------------------------------------------ helpers
    @property
    def manages_stop(self) -> bool:
        """Whether the stop can move (trailing or breakeven)."""
        return self.trail_r is not None or self.breakeven_r is not None

    def text(self) -> str:
        """Short ``k=v`` text of the non-default fields (``trail_r=2 target=none``).

        ``book_exit`` reads ``book_exit (salida clásica de la estrategia)``."""
        parts = []
        for k, v in self.canonical().items():
            if k == "book_exit" and v is True:
                parts.append(f"{k} ({BOOK_EXIT_TEXT})")
            elif isinstance(v, bool):
                parts.append(k if v else f"{k}=false")
            elif isinstance(v, float):
                parts.append(f"{k}={v:g}")
            else:
                parts.append(f"{k}={v}")
        return " ".join(parts)


def check_book_exit(policy: ExitPolicy | Mapping[str, Any] | None, strategy_id: str) -> None:
    """Refuse a ``book_exit`` policy for a strategy without a classic exit rule.

    Parameters
    ----------
    policy : ExitPolicy, mapping or None
        The exit policy (a mapping is validated with :meth:`ExitPolicy.from_dict`).
    strategy_id : str
        Registered strategy id.

    Raises
    ------
    ValueError
        ``policy.book_exit`` is set and ``Strategy.book_exit_rule`` is empty (Spanish
        message listing the strategies that support it), or the mapping is invalid.
    KeyError
        Unknown strategy id (only checked when ``book_exit`` is set).
    """
    if policy is None:
        return
    pol = policy if isinstance(policy, ExitPolicy) else ExitPolicy.from_dict(policy)
    if not pol.book_exit:
        return
    # lazy import: the strategies package imports evaluate, which imports this module
    from strategies.base import get_strategy, list_strategies

    if get_strategy(strategy_id).book_exit_rule:
        return
    supported = [sid for sid in list_strategies(include_experimental=True)
                 if get_strategy(sid).book_exit_rule]
    raise ValueError(
        f"la estrategia {strategy_id!r} no tiene salida clásica (book_exit): no define "
        f"book_exit_rule. La admiten: {', '.join(supported) or 'ninguna'}")


__all__ = ["BOOK_EXIT_TEXT", "ExitPolicy", "TargetMode", "UpdateMode", "check_book_exit"]
