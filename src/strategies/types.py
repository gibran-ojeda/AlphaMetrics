"""The strategy contract: context in, ``StrategyResult`` out (all frozen dataclasses).

Shape of a result (see ``SCHEMA.md`` for the JSON):

- ``t``: open times (epoch seconds) of the candles; every columnar series of
  every overlay is aligned to it (same length, ``None`` where undefined).
- ``panes``: sub-panels below the price chart (``"price"`` always exists).
- ``overlays``: typed drawing primitives (``Line``, ``Band``, ``Histogram``,
  ``Markers``, ``HLine``, ``Segments``, ``Zones``, ``Profile``) carrying a
  SEMANTIC colour role, never a colour.
- ``panel``: computed values with a one-line Spanish reading and a tone.
- ``checklist``: setup conditions evaluated on the last CLOSED bar.
- ``signals``: every historical signal; each is decided at the CLOSE of its
  bar (``signal_time = t + tf``) and executed afterwards.
- ``proposal``: the live trade plan (latest signal still valid) or ``None``.
"""
from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, ClassVar, Literal

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from intraday import tf_to_minutes
from strategies.params import Params
from strategies.serialize import (
    DEFAULT_DECIMALS,
    FloatArray,
    epoch_seconds,
    floats,
    num,
    price_decimals,
    series_list,
)
from systems.trade_costs import CostModel, TradeEconomics, trade_economics

SCHEMA_VERSION = 1

Role = Literal["primary", "secondary", "tertiary", "bull", "bear", "neutral", "muted", "warn"]
ROLES: tuple[Role, ...] = (
    "primary", "secondary", "tertiary", "bull", "bear", "neutral", "muted", "warn",
)
LineStyle = Literal["solid", "dashed", "dotted"]
MarkerPosition = Literal["above", "below", "at"]
MarkerShape = Literal["arrow_up", "arrow_down", "circle", "square"]
Tone = Literal["bull", "bear", "neutral", "warn"]
Fmt = Literal[
    "price", "pct", "bps", "r", "ratio", "sigma", "atr", "int", "float", "text", "bool", "time"
]
Side = Literal["long", "short"]
EntryType = Literal["market", "limit", "stop"]
Category = Literal["trend", "mean_reversion", "breakout", "structure", "volume"]
Evidence = Literal["publicada", "mixta", "folclore"]
Status = Literal["ok", "insufficient_data"]

PRICE_PANE = "price"


# --------------------------------------------------------------------------- context
@dataclass(frozen=True, eq=False)
class StrategyContext:
    """Market / execution context of one analysis (immutable).

    Attributes
    ----------
    symbol : str
        Ticker, e.g. ``"BTCUSDT"``.
    tf : str
        Timeframe of ``df`` (``"1m"`` ... ``"4h"``); ``tf_minutes`` derives from it.
    tick_size : float
        Price tick; every proposed price is a multiple of it and serialized
        prices are rounded to its decimals.
    asset_class : str, default "crypto"
        ``"crypto"`` (24/7) | ``"commodity"`` (metals, 24/5 with gaps) |
        ``"equity"``... Drives the default session anchor.
    fee_bps_taker, fee_bps_maker, slippage_bps : float
        Costs in bps per leg (see :class:`~systems.trade_costs.CostModel`).
    base_1m : DataFrame, optional
        The underlying 1m candles (same columns as ``df``) for higher-timeframe
        filters and for the evaluation. ``None`` = not available.
    aux : mapping of str to DataFrame, optional
        Auxiliary (non-candle) series by name (``"metrics"``, ``"funding"``...),
        each indexed by its own timestamps. Only strategies that declare
        ``requires_aux`` read them, through :func:`~strategies.kit.ctx_aux` /
        :func:`~strategies.kit.align_aux` (causal alignment). ``None`` =
        not available. Like ``base_1m`` it travels in the context because
        ``prepare_frame`` drops any extra column of the candle frame.
    """

    symbol: str
    tf: str
    tick_size: float
    asset_class: str = "crypto"
    fee_bps_taker: float = 5.0
    fee_bps_maker: float = 2.0
    slippage_bps: float = 1.0
    base_1m: pd.DataFrame | None = None
    aux: Mapping[str, pd.DataFrame] | None = None

    def __post_init__(self) -> None:
        tf_to_minutes(self.tf)  # raises ValueError on an unknown timeframe
        if not (math.isfinite(self.tick_size) and self.tick_size > 0):
            raise ValueError(f"tick_size must be positive, got {self.tick_size}")
        CostModel(self.fee_bps_taker, self.fee_bps_maker, self.slippage_bps)

    @property
    def tf_minutes(self) -> int:
        """Minutes per bar of ``tf``."""
        return tf_to_minutes(self.tf)

    @property
    def tf_seconds(self) -> int:
        """Seconds per bar of ``tf``."""
        return self.tf_minutes * 60

    @property
    def price_decimals(self) -> int:
        """Decimals implied by ``tick_size``."""
        return price_decimals(self.tick_size)

    @property
    def costs(self) -> CostModel:
        """Cost model built from the fee / slippage fields."""
        return CostModel(self.fee_bps_taker, self.fee_bps_maker, self.slippage_bps)

    def with_base(self, base_1m: pd.DataFrame | None) -> StrategyContext:
        """Copy of the context with another ``base_1m``."""
        return dataclasses.replace(self, base_1m=base_1m)

    def with_aux(self, aux: Mapping[str, pd.DataFrame] | None) -> StrategyContext:
        """Copy of the context with another ``aux`` (``None`` removes it)."""
        return dataclasses.replace(self, aux=aux)


# --------------------------------------------------------------------------- overlays
class _Fmt:
    """Rounding policy of one result: prices use the tick decimals."""

    def __init__(self, price_dec: int) -> None:
        self.price_dec = price_dec

    def dec(self, pane: str, override: int | None) -> int:
        if override is not None:
            return override
        return self.price_dec if pane == PRICE_PANE else DEFAULT_DECIMALS

    def price(self, value: float | None) -> float | None:
        return num(value, self.price_dec)


@dataclass(frozen=True, eq=False, kw_only=True)
class Overlay:
    """Common fields of every drawing primitive.

    Attributes
    ----------
    id : str
        Unique within the result (stable across runs: the frontend keys legend
        toggles on it).
    label : str
        Legend label in Spanish.
    pane : str, default "price"
        ``"price"`` or the id of a :class:`PaneSpec`.
    role : Role
        Semantic colour role; the frontend maps it to its palette.
    visible : bool, default True
        Initial visibility (secondary overlays may start hidden).
    """

    id: str
    label: str
    pane: str = PRICE_PANE
    role: Role = "primary"
    visible: bool = True
    type: ClassVar[str] = "overlay"

    def series_length(self) -> int | None:
        """Length of the columnar series (``None`` for sparse primitives)."""
        return None

    def roles(self) -> tuple[Role | None, ...]:
        """Every role used by the primitive (for validation)."""
        return (self.role,)

    def _base(self) -> dict[str, Any]:
        return {
            "type": self.type, "id": self.id, "label": self.label, "pane": self.pane,
            "role": self.role, "visible": self.visible,
        }

    def to_dict(self, fmt: _Fmt) -> dict[str, Any]:
        """JSON form (see SCHEMA.md)."""
        return self._base()


@dataclass(frozen=True, eq=False, kw_only=True)
class Line(Overlay):
    """A series drawn as a line, aligned to ``t`` (``values[i]`` belongs to ``t[i]``)."""

    values: FloatArray
    style: LineStyle = "solid"
    width: int = 1
    decimals: int | None = None
    type: ClassVar[str] = "line"

    def series_length(self) -> int | None:
        return len(self.values)

    def to_dict(self, fmt: _Fmt) -> dict[str, Any]:
        d = self._base()
        d.update(style=self.style, width=self.width,
                 values=series_list(self.values, fmt.dec(self.pane, self.decimals)))
        return d


@dataclass(frozen=True, eq=False, kw_only=True)
class Band(Overlay):
    """Upper / lower pair aligned to ``t``, optionally filled between them."""

    upper: FloatArray
    lower: FloatArray
    fill: bool = True
    style: LineStyle = "solid"
    decimals: int | None = None
    role: Role = "muted"
    type: ClassVar[str] = "band"

    def series_length(self) -> int | None:
        if len(self.upper) != len(self.lower):
            return -1
        return len(self.upper)

    def to_dict(self, fmt: _Fmt) -> dict[str, Any]:
        dec = fmt.dec(self.pane, self.decimals)
        d = self._base()
        d.update(fill=self.fill, style=self.style, upper=series_list(self.upper, dec),
                 lower=series_list(self.lower, dec))
        return d


@dataclass(frozen=True, eq=False, kw_only=True)
class Histogram(Overlay):
    """Signed bars aligned to ``t``: ``role`` for values >= 0, ``neg_role`` below 0.

    ``bar_roles`` (optional, aligned to ``t``) overrides the colour per bar
    (``None`` keeps the sign rule).
    """

    values: FloatArray
    role: Role = "bull"
    neg_role: Role = "bear"
    bar_roles: tuple[Role | None, ...] | None = None
    decimals: int | None = None
    type: ClassVar[str] = "histogram"

    def series_length(self) -> int | None:
        if self.bar_roles is not None and len(self.bar_roles) != len(self.values):
            return -1
        return len(self.values)

    def roles(self) -> tuple[Role | None, ...]:
        return (self.role, self.neg_role, *(self.bar_roles or ()))

    def to_dict(self, fmt: _Fmt) -> dict[str, Any]:
        d = self._base()
        d.update(neg_role=self.neg_role,
                 values=series_list(self.values, fmt.dec(self.pane, self.decimals)),
                 bar_roles=list(self.bar_roles) if self.bar_roles is not None else None)
        return d


@dataclass(frozen=True, kw_only=True)
class Marker:
    """One marker on a bar (``time`` = open time of the bar, epoch seconds)."""

    time: int
    position: MarkerPosition = "above"
    shape: MarkerShape = "circle"
    text: str = ""
    role: Role | None = None
    price: float | None = None


@dataclass(frozen=True, eq=False, kw_only=True)
class Markers(Overlay):
    """Sparse per-bar markers; ``item.role`` overrides the overlay role."""

    items: tuple[Marker, ...]
    role: Role = "neutral"
    type: ClassVar[str] = "markers"

    def roles(self) -> tuple[Role | None, ...]:
        return (self.role, *(m.role for m in self.items))

    def to_dict(self, fmt: _Fmt) -> dict[str, Any]:
        d = self._base()
        d["items"] = [
            {"t": m.time, "position": m.position, "shape": m.shape, "text": m.text,
             "role": m.role, "price": fmt.price(m.price)}
            for m in self.items
        ]
        return d


@dataclass(frozen=True, eq=False, kw_only=True)
class HLine(Overlay):
    """Horizontal level across the whole window."""

    price: float
    style: LineStyle = "dashed"
    width: int = 1
    type: ClassVar[str] = "hline"

    def to_dict(self, fmt: _Fmt) -> dict[str, Any]:
        d = self._base()
        d.update(price=num(self.price, fmt.dec(self.pane, None)), style=self.style,
                 width=self.width)
        return d


@dataclass(frozen=True, kw_only=True)
class Segment:
    """Horizontal level from ``t0`` to ``t1`` (``None`` = open to the right edge)."""

    t0: int
    t1: int | None
    price: float
    label: str = ""
    role: Role | None = None


@dataclass(frozen=True, eq=False, kw_only=True)
class Segments(Overlay):
    """Set of horizontal segments (session levels, pivots, opening range...)."""

    items: tuple[Segment, ...]
    style: LineStyle = "solid"
    width: int = 1
    type: ClassVar[str] = "segments"

    def roles(self) -> tuple[Role | None, ...]:
        return (self.role, *(s.role for s in self.items))

    def to_dict(self, fmt: _Fmt) -> dict[str, Any]:
        dec = fmt.dec(self.pane, None)
        d = self._base()
        d.update(style=self.style, width=self.width, items=[
            {"t0": s.t0, "t1": s.t1, "price": num(s.price, dec), "label": s.label,
             "role": s.role}
            for s in self.items
        ])
        return d


@dataclass(frozen=True, kw_only=True)
class Zone:
    """Time x price rectangle (``t1 = None``: still open, extends to the right edge)."""

    t0: int
    t1: int | None
    top: float
    bottom: float
    label: str = ""
    role: Role | None = None


@dataclass(frozen=True, eq=False, kw_only=True)
class Zones(Overlay):
    """Set of rectangles (FVG, order blocks, value area, session boxes...)."""

    items: tuple[Zone, ...]
    role: Role = "muted"
    type: ClassVar[str] = "zones"

    def roles(self) -> tuple[Role | None, ...]:
        return (self.role, *(z.role for z in self.items))

    def to_dict(self, fmt: _Fmt) -> dict[str, Any]:
        dec = fmt.dec(self.pane, None)
        d = self._base()
        d["items"] = [
            {"t0": z.t0, "t1": z.t1, "top": num(z.top, dec), "bottom": num(z.bottom, dec),
             "label": z.label, "role": z.role}
            for z in self.items
        ]
        return d


@dataclass(frozen=True, kw_only=True)
class ProfileBlock:
    """Volume-by-price histogram anchored to the time span ``[t0, t1]``.

    ``prices`` are bin centres (ascending) and ``volumes`` the volume per bin.
    """

    t0: int
    t1: int | None
    bin_size: float
    prices: tuple[float, ...]
    volumes: tuple[float, ...]
    poc: float | None = None
    vah: float | None = None
    val: float | None = None


@dataclass(frozen=True, eq=False, kw_only=True)
class Profile(Overlay):
    """Horizontal volume profiles (one block per session / range)."""

    items: tuple[ProfileBlock, ...]
    role: Role = "muted"
    type: ClassVar[str] = "profile"

    def to_dict(self, fmt: _Fmt) -> dict[str, Any]:
        dec = fmt.price_dec
        d = self._base()
        d["items"] = [
            {"t0": b.t0, "t1": b.t1, "bin_size": num(b.bin_size, dec + 2),
             "prices": floats(b.prices, dec), "volumes": floats(b.volumes, 4),
             "poc": num(b.poc, dec), "vah": num(b.vah, dec), "val": num(b.val, dec)}
            for b in self.items
        ]
        return d


@dataclass(frozen=True, kw_only=True)
class RefLine:
    """Fixed reference level of a sub-panel (e.g. 30 / 70 of an RSI)."""

    value: float
    label: str = ""
    role: Role = "muted"


@dataclass(frozen=True, kw_only=True)
class PaneSpec:
    """A sub-panel under the price chart.

    Attributes
    ----------
    id : str
        Referenced by ``Overlay.pane`` (``"price"`` is reserved).
    title : str
        Spanish title.
    ref_lines : tuple of RefLine
        Fixed horizontal references.
    fixed_range : (float, float), optional
        Fixed y-range (e.g. ``(0, 100)``); ``None`` = autoscale.
    """

    id: str
    title: str
    ref_lines: tuple[RefLine, ...] = ()
    fixed_range: tuple[float, float] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id, "title": self.title,
            "ref_lines": [{"value": num(r.value), "label": r.label, "role": r.role}
                          for r in self.ref_lines],
            "fixed_range": list(self.fixed_range) if self.fixed_range is not None else None,
        }


# --------------------------------------------------------------------------- panel / checklist
@dataclass(frozen=True, kw_only=True)
class PanelItem:
    """One computed value shown under the chart.

    ``value`` is in DISPLAY units for its ``fmt``: ``pct`` in percent (1.8 =
    1.8 %), ``bps`` in basis points, ``r`` in R, ``sigma`` in sigmas, ``atr``
    in ATR multiples, ``time`` in epoch seconds, ``price`` in quote currency.
    """

    group: str
    label: str
    value: float | int | str | bool | None
    fmt: Fmt = "float"
    reading: str = ""
    tone: Tone = "neutral"

    def to_dict(self, fmt: _Fmt) -> dict[str, Any]:
        value: Any = self.value
        if isinstance(value, (float, np.floating)):
            value = num(float(value), fmt.price_dec if self.fmt == "price" else 4)
        elif isinstance(value, np.integer):
            value = int(value)
        elif isinstance(value, np.bool_):
            value = bool(value)
        return {"group": self.group, "label": self.label, "value": value, "fmt": self.fmt,
                "reading": self.reading, "tone": self.tone}


@dataclass(frozen=True, kw_only=True)
class CheckItem:
    """One setup condition evaluated on the last closed bar."""

    label: str
    met: bool
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"label": self.label, "met": bool(self.met), "detail": self.detail}


# --------------------------------------------------------------------------- signals / plan
@dataclass(frozen=True, kw_only=True)
class Signal:
    """A trade signal decided at the close of bar ``bar_time``.

    Attributes
    ----------
    id : str
        Stable id ``"<bar_time>-<side>"``.
    bar_time : int
        Open time (epoch s) of the decision bar; matches an entry of ``t``.
    signal_time : int
        Close time of that bar (``bar_time + tf``): the decision instant.
        Execution happens at or after it, never before.
    side : {"long", "short"}
    entry_type : {"market", "limit", "stop"}
        Market at the next open; limit (better price) or stop (breakout) at
        ``entry`` until ``expires_at``.
    entry, stop : float
        Tick-rounded prices (``entry`` of a market order = reference close).
    targets : tuple of float
        T1 (and optional T2); T1 closes the trade in the evaluation.
    expires_at : int
        Epoch s after which an unfilled order / a stale proposal is dropped.
    max_hold_bars : int
        Time exit, in bars of ``tf``, counted from the fill.
    deadline : int or None
        Optional hard exit time (end of session).
    reason : str
        Spanish one-liner: why the signal fired.
    tags : tuple of str
        Machine-friendly labels (``"pullback"``, ``"htf_ok"``...).
    invalidation : str
        Spanish text: what kills the idea before entry.
    economics : TradeEconomics
        R:R gross / net, cost in R, breakeven win rate (for T1).
    viable : bool
        ``False`` when costs make the plan unattractive (see ``warnings``).
    warnings : tuple of str
        Spanish warnings with numbers.
    trigger : str or None
        Short Spanish name of the entry pattern for strategies with several
        (``"giro"``, ``"pullback"``, ``"ruptura"``, ``"retest"``...), so the
        UI can label / filter signals without parsing ``reason``.
    cancel_if_close_beyond : float or None
        Only for pending ``limit`` / ``stop`` orders: the order is cancelled
        at the close of the first bar of ``tf`` that closes beyond this level,
        seen from the entry (below it if the level is under the entry, above
        it otherwise), before it fills. Use :meth:`closes_beyond`.
    """

    id: str
    bar_time: int
    signal_time: int
    side: Side
    entry_type: EntryType
    entry: float
    stop: float
    targets: tuple[float, ...]
    expires_at: int
    max_hold_bars: int
    deadline: int | None
    reason: str
    tags: tuple[str, ...]
    invalidation: str
    economics: TradeEconomics
    viable: bool
    warnings: tuple[str, ...]
    trigger: str | None = None
    cancel_if_close_beyond: float | None = None

    def closes_beyond(self, closes: NDArray[np.float64]) -> NDArray[np.bool_]:
        """Which ``closes`` are beyond ``cancel_if_close_beyond`` (all False if unset)."""
        level = self.cancel_if_close_beyond
        if level is None:
            return np.zeros(len(closes), dtype=bool)
        with np.errstate(invalid="ignore"):
            out = closes < level if level < self.entry else closes > level
        return np.asarray(out, dtype=bool)

    def to_dict(self, fmt: _Fmt) -> dict[str, Any]:
        e = self.economics
        rr_t2 = None
        if len(self.targets) > 1 and e.risk > 0:
            rr_t2 = abs(self.targets[1] - self.entry) / e.risk
        return {
            "id": self.id, "t": self.bar_time, "signal_time": self.signal_time,
            "side": self.side, "entry_type": self.entry_type,
            "entry": fmt.price(self.entry), "stop": fmt.price(self.stop),
            "targets": [fmt.price(x) for x in self.targets],
            "expires_at": self.expires_at, "max_hold_bars": self.max_hold_bars,
            "deadline": self.deadline, "reason": self.reason, "trigger": self.trigger,
            "tags": list(self.tags),
            "invalidation": self.invalidation,
            "cancel_if_close_beyond": (None if self.cancel_if_close_beyond is None
                                       else fmt.price(self.cancel_if_close_beyond)),
            "risk": fmt.price(e.risk), "risk_pct": num(e.risk_pct, 4),
            "rr": num(e.rr, 3), "rr_t2": num(rr_t2, 3), "rr_net": num(e.rr_net, 3),
            "cost_r": num(e.cost_r, 3), "breakeven_winrate": num(e.breakeven_winrate, 4),
            "viable": self.viable, "warnings": list(self.warnings),
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any], costs: CostModel) -> Signal:
        """Rebuild a signal from its :meth:`to_dict` form (also a ``TradePlan`` dict).

        Every field the evaluation needs travels in the payload; prices are
        tick multiples, so rounding them to the tick decimals is lossless.
        ``economics`` is not read back (the payload rounds it): it is recomputed
        exactly with :func:`~systems.trade_costs.trade_economics`
        from side, entry, stop, T1 and entry type under ``costs`` (pass
        ``ctx.costs`` of the run that produced the signal to get an identical
        object). Derived keys (``risk``, ``rr``...) and extra keys are ignored.

        Parameters
        ----------
        d : mapping
            Output of :meth:`to_dict` (after a JSON round trip is fine).
        costs : CostModel
            Fees / slippage used to recompute ``economics``.

        Returns
        -------
        Signal

        Raises
        ------
        ValueError
            On a missing key, an unknown side / entry type or incoherent levels.
        """
        missing = [k for k in _SIGNAL_KEYS if k not in d]
        if missing:
            raise ValueError(f"faltan claves de la señal: {missing}")
        side = d["side"]
        entry_type = d["entry_type"]
        if side not in ("long", "short"):
            raise ValueError(f"lado no válido {side!r}")
        if entry_type not in ("market", "limit", "stop"):
            raise ValueError(f"tipo de entrada no válido {entry_type!r}")
        targets = tuple(float(x) for x in d["targets"])
        if not targets:
            raise ValueError("la señal no tiene objetivos")
        entry, stop = float(d["entry"]), float(d["stop"])
        deadline = d["deadline"]
        cancel = d.get("cancel_if_close_beyond")
        trigger = d.get("trigger")
        return cls(
            id=str(d["id"]),
            bar_time=int(d["t"]),
            signal_time=int(d["signal_time"]),
            side=side,
            entry_type=entry_type,
            entry=entry,
            stop=stop,
            targets=targets,
            expires_at=int(d["expires_at"]),
            max_hold_bars=int(d["max_hold_bars"]),
            deadline=None if deadline is None else int(deadline),
            reason=str(d["reason"]),
            tags=tuple(str(x) for x in d["tags"]),
            invalidation=str(d["invalidation"]),
            economics=trade_economics(side, entry, stop, targets[0], entry_type, costs),
            viable=bool(d["viable"]),
            warnings=tuple(str(x) for x in d["warnings"]),
            trigger=None if trigger is None else str(trigger),
            cancel_if_close_beyond=None if cancel is None else float(cancel),
        )


_SIGNAL_KEYS = (
    "id", "t", "signal_time", "side", "entry_type", "entry", "stop", "targets", "expires_at",
    "max_hold_bars", "deadline", "reason", "tags", "invalidation", "viable", "warnings",
)


@dataclass(frozen=True, kw_only=True)
class TradePlan:
    """The live proposal: a still-valid signal plus its validity window.

    Attributes
    ----------
    signal : Signal
        Levels, economics, reasons and warnings.
    valid_until : int
        Epoch s (= ``signal.expires_at``).
    bars_left : int
        Bars of ``tf`` until it expires (>= 1).
    last_price : float
        Last traded price seen (close of the last bar, even if still forming).
    """

    signal: Signal
    valid_until: int
    bars_left: int
    last_price: float

    def to_dict(self, fmt: _Fmt) -> dict[str, Any]:
        d = self.signal.to_dict(fmt)
        d.update(valid_until=self.valid_until, bars_left=self.bars_left,
                 last_price=fmt.price(self.last_price))
        return d


# --------------------------------------------------------------------------- results
@dataclass(frozen=True, eq=False, kw_only=True)
class Analysis:
    """What a strategy's ``compute`` returns; the framework adds ``t``, status, proposal.

    ``rejected_by_cost`` lets a strategy add setups it discarded itself for cost
    reasons; the ones rejected by :func:`~strategies.plan.make_signal`
    (``Rejected.kind == "cost"``) are counted automatically by ``analyze``.
    """

    overlays: Sequence[Overlay] = ()
    panes: Sequence[PaneSpec] = ()
    panel: Sequence[PanelItem] = ()
    checklist: Sequence[CheckItem] = ()
    signals: Sequence[Signal] = ()
    notes: Sequence[str] = ()
    rejected_by_cost: int = 0


@dataclass(frozen=True, eq=False, kw_only=True)
class StrategyResult:
    """Full output of ``Strategy.analyze`` (see module docstring and SCHEMA.md).

    ``frame`` is the normalised input (UTC index, ``complete`` and
    ``taker_buy_volume`` columns guaranteed); it is not serialized.
    ``rejected_by_cost`` counts the distinct (bar, side) setups discarded
    because the stop needed to cover the fees did not fit the structure.
    """

    strategy_id: str
    status: Status
    message: str
    frame: pd.DataFrame
    ctx: StrategyContext
    params: Params
    overlays: tuple[Overlay, ...] = ()
    panes: tuple[PaneSpec, ...] = ()
    panel: tuple[PanelItem, ...] = ()
    checklist: tuple[CheckItem, ...] = ()
    signals: tuple[Signal, ...] = ()
    proposal: TradePlan | None = None
    notes: tuple[str, ...] = ()
    rejected_by_cost: int = 0
    times: NDArray[np.int64] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "times", epoch_seconds(self.frame.index))

    @property
    def last_closed_time(self) -> int | None:
        """Open time of the last closed bar (epoch s) or ``None``."""
        complete = self.frame["complete"].to_numpy(dtype=bool) if len(self.frame) else None
        if complete is None or not complete.any():
            return None
        return int(self.times[np.flatnonzero(complete)[-1]])

    def problems(self) -> list[str]:
        """Contract violations (empty list = valid). Used by ``analyze`` and the tests."""
        out: list[str] = []
        n = len(self.times)
        pane_ids = {PRICE_PANE, *(p.id for p in self.panes)}
        if len(pane_ids) != len(self.panes) + 1:
            out.append("ids de paneles duplicados o 'price' redefinido")
        seen: set[str] = set()
        for ov in self.overlays:
            if ov.id in seen:
                out.append(f"overlay duplicado: {ov.id}")
            seen.add(ov.id)
            length = ov.series_length()
            if length is not None and length != n:
                out.append(f"overlay {ov.id}: longitud {length} != {n} velas")
            if ov.pane not in pane_ids:
                out.append(f"overlay {ov.id}: panel inexistente {ov.pane!r}")
            bad = [r for r in ov.roles() if r is not None and r not in ROLES]
            if bad:
                out.append(f"overlay {ov.id}: roles no válidos {bad}")
        complete = self.frame["complete"].to_numpy(dtype=bool) if n else np.zeros(0, bool)
        pos_of = {int(t): i for i, t in enumerate(self.times.tolist())}
        tick = self.ctx.tick_size
        for s in self.signals:
            i = pos_of.get(s.bar_time)
            if i is None:
                out.append(f"señal {s.id}: bar_time fuera de t")
            elif not complete[i]:
                out.append(f"señal {s.id}: decidida sobre una vela en formación")
            if s.signal_time != s.bar_time + self.ctx.tf_seconds:
                out.append(f"señal {s.id}: signal_time != cierre de la vela")
            levels = (s.entry, s.stop, *s.targets)
            if not s.targets or not all(math.isfinite(x) and x > 0 for x in levels):
                out.append(f"señal {s.id}: niveles no válidos")
                continue
            if s.side == "long":
                ok = s.stop < s.entry < s.targets[0] and list(s.targets) == sorted(s.targets)
            else:
                ok = s.stop > s.entry > s.targets[0] and list(s.targets) == sorted(
                    s.targets, reverse=True)
            if not ok:
                out.append(f"señal {s.id}: niveles incoherentes para {s.side}")
            if any(abs(x / tick - round(x / tick)) > 1e-6 for x in levels):
                out.append(f"señal {s.id}: niveles fuera de tick")
        return out

    def to_dict(self) -> dict[str, Any]:
        """Compact, JSON-safe payload (see SCHEMA.md)."""
        fmt = _Fmt(self.ctx.price_decimals)
        return {
            "schema_version": SCHEMA_VERSION,
            "meta": {
                "strategy": self.strategy_id,
                "status": self.status,
                "message": self.message,
                "symbol": self.ctx.symbol,
                "tf": self.ctx.tf,
                "tf_minutes": self.ctx.tf_minutes,
                "tick_size": self.ctx.tick_size,
                "price_decimals": self.ctx.price_decimals,
                "params": self.params.to_dict(),
                "n_bars": len(self.times),
                "last_closed_t": self.last_closed_time,
                "notes": list(self.notes),
                "rejected_by_cost": int(self.rejected_by_cost),
            },
            "t": self.times.tolist(),
            "panes": [p.to_dict() for p in self.panes],
            "overlays": [o.to_dict(fmt) for o in self.overlays],
            "panel": [p.to_dict(fmt) for p in self.panel],
            "checklist": [c.to_dict() for c in self.checklist],
            "signals": [s.to_dict(fmt) for s in self.signals],
            "proposal": self.proposal.to_dict(fmt) if self.proposal is not None else None,
        }


__all__ = [
    "ROLES",
    "SCHEMA_VERSION",
    "Analysis",
    "Band",
    "Category",
    "CheckItem",
    "EntryType",
    "Evidence",
    "Fmt",
    "HLine",
    "Histogram",
    "Line",
    "LineStyle",
    "Marker",
    "MarkerPosition",
    "MarkerShape",
    "Markers",
    "Overlay",
    "PaneSpec",
    "PanelItem",
    "Profile",
    "ProfileBlock",
    "RefLine",
    "Role",
    "Segment",
    "Segments",
    "Side",
    "Signal",
    "Status",
    "StrategyContext",
    "StrategyResult",
    "Tone",
    "TradePlan",
    "Zone",
    "Zones",
]
