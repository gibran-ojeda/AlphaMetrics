"""Build validated, tick-rounded signals and pick the live proposal.

:func:`make_signal` is the single door through which a strategy emits a
signal. It applies the hybrid stop rule of the research (section 3.1):
structural stop, widened to at least ``min_atr`` ATR (and ``min_stop_bps``), and
the trade is REJECTED if the stop lies farther than ``max_atr`` ATR. Prices are
rounded to the tick conservatively (stop away from the entry, targets towards
it). It then computes the economics net of fees and slippage.

Cost floor (``StopRules.min_stop_from_cost``, on by default): the round-trip
cost of a stopped-out trade is ``cost_r = (entry_bps * entry + exit_bps *
stop) / 1e4 / risk``; keeping it ``<= max_cost_r`` needs a stop distance of at
least ``d_min = (entry_bps + exit_bps) * entry / (1e4 * max_cost_r +/- exit_bps)``
(``-`` for shorts, ``+`` for longs). A tighter stop is WIDENED to ``d_min``
instead of emitting a plan that cannot pay its fees; the target is recomputed
when it is a multiple of the risk (``rr``), so the R:R is kept. The signal is
REJECTED (``Rejected.kind == "cost"``) when the widened stop no longer fits the
structure (beyond ``max_atr`` ATR) or a structural target falls below
``min_rr`` net. Rejections by cost are counted by ``Strategy.analyze``
(``StrategyResult.rejected_by_cost``) through :func:`collect_rejections`.
With the floor off, a tight plan is emitted flagged ``viable=False`` (the
research rule of thumb: ``c > 0.35 R`` means ``stop% < 3 x cost%``).
"""
from __future__ import annotations

import math
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd

from strategies.serialize import epoch_seconds, to_epoch
from strategies.text import fnum
from strategies.types import (
    EntryType,
    Side,
    Signal,
    StrategyContext,
    TradePlan,
)
from systems.trade_costs import CostModel, trade_economics

_EPS = 1e-9

RejectKind = Literal["cost", "risk", "rr", "invalid"]


@dataclass(frozen=True)
class StopRules:
    """Stop-distance policy and viability threshold.

    Attributes
    ----------
    min_atr : float, default 1.0
        A tighter structural stop is widened to ``min_atr * ATR`` (0 = off).
    max_atr : float, default 3.0
        A stop farther than ``max_atr * ATR`` rejects the trade (inf = off).
    min_stop_bps : float, default 0.0
        Minimum stop distance in bps of the entry (widened, like ``min_atr``).
    max_cost_r : float, default 0.35
        Above this round-trip cost in R the plan is not viable.
    min_stop_from_cost : bool, default True
        Widen the stop to the minimum distance that keeps ``cost_r <=
        max_cost_r`` (see module docstring) instead of emitting a non-viable
        plan; reject it (kind ``"cost"``) when that stop does not fit.
    """

    min_atr: float = 1.0
    max_atr: float = 3.0
    min_stop_bps: float = 0.0
    max_cost_r: float = 0.35
    min_stop_from_cost: bool = True


@dataclass(frozen=True)
class Rejected:
    """Why :func:`make_signal` refused to build a signal (Spanish text).

    ``kind``: ``"cost"`` (the stop needed to cover the fees does not fit the
    structure / the target), ``"risk"`` (stop beyond ``max_atr``), ``"rr"``
    (R:R below the minimum) or ``"invalid"`` (data / levels).
    """

    reason: str
    kind: RejectKind = "invalid"


@dataclass
class RejectionLog:
    """Rejections seen while a strategy computes (see :func:`collect_rejections`).

    ``first_pos`` is the first bar on which a signal may be decided (the
    warm-up enforced by ``Strategy.analyze``): :func:`make_signal` rejects
    earlier bars, so strategies need no warm-up mask of their own.
    """

    items: list[tuple[int, Side, RejectKind]] = field(default_factory=list)
    first_pos: int = 0

    def count(self, kind: RejectKind, *, accepted: set[tuple[int, str]] | None = None,
              first_pos: int = 0) -> int:
        """Distinct (bar, side) setups rejected with ``kind`` and never accepted."""
        keys = {(pos, side) for pos, side, k in self.items if k == kind and pos >= first_pos}
        if accepted:
            keys = {key for key in keys if key not in accepted}
        return len(keys)


_LOG: ContextVar[RejectionLog | None] = ContextVar("alphametrics_rejections", default=None)


@contextmanager
def collect_rejections(first_pos: int = 0) -> Iterator[RejectionLog]:
    """Record every :class:`Rejected` produced by :func:`make_signal` in the block.

    Inside the block :func:`make_signal` also refuses bars before ``first_pos``.
    """
    log = RejectionLog(first_pos=max(0, int(first_pos)))
    token = _LOG.set(log)
    try:
        yield log
    finally:
        _LOG.reset(token)


def _reject(pos: int, side: Side, reason: str, kind: RejectKind) -> Rejected:
    log = _LOG.get()
    if log is not None and kind != "invalid":
        log.items.append((pos, side, kind))
    return Rejected(reason, kind)


def cost_min_distance(
    entry: float, side: Side, entry_type: EntryType, costs: CostModel, max_cost_r: float
) -> float:
    """Smallest stop distance (price units) with ``cost_r <= max_cost_r``.

    ``cost_r = (entry_bps * entry + exit_bps * stop) / 1e4 / d`` with ``stop =
    entry -/+ d``; solving ``cost_r = max_cost_r`` gives ``d = (entry_bps +
    exit_bps) * entry / (1e4 * max_cost_r + s * exit_bps)`` with ``s = +1``
    for longs and ``-1`` for shorts. ``inf`` when unreachable.
    """
    eb = costs.entry_bps(entry_type)
    xb = costs.exit_bps("stop")
    den = 1e4 * max_cost_r + (xb if side == "long" else -xb)
    if not (max_cost_r > 0 and den > 0):
        return math.inf
    return max(0.0, (eb + xb) * entry / den)


def round_price(price: float, tick: float, mode: Literal["nearest", "down", "up"]) -> float:
    """Round a price to a multiple of ``tick`` (``down`` = floor, ``up`` = ceil).

    A tolerance of 1e-9 ticks absorbs float noise, so a price already on the
    grid is never moved by a whole tick.
    """
    q = price / tick
    if mode == "down":
        steps = math.floor(q + 1e-9)
    elif mode == "up":
        steps = math.ceil(q - 1e-9)
    else:
        steps = round(q)
    decimals = max(0, -int(math.floor(math.log10(tick)))) + 2
    return round(steps * tick, decimals)


def make_signal(
    df: pd.DataFrame,
    pos: int,
    ctx: StrategyContext,
    *,
    side: Side,
    stop: float,
    reason: str,
    target: float | None = None,
    rr: float | None = None,
    target2: float | None = None,
    entry: float | None = None,
    entry_type: EntryType = "market",
    atr: float | None = None,
    rules: StopRules = StopRules(),
    min_rr: float | None = None,
    promote_t2: bool = False,
    expiry_bars: int = 1,
    max_hold_bars: int = 48,
    deadline: pd.Timestamp | int | None = None,
    tags: tuple[str, ...] = (),
    invalidation: str = "",
    trigger: str | None = None,
    cancel_if_close_beyond: float | None = None,
) -> Signal | Rejected:
    """Build a validated signal decided at the close of bar ``pos``.

    Parameters
    ----------
    df : DataFrame
        The normalised frame passed to ``compute`` (needs ``close`` and
        ``complete``).
    pos : int
        Integer position of the decision bar (must be a closed bar).
    ctx : StrategyContext
        Tick size, timeframe and costs.
    side : {"long", "short"}
    stop : float
        Structural stop (margin already added by the strategy).
    reason : str
        Spanish one-liner shown in the signal list.
    target : float, optional
        Structural target (used when ``rr`` is None).
    rr : float, optional
        Target at ``rr`` times the final risk (takes precedence over ``target``).
    target2 : float, optional
        Second target (must lie beyond T1, else dropped with a warning).
    entry : float, optional
        Entry price; defaults to the close of ``pos`` (required for limit / stop).
    entry_type : {"market", "limit", "stop"}, default "market"
    atr : float, optional
        ATR at ``pos`` for the stop rules; ``None`` disables the ATR rules.
    rules : StopRules
        Stop distance and viability policy.
    min_rr : float, optional
        Reject when the NET R:R to T1 (``rr_net``, after fees and slippage) is
        below this.
    promote_t2 : bool, default False
        When T1 does not pay ``min_rr`` but ``target2`` does, T2 becomes the
        only target (with a warning) instead of rejecting. For mean-reversion
        plans whose T1 (the mean) can sit too close once the stop is widened
        to cover costs and whose T2 (the opposite band) is a natural target.
    expiry_bars : int, default 1
        Validity of the order / proposal in bars after the signal.
    max_hold_bars : int, default 48
        Time exit in bars of ``tf``.
    deadline : Timestamp or int, optional
        Hard exit time (end of session).
    tags : tuple of str
        Machine-friendly labels.
    invalidation : str
        Spanish text describing what kills the idea before entry.
    trigger : str, optional
        Short name of the entry pattern (``Signal.trigger``).
    cancel_if_close_beyond : float, optional
        Cancel a pending limit / stop order when a bar of ``tf`` closes beyond
        this level as seen from the entry (``Signal.closes_beyond``);
        tick-rounded. Ignored for market orders, which fill at once.

    Returns
    -------
    Signal or Rejected
    """
    n = len(df)
    if not 0 <= pos < n:
        return Rejected("posición fuera del rango de velas")
    if not bool(df["complete"].iat[pos]):
        return Rejected("la vela está en formación: no se decide sobre ella")
    log = _LOG.get()
    if log is not None and pos < log.first_pos:
        return Rejected("vela dentro del calentamiento de la estrategia")
    if side not in ("long", "short"):
        return Rejected(f"lado no válido {side!r}")
    if expiry_bars < 1 or max_hold_bars < 1:
        return Rejected("expiry_bars y max_hold_bars deben ser >= 1")
    tick = ctx.tick_size
    direction = 1.0 if side == "long" else -1.0
    warnings: list[str] = []

    raw_entry = float(df["close"].iat[pos]) if entry is None else float(entry)
    if entry_type != "market" and entry is None:
        return Rejected("una orden limit/stop necesita precio de entrada")
    if not (math.isfinite(raw_entry) and raw_entry > 0):
        return Rejected("precio de entrada no válido")
    entry_r = round_price(raw_entry, tick, "nearest")

    if not math.isfinite(stop):
        return Rejected("stop no válido")
    dist = (entry_r - stop) * direction
    if dist <= 0:
        return Rejected("el stop está del lado equivocado de la entrada")
    if atr is not None:
        if not (math.isfinite(atr) and atr > 0):
            return Rejected("ATR no disponible (calentamiento o mercado plano)")
        if rules.min_atr > 0 and dist < rules.min_atr * atr:
            warnings.append(
                f"Stop ampliado de {fnum(dist / atr)} a {fnum(rules.min_atr)} ATR "
                "(el estructural era más estrecho)"
            )
            dist = rules.min_atr * atr
        if dist > rules.max_atr * atr * (1 + _EPS):
            return _reject(pos, side, f"stop a {fnum(dist / atr)} ATR, por encima del máximo de "
                                      f"{fnum(rules.max_atr)} ATR", "risk")
    min_dist = rules.min_stop_bps / 1e4 * entry_r
    if dist < min_dist:
        warnings.append(f"Stop ampliado al mínimo de {fnum(rules.min_stop_bps, 1)} pb")
        dist = min_dist
    widened_by_cost = False
    if rules.min_stop_from_cost:
        need = cost_min_distance(entry_r, side, entry_type, ctx.costs, rules.max_cost_r)
        need *= 1 + 1e-6  # margen frente al redondeo en coma flotante
        if dist < need:
            if not math.isfinite(need) or need >= entry_r:
                return _reject(pos, side, "ningún stop cubre las comisiones con el coste "
                                          "máximo indicado", "cost")
            if atr is not None and need > rules.max_atr * atr * (1 + _EPS):
                return _reject(
                    pos, side,
                    f"el stop necesario para cubrir comisiones ({fnum(need / entry_r * 1e4, 0)} "
                    f"pb = {fnum(need / atr)} ATR) supera el máximo de "
                    f"{fnum(rules.max_atr)} ATR: no cabe en la estructura", "cost")
            warnings.append(
                f"Stop ampliado de {fnum(dist / entry_r * 1e4, 0)} a "
                f"{fnum(need / entry_r * 1e4, 0)} pb para que las comisiones no superen "
                f"{fnum(rules.max_cost_r)}R"
            )
            dist = need
            widened_by_cost = True
    stop_r = round_price(entry_r - direction * dist, tick, "down" if side == "long" else "up")
    risk = abs(entry_r - stop_r)
    if risk <= 0 or stop_r <= 0:
        return Rejected("el stop colapsa sobre la entrada al redondear al tick")

    toward: Literal["down", "up"] = "down" if side == "long" else "up"
    if rr is not None:
        raw_target = entry_r + direction * rr * risk
    elif target is not None:
        raw_target = float(target)
    else:
        return Rejected("falta objetivo (target o rr)")
    if not math.isfinite(raw_target):
        return Rejected("objetivo no válido")
    t1 = round_price(raw_target, tick, toward)
    if (t1 - entry_r) * direction <= 0:
        if widened_by_cost:
            return _reject(pos, side, "con el stop ampliado por comisiones el objetivo "
                                      "estructural queda detrás de la entrada", "cost")
        return Rejected("el objetivo no está más allá de la entrada")
    if t1 <= 0:  # corto con un stop enorme (desplome de una moneda barata)
        return _reject(pos, side, "el objetivo del corto cae por debajo de cero", "risk")
    targets = [t1]
    if target2 is not None and math.isfinite(target2):
        t2 = round_price(float(target2), tick, toward)
        if t2 <= 0:
            warnings.append("T2 descartado: cae por debajo de cero")
        elif (t2 - t1) * direction > 0:
            targets.append(t2)
        else:
            warnings.append("T2 descartado: no está más allá de T1")

    economics = trade_economics(side, entry_r, stop_r, t1, entry_type, ctx.costs)
    if (min_rr is not None and economics.rr_net < min_rr - _EPS and promote_t2
            and len(targets) > 1):
        econ2 = trade_economics(side, entry_r, stop_r, targets[1], entry_type, ctx.costs)
        if econ2.rr_net >= min_rr - _EPS:
            warnings.append(
                f"T1 ({fnum(t1)}) solo paga {fnum(economics.rr_net)}R netos (mínimo "
                f"{fnum(min_rr)}): el objetivo pasa a T2"
            )
            targets, economics = [targets[1]], econ2
    if min_rr is not None and economics.rr_net < min_rr - _EPS:
        kind: RejectKind = "cost" if widened_by_cost else "rr"
        extra = (" con el stop ampliado para cubrir comisiones: el objetivo estructural no "
                 "compensa" if widened_by_cost else "")
        return _reject(pos, side, f"R:R neto {fnum(economics.rr_net)} por debajo del mínimo "
                                  f"{fnum(min_rr)}{extra}", kind)

    viable = True
    if economics.cost_r > rules.max_cost_r + 1e-6:
        viable = False
        warnings.append(
            f"Las comisiones y el slippage consumen {fnum(economics.cost_r)}R "
            f"(máx. {fnum(rules.max_cost_r)}R): stop demasiado ajustado para {ctx.tf}"
        )
    if economics.win_r_net <= 0:
        viable = False
        warnings.append("El objetivo no cubre los costes de la operación")
    elif economics.rr_net < 1:
        warnings.append(
            f"R:R neto {fnum(economics.rr_net)} < 1: hace falta un acierto superior al "
            f"{fnum(economics.breakeven_winrate * 100, 0)} %"
        )

    bar_time = int(epoch_seconds(df.index[pos : pos + 1])[0])
    signal_time = bar_time + ctx.tf_seconds
    return Signal(
        id=f"{bar_time}-{side}",
        bar_time=bar_time,
        signal_time=signal_time,
        side=side,
        entry_type=entry_type,
        entry=entry_r,
        stop=stop_r,
        targets=tuple(targets),
        expires_at=signal_time + expiry_bars * ctx.tf_seconds,
        max_hold_bars=int(max_hold_bars),
        deadline=None if deadline is None else to_epoch(deadline),
        reason=reason,
        tags=tuple(tags),
        invalidation=invalidation,
        economics=economics,
        viable=viable,
        warnings=tuple(warnings),
        trigger=trigger,
        cancel_if_close_beyond=(
            round_price(float(cancel_if_close_beyond), tick, "nearest")
            if cancel_if_close_beyond is not None and entry_type != "market"
            and math.isfinite(cancel_if_close_beyond) else None),
    )


def select_proposal(
    signals: tuple[Signal, ...], frame: pd.DataFrame, ctx: StrategyContext
) -> TradePlan | None:
    """The live proposal: the latest signal if it is still valid.

    Valid means: ``signal_time <= as_of < expires_at`` where ``as_of`` is the
    close time of the last closed bar, and no bar after ``signal_time``
    (including the bar still forming) has touched the stop or T1.

    Parameters
    ----------
    signals : tuple of Signal
        All signals of the result.
    frame : DataFrame
        Normalised frame (``high``, ``low``, ``close``, ``complete``).
    ctx : StrategyContext

    Returns
    -------
    TradePlan or None
    """
    if not signals or len(frame) == 0:
        return None
    complete = frame["complete"].to_numpy(dtype=bool)
    if not complete.any():
        return None
    times = epoch_seconds(frame.index)
    as_of = int(times[np.flatnonzero(complete)[-1]]) + ctx.tf_seconds
    sig = max(signals, key=lambda s: s.bar_time)
    if not (sig.signal_time <= as_of < sig.expires_at):
        return None
    after = times >= sig.signal_time
    if after.any():
        hi = float(np.nanmax(frame["high"].to_numpy(dtype=np.float64)[after]))
        lo = float(np.nanmin(frame["low"].to_numpy(dtype=np.float64)[after]))
        t1 = sig.targets[0]
        if sig.side == "long" and (lo <= sig.stop or hi >= t1):
            return None
        if sig.side == "short" and (hi >= sig.stop or lo <= t1):
            return None
        closes = frame["close"].to_numpy(dtype=np.float64)[after & complete]
        if sig.closes_beyond(closes).any():
            return None  # orden cancelada: una vela cerró más allá del nivel
    bars_left = max(1, math.ceil((sig.expires_at - as_of) / ctx.tf_seconds))
    return TradePlan(
        signal=sig,
        valid_until=sig.expires_at,
        bars_left=bars_left,
        last_price=float(frame["close"].iat[-1]),
    )


__all__ = [
    "RejectKind",
    "Rejected",
    "RejectionLog",
    "StopRules",
    "collect_rejections",
    "cost_min_distance",
    "make_signal",
    "round_price",
    "select_proposal",
]
