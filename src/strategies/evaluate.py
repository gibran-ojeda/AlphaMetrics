"""Resolve historical signals with the bracket simulator, net of fees and slippage.

Each signal is simulated with :func:`systems.bracket.simulate_bracket`
on 1m candles (``base_1m``) from its ``signal_time`` on: entry per its order
kind, exit at the stop (touch, wins ties), T1 (limit, must be crossed), the
time limit ``max_hold_bars * tf`` or the optional ``deadline``. Costs follow the
maker / taker model of :mod:`systems.trade_costs`. With
``EvalConfig.limit_penetration_bps > 0`` limit entries and T1 must be passed by
that margin (conservative fill model); the default ``0`` is the strict cross.

Without ``base_1m`` the strategy's own candles are used (``bar_seconds = tf``):
fills and exits are then resolved at the resolution of ``tf``, so the order of
stop / target inside one bar is unknown (the stop wins) and time exits are
rounded to whole bars. The result says which resolution was used.

Anti-overlap (default ``overlap="skip"``): a signal arriving while the previous
trade of the strategy is still open (or unresolved) is marked ``skipped`` and
excluded from the statistics, so they never count impossible trades.

Exit policy (``EvalConfig.exit``, lab overlay, see
:mod:`strategies.exits`): ``None`` or a neutral policy keep the plain
bracket above bit for bit. Otherwise each trade is simulated with
:func:`systems.bracket.simulate_managed`: trailing / breakeven stop,
the policy's target, ``max_hold_bars * tf * max_hold_mult`` and, with
``opposite_exit``, a market exit at the first later opposite-side signal of the
same list and, with ``book_exit``, a market exit at the first later decision time of
the strategy's classic exit condition (``book_times``, computed by the caller from
``Strategy.book_exit``). Exit reasons ``trail`` / ``opposite`` / ``book`` are kept in
``Outcome.exit_reason`` and charged like a stop / a time exit / a time exit.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from strategies.exits import ExitPolicy
from strategies.serialize import epoch_seconds, num
from strategies.types import Signal, StrategyContext
from systems.bracket import entry_fill, simulate_bracket, simulate_managed
from systems.trade_costs import realized_r
from systems.trade_metrics import Metrics, TradeR, compute_metrics

OutcomeStatus = Literal["closed", "open", "no_fill", "skipped"]


@dataclass(frozen=True)
class EvalConfig:
    """Evaluation options.

    Attributes
    ----------
    overlap : {"skip", "allow"}, default "skip"
        ``skip``: ignore signals while the previous trade is open.
    target_index : int, default 0
        Which target closes the trade (0 = T1; falls back to the last one).
    only_viable : bool, default False
        Skip signals flagged not viable by the plan.
    limit_penetration_bps : float, default 0.0
        Conservative limit-fill model: a LIMIT entry fills only if price goes
        past ``entry`` by at least this many bps of ``entry``, and the target
        (a maker limit) only if price goes past it by this many bps of the
        target (see :mod:`systems.bracket`). ``0.0`` = the
        historical strict-cross rule, bit for bit.
    exit : ExitPolicy or None, default None
        Exit management overlay (trailing, breakeven, target, longer hold,
        opposite-signal exit, classic exit with ``book_times``; see
        :mod:`strategies.exits`). ``None`` or
        a neutral policy = the plain bracket, bit for bit.
    """

    overlap: Literal["skip", "allow"] = "skip"
    target_index: int = 0
    only_viable: bool = False
    limit_penetration_bps: float = 0.0
    exit: ExitPolicy | None = None

    def __post_init__(self) -> None:
        pen = self.limit_penetration_bps
        if not (math.isfinite(pen) and pen >= 0.0):
            raise ValueError(f"limit_penetration_bps must be finite and >= 0, got {pen!r}")


@dataclass(frozen=True)
class Outcome:
    """Simulated result of one signal.

    ``status``: ``closed`` (has ``r_net``), ``open`` (still running or not
    enough data; ``entry_time`` / ``entry_price`` are set once the order has
    filled, ``None`` while it is still pending), ``no_fill`` (order expired unfilled) or ``skipped``
    (overlap / not viable). ``r_gross`` / ``r_net`` are R-multiples before /
    after costs; ``mae_r`` / ``mfe_r`` the excursions in R.
    """

    signal_id: str
    status: OutcomeStatus
    exit_reason: str | None = None
    entry_time: int | None = None
    entry_price: float | None = None
    exit_time: int | None = None
    exit_price: float | None = None
    r_gross: float | None = None
    r_net: float | None = None
    holding_minutes: int | None = None
    bars_held: int | None = None
    mae_r: float | None = None
    mfe_r: float | None = None
    note: str = ""

    def to_dict(self, price_dec: int) -> dict[str, Any]:
        return {
            "status": self.status, "exit_reason": self.exit_reason,
            "entry_time": self.entry_time, "entry_price": num(self.entry_price, price_dec),
            "exit_time": self.exit_time, "exit_price": num(self.exit_price, price_dec),
            "r_gross": num(self.r_gross, 3), "r_net": num(self.r_net, 3),
            "holding_minutes": self.holding_minutes, "bars_held": self.bars_held,
            "mae_r": num(self.mae_r, 3), "mfe_r": num(self.mfe_r, 3), "note": self.note,
        }


@dataclass(frozen=True)
class Evaluation:
    """Outcomes per signal (same order as the input) and aggregated statistics.

    ``all`` / ``long`` / ``short`` are :class:`~systems.trade_metrics.Metrics`
    over the CLOSED trades (R net of costs). ``equity`` is the cumulative net R
    after each closed trade, ordered by exit time.
    """

    outcomes: tuple[Outcome, ...]
    all: Metrics
    long: Metrics
    short: Metrics
    total_r: float
    equity: tuple[tuple[int, float], ...]
    counts: dict[str, int]
    resolution: str
    window_days: float

    def outcome_for(self, signal_id: str) -> Outcome | None:
        """Outcome of a signal by id."""
        for o in self.outcomes:
            if o.signal_id == signal_id:
                return o
        return None

    def to_dict(self, price_dec: int = 8, *, include_outcomes: bool = True) -> dict[str, Any]:
        """JSON-safe statistics (and outcomes keyed by signal id if requested)."""
        d: dict[str, Any] = {
            "resolution": self.resolution,
            "window_days": num(self.window_days, 3),
            "counts": dict(self.counts),
            "total_r": num(self.total_r, 3),
            "all": _metrics_dict(self.all),
            "long": _metrics_dict(self.long),
            "short": _metrics_dict(self.short),
            "equity": [[t, num(r, 3)] for t, r in self.equity],
        }
        if include_outcomes:
            d["outcomes"] = {o.signal_id: o.to_dict(price_dec) for o in self.outcomes}
        return d


_METRIC_KEYS = (
    ("n", None), ("win_rate", 4), ("wilson_lb", 4), ("expectancy_r", 3),
    ("profit_factor", 3), ("max_dd_r", 3), ("avg_hold_min", 1), ("mae_r", 3), ("mfe_r", 3),
    ("cost_share", 4), ("t_stat", 3),
)


def _metrics_dict(m: Metrics) -> dict[str, Any]:
    raw = m.as_dict()
    return {k: (raw[k] if dec is None else num(raw[k], dec)) for k, dec in _METRIC_KEYS}


def _bars(frame: pd.DataFrame | None) -> pd.DataFrame | None:
    if frame is None or len(frame) == 0:
        return None
    data = frame.rename(columns={c: str(c).lower() for c in frame.columns})
    if "complete" in data.columns:
        data = data[data["complete"].astype("boolean").fillna(True).to_numpy(dtype=bool)]
    if not data.index.is_monotonic_increasing:
        data = data.sort_index(kind="stable")
    return data if len(data) else None


def _tf_closes(
    bars: pd.DataFrame | None, data: pd.DataFrame, ctx: StrategyContext,
) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
    """Open times and closes of the CLOSED bars of ``ctx.tf`` (from ``bars`` or the 1m)."""
    frame = _bars(bars)
    if frame is not None:
        return epoch_seconds(frame.index), frame["close"].to_numpy(dtype=np.float64)
    agg = data["close"].resample(f"{ctx.tf_minutes}min").last().dropna()
    times = epoch_seconds(agg.index)
    covered = times + ctx.tf_seconds <= int(epoch_seconds(data.index[-1:])[0]) + 60
    return times[covered], agg.to_numpy(dtype=np.float64)[covered]


def _cancel_time(
    s: Signal, times: NDArray[np.int64], closes: NDArray[np.float64], tf_seconds: int,
) -> int:
    """Effective expiry of a pending order with ``cancel_if_close_beyond``.

    The close of the first bar of ``tf`` opened at or after the signal (and
    closing before the order expires) beyond the level cancels the order at
    that close; the order could still fill during that bar.
    """
    lo_i = int(np.searchsorted(times, s.signal_time, side="left"))
    hi_i = int(np.searchsorted(times, s.expires_at - tf_seconds, side="left"))
    beyond = s.closes_beyond(closes[lo_i:hi_i])
    if not beyond.any():
        return s.expires_at
    return int(times[lo_i + int(beyond.argmax())]) + tf_seconds


def effective_expiries(
    signals: Sequence[Signal],
    base_1m: pd.DataFrame | None,
    ctx: StrategyContext,
    *,
    bars: pd.DataFrame | None = None,
) -> list[int]:
    """Expiry actually applied to each pending order by :func:`evaluate_signals`.

    ``expires_at``, or earlier when ``cancel_if_close_beyond`` cancels the
    order (same rule and same candles as the evaluation). Market orders and
    signals without candles keep ``expires_at``.
    """
    data = _bars(base_1m)
    if data is None:
        data = _bars(bars)
    if data is None or not isinstance(data.index, pd.DatetimeIndex):
        return [s.expires_at for s in signals]
    tf_closes: tuple[NDArray[np.int64], NDArray[np.float64]] | None = None
    out: list[int] = []
    for s in signals:
        if s.cancel_if_close_beyond is None or s.entry_type == "market":
            out.append(s.expires_at)
            continue
        if tf_closes is None:
            tf_closes = _tf_closes(bars, data, ctx)
        out.append(_cancel_time(s, *tf_closes, ctx.tf_seconds))
    return out


def evaluate_signals(
    signals: Sequence[Signal],
    base_1m: pd.DataFrame | None,
    ctx: StrategyContext,
    *,
    bars: pd.DataFrame | None = None,
    config: EvalConfig = EvalConfig(),
    book_times: Mapping[str, NDArray[np.int64] | Sequence[int]] | None = None,
) -> Evaluation:
    """Simulate every signal and aggregate the statistics in R net of costs.

    Parameters
    ----------
    signals : sequence of Signal
        Signals of a :class:`StrategyResult` (any order).
    base_1m : DataFrame or None
        1m candles (``open, high, low, close`` + optional ``complete``; only
        closed bars are used).
    ctx : StrategyContext
        Timeframe and costs.
    bars : DataFrame, optional
        Candles of ``ctx.tf``, used when ``base_1m`` is None (lower precision,
        see module docstring).
    config : EvalConfig
    book_times : mapping, optional
        Per side (``"long"`` / ``"short"``), ascending epoch seconds at which the
        strategy's classic exit decides to close a position of that side (bar close
        times). Required by, and only allowed with, a policy with ``book_exit``.

    Returns
    -------
    Evaluation

    Raises
    ------
    ValueError
        ``book_times`` without a non-neutral policy with ``book_exit``, or a policy with
        ``book_exit`` without ``book_times``.
    """
    book = _book_times(config.exit, book_times)
    data = _bars(base_1m)
    resolution = "1m"
    bar_seconds = 60
    if data is None:
        data = _bars(bars)
        resolution = ctx.tf
        bar_seconds = ctx.tf_seconds
    costs = ctx.costs
    order = sorted(range(len(signals)), key=lambda i: (signals[i].signal_time, i))
    outcomes: list[Outcome | None] = [None] * len(signals)

    if data is None or not isinstance(data.index, pd.DatetimeIndex):
        for i in order:
            outcomes[i] = Outcome(signals[i].id, "open", note="sin velas para simular")
        return _aggregate(signals, outcomes, resolution, 0.0)

    ot = epoch_seconds(data.index)
    o = data["open"].to_numpy(dtype=np.float64)
    h = data["high"].to_numpy(dtype=np.float64)
    lo = data["low"].to_numpy(dtype=np.float64)
    c = data["close"].to_numpy(dtype=np.float64)
    window_days = (int(ot[-1]) + bar_seconds - int(ot[0])) / 86400.0
    busy_until = -math.inf
    tf_closes: tuple[NDArray[np.int64], NDArray[np.float64]] | None = None
    # bps of the level -> price units; 0.0 * price == 0.0 keeps the strict-cross rule
    pen_frac = config.limit_penetration_bps / 1e4
    policy = config.exit if config.exit is not None and not config.exit.is_neutral else None
    opposite_times: dict[str, NDArray[np.int64]] = {}
    if policy is not None and policy.opposite_exit:
        for side in ("long", "short"):
            opposite_times[side] = np.sort(np.fromiter(
                (int(x.signal_time) for x in signals if x.side != side), dtype=np.int64))

    for i in order:
        s = signals[i]
        if config.only_viable and not s.viable:
            outcomes[i] = Outcome(s.id, "skipped", note="plan no viable por costes")
            continue
        if config.overlap == "skip" and s.signal_time < busy_until:
            outcomes[i] = Outcome(s.id, "skipped", note="solapada con la operación anterior")
            continue
        if int(ot[0]) > s.signal_time:
            outcomes[i] = Outcome(s.id, "open", note="sin velas desde la señal")
            continue
        start = int(np.searchsorted(ot, s.signal_time, side="left"))
        if s.entry_type == "market" and start < len(ot):
            if int(ot[start]) >= s.expires_at:
                outcomes[i] = Outcome(s.id, "no_fill", exit_time=s.expires_at,
                                      note="mercado sin velas al ejecutar (hueco de datos)")
                continue
            # A market order whose execution open is already beyond the stop or T1 is
            # not taken: the plan is void (gap through a level).
            first_open = float(o[start])
            direction = 1.0 if s.side == "long" else -1.0
            check_tgt = s.targets[0] if policy is None else _policy_target(s, policy, None)
            beyond = ("stop" if (first_open - s.stop) * direction <= 0
                      else "objetivo" if check_tgt is not None
                      and (first_open - check_tgt) * direction >= 0
                      else None)
            if beyond is not None:
                outcomes[i] = Outcome(s.id, "no_fill", exit_time=int(ot[start]),
                                      note=f"la apertura de ejecución ya superaba el {beyond}: "
                                           "plan invalidado")
                continue
        tgt = s.targets[config.target_index] if config.target_index < len(s.targets) \
            else s.targets[-1]
        expires_at = s.expires_at
        if s.cancel_if_close_beyond is not None and s.entry_type != "market":
            if tf_closes is None:
                tf_closes = _tf_closes(bars, data, ctx)
            expires_at = _cancel_time(s, *tf_closes, ctx.tf_seconds)
        pen_entry = s.entry * pen_frac if s.entry_type == "limit" else 0.0
        if policy is None:
            res = simulate_bracket(
                ot, o, h, lo, c, side=s.side, entry_type=s.entry_type, entry_ref=s.entry,
                stop=s.stop, target=tgt, signal_time=s.signal_time, expires_at=expires_at,
                max_hold_minutes=s.max_hold_bars * ctx.tf_minutes, session_deadline=s.deadline,
                bar_seconds=bar_seconds, limit_penetration=pen_entry,
                target_penetration=tgt * pen_frac,
            )
        else:
            m_tgt = _policy_target(s, policy, tgt)
            res = simulate_managed(
                ot, o, h, lo, c, side=s.side, entry_type=s.entry_type, entry_ref=s.entry,
                stop=s.stop, target=m_tgt, signal_time=s.signal_time, expires_at=expires_at,
                max_hold_minutes=s.max_hold_bars * ctx.tf_minutes * policy.max_hold_mult,
                session_deadline=s.deadline, bar_seconds=bar_seconds,
                limit_penetration=pen_entry,
                target_penetration=(m_tgt if m_tgt is not None else 0.0) * pen_frac,
                trail_r=policy.trail_r, trail_activate_r=policy.trail_activate_r,
                breakeven_r=policy.breakeven_r,
                exit_times=opposite_times.get(s.side, ()),
                update_seconds=ctx.tf_seconds if policy.update == "tf" else bar_seconds,
                book_times=book.get(s.side, ()),
            )
        if res is None:
            fill = entry_fill(ot, o, h, lo, side=s.side, entry_type=s.entry_type,
                              entry_ref=s.entry, signal_time=s.signal_time,
                              expires_at=expires_at, limit_penetration=pen_entry)
            if fill is None:
                outcomes[i] = Outcome(s.id, "open", note="orden pendiente de ejecución")
            else:
                outcomes[i] = Outcome(s.id, "open", entry_time=fill[0], entry_price=fill[1],
                                      note="posición abierta: sin stop, objetivo ni salida "
                                           "por tiempo todavía")
            busy_until = math.inf
            continue
        if not res.filled:
            note = ("la orden caducó sin ejecutarse" if expires_at >= s.expires_at else
                    "orden cancelada: una vela cerró más allá de "
                    f"{s.cancel_if_close_beyond} antes de ejecutarse")
            outcomes[i] = Outcome(s.id, "no_fill", exit_time=res.exit_time, note=note)
            continue
        assert res.entry_price is not None and res.exit_price is not None
        assert res.exit_time is not None and res.entry_time is not None
        reason = res.exit_reason
        exit_kind = _EXIT_KIND.get(reason, "time")
        r_gross, r_net = realized_r(s.side, res.entry_price, res.exit_price, s.stop,
                                    s.entry_type, exit_kind, costs)
        risk = abs(res.entry_price - s.stop)
        outcomes[i] = Outcome(
            s.id, "closed", exit_reason=reason, entry_time=res.entry_time,
            entry_price=res.entry_price, exit_time=res.exit_time, exit_price=res.exit_price,
            r_gross=r_gross, r_net=r_net, holding_minutes=res.holding_minutes,
            bars_held=max(1, math.ceil(res.holding_minutes / ctx.tf_minutes)),
            mae_r=res.mae / risk if risk > 0 else None,
            mfe_r=res.mfe / risk if risk > 0 else None,
        )
        busy_until = res.exit_time
    return _aggregate(signals, outcomes, resolution, window_days)


#: exit reason -> cost leg of :func:`realized_r` (a raised stop is charged like a stop,
#: an opposite-signal or classic exit like a time exit: all are market orders)
_EXIT_KIND: dict[str, Literal["stop", "target", "time", "session"]] = {
    "stop": "stop", "trail": "stop", "target": "target", "time": "time",
    "opposite": "time", "book": "time", "session": "session",
}


def _book_times(
    policy: ExitPolicy | None,
    book_times: Mapping[str, NDArray[np.int64] | Sequence[int]] | None,
) -> dict[str, NDArray[np.int64]]:
    """Validated per-side classic exit times (sorted ``int64``; ``{}`` when not used)."""
    wants = policy is not None and not policy.is_neutral and policy.book_exit
    if book_times is None:
        if wants:
            raise ValueError("the exit policy has book_exit but no book_times were given "
                             "(compute them with Strategy.book_exit)")
        return {}
    if not wants:
        raise ValueError("book_times need an exit policy with book_exit=True")
    unknown = sorted(str(k) for k in book_times if k not in ("long", "short"))
    if unknown:
        raise ValueError(f"book_times keys must be 'long' / 'short', got {unknown}")
    return {side: np.sort(np.asarray(times, dtype=np.int64))
            for side, times in book_times.items()}


def _policy_target(s: Signal, policy: ExitPolicy, keep: float | None) -> float | None:
    """Target price under ``policy``: ``keep`` (the strategy's), none, or ``x`` R from
    the planned entry (``entry +/- x * |entry - stop|``)."""
    if policy.target == "keep":
        return keep if keep is not None else s.targets[0]
    if policy.target == "none":
        return None
    direction = 1.0 if s.side == "long" else -1.0
    return s.entry + direction * float(policy.target) * abs(s.entry - s.stop)


def _aggregate(
    signals: Sequence[Signal],
    outcomes: list[Outcome | None],
    resolution: str,
    window_days: float,
) -> Evaluation:
    final = tuple(o if o is not None else Outcome(s.id, "open")
                  for s, o in zip(signals, outcomes, strict=True))
    trades: dict[str, list[TradeR]] = {"long": [], "short": []}
    closed: list[tuple[int, float]] = []
    for s, o in zip(signals, final, strict=True):
        if o.status != "closed" or o.r_net is None or not math.isfinite(o.r_net):
            continue
        r_gross = o.r_gross if o.r_gross is not None else o.r_net
        assert o.exit_time is not None
        trades[s.side].append(TradeR(
            r=o.r_net, pnl_net=o.r_net, pnl_gross=r_gross, costs=r_gross - o.r_net,
            holding_minutes=o.holding_minutes or 0, exit_time=float(o.exit_time),
            mae_r=o.mae_r, mfe_r=o.mfe_r,
        ))
        closed.append((o.exit_time, o.r_net))
    days = window_days if window_days > 0 else 1.0
    everything = trades["long"] + trades["short"]
    equity: list[tuple[int, float]] = []
    cum = 0.0
    for t, r in sorted(closed):
        cum += r
        equity.append((t, cum))
    counts = {k: sum(1 for o in final if o.status == k)
              for k in ("closed", "open", "no_fill", "skipped")}
    counts["signals"] = len(final)
    return Evaluation(
        outcomes=final,
        all=compute_metrics(everything, days),
        long=compute_metrics(trades["long"], days),
        short=compute_metrics(trades["short"], days),
        total_r=cum,
        equity=tuple(equity),
        counts=counts,
        resolution=resolution,
        window_days=window_days,
    )


__all__ = [
    "EvalConfig",
    "Evaluation",
    "Outcome",
    "OutcomeStatus",
    "effective_expiries",
    "evaluate_signals",
]
