"""Bracket order simulation (entry + stop / target / time exit) on 1-minute bars.

Canonical fill rules, shared by every consumer that simulates fills:

- **Limit entry** fills only if price *crosses* ``entry_ref`` (long: ``low <
  entry_ref``; short: ``high > entry_ref``) on a bar that opens before
  ``expires_at``. Merely touching the level does not fill. A gap through the
  level fills at the bar's open (better price). If it never crosses, the result
  is ``no_fill`` (zero P&L, a non-trade).
- **Market entry** fills at the open of the first bar at or after the signal.
- **Stop entry** (breakout order) triggers on *touch* of ``entry_ref`` (long:
  ``high >= entry_ref``; short: ``low <= entry_ref``) on a bar that opens
  before ``expires_at``, and fills at ``entry_ref``. A gap through the level
  fills at the bar's open (worse price, as a real stop order would). If it is
  never touched, the result is ``no_fill``.
- **Stop** triggers on touch (``low <= stop`` for long, ``high >= stop`` for
  short) and fills at the stop price. **Target** is a limit and must be
  crossed (``high > target`` for long, ``low < target`` for short) and fills at
  the target price. If one bar hits both, the **stop wins** (conservative).
- **Minimum penetration** (conservative limit-fill model, optional): with
  ``limit_penetration = p > 0`` (price units) a limit ENTRY fills only if price
  goes past the level by at least ``p`` (long: ``low <= entry_ref - p``; short:
  ``high >= entry_ref + p``) and the TARGET (a resting maker limit) only if
  ``high >= target + p`` (long) / ``low <= target - p`` (short); the target
  distance is ``target_penetration`` (defaults to ``limit_penetration``). The
  fill price is still the level; a gap fills a limit entry at the open only if
  the open itself already satisfies the penetrated condition (``open <=
  entry_ref - p`` for a long). With ``p == 0`` (default) the rule is exactly the
  strict cross above (``<`` / ``>``, a touch does not fill): ``<=`` is used only
  for ``p > 0``, which converges to the strict cross as ``p -> 0+``. The stop,
  stop-order entries and market entries never use it.
- **Time exit**: at the close of the first bar whose close time reaches the
  deadline (``entry_time + max_hold`` or the optional session deadline,
  whichever is earlier); exits at that bar's close.

:func:`simulate_managed` adds exit management on top of these rules (trailing /
breakeven stop refreshed without look-ahead, optional target, extra market exits);
see its docstring. :func:`simulate_bracket` itself never moves the stop.

The entry bar itself is scanned for stop / target / deadline (the entry is
assumed to happen at the bar's open for a market order, or somewhere inside the
bar for a limit order), exactly as in the original evaluator implementation.

Prices are reference prices with no embedded slippage. Costs are optional and
flat: ``fee_bps`` and ``slippage_bps`` are charged on each leg (entry and exit)
as basis points of that leg's price and subtracted from the R-multiple. This is
a simplification of a full cost model (no maker / taker split, no funding).

Times are epoch seconds (``int``). Bar arrays may carry ``datetime64`` open
times of any resolution; they are converted to epoch seconds. Bars must be
sorted by ascending ``open_time`` and are assumed to be ``bar_seconds`` long
(default 60, i.e. 1m bars; pass the bar length to simulate on coarser bars, at
the price of a coarser intrabar resolution).
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

Side = Literal["long", "short"]
EntryType = Literal["limit", "market", "stop"]
ExitReason = Literal["stop", "target", "time", "session", "no_fill", "trail", "opposite",
                     "book"]
"""Why a bracket closed; ``"trail"`` / ``"opposite"`` / ``"book"`` only come from
:func:`simulate_managed`."""

TimeLike = int | np.integer[Any] | np.datetime64 | datetime
"""Scalar timestamp: epoch seconds, ``datetime64`` or ``datetime`` (naive = UTC)."""

_BAR_SECONDS = 60


@dataclass(frozen=True)
class BracketResult:
    """Terminal outcome of one simulated bracket.

    Attributes
    ----------
    filled : bool
        ``False`` for ``no_fill``; the entry / exit price fields are then ``None``.
    entry_time : int or None
        Epoch seconds of the open of the entry bar.
    entry_price : float or None
        Entry fill price (``entry_ref``, or the bar open on a gap / market).
    exit_time : int or None
        Epoch seconds of the close of the exit bar (``expires_at`` for
        ``no_fill``).
    exit_price : float or None
        Exit fill price (stop, target or bar close).
    exit_reason : {"stop", "target", "time", "session", "no_fill", "trail", "opposite", "book"}
        Why the position was closed (``"trail"``: a stop raised by trailing or
        breakeven; ``"opposite"``: market exit on an opposite signal; ``"book"``:
        market exit on the strategy's classic exit condition; all three only
        from :func:`simulate_managed`).
    r_multiple : float
        Result in R, net of the flat costs: ``(signed move - costs) / |entry -
        stop|``. ``0.0`` for ``no_fill``; ``nan`` if ``entry == stop``.
    bars_held : int
        Number of 1m bars from the entry bar to the exit bar, both inclusive.
    holding_minutes : int
        Minutes between entry time and exit time.
    mae : float
        Maximum adverse excursion in price units (>= 0), entry bar to exit bar.
    mfe : float
        Maximum favourable excursion in price units (>= 0), entry bar to exit bar.
    """

    filled: bool
    entry_time: int | None
    entry_price: float | None
    exit_time: int | None
    exit_price: float | None
    exit_reason: ExitReason
    r_multiple: float
    bars_held: int
    holding_minutes: int
    mae: float
    mfe: float


@dataclass(frozen=True)
class BracketSignal:
    """One signal to resolve with :func:`simulate_brackets`.

    Fields have the same meaning as the keyword arguments of
    :func:`simulate_bracket`.
    """

    side: Side
    entry_type: EntryType
    entry_ref: float
    stop: float
    target: float
    signal_time: TimeLike
    expires_at: TimeLike
    max_hold_minutes: int
    session_deadline: TimeLike | None = None


def _epoch(value: TimeLike) -> int:
    """Convert a scalar timestamp to epoch seconds."""
    if isinstance(value, np.datetime64):
        return int(value.astype("datetime64[s]").astype(np.int64))
    if isinstance(value, datetime):
        if value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        return math.floor(value.timestamp())
    return int(value)


def _epoch_array(values: NDArray[np.generic] | Sequence[int]) -> NDArray[np.int64]:
    """Convert an array of open times to epoch seconds (``int64``)."""
    arr = np.asarray(values)
    if arr.dtype.kind == "M":
        return arr.astype("datetime64[s]").astype(np.int64)
    return arr.astype(np.int64, copy=False)


def _sorted_times(values: NDArray[np.generic] | Sequence[int], name: str) -> NDArray[np.int64]:
    """Epoch seconds of extra exit times (``ValueError`` if not ascending)."""
    out = _epoch_array(values) if len(values) else np.zeros(0, dtype=np.int64)
    if out.size > 1 and bool((np.diff(out) < 0).any()):
        raise ValueError(f"{name} must be sorted ascending")
    return out


def _float_array(values: NDArray[np.float64] | Sequence[float]) -> NDArray[np.float64]:
    return np.asarray(values, dtype=np.float64)


def _no_fill(expires_at: int) -> BracketResult:
    return BracketResult(
        filled=False, entry_time=None, entry_price=None, exit_time=expires_at,
        exit_price=None, exit_reason="no_fill", r_multiple=0.0, bars_held=0,
        holding_minutes=0, mae=0.0, mfe=0.0,
    )


def _check_penetration(value: float, name: str) -> float:
    value = float(value)
    if not (math.isfinite(value) and value >= 0.0):
        raise ValueError(f"{name} must be a finite number >= 0, got {value!r}")
    return value


def _past_below(values: Any, level: float, pen: float) -> Any:
    """``values`` went below ``level`` by ``pen``: strict ``<`` if ``pen == 0``."""
    return values < level if pen == 0.0 else values <= level - pen


def _past_above(values: Any, level: float, pen: float) -> Any:
    """``values`` went above ``level`` by ``pen``: strict ``>`` if ``pen == 0``."""
    return values > level if pen == 0.0 else values >= level + pen


def _entry_fill(
    open_times: NDArray[np.int64],
    opens: NDArray[np.float64],
    highs: NDArray[np.float64],
    lows: NDArray[np.float64],
    *,
    start: int,
    signal: BracketSignal,
    limit_penetration: float = 0.0,
) -> tuple[int, float] | None:
    """Entry bar index and fill price, or ``None`` if not filled (yet) in the bars."""
    n = len(open_times)
    is_long = signal.side == "long"
    if signal.entry_type == "market":
        return (start, float(opens[start])) if start < n else None
    # limit: must CROSS the level (better price); stop order: a TOUCH
    # triggers it (breakout). Only bars opening before expiry can fill.
    expires_at = _epoch(signal.expires_at)
    end = max(start, int(np.searchsorted(open_times, expires_at, side="left")))
    is_stop_order = signal.entry_type == "stop"
    if is_stop_order:
        crossed = (highs[start:end] >= signal.entry_ref if is_long
                   else lows[start:end] <= signal.entry_ref)
    elif is_long:
        crossed = _past_below(lows[start:end], signal.entry_ref, limit_penetration)
    else:
        crossed = _past_above(highs[start:end], signal.entry_ref, limit_penetration)
    if not crossed.any():
        return None
    entry_idx = start + int(crossed.argmax())
    bar_open = float(opens[entry_idx])
    if is_stop_order:  # a gap through a stop order fills at the (worse) open
        gap = bar_open > signal.entry_ref if is_long else bar_open < signal.entry_ref
    else:  # a gap through a limit order fills at the (better) open
        gap = bool(_past_below(bar_open, signal.entry_ref, limit_penetration) if is_long
                   else _past_above(bar_open, signal.entry_ref, limit_penetration))
    return entry_idx, (bar_open if gap else signal.entry_ref)


def entry_fill(
    open_times: NDArray[np.generic] | Sequence[int],
    opens: NDArray[np.float64] | Sequence[float],
    highs: NDArray[np.float64] | Sequence[float],
    lows: NDArray[np.float64] | Sequence[float],
    *,
    side: Side,
    entry_type: EntryType,
    entry_ref: float,
    signal_time: TimeLike,
    expires_at: TimeLike,
    limit_penetration: float = 0.0,
) -> tuple[int, float] | None:
    """Entry of a bracket with the same fill rules as :func:`simulate_bracket`.

    ``limit_penetration`` (price units, >= 0) is the minimum penetration of a
    limit entry (see the module docstring); ``0.0`` = strict cross.

    Returns
    -------
    tuple of (int, float) or None
        ``(entry_time, entry_price)`` (epoch s of the entry bar's open) or
        ``None`` while the order has not filled in the available bars. Lets
        a caller report the entry of a position that is still open (for which
        ``simulate_bracket`` returns ``None``).
    """
    ot, o, h, lo, _ = _prepare(open_times, opens, highs, lows, opens)
    signal = BracketSignal(
        side=side, entry_type=entry_type, entry_ref=entry_ref, stop=entry_ref,
        target=entry_ref, signal_time=signal_time, expires_at=expires_at, max_hold_minutes=0,
    )
    pen = _check_penetration(limit_penetration, "limit_penetration")
    start = int(np.searchsorted(ot, _epoch(signal_time), side="left"))
    fill = _entry_fill(ot, o, h, lo, start=start, signal=signal, limit_penetration=pen)
    return None if fill is None else (int(ot[fill[0]]), fill[1])


def _simulate_one(
    open_times: NDArray[np.int64],
    opens: NDArray[np.float64],
    highs: NDArray[np.float64],
    lows: NDArray[np.float64],
    closes: NDArray[np.float64],
    *,
    start: int,
    signal: BracketSignal,
    now: int | None,
    fee_bps: float,
    slippage_bps: float,
    bar_seconds: int = _BAR_SECONDS,
    limit_penetration: float = 0.0,
    target_penetration: float = 0.0,
) -> BracketResult | None:
    """Resolve one signal. ``start`` = first bar index with open >= signal time."""
    if signal.side not in ("long", "short"):
        raise ValueError(f"side must be 'long' or 'short', got {signal.side!r}")
    if signal.entry_type not in ("limit", "market", "stop"):
        raise ValueError(
            f"entry_type must be 'limit', 'market' or 'stop', got {signal.entry_type!r}"
        )

    is_long = signal.side == "long"
    n = len(open_times)
    expires_at = _epoch(signal.expires_at)
    signal_time = _epoch(signal.signal_time)

    if start < n:
        last_seen = int(open_times[n - 1]) + bar_seconds
    else:
        last_seen = now if now is not None else signal_time
    horizon = now if now is not None else last_seen

    # -- Entry ---------------------------------------------------------------
    fill = _entry_fill(open_times, opens, highs, lows, start=start, signal=signal,
                       limit_penetration=limit_penetration)
    if fill is None:
        if signal.entry_type != "market" and horizon >= expires_at:
            return _no_fill(expires_at)
        return None  # still inside the fill window, more bars needed
    entry_idx, entry_price = fill
    entry_time = int(open_times[entry_idx])

    # -- Bracket: stop (touch) / target (cross) / time (hold or session) -----
    deadline = entry_time + int(signal.max_hold_minutes) * 60
    deadline_reason: ExitReason = "time"
    if signal.session_deadline is not None:
        session_deadline = _epoch(signal.session_deadline)
        if session_deadline < deadline:
            deadline = session_deadline
            deadline_reason = "session"

    # First bar whose close time (open + 60) reaches the deadline, never before
    # the entry bar (the entry bar is always scanned).
    dl_idx = max(
        entry_idx,
        int(np.searchsorted(open_times, deadline - bar_seconds, side="left")),
    )
    stop_end = min(n, dl_idx + 1)
    seg_high = highs[entry_idx:stop_end]
    seg_low = lows[entry_idx:stop_end]
    if is_long:
        stop_hit = seg_low <= signal.stop
        target_hit = _past_above(seg_high, signal.target, target_penetration)
    else:
        stop_hit = seg_high >= signal.stop
        target_hit = _past_below(seg_low, signal.target, target_penetration)
    events = stop_hit | target_hit

    exit_reason: ExitReason
    if events.any():
        exit_idx = entry_idx + int(events.argmax())
        if stop_hit[exit_idx - entry_idx]:  # same-bar tie: the stop wins
            exit_price = signal.stop
            exit_reason = "stop"
        else:
            exit_price = signal.target
            exit_reason = "target"
    elif dl_idx < n:
        exit_idx = dl_idx
        exit_price = float(closes[dl_idx])
        exit_reason = deadline_reason
    else:
        return None  # position still open: more bars needed

    lowest = min(entry_price, float(lows[entry_idx : exit_idx + 1].min()))
    highest = max(entry_price, float(highs[entry_idx : exit_idx + 1].max()))
    if is_long:
        mae = max(0.0, entry_price - lowest)
        mfe = max(0.0, highest - entry_price)
        move = exit_price - entry_price
    else:
        mae = max(0.0, highest - entry_price)
        mfe = max(0.0, entry_price - lowest)
        move = entry_price - exit_price

    exit_time = int(open_times[exit_idx]) + bar_seconds
    risk = abs(entry_price - signal.stop)
    cost = (fee_bps + slippage_bps) / 1e4 * (entry_price + exit_price)
    r_multiple = (move - cost) / risk if risk > 0 else float("nan")
    return BracketResult(
        filled=True,
        entry_time=entry_time,
        entry_price=entry_price,
        exit_time=exit_time,
        exit_price=exit_price,
        exit_reason=exit_reason,
        r_multiple=r_multiple,
        bars_held=exit_idx - entry_idx + 1,
        holding_minutes=(exit_time - entry_time) // 60,
        mae=mae,
        mfe=mfe,
    )


def simulate_bracket(
    open_times: NDArray[np.generic] | Sequence[int],
    opens: NDArray[np.float64] | Sequence[float],
    highs: NDArray[np.float64] | Sequence[float],
    lows: NDArray[np.float64] | Sequence[float],
    closes: NDArray[np.float64] | Sequence[float],
    *,
    side: Side,
    entry_type: EntryType,
    entry_ref: float,
    stop: float,
    target: float,
    signal_time: TimeLike,
    expires_at: TimeLike,
    max_hold_minutes: int,
    session_deadline: TimeLike | None = None,
    now: TimeLike | None = None,
    fee_bps: float = 0.0,
    slippage_bps: float = 0.0,
    bar_seconds: int = _BAR_SECONDS,
    limit_penetration: float = 0.0,
    target_penetration: float | None = None,
) -> BracketResult | None:
    """Simulate an entry plus bracket over the 1m bars after a signal.

    Parameters
    ----------
    open_times : array-like
        Bar open times, ascending: epoch seconds (``int64``) or ``datetime64``.
    opens, highs, lows, closes : array-like of float
        1m OHLC prices aligned with ``open_times``.
    side : {"long", "short"}
        Trade direction.
    entry_type : {"limit", "market", "stop"}
        ``"limit"`` fills on a cross of ``entry_ref`` before ``expires_at``;
        ``"stop"`` fills on a touch of ``entry_ref`` before ``expires_at``
        (breakout order; a gap fills at the worse open); ``"market"`` fills at
        the open of the first bar at or after the signal.
    entry_ref : float
        Limit / stop-order price (ignored for market entries).
    stop, target : float
        Stop and target prices.
    signal_time : int, datetime64 or datetime
        Only bars with ``open_time >= signal_time`` are considered.
    expires_at : int, datetime64 or datetime
        Limit order expiry; bars opening at or after it cannot fill.
    max_hold_minutes : int
        Maximum holding time counted from the entry bar open.
    session_deadline : int, datetime64 or datetime, optional
        Hard exit time (e.g. end of session); used if earlier than the hold limit.
    now : int, datetime64 or datetime, optional
        Evidence horizon (default: close of the last available bar); lets an
        expired limit order resolve as ``no_fill`` even with missing bars.
    fee_bps, slippage_bps : float, default 0.0
        Flat per-leg costs in bps of the leg price, subtracted from
        ``r_multiple`` (see module docstring).
    bar_seconds : int, default 60
        Length of one bar in seconds (60 for 1m bars).
    limit_penetration : float, default 0.0
        Minimum distance (price units, >= 0) by which price must go past a
        LIMIT entry level to fill it; ``0.0`` = strict cross (see the module
        docstring for the exact edge semantics).
    target_penetration : float, optional
        Same for the target exit (a maker limit); ``None`` = ``limit_penetration``.

    Returns
    -------
    BracketResult or None
        ``None`` means "not resolvable yet with the available bars" (retry once
        more data arrives); otherwise the terminal outcome.

    Raises
    ------
    ValueError
        If the bar arrays differ in length, are not one-dimensional,
        ``side`` / ``entry_type`` are invalid, ``bar_seconds`` is not positive
        or a penetration is negative / not finite.
    """
    _check_bar_seconds(bar_seconds)
    pen_entry, pen_target = _penetrations(limit_penetration, target_penetration)
    ot, o, h, lo, c = _prepare(open_times, opens, highs, lows, closes)
    signal = BracketSignal(
        side=side, entry_type=entry_type, entry_ref=entry_ref, stop=stop, target=target,
        signal_time=signal_time, expires_at=expires_at, max_hold_minutes=max_hold_minutes,
        session_deadline=session_deadline,
    )
    start = int(np.searchsorted(ot, _epoch(signal_time), side="left"))
    return _simulate_one(
        ot, o, h, lo, c, start=start, signal=signal,
        now=None if now is None else _epoch(now), fee_bps=fee_bps,
        slippage_bps=slippage_bps, bar_seconds=bar_seconds,
        limit_penetration=pen_entry, target_penetration=pen_target,
    )


def _check_managed(trail_r: float | None, trail_activate_r: float, breakeven_r: float | None,
                   max_hold_minutes: float, update_seconds: int) -> None:
    if trail_r is not None and not (math.isfinite(trail_r) and trail_r > 0):
        raise ValueError(f"trail_r must be a finite number > 0, got {trail_r!r}")
    if not (math.isfinite(trail_activate_r) and trail_activate_r >= 0):
        raise ValueError(f"trail_activate_r must be a finite number >= 0, got {trail_activate_r!r}")
    if breakeven_r is not None and not (math.isfinite(breakeven_r) and breakeven_r > 0):
        raise ValueError(f"breakeven_r must be a finite number > 0, got {breakeven_r!r}")
    if not (math.isfinite(max_hold_minutes) and max_hold_minutes >= 0):
        raise ValueError(f"max_hold_minutes must be a finite number >= 0, got {max_hold_minutes!r}")
    _check_bar_seconds(update_seconds)


def _managed_levels(
    open_times: NDArray[np.int64],
    seg_high: NDArray[np.float64],
    seg_low: NDArray[np.float64],
    *,
    is_long: bool,
    entry_price: float,
    stop: float,
    risk: float,
    trail_r: float | None,
    trail_activate_r: float,
    breakeven_r: float | None,
    update_seconds: int,
) -> NDArray[np.float64]:
    """Stop level that applies to each bar of the segment (entry bar first).

    The level of bar ``j`` only uses bars of EARLIER refresh periods
    (``open_time // update_seconds``): with ``update_seconds`` = the strategy tf,
    the level refreshes at each close of a tf bar; with the bar length, after every
    bar. The entry bar and the rest of its period keep the initial stop. Never
    loosens: long = running max, short = running min.
    """
    m = len(seg_high)
    level = np.full(m, stop, dtype=np.float64)
    if m == 0 or not risk > 0 or (trail_r is None and breakeven_r is None):
        return level
    buckets = open_times // update_seconds
    known = np.searchsorted(buckets, buckets, side="left") - 1  # last bar of an earlier period
    has = known >= 0
    kidx = np.maximum(known, 0)
    if is_long:
        best = np.maximum.accumulate(seg_high)[kidx]
        mfe = best - entry_price
    else:
        best = np.minimum.accumulate(seg_low)[kidx]
        mfe = entry_price - best
    tighten = np.maximum if is_long else np.minimum
    if trail_r is not None:
        active = has & (mfe >= trail_activate_r * risk)
        cand = best - trail_r * risk if is_long else best + trail_r * risk
        level = np.where(active, tighten(level, cand), level)
    if breakeven_r is not None:
        active = has & (mfe >= breakeven_r * risk)
        level = np.where(active, tighten(level, entry_price), level)
    acc = np.maximum.accumulate if is_long else np.minimum.accumulate
    return np.asarray(acc(level), dtype=np.float64)


def simulate_managed(
    open_times: NDArray[np.generic] | Sequence[int],
    opens: NDArray[np.float64] | Sequence[float],
    highs: NDArray[np.float64] | Sequence[float],
    lows: NDArray[np.float64] | Sequence[float],
    closes: NDArray[np.float64] | Sequence[float],
    *,
    side: Side,
    entry_type: EntryType,
    entry_ref: float,
    stop: float,
    target: float | None,
    signal_time: TimeLike,
    expires_at: TimeLike,
    max_hold_minutes: float,
    session_deadline: TimeLike | None = None,
    now: TimeLike | None = None,
    fee_bps: float = 0.0,
    slippage_bps: float = 0.0,
    bar_seconds: int = _BAR_SECONDS,
    limit_penetration: float = 0.0,
    target_penetration: float | None = None,
    trail_r: float | None = None,
    trail_activate_r: float = 0.0,
    breakeven_r: float | None = None,
    exit_times: NDArray[np.generic] | Sequence[int] = (),
    update_seconds: int | None = None,
    book_times: NDArray[np.generic] | Sequence[int] = (),
) -> BracketResult | None:
    """Like :func:`simulate_bracket`, with a managed stop, optional target and extra exits.

    Entry, initial stop, target, ties (the stop wins), time / session exit, costs
    and MAE / MFE follow :func:`simulate_bracket` exactly (same helpers). On top:

    - **Trailing / breakeven.** ``R = |entry fill - stop|``. The stop of bar ``k``
      is ``max(stop, best_high - trail_r * R, entry fill)`` for a long (``min`` and
      ``best_low + trail_r * R`` for a short), where the trailing term applies once
      the favourable excursion reaches ``trail_activate_r`` R and the entry term once
      it reaches ``breakeven_r`` R. ``best`` and the excursion come only from bars
      of refresh periods (``open_time // update_seconds``) that closed before bar
      ``k`` (no look-ahead; the entry bar and the rest of its period keep the
      initial stop). The stop never loosens.
    - **Raised stop fills.** A raised stop (reason ``"trail"``) triggers on touch
      like the stop and fills at the level, or at the bar open if the bar opens
      beyond it (a gap through a stop order fills at the worse open). The INITIAL
      stop keeps the :func:`simulate_bracket` rule (fills at the stop price).
    - **Target** ``None`` = no target (exit by stop / trail / time / extra exit).
    - **Extra exits** (``exit_times``, ascending epoch seconds): the first one
      strictly after the entry bar open closes the trade at market at the open of
      the first bar at or after it (reason ``"opposite"``), unless a stop / target
      / time exit happened before that bar.
    - **Classic exits** (``book_times``, ascending epoch seconds: the decision times of
      the strategy's own exit condition): same rule as ``exit_times``, reason
      ``"book"``. With both, the one whose fill bar comes first wins; if both fill on
      the same bar (same price) the reason is ``"book"``.

    Parameters
    ----------
    open_times, opens, highs, lows, closes, side, entry_type, entry_ref, stop
        See :func:`simulate_bracket`.
    target : float or None
        Target price, or ``None`` for no target.
    signal_time, expires_at, session_deadline, now, fee_bps, slippage_bps
        See :func:`simulate_bracket`.
    max_hold_minutes : float
        Maximum holding time from the entry bar open (may be fractional; rounded
        to whole seconds).
    bar_seconds, limit_penetration, target_penetration
        See :func:`simulate_bracket`.
    trail_r : float, optional
        Trailing distance in R (> 0); ``None`` = no trailing.
    trail_activate_r : float, default 0.0
        Favourable excursion (R) before the trailing starts.
    breakeven_r : float, optional
        Favourable excursion (R) that lifts the stop to the entry fill.
    exit_times : array-like of int, default ()
        Ascending epoch seconds of extra market exits.
    update_seconds : int, optional
        Refresh period of the trailing / breakeven levels; ``None`` = ``bar_seconds``
        (after every bar).
    book_times : array-like of int, default ()
        Ascending epoch seconds of the strategy's classic exits (reason ``"book"``).

    Returns
    -------
    BracketResult or None
        ``None`` = not resolvable yet with the available bars.

    Raises
    ------
    ValueError
        As :func:`simulate_bracket`, plus invalid management arguments or
        ``exit_times`` / ``book_times`` not ascending.
    """
    _check_bar_seconds(bar_seconds)
    pen_entry, pen_target = _penetrations(limit_penetration, target_penetration)
    upd = bar_seconds if update_seconds is None else update_seconds
    _check_managed(trail_r, trail_activate_r, breakeven_r, float(max_hold_minutes), upd)
    if side not in ("long", "short"):
        raise ValueError(f"side must be 'long' or 'short', got {side!r}")
    if entry_type not in ("limit", "market", "stop"):
        raise ValueError(f"entry_type must be 'limit', 'market' or 'stop', got {entry_type!r}")
    ot, o, h, lo, c = _prepare(open_times, opens, highs, lows, closes)
    xs = _sorted_times(exit_times, "exit_times")
    bs = _sorted_times(book_times, "book_times")
    signal = BracketSignal(
        side=side, entry_type=entry_type, entry_ref=entry_ref, stop=stop,
        target=target if target is not None else entry_ref, signal_time=signal_time,
        expires_at=expires_at, max_hold_minutes=0, session_deadline=session_deadline,
    )
    is_long = side == "long"
    n = len(ot)
    expires = _epoch(expires_at)
    sig_time = _epoch(signal_time)
    start = int(np.searchsorted(ot, sig_time, side="left"))
    now_s = None if now is None else _epoch(now)
    if start < n:
        last_seen = int(ot[n - 1]) + bar_seconds
    else:
        last_seen = now_s if now_s is not None else sig_time
    horizon = now_s if now_s is not None else last_seen

    # -- Entry (identical to simulate_bracket) -------------------------------
    fill = _entry_fill(ot, o, h, lo, start=start, signal=signal, limit_penetration=pen_entry)
    if fill is None:
        if entry_type != "market" and horizon >= expires:
            return _no_fill(expires)
        return None
    entry_idx, entry_price = fill
    entry_time = int(ot[entry_idx])

    # -- Deadline (identical to simulate_bracket, fractional minutes allowed) --
    deadline = entry_time + int(round(float(max_hold_minutes) * 60))
    deadline_reason: ExitReason = "time"
    if session_deadline is not None:
        session_s = _epoch(session_deadline)
        if session_s < deadline:
            deadline = session_s
            deadline_reason = "session"
    dl_idx = max(entry_idx, int(np.searchsorted(ot, deadline - bar_seconds, side="left")))

    # -- Extra exits: first time strictly after the entry bar open --------------
    # opposite signal and classic exit; the earlier fill bar wins, a tie is "book"
    ox: int | None = None
    extra_reason: ExitReason = "opposite"
    extras: tuple[tuple[NDArray[np.int64], ExitReason], ...] = ((bs, "book"), (xs, "opposite"))
    for times, why in extras:
        k = int(np.searchsorted(times, entry_time, side="right"))
        if k < times.size:
            idx = int(np.searchsorted(ot, int(times[k]), side="left"))
            if ox is None or idx < ox:
                ox, extra_reason = idx, why

    stop_end = min(n, dl_idx + 1)
    if ox is not None:
        stop_end = min(stop_end, ox)
    seg_high = h[entry_idx:stop_end]
    seg_low = lo[entry_idx:stop_end]
    risk = abs(entry_price - stop)
    level = _managed_levels(
        ot[entry_idx:stop_end], seg_high, seg_low, is_long=is_long, entry_price=entry_price,
        stop=stop, risk=risk, trail_r=trail_r, trail_activate_r=trail_activate_r,
        breakeven_r=breakeven_r, update_seconds=upd)
    if is_long:
        stop_hit = seg_low <= level
        target_hit = (_past_above(seg_high, target, pen_target) if target is not None
                      else np.zeros(len(seg_high), dtype=bool))
    else:
        stop_hit = seg_high >= level
        target_hit = (_past_below(seg_low, target, pen_target) if target is not None
                      else np.zeros(len(seg_low), dtype=bool))
    events = stop_hit | target_hit

    exit_reason: ExitReason
    if events.any():
        j = int(events.argmax())
        exit_idx = entry_idx + j
        last_bar = exit_idx
        exit_time = int(ot[exit_idx]) + bar_seconds
        bars_held = exit_idx - entry_idx + 1
        if stop_hit[j]:  # same-bar tie: the stop wins
            lvl = float(level[j])
            if (lvl > stop) if is_long else (lvl < stop):
                bar_open = float(o[exit_idx])
                exit_price = min(lvl, bar_open) if is_long else max(lvl, bar_open)
                exit_reason = "trail"
            else:
                exit_price = stop
                exit_reason = "stop"
        else:
            assert target is not None
            exit_price = target
            exit_reason = "target"
    elif ox is not None and ox <= dl_idx:
        if ox >= n:
            return None  # the extra exit has no bar yet: more bars needed
        exit_price = float(o[ox])
        exit_reason = extra_reason
        exit_time = int(ot[ox])
        last_bar = ox - 1
        bars_held = ox - entry_idx
    elif dl_idx < n:
        exit_idx = dl_idx
        last_bar = dl_idx
        exit_price = float(c[dl_idx])
        exit_reason = deadline_reason
        exit_time = int(ot[dl_idx]) + bar_seconds
        bars_held = dl_idx - entry_idx + 1
    else:
        return None  # position still open: more bars needed

    lowest = min(entry_price, exit_price, float(lo[entry_idx : last_bar + 1].min()))
    highest = max(entry_price, exit_price, float(h[entry_idx : last_bar + 1].max()))
    if is_long:
        mae = max(0.0, entry_price - lowest)
        mfe = max(0.0, highest - entry_price)
        move = exit_price - entry_price
    else:
        mae = max(0.0, highest - entry_price)
        mfe = max(0.0, entry_price - lowest)
        move = entry_price - exit_price
    cost = (fee_bps + slippage_bps) / 1e4 * (entry_price + exit_price)
    r_multiple = (move - cost) / risk if risk > 0 else float("nan")
    return BracketResult(
        filled=True, entry_time=entry_time, entry_price=entry_price, exit_time=exit_time,
        exit_price=exit_price, exit_reason=exit_reason, r_multiple=r_multiple,
        bars_held=bars_held, holding_minutes=(exit_time - entry_time) // 60, mae=mae, mfe=mfe,
    )


def simulate_brackets(
    signals: Sequence[BracketSignal],
    open_times: NDArray[np.generic] | Sequence[int],
    opens: NDArray[np.float64] | Sequence[float],
    highs: NDArray[np.float64] | Sequence[float],
    lows: NDArray[np.float64] | Sequence[float],
    closes: NDArray[np.float64] | Sequence[float],
    *,
    now: TimeLike | None = None,
    fee_bps: float = 0.0,
    slippage_bps: float = 0.0,
    bar_seconds: int = _BAR_SECONDS,
    limit_penetration: float = 0.0,
    target_penetration: float | None = None,
) -> list[BracketResult | None]:
    """Resolve many signals against the same 1m frame.

    The bar arrays are converted once, the start index of every signal is found
    with a single vectorised ``searchsorted`` and each signal only scans the
    bars up to its own deadline, so the cost per signal is ``O(max_hold)``
    instead of ``O(len(bars))``.

    Parameters
    ----------
    signals : sequence of BracketSignal
        Signals to resolve, in any order.
    open_times, opens, highs, lows, closes : array-like
        1m bars, see :func:`simulate_bracket`.
    now : int, datetime64 or datetime, optional
        Shared evidence horizon, see :func:`simulate_bracket`.
    fee_bps, slippage_bps : float, default 0.0
        Flat per-leg costs in bps, see :func:`simulate_bracket`.
    bar_seconds : int, default 60
        Length of one bar in seconds, see :func:`simulate_bracket`.
    limit_penetration, target_penetration : float
        Minimum penetration of limit entries / targets (price units, shared by
        every signal), see :func:`simulate_bracket`.

    Returns
    -------
    list of BracketResult or None
        One entry per signal, in input order; ``None`` = not resolvable yet.
        Identical to calling :func:`simulate_bracket` once per signal.
    """
    _check_bar_seconds(bar_seconds)
    pen_entry, pen_target = _penetrations(limit_penetration, target_penetration)
    ot, o, h, lo, c = _prepare(open_times, opens, highs, lows, closes)
    if not signals:
        return []
    signal_times = np.fromiter((_epoch(s.signal_time) for s in signals), dtype=np.int64)
    starts = np.searchsorted(ot, signal_times, side="left")
    now_s = None if now is None else _epoch(now)
    return [
        _simulate_one(
            ot, o, h, lo, c, start=int(start), signal=signal, now=now_s,
            fee_bps=fee_bps, slippage_bps=slippage_bps, bar_seconds=bar_seconds,
            limit_penetration=pen_entry, target_penetration=pen_target,
        )
        for signal, start in zip(signals, starts, strict=True)
    ]


def _penetrations(limit_penetration: float, target_penetration: float | None) -> tuple[float, float]:
    pen_entry = _check_penetration(limit_penetration, "limit_penetration")
    if target_penetration is None:
        return pen_entry, pen_entry
    return pen_entry, _check_penetration(target_penetration, "target_penetration")


def _check_bar_seconds(bar_seconds: int) -> None:
    if not isinstance(bar_seconds, int) or isinstance(bar_seconds, bool) or bar_seconds < 1:
        raise ValueError(f"bar_seconds must be a positive integer, got {bar_seconds!r}")


def _prepare(
    open_times: NDArray[np.generic] | Sequence[int],
    opens: NDArray[np.float64] | Sequence[float],
    highs: NDArray[np.float64] | Sequence[float],
    lows: NDArray[np.float64] | Sequence[float],
    closes: NDArray[np.float64] | Sequence[float],
) -> tuple[
    NDArray[np.int64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]:
    """Normalise and validate the bar arrays."""
    ot = _epoch_array(open_times)
    o, h, lo, c = (_float_array(x) for x in (opens, highs, lows, closes))
    if ot.ndim != 1 or any(a.shape != ot.shape for a in (o, h, lo, c)):
        raise ValueError("open_times/opens/highs/lows/closes must be 1-D and equally long")
    return ot, o, h, lo, c
