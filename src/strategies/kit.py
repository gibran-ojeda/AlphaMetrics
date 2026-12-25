"""Toolkit for strategy authors: short, homogeneous strategy modules.

- Bars: :func:`closed_mask`, :func:`last_closed_pos`.
- Classic exit (``Strategy.book_exit``): :func:`book_sides`.
- Guarded indicators (NaN instead of raising on short / flat frames):
  :func:`safe_ema`, :func:`safe_atr`, :func:`safe_adx`, :func:`safe_rsi`,
  :func:`safe_er`.
- History to load (``Strategy.history_bars``): :func:`ema_bars`, :func:`cross_bars`,
  :func:`wilder_bars`, :func:`cooldown_history` and :func:`session_history`.
- Sessions: :func:`anchor_param` + :func:`session_anchor_for` (UTC day for
  crypto, London for metals, New York for equities; resets after data gaps;
  ``drop_partial`` for previous-session levels), :func:`first_session_partial`,
  :func:`sessions` (:class:`SessionFrame`: session id, offset, theoretical
  opening / end, validity, chunks per session) and :func:`session_bars`
  (theoretical length of a session, in bars of the timeframe).
- Higher timeframe: :func:`htf_frame` + :func:`to_ltf` (built from
  ``ctx.base_1m`` when available, causal alignment).
- Auxiliary series (funding, open interest, ratios): :func:`ctx_aux` +
  :func:`align_aux` (``ctx.aux``; causal backward alignment, known at the bar CLOSE).
- Overlays from Series: :func:`line`, :func:`band`, :func:`histogram`,
  :func:`hline`, :func:`markers`, :func:`segments`, :func:`zones`,
  :func:`steps_to_segments`, :func:`signal_markers`.
- Panel / checklist: :func:`item`, :func:`check`, :func:`tone_of`.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import time
from typing import Literal, TypeAlias

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from intraday import align_htf, resample_ohlcv
from sessions import day_anchor, get_session, session_anchor, week_anchor
from strategies.params import ParamSpec
from strategies.serialize import FloatArray, epoch_seconds
from strategies.types import (
    PRICE_PANE,
    Band,
    CheckItem,
    Fmt,
    Histogram,
    HLine,
    Line,
    LineStyle,
    Marker,
    Markers,
    PanelItem,
    Role,
    Segment,
    Segments,
    Side,
    Signal,
    StrategyContext,
    Tone,
    Zone,
    Zones,
)
from trend import ema as _ema
from trend import rsi as _rsi
from volatility import adx as _adx
from volatility import atr as _atr
from volatility import efficiency_ratio as _er
from volume import rvol as _rvol
from volume.relative import RvolResult

SeriesLike: TypeAlias = "pd.Series | NDArray[np.float64]"
MaskLike: TypeAlias = "pd.Series | NDArray[np.bool_] | NDArray[np.float64]"
IntArr: TypeAlias = NDArray[np.int64]
BoolArr: TypeAlias = NDArray[np.bool_]
AnchorMode = Literal["auto", "utc_day", "london", "new_york", "week"]

ANCHOR_CHOICES: tuple[str, ...] = ("auto", "utc_day", "london", "new_york", "week")
ANCHOR_LABELS: tuple[str, ...] = (
    "Automático (según activo)", "Día UTC", "Sesión de Londres", "Sesión de Nueva York",
    "Semana UTC",
)
ANCHOR_NAMES: dict[str, str] = dict(zip(ANCHOR_CHOICES, ANCHOR_LABELS, strict=True))


# --------------------------------------------------------------------------- bars
def closed_mask(df: pd.DataFrame) -> NDArray[np.bool_]:
    """``True`` on closed bars (the only ones a signal may be decided on)."""
    return np.asarray(df["complete"].to_numpy(dtype=bool), dtype=bool)


def last_closed_pos(df: pd.DataFrame) -> int | None:
    """Integer position of the last closed bar (``None`` if there is none)."""
    closed = np.flatnonzero(closed_mask(df))
    return int(closed[-1]) if closed.size else None


def book_sides(df: pd.DataFrame, long_exit: pd.Series,
               short_exit: pd.Series) -> dict[Side, pd.Series]:
    """Result of ``Strategy.book_exit``: per-side bool Series on ``df.index`` (NaN -> False)."""
    def clean(mask: pd.Series) -> pd.Series:
        out = mask.reindex(df.index).astype("boolean").fillna(False).astype(bool)
        return pd.Series(out.to_numpy(dtype=bool), index=df.index, dtype=bool)

    return {"long": clean(long_exit), "short": clean(short_exit)}


def times_of(df: pd.DataFrame) -> NDArray[np.int64]:
    """Open times in epoch seconds (the result's ``t``)."""
    return epoch_seconds(df.index)


# --------------------------------------------------------------------------- indicators
def _nan_like(index: pd.Index) -> pd.Series:
    return pd.Series(np.nan, index=index, dtype=np.float64)


def safe_ema(close: pd.Series, period: int) -> pd.Series:
    """EMA (SMA seed) or all-NaN when there are fewer than ``period`` bars."""
    return _ema(close, period) if len(close) >= period else _nan_like(close.index)


def safe_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Wilder ATR or all-NaN when there are not more than ``period`` bars."""
    if len(df) <= period:
        return _nan_like(df.index)
    return _atr(df["high"], df["low"], df["close"], period)


def safe_adx(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """ADX line or all-NaN when there are not more than ``period`` bars."""
    if len(df) <= period:
        return _nan_like(df.index)
    with np.errstate(invalid="ignore", divide="ignore"):
        return _adx(df["high"], df["low"], df["close"], period).adx


def safe_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Wilder RSI or all-NaN when there are not more than ``period`` bars."""
    if len(close) <= period:
        return _nan_like(close.index)
    with np.errstate(invalid="ignore", divide="ignore"):
        return _rsi(close, period)


def safe_er(close: pd.Series, period: int = 10) -> pd.Series:
    """Kaufman efficiency ratio (NaN on flat paths and short frames)."""
    if len(close) <= period:
        return _nan_like(close.index)
    return _er(close, period)


#: Periods an EMA needs to settle. Its seed (the SMA of the first ``n`` bars) still weighs
#: ``(1 - 2/(n+1))^m ≈ e^(-2m/n)`` after ``m`` more bars: 13 % with 2 periods loaded in total,
#: 1.8 % with 3, 0.25 % with 4. With 3 the error is a small fraction of an ATR, and the ×2 that
#: the live app and the lab load (``base.HISTORY_MARGIN``) leaves it at e^-10. A fourth period
#: would cost 33 % more 1m rows to correct what that margin already corrects.
EMA_SETTLE = 3
#: Same for the Wilder averages (ATR, ADX, RSI), which forget ``(1 - 1/n)`` per bar: 10 periods
#: leave less than 0.05 %.
WILDER_SETTLE = 10
#: Periods for averages compared WITH EACH OTHER (crosses, ribbons, MACD against its signal).
#: The comparison is decided where the two lines meet, so the 1.8 % left by ``EMA_SETTLE`` is
#: enough to move the cross to another bar (EMA 50/120 with 3 periods: 9 of 28 signals lost).
#: Six leave e^-10, the same as the ×2 margin over ``EMA_SETTLE``.
CROSS_SETTLE = 6
#: Links of a cooldown chain to load, see :func:`cooldown_history`. Enough for cooldowns of up to
#: about 100 bars; a longer one, with many raw signals, may need the ×2 that is loaded.
COOLDOWN_LINKS = 8


def ema_bars(period: int, mult: int = 1) -> int:
    """Bars of the strategy's timeframe for a settled EMA(``period``) (``Strategy.history_bars``).

    ``mult`` > 1: the EMA is computed on ``tf × mult`` candles (:func:`htf_frame`); two more of
    them are added, the partial one at the start of the data and the one still open at the end.
    """
    bars = EMA_SETTLE * period
    return bars if mult == 1 else (bars + 2) * mult


def cross_bars(slow: int) -> int:
    """Bars for averages that are compared with each other; ``slow`` is the longest one."""
    return CROSS_SETTLE * slow


def cooldown_history(cooldown: int) -> int:
    """Bars for a cooldown (``cooldown`` bars without signals after each signal).

    The cooldown is a chain: each accepted signal hides the next ones, so which ones are
    accepted depends on where the chain began. Two chains with different beginnings end up
    the same after a few links; :data:`COOLDOWN_LINKS` of them are loaded.
    """
    return COOLDOWN_LINKS * (cooldown + 1)


def wilder_bars(period: int, mult: int = 1) -> int:
    """Like :func:`ema_bars` for a Wilder average (ATR, ADX, RSI, Supertrend's ATR)."""
    bars = WILDER_SETTLE * period
    return bars if mult == 1 else (bars + 2) * mult


def rvol_auto(
    volume: pd.Series, lookback: int = 20, *, min_days: int = 3, period: int = 20,
) -> RvolResult:
    """RVOL by time of day when there are ``min_days`` previous days of the slot,
    else against the ``period`` previous bars; ``.fallback`` marks the latter.

    All-NaN (and no fallback) on a frame without volume.
    """
    if not bool(np.nansum(volume.to_numpy(dtype=np.float64)) > 0):
        nan = _nan_like(volume.index)
        return RvolResult(rvol=nan, fallback=pd.Series(False, index=volume.index, dtype=bool))
    return _rvol(volume, lookback=lookback, by="time_of_day", min_periods=min_days,
                 fallback="simple", fallback_period=period)


def div(num: float, den: float) -> float:
    """``num / den`` as float, NaN when ``den`` is 0 or either side is not finite.

    Use it for scalar readings in the panel: a flat market makes ATR, sigma or
    volume exactly 0 and plain ``/`` would raise ``ZeroDivisionError``.
    """
    if not (np.isfinite(num) and np.isfinite(den)) or den == 0:
        return float("nan")
    return float(num) / float(den)


def at(series: SeriesLike, pos: int) -> float:
    """Float value of a Series / array at an integer position (NaN-safe)."""
    arr = series.to_numpy(dtype=np.float64) if isinstance(series, pd.Series) else series
    return float(arr[pos]) if 0 <= pos < len(arr) else float("nan")


# --------------------------------------------------------------------------- sessions
_ANCHOR_DESCRIPTION = ("Dónde reinician VWAP / niveles de sesión. Automático: día UTC en "
                       "cripto, apertura de Londres en metales, Nueva York en acciones.")


def anchor_param(
    default: str = "auto", *, advanced: bool = False,
    modes: Sequence[str] | None = None, description: str | None = None,
) -> ParamSpec:
    """Ready-made ``anchor`` choice parameter shared by session-based strategies.

    ``modes`` restricts the choices (a subset of :data:`ANCHOR_CHOICES`, in that
    order of the caller); ``description`` replaces the default help text.
    """
    choices = tuple(modes) if modes is not None else ANCHOR_CHOICES
    unknown = [m for m in choices if m not in ANCHOR_NAMES]
    if unknown or default not in choices:
        raise ValueError(f"invalid anchor modes {unknown or choices} / default {default!r}")
    return ParamSpec(
        name="anchor", label="Ancla de sesión", kind="choice", default=default,
        choices=choices, choice_labels=tuple(ANCHOR_NAMES[m] for m in choices),
        group="Sesión", advanced=advanced,
        description=description if description is not None else _ANCHOR_DESCRIPTION,
    )


def session_bars(tf_minutes: int, sessions: float = 1.0, *, mode: str = "auto") -> int:
    """Bars of ``tf_minutes`` spanned by ``sessions`` whole sessions.

    Every anchor mode except ``"week"`` is daily (24 h of bars per session,
    also London / New York: the session runs until the next opening); a week
    is 7 days. This is the theoretical length, without weekends: for
    ``Strategy.history_bars`` use :func:`session_history`.
    """
    days = 7.0 if mode == "week" else 1.0
    return int(math.ceil(sessions * days * 1440.0 / max(1, tf_minutes)))


def session_history(tf_minutes: int, sessions: int = 1, *, mode: str = "auto") -> int:
    """Bars to load to reach the opening of the session ``sessions - 1`` before the current one.

    London and New York do not open on Saturday or Sunday, so in a market with weekend
    bars (tokenised gold) Friday's session lasts three days: every block of up to five
    sessions may include one weekend, two more days. ``"auto"`` counts them too, because
    ``history_bars`` does not know the asset class (crypto, with its UTC day, loads some
    bars it does not need).
    """
    weekends = 0 if mode in ("utc_day", "week") else 2 * math.ceil(sessions / 5)
    return session_bars(tf_minutes, sessions, mode=mode) + session_bars(
        tf_minutes, weekends, mode="utc_day")


REF_MIN_COVERAGE = 0.5
"""Fraction of a theoretical session a reference session must cover (data gaps)."""


def reference_min_bars(tf_minutes: int, mode: str = "auto") -> int:
    """``min_bars`` for the previous-session indicators: half a session of bars.

    A reference session cut short by a data gap (so that it covers less than
    :data:`REF_MIN_COVERAGE` of a session) gives no levels to the next one.
    """
    return max(1, session_bars(tf_minutes, REF_MIN_COVERAGE, mode=mode))


def resolve_anchor_mode(mode: str, ctx: StrategyContext) -> str:
    """Concrete anchor for ``"auto"`` according to ``ctx.asset_class``."""
    if mode != "auto":
        return mode
    return {"commodity": "london", "equity": "new_york"}.get(ctx.asset_class, "utc_day")


def session_anchor_for(
    index: pd.DatetimeIndex,
    ctx: StrategyContext,
    mode: str = "auto",
    *,
    gap_minutes: int | None = None,
    drop_partial: bool = False,
) -> pd.Series:
    """Session anchor (``True`` on the first bar of each session) for ``ctx``.

    Parameters
    ----------
    index : DatetimeIndex
        Bar open times.
    ctx : StrategyContext
        ``asset_class`` resolves ``"auto"`` (crypto -> UTC day, commodity ->
        London open, equity -> New York open).
    mode : {"auto", "utc_day", "london", "new_york", "week"}
    gap_minutes : int, optional
        A bar opening more than this after the previous one also starts a new
        session (weekend reopen of metals, data holes). Default
        ``max(60, 3 * tf_minutes)``.
    drop_partial : bool, default False
        When the data starts in the middle of a session (see
        :func:`first_session_partial`), do not anchor the first bar: that
        partial session becomes the leading segment, which the "previous
        session" indicators (``prev_session_levels``, ``pivot_points``,
        ``prev_session_profile``) never use as a reference. Use ``True`` for
        any level derived from a previous session; keep ``False`` for running
        session values (VWAP from the first bar available).

    Returns
    -------
    pd.Series
        Boolean anchor on ``index``.
    """
    anchor = _raw_session_anchor(index, ctx, mode, gap_minutes)
    if drop_partial and len(anchor) and first_session_partial(index, ctx, mode,
                                                              gap_minutes=gap_minutes):
        anchor = anchor.copy()
        anchor.iloc[0] = False
    return anchor


def first_session_partial(
    index: pd.DatetimeIndex, ctx: StrategyContext, mode: str = "auto", *,
    gap_minutes: int | None = None,
) -> bool:
    """``True`` when the first bar of ``index`` opens in the MIDDLE of a session.

    The calendar anchors mark the first bar present of each period, so the
    first bar of any window is always "an anchor". It is a real session
    start only if it is still an anchor once a virtual bar one ``tf`` earlier
    is prepended (e.g. a 00:00 UTC bar for ``utc_day``; a 10:00 bar is not).
    """
    if len(index) == 0:
        return False
    before = index[:1] - pd.Timedelta(minutes=ctx.tf_minutes)
    ext = _raw_session_anchor(before.append(index[:1]), ctx, mode, gap_minutes)
    first = _raw_session_anchor(index[:1], ctx, mode, gap_minutes)
    return bool(first.iat[0]) and not bool(ext.iat[1])


def _raw_session_anchor(
    index: pd.DatetimeIndex, ctx: StrategyContext, mode: str, gap_minutes: int | None,
) -> pd.Series:
    if len(index) == 0:
        return pd.Series(np.zeros(0, dtype=bool), index=index, dtype=bool)
    concrete = resolve_anchor_mode(mode, ctx)
    if concrete == "utc_day":
        anchor = day_anchor(index)
    elif concrete == "week":
        anchor = week_anchor(index)
    elif concrete in ("london", "new_york"):
        anchor = session_anchor(index, concrete)
    else:
        raise ValueError(f"ancla de sesión desconocida {mode!r}")
    limit = (gap_minutes if gap_minutes is not None else max(60, 3 * ctx.tf_minutes)) * 60
    secs = epoch_seconds(index)
    gap = np.zeros(len(secs), dtype=bool)
    gap[1:] = np.diff(secs) > limit
    out = anchor.to_numpy(dtype=bool) | gap
    return pd.Series(out, index=index, dtype=bool)


def session_bounds(times: pd.DatetimeIndex, mode: str) -> tuple[IntArr, IntArr]:
    """Theoretical opening and end (epoch s) of the session that contains each time.

    ``utc_day``: 00:00 UTC to 00:00 of the next day; ``week``: Monday 00:00
    UTC + 7 days; ``london`` / ``new_york``: the session window of
    :mod:`sessions` (local opening and closing time, DST aware)
    on the local day of each time. ``mode`` must be concrete (not ``auto``).
    """
    if mode == "utc_day":
        o = times.floor("D")
        return epoch_seconds(o), epoch_seconds(o + pd.Timedelta(days=1))
    if mode == "week":
        day = times.floor("D")
        o = day - pd.to_timedelta(day.day_of_week, unit="D")
        return epoch_seconds(o), epoch_seconds(o + pd.Timedelta(days=7))
    spec = get_session(mode)
    local_day = times.tz_convert(spec.tz).tz_localize(None).normalize()

    def utc(t: time) -> IntArr:
        local = (local_day + pd.Timedelta(hours=t.hour, minutes=t.minute)).tz_localize(spec.tz)
        return epoch_seconds(local.tz_convert("UTC"))

    return utc(spec.start), utc(spec.end)


@dataclass(frozen=True, eq=False)
class SessionFrame:
    """Per-bar session structure of a frame (causal: depends only on the clock).

    Attributes
    ----------
    mode : str
        Concrete anchor mode (``auto`` already resolved).
    anchor : pd.Series
        Bool, ``True`` on the first bar of each session (the first bar is not
        an anchor when the data starts mid-session and ``drop_partial``).
    gid : ndarray of int
        Session number per bar: 0 before the first anchor, then 1, 2...
    starts : ndarray of int
        Position of the anchor of session ``g`` at index ``g - 1``.
    offset : ndarray of int
        Bars since the session anchor (0 on the anchor and on ``gid == 0``).
    open_time, end_time : ndarray of int
        Theoretical opening / end (epoch s) of the bar's session; -1 if
        ``gid == 0``.
    valid : ndarray of bool
        The bar's session started at its theoretical opening (within one
        bar): the data cover it from the start. Sessions started by a data
        gap or by the first bar of a window opened mid-session are not valid.
    first_partial : bool
        The data start in the middle of a session.
    """

    mode: str
    anchor: pd.Series
    gid: IntArr
    starts: IntArr
    offset: IntArr
    open_time: IntArr
    end_time: IntArr
    valid: BoolArr
    first_partial: bool

    @property
    def n_sessions(self) -> int:
        """Number of anchored sessions."""
        return int(self.starts.size)

    def prev_valid(self) -> BoolArr:
        """Per bar: the PREVIOUS session (``gid - 1 >= 1``) is valid too."""
        n = len(self.gid)
        if self.starts.size == 0:
            return np.zeros(n, dtype=bool)
        ok_by_g = np.concatenate(([False], self.valid[self.starts]))
        prev = np.where(self.gid >= 2, ok_by_g[np.maximum(self.gid - 1, 0)], False)
        return np.asarray(prev, dtype=bool)

    def first_per_session(self, mask: BoolArr) -> BoolArr:
        """Only the first ``True`` of ``mask`` inside each session."""
        run = pd.Series(np.asarray(mask, dtype=np.int64)).groupby(self.gid).cumsum()
        return np.asarray(mask & (run.to_numpy() == 1), dtype=bool)

    def chunks(self, mask: BoolArr | None = None) -> list[tuple[int, NDArray[np.int64]]]:
        """``(gid, positions)`` of the bars of each session (inside ``mask``)."""
        pos = np.flatnonzero(mask if mask is not None else self.gid > 0).astype(np.int64)
        if pos.size == 0:
            return []
        brk = np.flatnonzero(np.diff(self.gid[pos]) != 0) + 1
        return [(int(self.gid[c[0]]), c) for c in np.split(pos, brk)]

    def span_end(self, last_pos: int, times: NDArray[np.int64], tf_seconds: int) -> int | None:
        """``t1`` of a drawing that covers a session up to ``last_pos``.

        ``None`` (open to the right edge) when ``last_pos`` is the last bar and
        its session has not reached its theoretical end; otherwise the open
        time of ``last_pos``.
        """
        n = len(times)
        if last_pos == n - 1 and int(times[-1]) + tf_seconds < int(self.end_time[last_pos]):
            return None
        return int(times[last_pos])


def sessions(
    index: pd.DatetimeIndex, ctx: StrategyContext, mode: str = "auto", *,
    gap_minutes: int | None = None, drop_partial: bool = True,
) -> SessionFrame:
    """Session structure of ``index`` (see :class:`SessionFrame`).

    The anchor is :func:`session_anchor_for` (with ``drop_partial`` on by
    default, so the first session of a window opened mid-session is the
    leading segment and never a reference).
    """
    concrete = resolve_anchor_mode(mode, ctx)
    n = len(index)
    anchor = session_anchor_for(index, ctx, concrete, gap_minutes=gap_minutes,
                                drop_partial=drop_partial)
    flags = anchor.to_numpy(dtype=bool)
    gid = np.cumsum(flags, dtype=np.int64)
    starts = np.flatnonzero(flags).astype(np.int64)
    pos = np.arange(n, dtype=np.int64)
    last_anchor = np.maximum.accumulate(np.where(flags, pos, -1)) if n else pos
    offset = np.where(gid > 0, pos - last_anchor, 0).astype(np.int64)
    partial = first_session_partial(index, ctx, concrete, gap_minutes=gap_minutes)
    if starts.size == 0:
        none = np.full(n, -1, dtype=np.int64)
        return SessionFrame(concrete, anchor, gid, starts, offset, none, none.copy(),
                            np.zeros(n, dtype=bool), partial)
    secs = epoch_seconds(index)
    o, e = session_bounds(index[starts], concrete)
    delta = secs[starts] - o
    ok = (delta >= 0) & (delta <= ctx.tf_seconds)
    idx = np.maximum(gid - 1, 0)
    has = gid > 0
    return SessionFrame(
        mode=concrete, anchor=anchor, gid=gid, starts=starts, offset=offset,
        open_time=np.where(has, o[idx], -1).astype(np.int64),
        end_time=np.where(has, e[idx], -1).astype(np.int64),
        valid=np.asarray(has & ok[idx], dtype=bool), first_partial=partial,
    )


# --------------------------------------------------------------------------- higher timeframe
def htf_frame(df: pd.DataFrame, ctx: StrategyContext, minutes: int) -> pd.DataFrame | None:
    """Higher-timeframe candles of ``minutes`` (from ``ctx.base_1m`` if present).

    Without ``base_1m`` the candles are aggregated from ``df`` itself, so
    ``minutes`` must then be a multiple of ``ctx.tf_minutes``. Returns
    ``None`` when they cannot be built (no data, incompatible multiple).
    Use :func:`to_ltf` to project a series back without look-ahead.
    """
    base = ctx.base_1m
    cols = ["open", "high", "low", "close", "volume"]
    if base is not None and len(base) >= 2:
        src = base.rename(columns={c: str(c).lower() for c in base.columns})
        base_minutes = 1
    else:
        src, base_minutes = df, ctx.tf_minutes
    if len(src) == 0 or minutes % base_minutes != 0 or any(c not in src for c in cols):
        return None
    if not isinstance(src.index, pd.DatetimeIndex):
        return None
    return resample_ohlcv(src[cols], minutes, base_minutes=base_minutes)


def to_ltf(series_htf: pd.Series, index: pd.DatetimeIndex, minutes: int) -> pd.Series:
    """Project a higher-timeframe series onto ``index``: each bar sees the last
    higher-timeframe bar already CLOSED at its open time (no look-ahead)."""
    if len(series_htf) == 0:
        return _nan_like(index)
    return align_htf(series_htf, index, htf_minutes=minutes)


# --------------------------------------------------------------------------- auxiliary series
def ctx_aux(ctx: StrategyContext, name: str) -> pd.DataFrame | None:
    """The auxiliary frame ``name`` of ``ctx.aux`` (``None`` if absent or empty)."""
    if ctx.aux is None:
        return None
    frame = ctx.aux.get(name)
    if frame is None or len(frame) == 0:
        return None
    return frame


def _utc_index(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    idx = pd.DatetimeIndex(index)
    idx = idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")
    return idx.as_unit("ns")


def align_aux(
    index: pd.DatetimeIndex,
    aux_df: pd.DataFrame,
    *,
    tf_minutes: int,
    lag: pd.Timedelta | None = None,
    max_age: pd.Timedelta | None = None,
) -> pd.DataFrame:
    """Align an auxiliary series to the candle index WITHOUT look-ahead.

    Convention (the one that matches how signals are decided): the row of the
    candle that opens at ``t`` and closes at ``t + tf`` is the state known AT THE
    CLOSE of the candle, which is when the signal is emitted
    (``signal_time = t + tf``). It takes the last auxiliary row whose availability
    ``mark + lag`` is ``<= t + tf`` (backward ``merge_asof``). A row stamped
    inside the candle is therefore usable only if its ``mark + lag`` falls on or
    before the close; a row stamped after the close, or published after it, never
    shows up. This is deliberately more permissive than :func:`to_ltf` (which
    shows a higher-timeframe bar from the OPEN of the next bar, because a
    strategy may read it while the bar forms); an auxiliary value is only ever
    read on closed bars.

    Parameters
    ----------
    index : DatetimeIndex
        Candle OPEN times (naive = UTC).
    aux_df : DataFrame
        Auxiliary series indexed by its mark (timestamp). Numeric columns are
        returned as they are (NaN stays NaN: a hole is never filled here).
    tf_minutes : int
        Candle length in minutes.
    lag : Timedelta, optional
        Publication lag: the value of mark ``m`` is known from ``m + lag``.
        ``None`` = ``aux_df.attrs["publication_lag"]`` (set by
        ``lab.features.build_aux``), else zero.
    max_age : Timedelta, optional
        Maximum staleness: if the last available row is older than this at the
        candle close (``close - (mark + lag) > max_age``) the row is NaN instead
        of carrying a stale value across a data hole. ``None`` =
        ``aux_df.attrs["max_age"]``, else unlimited.

    Returns
    -------
    DataFrame
        Same columns as ``aux_df`` (float64 where there is no data), indexed by
        ``index`` (original order). NaN before the first available row.
    """
    cols = list(aux_df.columns)
    if lag is None:
        lag = aux_df.attrs.get("publication_lag", pd.Timedelta(0))
    if max_age is None:
        max_age = aux_df.attrs.get("max_age")
    lag = pd.Timedelta(lag)
    if lag < pd.Timedelta(0):
        raise ValueError(f"lag must be >= 0, got {lag}")
    n = len(index)
    empty = pd.DataFrame(np.nan, index=index, columns=cols, dtype=np.float64)
    if n == 0 or len(aux_df) == 0:
        return empty
    close = _utc_index(index) + pd.Timedelta(minutes=tf_minutes)
    right = aux_df.copy()
    right.index = _utc_index(aux_df.index) + lag
    right = right[~right.index.isna()]
    right = right[~right.index.duplicated(keep="last")].sort_index()
    right.index.name = "_avail"
    if len(right) == 0:
        return empty
    left = pd.DataFrame({"_close": close, "_pos": np.arange(n)}).sort_values("_close", kind="stable")
    merged = pd.merge_asof(
        left, right.reset_index(), left_on="_close", right_on="_avail", direction="backward",
        tolerance=None if max_age is None else pd.Timedelta(max_age),
    )
    out = merged.sort_values("_pos")[cols]
    out.index = index
    return out


# --------------------------------------------------------------------------- overlays
def _arr(values: SeriesLike) -> FloatArray:
    if isinstance(values, pd.Series):
        return np.asarray(values.to_numpy(dtype=np.float64), dtype=np.float64)
    return np.asarray(values, dtype=np.float64)


def line(
    id: str, label: str, values: SeriesLike, *, role: Role = "primary",
    pane: str = PRICE_PANE, style: LineStyle = "solid", width: int = 1,
    visible: bool = True, decimals: int | None = None,
) -> Line:
    """Line overlay from a Series aligned to the frame."""
    return Line(id=id, label=label, values=_arr(values), role=role, pane=pane, style=style,
                width=width, visible=visible, decimals=decimals)


def band(
    id: str, label: str, upper: SeriesLike, lower: SeriesLike, *, role: Role = "muted",
    pane: str = PRICE_PANE, fill: bool = True, style: LineStyle = "solid",
    visible: bool = True, decimals: int | None = None,
) -> Band:
    """Band overlay (upper / lower, filled) from two aligned Series."""
    return Band(id=id, label=label, upper=_arr(upper), lower=_arr(lower), role=role, pane=pane,
                fill=fill, style=style, visible=visible, decimals=decimals)


def histogram(
    id: str, label: str, values: SeriesLike, *, pane: str, role: Role = "bull",
    neg_role: Role = "bear", bar_roles: Sequence[Role | None] | None = None,
    visible: bool = True, decimals: int | None = None,
) -> Histogram:
    """Signed histogram overlay (sub-panel) from an aligned Series."""
    return Histogram(id=id, label=label, values=_arr(values), pane=pane, role=role,
                     neg_role=neg_role, visible=visible, decimals=decimals,
                     bar_roles=tuple(bar_roles) if bar_roles is not None else None)


def hline(
    id: str, label: str, price: float, *, role: Role = "muted", pane: str = PRICE_PANE,
    style: LineStyle = "dashed", visible: bool = True,
) -> HLine:
    """Horizontal level across the whole window."""
    return HLine(id=id, label=label, price=float(price), role=role, pane=pane, style=style,
                 visible=visible)


def markers(
    id: str, label: str, items: Sequence[Marker], *, role: Role = "neutral",
    pane: str = PRICE_PANE, visible: bool = True,
) -> Markers:
    """Markers overlay from a list of :class:`Marker`."""
    return Markers(id=id, label=label, items=tuple(items), role=role, pane=pane,
                   visible=visible)


def segments(
    id: str, label: str, items: Sequence[Segment], *, role: Role = "neutral",
    pane: str = PRICE_PANE, style: LineStyle = "solid", width: int = 1, visible: bool = True,
) -> Segments:
    """Segments overlay from a list of :class:`Segment`."""
    return Segments(id=id, label=label, items=tuple(items), role=role, pane=pane, style=style,
                    width=width, visible=visible)


def run_length(mask: MaskLike) -> NDArray[np.float64]:
    """Length of the run of ``True`` ending at each position (0 where ``False``).

    Causal (row ``t`` only looks at rows ``<= t``); NaN in a float mask counts as False.
    """
    m = np.asarray(_to_bool(mask), dtype=bool)
    pos = np.arange(m.size, dtype=np.int64)
    last_false = np.maximum.accumulate(np.where(~m, pos, -1)) if m.size else pos
    return np.asarray(pos - last_false, dtype=np.float64)


def true_runs(mask: MaskLike, *, min_len: int = 1,
              merge_gap: int = 0) -> list[tuple[int, int]]:
    """Runs ``[start, end]`` (positions, inclusive) of ``True`` in ``mask``.

    Runs separated by at most ``merge_gap`` ``False`` rows are joined; runs shorter
    than ``min_len`` are dropped. For drawing (a run's end is only known later).
    """
    idx = np.flatnonzero(np.asarray(_to_bool(mask), dtype=bool))
    if idx.size == 0:
        return []
    out: list[list[int]] = [[int(idx[0]), int(idx[0])]]
    for j in idx[1:].tolist():
        if j - out[-1][1] <= merge_gap + 1:
            out[-1][1] = j
        else:
            out.append([j, j])
    return [(s, e) for s, e in out if e - s + 1 >= min_len]


def _to_bool(mask: MaskLike) -> NDArray[np.bool_]:
    arr = mask.to_numpy() if isinstance(mask, pd.Series) else np.asarray(mask)
    if arr.dtype == bool:
        return arr
    with np.errstate(invalid="ignore"):
        return np.asarray(np.nan_to_num(arr.astype(np.float64), nan=0.0) != 0, dtype=bool)


def zones(
    id: str, label: str, items: Sequence[Zone], *, role: Role = "muted",
    pane: str = PRICE_PANE, visible: bool = True,
) -> Zones:
    """Zones overlay from a list of :class:`Zone`."""
    return Zones(id=id, label=label, items=tuple(items), role=role, pane=pane, visible=visible)


def steps_to_segments(
    values: SeriesLike,
    index: pd.DatetimeIndex,
    *,
    label: str = "",
    label_fn: Callable[[float], str] | None = None,
    role: Role | None = None,
    min_bars: int = 1,
) -> list[Segment]:
    """Turn a step series (constant runs, NaN = no level) into segments.

    Each run of equal finite values becomes one :class:`Segment` from the open
    time of its first bar to the open time of its last bar; the run still
    active at the last bar is left open (``t1 = None``). Runs shorter than
    ``min_bars`` are skipped.
    """
    arr = _arr(values)
    n = len(arr)
    if n == 0:
        return []
    secs = epoch_seconds(index)
    finite = np.isfinite(arr)
    change = np.ones(n, dtype=bool)
    change[1:] = (arr[1:] != arr[:-1]) | (finite[1:] != finite[:-1])
    starts = np.flatnonzero(change)
    ends = np.append(starts[1:] - 1, n - 1)
    out: list[Segment] = []
    for s, e in zip(starts.tolist(), ends.tolist(), strict=True):
        if not finite[s] or e - s + 1 < min_bars:
            continue
        price = float(arr[s])
        out.append(Segment(
            t0=int(secs[s]), t1=None if e == n - 1 else int(secs[e]), price=price,
            label=label_fn(price) if label_fn is not None else label, role=role,
        ))
    return out


def signal_markers(signals: Sequence[Signal], *, id: str = "signals",
                   label: str = "Señales") -> Markers:
    """Standard entry markers: green arrow under longs, red arrow over shorts.

    Signals flagged not viable are drawn with the ``muted`` role.
    """
    items = [
        Marker(
            time=s.bar_time,
            position="below" if s.side == "long" else "above",
            shape="arrow_up" if s.side == "long" else "arrow_down",
            text="L" if s.side == "long" else "S",
            role=("bull" if s.side == "long" else "bear") if s.viable else "muted",
        )
        for s in signals
    ]
    return Markers(id=id, label=label, items=tuple(items), role="neutral")


# --------------------------------------------------------------------------- panel / checklist
def item(
    group: str, label: str, value: float | int | str | bool | None, fmt: Fmt = "float",
    reading: str = "", tone: Tone = "neutral",
) -> PanelItem:
    """Panel entry (``value`` in display units, see :class:`PanelItem`)."""
    if isinstance(value, float) and not np.isfinite(value):
        value = None
    return PanelItem(group=group, label=label, value=value, fmt=fmt, reading=reading,
                     tone=tone)


def check(label: str, met: bool, detail: str = "") -> CheckItem:
    """Checklist entry."""
    return CheckItem(label=label, met=bool(met), detail=detail)


def tone_of(value: float, *, neutral_band: float = 0.0) -> Tone:
    """``bull`` above ``+neutral_band``, ``bear`` below ``-neutral_band``, else neutral."""
    if not np.isfinite(value) or abs(value) <= neutral_band:
        return "neutral"
    return "bull" if value > 0 else "bear"


__all__ = [
    "ANCHOR_CHOICES",
    "ANCHOR_LABELS",
    "ANCHOR_NAMES",
    "COOLDOWN_LINKS",
    "CROSS_SETTLE",
    "EMA_SETTLE",
    "REF_MIN_COVERAGE",
    "WILDER_SETTLE",
    "SessionFrame",
    "align_aux",
    "anchor_param",
    "at",
    "band",
    "book_sides",
    "check",
    "closed_mask",
    "cooldown_history",
    "cross_bars",
    "ctx_aux",
    "div",
    "ema_bars",
    "first_session_partial",
    "histogram",
    "hline",
    "htf_frame",
    "item",
    "last_closed_pos",
    "line",
    "markers",
    "reference_min_bars",
    "resolve_anchor_mode",
    "run_length",
    "rvol_auto",
    "true_runs",
    "safe_adx",
    "safe_atr",
    "safe_ema",
    "safe_er",
    "safe_rsi",
    "segments",
    "session_anchor_for",
    "session_bars",
    "session_bounds",
    "session_history",
    "sessions",
    "signal_markers",
    "steps_to_segments",
    "times_of",
    "to_ltf",
    "tone_of",
    "wilder_bars",
    "zones",
]
