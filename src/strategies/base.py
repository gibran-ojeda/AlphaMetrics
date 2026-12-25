"""``Strategy`` base class, the ``@register`` decorator and the auto-discovered registry.

Adding a strategy = creating ONE module in ``strategies/library/``
with a ``Strategy`` subclass decorated with ``@register``. The registry imports
every module of that package (``pkgutil``) the first time it is queried; no
shared file has to be edited.

``Strategy.analyze`` is a template method: it validates the params, normalises
the frame, returns a clean ``insufficient_data`` result when there are not
enough closed bars, calls the author's ``compute`` and then adds the generic
parts (``t``, proposal, contract validation). Authors only write ``compute``.
"""
from __future__ import annotations

import importlib
import pkgutil
from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import Any, ClassVar, TypeVar

import numpy as np
import pandas as pd

from intraday import EXTENDED_TF_MINUTES
from strategies.params import ParamSpec, Params, resolve_params
from strategies.serialize import epoch_seconds
from strategies.text import fnum
from strategies.plan import collect_rejections, select_proposal
from strategies.types import (
    Analysis,
    Category,
    Evidence,
    Side,
    StrategyContext,
    StrategyResult,
)
from strategies.validation import validation_for
from strategies.versioning import params_version

_CATEGORIES: tuple[str, ...] = ("trend", "mean_reversion", "breakout", "structure", "volume")
_EVIDENCE: tuple[str, ...] = ("publicada", "mixta", "folclore")
_REQUIRED = ("open", "high", "low", "close", "volume")
_OPTIONAL_FLOAT = ("taker_buy_volume", "quote_volume", "trades")

#: Longest timeframe (minutes) of a ``session_based`` strategy. From ``2h`` up, with a
#: handful of bars per day, the session logic degenerates: the lab sweep leaves those
#: cells out and the live app (API, tracker, web) refuses them (see ``supports_tf``).
SESSION_MAX_TF_MINUTES = 60

#: Safety margin of whoever loads the candles: the live app (``market_data.analysis_inputs``)
#: and the lab (``lab.runner.DEFAULT_WARMUP_MULT``) both load ``HISTORY_MARGIN × history_bars``
#: bars before the window, so that they compute on the same history.
HISTORY_MARGIN = 2


class Strategy(ABC):
    """Base class of every strategy (subclass it and decorate with ``@register``).

    Class attributes (metadata, all required unless a default is shown):

    - ``id``: slug, unique (``"ema_ribbon_pullback"``).
    - ``name``: Spanish display name.
    - ``summary``: one line.
    - ``description``: a paragraph with the idea AND when NOT to use it.
    - ``category``: ``trend`` | ``mean_reversion`` | ``breakout`` |
      ``structure`` | ``volume``.
    - ``recommended_tfs``: subset of :data:`~intraday.EXTENDED_TF_MINUTES`
      (``"1m"`` … ``"1h"`` plus ``"2h"`` / ``"4h"``).
    - ``param_specs``: tuple of :class:`ParamSpec`.
    - ``min_bars`` (default 50): minimum closed bars to analyse at all.
    - ``evidence``: ``publicada`` | ``mixta`` | ``folclore``; ``evidence_note``:
      one sentence taken from the research (literature backing, NOT backtest).
    - phase-1 backtest status is NOT a class attribute: it lives in
      :mod:`strategies.validation` (``VALIDATION`` map, default
      ``untested``) and ``meta()`` exposes it.
    - ``code_rev`` (default 1): revision of the strategy logic; bump it when a
      change alters the signals, so :meth:`version` changes too.

    Lab flags (defaults change nothing; NOT part of :meth:`meta`, the web payload):

    - ``session_based`` (default ``False``): the logic is anchored to the trading
      session (session VWAP, opening range, prior-day levels, session profile...).
      It degenerates with a handful of bars per day, so it runs only up to
      :data:`SESSION_MAX_TF_MINUTES` (``1h``): the lab sweep leaves it out of
      timeframes >= 2h and the live app refuses them (:meth:`supports_tf`;
      ``meta()["tfs"]`` publishes the allowed ones).
    - ``experimental`` (default ``False``): exists for the lab only; hidden from
      :func:`catalog` / :func:`list_strategies` (so from the web and the MCP)
      until validated. :func:`get_strategy` always returns it.
    - ``requires_aux`` (default ``()``): names of the non-price datasets the
      strategy needs (funding, open interest...); empty = price only.
    - ``book_exit_rule`` (default ``""``): short Spanish description of the strategy's
      classic ("book") exit, evaluated at each bar close by :meth:`book_exit`; empty =
      not supported. Used only by the lab's exit overlay
      (``ExitPolicy.book_exit``); it does not change the signals nor the
      ``params_version``.
    """

    id: ClassVar[str]
    name: ClassVar[str]
    summary: ClassVar[str]
    description: ClassVar[str]
    category: ClassVar[Category]
    recommended_tfs: ClassVar[tuple[str, ...]]
    param_specs: ClassVar[tuple[ParamSpec, ...]] = ()
    min_bars: ClassVar[int] = 50
    evidence: ClassVar[Evidence]
    evidence_note: ClassVar[str]
    code_rev: ClassVar[int] = 1
    session_based: ClassVar[bool] = False
    experimental: ClassVar[bool] = False
    requires_aux: ClassVar[tuple[str, ...]] = ()
    book_exit_rule: ClassVar[str] = ""

    def book_exit(
        self, df: pd.DataFrame, params: Params, ctx: StrategyContext,
    ) -> dict[Side, pd.Series] | None:
        """Classic ("book") exit condition per side (override with ``book_exit_rule``).

        Parameters
        ----------
        df : DataFrame
            Candles of ``ctx.tf`` (normalised as in :meth:`compute`).
        params : Params
            Resolved params (the strategy's own; nothing is added).
        ctx : StrategyContext

        Returns
        -------
        dict or None
            ``None`` = not supported (the default). Otherwise ``{"long": s, "short": s}``,
            boolean Series aligned to ``df.index`` that are ``True`` on every bar whose
            CLOSE means "an open position of this side exits now" (every bar where the
            condition holds, not only the crossing one: the simulator takes the first
            one after the entry). Strictly causal (bar ``t`` uses bars ``<= t`` only);
            warm-up / NaN bars are ``False``.
        """
        return None

    @classmethod
    def supported_tfs(cls) -> tuple[str, ...]:
        """Timeframes the strategy runs on, shortest first.

        Every one of :data:`~intraday.EXTENDED_TF_MINUTES` except, for a
        ``session_based`` strategy, those above :data:`SESSION_MAX_TF_MINUTES` (``2h`` and
        ``4h``). The same rule as the lab sweep (``lab.sweep.session_excluded``).
        """
        return tuple(tf for tf, minutes in EXTENDED_TF_MINUTES.items()
                     if not (cls.session_based and minutes > SESSION_MAX_TF_MINUTES))

    @classmethod
    def supports_tf(cls, tf: str) -> bool:
        """``tf`` is in :meth:`supported_tfs` (``False`` for an unknown timeframe too)."""
        return tf in cls.supported_tfs()

    def warmup_bars(self, params: Params) -> int:
        """Closed bars needed before the first signal can exist (override)."""
        return self.min_bars

    def history_bars(self, params: Params, tf_minutes: int) -> int:
        """Bars to load BEFORE the visible window for a stable, populated result.

        ``run(..., tail=N)`` computes on every bar received and shows the last
        ``N``: the caller should load at least ``N + history_bars`` bars (the live
        app and the lab load ``N + HISTORY_MARGIN × history_bars``). Default:
        ``max(min_bars, warmup_bars)``.

        Contract (``test_history_contract.py``): with exactly these bars before
        the window the signals must be the ones of a much longer history.
        Override it when an indicator remembers more than ``warmup_bars``:
        sessions (:func:`strategies.kit.session_history`), long or
        higher-timeframe averages (:func:`strategies.kit.ema_bars`,
        ``cross_bars``, ``wilder_bars``), cooldowns (``cooldown_history``), level
        memory... Every parameter that lengthens that memory must be counted, also
        far from its default. It is NOT the warm-up: raising it does not change which
        bars may give signals, nor the ``params_version``.
        """
        return max(self.min_bars, self.warmup_bars(params))

    def first_signal_pos(self, params: Params) -> int:
        """First bar position on which ``analyze`` accepts a signal.

        ``max(min_bars, warmup_bars) - 1``: the warm-up is enforced by the
        framework (``make_signal`` rejects earlier bars and ``analyze`` drops
        any signal before it), so strategies need no mask of their own.
        """
        return max(self.min_bars, self.warmup_bars(params)) - 1

    def check_params(self, params: Params) -> None:
        """Cross-parameter validation (override; raise ``ValueError`` in Spanish).

        Per-parameter types and bounds are already enforced by ``param_specs``.
        """

    @abstractmethod
    def compute(self, df: pd.DataFrame, params: Params, ctx: StrategyContext) -> Analysis:
        """Author hook: indicators, overlays, panel, checklist and signals.

        Called only with at least ``max(min_bars, warmup_bars)`` closed bars.
        ``df`` is normalised: UTC ``DatetimeIndex`` of open times, float64
        ``open/high/low/close/volume``, ``taker_buy_volume`` (NaN when absent)
        and a bool ``complete`` column (``False`` = bar still forming, at most
        the last one). Must be pure, deterministic and causal: anything at
        bar ``t`` may only use bars ``<= t``; signals only on complete bars
        (use :func:`strategies.plan.make_signal`).
        """

    def resolve(self, params: Mapping[str, Any] | None) -> Params:
        """Validate raw params against ``param_specs`` (``ValueError`` if invalid)."""
        p = resolve_params(self.param_specs, params)
        self.check_params(p)
        return p

    def version(self, params: Mapping[str, Any] | None = None) -> str:
        """Version id of this strategy with ``params`` (see :func:`params_version`).

        ``params`` are raw overrides (``None`` = defaults); they are resolved and
        validated exactly as in :meth:`analyze` (``ValueError`` if invalid), so
        omitting a key or passing its default gives the same version.
        """
        return params_version(self.id, self.resolve(params), self.code_rev)

    def analyze(
        self,
        df: pd.DataFrame,
        params: Mapping[str, Any] | None,
        ctx: StrategyContext,
    ) -> StrategyResult:
        """Run the strategy: pure, deterministic, never raises because of the data.

        Parameters
        ----------
        df : DataFrame
            Candles of ``ctx.tf`` (see :meth:`compute` for the columns).
        params : mapping or None
            Raw parameters (validated; ``None`` = defaults).
        ctx : StrategyContext

        Returns
        -------
        StrategyResult
            ``status == "insufficient_data"`` (with a Spanish message and no
            overlays / signals) when there are not enough closed bars.

        Raises
        ------
        ValueError
            On invalid params, or if the strategy breaks the contract
            (a programming error, caught by the shared test battery).
        """
        p = self.resolve(params)
        frame = prepare_frame(df)
        n_closed = int(frame["complete"].sum()) if len(frame) else 0
        need = max(self.min_bars, self.warmup_bars(p))
        if n_closed < need:
            return StrategyResult(
                strategy_id=self.id, status="insufficient_data",
                message=f"Datos insuficientes: se necesitan {need} velas cerradas "
                        f"y hay {n_closed}.",
                frame=frame, ctx=ctx, params=p,
            )
        first = self.first_signal_pos(p)
        with collect_rejections(first) as log:
            analysis = self.compute(frame, p, ctx)
        times = epoch_seconds(frame.index)
        pos_of = {int(t): i for i, t in enumerate(times.tolist())}
        # warm-up impuesto aquí (además de en make_signal): ninguna señal antes de `first`
        signals = tuple(sorted((s for s in analysis.signals if pos_of.get(s.bar_time, 0) >= first),
                               key=lambda s: (s.bar_time, s.side)))
        accepted = {(pos_of.get(s.bar_time, -1), str(s.side)) for s in signals}
        rejected = log.count("cost", accepted=accepted, first_pos=first) + int(
            analysis.rejected_by_cost)
        notes = list(analysis.notes)
        if rejected:
            notes.append(
                f"{rejected} setup{'s' if rejected != 1 else ''} descartado"
                f"{'s' if rejected != 1 else ''}: el stop necesario para cubrir comisiones "
                f"no cabe en la estructura ({ctx.tf}, coste ida y vuelta "
                f"{fnum(2 * (ctx.fee_bps_taker + ctx.slippage_bps), 0)} pb)."
            )
        result = StrategyResult(
            strategy_id=self.id, status="ok", message="", frame=frame, ctx=ctx, params=p,
            overlays=tuple(analysis.overlays), panes=tuple(analysis.panes),
            panel=tuple(analysis.panel), checklist=tuple(analysis.checklist),
            signals=signals, proposal=select_proposal(signals, frame, ctx),
            notes=tuple(notes), rejected_by_cost=rejected,
        )
        problems = result.problems()
        if problems:
            raise ValueError(f"la estrategia {self.id!r} incumple el contrato: {problems}")
        return result

    @classmethod
    def meta(cls) -> dict[str, Any]:
        """Serializable metadata for the strategy selector (includes param specs).

        ``tfs`` lists the timeframes the strategy runs on (:meth:`supported_tfs`:
        ``1m`` … ``4h``, session strategies only up to ``1h``) and ``history_bars``
        maps each of them to the bars to load before the visible window with the
        DEFAULT params (see :meth:`history_bars`).
        ``validation`` / ``validation_note`` / ``validation_report`` are the
        phase-1 backtest status, looked up in :mod:`strategies.validation`
        (independent of ``evidence``, which is the literature backing).
        """
        inst = cls()
        defaults = inst.resolve(None)
        tfs = cls.supported_tfs()
        history = {tf: int(inst.history_bars(defaults, EXTENDED_TF_MINUTES[tf])) for tf in tfs}
        val = validation_for(cls.id)
        return {
            "id": cls.id,
            "name": cls.name,
            "summary": cls.summary,
            "description": cls.description,
            "category": cls.category,
            "recommended_tfs": list(cls.recommended_tfs),
            "tfs": list(tfs),
            "evidence": cls.evidence,
            "evidence_note": cls.evidence_note,
            "validation": val.status,
            "validation_note": val.note,
            "validation_report": val.report,
            "min_bars": cls.min_bars,
            "history_bars": history,
            "params": [s.to_dict() for s in cls.param_specs],
        }


def prepare_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Normalise a candle frame for ``compute`` (copy; the input is not modified).

    Lower-case columns, float64 prices / volumes, UTC tz-aware index sorted
    with duplicates dropped (last wins), ``taker_buy_volume`` added as NaN when
    missing, ``complete`` added as ``True`` when missing (NaN -> ``True``).

    Raises
    ------
    TypeError
        If a non-empty frame has no ``DatetimeIndex``.
    ValueError
        If a non-empty frame lacks a required column.
    """
    cols = [*_REQUIRED, *_OPTIONAL_FLOAT, "complete"]
    if len(df) == 0:
        empty = pd.DataFrame({c: pd.Series(dtype="float64") for c in cols[:-1]},
                             index=pd.DatetimeIndex([], tz="UTC"))
        empty["complete"] = pd.Series(dtype=bool)
        return empty
    if not isinstance(df.index, pd.DatetimeIndex):
        raise TypeError("df must have a DatetimeIndex of bar open times")
    data = df.rename(columns={c: str(c).lower() for c in df.columns})
    missing = [c for c in _REQUIRED if c not in data.columns]
    if missing:
        raise ValueError(f"faltan columnas obligatorias: {missing}")
    idx = data.index
    idx = idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")
    out = pd.DataFrame(index=idx)
    for c in (*_REQUIRED, *_OPTIONAL_FLOAT):
        if c in data.columns:
            out[c] = pd.to_numeric(data[c], errors="coerce").to_numpy(dtype=np.float64)
        else:
            out[c] = np.nan
    if "complete" in data.columns:
        out["complete"] = data["complete"].astype("boolean").fillna(True).to_numpy(dtype=bool)
    else:
        out["complete"] = True
    if not out.index.is_monotonic_increasing:
        out = out.sort_index(kind="stable")
    if out.index.has_duplicates:
        out = out[~out.index.duplicated(keep="last")]
    return out


# --------------------------------------------------------------------------- registry
_REGISTRY: dict[str, Strategy] = {}
_DISCOVERED = False
_LIBRARY = "strategies.library"

S = TypeVar("S", bound=type[Strategy])


def register(cls: S) -> S:
    """Class decorator: validate the metadata and add the strategy to the registry.

    Raises
    ------
    ValueError
        On a duplicated id or invalid metadata.
    """
    for attr in ("id", "name", "summary", "description", "category", "recommended_tfs",
                 "evidence", "evidence_note"):
        if not hasattr(cls, attr):
            raise ValueError(f"{cls.__name__}: falta el atributo de clase {attr!r}")
    if not cls.id or not cls.id.replace("_", "").isalnum() or cls.id != cls.id.lower():
        raise ValueError(f"{cls.__name__}: id no válido {cls.id!r} (slug en minúsculas)")
    if cls.id in _REGISTRY:
        prev = type(_REGISTRY[cls.id])
        same = (prev.__module__, prev.__qualname__) == (cls.__module__, cls.__qualname__)
        if not same:  # a module reload re-registers the same class: allowed
            raise ValueError(f"id de estrategia duplicado: {cls.id!r}")
    if cls.category not in _CATEGORIES:
        raise ValueError(f"{cls.id}: categoría no válida {cls.category!r}")
    if cls.evidence not in _EVIDENCE:
        raise ValueError(f"{cls.id}: evidencia no válida {cls.evidence!r}")
    bad_tfs = [tf for tf in cls.recommended_tfs if tf not in EXTENDED_TF_MINUTES]
    if bad_tfs or not cls.recommended_tfs:
        raise ValueError(f"{cls.id}: temporalidades no válidas {bad_tfs}")
    if isinstance(cls.code_rev, bool) or not isinstance(cls.code_rev, int) or cls.code_rev < 1:
        raise ValueError(f"{cls.id}: code_rev no válido {cls.code_rev!r} (entero >= 1)")
    for flag in ("session_based", "experimental"):
        if not isinstance(getattr(cls, flag), bool):
            raise ValueError(f"{cls.id}: {flag} debe ser bool")
    if not isinstance(cls.book_exit_rule, str):
        raise ValueError(f"{cls.id}: book_exit_rule debe ser un texto")
    if not isinstance(cls.requires_aux, tuple) or not all(
            isinstance(a, str) and a for a in cls.requires_aux):
        raise ValueError(f"{cls.id}: requires_aux debe ser una tupla de nombres")
    names = [s.name for s in cls.param_specs]
    if len(set(names)) != len(names):
        raise ValueError(f"{cls.id}: nombres de parámetros duplicados")
    instance = cls()
    instance.resolve(None)  # the defaults must pass the cross-parameter checks
    _REGISTRY[cls.id] = instance
    return cls


def _discover() -> None:
    global _DISCOVERED
    if _DISCOVERED:
        return
    package = importlib.import_module(_LIBRARY)
    for info in sorted(pkgutil.iter_modules(package.__path__), key=lambda m: m.name):
        if not info.name.startswith("_"):
            importlib.import_module(f"{_LIBRARY}.{info.name}")
    _DISCOVERED = True


def list_strategies(*, include_experimental: bool = False) -> list[str]:
    """Ids of the registered strategies, sorted.

    ``experimental`` ones are left out unless ``include_experimental`` (the lab
    passes ``True``; the web and the MCP use the default).
    """
    _discover()
    return sorted(sid for sid, s in _REGISTRY.items()
                  if include_experimental or not s.experimental)


def get_strategy(strategy_id: str) -> Strategy:
    """The registered strategy instance (``experimental`` ones included).

    Raises
    ------
    KeyError
        On an unknown id.
    """
    _discover()
    try:
        return _REGISTRY[strategy_id]
    except KeyError:
        raise KeyError(
            f"estrategia desconocida {strategy_id!r}; disponibles: {sorted(_REGISTRY)}"
        ) from None


def catalog(*, include_experimental: bool = False) -> list[dict[str, Any]]:
    """Metadata of every strategy (JSON-safe) for the frontend selector.

    ``experimental`` strategies are hidden unless ``include_experimental``.
    """
    return [get_strategy(sid).meta()
            for sid in list_strategies(include_experimental=include_experimental)]


__all__ = [
    "HISTORY_MARGIN",
    "SESSION_MAX_TF_MINUTES",
    "Strategy",
    "catalog",
    "get_strategy",
    "list_strategies",
    "prepare_frame",
    "register",
]
