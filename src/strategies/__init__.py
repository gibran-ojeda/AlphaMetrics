"""Strategies: a small, stable contract between trading logic and a generic chart UI.

A strategy turns candles of one timeframe into a :class:`StrategyResult`:
overlays (semantic drawing primitives), sub-panels, a panel of readings, a
checklist for the last closed bar, every historical signal and the live
proposal. :func:`evaluate_signals` resolves the signals on 1m candles net of
fees; :func:`run` returns the complete JSON payload. The JSON is documented
in ``SCHEMA.md`` next to this file.

Writing a strategy = one module in ``strategies/library/`` with a
``@register``-decorated :class:`Strategy` subclass; it is auto-discovered.
"""
from __future__ import annotations

from strategies.base import (
    Strategy,
    catalog,
    get_strategy,
    list_strategies,
    prepare_frame,
    register,
)
from strategies.evaluate import EvalConfig, Evaluation, Outcome, evaluate_signals
from strategies.params import ParamSpec, Params, resolve_params
from strategies.plan import Rejected, StopRules, make_signal, select_proposal
from strategies.runner import clip_payload, history_bars, run
from strategies.types import (
    ROLES,
    SCHEMA_VERSION,
    Analysis,
    Band,
    CheckItem,
    Histogram,
    HLine,
    Line,
    Marker,
    Markers,
    Overlay,
    PaneSpec,
    PanelItem,
    Profile,
    ProfileBlock,
    RefLine,
    Segment,
    Segments,
    Signal,
    StrategyContext,
    StrategyResult,
    TradePlan,
    Zone,
    Zones,
)
from strategies.versioning import canonical_params, params_version

__all__ = [
    "ROLES",
    "SCHEMA_VERSION",
    "Analysis",
    "Band",
    "CheckItem",
    "EvalConfig",
    "Evaluation",
    "HLine",
    "Histogram",
    "Line",
    "Marker",
    "Markers",
    "Outcome",
    "Overlay",
    "PaneSpec",
    "PanelItem",
    "ParamSpec",
    "Params",
    "Profile",
    "ProfileBlock",
    "RefLine",
    "Rejected",
    "Segment",
    "Segments",
    "Signal",
    "StopRules",
    "Strategy",
    "StrategyContext",
    "StrategyResult",
    "TradePlan",
    "Zone",
    "Zones",
    "canonical_params",
    "catalog",
    "clip_payload",
    "evaluate_signals",
    "get_strategy",
    "history_bars",
    "list_strategies",
    "make_signal",
    "params_version",
    "prepare_frame",
    "register",
    "resolve_params",
    "run",
    "select_proposal",
]
