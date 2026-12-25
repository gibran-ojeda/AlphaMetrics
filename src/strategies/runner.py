"""High-level entry point: one call -> the complete JSON payload for the API.

``run`` = ``get_strategy(id).analyze(...)`` + ``evaluate_signals`` + candles,
assembled into the payload documented in ``SCHEMA.md``.

Computation window vs visible window: ``run(..., tail=N)`` computes the
strategy (indicators, signals, statistics) on EVERY bar received, but the
payload shows only the last ``N`` bars (candles, ``t``, aligned overlays,
markers, segments / zones clipped to the window, signals). ``stats`` covers
all the evaluated signals and reports its own window (``from``, ``to``,
``bars``, ``days``). Load ``N + history_bars(...)`` bars so that the visible
part is stable (indicators warmed up, previous sessions complete) and the
statistics have a sample.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pandas as pd

from intraday import tf_to_minutes
from strategies.base import get_strategy
from strategies.evaluate import EvalConfig, evaluate_signals
from strategies.serialize import num, series_list
from strategies.types import StrategyContext, StrategyResult

_SERIES_KEYS = ("values", "upper", "lower", "bar_roles")


def candles_dict(result: StrategyResult) -> dict[str, Any]:
    """Columnar candles aligned to ``t`` (prices rounded to the tick decimals)."""
    f = result.frame
    dec = result.ctx.price_decimals
    return {
        "o": series_list(f["open"].to_numpy(), dec),
        "h": series_list(f["high"].to_numpy(), dec),
        "l": series_list(f["low"].to_numpy(), dec),
        "c": series_list(f["close"].to_numpy(), dec),
        "v": series_list(f["volume"].to_numpy(), 4),
        "complete": f["complete"].to_numpy(dtype=bool).tolist(),
    }


def history_bars(
    strategy_id: str, params: Mapping[str, Any] | None, tf: str
) -> int:
    """Bars to load before the visible window (see ``Strategy.history_bars``).

    Raises
    ------
    KeyError
        Unknown strategy id.
    ValueError
        Invalid params or timeframe.
    """
    strategy = get_strategy(strategy_id)
    return int(strategy.history_bars(strategy.resolve(params), tf_to_minutes(tf)))


def _clip_items(items: list[dict[str, Any]], t0: int) -> list[dict[str, Any]]:
    """Drop spans that end before ``t0`` and clip the start of the rest to ``t0``."""
    out: list[dict[str, Any]] = []
    for it in items:
        end = it.get("t1")
        if end is not None and end < t0:
            continue
        if it["t0"] < t0:
            it = {**it, "t0": t0}
        out.append(it)
    return out


def clip_payload(payload: dict[str, Any], tail: int) -> dict[str, Any]:
    """Restrict a full payload to its last ``tail`` bars (in place; returns it).

    Columnar series are sliced; markers and signals before the window are
    dropped; segments / zones / profiles ending before it are dropped and the
    others start at the first visible bar. ``meta.n_bars`` becomes the visible
    count (``meta.n_bars_total`` keeps the computed one). ``stats`` and
    ``proposal`` are left untouched.
    """
    n = len(payload["t"])
    meta = payload["meta"]
    meta["n_bars_total"] = n
    meta["tail"] = tail
    if tail >= n:
        return payload
    start = n - tail
    t0 = int(payload["t"][start])
    payload["t"] = payload["t"][start:]
    if payload.get("candles") is not None:
        payload["candles"] = {k: v[start:] for k, v in payload["candles"].items()}
    for ov in payload["overlays"]:
        for key in _SERIES_KEYS:
            if ov.get(key) is not None:
                ov[key] = ov[key][start:]
        if ov["type"] == "markers":
            ov["items"] = [it for it in ov["items"] if it["t"] >= t0]
        elif ov["type"] in ("segments", "zones", "profile"):
            ov["items"] = _clip_items(ov["items"], t0)
    payload["signals"] = [s for s in payload["signals"] if s["t"] >= t0]
    meta["n_bars"] = tail
    return payload


def run(
    strategy_id: str,
    df: pd.DataFrame,
    params: Mapping[str, Any] | None,
    ctx: StrategyContext,
    *,
    evaluate: bool = True,
    include_candles: bool = True,
    eval_config: EvalConfig = EvalConfig(),
    tail: int | None = None,
) -> dict[str, Any]:
    """Analyse, evaluate and serialize a strategy in one call.

    Parameters
    ----------
    strategy_id : str
        Registered id (see :func:`strategies.list_strategies`).
    df : DataFrame
        Candles of ``ctx.tf``: the visible window PLUS the history the
        strategy asks for (:func:`history_bars`).
    params : mapping or None
        Raw parameters (validated against the strategy's specs).
    ctx : StrategyContext
        Includes ``base_1m`` (used for HTF filters and the evaluation).
    evaluate : bool, default True
        Simulate the signals and add ``stats`` + per-signal ``outcome``.
    include_candles : bool, default True
        Add the ``candles`` block (columnar, aligned to ``t``).
    eval_config : EvalConfig
        Evaluation options.
    tail : int, optional
        Bars shown in the payload (the last ``tail``); ``None`` = all. The
        computation and ``stats`` always use every bar of ``df``.

    Returns
    -------
    dict
        JSON-safe payload: ``schema_version, meta, t, candles?, panes, overlays,
        panel, checklist, signals (with outcome), proposal, stats``.

    Raises
    ------
    KeyError
        Unknown strategy id.
    ValueError
        Invalid params or ``tail < 1``.
    """
    if tail is not None and tail < 1:
        raise ValueError(f"tail debe ser >= 1, llegó {tail}")
    strategy = get_strategy(strategy_id)
    result = strategy.analyze(df, params, ctx)
    payload = result.to_dict()
    payload["meta"].update(
        name=strategy.name, category=strategy.category, evidence=strategy.evidence,
        asset_class=ctx.asset_class,
        costs={"fee_bps_taker": ctx.fee_bps_taker, "fee_bps_maker": ctx.fee_bps_maker,
               "slippage_bps": ctx.slippage_bps},
        history_bars=int(strategy.history_bars(result.params, ctx.tf_minutes)),
    )
    if include_candles:
        payload["candles"] = candles_dict(result)
    payload["stats"] = None
    for sig in payload["signals"]:
        sig["outcome"] = None
    if evaluate and result.status == "ok":
        ev = evaluate_signals(result.signals, ctx.base_1m, ctx, bars=result.frame,
                              config=eval_config)
        stats = ev.to_dict(ctx.price_decimals)
        stats["counts"]["rejected_by_cost"] = int(result.rejected_by_cost)
        times = result.times
        if len(times):
            frm, to = int(times[0]), int(times[-1]) + ctx.tf_seconds
            stats.update({"from": frm, "to": to, "bars": len(times),
                          "days": num((to - frm) / 86400.0, 3)})
        outcomes = stats.pop("outcomes")
        for sig in payload["signals"]:
            sig["outcome"] = outcomes.get(sig["id"])
        payload["stats"] = stats
    if tail is not None:
        clip_payload(payload, tail)
    return payload


__all__ = ["candles_dict", "clip_payload", "history_bars", "run"]
