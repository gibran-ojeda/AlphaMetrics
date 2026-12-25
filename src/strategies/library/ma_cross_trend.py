"""Cruce de medias con filtro de tendencia (variante de ``ma_cross_fast``).

Es ``ma_cross_fast`` (T02) con dos añadidos "de libro"; todo lo demás se hereda sin tocar:
cruce EMA 9/21 (o HMA / KAMA), filtro de volatilidad mínima, stop por ATR / swing con la
ampliación al suelo por coste, objetivo a ``rr`` R, duración máxima, enfriamiento y
``book_exit`` (cruce inverso, sin filtros).

1. Filtro de tendencia (``trend_ma``, 200; 0 lo apaga): solo largos si el CIERRE de la vela
   de señal está por encima de la EMA(cierre, ``trend_ma``) en esa vela; solo cortos si está
   por debajo. Con la EMA aún sin calcular (calentamiento) la condición es falsa. Es la regla
   clásica de operar el cruce rápido solo a favor de la tendencia mayor.
2. ADX como tercer filtro anti-rango: ``range_filter`` admite ``"adx"`` además de ``"chop"`` y
   ``"er"``; con él, el régimen vale si ADX(14) ``>= adx_min`` (25 = tendencia fuerte en la
   lectura de Wilder).

Con ``trend_ma = 0`` y ``range_filter`` ``chop`` o ``er`` las señales son exactamente las de
``ma_cross_fast`` con los mismos parámetros (mismo calentamiento, mismas condiciones).

En el catálogo como no validada (EXP-035 y EXP-036, ver ``validation.py``).
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from strategies import kit
from strategies.base import register
from strategies.library.ma_cross_fast import (
    ATR_PERIOD,
    CHOP_PERIOD,
    ER_PERIOD,
    VOL_LOOKBACK,
    VOL_MIN_PERIODS,
    MaCrossFast,
    _ma,
    _true,
)
from strategies.params import ParamSpec, Params
from strategies.text import fnum
from strategies.types import (
    Analysis,
    CheckItem,
    Line,
    Overlay,
    PanelItem,
    PaneSpec,
    RefLine,
    Side,
    Signal,
    StrategyContext,
    Tone,
)
from trend import ma_cross
from volatility import atr_percentile, choppiness_index

ADX_PERIOD = 14

_RANGE_FILTER = ParamSpec(
    name="range_filter", label="Filtro anti-rango", kind="choice", default="chop",
    choices=("chop", "er", "adx"),
    choice_labels=("Choppiness Index", "Efficiency ratio", "ADX (fuerza de tendencia)"),
    group="Filtros",
    description="Qué mide que el mercado no está en rango: Choppiness bajo, efficiency ratio "
                "alto o ADX(14) alto.")
_TREND_MA = ParamSpec(
    name="trend_ma", label="EMA de tendencia", kind="int", default=200, min=0, max=400,
    group="Filtros",
    description="Solo largos con el cierre sobre la EMA de este periodo y solo cortos bajo "
                "ella; 0 desactiva el filtro.")
_ADX_MIN = ParamSpec(
    name="adx_min", label="ADX mínimo", kind="float", default=25.0, min=0.0, max=60.0,
    step=1.0, group="Filtros", advanced=True,
    description="Con el filtro ADX, solo opera con ADX(14) igual o por encima (25 = "
                "tendencia fuerte).")


def _param_specs() -> tuple[ParamSpec, ...]:
    """Los del padre con ``range_filter`` ampliado, ``trend_ma`` tras él y ``adx_min`` tras
    ``er_min`` (mismos nombres, defaults y límites para todo lo heredado)."""
    out: list[ParamSpec] = []
    for spec in MaCrossFast.param_specs:
        if spec.name == "range_filter":
            out += [_RANGE_FILTER, _TREND_MA]
        else:
            out.append(spec)
        if spec.name == "er_min":
            out.append(_ADX_MIN)
    return tuple(out)


@register
class MaCrossTrend(MaCrossFast):
    id = "ma_cross_trend"
    name = "Cruce de medias con filtro de tendencia"
    summary = ("Cruce EMA 9/21 solo a favor de la EMA 200, con filtro anti-rango (Choppiness, "
               "efficiency ratio o ADX).")
    description = (
        "Es el cruce de medias rápido (EMA 9/21, o HMA / KAMA) con sus filtros de rango y "
        "volatilidad, stop por ATR o swing y objetivo a R:R fijo, más el filtro de tendencia "
        "de libro: solo compra si el cierre está por encima de la EMA 200 y solo vende si "
        "está por debajo, de modo que el cruce rápido se opera a favor de la tendencia mayor. "
        "El filtro anti-rango admite además el ADX(14) por encima de un mínimo. La salida "
        "clásica es el cruce inverso. NO usar en mercados laterales (la EMA 200 queda plana y "
        "el precio la cruza una y otra vez) ni en temporalidades muy cortas, donde la EMA 200 "
        "cubre pocas horas."
    )
    category = "trend"
    recommended_tfs = ("1h", "2h")  # type: ignore[assignment]
    evidence = "folclore"
    evidence_note = (
        "Derivada de ma_cross_fast. La EMA 200 como filtro de tendencia y el ADX > 25 de "
        "Wilder son filtros de manual, sin literatura intradía neta de costes; las reglas de "
        "medias tienen respaldo en diario y su beneficio desaparece con costes y sin "
        "selección ex ante."
    )
    param_specs = _param_specs()  # type: ignore[assignment]

    def warmup_bars(self, params: Params) -> int:
        """El del padre, ampliado a la EMA de tendencia (válida desde la vela ``trend_ma - 1``,
        semilla SMA) y al ADX (válido desde la vela ``2 * 14``). El ADX nunca lo amplía (el
        percentil de ATR ya pide 64 velas), así que con ``trend_ma = 0`` coincide con el del
        padre."""
        base = super().warmup_bars(params)
        return max(base, params.get_int("trend_ma") + 2, 2 * ADX_PERIOD + 2)

    def history_bars(self, params: Params, tf_minutes: int) -> int:
        """La del padre, ampliada a la EMA de tendencia asentada."""
        return max(super().history_bars(params, tf_minutes),
                   kit.ema_bars(params.get_int("trend_ma")))

    def compute(self, df: pd.DataFrame, params: Params, ctx: StrategyContext) -> Analysis:
        p = params
        h, lo, c = df["high"], df["low"], df["close"]
        kind = p.get_str("ma_type")
        fast_ma, slow_ma = _ma(c, kind, p.get_int("fast")), _ma(c, kind, p.get_int("slow"))
        atr = kit.safe_atr(df, ATR_PERIOD)
        chop = choppiness_index(h, lo, c, CHOP_PERIOD)
        er = kit.safe_er(c, ER_PERIOD)
        vol_pct = atr_percentile(h, lo, c, ATR_PERIOD, VOL_LOOKBACK, VOL_MIN_PERIODS)
        cross = ma_cross(fast_ma, slow_ma)
        mode = p.get_str("range_filter")
        chop_max, er_min, vol_min = (p.get_float("chop_max"), p.get_float("er_min"),
                                     p.get_float("vol_min_pct"))
        adx_min = p.get_float("adx_min")
        adx = kit.safe_adx(df, ADX_PERIOD) if mode == "adx" else None
        if mode == "chop":
            regime_ok = chop <= chop_max
        elif mode == "er":
            regime_ok = er >= er_min
        else:
            assert adx is not None
            regime_ok = adx >= adx_min
        vol_ok = (vol_pct >= vol_min) if vol_min > 0 else _true(df)
        conds: dict[Side, dict[str, pd.Series]] = {
            "long": {"cross": cross > 0, "regime": regime_ok, "vol": vol_ok},
            "short": {"cross": cross < 0, "regime": regime_ok, "vol": vol_ok},
        }
        trend_p = p.get_int("trend_ma")
        trend_ema = kit.safe_ema(c, trend_p) if trend_p > 0 else None
        if trend_ema is not None:  # NaN (calentamiento) compara como falso
            conds["long"]["trend"] = c > trend_ema
            conds["short"]["trend"] = c < trend_ema
        signals = self._signals(df, p, ctx, conds, atr)

        last = kit.last_closed_pos(df)
        assert last is not None  # analyze guarantees enough closed bars
        notes = ["Objetivo fijo por R:R: la salida clásica de esta técnica es el cruce inverso "
                 "o un trailing, que esta simulación no modela."]
        if trend_ema is not None:
            notes.append(f"Solo largos con el cierre sobre la EMA {trend_p} y solo cortos "
                         "bajo ella.")
        if not bool(np.isfinite(chop.to_numpy(dtype=np.float64)).any()):
            notes.append("Mercado plano en la ventana: Choppiness no está definido y no hay "
                         "señales.")
        return Analysis(
            overlays=self._trend_overlays(df, p, fast_ma, slow_ma, chop, er, vol_pct, cross,
                                          conds, signals, trend_ema, adx),
            panes=(self._regime_pane(p),),
            panel=self._trend_panel(df, p, last, fast_ma, slow_ma, atr, chop, er, vol_pct,
                                    cross, trend_ema, adx),
            checklist=self._trend_checklist(p, last, fast_ma, slow_ma, conds, chop, er,
                                            vol_pct, trend_ema, adx, c),
            signals=signals, notes=notes,
        )

    # ------------------------------------------------------------------ pieces
    def _regime_pane(self, p: Params) -> PaneSpec:
        mode, vol_min = p.get_str("range_filter"), p.get_float("vol_min_pct")
        if mode == "chop":
            title, lines = "Filtro: Choppiness(14)", [(p.get_float("chop_max"), "CHOP máx.")]
        elif mode == "er":
            title, lines = "Filtro: ER×100", [(p.get_float("er_min") * 100, "ER mín.")]
        else:
            title = f"Régimen: ADX({ADX_PERIOD})"
            lines = [(p.get_float("adx_min"), "ADX mín.")]
        if vol_min > 0:
            lines.append((vol_min, "ATR pct. mín."))
        return PaneSpec(id="regime", title=title + " y percentil de ATR", fixed_range=(0, 100),
                        ref_lines=tuple(RefLine(value=v, label=lbl, role="warn")
                                        for v, lbl in lines))

    def _trend_overlays(
        self, df: pd.DataFrame, p: Params, fast_ma: pd.Series, slow_ma: pd.Series,
        chop: pd.Series, er: pd.Series, vol_pct: pd.Series, cross: pd.Series,
        conds: dict[Side, dict[str, pd.Series]], signals: list[Signal],
        trend_ema: pd.Series | None,
        adx: pd.Series | None,
    ) -> list[Overlay]:
        """Los del padre, con los cruces descartados por la tendencia también marcados, la
        línea del ER oculta con el filtro ADX, la EMA de tendencia y el ADX."""
        # el padre marca como descartado el cruce que no pasa "regime" y "vol": se le pasa
        # el régimen ya combinado con la tendencia (solo para los marcadores)
        marked: dict[Side, dict[str, pd.Series]] = {
            side: {**cs, "regime": cs["regime"] & cs["trend"]} if "trend" in cs else cs
            for side, cs in conds.items()}
        out = self._overlays(df, p, fast_ma, slow_ma, chop, er, vol_pct, cross, marked,
                             signals)
        if adx is not None:
            out = [replace(o, visible=False) if isinstance(o, Line) and o.id == "er" else o
                   for o in out]
            out.append(kit.line("adx", f"ADX({ADX_PERIOD})", adx, pane="regime",
                                role="primary", decimals=2))
        if trend_ema is not None:
            out.insert(2, kit.line("trend_ma", f"EMA {p.get_int('trend_ma')} (tendencia)",
                                   trend_ema, role="tertiary", width=2))
        return out

    def _trend_panel(
        self, df: pd.DataFrame, p: Params, i: int, fast_ma: pd.Series, slow_ma: pd.Series,
        atr: pd.Series, chop: pd.Series, er: pd.Series, vol_pct: pd.Series, cross: pd.Series,
        trend_ema: pd.Series | None, adx: pd.Series | None,
    ) -> list[PanelItem]:
        items = self._panel(df, p, i, fast_ma, slow_ma, atr, chop, er, vol_pct, cross)
        if adx is not None:
            # el padre avisa del ER bajo cuando el filtro no es chop: con ADX no aplica
            items = [replace(it, tone="neutral") if it.label == "Efficiency ratio" else it
                     for it in items]
            ax, adx_min = kit.at(adx, i), p.get_float("adx_min")
            items.append(kit.item(
                "Régimen", f"ADX({ADX_PERIOD})", ax, "float",
                ("tendencia fuerte" if ax >= 25 else "tendencia débil o rango")
                if np.isfinite(ax) else "sin datos",
                "warn" if not ax >= adx_min else "neutral"))
        if trend_ema is not None:
            close, e, a = kit.at(df["close"], i), kit.at(trend_ema, i), kit.at(atr, i)
            dist = kit.div(close - e, a)
            tone: Tone = kit.tone_of(close - e) if np.isfinite(e) else "neutral"
            if np.isfinite(dist):
                where = "sobre" if dist > 0 else "bajo" if dist < 0 else "en"
                reading = (f"cierre {where} la EMA a {fnum(abs(dist), 2)} ATR: "
                           + ("solo largos" if dist > 0 else "solo cortos" if dist < 0
                              else "sin lado"))
            else:
                reading = "sin datos (calentamiento)"
            items.insert(5, kit.item("Medias", f"EMA {p.get_int('trend_ma')} (tendencia)", e,
                                     "price", reading, tone))
        return items

    def _trend_checklist(
        self, p: Params, i: int, fast_ma: pd.Series, slow_ma: pd.Series,
        conds: dict[Side, dict[str, pd.Series]], chop: pd.Series, er: pd.Series,
        vol_pct: pd.Series, trend_ema: pd.Series | None, adx: pd.Series | None,
        close: pd.Series,
    ) -> list[CheckItem]:
        side: Side = "long" if kit.at(fast_ma, i) >= kit.at(slow_ma, i) else "short"
        cs = {name: bool(series.fillna(False).iat[i]) for name, series in conds[side].items()}
        up = side == "long"
        kind = p.get_str("ma_type").upper()
        items = [
            kit.check(f"{kind} {p.get_int('fast')} cruza {'sobre' if up else 'bajo'} la "
                      f"{p.get_int('slow')} en esta vela", cs["cross"],
                      f"evaluado para {'largos' if up else 'cortos'}"),
        ]
        if trend_ema is not None:
            items.append(kit.check(
                f"Cierre {'sobre' if up else 'bajo'} la EMA {p.get_int('trend_ma')}",
                cs["trend"], f"cierre {fnum(kit.at(close, i))}, EMA "
                             f"{fnum(kit.at(trend_ema, i))}"))
        mode = p.get_str("range_filter")
        if mode == "chop":
            items.append(kit.check(f"Choppiness ≤ {fnum(p.get_float('chop_max'), 0)}",
                                   cs["regime"], f"CHOP = {fnum(kit.at(chop, i), 1)}"))
        elif mode == "er":
            items.append(kit.check(f"Efficiency ratio ≥ {fnum(p.get_float('er_min'))}",
                                   cs["regime"], f"ER = {fnum(kit.at(er, i))}"))
        else:
            assert adx is not None
            items.append(kit.check(f"ADX({ADX_PERIOD}) ≥ {fnum(p.get_float('adx_min'), 0)}",
                                   cs["regime"], f"ADX = {fnum(kit.at(adx, i), 1)}"))
        if p.get_float("vol_min_pct") > 0:
            items.append(kit.check(
                f"ATR en el percentil ≥ {fnum(p.get_float('vol_min_pct'), 0)}", cs["vol"],
                f"percentil = {fnum(kit.at(vol_pct, i), 0)}"))
        return items
