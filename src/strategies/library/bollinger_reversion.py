"""T09 — Reversión a la media con Bollinger: cierre fuera de la banda y vuelta dentro, en rango.

Reglas (largo; el corto es el espejo), evaluadas al cierre de la vela ``t``:

1. Excursión: la vela ``t-1`` cerró bajo la banda inferior (``%B < 0``) y no es parte de
   una "caminata" por la banda (menos de ``walk_max`` cierres fuera seguidos).
2. Rechazo: la vela ``t`` cierra de nuevo dentro de la banda y aún bajo la media.
3. Régimen de rango: ADX(14) ``< adx_max``, choppiness ``> chop_min`` (0 desactiva) y el
   ancho de banda sin expansión sostenida (``bw_expand_bars`` velas seguidas subiendo
   bloquean; 0 desactiva).
4. Confirmación opcional: RSI(14) por debajo de ``rsi_level`` (o StochRSI < 20) en la
   vela de excursión o en la de rechazo.

Entrada a mercado al cierre. Stop bajo el mínimo de las 3 últimas velas menos
``stop_pad_atr`` ATR. T1 = media (SMA del periodo); T2 = banda opuesta.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from momentum import stoch_rsi
from strategies import kit
from strategies.base import Strategy, register
from strategies.params import ParamSpec, Params
from strategies.plan import StopRules, make_signal
from strategies.text import fnum, fpct
from strategies.types import (
    Analysis,
    CheckItem,
    Marker,
    Overlay,
    PanelItem,
    PaneSpec,
    RefLine,
    Side,
    Signal,
    StrategyContext,
    Tone,
    Zone,
)
from volatility import bollinger_bands, choppiness_index

ADX_PERIOD = 14
ATR_PERIOD = 14
RSI_PERIOD = 14
CHOP_PERIOD = 14
EXCURSION_BARS = 3
STOCH_LEVEL = 20.0
MIN_ZONE_BARS = 3
ZONE_MERGE_GAP = 2


@register
class BollingerReversion(Strategy):
    id = "bollinger_reversion"
    name = "Reversión Bollinger en rango"
    summary = "Opera la vuelta a la media tras un cierre fuera de la banda, solo en régimen de rango."
    description = (
        "Con (20, 2σ) el precio tiende a volver a la media tras cerrar fuera de la banda "
        "cuando el mercado está en rango. Se entra en la vela que cierra de nuevo dentro "
        "de la banda (la anterior cerró fuera), solo si ADX es bajo y el ancho de banda no "
        "se expande, con confirmación opcional de RSI o StochRSI. Objetivos: la media (T1) "
        "y la banda opuesta (T2). Un toque de banda no es señal por sí mismo. NO usar en "
        "tendencia (el precio 'camina' por la banda y las pérdidas son grandes), tras un "
        "squeeze (la compresión suele terminar en expansión) ni con noticias: las bandas "
        "contienen solo un 85-90 % de los precios, no el 95 % teórico."
    )
    category = "mean_reversion"
    recommended_tfs = ("3m", "5m", "15m")
    min_bars = 60
    evidence = "mixta"
    evidence_note = (
        "Lento et al. (2007): sin ventaja consistente frente a comprar y mantener, aunque "
        "una variante contrarian dio retornos positivos en varios mercados; sin evidencia "
        "intradía neta de costes en perpetuos."
    )
    param_specs = (
        ParamSpec(name="bb_period", label="Periodo de las bandas", kind="int", default=20,
                  min=5, max=100, group="Bandas",
                  description="Velas de la media y la desviación típica de Bollinger."),
        ParamSpec(name="bb_k", label="Anchura (σ)", kind="float", default=2.0, min=1.0,
                  max=4.0, step=0.1, group="Bandas",
                  description="Desviaciones típicas de cada banda (2.0 estándar)."),
        ParamSpec(name="walk_max", label="Cierres fuera que descartan", kind="int", default=3,
                  min=1, max=10, group="Señal",
                  description="Si la excursión ya lleva estos cierres fuera seguidos, el "
                              "precio 'camina' por la banda: no se opera."),
        ParamSpec(name="adx_max", label="ADX máximo", kind="float", default=25.0, min=0.0,
                  max=60.0, step=1.0, group="Régimen",
                  description="Solo con ADX(14) por debajo (rango); 0 desactiva."),
        ParamSpec(name="chop_min", label="Choppiness mínimo", kind="float", default=0.0,
                  min=0.0, max=100.0, step=1.0, group="Régimen", advanced=True,
                  description="Solo con el Choppiness Index(14) por encima (61.8 = lateral "
                              "claro); 0 desactiva."),
        ParamSpec(name="bw_expand_bars", label="Velas de expansión que bloquean", kind="int",
                  default=3, min=0, max=20, group="Régimen", advanced=True,
                  description="No entra si el ancho de banda lleva este número de velas "
                              "seguidas creciendo; 0 desactiva."),
        ParamSpec(name="confirm", label="Confirmación", kind="choice", default="none",
                  choices=("none", "rsi", "stochrsi"),
                  choice_labels=("Ninguna", "RSI(14) en extremo", "StochRSI en extremo"),
                  group="Señal",
                  description="Oscilador en extremo en la vela de excursión o en la de rechazo."),
        ParamSpec(name="rsi_level", label="Umbral del RSI", kind="float", default=35.0,
                  min=10.0, max=50.0, step=1.0, group="Señal",
                  description="Largo si el RSI(14) estuvo por debajo; corto si superó 100 "
                              "menos este valor. El StochRSI usa 20 / 80."),
        ParamSpec(name="stop_pad_atr", label="Margen del stop (ATR)", kind="float",
                  default=0.25, min=0.0, max=2.0, step=0.05, group="Gestión",
                  description="Margen más allá del extremo de la excursión."),
        ParamSpec(name="min_stop_atr", label="Stop mínimo (ATR)", kind="float", default=0.5,
                  min=0.0, max=3.0, step=0.1, group="Gestión", advanced=True,
                  description="Un stop más estrecho se amplía hasta aquí."),
        ParamSpec(name="max_stop_atr", label="Stop máximo (ATR)", kind="float", default=3.0,
                  min=0.5, max=10.0, step=0.1, group="Gestión", advanced=True,
                  description="Un stop más ancho descarta la operación."),
        ParamSpec(name="t2_band", label="T2 en la banda opuesta", kind="bool", default=True,
                  group="Gestión", description="Segundo objetivo en la banda del lado contrario."),
        ParamSpec(name="min_rr", label="R:R mínimo a T1", kind="float", default=1.0,
                  min=0.0, max=5.0, step=0.1, group="Gestión",
                  description="Descarta la señal si la media queda demasiado cerca; 0 desactiva."),
        ParamSpec(name="max_hold_bars", label="Duración máxima (velas)", kind="int",
                  default=24, min=1, max=1000, group="Gestión", advanced=True,
                  description="Salida por tiempo si no se alcanza stop ni objetivo."),
        ParamSpec(name="max_cost_r", label="Coste máximo (R)", kind="float", default=0.35,
                  min=0.05, max=2.0, step=0.05, group="Gestión", advanced=True,
                  description="Por encima de este coste ida y vuelta en R el plan no es viable."),
    )

    def check_params(self, params: Params) -> None:
        if params.get_float("min_stop_atr") > params.get_float("max_stop_atr"):
            raise ValueError("el stop mínimo no puede superar al máximo")

    book_exit_rule = ("largo: cierre en o por encima de la banda media (SMA de bb_period); "
                      "corto: en o por debajo (vuelta a la media)")

    def book_exit(self, df: pd.DataFrame, params: Params,
                  ctx: StrategyContext) -> dict[Side, pd.Series] | None:
        """Reversion complete: a long exits on a close at or above the middle band (the SMA
        of ``bb_period``), a short on a close at or below it."""
        c = df["close"]
        mid = bollinger_bands(c, params.get_int("bb_period"), params.get_float("bb_k")).middle
        return kit.book_sides(df, c >= mid, c <= mid)

    def warmup_bars(self, params: Params) -> int:
        return max(2 * ADX_PERIOD + 1, params.get_int("bb_period") + 2, ATR_PERIOD + 1,
                   2 * RSI_PERIOD + 1) + 1

    def history_bars(self, params: Params, tf_minutes: int) -> int:
        """El ADX y el ATR de Wilder asentados: con menos, una señal con el ADX cerca de su
        umbral aparece o no según cuánta historia se cargue."""
        return max(super().history_bars(params, tf_minutes),
                   kit.wilder_bars(max(ADX_PERIOD, ATR_PERIOD)))

    def compute(self, df: pd.DataFrame, params: Params, ctx: StrategyContext) -> Analysis:
        p = params
        c = df["close"]
        bb = bollinger_bands(c, p.get_int("bb_period"), p.get_float("bb_k"))
        upper, lower, mid, pctb, width = bb.upper, bb.lower, bb.middle, bb.pct_b, bb.bandwidth
        atr = kit.safe_atr(df, ATR_PERIOD)
        adx = kit.safe_adx(df, ADX_PERIOD)
        chop = self._chop(df)
        osc, osc_kind = self._oscillator(c, p)

        outside_low = (pctb < 0).fillna(False).to_numpy(dtype=bool)
        outside_up = (pctb > 1).fillna(False).to_numpy(dtype=bool)
        walk_low = pd.Series(kit.run_length(outside_low), index=df.index)
        walk_up = pd.Series(kit.run_length(outside_up), index=df.index)
        expanding = (width.diff() > 0).fillna(False).to_numpy(dtype=bool)
        expand_run = pd.Series(kit.run_length(expanding), index=df.index)

        regime = self._regime(df, p, adx, chop, expand_run)
        walk_max = p.get_int("walk_max")
        prev_c, prev_lower, prev_upper = c.shift(1), lower.shift(1), upper.shift(1)
        conds: dict[Side, dict[str, pd.Series]] = {
            "long": {
                **regime,
                "excursion": (prev_c < prev_lower) & (walk_low.shift(1) < walk_max),
                "reclaim": (c > lower) & (c < mid),
                "confirm": self._confirm(df, p, osc, osc_kind, "long"),
            },
            "short": {
                **regime,
                "excursion": (prev_c > prev_upper) & (walk_up.shift(1) < walk_max),
                "reclaim": (c < upper) & (c > mid),
                "confirm": self._confirm(df, p, osc, osc_kind, "short"),
            },
        }
        signals = self._signals(df, p, ctx, conds, atr, mid, upper, lower)

        last = kit.last_closed_pos(df)
        assert last is not None  # analyze guarantees enough closed bars
        notes: list[str] = []
        if p.get_float("adx_max") <= 0 and p.get_float("chop_min") <= 0 \
                and p.get_int("bw_expand_bars") <= 0:
            notes.append("Sin filtros de régimen: la estrategia opera también en tendencia.")
        return Analysis(
            overlays=self._overlays(df, p, upper, lower, mid, pctb, adx, chop, osc, osc_kind,
                                    regime, outside_low | outside_up, signals),
            panes=self._panes(p, osc_kind),
            panel=self._panel(df, p, last, pctb, width, mid, adx, chop, osc, osc_kind,
                              expand_run, walk_low, walk_up, atr),
            checklist=self._checklist(df, p, last, conds, pctb, adx, chop, osc, osc_kind,
                                      expand_run),
            signals=signals, notes=notes,
        )

    # ------------------------------------------------------------------ pieces
    def _chop(self, df: pd.DataFrame) -> pd.Series:
        if len(df) < CHOP_PERIOD + 1:
            return pd.Series(np.nan, index=df.index, dtype=np.float64)
        with np.errstate(invalid="ignore", divide="ignore"):
            return choppiness_index(df["high"], df["low"], df["close"], CHOP_PERIOD)

    def _oscillator(self, c: pd.Series, p: Params) -> tuple[pd.Series | None, str]:
        kind = p.get_str("confirm")
        if kind == "rsi":
            return kit.safe_rsi(c, RSI_PERIOD), kind
        if kind == "stochrsi":
            if len(c) < 3 * RSI_PERIOD:
                return pd.Series(np.nan, index=c.index, dtype=np.float64), kind
            with np.errstate(invalid="ignore", divide="ignore"):
                return stoch_rsi(c, RSI_PERIOD, RSI_PERIOD, 3, 3).k, kind
        return None, "none"

    def _regime(
        self, df: pd.DataFrame, p: Params, adx: pd.Series, chop: pd.Series,
        expand_run: pd.Series,
    ) -> dict[str, pd.Series]:
        adx_max, chop_min = p.get_float("adx_max"), p.get_float("chop_min")
        bw_bars = p.get_int("bw_expand_bars")
        yes = pd.Series(True, index=df.index)
        return {
            "adx": (adx < adx_max) if adx_max > 0 else yes,
            "chop": (chop > chop_min) if chop_min > 0 else yes,
            "bw": (expand_run < bw_bars) if bw_bars > 0 else yes,
        }

    def _confirm(self, df: pd.DataFrame, p: Params, osc: pd.Series | None, kind: str,
                 side: Side) -> pd.Series:
        if osc is None:
            return pd.Series(True, index=df.index)
        lvl = p.get_float("rsi_level") if kind == "rsi" else STOCH_LEVEL
        # extremo en la vela de excursión (t-1) o en la de rechazo (t)
        if side == "long":
            return (osc < lvl) | (osc.shift(1) < lvl)
        return (osc > 100.0 - lvl) | (osc.shift(1) > 100.0 - lvl)

    def _signals(
        self, df: pd.DataFrame, p: Params, ctx: StrategyContext,
        conds: dict[Side, dict[str, pd.Series]], atr: pd.Series, mid: pd.Series,
        upper: pd.Series, lower: pd.Series,
    ) -> list[Signal]:
        rules = StopRules(min_atr=p.get_float("min_stop_atr"),
                          max_atr=p.get_float("max_stop_atr"),
                          max_cost_r=p.get_float("max_cost_r"))
        pad, k = p.get_float("stop_pad_atr"), p.get_float("bb_k")
        closed = kit.closed_mask(df)
        lows = df["low"].to_numpy(dtype=np.float64)
        highs = df["high"].to_numpy(dtype=np.float64)
        out: list[Signal] = []
        for side in ("long", "short"):
            mask = closed.copy()
            for cond in conds[side].values():
                mask &= cond.fillna(False).to_numpy(dtype=bool)
            for pos in np.flatnonzero(mask).tolist():
                a, m = kit.at(atr, pos), kit.at(mid, pos)
                win = slice(max(0, pos - EXCURSION_BARS + 1), pos + 1)
                if side == "long":
                    stop = float(np.nanmin(lows[win])) - pad * a
                    t2 = kit.at(upper, pos) if p.get_bool("t2_band") else None
                    where = "inferior"
                else:
                    stop = float(np.nanmax(highs[win])) + pad * a
                    t2 = kit.at(lower, pos) if p.get_bool("t2_band") else None
                    where = "superior"
                res = make_signal(
                    df, pos, ctx, side=side, stop=stop, target=m, target2=t2, atr=a,
                    rules=rules, min_rr=p.get_float("min_rr") or None, promote_t2=True,
                    max_hold_bars=p.get_int("max_hold_bars"),
                    reason=f"Cierre de vuelta dentro de la banda {where} ({fnum(k, 1)}σ) tras "
                           "una excursión, en régimen de rango",
                    tags=("mean_reversion", "bollinger"),
                    invalidation="Se invalida si el precio toca el stop o la media antes de "
                                 "ejecutar, o si el ancho de banda se expande en tendencia.",
                )
                if isinstance(res, Signal):
                    out.append(res)
        return out

    def _panes(self, p: Params, osc_kind: str) -> tuple[PaneSpec, ...]:
        adx_max, chop_min = p.get_float("adx_max"), p.get_float("chop_min")
        refs = tuple(RefLine(value=v, label=lbl, role="warn") for v, lbl in
                     ((adx_max, "ADX máx."), (chop_min, "Chop mín.")) if v > 0)
        panes = [
            PaneSpec(id="pctb", title="%B de Bollinger", ref_lines=(
                RefLine(value=1.0, label="banda sup.", role="warn"),
                RefLine(value=0.5, label="media"),
                RefLine(value=0.0, label="banda inf.", role="warn"))),
            PaneSpec(id="regime", title="Régimen: ADX(14) y Choppiness(14)",
                     fixed_range=(0, 100), ref_lines=refs),
        ]
        if osc_kind == "rsi":
            lvl = p.get_float("rsi_level")
            panes.append(PaneSpec(id="confirm", title="RSI(14) de confirmación",
                                  fixed_range=(0, 100), ref_lines=(
                                      RefLine(value=100.0 - lvl, role="warn"),
                                      RefLine(value=lvl, role="warn"))))
        elif osc_kind == "stochrsi":
            panes.append(PaneSpec(id="confirm", title="StochRSI %K de confirmación",
                                  fixed_range=(0, 100), ref_lines=(
                                      RefLine(value=100.0 - STOCH_LEVEL, role="warn"),
                                      RefLine(value=STOCH_LEVEL, role="warn"))))
        return tuple(panes)

    def _overlays(
        self, df: pd.DataFrame, p: Params, upper: pd.Series, lower: pd.Series, mid: pd.Series,
        pctb: pd.Series, adx: pd.Series, chop: pd.Series, osc: pd.Series | None,
        osc_kind: str, regime: dict[str, pd.Series], outside: NDArray[np.bool_],
        signals: list[Signal],
    ) -> list[Overlay]:
        n, k = p.get_int("bb_period"), p.get_float("bb_k")
        times = kit.times_of(df)
        ok = np.ones(len(df), dtype=bool)
        for cond in regime.values():
            ok &= cond.fillna(True).to_numpy(dtype=bool)
        known = np.isfinite(adx.to_numpy(dtype=np.float64))
        top, bottom = float(df["high"].max()), float(df["low"].min())
        zones = [
            Zone(t0=int(times[s]), t1=None if e == len(df) - 1 else int(times[e]), top=top,
                 bottom=bottom, label="Régimen no lateral")
            for s, e in kit.true_runs(~ok & known, min_len=MIN_ZONE_BARS,
                                      merge_gap=ZONE_MERGE_GAP)
        ]
        pb = pctb.to_numpy(dtype=np.float64)
        excursions = [
            Marker(time=int(times[i]), position="above" if pb[i] > 1 else "below",
                   shape="circle", role="warn")
            for i in np.flatnonzero(outside).tolist()
        ]
        out: list[Overlay] = [
            kit.zones("regime_block", "Filtro de régimen bloquea (tendencia / expansión)",
                      zones, role="muted"),
            kit.band("bb", f"Bollinger ({n}, {fnum(k, 1)}σ)", upper, lower, role="secondary",
                     fill=True),
            kit.line("bb_mid", f"Media SMA {n} (T1)", mid, role="primary", width=2),
            kit.markers("excursions", "Cierres fuera de la banda", excursions, role="warn",
                        visible=False),
            kit.signal_markers(signals),
            kit.line("pctb", "%B", pctb, pane="pctb", role="tertiary", decimals=3),
            kit.line("adx", f"ADX({ADX_PERIOD})", adx, pane="regime", role="primary",
                     decimals=2),
            kit.line("chop", f"Choppiness({CHOP_PERIOD})", chop, pane="regime",
                     role="secondary", decimals=2,
                     visible=p.get_float("chop_min") > 0),
        ]
        if osc is not None:
            label = f"RSI({RSI_PERIOD})" if osc_kind == "rsi" else "StochRSI %K"
            out.append(kit.line("confirm_osc", label, osc, pane="confirm", role="primary",
                                decimals=2))
        return out

    def _panel(
        self, df: pd.DataFrame, p: Params, i: int, pctb: pd.Series, width: pd.Series,
        mid: pd.Series, adx: pd.Series, chop: pd.Series, osc: pd.Series | None, osc_kind: str,
        expand_run: pd.Series, walk_low: pd.Series, walk_up: pd.Series, atr: pd.Series,
    ) -> list[PanelItem]:
        close = kit.at(df["close"], i)
        pb, w, m = kit.at(pctb, i), kit.at(width, i) * 100, kit.at(mid, i)
        ax, ch, a = kit.at(adx, i), kit.at(chop, i), kit.at(atr, i)
        run, wk = int(kit.at(expand_run, i) or 0), int(max(kit.at(walk_low, i),
                                                           kit.at(walk_up, i)) or 0)
        pb_tone: Tone = "neutral"
        if not np.isfinite(pb):
            pb_read = "sin datos suficientes"
        elif pb < 0:
            pb_read, pb_tone = "cierre bajo la banda inferior", "bull"
        elif pb > 1:
            pb_read, pb_tone = "cierre sobre la banda superior", "bear"
        else:
            pb_read = f"dentro de las bandas, en su mitad {'alta' if pb >= 0.5 else 'baja'}"
        items = [
            kit.item("Bandas", "%B", pb, "ratio", pb_read, pb_tone),
            kit.item("Bandas", f"Media SMA {p.get_int('bb_period')}", m, "price",
                     f"cierre {fnum(kit.div(close - m, a))} ATR "
                     f"{'sobre' if close >= m else 'bajo'} la media"
                     if np.isfinite(kit.div(close - m, a)) else "sin datos suficientes"),
            kit.item("Bandas", "Ancho de banda", w, "pct",
                     "bandas en expansión sostenida" if run >= max(p.get_int("bw_expand_bars"), 2)
                     else "bandas estables o comprimiéndose"),
            kit.item("Régimen", f"ADX({ADX_PERIOD})", ax, "float",
                     "lateral" if ax < 20 else "tendencia fuerte" if ax > 25 else "zona gris",
                     "warn" if p.get_float("adx_max") > 0 and ax >= p.get_float("adx_max")
                     else "neutral"),
            kit.item("Régimen", f"Choppiness({CHOP_PERIOD})", ch, "float",
                     "mercado lateral" if ch > 61.8 else "mercado direccional" if ch < 38.2
                     else "zona intermedia",
                     "warn" if p.get_float("chop_min") > 0 and ch <= p.get_float("chop_min")
                     else "neutral"),
            kit.item("Régimen", "Velas de expansión de banda", run, "int",
                     f"el ancho lleva {run} velas seguidas creciendo",
                     "warn" if p.get_int("bw_expand_bars") > 0
                     and run >= p.get_int("bw_expand_bars") else "neutral"),
            kit.item("Señal", "Cierres fuera seguidos", wk, "int",
                     "el precio camina por la banda" if wk >= p.get_int("walk_max")
                     else "sin caminata por la banda",
                     "warn" if wk >= p.get_int("walk_max") else "neutral"),
        ]
        if osc is not None:
            v = kit.at(osc, i)
            low_lvl = p.get_float("rsi_level") if osc_kind == "rsi" else STOCH_LEVEL
            name = f"RSI({RSI_PERIOD})" if osc_kind == "rsi" else "StochRSI %K"
            items.append(kit.item(
                "Confirmación", name, v, "float",
                "sobreventa" if v < low_lvl else "sobrecompra" if v > 100 - low_lvl
                else "sin extremo",
                "bull" if v < low_lvl else "bear" if v > 100 - low_lvl else "neutral"))
        items.append(kit.item("Volatilidad", f"ATR({ATR_PERIOD})", a, "price",
                              f"{fpct(kit.div(a, close) * 100, 3)} del precio"))
        return items

    def _checklist(
        self, df: pd.DataFrame, p: Params, i: int, conds: dict[Side, dict[str, pd.Series]],
        pctb: pd.Series, adx: pd.Series, chop: pd.Series, osc: pd.Series | None,
        osc_kind: str, expand_run: pd.Series,
    ) -> list[CheckItem]:
        prev_pb, pb = kit.at(pctb, i - 1), kit.at(pctb, i)
        if np.isfinite(prev_pb) and prev_pb > 1:
            side: Side = "short"
        elif np.isfinite(prev_pb) and prev_pb < 0:
            side = "long"
        else:
            side = "short" if np.isfinite(pb) and pb > 0.5 else "long"
        up = side == "long"
        cs = {name: bool(series.fillna(False).iat[i]) for name, series in conds[side].items()}
        band = "inferior" if up else "superior"
        items: list[CheckItem] = []
        regime_bits = []
        if p.get_float("adx_max") > 0:
            regime_bits.append(f"ADX = {fnum(kit.at(adx, i), 1)} (< {fnum(p.get_float('adx_max'), 0)})")
        if p.get_float("chop_min") > 0:
            regime_bits.append(f"Chop = {fnum(kit.at(chop, i), 1)} (> {fnum(p.get_float('chop_min'), 0)})")
        if regime_bits:
            items.append(kit.check("Régimen de rango", cs["adx"] and cs["chop"],
                                   "; ".join(regime_bits)))
        if p.get_int("bw_expand_bars") > 0:
            run = int(kit.at(expand_run, i) or 0)
            items.append(kit.check(
                f"Ancho de banda sin {p.get_int('bw_expand_bars')} velas de expansión seguidas",
                cs["bw"], f"{run} velas creciendo"))
        items += [
            kit.check(f"Vela previa cerró fuera de la banda {band}", cs["excursion"],
                      f"%B previo = {fnum(prev_pb)}; evaluado para "
                      f"{'largos' if up else 'cortos'}"),
            kit.check("Cierre de vuelta dentro de la banda, aún al lado de la media",
                      cs["reclaim"], f"%B actual = {fnum(pb)}"),
        ]
        if osc is not None:
            name = f"RSI({RSI_PERIOD})" if osc_kind == "rsi" else "StochRSI"
            items.append(kit.check(f"{name} en extremo en la excursión o el rechazo",
                                   cs["confirm"], f"{name} = {fnum(kit.at(osc, i), 1)}"))
        return items


# --------------------------------------------------------------------------- helpers
