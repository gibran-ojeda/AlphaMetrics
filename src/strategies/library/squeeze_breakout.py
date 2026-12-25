"""T08 — Ruptura del squeeze Bollinger / Keltner (TTM Squeeze de Carter).

Reglas (largo; el corto es el espejo), evaluadas al cierre de la vela ``t``:

1. Squeeze: las bandas de Bollinger (``bb_std`` σ) quedan dentro del canal de Keltner
   (``kc_mult`` ATR) durante al menos ``min_squeeze`` velas seguidas (``volatility.squeeze``).
2. Disparo: el squeeze se libera en la vela ``f`` (la compresión termina) y la entrada puede
   darse en ``f`` o en las ``fire_window - 1`` velas siguientes, si no vuelve a comprimirse.
3. Dirección: el histograma de momentum (regresión lineal) es positivo y, si se pide,
   creciente.
4. Confirmación (``confirm``): cierre por encima de la banda de Bollinger superior o por
   encima del máximo de las ``confirm_bars`` velas previas (Donchian corto).
5. Opcional: volumen relativo de la vela ``>= rvol_min`` (con volumen 0 o ausente no hay
   señales).

Entrada a mercado. Stop en la media de Keltner, en su banda opuesta o a ``stop_atr`` ATR
(con colchón de 0,25 ATR en los estructurales), dentro de ``[0,75; max_stop_atr]`` ATR.
Objetivo a ``rr`` R o a ``rr`` veces el ancho de la compresión. Cierre por tiempo a las
``max_hold_bars`` velas (Carter sitúa el movimiento en 8–10 velas). Una señal por disparo.
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from core.types import BollingerResult, KeltnerResult
from strategies import kit
from strategies.base import Strategy, register
from strategies.params import ParamSpec, Params
from strategies.plan import StopRules, make_signal
from strategies.text import fnum, fpct, fsigned
from strategies.types import (
    Analysis,
    CheckItem,
    Marker,
    Overlay,
    PanelItem,
    PaneSpec,
    RefLine,
    Role,
    Side,
    Signal,
    StrategyContext,
    Tone,
    Zone,
)
from structure import range_breakout
from volatility import bollinger_bands, keltner, squeeze
from volume import rvol_simple

MIN_STOP_ATR = 0.75
STOP_PAD_ATR = 0.25  # colchón de los stops estructurales
RVOL_PERIOD = 20

FloatArr = NDArray[np.float64]
BoolArr = NDArray[np.bool_]


@register
class SqueezeBreakout(Strategy):
    id = "squeeze_breakout"
    name = "Ruptura de squeeze (Bollinger dentro de Keltner)"
    summary = "Entra cuando una compresión prolongada de volatilidad se libera, a favor del momentum."
    description = (
        "Cuando las bandas de Bollinger se contraen dentro del canal de Keltner la volatilidad "
        "está comprimida y suele seguir una expansión. Tras al menos N velas comprimidas, se "
        "entra en el disparo (la compresión termina) en la dirección del histograma de "
        "momentum, exigiendo que el cierre rompa la banda de Bollinger o el máximo corto de "
        "Donchian. El stop va en la media o la banda de Keltner (o a un ATR fijo) y el "
        "objetivo es un R:R o la altura de la compresión. NO usar en mercados con volumen muy "
        "bajo, donde el squeeze dura horas y los disparos son falsos, ni cuando la compresión "
        "se resuelve contra el sesgo del TF superior; las rupturas falsas son habituales."
    )
    category = "breakout"
    recommended_tfs = ("5m", "15m", "30m", "1h")
    min_bars = 60
    evidence = "folclore"
    evidence_note = (
        "Fórmula documentada (StockCharts / John Carter); no se encontró validación "
        "independiente del TTM Squeeze, ni neta de costes en intradía."
    )
    param_specs = (
        ParamSpec(name="length", label="Periodo (Bollinger, Keltner, momentum)", kind="int",
                  default=20, min=10, max=50, group="Squeeze",
                  description="Velas de las bandas, del canal y de la regresión del momentum."),
        ParamSpec(name="bb_std", label="Bollinger (σ)", kind="float", default=2.0, min=1.0,
                  max=3.0, step=0.1, group="Squeeze",
                  description="Desviaciones típicas de las bandas de Bollinger."),
        ParamSpec(name="kc_mult", label="Keltner (ATR)", kind="float", default=1.5, min=0.5,
                  max=3.0, step=0.1, group="Squeeze",
                  description="Múltiplo de ATR del canal de Keltner (1.5 en la definición "
                              "original)."),
        ParamSpec(name="min_squeeze", label="Velas mínimas en squeeze", kind="int", default=6,
                  min=1, max=60, group="Señal",
                  description="Compresión mínima previa al disparo."),
        ParamSpec(name="fire_window", label="Ventana tras el disparo (velas)", kind="int",
                  default=3, min=1, max=10, group="Señal", advanced=True,
                  description="Velas, contando la del disparo, en las que aún se puede entrar "
                              "si se cumplen las condiciones y no vuelve el squeeze."),
        ParamSpec(name="need_accel", label="Momentum creciente", kind="bool", default=True,
                  group="Señal", advanced=True,
                  description="Exige que el histograma crezca en la dirección de la entrada."),
        ParamSpec(name="confirm", label="Confirmación de ruptura", kind="choice",
                  default="donchian", choices=("none", "bollinger", "donchian"),
                  choice_labels=("Ninguna", "Cierre fuera de Bollinger",
                                 "Cierre fuera del Donchian corto"), group="Señal",
                  description="Cierre fuera de la banda de Bollinger o del canal de Donchian "
                              "de las velas previas."),
        ParamSpec(name="confirm_bars", label="Donchian corto (velas)", kind="int", default=10,
                  min=3, max=50, group="Señal", advanced=True,
                  description="Velas previas del canal de Donchian de confirmación."),
        ParamSpec(name="rvol_min", label="RVOL mínimo de la vela", kind="float", default=0.0,
                  min=0.0, max=5.0, step=0.1, group="Filtros",
                  description="Volumen / media de las 20 velas previas; 0 desactiva el filtro."),
        ParamSpec(name="stop_mode", label="Stop", kind="choice", default="kc_mid",
                  choices=("kc_mid", "kc_band", "atr"),
                  choice_labels=("Media de Keltner", "Banda opuesta de Keltner", "ATR fijo"),
                  group="Gestión", description="Dónde va el stop de la operación."),
        ParamSpec(name="stop_atr", label="Stop por ATR", kind="float", default=1.5, min=0.5,
                  max=5.0, step=0.1, group="Gestión", advanced=True,
                  description="Distancia en ATR cuando el stop es de ATR fijo."),
        ParamSpec(name="max_stop_atr", label="Stop máximo (ATR)", kind="float", default=3.0,
                  min=1.0, max=10.0, step=0.1, group="Gestión", advanced=True,
                  description="Un stop más ancho descarta la operación."),
        ParamSpec(name="target_mode", label="Objetivo", kind="choice", default="rr",
                  choices=("rr", "width"),
                  choice_labels=("Múltiplo del riesgo (R)", "Altura de la compresión"),
                  group="Gestión",
                  description="R:R fijo o proyección del ancho de Bollinger de la compresión."),
        ParamSpec(name="rr", label="Múltiplo del objetivo", kind="float", default=2.0, min=0.5,
                  max=6.0, step=0.25, group="Gestión",
                  description="R (modo R) o veces la altura de la compresión (modo altura)."),
        ParamSpec(name="max_hold_bars", label="Duración máxima (velas)", kind="int",
                  default=12, min=1, max=200, group="Gestión", advanced=True,
                  description="Salida por tiempo (Carter: el movimiento dura 8–10 velas)."),
        ParamSpec(name="max_cost_r", label="Coste máximo (R)", kind="float", default=0.35,
                  min=0.05, max=2.0, step=0.05, group="Gestión", advanced=True,
                  description="Por encima de este coste ida y vuelta en R el plan no es viable."),
    )

    def warmup_bars(self, params: Params) -> int:
        return max(params.get_int("length"), params.get_int("confirm_bars"),
                   RVOL_PERIOD) + params.get_int("min_squeeze") + 2

    def history_bars(self, params: Params, tf_minutes: int) -> int:
        """El ATR de ``length`` velas asentado (decide cuándo hay compresión y el stop) ya al
        empezar la compresión que dispara la señal."""
        return max(super().history_bars(params, tf_minutes),
                   kit.wilder_bars(params.get_int("length"))
                   + params.get_int("min_squeeze") + params.get_int("fire_window"))

    # ------------------------------------------------------------------ compute
    def compute(self, df: pd.DataFrame, params: Params, ctx: StrategyContext) -> Analysis:
        p = params
        n = len(df)
        length, k_std, k_kc = p.get_int("length"), p.get_float("bb_std"), p.get_float("kc_mult")
        h, lo, c = df["high"], df["low"], df["close"]
        sq = squeeze(h, lo, c, bb_period=length, bb_std=k_std, kc_period=length, kc_mult=k_kc,
                     mom_period=length)
        bb = bollinger_bands(c, length, k_std)
        kc = keltner(h, lo, c, length, k_kc)
        atr = kit.safe_atr(df, length)
        brk = range_breakout(h, lo, c, period=p.get_int("confirm_bars"), confirm="close")
        vol = df["volume"]
        rvol = rvol_simple(vol.fillna(0.0), RVOL_PERIOD)

        on = sq.on.to_numpy(dtype=bool)
        fired = sq.fired.to_numpy(dtype=bool)
        bars = sq.bars_in_squeeze.to_numpy(dtype=np.int64)
        mom = sq.momentum.to_numpy(dtype=np.float64)
        close = c.to_numpy(dtype=np.float64)
        bb_up = bb.upper.to_numpy(dtype=np.float64)
        bb_dn = bb.lower.to_numpy(dtype=np.float64)
        rv = rvol.to_numpy(dtype=np.float64)
        prev_mom = np.concatenate(([np.nan], mom[:-1]))
        free = np.ones(n, dtype=bool)
        with np.errstate(invalid="ignore"):
            accel_up, accel_dn = mom > prev_mom, mom < prev_mom
            mom_up, mom_dn = mom > 0, mom < 0
            rvol_ok = (rv >= p.get_float("rvol_min")) if p.get_float("rvol_min") > 0 else free
            cf = p.get_str("confirm")
            if cf == "bollinger":
                out_up, out_dn = close > bb_up, close < bb_dn
            elif cf == "donchian":
                out_up = brk["break_up"].to_numpy(dtype=bool)
                out_dn = brk["break_down"].to_numpy(dtype=bool)
            else:
                out_up = out_dn = free
        need = p.get_bool("need_accel")
        conds: dict[Side, BoolArr] = {
            "long": mom_up & (accel_up if need else free) & out_up & rvol_ok,
            "short": mom_dn & (accel_dn if need else free) & out_dn & rvol_ok,
        }
        closed = kit.closed_mask(df)
        signals = self._signals(df, p, ctx, on, fired, bars, conds, closed, atr, kc.middle,
                                kc.lower, kc.upper, bb_up, bb_dn)

        last = kit.last_closed_pos(df)
        assert last is not None
        notes: list[str] = []
        if p.get_float("rvol_min") > 0 and not np.isfinite(rv).any():
            notes.append("Sin volumen utilizable: el filtro RVOL bloquea las señales "
                         "(ponlo a 0 para ignorarlo).")
        if not on.any():
            notes.append("No hay ningún squeeze en el tramo visible (mercado plano o "
                         "volatilidad siempre expandida).")
        accel_hist = np.where(np.isfinite(mom) & np.isfinite(prev_mom),
                              np.abs(mom) > np.abs(prev_mom), False)
        return Analysis(
            overlays=self._overlays(df, p, bb, kc, mom, accel_hist, on, signals),
            panes=(PaneSpec(id="momentum",
                            title="Momentum del squeeze (gris = pierde fuerza)",
                            ref_lines=(RefLine(value=0.0),)),),
            panel=self._panel(df, p, ctx, last, on, bars, mom, prev_mom, bb_up, bb_dn,
                              kc.upper.to_numpy(dtype=np.float64),
                              kc.lower.to_numpy(dtype=np.float64), atr, rv, brk, fired),
            checklist=self._checklist(p, last, on, fired, bars, mom, prev_mom, out_up, out_dn,
                                      rv),
            signals=signals, notes=notes,
        )

    # ------------------------------------------------------------------ pieces
    def _signals(
        self, df: pd.DataFrame, p: Params, ctx: StrategyContext, on: BoolArr, fired: BoolArr,
        bars: NDArray[np.int64], conds: dict[Side, BoolArr], closed: BoolArr, atr: pd.Series,
        kc_mid: pd.Series, kc_lo: pd.Series, kc_up: pd.Series, bb_up: FloatArr, bb_dn: FloatArr,
    ) -> list[Signal]:
        n = len(df)
        rules = StopRules(min_atr=MIN_STOP_ATR, max_atr=p.get_float("max_stop_atr"),
                          max_cost_r=p.get_float("max_cost_r"))
        window = p.get_int("fire_window")
        min_sq = p.get_int("min_squeeze")
        mid, klo, kup = (x.to_numpy(dtype=np.float64) for x in (kc_mid, kc_lo, kc_up))
        stop_mode, target_mode = p.get_str("stop_mode"), p.get_str("target_mode")
        rr, stop_atr = p.get_float("rr"), p.get_float("stop_atr")
        close = df["close"].to_numpy(dtype=np.float64)
        out: list[Signal] = []
        for f in np.flatnonzero(fired).tolist():
            if f == 0 or bars[f - 1] < min_sq:
                continue
            length = int(bars[f - 1])
            width = float(bb_up[f - 1] - bb_dn[f - 1])
            for t in range(f, min(f + window, n)):
                if t > f and on[t]:
                    break  # vuelve la compresión: el disparo queda cancelado
                if not closed[t]:
                    continue
                side: Side
                if conds["long"][t]:
                    side = "long"
                elif conds["short"][t]:
                    side = "short"
                else:
                    continue
                long = side == "long"
                sgn = 1.0 if long else -1.0
                a = kit.at(atr, t)
                if stop_mode == "kc_mid":
                    stop = mid[t] - sgn * STOP_PAD_ATR * a
                elif stop_mode == "kc_band":
                    stop = (klo[t] if long else kup[t]) - sgn * STOP_PAD_ATR * a
                else:
                    stop = close[t] - sgn * stop_atr * a
                target: float | None = None
                rr_arg: float | None = rr
                if target_mode == "width":
                    target, rr_arg = close[t] + sgn * rr * width, None
                word = "alcista" if long else "bajista"
                confirm_txt = {
                    "bollinger": ", con cierre fuera de la banda de Bollinger",
                    "donchian": f", con cierre fuera del Donchian({p.get_int('confirm_bars')})",
                    "none": "",
                }[p.get_str("confirm")]
                res = make_signal(
                    df, t, ctx, side=side, stop=stop, target=target, rr=rr_arg, atr=a,
                    rules=rules, max_hold_bars=p.get_int("max_hold_bars"),
                    reason=f"Squeeze de {length} velas liberado en sentido {word}, con "
                           f"momentum a favor{confirm_txt}",
                    tags=("breakout", "squeeze", "volatility"),
                    invalidation="Se invalida si el precio vuelve a cerrar dentro de la "
                                 "compresión, toca el stop o reaparece el squeeze antes de "
                                 "ejecutar.",
                )
                if isinstance(res, Signal):
                    out.append(res)
                    break
        return out

    def _overlays(
        self, df: pd.DataFrame, p: Params, bb: BollingerResult, kc: KeltnerResult,
        mom: FloatArr, accel: BoolArr, on: BoolArr, signals: Sequence[Signal],
    ) -> list[Overlay]:
        n = len(df)
        secs = kit.times_of(df)
        bb_u, bb_l = bb.upper, bb.lower
        kc_u, kc_l, kc_m = kc.upper, kc.lower, kc.middle
        min_sq = p.get_int("min_squeeze")
        bbu, bbl = bb_u.to_numpy(dtype=np.float64), bb_l.to_numpy(dtype=np.float64)
        zones: list[Zone] = []
        events: list[Marker] = []
        edges = np.flatnonzero(np.diff(np.concatenate(([0], on.astype(np.int8), [0]))))
        for s, e in zip(edges[0::2].tolist(), edges[1::2].tolist(), strict=True):
            last_on = e - 1  # posición de la última vela del tramo
            length = e - s
            if length < 2:
                continue
            qualified = length >= min_sq
            zones.append(Zone(
                t0=int(secs[s]), t1=None if last_on == n - 1 else int(secs[last_on]),
                top=float(np.nanmax(bbu[s:e])), bottom=float(np.nanmin(bbl[s:e])),
                label=f"Squeeze {length} velas", role="warn" if qualified else "muted"))
            if qualified:
                events.append(Marker(time=int(secs[s]), position="above", shape="circle",
                                     text="ON", role="warn"))
                if e < n:
                    events.append(Marker(time=int(secs[e]), position="above", shape="circle",
                                         text="OFF", role="neutral"))
        sign = np.sign(np.nan_to_num(mom))
        bar_roles: list[Role | None] = [
            ("bull" if sg > 0 else "bear") if ac else "muted"
            for sg, ac in zip(sign.tolist(), accel.tolist(), strict=True)
        ]
        dots = pd.Series(np.where(on, 0.0, np.nan), index=df.index)
        return [
            kit.zones("squeeze_zones", "Tramos en squeeze", zones, role="muted"),
            kit.band("bb", f"Bollinger ({p.get_int('length')}, {fnum(p.get_float('bb_std'), 1)}σ)",
                     bb_u, bb_l, role="secondary", fill=False, style="solid"),
            kit.band("kc", f"Keltner ({p.get_int('length')}, {fnum(p.get_float('kc_mult'), 1)} ATR)",
                     kc_u, kc_l, role="muted", fill=False, style="dashed"),
            kit.line("kc_mid", "Media de Keltner", kc_m, role="tertiary", style="dotted",
                     visible=False),
            kit.markers("squeeze_events", "Inicio y fin del squeeze", events, role="warn",
                        visible=False),
            kit.signal_markers(signals),
            kit.histogram("momentum", "Momentum (regresión lineal)", mom, pane="momentum",
                          bar_roles=bar_roles, decimals=4),
            kit.line("squeeze_dots", "Squeeze activo", dots, pane="momentum", role="warn",
                     width=3),
        ]

    def _panel(
        self, df: pd.DataFrame, p: Params, ctx: StrategyContext, i: int, on: BoolArr,
        bars: NDArray[np.int64], mom: FloatArr, prev_mom: FloatArr, bb_up: FloatArr,
        bb_dn: FloatArr, kc_up: FloatArr, kc_dn: FloatArr, atr: pd.Series, rv: FloatArr,
        brk: pd.DataFrame, fired: BoolArr,
    ) -> list[PanelItem]:
        close = float(df["close"].iat[i])
        a = kit.at(atr, i)
        min_sq = p.get_int("min_squeeze")
        recent = [j for j in range(max(0, i - p.get_int("fire_window") + 1), i + 1) if fired[j]]
        state_tone: Tone
        if on[i]:
            run = int(bars[i])
            state = f"en squeeze desde hace {run} velas"
            state_tone = "warn" if run >= min_sq else "neutral"
            reading = ("compresión madura: atento al disparo" if run >= min_sq
                       else f"faltan {min_sq - run} velas para la compresión mínima")
        elif recent:
            state, state_tone = f"squeeze liberado hace {i - recent[-1]} velas", "neutral"
            reading = f"el squeeze previo duró {int(bars[recent[-1] - 1])} velas"
        else:
            state, state_tone = "sin squeeze", "neutral"
            reading = "volatilidad expandida: sin compresión que operar"
        width_bb, width_kc = bb_up[i] - bb_dn[i], kc_up[i] - kc_dn[i]
        ratio = kit.div(width_bb, width_kc)
        m, pm = float(mom[i]), float(prev_mom[i])
        m_atr = kit.div(m, a)
        if np.isfinite(m) and np.isfinite(pm):
            strengthening = abs(m) > abs(pm)
            m_read = (f"{'alcista' if m > 0 else 'bajista'} y "
                      f"{'ganando' if strengthening else 'perdiendo'} fuerza")
        else:
            m_read = "sin datos suficientes"
        beyond = max(kit.div(close - bb_up[i], a), kit.div(bb_dn[i] - close, a))
        outside = bool(np.isfinite(beyond) and beyond > 0)
        upside = close >= (bb_up[i] + bb_dn[i]) / 2
        rvv = float(rv[i])
        up_ch = bool(brk["break_up"].iat[i])
        dn_ch = bool(brk["break_down"].iat[i])
        items = [
            kit.item("Squeeze", "Estado", state, "text", reading, state_tone),
            kit.item("Squeeze", "Velas en squeeze", int(bars[i]) if on[i] else 0, "int",
                     f"mínimo exigido: {min_sq}",
                     "warn" if on[i] and bars[i] >= min_sq else "neutral"),
            kit.item("Squeeze", "Ancho Bollinger / Keltner", ratio, "ratio",
                     "Bollinger más estrecho que Keltner: volatilidad comprimida" if ratio < 1
                     else "Bollinger más ancho que Keltner: volatilidad liberada",
                     "warn" if on[i] else "neutral"),
            kit.item("Squeeze", "Ancho de Bollinger", kit.div(width_bb, close) * 100, "pct",
                     f"las bandas miden {fpct(kit.div(width_bb, close) * 100, 3)} del precio"),
            kit.item("Momentum", "Momentum", m_atr, "atr", m_read,
                     kit.tone_of(m) if np.isfinite(m) else "neutral"),
            kit.item("Momentum", "Variación del momentum", kit.div(m - pm, a), "atr",
                     f"{fsigned(kit.div(m - pm, a))} ATR respecto a la vela previa",
                     kit.tone_of(m - pm) if np.isfinite(m - pm) else "neutral"),
            kit.item("Ruptura", "Cierre frente a Bollinger", beyond, "atr",
                     f"cierre {fnum(abs(beyond))} ATR {'fuera' if outside else 'dentro'} de la "
                     f"banda {'superior' if upside else 'inferior'}",
                     ("bull" if upside else "bear") if outside else "neutral"),
            kit.item("Ruptura", f"Donchian({p.get_int('confirm_bars')})",
                     "ruptura al alza" if up_ch else "ruptura a la baja" if dn_ch
                     else "dentro del canal", "text",
                     "cierre fuera del máximo / mínimo de las velas previas"
                     if (up_ch or dn_ch) else "sin ruptura del canal corto",
                     "bull" if up_ch else "bear" if dn_ch else "neutral"),
            kit.item("Volatilidad", f"ATR({p.get_int('length')})", a, "price",
                     f"{fpct(kit.div(a, close) * 100, 3)} del precio por vela"),
            kit.item("Volumen", "RVOL de la vela", rvv, "ratio",
                     "volumen por encima de la media" if rvv >= 1 else
                     "volumen por debajo de la media" if np.isfinite(rvv)
                     else "sin volumen utilizable",
                     "warn" if p.get_float("rvol_min") > 0 and np.isfinite(rvv)
                     and rvv < p.get_float("rvol_min") else "neutral"),
        ]
        return items

    def _checklist(
        self, p: Params, i: int, on: BoolArr, fired: BoolArr, bars: NDArray[np.int64],
        mom: FloatArr, prev_mom: FloatArr, out_up: BoolArr, out_dn: BoolArr, rv: FloatArr,
    ) -> list[CheckItem]:
        window = p.get_int("fire_window")
        min_sq = p.get_int("min_squeeze")
        recent = [j for j in range(max(1, i - window + 1), i + 1) if fired[j]]
        f = recent[-1] if recent else None
        run = int(bars[f - 1]) if f is not None else int(bars[i]) if on[i] else 0
        side: Side = "short" if np.isfinite(mom[i]) and mom[i] < 0 else "long"
        long = side == "long"
        items = [
            kit.check(f"Squeeze previo ≥ {min_sq} velas", run >= min_sq,
                      f"{run} velas" + (" (en curso)" if on[i] else "")),
            kit.check(f"Squeeze liberado en las últimas {window} velas", f is not None,
                      "la compresión terminó" if f is not None
                      else "sigue comprimido" if on[i] else "sin squeeze reciente"),
            kit.check(f"Momentum {'positivo' if long else 'negativo'}",
                      bool(np.isfinite(mom[i]) and (mom[i] > 0 if long else mom[i] < 0)),
                      f"evaluado para {'largos' if long else 'cortos'}"),
        ]
        if p.get_bool("need_accel"):
            ok = bool(np.isfinite(mom[i]) and np.isfinite(prev_mom[i])
                      and (mom[i] > prev_mom[i] if long else mom[i] < prev_mom[i]))
            items.append(kit.check("Momentum acelerando a favor", ok))
        cf = p.get_str("confirm")
        if cf != "none":
            items.append(kit.check(
                "Cierre fuera de la banda de Bollinger" if cf == "bollinger"
                else f"Cierre fuera del Donchian({p.get_int('confirm_bars')})",
                bool((out_up if long else out_dn)[i])))
        if p.get_float("rvol_min") > 0:
            items.append(kit.check(f"RVOL ≥ {fnum(p.get_float('rvol_min'), 1)}",
                                   bool(np.isfinite(rv[i]) and rv[i] >= p.get_float("rvol_min")),
                                   f"RVOL = {fnum(float(rv[i]), 2)}"))
        return items
