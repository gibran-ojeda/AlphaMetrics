"""T24 — Divergencias entre el precio y el RSI(14) (regulares y ocultas).

Reglas (largo = divergencia alcista; el corto es el espejo), evaluadas al cierre de la vela ``t``:

1. Pivotes de precio (mínimos con mecha, ``pivot_left``/``pivot_right`` velas) y RSI muestreado en
   esos mismos pivotes (``momentum.divergence``, publicada en la vela de confirmación).
   Regular = el precio hace un mínimo más bajo y el RSI uno más alto (giro). Oculta (opcional) = el
   precio un mínimo más alto y el RSI uno más bajo (continuación de la tendencia).
2. Zona (regulares): el RSI en el PRIMER pivote estaba en zona extrema (``<= rsi_zone``; en cortos
   ``>= 100 - rsi_zone``). 0 desactiva.
3. Régimen (regulares): ADX(14) ``< adx_max`` (las divergencias fallan en tendencias fuertes).
4. Tendencia (ocultas): el cierre está del lado correcto de la EMA 50 del TF superior
   (``tf * htf_mult``, construida desde ``base_1m``).
5. Gatillo: dentro de ``trigger_bars`` velas tras la confirmación, la primera vela a favor (cuerpo y
   cierre por encima del cierre anterior) sin que el precio haya roto el pivote.

Entrada a mercado. Stop más allá del pivote más ``stop_pad_atr`` ATR. T1 = EMA (o VWAP de sesión)
si queda a >= 1R, si no ``rr`` R.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from intraday import minutes_to_tf
from momentum import divergence
from strategies import kit
from strategies.base import Strategy, register
from strategies.params import ParamSpec, Params
from strategies.plan import StopRules, make_signal
from strategies.text import fnum, fpct, fsigned
from strategies.types import (
    Analysis,
    CheckItem,
    LineStyle,
    Overlay,
    PanelItem,
    PaneSpec,
    RefLine,
    Role,
    Side,
    Signal,
    StrategyContext,
    Tone,
)
from volatility import vwap_bands

ATR_PERIOD = 14
ADX_PERIOD = 14
HTF_EMA = 50  # EMA del TF superior para el filtro de tendencia de las ocultas
LOOKBACK = 20  # velas de la lectura «precio vs RSI» del panel
_FLAGS: tuple[tuple[str, str, Side, bool], ...] = (
    ("bullish_regular", "low", "long", False),
    ("bearish_regular", "high", "short", False),
    ("bullish_hidden", "low", "long", True),
    ("bearish_hidden", "high", "short", True),
)


@dataclass(frozen=True)
class Div:
    """Divergencia publicada en la vela ``t_conf`` entre los pivotes ``p0 < p1``."""

    side: Side
    hidden: bool
    t_conf: int
    p0: int
    p1: int
    zone_ok: bool


@register
class RsiDivergence(Strategy):
    id = "rsi_divergence"
    name = "Divergencia precio / RSI"
    summary = ("Opera el giro (o la continuación, con las ocultas) cuando el RSI no confirma el "
               "último extremo de precio.")
    description = (
        "Una divergencia regular aparece cuando el precio marca un mínimo más bajo y el RSI uno "
        "más alto (o el espejo en máximos): el impulso se agota. Se exige que el RSI estuviera "
        "en zona extrema en el primer pivote, que el ADX no indique tendencia fuerte y una vela "
        "a favor tras la confirmación; stop tras el pivote y objetivo en la EMA o el VWAP. Las "
        "divergencias ocultas (precio en mínimos más altos y RSI en mínimos más bajos) buscan la "
        "continuación y solo se operan a favor de la EMA 50 de un TF superior. NO usar en "
        "tendencias fuertes (el RSI puede divergir varias veces antes del giro real), con "
        "pivotes muy próximos ni en 1m, donde las comisiones dominan."
    )
    category = "mean_reversion"
    recommended_tfs = ("5m", "15m", "30m")
    session_based = True
    min_bars = 60
    evidence = "folclore"
    evidence_note = (
        "Definición documentada del RSI y de las divergencias (StockCharts), sin validación "
        "empírica independiente; las propias fuentes advierten que fallan en tendencias fuertes."
    )
    param_specs = (
        kit.anchor_param(),
        ParamSpec(name="rsi_period", label="Periodo RSI", kind="int", default=14, min=5,
                  max=30, group="RSI", description="Periodo del RSI de Wilder."),
        ParamSpec(name="pivot_left", label="Velas a la izquierda del pivote", kind="int",
                  default=3, min=1, max=10, group="Señal", advanced=True,
                  description="Velas que deben quedar por encima/debajo a la izquierda del "
                              "pivote de precio."),
        ParamSpec(name="pivot_right", label="Velas a la derecha (confirmación)", kind="int",
                  default=3, min=1, max=10, group="Señal",
                  description="Velas de confirmación del pivote: es también el retraso con el "
                              "que se conoce la divergencia."),
        ParamSpec(name="max_bars", label="Distancia máxima entre pivotes", kind="int",
                  default=40, min=5, max=200, group="Señal", advanced=True,
                  description="Velas máximas entre los dos pivotes de la divergencia."),
        ParamSpec(name="hidden", label="Incluir divergencias ocultas", kind="bool",
                  default=False, group="Señal",
                  description="Además de las regulares (giro), opera las ocultas "
                              "(continuación) a favor del TF superior."),
        ParamSpec(name="trigger_bars", label="Velas para el gatillo", kind="int", default=3,
                  min=0, max=10, group="Señal", advanced=True,
                  description="Velas tras la confirmación en las que se busca la primera vela "
                              "a favor; 0 exige que la propia vela de confirmación lo sea."),
        ParamSpec(name="rsi_zone", label="Zona extrema del RSI", kind="float", default=35.0,
                  min=0.0, max=50.0, step=1.0, group="Filtros",
                  description="Regulares: el RSI del primer pivote debe estar por debajo de "
                              "este valor (en cortos, por encima de 100 − valor); 0 desactiva."),
        ParamSpec(name="adx_max", label="ADX máximo (regulares)", kind="float", default=35.0,
                  min=0.0, max=60.0, step=1.0, group="Filtros",
                  description="Las divergencias regulares solo se operan con ADX(14) por "
                              "debajo; 0 desactiva."),
        ParamSpec(name="htf_mult", label="Multiplicador TF superior", kind="int", default=4,
                  min=2, max=24, group="Filtros", advanced=True,
                  description="TF superior = tf × multiplicador (5m × 4 = 20m); su EMA 50 "
                              "filtra las ocultas."),
        ParamSpec(name="target_mode", label="Objetivo T1", kind="choice", default="rr",
                  choices=("rr", "ema", "vwap"),
                  choice_labels=("R:R fijo", "EMA", "VWAP de sesión"), group="Gestión",
                  description="R:R fijo, o la EMA / el VWAP de sesión si quedan a ≥ 1R (si no, "
                              "R:R fijo)."),
        ParamSpec(name="ema_period", label="EMA objetivo", kind="int", default=21, min=5,
                  max=100, group="Gestión",
                  advanced=True, description="Periodo de la EMA objetivo."),
        ParamSpec(name="rr", label="R:R objetivo", kind="float", default=2.0, min=0.5,
                  max=10.0, step=0.1, group="Gestión", description="Múltiplo de R del T1."),
        ParamSpec(name="stop_pad_atr", label="Margen del stop (ATR)", kind="float",
                  default=0.25, min=0.0, max=2.0, step=0.05, group="Gestión", advanced=True,
                  description="Margen más allá del pivote de precio."),
        ParamSpec(name="min_stop_atr", label="Stop mínimo (ATR)", kind="float", default=1.0,
                  min=0.0, max=3.0, step=0.1, group="Gestión", advanced=True,
                  description="Un stop más estrecho se amplía hasta aquí."),
        ParamSpec(name="max_stop_atr", label="Stop máximo (ATR)", kind="float", default=3.0,
                  min=0.5, max=10.0, step=0.1, group="Gestión", advanced=True,
                  description="Un stop más ancho descarta la operación."),
        ParamSpec(name="max_hold_bars", label="Duración máxima (velas)", kind="int",
                  default=36, min=1, max=1000, group="Gestión", advanced=True,
                  description="Salida por tiempo si no se alcanza stop ni objetivo."),
        ParamSpec(name="max_cost_r", label="Coste máximo (R)", kind="float", default=0.35,
                  min=0.05, max=2.0, step=0.05, group="Gestión", advanced=True,
                  description="Por encima de este coste ida y vuelta en R el plan no es viable."),
    )

    def check_params(self, params: Params) -> None:
        if params.get_float("min_stop_atr") > params.get_float("max_stop_atr"):
            raise ValueError("el stop mínimo no puede superar al máximo")

    def warmup_bars(self, params: Params) -> int:
        return max(2 * ADX_PERIOD + 1, params.get_int("rsi_period") + 1,
                   params.get_int("ema_period"),
                   2 * (params.get_int("pivot_left") + params.get_int("pivot_right")) + 2) + 1

    def history_bars(self, params: Params, tf_minutes: int) -> int:
        # la sesión actual desde su ancla (VWAP del filtro), la EMA objetivo o el RSI asentado
        # ya en el primer pivote de la divergencia, que queda hasta ``max_bars`` velas antes del
        # segundo; las ocultas usan además la EMA del TF superior
        pivots = (params.get_int("max_bars") + params.get_int("trigger_bars")
                  + 2 * (params.get_int("pivot_left") + params.get_int("pivot_right")))
        need = max(kit.session_history(tf_minutes, 1, mode=params.get_str("anchor")) + max(
            self.min_bars, self.warmup_bars(params)),
            kit.wilder_bars(max(ADX_PERIOD, ATR_PERIOD, params.get_int("rsi_period"))) + pivots,
            kit.ema_bars(params.get_int("ema_period")))
        if params.get_bool("hidden"):
            need = max(need, kit.ema_bars(HTF_EMA, params.get_int("htf_mult")))
        return need

    def compute(self, df: pd.DataFrame, params: Params, ctx: StrategyContext) -> Analysis:
        p = params
        h, lo, c = df["high"], df["low"], df["close"]
        anchor_mode = kit.resolve_anchor_mode(p.get_str("anchor"), ctx)
        anchor = kit.session_anchor_for(df.index, ctx, anchor_mode)
        vwap = vwap_bands(h, lo, c, df["volume"], anchor, ks=[1.0]).vwap
        rsi = kit.safe_rsi(c, p.get_int("rsi_period"))
        atr = kit.safe_atr(df, ATR_PERIOD)
        adx = kit.safe_adx(df, ADX_PERIOD)
        ema = kit.safe_ema(c, p.get_int("ema_period"))
        htf_line, htf_label = self._htf(df, p, ctx)
        events = self._events(df, p, rsi)
        signals = self._signals(df, p, ctx, events, atr, adx, ema, vwap, htf_line)

        last = kit.last_closed_pos(df)
        assert last is not None
        notes: list[str] = []
        if p.get_bool("hidden") and not bool(htf_line.notna().any()):
            notes.append("Sin datos suficientes del TF superior: las divergencias ocultas no "
                         "se pueden filtrar por tendencia y no se operan.")
        elif p.get_bool("hidden") and ctx.base_1m is None:
            notes.append("TF superior construido con las velas del propio tf (sin base 1m).")
        zone = p.get_float("rsi_zone")
        rsi_refs = [RefLine(value=30.0, label="30", role="warn"),
                    RefLine(value=50.0, role="muted"),
                    RefLine(value=70.0, label="70", role="warn")]
        if zone > 0 and zone != 30.0:
            rsi_refs += [RefLine(value=zone, label=f"zona {fnum(zone, 0)}", role="muted"),
                         RefLine(value=100.0 - zone, label=f"zona {fnum(100.0 - zone, 0)}",
                                 role="muted")]
        adx_max = p.get_float("adx_max")
        return Analysis(
            overlays=self._overlays(df, p, events, rsi, adx, ema, vwap, htf_line, htf_label,
                                    signals),
            panes=(
                PaneSpec(id="rsi", title=f"RSI({p.get_int('rsi_period')})", fixed_range=(0, 100),
                         ref_lines=tuple(rsi_refs)),
                PaneSpec(id="regime", title=f"Régimen: ADX({ADX_PERIOD})", fixed_range=(0, 100),
                         ref_lines=(RefLine(value=adx_max, label="ADX máx.", role="warn"),)
                         if adx_max > 0 else ()),
            ),
            panel=self._panel(df, p, last, rsi, atr, adx, ema, htf_line, htf_label, events),
            checklist=self._checklist(df, p, last, events, adx, htf_line, htf_label),
            signals=signals, notes=notes,
        )

    # ------------------------------------------------------------------ pieces
    def _htf(self, df: pd.DataFrame, p: Params,
             ctx: StrategyContext) -> tuple[pd.Series, str]:
        minutes = ctx.tf_minutes * p.get_int("htf_mult")
        label = f"EMA {HTF_EMA} de {minutes_to_tf(minutes)}"
        bars = kit.htf_frame(df, ctx, minutes)
        if bars is None:
            return pd.Series(np.nan, index=df.index), label
        return kit.to_ltf(kit.safe_ema(bars["close"], HTF_EMA), df.index, minutes), label

    def _events(self, df: pd.DataFrame, p: Params, rsi: pd.Series) -> list[Div]:
        if not bool(rsi.notna().any()):
            return []
        d = divergence(df["close"], rsi, p.get_int("pivot_left"), p.get_int("pivot_right"),
                       p.get_int("max_bars"), high=df["high"], low=df["low"])
        osc = rsi.to_numpy(dtype=np.float64)
        zone = p.get_float("rsi_zone")
        out: list[Div] = []
        for flag, kind, side, hidden in _FLAGS:
            if hidden and not p.get_bool("hidden"):
                continue
            for t in np.flatnonzero(d[flag].to_numpy(dtype=bool)).tolist():
                p1, p0 = int(d[f"{kind}_pivot_pos"].iat[t]), int(d[f"{kind}_prev_pivot_pos"].iat[t])
                if zone <= 0 or hidden:
                    zone_ok = True  # la zona solo se exige a las regulares
                elif side == "long":
                    zone_ok = bool(osc[p0] <= zone)
                else:
                    zone_ok = bool(osc[p0] >= 100.0 - zone)
                out.append(Div(side=side, hidden=hidden, t_conf=int(t), p0=p0, p1=p1,
                                zone_ok=zone_ok))
        out.sort(key=lambda e: (e.t_conf, e.side, e.hidden))
        return out

    def _signals(
        self, df: pd.DataFrame, p: Params, ctx: StrategyContext, events: list[Div],
        atr: pd.Series, adx: pd.Series, ema: pd.Series, vwap: pd.Series, htf_line: pd.Series,
    ) -> list[Signal]:
        rules = StopRules(min_atr=p.get_float("min_stop_atr"),
                          max_atr=p.get_float("max_stop_atr"),
                          max_cost_r=p.get_float("max_cost_r"))
        pad, window = p.get_float("stop_pad_atr"), p.get_int("trigger_bars")
        adx_max = p.get_float("adx_max")
        closed = kit.closed_mask(df)
        n = len(df)
        o, c = df["open"].to_numpy(dtype=np.float64), df["close"].to_numpy(dtype=np.float64)
        highs = df["high"].to_numpy(dtype=np.float64)
        lows = df["low"].to_numpy(dtype=np.float64)
        adx_a = adx.to_numpy(dtype=np.float64)
        htf_a = htf_line.to_numpy(dtype=np.float64)
        out: list[Signal] = []
        used: set[tuple[int, Side]] = set()
        for ev in events:
            if not ev.zone_ok:
                continue
            long = ev.side == "long"
            pivot = lows[ev.p1] if long else highs[ev.p1]
            for pos in range(ev.t_conf, min(n - 1, ev.t_conf + window) + 1):
                if not closed[pos]:
                    break
                if (long and lows[pos] < pivot) or (not long and highs[pos] > pivot):
                    break  # el precio ya perdió el pivote: la divergencia no sirvió
                favor = (c[pos] > o[pos] and c[pos] > c[pos - 1]) if long else \
                    (c[pos] < o[pos] and c[pos] < c[pos - 1])
                if not favor or (pos, ev.side) in used:
                    continue
                if ev.hidden:  # a favor de la tendencia del TF superior
                    if not (c[pos] > htf_a[pos] if long else c[pos] < htf_a[pos]):
                        continue
                elif adx_max > 0 and not adx_a[pos] < adx_max:
                    continue
                sig = self._build(df, p, ctx, ev, pos, pivot, pad, atr, ema, vwap, rules)
                if sig is not None:
                    out.append(sig)
                    used.add((pos, ev.side))
                break
        return out

    def _build(
        self, df: pd.DataFrame, p: Params, ctx: StrategyContext, ev: Div, pos: int,
        pivot: float, pad: float, atr: pd.Series, ema: pd.Series, vwap: pd.Series,
        rules: StopRules,
    ) -> Signal | None:
        a = kit.at(atr, pos)
        long = ev.side == "long"
        stop = pivot - pad * a if long else pivot + pad * a
        mode = p.get_str("target_mode")
        ref = {"ema": kit.at(ema, pos), "vwap": kit.at(vwap, pos)}.get(mode, float("nan"))
        attempts: list[tuple[float | None, float | None]] = []
        if math.isfinite(ref):
            attempts.append((ref, None))
        attempts.append((None, p.get_float("rr")))
        word = "alcista" if long else "bajista"
        kind = "oculta" if ev.hidden else "regular"
        extreme = "mínimo" if long else "máximo"
        for target, rr in attempts:
            res = make_signal(
                df, pos, ctx, side=ev.side, stop=stop, target=target, rr=rr,
                min_rr=1.0 if target is not None else None, atr=a, rules=rules,
                max_hold_bars=p.get_int("max_hold_bars"),
                reason=f"Divergencia {word} {kind} precio/RSI en el {extreme} (pivote de hace "
                       f"{pos - ev.p1} velas) con vela a favor",
                tags=("rsi", "divergence", kind),
                invalidation=f"Se invalida si el precio pierde el {extreme} del pivote "
                             f"({fnum(pivot, 2)}) o toca el stop antes de ejecutar.",
            )
            if isinstance(res, Signal):
                return res
        return None

    # ------------------------------------------------------------------ overlays
    def _overlays(
        self, df: pd.DataFrame, p: Params, events: list[Div], rsi: pd.Series, adx: pd.Series,
        ema: pd.Series, vwap: pd.Series, htf_line: pd.Series, htf_label: str,
        signals: list[Signal],
    ) -> list[Overlay]:
        n = len(df)
        mode = p.get_str("target_mode")
        osc = rsi.to_numpy(dtype=np.float64)
        price_arr = {"long": df["low"].to_numpy(dtype=np.float64),
                     "short": df["high"].to_numpy(dtype=np.float64)}
        out: list[Overlay] = [
            kit.line("ema", f"EMA {p.get_int('ema_period')}", ema, role="secondary", width=2),
            kit.line("vwap", "VWAP de sesión", vwap, role="primary", width=2,
                     visible=mode == "vwap"),
            kit.line("htf_ema", htf_label, htf_line, role="muted", style="dashed", width=2,
                     visible=p.get_bool("hidden")),
        ]
        kinds = [("bull", "long", False, "alcista regular"),
                 ("bear", "short", False, "bajista regular")]
        if p.get_bool("hidden"):
            kinds += [("bull_hidden", "long", True, "alcista oculta"),
                      ("bear_hidden", "short", True, "bajista oculta")]
        rsi_lines: list[Overlay] = []
        for key, side, hidden, label in kinds:
            on_price = np.full(n, np.nan)
            on_rsi = np.full(n, np.nan)
            src = price_arr[side]
            for ev in events:
                if ev.side != side or ev.hidden != hidden:
                    continue
                span = np.arange(ev.p0, ev.p1 + 1)
                frac = (span - ev.p0) / (ev.p1 - ev.p0)
                on_price[span] = src[ev.p0] + frac * (src[ev.p1] - src[ev.p0])
                on_rsi[span] = osc[ev.p0] + frac * (osc[ev.p1] - osc[ev.p0])
            role: Role = "bull" if side == "long" else "bear"
            style: LineStyle = "dashed" if hidden else "solid"
            out.append(kit.line(f"div_{key}", f"Divergencia {label} (precio)", on_price,
                                role=role, style=style, width=2))
            rsi_lines.append(kit.line(f"div_{key}_rsi", f"Divergencia {label} (RSI)", on_rsi,
                                      pane="rsi", role=role, style=style, width=2, decimals=2))
        out.append(kit.signal_markers(signals))
        out.append(kit.line("rsi", f"RSI({p.get_int('rsi_period')})", rsi, pane="rsi",
                            role="primary", decimals=2))
        out += rsi_lines
        out.append(kit.line("adx", f"ADX({ADX_PERIOD})", adx, pane="regime", role="primary",
                            decimals=2))
        return out

    # ------------------------------------------------------------------ panel / checklist
    def _panel(
        self, df: pd.DataFrame, p: Params, i: int, rsi: pd.Series, atr: pd.Series,
        adx: pd.Series, ema: pd.Series, htf_line: pd.Series, htf_label: str, events: list[Div],
    ) -> list[PanelItem]:
        close, a = kit.at(df["close"], i), kit.at(atr, i)
        r, ax = kit.at(rsi, i), kit.at(adx, i)
        j = max(0, i - LOOKBACK)
        d_price = (kit.div(close, kit.at(df["close"], j)) - 1) * 100
        d_rsi = r - kit.at(rsi, j)
        e = kit.at(ema, i)
        dist_ema = kit.div(close - e, a)
        htf = kit.at(htf_line, i)
        htf_dist = (kit.div(close, htf) - 1) * 100
        rsi_tone: Tone = "warn" if r >= 70 or r <= 30 else "neutral"
        rel_tone: Tone = "neutral"
        if math.isfinite(d_price) and math.isfinite(d_rsi):
            if d_price > 0 > d_rsi:
                rel, rel_tone = "precio sube pero el RSI baja: posible divergencia bajista", "bear"
            elif d_price < 0 < d_rsi:
                rel, rel_tone = "precio baja pero el RSI sube: posible divergencia alcista", "bull"
            else:
                rel = "precio y RSI se mueven en el mismo sentido (confirmación)"
        else:
            rel = "sin datos de RSI"
        last_ev = events[-1] if events else None
        ev_tone: Tone = "neutral"
        if last_ev is None:
            ev_value, ev_read = "ninguna", "ninguna divergencia detectada en los datos"
        else:
            ev_value = (f"{'alcista' if last_ev.side == 'long' else 'bajista'} "
                        f"{'oculta' if last_ev.hidden else 'regular'}")
            ev_read = (f"confirmada hace {i - last_ev.t_conf} velas"
                       + ("" if last_ev.zone_ok else "; RSI fuera de zona extrema"))
            ev_tone = "bull" if last_ev.side == "long" else "bear"
        return [
            kit.item("RSI", f"RSI({p.get_int('rsi_period')})", r, "float",
                     "sobrecompra" if r >= 70 else "sobreventa" if r <= 30 else
                     "zona alta" if r >= 60 else "zona baja" if r <= 40 else "zona neutra",
                     rsi_tone),
            kit.item("RSI", f"RSI vs precio ({LOOKBACK} velas)", d_rsi, "float",
                     f"precio {fsigned(d_price)} %, RSI {fsigned(d_rsi, 1)} puntos: {rel}"
                     if math.isfinite(d_price) and math.isfinite(d_rsi) else rel, rel_tone),
            kit.item("Divergencia", "Última divergencia", ev_value, "text", ev_read, ev_tone),
            kit.item("Divergencia", "Zona exigida al primer pivote",
                     p.get_float("rsi_zone") or None, "float",
                     f"RSI ≤ {fnum(p.get_float('rsi_zone'), 0)} (largos) o ≥ "
                     f"{fnum(100 - p.get_float('rsi_zone'), 0)} (cortos)"
                     if p.get_float("rsi_zone") > 0 else "filtro de zona desactivado"),
            kit.item("Objetivo", f"Distancia a la EMA {p.get_int('ema_period')}", dist_ema, "atr",
                     f"precio {fnum(abs(dist_ema))} ATR {'sobre' if dist_ema >= 0 else 'bajo'} "
                     "la EMA: recorrido hasta el objetivo" if math.isfinite(dist_ema)
                     else "sin EMA"),
            kit.item("Régimen", f"ADX({ADX_PERIOD})", ax, "float",
                     "tendencia fuerte: las divergencias fallan más" if ax > 25 else
                     "sin tendencia: favorece el giro" if ax < 20 else "zona gris",
                     "warn" if p.get_float("adx_max") > 0 and ax >= p.get_float("adx_max")
                     else "neutral"),
            kit.item("Contexto", htf_label, htf_dist, "pct",
                     f"precio {fsigned(htf_dist)} % respecto a la {htf_label}"
                     if math.isfinite(htf_dist) else "sin datos suficientes del TF superior",
                     kit.tone_of(htf_dist)),
            kit.item("Volatilidad", f"ATR({ATR_PERIOD})", a, "price",
                     f"{fpct(kit.div(a, close) * 100, 3)} del precio"),
        ]

    def _checklist(
        self, df: pd.DataFrame, p: Params, i: int, events: list[Div], adx: pd.Series,
        htf_line: pd.Series, htf_label: str,
    ) -> list[CheckItem]:
        window = p.get_int("trigger_bars")
        recent = [e for e in events if i - window <= e.t_conf <= i]
        ev = recent[-1] if recent else (events[-1] if events else None)
        c, o = df["close"].to_numpy(dtype=np.float64), df["open"].to_numpy(dtype=np.float64)
        long = ev.side == "long" if ev is not None else True
        broken = False
        if ev is not None:
            pivot = float(df["low"].iat[ev.p1] if long else df["high"].iat[ev.p1])
            seg = df["low"].to_numpy()[ev.t_conf: i + 1] if long else \
                df["high"].to_numpy()[ev.t_conf: i + 1]
            broken = bool(len(seg) and (seg.min() < pivot if long else seg.max() > pivot))
        favor = bool(i > 0 and ((c[i] > o[i] and c[i] > c[i - 1]) if long else
                                (c[i] < o[i] and c[i] < c[i - 1])))
        no_ev = "sin divergencia reciente que evaluar"
        items = [
            kit.check(f"Divergencia confirmada en las últimas {window + 1} velas", bool(recent),
                      f"{'alcista' if long else 'bajista'} {'oculta' if ev.hidden else 'regular'}"
                      f" hace {i - ev.t_conf} velas" if ev is not None
                      else "ninguna divergencia detectada todavía"),
            kit.check("El precio no ha perdido el pivote", bool(recent) and not broken,
                      no_ev if not recent else "el pivote se rompió: la idea ya no vale"
                      if broken else "pivote intacto"),
        ]
        if ev is not None and ev.hidden:
            htf = kit.at(htf_line, i)
            ok = math.isfinite(htf) and (kit.at(df["close"], i) > htf if long
                                         else kit.at(df["close"], i) < htf)
            items.append(kit.check(f"Precio {'sobre' if long else 'bajo'} la {htf_label}",
                                   bool(recent) and ok, "las ocultas solo se operan a favor "
                                                         "de la tendencia del TF superior"))
        else:
            if p.get_float("rsi_zone") > 0:
                z = p.get_float("rsi_zone")
                items.append(kit.check(
                    f"RSI del primer pivote en zona extrema ({'≤' if long else '≥'} "
                    f"{fnum(z if long else 100 - z, 0)})", bool(recent) and ev is not None
                    and ev.zone_ok, no_ev if not recent else "filtro de zona"))
            if p.get_float("adx_max") > 0:
                items.append(kit.check(f"Régimen sin tendencia fuerte: ADX < "
                                       f"{fnum(p.get_float('adx_max'), 0)}",
                                       kit.at(adx, i) < p.get_float("adx_max"),
                                       f"ADX = {fnum(kit.at(adx, i), 1)}"))
        items.append(kit.check(f"Vela de gatillo {'alcista' if long else 'bajista'} a favor",
                               favor, "cuerpo y cierre en la dirección de la idea"))
        return items
