"""T23 — Divergencias entre el precio y el delta acumulado (CVD de sesión).

El delta de cada vela es EXACTO a nivel de vela (``2·taker_buy − volumen``), pero no hay datos
intra-vela ni de libro: esto no es un footprint. El CVD se reinicia en cada sesión, así que solo
se comparan pivotes de la MISMA sesión.

Reglas (largo = divergencia alcista; el corto es el espejo):

1. Pivotes de precio (mínimos con mecha, ``pivot_left``/``pivot_right`` velas) y CVD muestreado en
   esos mismos pivotes (``momentum.divergence``, publicada en la vela de confirmación):
   regular = precio hace un mínimo más bajo y el CVD uno más alto; oculta (opcional) = precio un
   mínimo más alto y CVD uno más bajo.
2. La diferencia de CVD entre los pivotes debe pesar al menos ``min_div_vol`` volúmenes medios de
   vela (descarta divergencias de ruido).
3. Filtro de nivel (opcional): el segundo pivote ocurre en una banda de VWAP ±kσ o en el extremo
   de la sesión.
4. Gatillo: dentro de ``trigger_bars`` velas tras la confirmación, la primera vela a favor (cuerpo
   y cierre por encima del cierre anterior) sin que el precio haya roto el pivote.

Entrada a mercado. Stop más allá del pivote más ``stop_pad_atr`` ATR. T1 = VWAP de sesión (si queda
a ≥ 1R) o ``rr`` R. Sin ``taker_buy_volume`` (o sin volumen) no hay CVD: avisa y no señala.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray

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
    Role,
    Side,
    Signal,
    StrategyContext,
    Tone,
)
from volatility import vwap_bands
from volume import cvd as _cvd
from volume import delta_ratio, volume_delta

ATR_PERIOD = 14
LEVEL_ATR = 0.5  # «extremo de sesión»: el pivote está a ≤ 0,5 ATR del máximo/mínimo de la sesión
VOL_AVG = 20  # velas de la media de volumen para normalizar la diferencia de CVD
LOOKBACK = 20  # velas de la lectura «precio vs CVD» del panel
SIDES: tuple[Side, Side] = ("long", "short")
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
    near_level: bool


@register
class CvdDivergence(Strategy):
    id = "cvd_divergence"
    name = "Divergencia precio / CVD"
    summary = ("Opera el giro cuando el precio hace un nuevo extremo que el delta acumulado de la "
               "sesión no confirma.")
    description = (
        "El CVD (compras agresivas menos ventas agresivas, acumulado por sesión) mide quién "
        "empuja el precio. Si el precio marca un mínimo más bajo y el CVD uno más alto (o el "
        "espejo en máximos), el movimiento se queda sin combustible. Se entra con la primera "
        "vela a favor tras confirmarse la divergencia, mejor en una banda de VWAP o en el "
        "extremo de la sesión; stop tras el pivote y objetivo en el VWAP. Es order flow "
        "aproximado: el delta es exacto por vela pero no hay datos intra-vela ni de libro, y "
        "solo cuenta el perp de Binance. NO usar en tendencias fuertes (las divergencias se "
        "repiten antes del giro real), con liquidaciones forzadas (inflan el delta), ni sin "
        "taker_buy_volume."
    )
    category = "volume"
    recommended_tfs = ("3m", "5m", "15m")
    session_based = True
    min_bars = 60
    evidence = "folclore"
    evidence_note = (
        "Plausible pero sin validación: la relación entre order flow imbalance y precio está "
        "publicada con datos de libro (Cont-Kukanov-Stoikov), no con delta de vela de 1 min."
    )
    param_specs = (
        kit.anchor_param(),
        ParamSpec(name="pivot_left", label="Velas a la izquierda del pivote", kind="int",
                  default=3, min=1, max=10, group="Señal", advanced=True,
                  description="Velas que deben quedar por debajo/encima a la izquierda del "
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
                              "(continuación de tendencia)."),
        ParamSpec(name="trigger_bars", label="Velas para el gatillo", kind="int", default=3,
                  min=0, max=10, group="Señal", advanced=True,
                  description="Velas tras la confirmación en las que se busca la primera vela "
                              "a favor; 0 exige que la propia vela de confirmación lo sea."),
        ParamSpec(name="min_div_vol", label="Diferencia mínima de CVD (vol. medios)",
                  kind="float", default=0.25, min=0.0, max=10.0, step=0.05, group="Filtros",
                  description="Diferencia mínima de CVD entre pivotes, en volúmenes medios de "
                              "vela; 0 desactiva."),
        ParamSpec(name="level_filter", label="Filtro de nivel", kind="choice", default="any",
                  choices=("none", "vwap_band", "session_extreme", "any"),
                  choice_labels=("Sin filtro", "Banda de VWAP", "Extremo de sesión",
                                 "Banda o extremo"),
                  group="Filtros",
                  description="El segundo pivote debe ocurrir en una banda de VWAP ±kσ y/o en el "
                              "máximo/mínimo de la sesión."),
        ParamSpec(name="level_k", label="Banda de VWAP (σ)", kind="float", default=1.5,
                  min=0.5, max=4.0, step=0.1, group="Filtros",
                  description="Distancia al VWAP en σ para el filtro de banda."),
        ParamSpec(name="stop_pad_atr", label="Margen del stop (ATR)", kind="float",
                  default=0.25, min=0.0, max=2.0, step=0.05, group="Gestión", advanced=True,
                  description="Margen más allá del pivote de precio."),
        ParamSpec(name="min_stop_atr", label="Stop mínimo (ATR)", kind="float", default=1.0,
                  min=0.0, max=3.0, step=0.1, group="Gestión", advanced=True,
                  description="Un stop más estrecho se amplía hasta aquí."),
        ParamSpec(name="max_stop_atr", label="Stop máximo (ATR)", kind="float", default=3.0,
                  min=0.5, max=10.0, step=0.1, group="Gestión", advanced=True,
                  description="Un stop más ancho descarta la operación."),
        ParamSpec(name="target_mode", label="Objetivo T1", kind="choice", default="vwap",
                  choices=("vwap", "rr"), choice_labels=("VWAP de sesión", "R:R fijo"),
                  group="Gestión",
                  description="VWAP de sesión (si queda a ≥ 1R; si no, R:R fijo) o R:R fijo."),
        ParamSpec(name="rr", label="R:R objetivo", kind="float", default=2.0, min=0.5,
                  max=10.0, step=0.1, group="Gestión", description="Múltiplo de R del T1."),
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
        return max(ATR_PERIOD + 1, VOL_AVG,
                   2 * (params.get_int("pivot_left") + params.get_int("pivot_right")) + 2) + 1

    def history_bars(self, params: Params, tf_minutes: int) -> int:
        # la sesión actual desde su ancla (VWAP) más el ATR asentado y los dos pivotes de la
        # divergencia, que pueden estar en sesiones distintas
        return kit.session_history(tf_minutes, 1, mode=params.get_str("anchor")) + max(
            self.min_bars, self.warmup_bars(params),
            kit.wilder_bars(ATR_PERIOD),
            params.get_int("max_bars") + params.get_int("trigger_bars")
            + 2 * (params.get_int("pivot_left") + params.get_int("pivot_right")))

    def compute(self, df: pd.DataFrame, params: Params, ctx: StrategyContext) -> Analysis:
        p = params
        h, lo, c, vol = df["high"], df["low"], df["close"], df["volume"]
        anchor = kit.session_anchor_for(df.index, ctx, p.get_str("anchor"))
        anchor_mode = kit.resolve_anchor_mode(p.get_str("anchor"), ctx)
        k = p.get_float("level_k")
        vb = vwap_bands(h, lo, c, vol, anchor, ks=[k])
        vwap, sigma = vb.vwap, vb.sigma.where(vb.sigma > 0)
        atr = kit.safe_atr(df, ATR_PERIOD)
        cvd = _cvd(vol, df["taker_buy_volume"], anchor)
        delta = volume_delta(vol, df["taker_buy_volume"])
        ratio = delta_ratio(vol, df["taker_buy_volume"])
        has_flow = bool(cvd.notna().any()) and bool(np.nansum(vol.to_numpy()) > 0)
        sid = np.cumsum(anchor.to_numpy(dtype=bool))
        sess_high = h.groupby(sid).cummax()
        sess_low = lo.groupby(sid).cummin()
        events = (self._events(df, p, cvd, vol, sid, vwap, sigma, atr, sess_high, sess_low)
                  if has_flow else [])
        signals = self._signals(df, p, ctx, events, atr, vwap)

        last = kit.last_closed_pos(df)
        assert last is not None
        notes: list[str] = []
        if not has_flow:
            notes.append("Sin taker_buy_volume (o sin volumen): no hay delta ni CVD, la "
                         "estrategia no puede detectar divergencias ni emitir señales.")
        return Analysis(
            overlays=self._overlays(df, p, events, cvd, delta, vwap, vb.upper[str(k)],
                                    vb.lower[str(k)], sess_high, sess_low, signals),
            panes=(
                PaneSpec(id="cvd", title="CVD de sesión (delta acumulado)"),
                PaneSpec(id="delta", title="Delta por vela (compras − ventas agresivas)"),
            ),
            panel=self._panel(df, p, ctx, last, cvd, ratio, vwap, sigma, atr, sess_high,
                              sess_low, events, anchor, anchor_mode),
            checklist=self._checklist(df, p, last, events, atr),
            signals=signals, notes=notes,
        )

    # ------------------------------------------------------------------ divergences
    def _events(
        self, df: pd.DataFrame, p: Params, cvd: pd.Series, vol: pd.Series,
        sid: NDArray[np.int64], vwap: pd.Series, sigma: pd.Series, atr: pd.Series,
        sess_high: pd.Series, sess_low: pd.Series,
    ) -> list[Div]:
        d = divergence(df["close"], cvd, p.get_int("pivot_left"), p.get_int("pivot_right"),
                       p.get_int("max_bars"), high=df["high"], low=df["low"])
        osc = cvd.to_numpy(dtype=np.float64)
        avg_vol = vol.rolling(VOL_AVG, min_periods=VOL_AVG).mean().to_numpy(dtype=np.float64)
        highs = df["high"].to_numpy(dtype=np.float64)
        lows = df["low"].to_numpy(dtype=np.float64)
        v_a, s_a, a_a = (x.to_numpy(dtype=np.float64) for x in (vwap, sigma, atr))
        sh, sl = sess_high.to_numpy(dtype=np.float64), sess_low.to_numpy(dtype=np.float64)
        mode, k, min_vol = p.get_str("level_filter"), p.get_float("level_k"), \
            p.get_float("min_div_vol")
        out: list[Div] = []
        for flag, kind, side, hidden in _FLAGS:
            if hidden and not p.get_bool("hidden"):
                continue
            for t in np.flatnonzero(d[flag].to_numpy(dtype=bool)).tolist():
                p1, p0 = int(d[f"{kind}_pivot_pos"].iat[t]), int(d[f"{kind}_prev_pivot_pos"].iat[t])
                if sid[p0] != sid[p1]:
                    continue  # CVD de sesiones distintas: no comparable
                if min_vol > 0 and not abs(osc[p1] - osc[p0]) >= min_vol * avg_vol[p1]:
                    continue
                if side == "long":
                    in_band = lows[p1] <= v_a[p1] - k * s_a[p1]
                    at_extreme = lows[p1] <= sl[p1] + LEVEL_ATR * a_a[p1]
                else:
                    in_band = highs[p1] >= v_a[p1] + k * s_a[p1]
                    at_extreme = highs[p1] >= sh[p1] - LEVEL_ATR * a_a[p1]
                near = {"none": True, "vwap_band": bool(in_band),
                        "session_extreme": bool(at_extreme),
                        "any": bool(in_band) or bool(at_extreme)}[mode]
                out.append(Div(side=side, hidden=hidden, t_conf=int(t), p0=p0, p1=p1,
                                near_level=near))
        out.sort(key=lambda e: (e.t_conf, e.side, e.hidden))
        return out

    # ------------------------------------------------------------------ signals
    def _signals(
        self, df: pd.DataFrame, p: Params, ctx: StrategyContext, events: list[Div],
        atr: pd.Series, vwap: pd.Series,
    ) -> list[Signal]:
        rules = StopRules(min_atr=p.get_float("min_stop_atr"),
                          max_atr=p.get_float("max_stop_atr"),
                          max_cost_r=p.get_float("max_cost_r"))
        pad, window = p.get_float("stop_pad_atr"), p.get_int("trigger_bars")
        closed = kit.closed_mask(df)
        n = len(df)
        o, c = df["open"].to_numpy(dtype=np.float64), df["close"].to_numpy(dtype=np.float64)
        highs = df["high"].to_numpy(dtype=np.float64)
        lows = df["low"].to_numpy(dtype=np.float64)
        out: list[Signal] = []
        used: set[tuple[int, Side]] = set()
        for ev in events:
            if not ev.near_level:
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
                sig = self._build(df, p, ctx, ev, pos, pivot, pad, atr, vwap, rules)
                if sig is not None:
                    out.append(sig)
                    used.add((pos, ev.side))
                break
        return out

    def _build(
        self, df: pd.DataFrame, p: Params, ctx: StrategyContext, ev: Div, pos: int,
        pivot: float, pad: float, atr: pd.Series, vwap: pd.Series, rules: StopRules,
    ) -> Signal | None:
        a, v = kit.at(atr, pos), kit.at(vwap, pos)
        long = ev.side == "long"
        stop = pivot - pad * a if long else pivot + pad * a
        attempts: list[tuple[float | None, float | None]] = []
        if p.get_str("target_mode") == "vwap" and math.isfinite(v):
            attempts.append((v, None))
        attempts.append((None, p.get_float("rr")))
        word = "alcista" if long else "bajista"
        kind = "oculta" if ev.hidden else "regular"
        extreme = "mínimo" if long else "máximo"
        for target, rr in attempts:
            res = make_signal(
                df, pos, ctx, side=ev.side, stop=stop, target=target, rr=rr,
                min_rr=1.0 if target is not None else None, atr=a, rules=rules,
                max_hold_bars=p.get_int("max_hold_bars"),
                reason=f"Divergencia {word} {kind} precio/CVD en el {extreme} (pivote de hace "
                       f"{pos - ev.p1} velas) con vela a favor",
                tags=("cvd", "divergence", kind),
                invalidation=f"Se invalida si el precio pierde el {extreme} del pivote "
                             f"({fnum(pivot, 2)}) o toca el stop antes de ejecutar.",
            )
            if isinstance(res, Signal):
                return res
        return None

    # ------------------------------------------------------------------ overlays
    def _overlays(
        self, df: pd.DataFrame, p: Params, events: list[Div], cvd: pd.Series, delta: pd.Series,
        vwap: pd.Series, upper: pd.Series, lower: pd.Series, sess_high: pd.Series,
        sess_low: pd.Series, signals: list[Signal],
    ) -> list[Overlay]:
        n = len(df)
        mode = p.get_str("level_filter")
        use_band = mode in ("vwap_band", "any")
        use_ext = mode in ("session_extreme", "any")
        out: list[Overlay] = [
            kit.band("vwap_band", f"VWAP ±{fnum(p.get_float('level_k'), 1)}σ", upper, lower,
                     role="muted", fill=False, style="dashed", visible=use_band),
            kit.line("sess_high", "Máximo de la sesión", sess_high, role="muted", style="dotted",
                     visible=use_ext),
            kit.line("sess_low", "Mínimo de la sesión", sess_low, role="muted", style="dotted",
                     visible=use_ext),
            kit.line("vwap", "VWAP de sesión", vwap, role="primary", width=2),
        ]
        osc = cvd.to_numpy(dtype=np.float64)
        price_arr = {"low": df["low"].to_numpy(dtype=np.float64),
                     "high": df["high"].to_numpy(dtype=np.float64)}
        kinds = [("bull", "long", False, "alcista regular"), ("bear", "short", False,
                                                                "bajista regular")]
        if p.get_bool("hidden"):
            kinds += [("bull_hidden", "long", True, "alcista oculta"),
                      ("bear_hidden", "short", True, "bajista oculta")]
        cvd_lines: list[Overlay] = []
        for key, side, hidden, label in kinds:
            on_price = np.full(n, np.nan)
            on_cvd = np.full(n, np.nan)
            src = price_arr["low" if side == "long" else "high"]
            for ev in events:
                if ev.side != side or ev.hidden != hidden:
                    continue
                span = np.arange(ev.p0, ev.p1 + 1)
                frac = (span - ev.p0) / (ev.p1 - ev.p0)
                on_price[span] = src[ev.p0] + frac * (src[ev.p1] - src[ev.p0])
                on_cvd[span] = osc[ev.p0] + frac * (osc[ev.p1] - osc[ev.p0])
            role: Role = "bull" if side == "long" else "bear"
            style: LineStyle = "dashed" if hidden else "solid"
            out.append(kit.line(f"div_{key}", f"Divergencia {label} (precio)", on_price,
                                role=role, style=style, width=2))
            cvd_lines.append(kit.line(f"div_{key}_cvd", f"Divergencia {label} (CVD)", on_cvd,
                                      pane="cvd", role=role, style=style, width=2,
                                      decimals=2))
        out.append(kit.signal_markers(signals))
        out.append(kit.line("cvd", "CVD de sesión", cvd, pane="cvd", role="secondary",
                            decimals=2))
        out += cvd_lines
        out.append(kit.histogram("delta", "Delta por vela", delta, pane="delta", role="bull",
                                 neg_role="bear", decimals=3))
        return out

    # ------------------------------------------------------------------ panel / checklist
    def _panel(
        self, df: pd.DataFrame, p: Params, ctx: StrategyContext, i: int, cvd: pd.Series,
        ratio: pd.Series, vwap: pd.Series, sigma: pd.Series, atr: pd.Series,
        sess_high: pd.Series, sess_low: pd.Series, events: list[Div], anchor: pd.Series,
        anchor_mode: str,
    ) -> list[PanelItem]:
        close, a = kit.at(df["close"], i), kit.at(atr, i)
        cv, r = kit.at(cvd, i), kit.at(ratio, i) * 100
        recent = ratio.to_numpy(dtype=np.float64)[max(0, i - 4): i + 1]
        recent = recent[np.isfinite(recent)]
        r5 = float(recent.mean()) * 100 if recent.size else float("nan")
        avg_vol = float(df["volume"].iloc[max(0, i - VOL_AVG + 1): i + 1].mean())
        starts = np.flatnonzero(anchor.to_numpy(dtype=bool)[: i + 1])
        j = max(0, i - LOOKBACK, int(starts[-1]) if starts.size else 0)  # el CVD se reinicia
        d_price = (kit.div(close, kit.at(df["close"], j)) - 1) * 100
        d_cvd = kit.div(cv - kit.at(cvd, j), avg_vol)
        z = kit.div(close - kit.at(vwap, i), kit.at(sigma, i))
        to_high, to_low = kit.div(kit.at(sess_high, i) - close, a), kit.div(
            close - kit.at(sess_low, i), a)
        if math.isfinite(to_high) and math.isfinite(to_low):
            ext_atr = to_high if to_high < to_low else -to_low
            ext_read = (f"{fnum(abs(ext_atr))} ATR bajo el máximo de la sesión" if ext_atr > 0
                        else f"{fnum(abs(ext_atr))} ATR sobre el mínimo de la sesión")
        else:
            ext_atr, ext_read = float("nan"), "sin datos de sesión"
        tone_cv: Tone = kit.tone_of(cv)
        rel_tone: Tone
        if math.isfinite(d_price) and math.isfinite(d_cvd):
            if d_price > 0 > d_cvd:
                rel, rel_tone = "precio sube pero el CVD baja: posible divergencia bajista", "bear"
            elif d_price < 0 < d_cvd:
                rel, rel_tone = "precio baja pero el CVD sube: posible divergencia alcista", "bull"
            else:
                rel, rel_tone = "precio y CVD se mueven en el mismo sentido (confirmación)", \
                    "neutral"
        else:
            rel, rel_tone = "sin datos de CVD", "neutral"
        last_ev = events[-1] if events else None
        ev_tone: Tone = "neutral"
        if last_ev is None:
            ev_value, ev_read = "ninguna", "ninguna divergencia detectada en los datos"
        else:
            ev_value = (f"{'alcista' if last_ev.side == 'long' else 'bajista'} "
                        f"{'oculta' if last_ev.hidden else 'regular'}")
            ev_read = f"confirmada hace {i - last_ev.t_conf} velas"
            ev_tone = "bull" if last_ev.side == "long" else "bear"
        return [
            kit.item("Flujo", "CVD de sesión", cv, "float",
                     "predominan las compras agresivas" if cv > 0 else
                     "predominan las ventas agresivas" if cv < 0 else "sin delta acumulado",
                     tone_cv),
            kit.item("Flujo", "Delta de la vela", r, "pct",
                     f"agresión {'compradora' if r > 0 else 'vendedora'} neta del "
                     f"{fnum(abs(r), 0)} % del volumen" if math.isfinite(r)
                     else "sin datos de taker o de volumen", kit.tone_of(r)),
            kit.item("Flujo", "Delta medio (5 velas)", r5, "pct",
                     "flujo reciente comprador" if r5 > 0 else "flujo reciente vendedor"
                     if r5 < 0 else "flujo equilibrado" if math.isfinite(r5) else
                     "sin datos de taker", kit.tone_of(r5, neutral_band=5.0)),
            kit.item("Divergencia", f"CVD vs precio ({LOOKBACK} velas)", d_cvd, "float",
                     f"precio {fsigned(d_price)} %, CVD {fsigned(d_cvd, 1)} volúmenes medios: "
                     f"{rel}" if math.isfinite(d_price) and math.isfinite(d_cvd) else rel,
                     rel_tone),
            kit.item("Divergencia", "Última divergencia", ev_value, "text", ev_read, ev_tone),
            kit.item("Nivel", "Distancia al VWAP", z, "sigma",
                     f"precio {fnum(abs(z), 1)}σ {'por encima' if z >= 0 else 'por debajo'} del "
                     "VWAP" if math.isfinite(z) else "sin σ: sesión sin volumen o recién anclada",
                     "warn" if math.isfinite(z) and abs(z) >= p.get_float("level_k")
                     else "neutral"),
            kit.item("Nivel", "Extremo de sesión más cercano", abs(ext_atr), "atr", ext_read,
                     "warn" if math.isfinite(ext_atr) and abs(ext_atr) <= LEVEL_ATR
                     else "neutral"),
            kit.item("Volatilidad", f"ATR({ATR_PERIOD})", a, "price",
                     f"{fpct(kit.div(a, close) * 100, 3)} del precio"),
            kit.item("Sesión", "Ancla", kit.ANCHOR_NAMES.get(anchor_mode, anchor_mode),
                     "text", f"el CVD se reinicia con cada sesión; activo {ctx.asset_class}"),
        ]

    def _checklist(
        self, df: pd.DataFrame, p: Params, i: int, events: list[Div], atr: pd.Series,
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
            kit.check(f"Divergencia confirmada en las últimas {window + 1} velas",
                      bool(recent),
                      f"{'alcista' if long else 'bajista'} {'oculta' if ev.hidden else 'regular'}"
                      f" hace {i - ev.t_conf} velas" if ev is not None
                      else "ninguna divergencia detectada todavía"),
            kit.check("El precio no ha perdido el pivote", bool(recent) and not broken,
                      no_ev if not recent else "el pivote se rompió: la idea ya no vale"
                      if broken else "pivote intacto"),
        ]
        if p.get_str("level_filter") != "none":
            items.append(kit.check("Pivote en una banda de VWAP o en el extremo de sesión",
                                   bool(recent) and bool(ev is not None and ev.near_level),
                                   no_ev if not recent else "filtro: " + {
                                       "vwap_band": "banda de VWAP",
                                       "session_extreme": "extremo de sesión",
                                       "any": "banda o extremo"}[p.get_str("level_filter")]))
        items.append(kit.check(f"Vela de gatillo {'alcista' if long else 'bajista'} a favor",
                               favor, "cuerpo y cierre en la dirección de la idea"))
        return items
