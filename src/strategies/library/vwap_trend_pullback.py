"""T04 — Pullback al VWAP de sesión en tendencia ("VWAP trend").

Reglas (largo; el corto es el espejo), evaluadas al cierre de la vela ``t``:

1. VWAP anclado a la sesión (día UTC en cripto, Londres en metales; reinicio también
   tras huecos de datos) con bandas de σ ponderada por volumen. Sesión madura: al
   menos ``warmup_minutes`` desde el ancla.
2. Tendencia: el VWAP sube con pendiente ``>= slope_min_atr`` ATR por vela (medida en
   6 velas), ADX(14) ``>= adx_min`` (0 desactiva) y, en las últimas 12 velas, al
   menos el 60 % de los cierres quedaron por encima del VWAP.
3. Extensión previa: en las últimas 24 velas el máximo llegó a ``ext_sigma``·σ por
   encima del VWAP (sin alejamiento previo no hay retroceso que operar).
4. Pullback en las últimas ``pullback_bars`` velas: el mínimo toca el VWAP (o la banda
   +1σ si ``depth = band``) sin ningún cierre por debajo de ``VWAP - zone_sigma·σ``
   (con ``zone_sigma = 0``, ningún cierre bajo el VWAP).
5. Gatillo: vela alcista que cierra por encima del VWAP y del cierre anterior.

Entrada a mercado. Stop bajo el mínimo del pullback y del VWAP menos ``stop_pad_atr``
ATR, forzado a ``[min_stop_atr, max_stop_atr]`` ATR. Objetivo: el máximo de sesión
previo (con R:R >= 1; si no, ``rr`` R) o ``rr`` R fijo. Sin repetición del mismo lado
durante ``pullback_bars`` velas.

Es la contraparte de ``vwap_band_reversion``: aquella opera CONTRA el alejamiento del
VWAP; esta opera A FAVOR de la tendencia tras el retroceso.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from sessions import bars_since_anchor
from strategies import kit
from strategies.base import Strategy, register
from strategies.params import ParamSpec, Params
from strategies.plan import StopRules, make_signal
from strategies.text import fnum, fpct, fsigned
from strategies.types import (
    Analysis,
    CheckItem,
    Marker,
    MarkerPosition,
    Overlay,
    PanelItem,
    PaneSpec,
    RefLine,
    Side,
    Signal,
    StrategyContext,
    Tone,
)
from structure import session_levels
from volatility import vwap_bands

ATR_PERIOD = 14
ADX_PERIOD = 14
SLOPE_BARS = 6  # velas sobre las que se mide la pendiente del VWAP
SIDE_BARS = 12  # ventana del reparto de cierres a cada lado del VWAP
SIDE_SHARE = 0.6  # fracción mínima de cierres del lado de la tendencia
EXT_BARS = 24  # ventana de la extensión previa
TOUCH_ATR = 0.1  # tolerancia del toque al nivel, en ATR


@register
class VwapTrendPullback(Strategy):
    id = "vwap_trend_pullback"
    name = "Pullback al VWAP en tendencia"
    summary = "Entra a favor de la tendencia cuando el precio retrocede al VWAP de sesión y reanuda."
    description = (
        "Si el precio se mantiene por encima (debajo) del VWAP de sesión y este sube (baja), "
        "los compradores (vendedores) controlan el día y los retrocesos al VWAP son zonas de "
        "continuación. Se entra en la vela que toca el VWAP (o la banda +1σ) y cierra de nuevo "
        "a favor, tras una extensión previa y con filtros de pendiente y ADX. Stop al otro "
        "lado del VWAP con colchón de ATR; objetivo en el extremo de sesión o a R:R fijo. Es el "
        "opuesto de la reversión desde bandas: aquí se opera A FAVOR del alejamiento. NO usar "
        "en mercados laterales (el precio cruza el VWAP en ambos sentidos), justo tras el "
        "reinicio de la sesión (pocas velas, VWAP inestable) ni en la parte final de sesiones "
        "largas, cuando el VWAP acumulado reacciona con mucho retraso."
    )
    category = "trend"
    recommended_tfs = ("3m", "5m", "15m", "30m")
    session_based = True
    min_bars = 60
    evidence = "mixta"
    evidence_note = (
        "Zarattini y Aziz (2023) reportan buenos resultados para 'VWAP trend' en QQQ, pero es "
        "material de los propios autores, de un solo periodo, sin detalle de salidas ni "
        "slippage, y las réplicas públicas son peores; no hay evidencia en perpetuos."
    )
    param_specs = (
        kit.anchor_param(),
        ParamSpec(name="warmup_minutes", label="Minutos tras el ancla", kind="int",
                  default=60, min=0, max=600, step=15, group="Sesión",
                  description="No operar hasta que la sesión tenga estos minutos: con pocas "
                              "velas el VWAP y sus bandas son inestables."),
        ParamSpec(name="slope_min_atr", label="Pendiente mínima del VWAP (ATR)", kind="float",
                  default=0.03, min=0.0, max=0.5, step=0.01, group="Tendencia",
                  description="Pendiente media del VWAP en 6 velas, en ATR por vela, a favor "
                              "del lado operado; 0 desactiva el filtro."),
        ParamSpec(name="adx_min", label="ADX mínimo", kind="float", default=18.0, min=0.0,
                  max=60.0, step=1.0, group="Tendencia",
                  description="ADX(14) mínimo para operar; 0 desactiva el filtro."),
        ParamSpec(name="ext_sigma", label="Extensión previa (σ)", kind="float", default=1.0,
                  min=0.0, max=4.0, step=0.1, group="Pullback",
                  description="En las últimas 24 velas el precio debe haberse alejado al "
                              "menos esto del VWAP a favor de la tendencia; 0 desactiva."),
        ParamSpec(name="depth", label="Profundidad del retroceso", kind="choice",
                  default="vwap", choices=("vwap", "band"),
                  choice_labels=("Hasta el VWAP", "Hasta la banda ±1σ"), group="Pullback",
                  description="Nivel que debe tocar el retroceso: el VWAP (más profundo) o la "
                              "banda de 1σ del lado de la tendencia (más superficial)."),
        ParamSpec(name="zone_sigma", label="Zona tolerada bajo el VWAP (σ)", kind="float",
                  default=1.0, min=0.0, max=3.0, step=0.1, group="Pullback", advanced=True,
                  description="Se aceptan cierres de hasta esta distancia al otro lado del VWAP "
                              "durante el retroceso; más allá, el retroceso se considera "
                              "roto. 0 = ningún cierre al otro lado."),
        ParamSpec(name="pullback_bars", label="Ventana de pullback", kind="int", default=3,
                  min=1, max=10, group="Pullback",
                  description="Velas en las que debe haberse tocado el nivel; también es el "
                              "enfriamiento entre señales del mismo lado."),
        ParamSpec(name="stop_pad_atr", label="Margen del stop (ATR)", kind="float",
                  default=0.5, min=0.0, max=2.0, step=0.05, group="Gestión", advanced=True,
                  description="Colchón más allá del mínimo del retroceso y del VWAP."),
        ParamSpec(name="min_stop_atr", label="Stop mínimo (ATR)", kind="float", default=1.0,
                  min=0.0, max=3.0, step=0.1, group="Gestión", advanced=True,
                  description="Un stop más estrecho se amplía hasta aquí."),
        ParamSpec(name="max_stop_atr", label="Stop máximo (ATR)", kind="float", default=3.0,
                  min=0.5, max=10.0, step=0.1, group="Gestión", advanced=True,
                  description="Un stop más ancho descarta la operación."),
        ParamSpec(name="target_mode", label="Objetivo", kind="choice", default="extreme",
                  choices=("extreme", "rr"),
                  choice_labels=("Extremo de sesión", "R:R fijo"), group="Gestión",
                  description="Extremo de sesión previo (con R:R mínimo 1; si no, R:R fijo) "
                              "o R:R fijo."),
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
        return max(2 * ADX_PERIOD + 1, ATR_PERIOD + 1, SIDE_BARS, EXT_BARS) + 1

    def history_bars(self, params: Params, tf_minutes: int) -> int:
        # la sesión actual desde su ancla (VWAP), más el ADX y el ATR asentados
        return kit.session_history(tf_minutes, 1, mode=params.get_str("anchor")) + max(
            self.min_bars, self.warmup_bars(params),
            kit.wilder_bars(max(ADX_PERIOD, ATR_PERIOD)))

    def compute(self, df: pd.DataFrame, params: Params, ctx: StrategyContext) -> Analysis:
        p = params
        o, h, lo, c = (df[k] for k in ("open", "high", "low", "close"))
        anchor_mode = kit.resolve_anchor_mode(p.get_str("anchor"), ctx)
        anchor = kit.session_anchor_for(df.index, ctx, anchor_mode)
        vb = vwap_bands(h, lo, c, df["volume"], anchor, ks=[1.0, 2.0])
        vwap, sigma = vb.vwap, vb.sigma.where(vb.sigma > 0)
        up1, lo1 = vb.upper["1.0"], vb.lower["1.0"]
        atr = kit.safe_atr(df, ATR_PERIOD)
        adx = kit.safe_adx(df, ADX_PERIOD)
        since = bars_since_anchor(anchor)
        levels = session_levels(o, h, lo, anchor)
        with np.errstate(invalid="ignore", divide="ignore"):
            z = (c - vwap) / sigma
            slope = (vwap - vwap.shift(SLOPE_BARS)) / SLOPE_BARS / atr
            ext_up = ((h - vwap) / sigma).rolling(EXT_BARS, min_periods=1).max()
            ext_dn = ((vwap - lo) / sigma).rolling(EXT_BARS, min_periods=1).max()
        above = (c > vwap).astype(float).rolling(SIDE_BARS, min_periods=SIDE_BARS).mean()
        below = (c < vwap).astype(float).rolling(SIDE_BARS, min_periods=SIDE_BARS).mean()

        pb = p.get_int("pullback_bars")
        warm_bars = max(math.ceil(p.get_int("warmup_minutes") / ctx.tf_minutes), SLOPE_BARS, 1)
        slope_min, adx_min = p.get_float("slope_min_atr"), p.get_float("adx_min")
        ext_sigma, zone = p.get_float("ext_sigma"), p.get_float("zone_sigma")
        band_depth = p.get_str("depth") == "band"
        tol = TOUCH_ATR * atr

        def rolling_any(mask: pd.Series) -> pd.Series:
            return mask.fillna(False).astype(float).rolling(pb, min_periods=1).max() > 0

        # Nivel que debe tocar el retroceso y cierre que lo rompe (según el lado).
        touch_long = lo <= (up1 if band_depth else vwap) + tol
        touch_short = h >= (lo1 if band_depth else vwap) - tol
        broken_long = c < (vwap - zone * sigma if zone > 0 else vwap)
        broken_short = c > (vwap + zone * sigma if zone > 0 else vwap)
        session = since >= warm_bars
        conds: dict[Side, dict[str, pd.Series]] = {
            "long": {
                "session": session,
                "slope": (slope >= slope_min) if slope_min > 0 else (slope > 0),
                "adx": (adx >= adx_min) if adx_min > 0 else _true(df),
                "side": above >= SIDE_SHARE,
                "extension": (ext_up >= ext_sigma) if ext_sigma > 0 else _true(df),
                "pullback": rolling_any(touch_long) & ~rolling_any(broken_long),
                "trigger": (c > o) & (c > vwap) & (c > c.shift(1)),
            },
            "short": {
                "session": session,
                "slope": (slope <= -slope_min) if slope_min > 0 else (slope < 0),
                "adx": (adx >= adx_min) if adx_min > 0 else _true(df),
                "side": below >= SIDE_SHARE,
                "extension": (ext_dn >= ext_sigma) if ext_sigma > 0 else _true(df),
                "pullback": rolling_any(touch_short) & ~rolling_any(broken_short),
                "trigger": (c < o) & (c < vwap) & (c < c.shift(1)),
            },
        }
        signals = self._signals(df, p, ctx, conds, atr, vwap, levels)

        last = kit.last_closed_pos(df)
        assert last is not None  # analyze guarantees enough closed bars
        notes: list[str] = []
        if not bool(np.isfinite(vwap.to_numpy(dtype=np.float64)).any()):
            notes.append("Sin volumen en los datos: el VWAP no se puede calcular y no hay "
                         "señales.")
        elif not bool(np.isfinite(sigma.iloc[last])):
            notes.append("Sin volumen en la sesión actual: el VWAP o sus bandas no están "
                         "disponibles.")
        touches = self._touch_markers(df, touch_long, touch_short, conds)
        return Analysis(
            overlays=self._overlays(df, p, vb.upper, vb.lower, vwap, levels, slope, adx,
                                    anchor, touches, signals),
            panes=(
                PaneSpec(id="slope", title="Pendiente del VWAP (ATR por vela)",
                         ref_lines=(RefLine(value=0.0),) if slope_min <= 0 else (
                             RefLine(value=slope_min, label="mín.", role="warn"),
                             RefLine(value=0.0),
                             RefLine(value=-slope_min, label="mín.", role="warn"))),
                PaneSpec(id="regime", title=f"Régimen: ADX({ADX_PERIOD})", ref_lines=(
                    RefLine(value=adx_min, label="mínimo", role="warn"),) if adx_min > 0
                    else ()),
            ),
            panel=self._panel(df, p, ctx, last, vwap, sigma, z, slope, adx, above, below,
                              ext_up, ext_dn, levels, since, anchor_mode, atr),
            checklist=self._checklist(p, last, conds, z, warm_bars, slope, adx),
            signals=signals, notes=notes,
        )

    # ------------------------------------------------------------------ pieces
    def _signals(
        self, df: pd.DataFrame, p: Params, ctx: StrategyContext,
        conds: dict[Side, dict[str, pd.Series]], atr: pd.Series, vwap: pd.Series,
        levels: pd.DataFrame,
    ) -> list[Signal]:
        pb = p.get_int("pullback_bars")
        pad = p.get_float("stop_pad_atr")
        rules = StopRules(min_atr=p.get_float("min_stop_atr"),
                          max_atr=p.get_float("max_stop_atr"),
                          max_cost_r=p.get_float("max_cost_r"))
        closed = kit.closed_mask(df)
        lows = df["low"].to_numpy(dtype=np.float64)
        highs = df["high"].to_numpy(dtype=np.float64)
        sess_high = levels["session_high"]
        sess_low = levels["session_low"]
        candidates: list[tuple[int, Side]] = []
        for side in ("long", "short"):
            mask = closed.copy()
            for cond in conds[side].values():
                mask &= cond.fillna(False).to_numpy(dtype=bool)
            candidates += [(int(i), side) for i in np.flatnonzero(mask)]
        candidates.sort()

        out: list[Signal] = []
        last_pos: dict[Side, int] = {"long": -10**9, "short": -10**9}
        for pos, side in candidates:
            if pos - last_pos[side] <= pb:
                continue
            a, v = kit.at(atr, pos), kit.at(vwap, pos)
            win = slice(max(0, pos - pb + 1), pos + 1)
            if side == "long":
                stop = min(float(np.nanmin(lows[win])), v) - pad * a
                extreme = kit.at(sess_high, pos)
            else:
                stop = max(float(np.nanmax(highs[win])), v) + pad * a
                extreme = kit.at(sess_low, pos)
            word = "alcista" if side == "long" else "bajista"
            reason = (f"Retroceso al VWAP en tendencia {word} y vela de reanudación a favor"
                      if p.get_str("depth") == "vwap" else
                      f"Retroceso a la banda de 1σ del VWAP en tendencia {word} y vela de "
                      "reanudación a favor")
            attempts: list[tuple[float | None, float | None]] = []
            if p.get_str("target_mode") == "extreme" and np.isfinite(extreme):
                attempts.append((extreme, None))
            attempts.append((None, p.get_float("rr")))
            for target, rr in attempts:
                res = make_signal(
                    df, pos, ctx, side=side, stop=stop, target=target, rr=rr,
                    min_rr=1.0 if target is not None else None, atr=a, rules=rules,
                    max_hold_bars=p.get_int("max_hold_bars"), reason=reason,
                    tags=("pullback", "trend", "vwap"),
                    invalidation="Se invalida si el precio toca el stop o cierra al otro lado "
                                 "del VWAP antes de ejecutar, o si la sesión se reinicia.",
                )
                if isinstance(res, Signal):
                    out.append(res)
                    last_pos[side] = pos
                    break
        return out

    def _touch_markers(
        self, df: pd.DataFrame, touch_long: pd.Series, touch_short: pd.Series,
        conds: dict[Side, dict[str, pd.Series]],
    ) -> list[Marker]:
        """Velas que tocan el nivel con la tendencia ya establecida (contexto)."""
        times = kit.times_of(df)
        out: list[Marker] = []
        sides: tuple[tuple[Side, pd.Series, MarkerPosition], ...] = (
            ("long", touch_long, "below"), ("short", touch_short, "above"))
        for side, touch, where in sides:
            c = conds[side]
            ctxt = (c["session"] & c["slope"] & c["side"] & c["extension"] & touch)
            out += [Marker(time=int(times[i]), position=where, shape="circle", role="neutral")
                    for i in np.flatnonzero(ctxt.fillna(False).to_numpy(dtype=bool)).tolist()]
        out.sort(key=lambda m: m.time)
        return out

    def _overlays(
        self, df: pd.DataFrame, p: Params, upper: pd.DataFrame, lower: pd.DataFrame,
        vwap: pd.Series, levels: pd.DataFrame, slope: pd.Series, adx: pd.Series,
        anchor: pd.Series, touches: list[Marker], signals: list[Signal],
    ) -> list[Overlay]:
        slope_min = p.get_float("slope_min_atr")
        return [
            kit.band("band_1", "VWAP ±1σ", upper["1.0"], lower["1.0"], role="muted"),
            kit.band("band_2", "VWAP ±2σ", upper["2.0"], lower["2.0"], role="muted",
                     fill=False, style="dotted", visible=False),
            kit.line("vwap", "VWAP de sesión", vwap, role="primary", width=2),
            kit.segments("session_high", "Máximo de sesión", kit.steps_to_segments(
                levels["session_high"], df.index, label="Máx.", min_bars=3), role="bear",
                style="dotted"),
            kit.segments("session_low", "Mínimo de sesión", kit.steps_to_segments(
                levels["session_low"], df.index, label="Mín.", min_bars=3), role="bull",
                style="dotted"),
            kit.markers("touches", "Toques al nivel con tendencia", touches, role="neutral",
                        visible=False),
            kit.signal_markers(signals),
            kit.histogram("vwap_slope", "Pendiente del VWAP (ATR/vela)", slope, pane="slope",
                          bar_roles=[
                              ("bull" if x >= slope_min else "bear" if x <= -slope_min else
                               "muted") if np.isfinite(x) and slope_min > 0 else None
                              for x in slope.to_numpy(dtype=np.float64).tolist()],
                          decimals=3),
            kit.line("adx", f"ADX({ADX_PERIOD})", adx, pane="regime", role="primary", decimals=2),
        ]

    def _panel(
        self, df: pd.DataFrame, p: Params, ctx: StrategyContext, i: int, vwap: pd.Series,
        sigma: pd.Series, z: pd.Series, slope: pd.Series, adx: pd.Series, above: pd.Series,
        below: pd.Series, ext_up: pd.Series, ext_dn: pd.Series, levels: pd.DataFrame,
        since: pd.Series, anchor_mode: str, atr: pd.Series,
    ) -> list[PanelItem]:
        close = kit.at(df["close"], i)
        v, s, zi = kit.at(vwap, i), kit.at(sigma, i), kit.at(z, i)
        sl, ax, a = kit.at(slope, i), kit.at(adx, i), kit.at(atr, i)
        slope_min, adx_min = p.get_float("slope_min_atr"), p.get_float("adx_min")
        if np.isfinite(zi):
            z_read = (f"precio {fnum(abs(zi), 1)}σ "
                      f"{'por encima' if zi >= 0 else 'por debajo'} del VWAP")
        else:
            z_read = "sin σ: sesión sin volumen o recién anclada"
        sl_tone: Tone
        if np.isfinite(sl):
            if slope_min > 0 and sl >= slope_min:
                sl_read, sl_tone = f"VWAP subiendo {fnum(sl, 3)} ATR por vela", "bull"
            elif slope_min > 0 and sl <= -slope_min:
                sl_read, sl_tone = f"VWAP bajando {fnum(abs(sl), 3)} ATR por vela", "bear"
            else:
                sl_read, sl_tone = "VWAP casi plano: sin tendencia de sesión", "warn"
        else:
            sl_read, sl_tone = "sin datos suficientes", "neutral"
        side_tone: Tone
        share_up, share_dn = kit.at(above, i), kit.at(below, i)
        if share_up >= SIDE_SHARE:
            side_val, side_read, side_tone = share_up, "el precio vive por encima del VWAP", "bull"
        elif share_dn >= SIDE_SHARE:
            side_val, side_read, side_tone = share_dn, "el precio vive por debajo del VWAP", "bear"
        else:
            side_val = max(share_up, share_dn) if np.isfinite(share_up) else float("nan")
            side_read, side_tone = "el precio cruza el VWAP en ambos sentidos", "warn"
        e_up, e_dn = kit.at(ext_up, i), kit.at(ext_dn, i)
        ext_val, ext_up_side = (e_up, True) if (e_up >= e_dn or not np.isfinite(e_dn)) \
            else (e_dn, False)
        sess_high, sess_low = kit.at(levels["session_high"], i), kit.at(levels["session_low"], i)
        return [
            kit.item("VWAP", "VWAP de sesión", v, "price",
                     f"cierre {fsigned((kit.div(close, v) - 1) * 100)} % respecto al VWAP"),
            kit.item("VWAP", "Distancia al VWAP", zi, "sigma", z_read,
                     "warn" if np.isfinite(zi) and abs(zi) > 2 else "neutral"),
            kit.item("VWAP", "σ de sesión", kit.div(s, close) * 100, "pct",
                     f"una σ equivale a {fpct(kit.div(s, close) * 100, 3)} del precio"),
            kit.item("Tendencia", "Pendiente del VWAP", sl, "atr", sl_read, sl_tone),
            kit.item("Tendencia", "Cierres del lado de la tendencia", side_val * 100, "pct",
                     f"{side_read} (últimas {SIDE_BARS} velas)", side_tone),
            kit.item("Régimen", f"ADX({ADX_PERIOD})", ax, "float",
                     "tendencia fuerte" if ax > 25 else "sin tendencia" if ax < 20
                     else "zona gris",
                     "warn" if adx_min > 0 and ax < adx_min else "neutral"),
            kit.item("Pullback", f"Máxima extensión ({EXT_BARS} velas)", ext_val, "sigma",
                     f"el precio llegó a {fnum(ext_val, 1)}σ "
                     f"{'sobre' if ext_up_side else 'bajo'} el VWAP"
                     if np.isfinite(ext_val) else "sin datos suficientes",
                     "bull" if ext_up_side and ext_val >= p.get_float("ext_sigma")
                     else "bear" if not ext_up_side and ext_val >= p.get_float("ext_sigma")
                     else "neutral"),
            kit.item("Sesión", "Máximo de sesión", sess_high, "price",
                     f"{fpct(kit.div(sess_high - close, close) * 100)} sobre el cierre "
                     "(objetivo de largos)"),
            kit.item("Sesión", "Mínimo de sesión", sess_low, "price",
                     f"{fpct(kit.div(close - sess_low, close) * 100)} bajo el cierre "
                     "(objetivo de cortos)"),
            kit.item("Sesión", "Velas desde el ancla",
                     int(kit.at(since, i)) if np.isfinite(kit.at(since, i)) else None, "int",
                     f"{fnum(kit.at(since, i) * ctx.tf_minutes / 60, 1)} h de sesión "
                     f"({kit.ANCHOR_NAMES.get(anchor_mode, anchor_mode)})"),
            kit.item("Volatilidad", f"ATR({ATR_PERIOD})", a, "price",
                     f"{fpct(kit.div(a, close) * 100, 3)} del precio"),
        ]

    def _checklist(
        self, p: Params, i: int, conds: dict[Side, dict[str, pd.Series]], z: pd.Series,
        warm_bars: int, slope: pd.Series, adx: pd.Series,
    ) -> list[CheckItem]:
        zi = kit.at(z, i)
        side: Side = "short" if np.isfinite(zi) and zi < 0 else "long"
        cs = {name: bool(series.fillna(False).iat[i]) for name, series in conds[side].items()}
        up = side == "long"
        slope_min, adx_min = p.get_float("slope_min_atr"), p.get_float("adx_min")
        items = [
            kit.check(f"Sesión madura (≥ {warm_bars} velas desde el ancla)", cs["session"],
                      f"evaluado para {'largos' if up else 'cortos'}"),
            kit.check(f"VWAP {'subiendo' if up else 'bajando'}"
                      + (f" (≥ {fnum(slope_min, 2)} ATR/vela)" if slope_min > 0 else ""),
                      cs["slope"], f"pendiente = {fnum(kit.at(slope, i), 3)} ATR/vela"),
        ]
        if adx_min > 0:
            items.append(kit.check(f"ADX ≥ {fnum(adx_min, 0)}", cs["adx"],
                                   f"ADX = {fnum(kit.at(adx, i), 1)}"))
        where = f"Precio {'sobre' if up else 'bajo'} el VWAP la mayor parte de {SIDE_BARS} velas"
        ext_sigma = p.get_float("ext_sigma")
        if ext_sigma > 0:
            items.append(kit.check(
                f"{where} y alejamiento previo ≥ {fnum(ext_sigma, 1)}σ",
                cs["side"] and cs["extension"],
                f"lado del VWAP {'sí' if cs['side'] else 'no'}, "
                f"alejamiento {'sí' if cs['extension'] else 'no'}"))
        else:
            items.append(kit.check(where, cs["side"]))
        level = ("la banda de 1σ" if p.get_str("depth") == "band" else "el VWAP")
        items += [
            kit.check(f"Retroceso hasta {level} en las últimas {p.get_int('pullback_bars')} "
                      "velas", cs["pullback"], "sin cierres que lo rompan"),
            kit.check("Vela de reanudación", cs["trigger"],
                      f"{'alcista' if up else 'bajista'}, cierre {'sobre' if up else 'bajo'} "
                      "el VWAP y el cierre anterior"),
        ]
        return items


def _true(df: pd.DataFrame) -> pd.Series:
    return pd.Series(True, index=df.index)

