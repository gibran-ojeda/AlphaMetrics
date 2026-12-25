"""EXP-002 — Fade del borde de un rango con orden LÍMITE (maker) en la banda de Bollinger.

En el catálogo como no validada (EXP-002, ver ``validation.py``).

Reglas (largo; el corto es el espejo), con datos hasta el cierre de cada vela ``t``:

1. Régimen lateral: ADX(14) ``<= adx_max`` (0 desactiva) y el ancho de Bollinger sin
   ``bw_expand_bars`` velas seguidas creciendo (0 desactiva; misma regla que
   bollinger_reversion). La expansión sostenida es el aviso de ruptura: con ella no se arma.
2. Mitad inferior: cierre por debajo de la media (SMA ``bb_len``).
3. Nivel de la orden: ``L = banda inferior (bb_len, bb_k σ) - edge_atr · ATR(14)``,
   redondeado al tick HACIA ABAJO. ``d = (mínimo - L) / ATR``; ``d <= 0`` = banda tocada.
4. Episodio (aproximación al borde), sin mirar al futuro (máquina compartida
   :func:`~strategies.library.trend_pullback_limit.approach_orders`):

   - empieza en la PRIMERA vela de la mitad inferior (la anterior cerró en la media o por
     encima: el precio viene de la media hacia el borde) o, ya dentro de la mitad inferior,
     cuando el precio se aleja de la banda más de ``near_atr`` ATR;
   - se arma en la primera vela del episodio con ``0 < d <= near_atr``: cerca del borde y
     sin haberlo tocado (el mínimo de la vela de armado queda estrictamente por encima de la
     orden). Puede ser la propia vela que abre el episodio;
   - termina al armar (UNA orden por episodio), al tocar la banda sin orden, al cerrar en la
     otra mitad o al perder el régimen. Con una orden viva no se arma otra ni empieza otro
     episodio; la vela en la que la orden termina tampoco arma.

   Si ``make_signal`` rechaza el plan (coste, riesgo, R:R) el episodio se consume igual.

Orden: compra LIMITADA en ``L`` (maker), válida ``expiry_bars`` velas. Stop a mercado en
``L - stop_atr · ATR`` (taker; con el suelo por coste de ``make_signal``, ver
trend_pullback_limit). Objetivo, una límite (maker): la media en la vela de armado (modo
``mid``, por defecto: la tesis es la vuelta a la media; se descarta si no paga ``min_rr`` R
netos) o ``rr`` R (modo ``rr``).

Cancelación (``cancel_if_close_beyond``): cierre POR ENCIMA de la media de la vela de armado.
Decisión de mecanismo, distinta del "cierre más allá de la banda en más de X ATR" del
borrador: una compra limitada en la banda inferior no puede ver un cierre X ATR bajo la
banda sin que el precio haya cruzado antes la orden (mínimo <= cierre < banda - X·ATR <
entrada), así que esa regla solo actuaría con la orden ya ejecutada (la protección frente a
la ruptura, una vez dentro, es el stop; antes de armar, el filtro de expansión del ancho).
La cancelación útil para una límite es la del lado del precio: si el precio vuelve a cerrar
sobre la media sin haber tocado el borde, la rotación se completó sin nosotros y la orden en
la banda antigua pertenece a una aproximación que ya no existe; la siguiente bajada abre
otro episodio con la banda del momento.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from strategies import kit
from strategies.base import Strategy, register
from strategies.library.trend_pullback_limit import (
    ApproachResult,
    BoolArr,
    BuildFn,
    FloatArr,
    approach_distance,
    approach_orders,
    episode_state,
    order_segments,
    tick_levels,
)
from strategies.params import ParamSpec, Params
from strategies.plan import Rejected, StopRules, make_signal
from strategies.text import fnum, fpct
from strategies.types import (
    Analysis,
    CheckItem,
    Overlay,
    PanelItem,
    PaneSpec,
    RefLine,
    Side,
    Signal,
    StrategyContext,
    Tone,
)
from volatility import bollinger_bands

ADX_PERIOD = 14
ATR_PERIOD = 14


@register
class RangeEdgeLimit(Strategy):
    id = "range_edge_limit"
    name = "Fade del borde del rango (límite)"
    summary = ("En régimen lateral, deja una compra (o venta) limitada en la banda de "
               "Bollinger cuando el precio se acerca al borde sin haberlo tocado.")
    description = (
        "Versión maker de la reversión en rango: con ADX bajo y el ancho de Bollinger sin "
        "expandirse, cuando el precio baja de la media hacia la banda inferior se coloca una "
        "compra limitada en la banda (más un margen opcional en ATR), antes de que la toque. "
        "Una orden por aproximación; se cancela si el precio vuelve a cerrar sobre la media "
        "sin llenarla y caduca a las pocas velas. Stop a k ATR y objetivo en la media (o a R "
        "fijo). NO usar en tendencia (el precio camina por la banda y la límite se llena "
        "justo antes de la ruptura), tras una compresión fuerte ni con noticias."
    )
    category = "mean_reversion"
    recommended_tfs = ("1h", "2h", "4h")
    min_bars = 60
    session_based = False
    code_rev = 1
    evidence = "mixta"
    evidence_note = (
        "Lento et al. (2007): las bandas de Bollinger sin ventaja consistente frente a comprar "
        "y mantener, aunque una variante contrarian dio retornos positivos en varios "
        "mercados; sin evidencia neta de costes con entrada limitada en perpetuos."
    )
    param_specs = (
        ParamSpec(name="bb_len", label="Periodo de las bandas", kind="int", default=20, min=5,
                  max=100, group="Bandas",
                  description="Velas de la media y la desviación típica de Bollinger."),
        ParamSpec(name="bb_k", label="Anchura (σ)", kind="float", default=2.0, min=1.0,
                  max=4.0, step=0.1, group="Bandas",
                  description="Desviaciones típicas de cada banda: la orden va en la banda."),
        ParamSpec(name="edge_atr", label="Margen fuera de la banda (ATR)", kind="float",
                  default=0.0, min=0.0, max=2.0, step=0.05, group="Bandas", advanced=True,
                  description="La orden se coloca a este margen más allá de la banda."),
        ParamSpec(name="adx_max", label="ADX máximo", kind="float", default=25.0, min=0.0,
                  max=60.0, step=1.0, group="Régimen",
                  description="Solo con ADX(14) igual o por debajo (rango); 0 desactiva."),
        ParamSpec(name="bw_expand_bars", label="Velas de expansión que bloquean", kind="int",
                  default=3, min=0, max=20, group="Régimen", advanced=True,
                  description="No arma si el ancho de banda lleva este número de velas "
                              "seguidas creciendo; 0 desactiva."),
        ParamSpec(name="expiry_bars", label="Validez de la orden (velas)", kind="int",
                  default=3, min=1, max=100, group="Señal",
                  description="Si el precio no llega a la banda en estas velas la orden caduca."),
        ParamSpec(name="near_atr", label="Cercanía para armar (ATR)", kind="float",
                  default=1.0, min=0.1, max=5.0, step=0.1, group="Señal", advanced=True,
                  description="Se arma cuando el mínimo está a esta distancia de la banda o "
                              "menos."),
        ParamSpec(name="stop_atr", label="Stop (ATR)", kind="float", default=1.5, min=0.5,
                  max=5.0, step=0.1, group="Gestión",
                  description="Distancia del stop a la entrada en ATR(14)."),
        ParamSpec(name="target_mode", label="Objetivo", kind="choice", default="mid",
                  choices=("mid", "rr"), choice_labels=("Media (banda central)", "R:R fijo"),
                  group="Gestión", description="La media de la vela de armado o R:R fijo."),
        ParamSpec(name="rr", label="R:R objetivo", kind="float", default=1.5, min=0.5,
                  max=10.0, step=0.1, group="Gestión",
                  description="Múltiplo de R del T1 en el modo R:R fijo."),
        ParamSpec(name="min_rr", label="R:R mínimo a la media", kind="float", default=1.0,
                  min=0.0, max=5.0, step=0.1, group="Gestión", advanced=True,
                  description="En el modo media, descarta la señal si la media no paga esto "
                              "(neto); 0 desactiva."),
        ParamSpec(name="max_stop_atr", label="Stop máximo (ATR)", kind="float", default=3.0,
                  min=0.5, max=10.0, step=0.1, group="Gestión", advanced=True,
                  description="Si el suelo por coste exige un stop más ancho, no se opera."),
        ParamSpec(name="max_hold_bars", label="Duración máxima (velas)", kind="int",
                  default=24, min=1, max=1000, group="Gestión", advanced=True,
                  description="Salida por tiempo desde la ejecución."),
        ParamSpec(name="max_cost_r", label="Coste máximo (R)", kind="float", default=0.35,
                  min=0.05, max=2.0, step=0.05, group="Gestión", advanced=True,
                  description="Por encima de este coste ida y vuelta en R el plan no es viable."),
    )

    def check_params(self, params: Params) -> None:
        if params.get_float("stop_atr") > params.get_float("max_stop_atr"):
            raise ValueError("el stop no puede superar el stop máximo")

    def warmup_bars(self, params: Params) -> int:
        return max(2 * ADX_PERIOD + 1, params.get_int("bb_len") + 2, ATR_PERIOD + 1) + 1

    def history_bars(self, params: Params, tf_minutes: int) -> int:
        """El ADX y el ATR de Wilder asentados: con menos, una señal con el ADX cerca de su
        umbral aparece o no según cuánta historia se cargue. Más la vida de una orden, que
        puede estar puesta desde antes de la ventana."""
        return max(super().history_bars(params, tf_minutes),
                   kit.wilder_bars(max(ADX_PERIOD, ATR_PERIOD))) + params.get_int("expiry_bars")

    def compute(self, df: pd.DataFrame, params: Params, ctx: StrategyContext) -> Analysis:
        p = params
        c = df["close"]
        bb = bollinger_bands(c, p.get_int("bb_len"), p.get_float("bb_k"))
        atr_s, adx_s = kit.safe_atr(df, ATR_PERIOD), kit.safe_adx(df, ADX_PERIOD)
        atr, adx = atr_s.to_numpy(dtype=np.float64), adx_s.to_numpy(dtype=np.float64)
        mid = bb.middle.to_numpy(dtype=np.float64)
        upper = bb.upper.to_numpy(dtype=np.float64)
        lower = bb.lower.to_numpy(dtype=np.float64)
        ca = c.to_numpy(dtype=np.float64)
        expanding = (bb.bandwidth.diff() > 0).fillna(False).to_numpy(dtype=bool)
        expand_run = kit.run_length(expanding)
        adx_max, bw_bars = p.get_float("adx_max"), p.get_int("bw_expand_bars")
        edge, near = p.get_float("edge_atr"), p.get_float("near_atr")
        n = len(df)
        with np.errstate(invalid="ignore"):
            adx_ok = adx <= adx_max if adx_max > 0 else np.ones(n, dtype=bool)
            bw_ok = expand_run < bw_bars if bw_bars > 0 else np.ones(n, dtype=bool)
            regime = adx_ok & bw_ok & np.isfinite(atr) & (atr > 0) & np.isfinite(mid)
            entry = {
                "long": tick_levels(lower - edge * atr, ctx.tick_size, "down"),
                "short": tick_levels(upper + edge * atr, ctx.tick_size, "up"),
            }
            prev_c = np.concatenate(([np.nan], ca[:-1]))
            prev_mid = np.concatenate(([np.nan], mid[:-1]))
            valid: dict[Side, BoolArr] = {
                "long": regime & (ca < mid) & (entry["long"] > 0),
                "short": regime & (ca > mid),
            }
            from_mid: dict[Side, BoolArr] = {
                "long": prev_c >= prev_mid, "short": prev_c <= prev_mid,
            }
        results: dict[Side, ApproachResult] = {}
        for side in ("long", "short"):
            dist = approach_distance(df, entry[side], atr, side)
            with np.errstate(invalid="ignore"):
                fresh = valid[side] & ((dist > near) | from_mid[side])
            results[side] = approach_orders(
                df, ctx, side=side, dist=dist, valid=valid[side], fresh=fresh, near_atr=near,
                build=self._builder(df, p, ctx, side, entry[side], atr, mid),
            )
        signals = results["long"].signals + results["short"].signals

        last = kit.last_closed_pos(df)
        assert last is not None  # analyze garantiza velas cerradas suficientes
        side_now: Side = "short" if kit.at(ca, last) > kit.at(mid, last) else "long"
        refs = (RefLine(value=adx_max, label="ADX máx.", role="warn"),) if adx_max > 0 else ()
        return Analysis(
            overlays=self._overlays(df, p, bb.upper, bb.lower, bb.middle, adx_s, results,
                                    signals),
            panes=(PaneSpec(id="regime", title=f"Régimen: ADX({ADX_PERIOD})", ref_lines=refs,
                            fixed_range=(0, 100)),),
            panel=self._panel(df, p, ctx, last, bb.pct_b, bb.bandwidth, mid, adx, atr,
                              expand_run, results[side_now], side_now),
            checklist=self._checklist(p, last, ca, mid, adx, adx_ok, bw_ok, expand_run,
                                      results[side_now], side_now),
            signals=signals,
        )

    # ------------------------------------------------------------------ signals
    def _builder(
        self, df: pd.DataFrame, p: Params, ctx: StrategyContext, side: Side, entry: FloatArr,
        atr: FloatArr, mid: FloatArr,
    ) -> BuildFn:
        rules = StopRules(min_atr=0.0, max_atr=p.get_float("max_stop_atr"),
                          max_cost_r=p.get_float("max_cost_r"))
        up = side == "long"
        k, dec = p.get_float("stop_atr"), ctx.price_decimals
        band = "inferior" if up else "superior"
        to_mid = p.get_str("target_mode") == "mid"

        def build(t: int, run_start: int) -> Signal | Rejected:
            e, a, m = float(entry[t]), float(atr[t]), float(mid[t])
            stop = e - k * a if up else e + k * a
            reason = (f"Rango (ADX bajo, bandas sin expandirse): {'compra' if up else 'venta'} "
                      f"limitada en la banda {band} ({fnum(p.get_float('bb_k'), 1)}σ) antes de "
                      "que el precio la toque")
            invalidation = (f"La orden se cancela si una vela cierra "
                            f"{'por encima' if up else 'por debajo'} de la media "
                            f"({fnum(m, dec)}) y caduca a las {p.get_int('expiry_bars')} velas.")
            return make_signal(
                df, t, ctx, side=side, stop=stop, entry=e, entry_type="limit",
                target=m if to_mid else None, rr=None if to_mid else p.get_float("rr"),
                min_rr=(p.get_float("min_rr") or None) if to_mid else None, atr=a,
                rules=rules, expiry_bars=p.get_int("expiry_bars"),
                max_hold_bars=p.get_int("max_hold_bars"), reason=reason,
                tags=("mean_reversion", "bollinger", "limit",
                      "mid_target" if to_mid else "rr_target"),
                invalidation=invalidation, cancel_if_close_beyond=m,
            )

        return build

    # ------------------------------------------------------------------ drawing
    def _overlays(
        self, df: pd.DataFrame, p: Params, upper: pd.Series, lower: pd.Series, mid: pd.Series,
        adx: pd.Series, results: dict[Side, ApproachResult], signals: list[Signal],
    ) -> list[Overlay]:
        n, k = p.get_int("bb_len"), p.get_float("bb_k")
        orders, cancels = order_segments(df, [results["long"], results["short"]])
        return [
            kit.band("bb", f"Bollinger ({n}, {fnum(k, 1)}σ)", upper, lower, role="secondary",
                     fill=True),
            kit.line("bb_mid", f"Media SMA {n}", mid, role="primary", width=2),
            kit.segments("orders", "Órdenes limitadas", orders, role="neutral",
                         style="dashed", width=2),
            kit.segments("cancel_levels", "Cancelación (media al armar)", cancels,
                         role="muted", style="dotted"),
            kit.signal_markers(signals),
            kit.line("adx", f"ADX({ADX_PERIOD})", adx, pane="regime", role="primary",
                     decimals=2),
        ]

    def _panel(
        self, df: pd.DataFrame, p: Params, ctx: StrategyContext, i: int, pctb: pd.Series,
        width: pd.Series,
        mid: FloatArr, adx: FloatArr, atr: FloatArr, expand_run: FloatArr, r: ApproachResult,
        side: Side,
    ) -> list[PanelItem]:
        close = kit.at(df["close"], i)
        pb, w, m = kit.at(pctb, i), kit.at(width, i) * 100, kit.at(mid, i)
        ax, a = kit.at(adx, i), kit.at(atr, i)
        run = int(kit.at(expand_run, i) or 0)
        bw_bars = p.get_int("bw_expand_bars")
        pb_tone: Tone = "neutral"
        if not np.isfinite(pb):
            pb_read = "sin datos suficientes"
        elif pb < 0:
            pb_read, pb_tone = "cierre bajo la banda inferior", "warn"
        elif pb > 1:
            pb_read, pb_tone = "cierre sobre la banda superior", "warn"
        else:
            pb_read = f"dentro de las bandas, en su mitad {'alta' if pb >= 0.5 else 'baja'}"
        up = side == "long"
        dec = ctx.price_decimals
        items = [
            kit.item("Bandas", "%B", pb, "ratio", pb_read, pb_tone),
            kit.item("Bandas", f"Media SMA {p.get_int('bb_len')}", m, "price",
                     f"cierre {fnum(abs(kit.div(close - m, a)))} ATR "
                     f"{'sobre' if close >= m else 'bajo'} la media"
                     if np.isfinite(kit.div(close - m, a)) else "sin datos suficientes"),
            kit.item("Bandas", "Ancho de banda", w, "pct",
                     "bandas en expansión sostenida" if bw_bars > 0 and run >= bw_bars
                     else "bandas estables o comprimiéndose"),
            kit.item("Régimen", f"ADX({ADX_PERIOD})", ax, "float",
                     "lateral" if ax < 20 else "tendencia fuerte" if ax > 25 else "zona gris",
                     "warn" if p.get_float("adx_max") > 0 and not ax <= p.get_float("adx_max")
                     else "neutral"),
            kit.item("Régimen", "Velas de expansión de banda", run, "int",
                     f"el ancho lleva {run} velas seguidas creciendo",
                     "warn" if bw_bars > 0 and run >= bw_bars else "neutral"),
            kit.item("Setup", "Distancia a la banda", r.dist, "atr",
                     f"{'mínimo' if up else 'máximo'} a {fnum(r.dist)} ATR del nivel de la "
                     f"orden" if np.isfinite(r.dist) else "sin nivel (calentamiento)",
                     "warn" if np.isfinite(r.dist) and r.dist <= 0 else "neutral"),
            kit.item("Setup", "Episodio", episode_state(r, p.get_float("near_atr")), "text",
                     f"evaluado para {'largos' if up else 'cortos'}"),
        ]
        if r.pending is not None:
            sg = r.pending
            items.append(kit.item(
                "Setup", f"Orden {'compra' if sg.side == 'long' else 'venta'} limit", sg.entry,
                "price", f"stop {fnum(sg.stop, dec)}, T1 {fnum(sg.targets[0], dec)}; cancela "
                         "al cerrar al otro lado de la media",
                "bull" if sg.side == "long" else "bear"))
        else:
            items.append(kit.item("Setup", "Orden limitada vigente", "ninguna", "text",
                                  "sin orden viva"))
        items.append(kit.item("Volatilidad", f"ATR({ATR_PERIOD})", a, "price",
                              f"{fpct(kit.div(a, close) * 100, 3)} del precio"))
        return items

    def _checklist(
        self, p: Params, i: int, c: FloatArr, mid: FloatArr, adx: FloatArr, adx_ok: BoolArr,
        bw_ok: BoolArr, expand_run: FloatArr, r: ApproachResult, side: Side,
    ) -> list[CheckItem]:
        up = side == "long"
        near = p.get_float("near_atr")
        adx_max, bw_bars = p.get_float("adx_max"), p.get_int("bw_expand_bars")
        close, m = kit.at(c, i), kit.at(mid, i)
        half = (close < m) if up else (close > m)
        live = r.pending is not None
        return [
            kit.check(f"Régimen lateral: ADX({ADX_PERIOD}) ≤ {fnum(adx_max, 0)}" if adx_max > 0
                      else "Filtro ADX desactivado", bool(adx_ok[i]),
                      f"ADX = {fnum(kit.at(adx, i), 1)}"),
            kit.check(f"Ancho de banda sin {bw_bars} velas de expansión seguidas"
                      if bw_bars > 0 else "Filtro de expansión desactivado", bool(bw_ok[i]),
                      f"{int(kit.at(expand_run, i) or 0)} velas creciendo"),
            kit.check(f"Cierre en la mitad {'inferior' if up else 'superior'} (al otro lado "
                      "de la media)", bool(half),
                      f"evaluado para {'largos' if up else 'cortos'}"),
            kit.check(f"Banda sin tocar y a ≤ {fnum(near)} ATR",
                      bool(np.isfinite(r.dist) and 0 < r.dist <= near),
                      f"distancia {fnum(r.dist)} ATR"),
            kit.check("Orden limitada viva", live,
                      f"entrada {fnum(r.pending.entry)}" if r.pending is not None else ""),
        ]
