"""EXP-002 — Retroceso a la EMA rápida en tendencia, con entrada LÍMITE (maker) desde el diseño.

En el catálogo como no validada (EXP-002 y EXP-009, ver ``validation.py``).

Reglas (largo; el corto es el espejo), con datos hasta el cierre de cada vela ``t``:

1. Tendencia: ``EMA_fast > EMA_slow``, cierre sobre la ``EMA_slow`` y ADX(14) ``>= adx_min``
   (0 desactiva). Además el nivel de la orden debe quedar POR ENCIMA de la EMA lenta: una
   compra en la EMA rápida que ya está en la lenta no es un retroceso, es la tendencia
   fallando.
2. Nivel de la orden: ``L = EMA_fast - offset_atr · ATR(14)``, redondeado al tick HACIA ABAJO
   (más lejos del precio: nunca se coloca por encima del nivel teórico).
3. Distancia ``d = (mínimo - L) / ATR``. ``d <= 0`` = la vela ya tocó el nivel.
4. Episodio (impulso → retroceso), sin mirar al futuro:

   - empieza ("listo") en una vela de tendencia en la que el precio está separado del nivel
     más de ``near_atr`` ATR (``d > near_atr``): hubo impulso;
   - se arma la orden en la PRIMERA vela posterior del episodio con ``0 < d <= near_atr``: el
     precio se ha acercado al nivel sin tocarlo (el mínimo de la vela de armado queda
     estrictamente por encima del precio de la orden, como en fvg_bos_continuation);
   - el episodio termina al armar (UNA orden por episodio), al tocar el nivel sin orden
     (``d <= 0``) o al romperse la tendencia. Mientras la orden está viva no se arma otra
     ni empieza otro episodio; la vela en la que la orden termina (se ejecuta, se cancela o
     caduca) tampoco arma. Tras una orden caducada o cancelada, el siguiente episodio exige
     un impulso NUEVO (``d > near_atr``), no basta seguir cerca del nivel.

   Un intento por episodio: si ``make_signal`` rechaza el plan (coste, riesgo), el episodio
   se consume igual (no se reintenta en cada vela).

Orden: compra LIMITADA en ``L`` (maker), válida ``expiry_bars`` velas. Stop a mercado en
``L - stop_atr · ATR`` (taker; ``make_signal`` lo amplía al suelo por coste, ver abajo).
Objetivo, también una límite (maker): ``rr`` R (modo ``rr``, por defecto) o el máximo del
impulso (modo ``impulse``, solo si paga ``min_rr`` R netos; si no, ``rr`` R).

Cancelación (``cancel_if_close_beyond``): cierre POR ENCIMA del máximo del impulso (el
máximo desde el inicio del tramo sin tocar el nivel hasta la vela de armado). Decisión de
mecanismo, distinta del "cierre bajo la EMA lenta" del borrador: una compra limitada SOBRE
la EMA lenta nunca puede ver un cierre bajo la EMA lenta sin que el precio haya cruzado
antes la entrada (mínimo <= cierre < EMA lenta < entrada), así que esa cancelación solo
actuaría sobre órdenes ya ejecutadas: no cancela nada. La cancelación útil para una límite
es la del lado del precio: si una vela cierra sobre el máximo del impulso, el retroceso no
llegó, empieza otra pierna y la orden a la EMA antigua queda rancia (llenarla después sería
comprar un retroceso más profundo que la EMA actual). El nuevo impulso abre otro episodio.

Suelo de stop por coste (``plan.make_signal`` / ``StopRules``): el stop se amplía hasta la
distancia mínima con la que comisiones + slippage de una salida en stop no superan
``max_cost_r`` R (entrada maker 2 pb + salida taker 6 pb con los costes por defecto →
≈ 23 pb de la entrada); si esa distancia supera ``max_stop_atr`` ATR el setup se descarta
(contado en ``rejected_by_cost``). En 1h–4h el ATR suele estar muy por encima de ese suelo.
El stop aquí es puramente por ATR, así que ``StopRules.min_atr = 0``.

Entrada a mercado (``entry_mode = "market"``, control de EXP-002): EXP-002 encontró una fuerte
selección adversa en los llenados de la límite, y los setups cuya orden NO se llenó habrían
ganado entrando a mercado en la señal. Este modo prueba la misma señal sin ese sesgo: en la
vela en la que la variante límite armaría su orden (misma máquina de episodios, mismas reglas
de impulso y cercanía, un intento por episodio) se emite una entrada A MERCADO al cierre de
esa vela (``entry`` = cierre, como el resto de señales a mercado). El stop es el mismo nivel
estructural del plan límite, ``L - stop_atr · ATR`` (``L`` = nivel de la EMA, tick hacia
fuera), de modo que 1R se mide desde el cierre hasta ese nivel, con las mismas reglas de
suelo por coste y de ``max_stop_atr`` de ``make_signal`` (como la entrada está más cerca del
precio que ``L``, el stop efectivo es más ancho que ``stop_atr`` ATR y puede rechazarse por
``max_stop_atr``). El objetivo es ``rr`` R desde la entrada a mercado (en modo ``impulse``,
el extremo del impulso solo si paga ``min_rr`` R netos; si no, ``rr`` R). No hay orden viva ni
``cancel_if_close_beyond``: tras la entrada el episodio termina y el siguiente exige un
impulso NUEVO, igual que tras una orden ejecutada o cancelada. Como no hay orden pendiente
que bloquee, tras la señal a mercado la máquina vuelve a estar libre al instante, así que una
serie de episodios puede diferir de la de la variante límite después del primero. Con ``entry_mode = "limit"`` (por defecto) las
señales son exactamente las de antes.

:func:`approach_orders` (la máquina de episodios) y :func:`tick_levels` los reutiliza
``range_edge_limit``.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from strategies import kit
from strategies.base import Strategy, register
from strategies.params import ParamSpec, Params
from strategies.plan import Rejected, StopRules, make_signal, round_price
from strategies.text import fnum, fpct
from strategies.types import (
    Analysis,
    CheckItem,
    Overlay,
    PanelItem,
    PaneSpec,
    RefLine,
    Role,
    Segment,
    Side,
    Signal,
    StrategyContext,
    Tone,
)

ADX_PERIOD = 14
ATR_PERIOD = 14

FloatArr = NDArray[np.float64]
BoolArr = NDArray[np.bool_]
BuildFn = Callable[[int, int], Signal | Rejected]


# --------------------------------------------------------------------------- shared helpers
def tick_levels(level: FloatArr, tick: float, mode: Literal["down", "up"]) -> FloatArr:
    """Round every finite level to the tick (``down`` / ``up``, as ``round_price``); NaN stays."""
    out = np.full(level.shape, np.nan, dtype=np.float64)
    for i in np.flatnonzero(np.isfinite(level)).tolist():
        out[i] = round_price(float(level[i]), tick, mode)
    return out


def approach_distance(df: pd.DataFrame, entry: FloatArr, atr: FloatArr, side: Side) -> FloatArr:
    """Distance in ATR from the bar's extreme to the order price (``<= 0`` = touched).

    Long: ``(low - entry) / ATR``; short: ``(entry - high) / ATR``. NaN without ATR.
    """
    lo = df["low"].to_numpy(dtype=np.float64)
    hi = df["high"].to_numpy(dtype=np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        raw = (lo - entry) if side == "long" else (entry - hi)
        out = np.where(np.isfinite(atr) & (atr > 0), raw / atr, np.nan)
    return np.asarray(out, dtype=np.float64)


@dataclass
class ApproachResult:
    """Output of :func:`approach_orders` for one side.

    ``ends`` maps the ``bar_time`` of each signal to the position of the bar in which its
    order stopped being live (filled, cancelled or expired); missing = still live at the
    last closed bar. ``ready`` / ``pending`` / ``dist`` describe the last closed bar.
    """

    signals: list[Signal] = field(default_factory=list)
    ends: dict[int, int] = field(default_factory=dict)
    ready: bool = False
    pending: Signal | None = None
    dist: float = float("nan")


def approach_orders(
    df: pd.DataFrame,
    ctx: StrategyContext,
    *,
    side: Side,
    dist: FloatArr,
    valid: BoolArr,
    fresh: BoolArr,
    near_atr: float,
    build: BuildFn,
    market: bool = False,
) -> ApproachResult:
    """Episode machine: at most ONE limit order per approach episode (causal, forward pass).

    With ``market`` the plan returned by ``build`` is a market entry that fills at the close
    of the arming bar: no order stays live (``pending`` is never set), the episode ends at the
    arming bar like a fill (``run_start`` moves past it) and the next one needs a fresh
    impulse. The default (``market=False``) is what ``range_edge_limit`` uses.

    Per closed bar ``t`` (the bar still forming is skipped):

    - while an order is live nothing else happens; it stops being live on the bar that
      crosses its price (strict cross, the bracket fill rule), the bar whose close is beyond
      ``cancel_if_close_beyond``, or the bar that closes at ``expires_at``;
    - ``valid[t]`` false or ``dist[t] <= 0`` (level touched) ends the episode;
    - ``fresh[t]`` opens one (``ready``); a ready episode arms on the first bar with
      ``0 < dist <= near_atr`` by calling ``build(t, run_start)`` and is consumed whether the
      plan is accepted or rejected. ``run_start`` is the first bar after the last reset
      (episode end without order, or a fill), for impulse extremes.
    """
    times = kit.times_of(df)
    tf_s = ctx.tf_seconds
    closed = kit.closed_mask(df)
    lo = df["low"].to_numpy(dtype=np.float64)
    hi = df["high"].to_numpy(dtype=np.float64)
    c = df["close"].to_numpy(dtype=np.float64)
    up = side == "long"
    out = ApproachResult()
    ready = False
    pending: Signal | None = None
    run_start = 0
    for t in range(len(df)):
        if not closed[t]:
            continue
        if pending is not None:
            if int(times[t]) >= pending.expires_at:  # hueco de datos: caducó antes de t
                out.ends[pending.bar_time] = max(t - 1, 0)
                pending = None
            else:
                filled = bool(lo[t] < pending.entry) if up else bool(hi[t] > pending.entry)
                cancelled = bool(pending.closes_beyond(c[t : t + 1])[0])
                if filled or cancelled or int(times[t]) + tf_s >= pending.expires_at:
                    out.ends[pending.bar_time] = t
                    if filled:
                        run_start = t + 1
                    pending = None
                continue
        d = float(dist[t])
        if not (bool(valid[t]) and np.isfinite(d) and d > 0):
            ready = False
            run_start = t + 1
            continue
        if bool(fresh[t]):
            ready = True
        if ready and d <= near_atr:
            ready = False
            res = build(t, run_start)
            if isinstance(res, Signal):
                out.signals.append(res)
                if market:
                    run_start = t + 1  # entrada al cierre de t: el siguiente tramo parte de t+1
                else:
                    pending = res
    last = kit.last_closed_pos(df)
    out.ready, out.pending = ready, pending
    out.dist = float(dist[last]) if last is not None else float("nan")
    return out


def order_segments(
    df: pd.DataFrame, results: list[ApproachResult],
) -> tuple[list[Segment], list[Segment]]:
    """Order price and cancel level of every signal, from arming to the end of the order."""
    times = kit.times_of(df)
    orders: list[Segment] = []
    cancels: list[Segment] = []
    for r in results:
        for s in r.signals:
            end = r.ends.get(s.bar_time)
            t1 = None if end is None else int(times[end])
            long_ = s.side == "long"
            role: Role = ("bull" if long_ else "bear") if s.viable else "muted"
            orders.append(Segment(t0=s.bar_time, t1=t1, price=s.entry,
                                  label=f"Limit {'compra' if long_ else 'venta'}", role=role))
            if s.cancel_if_close_beyond is not None:
                cancels.append(Segment(t0=s.bar_time, t1=t1, price=s.cancel_if_close_beyond,
                                       label="Cancela al cerrar más allá"))
    orders.sort(key=lambda g: g.t0)
    cancels.sort(key=lambda g: g.t0)
    return orders, cancels


def episode_state(r: ApproachResult, near_atr: float) -> str:
    """Spanish one-liner with the state of the episode at the last closed bar."""
    if r.pending is not None:
        return "orden viva"
    if r.ready:
        return f"listo: esperando que el precio se acerque a ≤ {fnum(near_atr)} ATR"
    return f"esperando un alejamiento de más de {fnum(near_atr)} ATR (nuevo episodio)"


# --------------------------------------------------------------------------- strategy
@register
class TrendPullbackLimit(Strategy):
    id = "trend_pullback_limit"
    name = "Retroceso a la EMA en tendencia (límite)"
    summary = ("En tendencia, deja una compra (o venta) limitada en la EMA rápida cuando el "
               "precio se acerca a ella tras un impulso, sin haberla tocado.")
    description = (
        "Versión maker del pullback en tendencia: con la EMA rápida sobre la lenta, el precio "
        "sobre la lenta y ADX suficiente, tras un impulso que separa el precio de la EMA "
        "rápida se coloca una orden limitada en esa EMA (menos un margen opcional en ATR) en "
        "cuanto el precio se acerca sin tocarla. Una orden por episodio; se cancela si una "
        "vela cierra sobre el máximo del impulso (empieza otra pierna) y caduca a las pocas "
        "velas. Stop a k ATR y objetivo a R fijo (o en el máximo del impulso). NO usar en "
        "rangos (las EMAs se entrelazan y cada toque es ruido), tras retrocesos que "
        "atraviesan la EMA lenta ni en temporalidades bajas, donde el coste pesa más. "
        "Con la entrada a mercado (control), la misma señal entra al cierre de la vela de "
        "armado, sin orden pendiente."
    )
    category = "trend"
    recommended_tfs = ("1h", "2h", "4h")
    min_bars = 60
    session_based = False
    code_rev = 1
    evidence = "folclore"
    evidence_note = (
        "Sin fuente primaria para la regla concreta de comprar el toque de la EMA; la "
        "continuación de tendencia tiene literatura en diario (momentum de series temporales, "
        "Moskowitz et al. 2012) pero no en intradía con entrada limitada."
    )
    param_specs = (
        ParamSpec(name="ema_fast", label="EMA rápida", kind="int", default=20, min=5, max=100,
                  group="Tendencia",
                  description="Periodo de la EMA en la que se coloca la orden."),
        ParamSpec(name="ema_slow", label="EMA lenta", kind="int", default=50, min=10, max=300,
                  group="Tendencia", description="Periodo de la EMA que define la tendencia."),
        ParamSpec(name="adx_min", label="ADX mínimo", kind="float", default=20.0, min=0.0,
                  max=60.0, step=1.0, group="Tendencia",
                  description="ADX(14) mínimo para armar; 0 desactiva el filtro."),
        ParamSpec(name="offset_atr", label="Margen bajo la EMA (ATR)", kind="float",
                  default=0.0, min=0.0, max=2.0, step=0.05, group="Señal",
                  description="La orden se coloca a este margen más allá de la EMA rápida."),
        ParamSpec(name="entry_mode", label="Entrada", kind="choice", default="limit",
                  choices=("limit", "market"),
                  choice_labels=("Límite en la EMA rápida (maker)",
                                 "A mercado al cierre de la vela de armado (control)"),
                  group="Señal",
                  description="Orden limitada en el nivel de la EMA, o entrada a mercado al "
                              "cierre de la vela en la que se armaría la orden (el stop sigue "
                              "en el nivel estructural; sin orden pendiente)."),
        ParamSpec(name="expiry_bars", label="Validez de la orden (velas)", kind="int",
                  default=6, min=1, max=100, group="Señal",
                  description="Si el retroceso no llega en estas velas la orden caduca (no "
                              "aplica a la entrada a mercado)."),
        ParamSpec(name="near_atr", label="Cercanía para armar (ATR)", kind="float",
                  default=1.0, min=0.1, max=5.0, step=0.1, group="Señal", advanced=True,
                  description="Se arma cuando el mínimo está a esta distancia del nivel o "
                              "menos; antes el precio debe haberse alejado más que esto."),
        ParamSpec(name="stop_atr", label="Stop (ATR)", kind="float", default=1.5, min=0.5,
                  max=5.0, step=0.1, group="Gestión",
                  description="Distancia del stop a la entrada en ATR(14)."),
        ParamSpec(name="target_mode", label="Objetivo", kind="choice", default="rr",
                  choices=("rr", "impulse"),
                  choice_labels=("R:R fijo", "Extremo del impulso"), group="Gestión",
                  description="R:R fijo, o el extremo del impulso si paga el R:R mínimo."),
        ParamSpec(name="rr", label="R:R objetivo", kind="float", default=2.0, min=0.5,
                  max=10.0, step=0.1, group="Gestión", description="Múltiplo de R del T1."),
        ParamSpec(name="min_rr", label="R:R mínimo del impulso", kind="float", default=1.0,
                  min=0.5, max=5.0, step=0.1, group="Gestión", advanced=True,
                  description="El extremo del impulso solo sirve de objetivo si paga esto "
                              "(neto); si no, se usa el R:R fijo."),
        ParamSpec(name="max_stop_atr", label="Stop máximo (ATR)", kind="float", default=3.0,
                  min=0.5, max=10.0, step=0.1, group="Gestión", advanced=True,
                  description="Si el suelo por coste exige un stop más ancho, no se opera."),
        ParamSpec(name="max_hold_bars", label="Duración máxima (velas)", kind="int",
                  default=48, min=1, max=1000, group="Gestión", advanced=True,
                  description="Salida por tiempo desde la ejecución."),
        ParamSpec(name="max_cost_r", label="Coste máximo (R)", kind="float", default=0.35,
                  min=0.05, max=2.0, step=0.05, group="Gestión", advanced=True,
                  description="Por encima de este coste ida y vuelta en R el plan no es viable."),
    )

    def check_params(self, params: Params) -> None:
        if params.get_int("ema_fast") >= params.get_int("ema_slow"):
            raise ValueError("la EMA rápida debe ser más corta que la lenta")
        if params.get_float("stop_atr") > params.get_float("max_stop_atr"):
            raise ValueError("el stop no puede superar el stop máximo")

    def warmup_bars(self, params: Params) -> int:
        return max(params.get_int("ema_slow") + 1, 2 * ADX_PERIOD + 1, ATR_PERIOD + 1) + 1

    def history_bars(self, params: Params, tf_minutes: int) -> int:
        """La EMA lenta, el ADX y el ATR asentados, más un margen para los episodios de
        tendencia que empezaron antes de la ventana."""
        return max(kit.cross_bars(params.get_int("ema_slow")),
                   kit.wilder_bars(max(ADX_PERIOD, ATR_PERIOD))) + self.min_bars

    def compute(self, df: pd.DataFrame, params: Params, ctx: StrategyContext) -> Analysis:
        p = params
        fast, slow = p.get_int("ema_fast"), p.get_int("ema_slow")
        c = df["close"]
        ef_s, es_s = kit.safe_ema(c, fast), kit.safe_ema(c, slow)
        atr_s, adx_s = kit.safe_atr(df, ATR_PERIOD), kit.safe_adx(df, ADX_PERIOD)
        ef, es = ef_s.to_numpy(dtype=np.float64), es_s.to_numpy(dtype=np.float64)
        atr, adx = atr_s.to_numpy(dtype=np.float64), adx_s.to_numpy(dtype=np.float64)
        ca = c.to_numpy(dtype=np.float64)
        off, near = p.get_float("offset_atr"), p.get_float("near_atr")
        adx_min = p.get_float("adx_min")
        with np.errstate(invalid="ignore"):
            adx_ok = adx >= adx_min if adx_min > 0 else np.ones(len(df), dtype=bool)
            atr_ok = np.isfinite(atr) & (atr > 0)
            entry = {
                "long": tick_levels(ef - off * atr, ctx.tick_size, "down"),
                "short": tick_levels(ef + off * atr, ctx.tick_size, "up"),
            }
            valid: dict[Side, BoolArr] = {
                "long": (ef > es) & (ca > es) & adx_ok & atr_ok & (entry["long"] > es),
                "short": (ef < es) & (ca < es) & adx_ok & atr_ok & (entry["short"] < es),
            }
        results: dict[Side, ApproachResult] = {}
        for side in ("long", "short"):
            dist = approach_distance(df, entry[side], atr, side)
            with np.errstate(invalid="ignore"):
                fresh = valid[side] & (dist > near)
            results[side] = approach_orders(
                df, ctx, side=side, dist=dist, valid=valid[side], fresh=fresh,
                near_atr=near, build=self._builder(df, p, ctx, side, entry[side], atr, adx),
                market=p.get_str("entry_mode") == "market",
            )
        signals = results["long"].signals + results["short"].signals

        last = kit.last_closed_pos(df)
        assert last is not None  # analyze garantiza velas cerradas suficientes
        side_now: Side = "long" if not (kit.at(ef, last) < kit.at(es, last)) else "short"
        return Analysis(
            overlays=self._overlays(df, p, ef_s, es_s, atr, adx_s, results, signals),
            panes=(PaneSpec(id="regime", title=f"Régimen: ADX({ADX_PERIOD})",
                            ref_lines=(RefLine(value=adx_min, label="ADX mín.", role="warn"),)
                            if adx_min > 0 else (), fixed_range=(0, 100)),),
            panel=self._panel(df, p, ctx, last, ef, es, atr, adx, results[side_now], side_now),
            checklist=self._checklist(p, last, ef, es, ca, adx_ok, results[side_now],
                                      side_now, int(kit.times_of(df)[last])),
            signals=signals,
        )

    # ------------------------------------------------------------------ signals
    def _builder(
        self, df: pd.DataFrame, p: Params, ctx: StrategyContext, side: Side, entry: FloatArr,
        atr: FloatArr, adx: FloatArr,
    ) -> BuildFn:
        rules = StopRules(min_atr=0.0, max_atr=p.get_float("max_stop_atr"),
                          max_cost_r=p.get_float("max_cost_r"))
        hi = df["high"].to_numpy(dtype=np.float64)
        lo = df["low"].to_numpy(dtype=np.float64)
        up = side == "long"
        fast, off = p.get_int("ema_fast"), p.get_float("offset_atr")
        k, dec = p.get_float("stop_atr"), ctx.price_decimals
        where = f"EMA {fast}" + (f" {'−' if up else '+'} {fnum(off)} ATR" if off > 0 else "")
        market = p.get_str("entry_mode") == "market"

        def build(t: int, run_start: int) -> Signal | Rejected:
            e, a = float(entry[t]), float(atr[t])
            stop = e - k * a if up else e + k * a
            span = slice(min(run_start, t), t + 1)
            impulse = float(np.nanmax(hi[span]) if up else np.nanmin(lo[span]))
            cancel = impulse if np.isfinite(impulse) else None
            trend_txt = f"Tendencia {'alcista' if up else 'bajista'} (ADX {fnum(adx[t], 0)})"
            if market:
                reason = (f"{trend_txt}: {'compra' if up else 'venta'} a mercado al cierre, "
                          f"cerca de la {where} sin haberla tocado, tras un impulso")
                invalidation = (f"Se invalida si el precio toca el stop ({fnum(stop, dec)}, "
                                f"{fnum(k)} ATR más allá de la {where}) antes del objetivo.")
            else:
                reason = (f"{trend_txt}: {'compra' if up else 'venta'} limitada en la "
                          f"{where} tras un impulso")
                invalidation = (f"La orden se cancela si una vela cierra "
                                f"{'por encima del máximo' if up else 'por debajo del mínimo'} "
                                f"del impulso ({fnum(impulse, dec)}) y caduca a las "
                                f"{p.get_int('expiry_bars')} velas sin retroceso.")
            attempts: list[tuple[float | None, float | None, float | None]] = []
            if p.get_str("target_mode") == "impulse" and cancel is not None:
                attempts.append((impulse, None, p.get_float("min_rr")))
            attempts.append((None, p.get_float("rr"), None))
            res: Signal | Rejected = Rejected("sin intento")
            for target, rr, min_rr in attempts:
                tgt_tag = "impulse_target" if target is not None else "rr_target"
                if market:
                    # entrada = cierre de la vela de armado (entry=None); sin vida de orden
                    res = make_signal(
                        df, t, ctx, side=side, stop=stop, entry_type="market",
                        target=target, rr=rr, min_rr=min_rr, atr=a, rules=rules,
                        max_hold_bars=p.get_int("max_hold_bars"), reason=reason,
                        tags=("pullback", "trend", "market", tgt_tag),
                        invalidation=invalidation,
                    )
                else:
                    res = make_signal(
                        df, t, ctx, side=side, stop=stop, entry=e, entry_type="limit",
                        target=target, rr=rr, min_rr=min_rr, atr=a, rules=rules,
                        expiry_bars=p.get_int("expiry_bars"),
                        max_hold_bars=p.get_int("max_hold_bars"), reason=reason,
                        tags=("pullback", "trend", "limit", tgt_tag),
                        invalidation=invalidation, cancel_if_close_beyond=cancel,
                    )
                if isinstance(res, Signal):
                    return res
            return res

        return build

    # ------------------------------------------------------------------ drawing
    def _overlays(
        self, df: pd.DataFrame, p: Params, ef: pd.Series, es: pd.Series, atr: FloatArr,
        adx: pd.Series, results: dict[Side, ApproachResult], signals: list[Signal],
    ) -> list[Overlay]:
        fast, slow, off = p.get_int("ema_fast"), p.get_int("ema_slow"), p.get_float("offset_atr")
        efa, esa = ef.to_numpy(dtype=np.float64), es.to_numpy(dtype=np.float64)
        with np.errstate(invalid="ignore"):
            level = np.where(efa >= esa, efa - off * atr, efa + off * atr)
        orders, cancels = (order_segments(df, [results["long"], results["short"]])
                           if p.get_str("entry_mode") != "market" else ([], []))
        return [
            kit.line("ema_fast", f"EMA {fast}", ef, role="primary", width=2),
            kit.line("ema_slow", f"EMA {slow}", es, role="tertiary", width=2),
            kit.line("order_level", f"Nivel de la orden (EMA {fast} ∓ {fnum(off)} ATR)", level,
                     role="secondary", style="dotted", visible=off > 0),
            kit.segments("orders", "Órdenes limitadas", orders, role="neutral",
                         style="dashed", width=2),
            kit.segments("cancel_levels", "Cancelación (extremo del impulso)", cancels,
                         role="muted", style="dotted"),
            kit.signal_markers(signals),
            kit.line("adx", f"ADX({ADX_PERIOD})", adx, pane="regime", role="primary",
                     decimals=2),
        ]

    def _panel(
        self, df: pd.DataFrame, p: Params, ctx: StrategyContext, i: int, ef: FloatArr,
        es: FloatArr, atr: FloatArr, adx: FloatArr, r: ApproachResult, side: Side,
    ) -> list[PanelItem]:
        fast, slow = p.get_int("ema_fast"), p.get_int("ema_slow")
        dec = ctx.price_decimals
        close, f, s = kit.at(df["close"], i), kit.at(ef, i), kit.at(es, i)
        a, ax = kit.at(atr, i), kit.at(adx, i)
        tone: Tone = "bull" if f > s else "bear" if f < s else "neutral"
        order = (f"Alcista ({fast} > {slow})" if f > s else f"Bajista ({fast} < {slow})"
                 if f < s else "Sin datos")
        vs_slow = (kit.div(close, s) - 1) * 100
        up = side == "long"
        items = [
            kit.item("Tendencia", f"EMA {fast} / EMA {slow}", order, "text",
                     f"EMA rápida {fnum(kit.div(f - s, a))} ATR "
                     f"{'sobre' if f >= s else 'bajo'} la lenta", tone),
            kit.item("Tendencia", f"Cierre respecto a la EMA {slow}", vs_slow, "pct",
                     f"cierre {fpct(vs_slow)} respecto a la EMA lenta", kit.tone_of(vs_slow)),
            kit.item("Régimen", f"ADX({ADX_PERIOD})", ax, "float",
                     "tendencia fuerte" if ax > 25 else "sin tendencia" if ax < 20
                     else "zona gris",
                     "warn" if p.get_float("adx_min") > 0 and not ax >= p.get_float("adx_min")
                     else "neutral"),
            kit.item("Setup", "Distancia al nivel de la orden", r.dist, "atr",
                     f"{'mínimo' if up else 'máximo'} a {fnum(r.dist)} ATR del nivel"
                     if np.isfinite(r.dist) else "sin nivel (calentamiento)",
                     "warn" if np.isfinite(r.dist) and r.dist <= 0 else "neutral"),
            kit.item("Setup", "Episodio", episode_state(r, p.get_float("near_atr")), "text",
                     f"evaluado para {'largos' if up else 'cortos'}"),
        ]
        if r.pending is not None:
            sg = r.pending
            items.append(kit.item(
                "Setup", f"Orden {'compra' if sg.side == 'long' else 'venta'} limit", sg.entry,
                "price", f"stop {fnum(sg.stop, dec)}, T1 {fnum(sg.targets[0], dec)}, cancela "
                         f"al cerrar más allá de {fnum(sg.cancel_if_close_beyond, dec)}",
                "bull" if sg.side == "long" else "bear"))
        elif p.get_str("entry_mode") != "market":  # a mercado no hay orden que mostrar
            items.append(kit.item("Setup", "Orden limitada vigente", "ninguna", "text",
                                  "sin orden viva"))
        items.append(kit.item("Volatilidad", f"ATR({ATR_PERIOD})", a, "price",
                              f"{fpct(kit.div(a, close) * 100, 3)} del precio"))
        return items

    def _checklist(
        self, p: Params, i: int, ef: FloatArr, es: FloatArr, c: FloatArr, adx_ok: BoolArr,
        r: ApproachResult, side: Side, last_time: int,
    ) -> list[CheckItem]:
        fast, slow = p.get_int("ema_fast"), p.get_int("ema_slow")
        near = p.get_float("near_atr")
        up = side == "long"
        f, s, close = kit.at(ef, i), kit.at(es, i), kit.at(c, i)
        trend = (f > s and close > s) if up else (f < s and close < s)
        adx_min = p.get_float("adx_min")
        live = r.pending is not None
        return [
            kit.check(f"EMA {fast} {'>' if up else '<'} EMA {slow} y cierre "
                      f"{'sobre' if up else 'bajo'} la EMA {slow}", trend,
                      f"evaluado para {'largos' if up else 'cortos'}"),
            kit.check(f"ADX({ADX_PERIOD}) ≥ {fnum(adx_min, 0)}" if adx_min > 0
                      else "Filtro ADX desactivado", bool(adx_ok[i])),
            kit.check(f"Impulso previo: precio a más de {fnum(near)} ATR del nivel",
                      r.ready or live, episode_state(r, near)),
            kit.check(f"Nivel sin tocar y a ≤ {fnum(near)} ATR",
                      bool(np.isfinite(r.dist) and 0 < r.dist <= near),
                      f"distancia {fnum(r.dist)} ATR"),
            self._last_check(p, r, live, last_time),
        ]

    @staticmethod
    def _last_check(p: Params, r: ApproachResult, live: bool, last_time: int) -> CheckItem:
        if p.get_str("entry_mode") == "market":
            now = bool(r.signals) and r.signals[-1].bar_time == last_time
            return kit.check("Entrada a mercado en la última vela", now,
                             f"entrada {fnum(r.signals[-1].entry)}" if now else "")
        return kit.check("Orden limitada viva", live,
                         f"entrada {fnum(r.pending.entry)}" if r.pending is not None else "")
