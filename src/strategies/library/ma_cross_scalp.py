"""Cruce de medias para scalping en 1m–3m: entrada límite (maker), a mercado o por ruptura (stop),
suelo de volatilidad en pb.

Versión de ``ma_cross_fast`` pensada para temporalidades muy bajas (interés principal:
XAUUSDT). ``ma_cross_fast`` no sirve en 1m–3m: con entrada y stop a mercado (6 + 6 pb) y
``max_cost_r`` 0,35 su suelo de stop por coste es ≈ 34 pb, varias veces el ATR(14) típico de
una vela de 1m. Aquí la entrada es una orden LÍMITE (maker, 2 pb), el stop y el objetivo son
más cortos y un suelo de volatilidad en pb descarta las velas en las que ningún stop cabe.

Reglas (largo; el corto es el espejo), decididas al cierre de la vela ``t``, sin mirar al
futuro:

1. Cruce: la EMA rápida (``fast``, 9) cruza al alza la lenta (``slow``, 21) en la vela ``t``.
2. Tendencia: cierre por encima de la EMA larga (``trend_ema``, 200; 0 desactiva el filtro).
   Mientras la EMA larga no existe (historia corta) el filtro no se cumple: no hay señales.
3. Anti-rango: Choppiness Index(14) ``<= chop_max``.
4. Suelo de volatilidad: ATR(14) ``>= min_atr_bps`` pb del cierre (0 desactiva). Sustituye
   al percentil de ATR de ``ma_cross_fast``: en 1m lo que importa no es si el ATR es alto
   respecto a sí mismo, sino si en pb da para un stop que pague las comisiones.
5. Entrada (``entry_mode``):

   - ``limit`` (por defecto): compra LIMITADA en la EMA rápida de la vela del cruce,
     redondeada al tick HACIA ABAJO (nunca por encima del nivel teórico), válida
     ``expiry_bars`` velas. Si la EMA rápida no queda estrictamente por debajo del cierre
     no hay orden (no sería un retroceso). A lo sumo UNA orden viva por lado: mientras la
     orden de un lado puede seguir viva (ni ejecutada, ni cancelada, ni caducada) no se
     emite otra de ese lado, y la vela en la que termina tampoco emite (misma vida de la
     orden que ``trend_pullback_limit.approach_orders``: cruce estricto del precio, cierre
     más allá del nivel de cancelación o caducidad, también tras un hueco de datos).
   - ``market``: entrada al cierre de la vela del cruce (variante de control).
   - ``stop`` (ruptura): compra STOP un tick por encima del MÁXIMO de la vela del cruce
     (venta un tick por debajo del mínimo), redondeada al tick alejándose del precio,
     válida ``expiry_bars`` velas. Es la forma causal de quedarse solo con los cruces en los
     que el precio sigue sin retroceder (los que la límite pierde). Misma vida de la orden
     que la límite (una viva por lado), pero se ejecuta al TOCAR el nivel (regla de
     ``systems.bracket`` para órdenes stop). Se cancela si una vela cierra al otro lado de
     la EMA lenta (el cruce se deshizo): como ``cancel_if_close_beyond`` es un nivel fijo,
     es la EMA lenta de la vela del cruce, no la de cada vela. Entra taker (``entry_bps
     ("stop")`` = taker + slippage, como a mercado); ``cancel_atr`` no aplica.

   Cancelación de la límite (``cancel_if_close_beyond``), del lado del PRECIO: cierre por
   encima de ``cierre de la vela del cruce + cancel_atr · ATR``. Una cancelación al otro lado de la
   entrada (p. ej. "cierre bajo la EMA lenta") sería inerte: el precio no puede cerrar ahí
   sin haber cruzado antes la entrada, así que solo actuaría sobre órdenes ya ejecutadas
   (ver ``trend_pullback_limit``). La útil es la del lado del precio: si el precio se escapa
   sin retroceder, una orden que se llenara después compraría la vuelta completa del
   movimiento (selección adversa) y queda rancia. Se mide desde el cierre de la vela del
   cruce, no desde la entrada, para que la orden no nazca ya cancelada cuando la vela del
   cruce cerró lejos de la EMA.
6. Stop a ``atr_mult`` ATR de la entrada, forzado a ``[min_stop_atr, max_stop_atr]`` ATR y
   ampliado por ``plan.make_signal`` al suelo por coste (``max_cost_r``); si ese suelo supera
   ``max_stop_atr`` ATR el setup se descarta (cuenta en ``rejected_by_cost``).
7. Objetivo a ``rr`` R (por defecto 1). Salida por tiempo a ``max_hold_bars`` velas (15).
   Sin repetición del mismo lado durante 3 velas.

Costes por defecto (taker 5 pb, maker 2 pb, slippage 1 pb por pata a mercado) con
``max_cost_r`` 0,6: el stop mínimo es ≈ 13,3 pb con entrada límite (2 + 6 pb) y ≈ 20 pb a
mercado o con entrada stop (6 + 6 pb). Con ``max_stop_atr`` 3 eso exige ATR ≥ ≈ 4,4 pb
(límite) o ≈ 6,7 pb (mercado / stop); por debajo todo se rechaza por coste. Entre ≈ 4,4 y
≈ 8,9 pb de ATR (límite) el stop sale ampliado por coste, no a 1,5 ATR.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from strategies import kit
from strategies.base import Strategy, register
from strategies.library.trend_pullback_limit import (
    ApproachResult,
    FloatArr,
    order_segments,
    tick_levels,
)
from strategies.params import ParamSpec, Params
from strategies.plan import StopRules, cost_min_distance, make_signal, round_price
from strategies.text import fnum, fpct, fsigned
from strategies.types import (
    Analysis,
    CheckItem,
    EntryType,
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
from trend import ma_cross
from volatility import choppiness_index

ATR_PERIOD = 14
CHOP_PERIOD = 14
COOLDOWN_BARS = 3
CHURN_BARS = 50  # ventana del contador de cruces


@register
class MaCrossScalp(Strategy):
    id = "ma_cross_scalp"
    name = "Cruce de medias para scalping (1m–3m)"
    summary = ("Cruce EMA 9/21 a favor de la EMA 200 con entrada límite en la EMA rápida, "
               "suelo de ATR en pb y stop / objetivo cortos.")
    description = (
        "Cruce de la EMA rápida sobre la lenta (espejo para cortos) a favor de la EMA larga, "
        "fuera de rango (Choppiness) y con un ATR mínimo en pb. En vez de entrar a mercado "
        "deja una orden limitada en la EMA rápida (maker) válida pocas velas, que se cancela "
        "si el precio se escapa; stop a 1.5 ATR, objetivo a 1R y salida por tiempo corta. "
        "Variante de ruptura: orden stop un tick más allá del máximo (mínimo en cortos) de la "
        "vela del cruce, que solo entra si el precio sigue sin retroceder (taker). "
        "NO usar con volatilidad baja (ATR por debajo del mínimo), en fines de semana en "
        "metales (el subyacente cierra: velas planas y hueco a la reapertura) ni en rango, "
        "donde las medias se cruzan una y otra vez. Con comisiones estándar un stop de pocos "
        "pb no cubre costes: el stop se amplía hasta que las comisiones no superen el coste "
        "máximo en R y, si así no cabe, la señal se descarta; con objetivo a 1R hace falta "
        "acertar en torno al 70 % de las veces para no perder."
    )
    category = "trend"
    recommended_tfs = ("1m", "2m", "3m")
    min_bars = 80
    evidence = "folclore"
    evidence_note = (
        "Sin respaldo neto de costes en intradía: las reglas de medias tienen literatura en "
        "diario, no en 1m–3m; en la fase 1 ma_cross_fast dio en 5m un E[R] bruto de +0.02 R "
        "y neto de -0.23 R."
    )
    param_specs = (
        ParamSpec(name="fast", label="EMA rápida", kind="int", default=9, min=2, max=50,
                  group="Medias", description="Periodo de la EMA rápida (y nivel de la "
                                               "orden límite)."),
        ParamSpec(name="slow", label="EMA lenta", kind="int", default=21, min=5, max=120,
                  group="Medias", description="Periodo de la EMA lenta."),
        ParamSpec(name="trend_ema", label="EMA de tendencia", kind="int", default=200, min=0,
                  max=1000, step=10, group="Medias",
                  description="Solo largos con el cierre sobre esta EMA y cortos bajo ella; "
                              "0 desactiva el filtro."),
        ParamSpec(name="chop_max", label="Choppiness máximo", kind="float", default=55.0,
                  min=20.0, max=100.0, step=1.0, group="Filtros",
                  description="Solo opera con Choppiness(14) por debajo (61.8 = lateral, "
                              "38.2 = tendencia)."),
        ParamSpec(name="min_atr_bps", label="ATR mínimo (pb)", kind="float", default=5.0,
                  min=0.0, max=100.0, step=0.5, group="Filtros",
                  description="ATR(14) mínimo en puntos básicos del cierre: por debajo ningún "
                              "stop razonable paga las comisiones; 0 desactiva."),
        ParamSpec(name="entry_mode", label="Entrada", kind="choice", default="limit",
                  choices=("limit", "market", "stop"),
                  choice_labels=("Límite en la EMA rápida (maker)",
                                 "A mercado al cierre (control)",
                                 "Stop por ruptura del extremo del cruce (taker)"),
                  group="Entrada",
                  description="Orden limitada en la EMA rápida de la vela del cruce, entrada "
                              "a mercado al cierre de esa vela, u orden stop un tick más allá "
                              "de su máximo (mínimo en cortos)."),
        ParamSpec(name="expiry_bars", label="Validez de la orden (velas)", kind="int",
                  default=3, min=1, max=20, group="Entrada",
                  description="Si la orden límite o stop no se ejecuta en estas velas, caduca "
                              "(no aplica a la entrada a mercado)."),
        ParamSpec(name="cancel_atr", label="Cancelación (ATR)", kind="float", default=1.0,
                  min=0.1, max=5.0, step=0.1, group="Entrada", advanced=True,
                  description="La orden límite se cancela si una vela cierra a más de esta "
                              "distancia del cierre de la vela del cruce, a favor (el precio "
                              "se escapó). La stop se cancela al cerrar al otro lado de la "
                              "EMA lenta."),
        ParamSpec(name="atr_mult", label="Stop (ATR)", kind="float", default=1.5, min=0.3,
                  max=5.0, step=0.1, group="Gestión",
                  description="Distancia del stop a la entrada en ATR(14)."),
        ParamSpec(name="min_stop_atr", label="Stop mínimo (ATR)", kind="float", default=0.5,
                  min=0.0, max=3.0, step=0.1, group="Gestión", advanced=True,
                  description="Un stop más estrecho se amplía hasta aquí."),
        ParamSpec(name="max_stop_atr", label="Stop máximo (ATR)", kind="float", default=3.0,
                  min=0.5, max=10.0, step=0.1, group="Gestión", advanced=True,
                  description="Un stop más ancho (también el ampliado por coste) descarta "
                              "la operación."),
        ParamSpec(name="rr", label="R:R objetivo", kind="float", default=1.0, min=0.3,
                  max=5.0, step=0.1, group="Gestión", description="Múltiplo de R del T1."),
        ParamSpec(name="max_hold_bars", label="Duración máxima (velas)", kind="int",
                  default=15, min=1, max=500, group="Gestión", advanced=True,
                  description="Salida por tiempo desde la entrada si no se alcanza stop ni "
                              "objetivo."),
        ParamSpec(name="max_cost_r", label="Coste máximo (R)", kind="float", default=0.6,
                  min=0.05, max=2.0, step=0.05, group="Gestión", advanced=True,
                  description="Coste ida y vuelta máximo en R de una salida en stop: fija el "
                              "stop mínimo por comisiones."),
    )

    def check_params(self, params: Params) -> None:
        if params.get_int("fast") >= params.get_int("slow"):
            raise ValueError("la media rápida debe ser menor que la lenta")
        if params.get_float("min_stop_atr") > params.get_float("max_stop_atr"):
            raise ValueError("el stop mínimo no puede superar al máximo")
        trend = params.get_int("trend_ema")
        if 0 < trend <= params.get_int("slow"):
            raise ValueError("la EMA de tendencia debe ser más larga que la lenta (o 0 para "
                             "desactivarla)")

    def warmup_bars(self, params: Params) -> int:
        # La EMA larga NO bloquea el análisis (como en rsi2_connors_reversion): mientras no
        # existe, el filtro de tendencia no se cumple y no hay señales; history_bars pide la
        # historia para que exista y haya convergido.
        return max(params.get_int("slow") * 2, CHOP_PERIOD + 1, ATR_PERIOD + 1) + 1

    def history_bars(self, params: Params, tf_minutes: int) -> int:
        """Las tres EMA y el ATR asentados, más la cadena del enfriamiento."""
        return max(super().history_bars(params, tf_minutes),
                   kit.ema_bars(params.get_int("trend_ema")),
                   kit.cross_bars(params.get_int("slow")),
                   kit.wilder_bars(ATR_PERIOD)) + kit.cooldown_history(COOLDOWN_BARS)

    def compute(self, df: pd.DataFrame, params: Params, ctx: StrategyContext) -> Analysis:
        p = params
        h, lo, c = df["high"], df["low"], df["close"]
        fast_p, slow_p, trend_p = p.get_int("fast"), p.get_int("slow"), p.get_int("trend_ema")
        fast_ma, slow_ma = kit.safe_ema(c, fast_p), kit.safe_ema(c, slow_p)
        trend_ma = kit.safe_ema(c, trend_p) if trend_p > 0 else None
        atr = kit.safe_atr(df, ATR_PERIOD)
        chop = choppiness_index(h, lo, c, CHOP_PERIOD)
        with np.errstate(invalid="ignore", divide="ignore"):
            atr_bps = atr / c * 1e4
        cross = ma_cross(fast_ma, slow_ma)
        chop_max, min_bps = p.get_float("chop_max"), p.get_float("min_atr_bps")
        regime_ok = chop <= chop_max
        vol_ok = (atr_bps >= min_bps) if min_bps > 0 else _true(df)
        if trend_ma is None:
            up_ok = down_ok = _true(df)
        else:
            up_ok, down_ok = c > trend_ma, c < trend_ma
        conds: dict[Side, dict[str, pd.Series]] = {
            "long": {"cross": cross > 0, "trend": up_ok, "regime": regime_ok, "vol": vol_ok},
            "short": {"cross": cross < 0, "trend": down_ok, "regime": regime_ok, "vol": vol_ok},
        }
        mode = p.get_str("entry_mode")
        tick = ctx.tick_size
        entry: dict[Side, FloatArr]
        if mode == "stop":
            # ruptura: un tick más allá del extremo de la vela del cruce, alejándose del precio
            entry = {
                "long": tick_levels(h.to_numpy(dtype=np.float64) + tick, tick, "up"),
                "short": tick_levels(lo.to_numpy(dtype=np.float64) - tick, tick, "down"),
            }
        else:
            entry = {
                "long": tick_levels(fast_ma.to_numpy(dtype=np.float64), tick, "down"),
                "short": tick_levels(fast_ma.to_numpy(dtype=np.float64), tick, "up"),
            }
        slow_a = slow_ma.to_numpy(dtype=np.float64)
        results: dict[Side, ApproachResult] = {}
        for side in ("long", "short"):
            results[side] = self._side(df, p, ctx, side, conds[side], atr, entry[side],
                                       slow=slow_a)
        signals = results["long"].signals + results["short"].signals

        last = kit.last_closed_pos(df)
        assert last is not None  # analyze garantiza velas cerradas suficientes
        entry_type: EntryType = ("limit" if mode == "limit" else "stop" if mode == "stop"
                                 else "market")
        # stop mínimo por coste en pb de la entrada (largos; el corto difiere en décimas)
        need_bps = 1e4 * cost_min_distance(1.0, "long", entry_type, ctx.costs,
                                           p.get_float("max_cost_r"))
        entry_txt = {"limit": "entrada límite", "market": "entrada a mercado",
                     "stop": "entrada stop, taker"}[entry_type]
        notes = ["Objetivo fijo por R:R y salida por tiempo: la salida clásica de esta técnica "
                 "es el cruce inverso o un trailing, que esta simulación no modela.",
                 f"Con estos costes el stop mínimo para que las comisiones no superen "
                 f"{fnum(p.get_float('max_cost_r'))}R es de {fnum(need_bps, 1)} pb "
                 f"({entry_txt}): con ATR por debajo "
                 f"de {fnum(kit.div(need_bps, p.get_float('max_stop_atr')), 1)} pb no cabe en "
                 f"{fnum(p.get_float('max_stop_atr'))} ATR y el setup se descarta."]
        if trend_ma is not None and not bool(np.isfinite(trend_ma.to_numpy()).any()):
            notes.append(f"Faltan velas para la EMA {trend_p} de tendencia: todavía no hay "
                         "señales.")
        if not bool(np.isfinite(chop.to_numpy(dtype=np.float64)).any()):
            notes.append("Mercado plano en la ventana: Choppiness no está definido y no hay "
                         "señales.")
        ref_lines = [RefLine(value=chop_max, label="CHOP máx.", role="warn")]
        if min_bps > 0:
            ref_lines.append(RefLine(value=min_bps, label="ATR mín. (pb)", role="warn"))
        return Analysis(
            overlays=self._overlays(df, p, fast_ma, slow_ma, trend_ma, chop, atr_bps, cross,
                                    conds, results, signals),
            panes=(PaneSpec(id="regime", title="Filtros: Choppiness(14) y ATR(14) en pb",
                            ref_lines=tuple(ref_lines)),),
            panel=self._panel(df, p, ctx, last, fast_ma, slow_ma, trend_ma, atr, atr_bps,
                              chop, cross, results, need_bps),
            checklist=self._checklist(p, last, fast_ma, slow_ma, trend_ma, conds, chop,
                                      atr_bps, entry, df, results, need_bps),
            signals=signals, notes=notes,
        )

    # ------------------------------------------------------------------ signals
    def _side(
        self, df: pd.DataFrame, p: Params, ctx: StrategyContext, side: Side,
        conds: dict[str, pd.Series], atr: pd.Series, entry: FloatArr,
        slow: FloatArr | None = None,
    ) -> ApproachResult:
        """Pasada causal de un lado: candidatos, enfriamiento y vida de la orden límite / stop.

        ``entry``: nivel de la orden por vela (EMA rápida en ``limit``, extremo de la vela ±
        un tick en ``stop``; ignorado en ``market``). ``slow``: EMA lenta por vela, nivel de
        cancelación de la orden stop (sin ella la stop solo caduca).

        ``ends`` (como en ``approach_orders``) guarda, por ``bar_time`` de cada señal límite o
        stop, la vela en la que la orden dejó de estar viva (ausente = sigue viva en la última
        vela cerrada); ``pending`` es la orden viva al final. La límite se ejecuta al CRUZAR
        su precio y la stop al TOCARLO (reglas de ``systems.bracket``).
        """
        rules = StopRules(min_atr=p.get_float("min_stop_atr"),
                          max_atr=p.get_float("max_stop_atr"),
                          max_cost_r=p.get_float("max_cost_r"))
        closed = kit.closed_mask(df)
        mask = closed.copy()
        for cond in conds.values():
            mask &= cond.fillna(False).to_numpy(dtype=bool)
        times = kit.times_of(df)
        tf_s = ctx.tf_seconds
        lo = df["low"].to_numpy(dtype=np.float64)
        hi = df["high"].to_numpy(dtype=np.float64)
        closes = df["close"].to_numpy(dtype=np.float64)
        atr_a = atr.to_numpy(dtype=np.float64)
        up = side == "long"
        mode = p.get_str("entry_mode")
        limit = mode == "limit"
        mult, k_cancel = p.get_float("atr_mult"), p.get_float("cancel_atr")
        fast_p, slow_p, trend_p = p.get_int("fast"), p.get_int("slow"), p.get_int("trend_ema")
        expiry, dec = p.get_int("expiry_bars"), ctx.price_decimals
        word = "sobre" if up else "bajo"
        trend_txt = (f" a favor de la EMA {trend_p}" if trend_p > 0 else "")
        out = ApproachResult()
        pending: Signal | None = None
        last_pos = -10**9
        for t in range(len(df)):
            if not closed[t]:
                continue
            if pending is not None:
                if int(times[t]) >= pending.expires_at:  # hueco de datos: caducó antes de t
                    out.ends[pending.bar_time] = max(t - 1, 0)
                    pending = None
                else:
                    if pending.entry_type == "stop":  # la stop se dispara al tocar
                        filled = (bool(hi[t] >= pending.entry) if up
                                  else bool(lo[t] <= pending.entry))
                    else:
                        filled = (bool(lo[t] < pending.entry) if up
                                  else bool(hi[t] > pending.entry))
                    cancelled = bool(pending.closes_beyond(closes[t: t + 1])[0])
                    if filled or cancelled or int(times[t]) + tf_s >= pending.expires_at:
                        out.ends[pending.bar_time] = t
                        pending = None
                    continue  # orden viva (o en su última vela): no se emite otra
            if not mask[t] or t - last_pos <= COOLDOWN_BARS:
                continue
            a, close = float(atr_a[t]), float(closes[t])
            if limit:
                e = float(entry[t])
                if not (np.isfinite(e) and (e < close if up else e > close)):
                    continue  # la EMA rápida no queda del lado del retroceso: sin orden
                stop = e - mult * a if up else e + mult * a
                cancel = close + k_cancel * a if up else close - k_cancel * a
                res = make_signal(
                    df, t, ctx, side=side, stop=stop, entry=e, entry_type="limit",
                    rr=p.get_float("rr"), atr=a, rules=rules, expiry_bars=expiry,
                    max_hold_bars=p.get_int("max_hold_bars"),
                    reason=f"EMA {fast_p} cruza {word} la EMA {slow_p}{trend_txt} con ATR de "
                           f"{fnum(kit.div(a, close) * 1e4, 1)} pb: "
                           f"{'compra' if up else 'venta'} limitada en la EMA {fast_p}",
                    tags=("ma_cross", "trend", "scalp", "limit"),
                    invalidation=(f"La orden se cancela si una vela cierra "
                                  f"{'por encima' if up else 'por debajo'} de "
                                  f"{fnum(cancel, dec)} (el precio se escapó sin retroceder) y "
                                  f"caduca a las {expiry} velas; se invalida si las medias "
                                  "vuelven a cruzar en contra antes de ejecutar."),
                    cancel_if_close_beyond=cancel,
                )
            elif mode == "stop":
                e = float(entry[t])
                if not np.isfinite(e):
                    continue
                stop = e - mult * a if up else e + mult * a
                cancel_lvl = float(slow[t]) if slow is not None else float("nan")
                # tras un cruce real la EMA lenta queda detrás del cierre (y de la entrada);
                # si no, ``closes_beyond`` la leería del lado del precio: sin cancelación
                has_cancel = bool(np.isfinite(cancel_lvl))
                if has_cancel:
                    cancel_lvl = round_price(cancel_lvl, ctx.tick_size, "nearest")
                    has_cancel = cancel_lvl < e if up else cancel_lvl > e
                res = make_signal(
                    df, t, ctx, side=side, stop=stop, entry=e, entry_type="stop",
                    rr=p.get_float("rr"), atr=a, rules=rules, expiry_bars=expiry,
                    max_hold_bars=p.get_int("max_hold_bars"),
                    reason=f"EMA {fast_p} cruza {word} la EMA {slow_p}{trend_txt} con ATR de "
                           f"{fnum(kit.div(a, close) * 1e4, 1)} pb: "
                           f"{'compra' if up else 'venta'} stop un tick "
                           f"{'sobre el máximo' if up else 'bajo el mínimo'} de la vela del "
                           "cruce (ruptura)",
                    tags=("ma_cross", "trend", "scalp", "stop"),
                    invalidation=(f"La orden se cancela si una vela cierra "
                                  f"{'por debajo' if up else 'por encima'} de "
                                  f"{fnum(cancel_lvl, dec)} (la EMA {slow_p} de la vela del "
                                  f"cruce: el cruce se deshizo) y caduca a las {expiry} velas."
                                  if has_cancel else
                                  f"La orden caduca a las {expiry} velas si el precio no "
                                  "rompe el extremo de la vela del cruce."),
                    cancel_if_close_beyond=cancel_lvl if has_cancel else None,
                )
            else:
                stop = close - mult * a if up else close + mult * a
                res = make_signal(
                    df, t, ctx, side=side, stop=stop, rr=p.get_float("rr"), atr=a,
                    rules=rules, max_hold_bars=p.get_int("max_hold_bars"),
                    reason=f"EMA {fast_p} cruza {word} la EMA {slow_p}{trend_txt} con ATR de "
                           f"{fnum(kit.div(a, close) * 1e4, 1)} pb: entrada a mercado",
                    tags=("ma_cross", "trend", "scalp", "market"),
                    invalidation="Se invalida si el precio toca el stop o las medias vuelven a "
                                 "cruzar en contra antes de ejecutar.",
                )
            if isinstance(res, Signal):
                out.signals.append(res)
                last_pos = t
                if mode != "market":
                    pending = res
        out.pending = pending
        return out

    # ------------------------------------------------------------------ drawing
    def _overlays(
        self, df: pd.DataFrame, p: Params, fast_ma: pd.Series, slow_ma: pd.Series,
        trend_ma: pd.Series | None, chop: pd.Series, atr_bps: pd.Series, cross: pd.Series,
        conds: dict[Side, dict[str, pd.Series]], results: dict[Side, ApproachResult],
        signals: list[Signal],
    ) -> list[Overlay]:
        times = kit.times_of(df)
        cr = cross.to_numpy(dtype=np.int64)
        passed: dict[Side, pd.Series] = {}
        for s in ("long", "short"):
            passed[s] = (conds[s]["trend"] & conds[s]["regime"] & conds[s]["vol"]).fillna(False)
        rejected: list[Marker] = []
        for i in np.flatnonzero(cr != 0).tolist():
            side: Side = "long" if cr[i] > 0 else "short"
            if not bool(passed[side].iat[i]):
                where: MarkerPosition = "below" if side == "long" else "above"
                rejected.append(Marker(time=int(times[i]), position=where, shape="circle",
                                       role="muted"))
        mode = p.get_str("entry_mode")
        orders, cancels = (order_segments(df, [results["long"], results["short"]])
                           if mode != "market" else ([], []))
        orders_title, cancels_title = "Órdenes limitadas", "Cancelación (el precio se escapó)"
        if mode == "stop":
            orders = [replace(g, label=g.label.replace("Limit", "Stop", 1)) for g in orders]
            orders_title = "Órdenes stop (ruptura)"
            cancels_title = f"Cancelación (cierre al otro lado de la EMA {p.get_int('slow')})"
        trend_p = p.get_int("trend_ema")
        trend_vals = trend_ma if trend_ma is not None else pd.Series(np.nan, index=df.index)
        return [
            kit.line("ma_fast", f"EMA {p.get_int('fast')}", fast_ma, role="primary"),
            kit.line("ma_slow", f"EMA {p.get_int('slow')}", slow_ma, role="secondary",
                     width=2),
            kit.line("trend_ema", f"EMA {trend_p} (tendencia)", trend_vals, role="tertiary",
                     width=2, visible=trend_ma is not None),
            kit.markers("filtered_crosses", "Cruces descartados por los filtros", rejected,
                        role="muted"),
            kit.segments("orders", orders_title, orders, role="neutral",
                         style="dashed", width=2),
            kit.segments("cancel_levels", cancels_title, cancels,
                         role="muted", style="dotted"),
            kit.signal_markers(signals),
            kit.line("chop", "Choppiness(14)", chop, pane="regime", role="primary",
                     decimals=2),
            kit.line("atr_bps", "ATR(14) en pb", atr_bps, pane="regime", role="tertiary",
                     decimals=1),
        ]

    def _panel(
        self, df: pd.DataFrame, p: Params, ctx: StrategyContext, i: int, fast_ma: pd.Series,
        slow_ma: pd.Series, trend_ma: pd.Series | None, atr: pd.Series, atr_bps: pd.Series,
        chop: pd.Series, cross: pd.Series, results: dict[Side, ApproachResult],
        need_bps: float,
    ) -> list[PanelItem]:
        dec = ctx.price_decimals
        close = kit.at(df["close"], i)
        f, s, a = kit.at(fast_ma, i), kit.at(slow_ma, i), kit.at(atr, i)
        sep = kit.div(f - s, a)
        ch, ab = kit.at(chop, i), kit.at(atr_bps, i)
        cr = cross.to_numpy(dtype=np.int64)
        idx = np.flatnonzero(cr[: i + 1] != 0)
        if idx.size:
            since = int(i - idx[-1])
            side_txt = "al alza" if cr[idx[-1]] > 0 else "a la baja"
            cross_val: int | None = since
            cross_read = f"último cruce {side_txt} hace {since} velas"
        else:
            cross_val, cross_read = None, "sin cruces en los datos"
        n_cross = int(np.count_nonzero(cr[max(0, i - CHURN_BARS + 1): i + 1]))
        tone: Tone = "neutral"
        if np.isfinite(sep):
            tone = "bull" if sep > 0 else "bear" if sep < 0 else "neutral"
        trend_p = p.get_int("trend_ema")
        if trend_ma is None:
            trend_item = kit.item("Medias", "EMA de tendencia", "desactivada", "text",
                                  "opera ambos lados en cualquier régimen")
        else:
            tv = kit.at(trend_ma, i)
            vs = (kit.div(close, tv) - 1) * 100
            trend_item = kit.item(
                "Medias", f"Precio vs EMA {trend_p}", vs, "pct",
                ("sobre la EMA larga: solo largos" if vs > 0 else
                 "bajo la EMA larga: solo cortos") if np.isfinite(vs)
                else "faltan velas para la EMA larga", kit.tone_of(vs))
        min_bps, max_stop = p.get_float("min_atr_bps"), p.get_float("max_stop_atr")
        need_atr = kit.div(need_bps, ab)
        items = [
            kit.item("Medias", f"EMA {p.get_int('fast')}", f, "price",
                     f"cierre {fsigned((kit.div(close, f) - 1) * 100)} % respecto a la rápida"),
            kit.item("Medias", f"EMA {p.get_int('slow')}", s, "price",
                     f"cierre {fsigned((kit.div(close, s) - 1) * 100)} % respecto a la lenta"),
            kit.item("Medias", "Separación rápida-lenta", sep, "atr",
                     ("la rápida está por encima: sesgo alcista" if sep > 0 else
                      "la rápida está por debajo: sesgo bajista")
                     + f" ({fnum(abs(sep), 2)} ATR)" if np.isfinite(sep) else "sin datos",
                     tone),
            kit.item("Medias", "Último cruce", cross_val, "int",
                     cross_read + (f"; {n_cross} cruces en {CHURN_BARS} velas (rango)"
                                   if n_cross >= 4 else "")),
            trend_item,
            kit.item("Filtros", "Choppiness(14)", ch, "float",
                     "mercado lateral" if ch >= 61.8 else "tendencia limpia" if ch <= 38.2
                     else "zona intermedia",
                     "warn" if not ch <= p.get_float("chop_max") else "neutral"),
            kit.item("Filtros", f"ATR({ATR_PERIOD})", a, "price",
                     f"{fpct(kit.div(a, close) * 100, 3)} del precio"),
            kit.item("Filtros", "ATR en pb", ab, "bps",
                     f"mínimo {fnum(min_bps, 1)} pb" if min_bps > 0 else "sin suelo de ATR",
                     "warn" if min_bps > 0 and not ab >= min_bps else "neutral"),
            kit.item("Costes", "Stop mínimo por coste", need_bps, "bps",
                     f"{fnum(need_atr)} ATR con el ATR actual (máximo {fnum(max_stop)} ATR)"
                     if np.isfinite(need_atr) else "ATR no disponible",
                     "warn" if not need_atr <= max_stop else "neutral"),
        ]
        mode = p.get_str("entry_mode")
        if mode == "market":
            items.append(kit.item("Setup", "Entrada", "a mercado", "text",
                                  "variante de control: entra al cierre de la vela del cruce"))
            return items
        kind = "limit" if mode == "limit" else "stop"
        live = results["long"].pending or results["short"].pending
        if live is not None:
            cancel_txt = (f", cancela al cerrar más allá de "
                          f"{fnum(live.cancel_if_close_beyond, dec)}"
                          if live.cancel_if_close_beyond is not None or kind == "limit" else "")
            items.append(kit.item(
                "Setup", f"Orden {'compra' if live.side == 'long' else 'venta'} {kind}",
                live.entry, "price",
                f"stop {fnum(live.stop, dec)}, T1 {fnum(live.targets[0], dec)}{cancel_txt}",
                "bull" if live.side == "long" else "bear"))
        else:
            items.append(kit.item("Setup", "Orden limitada vigente" if kind == "limit"
                                  else "Orden stop vigente", "ninguna", "text",
                                  "sin orden viva"))
        return items

    def _checklist(
        self, p: Params, i: int, fast_ma: pd.Series, slow_ma: pd.Series,
        trend_ma: pd.Series | None, conds: dict[Side, dict[str, pd.Series]], chop: pd.Series,
        atr_bps: pd.Series, entry: dict[Side, FloatArr], df: pd.DataFrame,
        results: dict[Side, ApproachResult], need_bps: float,
    ) -> list[CheckItem]:
        side: Side = "long" if kit.at(fast_ma, i) >= kit.at(slow_ma, i) else "short"
        cs = {name: bool(series.fillna(False).iat[i]) for name, series in conds[side].items()}
        up = side == "long"
        fast_p, trend_p = p.get_int("fast"), p.get_int("trend_ema")
        min_bps, max_stop = p.get_float("min_atr_bps"), p.get_float("max_stop_atr")
        ab = kit.at(atr_bps, i)
        items = [
            kit.check(f"EMA {fast_p} cruza {'sobre' if up else 'bajo'} la EMA "
                      f"{p.get_int('slow')} en esta vela", cs["cross"],
                      f"evaluado para {'largos' if up else 'cortos'}"),
            kit.check(f"Cierre {'sobre' if up else 'bajo'} la EMA {trend_p}" if trend_ma
                      is not None else "Filtro de tendencia desactivado", cs["trend"],
                      f"EMA {trend_p} = {fnum(kit.at(trend_ma, i))}" if trend_ma is not None
                      else ""),
            kit.check(f"Choppiness ≤ {fnum(p.get_float('chop_max'), 0)}", cs["regime"],
                      f"CHOP = {fnum(kit.at(chop, i), 1)}"),
            kit.check(f"ATR ≥ {fnum(min_bps, 1)} pb" if min_bps > 0
                      else "Suelo de ATR desactivado", cs["vol"],
                      f"ATR = {fnum(ab, 1)} pb"),
            kit.check(f"El stop mínimo por coste cabe en {fnum(max_stop)} ATR",
                      bool(kit.div(need_bps, ab) <= max_stop),
                      f"{fnum(need_bps, 1)} pb = {fnum(kit.div(need_bps, ab))} ATR"),
        ]
        if p.get_str("entry_mode") == "limit":
            e, close = kit.at(entry[side], i), kit.at(df["close"], i)
            ok = bool(np.isfinite(e) and (e < close if up else e > close))
            live = results[side].pending is not None
            items.append(kit.check(
                f"EMA {fast_p} {'bajo' if up else 'sobre'} el cierre (nivel de la orden) y sin "
                "orden viva", ok and not live,
                "ya hay una orden viva de este lado" if live else f"nivel {fnum(e)}"))
        elif p.get_str("entry_mode") == "stop":
            e = kit.at(entry[side], i)
            live = results[side].pending is not None
            items.append(kit.check(
                f"Sin orden stop viva de este lado (disparo un tick "
                f"{'sobre el máximo' if up else 'bajo el mínimo'} de la vela)", not live,
                "ya hay una orden viva de este lado" if live else f"disparo {fnum(e)}"))
        return items


def _true(df: pd.DataFrame) -> pd.Series:
    return pd.Series(True, index=df.index)
