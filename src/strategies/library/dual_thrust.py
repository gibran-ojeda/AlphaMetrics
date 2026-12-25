"""Dual Thrust — ruptura desde la apertura del día UTC por una fracción del rango previo.

Formulación clásica de Michael Chalek (años ochenta, futuros), aquí sobre el día UTC:

1. Rango: sobre los ``n_days`` días UTC anteriores, ``max(HH - LC, HC - LL)``; HH = máximo de
   los máximos, LC = mínimo de los cierres, HC = máximo de los cierres, LL = mínimo de los
   mínimos (cierre = el de la última vela del día). Los ``n_days`` días naturales
   inmediatamente anteriores tienen que estar completos, vela a vela: si falta una, ese día no
   se opera.
2. Canal: ``apertura del día ± k × rango``, fijo desde la primera vela (00:00 UTC), que
   tiene que estar en los datos.
3. Gatillo: primera vela del tf que CIERRA por encima de la línea superior (largo) o por debajo
   de la inferior (corto). Una señal como máximo por lado y día; si las reglas de stop rechazan
   la primera, ese lado no se reintenta (como ``opening_range_breakout``).

Entrada a mercado al cierre. Stop en la línea opuesta del canal, recortado a ``stop_cap_atr``
ATR; el canal mide 2k × el rango de varios días, así que en 1h y 2h manda casi siempre el
recorte. Objetivo a ``rr`` R y salida por tiempo tras ``max_hold_bars`` velas. El sistema original
no lleva objetivo ni plazo: está siempre en mercado y se da la vuelta en la línea contraria.

En el catálogo como no validada (EXP-055, ver ``validation.py``).
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from strategies import kit
from strategies.base import Strategy, register
from strategies.params import ParamSpec, Params
from strategies.plan import StopRules, make_signal
from strategies.text import fnum, fpct
from strategies.types import (
    Analysis,
    CheckItem,
    Overlay,
    PanelItem,
    Side,
    Signal,
    StrategyContext,
    Tone,
)

ATR_PERIOD = 14
#: velas para que el ATR de Wilder (memoria infinita) olvide su semilla: (13/14)^140 ≈ 3e-5
ATR_SETTLE = 10 * ATR_PERIOD
MIN_STOP_ATR = 0.75  # un stop estructural más estrecho se amplía hasta aquí
DAY_SECONDS = 86_400
MIN_BARS_PER_DAY = 6  # las del tf más largo (4h)

FloatArr = NDArray[np.float64]
IntArr = NDArray[np.int64]
BoolArr = NDArray[np.bool_]


@dataclass(frozen=True)
class _Channel:
    """Canal del día por vela (NaN = sin canal)."""

    day: IntArr        # días desde 1970 (UTC)
    open: FloatArr     # apertura del día; NaN si falta la vela de las 00:00
    range: FloatArr    # rango de los n_days días anteriores; NaN si alguno está incompleto
    upper: FloatArr
    lower: FloatArr


def day_channel(df: pd.DataFrame, tf_seconds: int, n_days: int, k: float) -> _Channel:
    """Canal de Dual Thrust de cada vela. Causal: solo lee días UTC ya terminados y la
    apertura del día en curso."""
    secs = kit.times_of(df)
    day = secs // DAY_SECONDS
    first = np.flatnonzero(np.diff(day, prepend=day[0] - 1) != 0)
    last = np.append(first[1:], len(day)) - 1
    ids = day[first]
    full = (last - first + 1) == DAY_SECONDS // tf_seconds
    high, low, close, opn = (df[c].to_numpy(dtype=np.float64)
                             for c in ("high", "low", "close", "open"))
    d_high = np.maximum.reduceat(high, first)
    d_low = np.minimum.reduceat(low, first)
    d_close = close[last]
    d_open = np.where(secs[first] % DAY_SECONDS == 0, opn[first], np.nan)
    d_range = np.full(len(ids), np.nan)
    for i in range(n_days, len(ids)):
        prev = slice(i - n_days, i)
        if ids[i] - ids[i - n_days] == n_days and full[prev].all():
            d_range[i] = max(d_high[prev].max() - d_close[prev].min(),
                             d_close[prev].max() - d_low[prev].min())
    of_day = np.repeat(np.arange(len(ids)), last - first + 1)
    base = d_open[of_day]
    rng = np.where(d_range > 0, d_range, np.nan)[of_day]
    return _Channel(day, base, rng, base + k * rng, base - k * rng)


@register
class DualThrust(Strategy):
    id = "dual_thrust"
    name = "Dual Thrust (ruptura desde la apertura UTC)"
    summary = "Ruptura de la apertura del día UTC más o menos k veces el rango de los días previos."
    description = (
        "Desde la apertura del día UTC se suma y se resta una "
        "fracción k del rango de los días anteriores, medido con extremos y cierres. Se compra "
        "cuando una vela cierra por encima de la línea superior y se vende cuando cierra por "
        "debajo de la inferior, una vez por lado y día. El stop va en la línea opuesta, "
        "recortado a un tope en ATR, con objetivo a R:R fijo y duración máxima; el sistema "
        "original de Michael Chalek no lleva objetivo y se da la vuelta en la línea contraria. "
        "NO usar en mercados laterales, donde el precio cruza una línea y vuelve, ni con "
        "huecos en los datos: hacen falta completos todos los días del rango."
    )
    category = "breakout"
    recommended_tfs = ("1h", "2h")
    min_bars = 60
    evidence = "folclore"
    evidence_note = (
        "Sistema público de futuros atribuido a Michael Chalek, muy citado en manuales y "
        "plataformas; sin literatura revisada neta de costes, y nada en perpetuos de cripto."
    )
    param_specs = (
        ParamSpec(name="n_days", label="Días del rango", kind="int", default=4, min=1, max=20,
                  group="Señal",
                  description="Días UTC anteriores, completos, con los que se mide el rango."),
        ParamSpec(name="k", label="Fracción del rango (k)", kind="float", default=0.5, min=0.1,
                  max=2.0, step=0.05, group="Señal",
                  description="Distancia de cada línea a la apertura, en veces el rango."),
        ParamSpec(name="stop_cap_atr", label="Tope del stop (ATR)", kind="float", default=3.0,
                  min=1.0, max=10.0, step=0.5, group="Gestión",
                  description="El stop va en la línea opuesta; si queda más lejos, se recorta a "
                              "esta distancia."),
        ParamSpec(name="rr", label="R:R del objetivo", kind="float", default=2.0, min=0.5,
                  max=6.0, step=0.25, group="Gestión", description="Múltiplo del riesgo."),
        ParamSpec(name="max_hold_bars", label="Duración máxima (velas)", kind="int",
                  default=24, min=1, max=500, group="Gestión", advanced=True,
                  description="Salida por tiempo si no se alcanza stop ni objetivo."),
        ParamSpec(name="max_cost_r", label="Coste máximo (R)", kind="float", default=0.35,
                  min=0.05, max=2.0, step=0.05, group="Gestión", advanced=True,
                  description="Por encima de este coste ida y vuelta en R el plan no es viable."),
    )

    def warmup_bars(self, params: Params) -> int:
        """El ATR asentado y los días del rango en el tf más largo (aquí no se conoce el tf).
        En los demás tf los días los exige :func:`day_channel`, que no da canal si falta uno, y
        los pide :meth:`history_bars`."""
        return max(ATR_SETTLE, params.get_int("n_days") * MIN_BARS_PER_DAY) + 1

    def history_bars(self, params: Params, tf_minutes: int) -> int:
        """Los ``n_days`` días completos más el día en curso, en velas del tf."""
        days = (params.get_int("n_days") + 1) * math.ceil(1440 / tf_minutes)
        return max(self.min_bars, self.warmup_bars(params), days)

    # ------------------------------------------------------------------ compute
    def compute(self, df: pd.DataFrame, params: Params, ctx: StrategyContext) -> Analysis:
        p = params
        ch = day_channel(df, ctx.tf_seconds, p.get_int("n_days"), p.get_float("k"))
        atr = kit.safe_atr(df, ATR_PERIOD).to_numpy(dtype=np.float64)
        close = df["close"].to_numpy(dtype=np.float64)
        closed = kit.closed_mask(df)
        with np.errstate(invalid="ignore"):  # NaN (sin canal) compara como falso
            beyond: dict[Side, BoolArr] = {"long": closed & (close > ch.upper),
                                           "short": closed & (close < ch.lower)}
        trig = {side: self._first_of_day(mask, ch.day) for side, mask in beyond.items()}
        signals = self._signals(df, p, ctx, ch, trig, atr)

        last = kit.last_closed_pos(df)
        assert last is not None  # analyze guarantees enough closed bars
        notes = ["Objetivo y duración fijos: el sistema original se da la vuelta en la línea "
                 "contraria, que esta simulación no modela."]
        if not np.isfinite(ch.range).any():
            notes.append(f"Ningún tramo tiene completos los {p.get_int('n_days')} días UTC "
                         "anteriores: sin canal ni señales.")
        return Analysis(
            overlays=self._overlays(p, ch, signals),
            panel=self._panel(df, p, ctx, ch, last, atr),
            checklist=self._checklist(p, ch, last, close, trig),
            signals=signals, notes=notes,
        )

    # ------------------------------------------------------------------ pieces
    @staticmethod
    def _first_of_day(mask: BoolArr, day: IntArr) -> BoolArr:
        run = pd.Series(mask.astype(np.int64)).groupby(day).cumsum().to_numpy()
        return np.asarray(mask & (run == 1), dtype=bool)

    def _signals(self, df: pd.DataFrame, p: Params, ctx: StrategyContext, ch: _Channel,
                 trig: dict[Side, BoolArr], atr: FloatArr) -> list[Signal]:
        cap = p.get_float("stop_cap_atr")
        rules = StopRules(min_atr=MIN_STOP_ATR, max_atr=cap + 1.0,
                          max_cost_r=p.get_float("max_cost_r"))
        close = df["close"].to_numpy(dtype=np.float64)
        out: list[Signal] = []
        for side, mask in trig.items():
            long = side == "long"
            sgn = 1.0 if long else -1.0
            for pos in np.flatnonzero(mask).tolist():
                entry, a = float(close[pos]), float(atr[pos])
                stop = float(ch.lower[pos] if long else ch.upper[pos])
                if math.isfinite(a) and a > 0 and abs(entry - stop) > cap * a:
                    stop = entry - sgn * cap * a
                res = make_signal(
                    df, pos, ctx, side=side, stop=stop, rr=p.get_float("rr"), atr=a, rules=rules,
                    max_hold_bars=p.get_int("max_hold_bars"),
                    reason=f"Cierre {'sobre' if long else 'bajo'} la apertura UTC "
                           f"{'+' if long else '−'} {fnum(p.get_float('k'))} × el rango de los "
                           f"{p.get_int('n_days')} días previos",
                    tags=("breakout", "dual_thrust"),
                    invalidation="Se invalida si el precio toca el stop antes de ejecutar o "
                                 "vuelve a cerrar dentro del canal.",
                )
                if isinstance(res, Signal):
                    out.append(res)
        return out

    def _overlays(self, p: Params, ch: _Channel, signals: Sequence[Signal]) -> list[Overlay]:
        k = fnum(p.get_float("k"))
        return [
            kit.line("upper", f"Apertura + {k} × rango", ch.upper, role="bear", width=2),
            kit.line("lower", f"Apertura − {k} × rango", ch.lower, role="bull", width=2),
            kit.line("day_open", "Apertura UTC", ch.open, role="secondary", style="dotted"),
            kit.signal_markers(signals),
        ]

    def _panel(self, df: pd.DataFrame, p: Params, ctx: StrategyContext, ch: _Channel, i: int,
               atr: FloatArr) -> list[PanelItem]:
        close, a = float(df["close"].iat[i]), float(atr[i])
        up, lo, op, rng = (float(x[i]) for x in (ch.upper, ch.lower, ch.open, ch.range))
        state: str
        tone: Tone
        if not math.isfinite(up):
            state, tone = "sin canal: faltan días completos o la apertura", "neutral"
        elif close > up:
            state, tone = "por encima del canal: ruptura alcista", "bull"
        elif close < lo:
            state, tone = "por debajo del canal: ruptura bajista", "bear"
        else:
            state, tone = "dentro del canal: nada que hacer", "neutral"
        since = int((kit.times_of(df)[i] % DAY_SECONDS) // ctx.tf_seconds)
        width = kit.div(up - lo, a)
        cap = p.get_float("stop_cap_atr")
        return [
            kit.item("Canal", "Línea superior", up, "price", "un cierre por encima da largo"),
            kit.item("Canal", "Línea inferior", lo, "price", "un cierre por debajo da corto"),
            kit.item("Canal", "Posición del cierre", kit.div(close - lo, up - lo), "ratio",
                     state, tone),
            kit.item("Canal", "Anchura del canal", width, "atr",
                     ("el stop se recorta al tope" if width > cap
                      else "el stop cabe en la línea opuesta") if math.isfinite(width)
                     else "pendiente"),
            kit.item("Sesión", "Apertura UTC", op, "price", "primera vela desde las 00:00 UTC"),
            kit.item("Sesión", "Velas desde la apertura", since, "int", f"velas de {ctx.tf}"),
            kit.item("Volatilidad", f"Rango de {p.get_int('n_days')} días UTC", rng, "price",
                     f"{fpct(kit.div(rng, close) * 100, 2)} del precio" if math.isfinite(rng)
                     else "faltan días completos"),
            kit.item("Volatilidad", f"ATR({ATR_PERIOD})", a, "price",
                     f"{fpct(kit.div(a, close) * 100, 3)} del precio por vela"),
        ]

    def _checklist(self, p: Params, ch: _Channel, i: int, close: FloatArr,
                   trig: dict[Side, BoolArr]) -> list[CheckItem]:
        c, op = float(close[i]), float(ch.open[i])
        long = not c < op
        side: Side = "long" if long else "short"
        level = float(ch.upper[i] if long else ch.lower[i])
        before = (ch.day == ch.day[i]) & (np.arange(len(close)) < i)
        return [
            kit.check(f"{p.get_int('n_days')} días UTC previos completos",
                      math.isfinite(float(ch.range[i])), "sin huecos en ninguno de ellos"),
            kit.check("Apertura UTC en los datos", math.isfinite(op), "vela de las 00:00"),
            kit.check(f"Cierre {'sobre la línea superior' if long else 'bajo la línea inferior'}",
                      bool(c > level if long else c < level),
                      f"cierre {fnum(c)}, línea {fnum(level)}; evaluado para "
                      f"{'largos' if long else 'cortos'}"),
            kit.check("Aún sin ruptura de ese lado en la sesión",
                      not bool(trig[side][before].any()), "una señal por lado y sesión UTC"),
        ]
