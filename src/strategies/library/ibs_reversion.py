"""Reversión por fuerza interna de la vela (IBS, *internal bar strength*).

``IBS = (cierre - mínimo) / (máximo - mínimo)`` de la vela del tf: 0 = cerró en su mínimo, 1 = en
su máximo. Reglas, evaluadas al cierre de la vela ``t``:

1. Extremo: largo si ``IBS < threshold`` (0,2), corto si ``IBS > 1 - threshold`` (0,8). Sin
   rango (máximo = mínimo) no hay IBS ni señal.
2. Vela con recorrido (opcional, apagado por defecto): ``máximo - mínimo >= min_range_atr × ATR(14)``. En una vela casi plana el
   IBS lo decide un tick.
3. Solo la primera vela de una racha: si la anterior ya cumplía 1 y 2 por el mismo lado, no se
   repite. Es una memoria de una sola vela, así que la señal no depende de dónde empiecen los
   datos (una pausa en velas tras cada señal sí dependería).

Entrada a mercado al cierre. Stop a ``stop_atr`` ATR, objetivo a ``rr`` R y salida por tiempo tras
``max_hold_bars`` velas: las convenciones de ``rsi2_connors_reversion``. La versión de libro es
diaria, sin stop, y sale al cierre siguiente o cuando el IBS se da la vuelta; aquí no se modela.

En el catálogo como no validada (ver ``validation.py``).
"""
from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import pandas as pd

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
    PaneSpec,
    RefLine,
    Side,
    Signal,
    StrategyContext,
    Tone,
)

ATR_PERIOD = 14
#: velas para que el ATR de Wilder (memoria infinita) olvide su semilla: (13/14)^140 ≈ 3e-5
ATR_SETTLE = 10 * ATR_PERIOD


def internal_bar_strength(df: pd.DataFrame) -> pd.Series:
    """IBS de cada vela, de 0 a 1; NaN en una vela sin rango."""
    rng = df["high"] - df["low"]
    return (df["close"] - df["low"]) / rng.where(rng > 0)


@register
class IbsReversion(Strategy):
    id = "ibs_reversion"
    name = "Reversión por fuerza interna de la vela (IBS)"
    summary = "Compra la vela que cierra pegada a su mínimo y vende la que cierra pegada a su máximo."
    description = (
        "La fuerza interna de la vela (IBS) es la posición del cierre dentro de su rango: cerca "
        "de 0 cerró en el mínimo y cerca de 1 en el máximo. Tras un cierre extremo el precio "
        "tiende a deshacer parte del movimiento, así que se compra con IBS bajo y se vende con "
        "IBS alto, solo en la primera vela de cada racha y solo si la vela tuvo recorrido "
        "frente al ATR. La versión de libro es diaria y no lleva stop; aquí se añade uno por "
        "ATR, porque en perpetuos apalancados es obligatorio, con objetivo a R:R fijo y "
        "duración máxima corta. NO usar en tendencias fuertes (las velas cierran en su extremo "
        "una tras otra) ni en temporalidades cortas, donde el extremo es ruido."
    )
    category = "mean_reversion"
    recommended_tfs = ("2h", "4h")
    min_bars = 60
    evidence = "mixta"
    evidence_note = (
        "Efecto descrito en ETF de renta variable con velas diarias (Pagonidis, 2013); sin "
        "respaldo publicado en intradía ni en perpetuos de cripto netos de costes."
    )
    param_specs = (
        ParamSpec(name="threshold", label="Umbral de extremo (IBS)", kind="float", default=0.2,
                  min=0.05, max=0.4, step=0.05, group="Señal",
                  description="Largo si el IBS baja de este valor; corto si supera 1 menos este "
                              "valor (0.2 → 0.2 / 0.8)."),
        ParamSpec(name="min_range_atr", label="Rango mínimo de la vela (ATR)", kind="float",
                  default=0.0, min=0.0, max=5.0, step=0.1, group="Filtros",
                  description="Descarta velas casi planas, donde el IBS es ruido; 0 desactiva."),
        ParamSpec(name="stop_atr", label="Stop (ATR)", kind="float", default=2.0, min=0.5,
                  max=6.0, step=0.1, group="Gestión",
                  description="Distancia del stop a la entrada en ATR(14)."),
        ParamSpec(name="rr", label="R:R del objetivo", kind="float", default=2.0, min=0.3,
                  max=5.0, step=0.1, group="Gestión", description="Múltiplo del riesgo."),
        ParamSpec(name="max_hold_bars", label="Duración máxima (velas)", kind="int",
                  default=12, min=1, max=1000, group="Gestión", advanced=True,
                  description="Salida por tiempo si no se alcanza stop ni objetivo."),
        ParamSpec(name="max_cost_r", label="Coste máximo (R)", kind="float", default=0.35,
                  min=0.05, max=2.0, step=0.05, group="Gestión", advanced=True,
                  description="Por encima de este coste ida y vuelta en R el plan no es viable."),
    )

    def warmup_bars(self, params: Params) -> int:
        """El ATR asentado más la vela anterior (la racha)."""
        return ATR_SETTLE + 1

    # ------------------------------------------------------------------ compute
    def compute(self, df: pd.DataFrame, params: Params, ctx: StrategyContext) -> Analysis:
        p = params
        low, high = self._levels(p)
        ibs = internal_bar_strength(df)
        atr = kit.safe_atr(df, ATR_PERIOD)
        range_atr = (df["high"] - df["low"]) / atr.where(atr > 0)
        moved = range_atr >= p.get_float("min_range_atr")
        setup: dict[Side, pd.Series] = {"long": (ibs < low) & moved,
                                        "short": (ibs > high) & moved}
        fresh = {side: ~m.shift(1, fill_value=False) for side, m in setup.items()}
        signals = self._signals(df, p, ctx, {s: setup[s] & fresh[s] for s in setup}, atr, ibs)

        last = kit.last_closed_pos(df)
        assert last is not None  # analyze guarantees enough closed bars
        return Analysis(
            overlays=self._overlays(df, p, atr, ibs, signals),
            panes=(PaneSpec(id="ibs", title="Fuerza interna de la vela (IBS)", fixed_range=(0, 1),
                            ref_lines=(RefLine(value=high, label="corto", role="warn"),
                                       RefLine(value=0.5, role="muted"),
                                       RefLine(value=low, label="largo", role="warn"))),),
            panel=self._panel(df, p, ctx, last, ibs, range_atr, atr),
            checklist=self._checklist(p, last, ibs, range_atr, moved, fresh),
            signals=signals,
            notes=["Stop, objetivo y duración fijos: la versión de libro es diaria, no lleva "
                   "stop y sale cuando el IBS se da la vuelta."],
        )

    # ------------------------------------------------------------------ pieces
    @staticmethod
    def _levels(p: Params) -> tuple[float, float]:
        """IBS por debajo del cual es largo y por encima del cual es corto."""
        t = p.get_float("threshold")
        return t, 1.0 - t

    def _signals(self, df: pd.DataFrame, p: Params, ctx: StrategyContext,
                 trig: dict[Side, pd.Series], atr: pd.Series, ibs: pd.Series) -> list[Signal]:
        stop_atr = p.get_float("stop_atr")
        rules = StopRules(min_atr=0.0, max_atr=stop_atr + 1.0,
                          max_cost_r=p.get_float("max_cost_r"))
        closed = kit.closed_mask(df)
        close = df["close"].to_numpy(dtype=np.float64)
        out: list[Signal] = []
        for side, mask in trig.items():
            sgn = 1.0 if side == "long" else -1.0
            for pos in np.flatnonzero(mask.to_numpy(dtype=bool) & closed).tolist():
                a = kit.at(atr, pos)
                res = make_signal(
                    df, pos, ctx, side=side, stop=float(close[pos]) - sgn * stop_atr * a,
                    rr=p.get_float("rr"), atr=a, rules=rules,
                    max_hold_bars=p.get_int("max_hold_bars"),
                    reason=f"IBS = {fnum(kit.at(ibs, pos))}: la vela cierra pegada a su "
                           f"{'mínimo' if side == 'long' else 'máximo'}; se espera reversión",
                    tags=("mean_reversion", "ibs"),
                    invalidation="Se invalida si el precio toca el stop antes de ejecutar.",
                )
                if isinstance(res, Signal):
                    out.append(res)
        return out

    def _overlays(self, df: pd.DataFrame, p: Params, atr: pd.Series, ibs: pd.Series,
                  signals: Sequence[Signal]) -> list[Overlay]:
        rng = df["high"] - df["low"]
        low, high = self._levels(p)
        return [
            kit.line("long_level", f"Cierre con IBS {fnum(low)}", df["low"] + low * rng,
                     role="bull", style="dotted",
                     visible=False),
            kit.line("short_level", f"Cierre con IBS {fnum(high)}", df["low"] + high * rng,
                     role="bear", style="dotted",
                     visible=False),
            kit.signal_markers(signals),
            kit.line("ibs", "IBS", ibs, pane="ibs", role="primary", decimals=2),
        ]

    def _panel(self, df: pd.DataFrame, p: Params, ctx: StrategyContext, i: int, ibs: pd.Series,
               range_atr: pd.Series, atr: pd.Series) -> list[PanelItem]:
        close, a, v = kit.at(df["close"], i), kit.at(atr, i), kit.at(ibs, i)
        r, need = kit.at(range_atr, i), p.get_float("min_range_atr")
        low, high = self._levels(p)
        reading: str
        tone: Tone
        if not math.isfinite(v):
            reading, tone = "vela sin rango", "neutral"
        elif v < low:
            reading, tone = "cierre pegado al mínimo: candidato a largo", "bull"
        elif v > high:
            reading, tone = "cierre pegado al máximo: candidato a corto", "bear"
        else:
            reading, tone = "sin extremo: nada que hacer", "neutral"
        stop = p.get_float("stop_atr") * a
        return [
            kit.item("Vela", "IBS", v, "float", reading, tone),
            kit.item("Vela", "IBS de la vela anterior", kit.at(ibs, i - 1), "float",
                     "solo cuenta la primera vela de una racha"),
            kit.item("Vela", "Máximo de la vela", kit.at(df["high"], i), "price", "IBS = 1"),
            kit.item("Vela", "Mínimo de la vela", kit.at(df["low"], i), "price", "IBS = 0"),
            kit.item("Filtros", "Rango de la vela", r, "atr",
                     f"mínimo {fnum(need, 1)} ATR" if math.isfinite(r) else "sin datos",
                     "warn" if math.isfinite(r) and r < need else "neutral"),
            kit.item("Volatilidad", f"ATR({ATR_PERIOD})", a, "price",
                     f"{fpct(kit.div(a, close) * 100, 3)} del precio por vela"),
            kit.item("Volatilidad", "Stop por ATR", stop, "price",
                     f"{fpct(kit.div(stop, close) * 100, 3)} del precio; las comisiones ida y "
                     f"vuelta son {fnum(2 * (ctx.fee_bps_taker + ctx.slippage_bps), 0)} pb"),
        ]

    def _checklist(self, p: Params, i: int, ibs: pd.Series, range_atr: pd.Series,
                   moved: pd.Series, fresh: dict[Side, pd.Series]) -> list[CheckItem]:
        v = kit.at(ibs, i)
        long = not v > 0.5
        level = self._levels(p)[0 if long else 1]
        return [
            kit.check(f"IBS {'<' if long else '>'} {fnum(level)}",
                      bool(v < level if long else v > level),
                      f"IBS = {fnum(v)}; evaluado para {'largos' if long else 'cortos'}"),
            kit.check(f"Rango de la vela ≥ {fnum(p.get_float('min_range_atr'), 1)} ATR",
                      bool(moved.iat[i]), f"{fnum(kit.at(range_atr, i))} ATR"),
            kit.check("Primera vela de la racha",
                      bool(fresh["long" if long else "short"].iat[i]),
                      "la vela anterior no cumplía ya la condición"),
        ]
