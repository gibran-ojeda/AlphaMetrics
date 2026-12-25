"""Cruce de medias rápido restringido a la sesión de Nueva York (variante de ``ma_cross_fast``).

Es ``ma_cross_fast`` (T02) con UN solo cambio: solo emite señales si la vela de señal CIERRA
dentro de una ventana horaria UTC (por defecto 13:00–21:00, la sesión de Nueva York). Todo lo
demás se hereda sin tocar: cruce, filtro anti-rango, volatilidad mínima, stop (incluida la
ampliación al suelo por coste), objetivo a ``rr`` R, duración máxima, enfriamiento y
``book_exit`` (la salida por cruce inverso no se limita a la ventana: una posición abierta
dentro de ella puede cerrarse fuera).

Por qué: una semana de sugerencias del tracker en producción (2026-12-11 a 2026-12-17; 113
sugerencias cerradas de 4 estrategias) mostró que en metales (XAU, XAG, XPT, XPD, COPPER) las
señales de dentro de 13–21 UTC rindieron E[R] +0.49 R (n 26) frente a ≈ -0.69 R fuera de la
ventana; en cripto la ventana no ayudó. La liquidez del oro y sus movimientos direccionales se
concentran en las horas de COMEX y de datos de EE. UU. Era un hallazgo EN MUESTRA, y los
backtests no lo confirman:

- EXP-033 (desarrollo: oro 2025-12 a 2026-06, plata 2026-01 a 2026-06): la variante pierde lo
  mismo que ``ma_cross_fast`` en metales, -0.29 R en 5m y -0.22 R en 15m.
- EXP-034 (mirada al tramo reservado, metales de 2026-07 a 2026-11, no valida): también
  pierde, -0.34 R en 5m y -0.36 R en 15m.

En ninguno de los dos la diferencia entre dentro y fuera de la ventana es significativa.
Informes: ``docs/backtests/2026-12-17_prod_sugerencias.md``,
``docs/backtests/2026-12-17_exp-033_ny_metales.md`` y
``docs/backtests/2026-12-17_exp-034_ny_reservado.md``.

Ventana (``session_start_utc`` / ``session_end_utc``), sobre la hora ``h`` (0–23) del CIERRE
de la vela de señal, es decir, apertura + temporalidad (la misma ``signal_time`` de la señal):

- ``inicio < fin``: dentro si ``inicio <= h < fin`` (13 y 21 → cierres de 13:00 a 20:59).
- ``inicio > fin``: la ventana cruza la medianoche: ``h >= inicio`` o ``h < fin``.
- ``inicio == fin``: el filtro de sesión está apagado (todas las horas).
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from strategies import kit
from strategies.base import register
from strategies.library.ma_cross_fast import MaCrossFast
from strategies.params import ParamSpec, Params
from strategies.types import Analysis, CheckItem, Side, Signal, StrategyContext

SECONDS_PER_HOUR = 3600
HOURS_PER_DAY = 24


def close_hours(df: pd.DataFrame, ctx: StrategyContext) -> NDArray[np.int64]:
    """Hora UTC (0–23) del CIERRE de cada vela: apertura + temporalidad (``signal_time``)."""
    close_epoch = kit.times_of(df) + np.int64(ctx.tf_seconds)
    return np.asarray((close_epoch // SECONDS_PER_HOUR) % HOURS_PER_DAY, dtype=np.int64)


def in_window(hours: NDArray[np.int64], start: int, end: int) -> NDArray[np.bool_]:
    """Qué horas caen en la ventana ``[start, end)`` (cruza la medianoche si ``start > end``;
    ``start == end`` = todas)."""
    if start == end:
        return np.ones(hours.shape, dtype=bool)
    if start < end:
        return np.asarray((hours >= start) & (hours < end), dtype=bool)
    return np.asarray((hours >= start) | (hours < end), dtype=bool)


@register
class MaCrossFastNy(MaCrossFast):
    id = "ma_cross_fast_ny"
    name = "Cruce de medias rápido · sesión de Nueva York"
    summary = ("Cruce de medias rápido (EMA 9/21) que solo opera si la vela cierra en la "
               "sesión de Nueva York (13:00–21:00 UTC).")
    description = (
        "Es el cruce de medias rápido (EMA 9/21, o HMA / KAMA) con sus mismos filtros "
        "anti-rango y de volatilidad, stop por ATR o swing y objetivo a R:R fijo, pero solo "
        "emite señal si la vela cierra dentro de una ventana horaria UTC, por defecto la "
        "sesión de Nueva York (13:00–21:00 UTC). Pensada para metales como XAUUSDT en 5m–15m: "
        "su liquidez y sus movimientos direccionales se concentran en las horas de COMEX y de "
        "datos de EE. UU. Fuera de la ventana permanece en silencio. La ventana sale de una "
        "semana de sugerencias en vivo (en muestra), y en los backtests (EXP-033 y EXP-034) "
        "no mejoró a la original. NO usar en mercados laterales ni en 1m."
    )
    category = "trend"
    recommended_tfs = ("5m", "15m")  # type: ignore[assignment]
    evidence = "folclore"
    evidence_note = (
        "Derivada de ma_cross_fast (definición estándar, sin respaldo neto de costes en "
        "intradía). La ventana 13–21 UTC se eligió mirando una semana de sugerencias en "
        "producción (2026-12-11 a 17, 113 cerradas): metales dentro de la ventana E[R] +0.49 R "
        "(n 26) frente a ≈ -0.69 R fuera; en cripto no ayudó. Era en muestra, y los "
        "backtests no lo confirman. En EXP-033 (oro 2025-12 a 2026-06, plata 2026-01 a "
        "2026-06) la variante pierde lo mismo que ma_cross_fast en metales: -0.29 R en 5m y "
        "-0.22 R en 15m; en el tramo reservado (EXP-034, 2026-07 a 2026-11), -0.34 R y "
        "-0.36 R. Ver docs/backtests/2026-12-17_prod_sugerencias.md, "
        "docs/backtests/2026-12-17_exp-033_ny_metales.md y "
        "docs/backtests/2026-12-17_exp-034_ny_reservado.md."
    )
    param_specs = (  # type: ignore[assignment]
        *MaCrossFast.param_specs,
        ParamSpec(name="session_start_utc", label="Sesión: hora de inicio (UTC)", kind="int",
                  default=13, min=0, max=23, step=1.0, group="Sesión", advanced=True,
                  description="Solo opera si la vela de señal cierra a esta hora UTC o después "
                              "(13 = 8:00 en Nueva York en horario de invierno, antes de los "
                              "datos de EE. UU. de las 8:30)."),
        ParamSpec(name="session_end_utc", label="Sesión: hora de fin (UTC)", kind="int",
                  default=21, min=0, max=24, step=1.0, group="Sesión", advanced=True,
                  description="La vela de señal debe cerrar antes de esta hora UTC. Si el inicio "
                              "es mayor que el fin la ventana cruza la medianoche; si son "
                              "iguales el filtro de sesión se apaga."),
    )

    # ------------------------------------------------------------------ pieces
    def _session_mask(self, df: pd.DataFrame, p: Params, ctx: StrategyContext
                      ) -> NDArray[np.bool_]:
        return in_window(close_hours(df, ctx), p.get_int("session_start_utc"),
                         p.get_int("session_end_utc"))

    def _signals(
        self, df: pd.DataFrame, p: Params, ctx: StrategyContext,
        conds: dict[Side, dict[str, pd.Series]], atr: pd.Series,
    ) -> list[Signal]:
        """Igual que el padre, con la condición de sesión añadida (Y) a cada lado.

        ``conds`` se copia: las condiciones originales (usadas luego por los overlays y el
        checklist del padre) quedan intactas.
        """
        session = pd.Series(self._session_mask(df, p, ctx), index=df.index)
        gated: dict[Side, dict[str, pd.Series]] = {
            side: {**cs, "session": session} for side, cs in conds.items()}
        return super()._signals(df, p, ctx, gated, atr)

    def compute(self, df: pd.DataFrame, params: Params, ctx: StrategyContext) -> Analysis:
        analysis = super().compute(df, params, ctx)
        start, end = params.get_int("session_start_utc"), params.get_int("session_end_utc")
        if start == end:
            return replace(analysis, notes=[
                *analysis.notes,
                "Filtro de sesión apagado (inicio = fin): opera a cualquier hora, como "
                "ma_cross_fast."])
        window = f"{start:02d}:00–{end:02d}:00 UTC"
        notes = [*analysis.notes,
                 f"Solo emite señales si la vela cierra entre {window}; fuera de esa ventana "
                 "permanece en silencio."]
        last = kit.last_closed_pos(df)
        assert last is not None  # analyze guarantees enough closed bars
        hour = int(close_hours(df, ctx)[last])
        inside = bool(in_window(np.array([hour], dtype=np.int64), start, end)[0])
        item = CheckItem(label=f"Sesión de Nueva York: la vela cierra entre {window}",
                         met=inside, detail=f"la última vela cerrada cierra a las {hour:02d}h UTC")
        return replace(analysis, notes=notes, checklist=[*analysis.checklist, item])
