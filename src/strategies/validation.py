"""Estado de validación de cada estrategia (una sola fuente de verdad).

Es independiente de ``Strategy.evidence`` (respaldo bibliográfico de la idea): aquí
se anota si la estrategia, tal como está implementada, superó los criterios de
validación del laboratorio (``src/lab/criteria.py``). Lo no validado se MARCA, no se
oculta ni se borra. Las 21 estrategias de la fase 1 comparten el informe del barrido
(:data:`PHASE1_REPORT`); las posteriores (``ma_cross_scalp``, ``ma_cross_fast_ny`` y las
cinco que el laboratorio probó aparte: ``trend_pullback_limit``, ``range_edge_limit``,
``ma_cross_trend``, ``dual_thrust`` e ``ibs_reversion``) llevan su propio informe y nota.

Valores: ``validated`` | ``not_validated`` | ``untested`` (por defecto: una estrategia
que no figura en :data:`VALIDATION`, p. ej. una recién escrita). ``Strategy.meta()``
lo expone con las claves ``validation``, ``validation_note`` y ``validation_report``.

Las rutas de informe (``docs/backtests/...``) y las referencias al laboratorio (``src/lab``)
son relativas al repositorio DayTrading, donde se hicieron los backtests; aquí son solo
una referencia textual.

Para cambiar UNA estrategia (p. ej. tras un nuevo walk-forward): sustituir su entrada
en :data:`VALIDATION` por ``Validation("validated", "<nota>", "<ruta del informe>")``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, get_args

ValidationStatus = Literal["validated", "not_validated", "untested"]
VALIDATION_STATUSES: tuple[str, ...] = get_args(ValidationStatus)

PHASE1_REPORT = "docs/backtests/2026-12-11_barrido_21.md"
EXP004_REPORT = "docs/backtests/2026-12-17_exp-004_rejilla.md"
PROD_REPORT = "docs/backtests/2026-12-17_prod_sugerencias.md"
EXP002_REPORT = "docs/backtests/2026-12-11_exp-002_rejilla.md"
EXP033_REPORT = "docs/backtests/2026-12-17_exp-033_ny_metales.md"
EXP035_REPORT = "docs/backtests/2026-12-18_exp-035_cruce_tendencia_ema200.md"
EXP055_REPORT = "docs/backtests/2026-12-23_exp-055_dual_thrust_ibs.md"


@dataclass(frozen=True, slots=True)
class Validation:
    """Resultado de validación de una estrategia: estado, nota corta y informe."""

    status: ValidationStatus
    note: str
    report: str = ""


UNTESTED = Validation(
    "untested", "Sin validar: todavía no se ha pasado por el laboratorio de backtest.",
)

# Mejor celda (tf) por clase de activo del barrido de 21 estrategias, parámetros por
# defecto, 2024-01 a 2026-11: (E[R] neto, tf, operaciones) en cripto y en metales.
# Cifras copiadas de la sección (a) de PHASE1_REPORT (con punto decimal, como el
# resto del catálogo).
_Cell = tuple[str, str, int]
_BEST_SWEEP: dict[str, tuple[_Cell, _Cell]] = {
    "bollinger_reversion": (("-0.200", "1h", 509), ("-0.209", "5m", 313)),
    "cvd_divergence": (("-0.129", "1h", 194), ("-0.239", "15m", 425)),
    "donchian_break_retest": (("-0.098", "1h", 2902), ("-0.100", "1h", 545)),
    "ema_ribbon_pullback": (("-0.065", "1h", 1949), ("-0.000", "1h", 381)),
    "fvg_bos_continuation": (("-0.102", "1h", 784), ("-0.019", "30m", 267)),
    "liquidity_sweep_reclaim": (("-0.175", "1h", 2928), ("-0.237", "1h", 531)),
    "ma_cross_fast": (("-0.085", "30m", 2519), ("-0.079", "1h", 306)),
    "macd_momentum": (("-0.042", "1h", 1012), ("-0.130", "1h", 214)),
    "opening_range_breakout": (("-0.073", "1h", 1569), ("-0.134", "1m", 149)),
    "pivot_bounce": (("-0.110", "30m", 1898), ("-0.228", "30m", 254)),
    "rsi2_connors_reversion": (("-0.064", "1h", 2414), ("-0.063", "1h", 474)),
    "rsi_divergence": (("-0.144", "1h", 278), ("-0.226", "30m", 121)),
    "session_levels_break": (("-0.107", "30m", 2407), ("-0.098", "1h", 187)),
    "squeeze_breakout": (("-0.008", "1h", 476), ("+0.023", "30m", 119)),
    "sr_zone_reaction": (("-0.137", "1h", 1970), ("-0.216", "15m", 984)),
    "stoch_range_fade": (("-0.188", "1h", 1547), ("-0.271", "15m", 726)),
    "supertrend_follow": (("-0.034", "1h", 1386), ("-0.040", "30m", 557)),
    "volume_climax_reversal": (("-0.163", "1h", 69), ("-0.131", "1h", 43)),
    "volume_profile_rotation": (("-0.132", "30m", 2140), ("-0.034", "30m", 243)),
    "vwap_band_reversion": (("-0.175", "5m", 925), ("+0.014", "1h", 40)),
    "vwap_trend_pullback": (("-0.074", "1h", 1932), ("-0.175", "1h", 260)),
}


def _sweep_note(crypto: _Cell, metals: _Cell) -> str:
    def cell(c: _Cell) -> str:
        return f"{c[0]} R ({c[1]}, n={c[2]})"

    return (
        "No validada en fase 1: ninguna temporalidad cumple los criterios (parámetros por "
        "defecto; cripto 2024-01 a 2026-11, metales ~1 año). Mejor E[R] neto: "
        f"cripto {cell(crypto)}; metales {cell(metals)}."
    )


VALIDATION: dict[str, Validation] = {
    sid: Validation("not_validated", _sweep_note(*cells), PHASE1_REPORT)
    for sid, cells in _BEST_SWEEP.items()
}

# ma_cross_scalp (fase 3): probada en EXP-004, 24 celdas 1m-3m (entrada límite o a mercado,
# atr_mult 1.0/1.5, rr 1.0/1.5). Mejor E[R] neto por clase de activo, copiado de las tablas
# de celdas de EXP004_REPORT: cripto 3m límite (atr_mult=1.5, rr=1.0), XAUUSDT 2m límite
# (atr_mult=1.5, rr=1.0). Los ajustes posteriores (EXP-005, filtros de precio y volumen;
# EXP-006, entrada por ruptura, 0 de 12 celdas; mejor cripto -0.322 R en 3m, de
# docs/backtests/2026-12-17_exp-006_rejilla.md) tampoco pasaron y no cambian el informe.
# EXP-007 (mirada fuera de escalera al tramo reservado, en el VPS) no valida por diseño:
# las 9 celdas negativas en los 5 símbolos; la menos mala de XAUUSDT, límite 1m, -0.237 R
# con n = 124 (docs/backtests/2026-12-17_exp-007_final.md). Sus cifras van escritas sin el
# formato «R (tf, n=…)» para que lib/journal.ts → labCells no las tome por celdas de
# desarrollo.
VALIDATION["ma_cross_scalp"] = Validation(
    "not_validated",
    "No validada en EXP-004: ninguna de las 24 celdas (1m, 2m y 3m; entrada límite o a "
    "mercado) cumple los criterios (cripto 2024-01 a 2026-06, XAUUSDT 2025-12 a 2026-06). "
    "Mejor E[R] neto: cripto -0.298 R (3m, n=7321); XAUUSDT -0.425 R (2m, n=474). "
    "Los ajustes posteriores tampoco pasaron: EXP-005 (ningún filtro de precio o volumen "
    "deja un tercil con E[R] > 0) y EXP-006 (entrada por ruptura, 0 de 12 celdas; mejor "
    "cripto -0.322 R en 3m). EXP-007 (mirada al tramo reservado, jul. a dic. 2026; no "
    "valida): las 9 celdas, negativas en los 5 símbolos; la menos mala en XAUUSDT, "
    "-0.237 R en 1m con entrada límite (124 operaciones).",
    EXP004_REPORT,
)

# ma_cross_fast_ny: variante de ma_cross_fast con ventana de sesión 13-21 UTC, derivada de una
# semana de sugerencias del tracker en producción (PROD_REPORT, en muestra). Probada en
# EXP-033 (desarrollo): 4 celdas, ma_cross_fast y la variante en 5m y 15m, taker, 0 de 8
# grupos validados. Mejor E[R] neto de la variante por clase, copiado de las tablas de
# EXP033_REPORT: cripto 15m y metales 15m. lib/journal.ts → labCells las lee como celdas
# porque van justo detrás de «Mejor E[R] neto:» (literal, sin nada en medio). El resto de las
# cifras, incluida la mirada al reservado de EXP-034 (metales, 2026-07 a 2026-11, fuera de
# escalera, no valida), va sin el formato «R (tf, n=…)» para que labCells no las tome por celdas.
VALIDATION["ma_cross_fast_ny"] = Validation(
    "not_validated",
    "No validada en EXP-033: ninguna celda (5m y 15m, con la ventana 13-21 UTC y sin ella) "
    "cumple los criterios (cripto 2024-01 a 2026-06; XAUUSDT 2025-12 y XAGUSDT 2026-01 a "
    "2026-06). Mejor E[R] neto: cripto -0.093 R (15m, n=1915); metales -0.222 R (15m, "
    "n=183). La ventana no mejora a ma_cross_fast: en metales 5m las operaciones de dentro "
    "dan -0.300 R y las de fuera -0.262 R. En el tramo reservado (EXP-034, metales de "
    "2026-07 a 2026-11) también pierde: -0.336 R en 5m y -0.359 R en 15m. Salió de una "
    "semana de sugerencias en producción (2026-12-11 a 17), en muestra.",
    EXP033_REPORT,
)


# Las cinco que el laboratorio probó aparte del barrido. Cada nota cita la mejor celda de
# desarrollo con los parámetros por defecto, copiada de las tablas de su informe; si otra
# configuración dio más, se dice sin el formato «R (tf, n=…)» (lib/journal.ts → labCells).
# EXP-002: 12 celdas por estrategia, entrada límite con coste maker.
VALIDATION["trend_pullback_limit"] = Validation(
    "not_validated",
    "No validada en EXP-002: ninguna de sus 12 celdas (1h y 4h, entrada límite con coste "
    "maker; cripto 2024-01 a 2026-06) cumple los criterios. Mejor E[R] neto: cripto -0.000 R "
    "(4h, n=203). Son los parámetros por defecto. Con la orden válida 3 velas en vez de 6 "
    "llega a +0.137 R en 4h, con solo 174 operaciones (el mínimo son 300). En 1h la límite "
    "sufre selección adversa: se llenan sobre todo las órdenes que salen peor. EXP-009 "
    "(entrada a mercado, 1h a 4h) tampoco pasa: con la salida de libro, lo mejor es "
    "+0.064 R en 2h (596 operaciones).",
    EXP002_REPORT,
)
VALIDATION["range_edge_limit"] = Validation(
    "not_validated",
    "No validada en EXP-002: ninguna de sus 12 celdas (1h y 4h, entrada límite con coste "
    "maker; cripto 2024-01 a 2026-06) cumple los criterios. Mejor E[R] neto: cripto +0.028 R "
    "(4h, n=78). Son los parámetros por defecto, con muy pocas operaciones (el mínimo son "
    "300); en 1h dan -0.051 R (254 operaciones).",
    EXP002_REPORT,
)
VALIDATION["ma_cross_trend"] = Validation(
    "not_validated",
    "No validada en EXP-035: ninguna de las 4 celdas (1h y 2h, EMA de tendencia 200 y 100; "
    "cripto 2024-01 a 2026-06; XAUUSDT desde 2025-12 y XAGUSDT desde 2026-01, hasta 2026-06) "
    "cumple los criterios. Mejor E[R] neto: cripto +0.023 R (2h, n=312); metales +0.219 R "
    "(2h, n=44). Son los parámetros por defecto. Los metales solo informan: no llegan a 100 "
    "operaciones. En 1h da -0.077 R en cripto y +0.006 R en metales. EXP-036 (ADX o "
    "efficiency ratio en vez de Choppiness, sin EMA de tendencia) tampoco pasa: ninguna "
    "celda cripto supera +0.003 R.",
    EXP035_REPORT,
)
VALIDATION["dual_thrust"] = Validation(
    "not_validated",
    "No validada en EXP-055: ninguna de sus 4 celdas (1h y 2h, k 0.5 y 0.7; cripto 2024-01 "
    "a 2026-06; metales sin probar) cumple los criterios. Mejor E[R] neto: cripto +0.074 R "
    "(2h, n=637). Son los parámetros por defecto (k 0.5). Con k 0.7 llega a +0.134 R en 2h "
    "(371 operaciones). Es positiva en las 4 celdas, pero no se distingue del azar: t de "
    "1.25 a 1.74 frente a un umbral de 2.39.",
    EXP055_REPORT,
)
VALIDATION["ibs_reversion"] = Validation(
    "not_validated",
    "No validada en EXP-055: ninguna de sus 2 celdas (2h, umbral 0.2 y 0.1; cripto 2024-01 a "
    "2026-06; metales sin probar) cumple los criterios. Mejor E[R] neto: cripto -0.029 R "
    "(2h, n=2817). Son los parámetros por defecto (umbral 0.2). Con 0.1 da -0.039 R, y las "
    "dos celdas pierden en BTC, ETH y SOL. Solo se probó en 2h: no dice nada del diario, "
    "donde está descrito el efecto.",
    EXP055_REPORT,
)


def validation_for(strategy_id: str) -> Validation:
    """Validación de la estrategia (``untested`` si no figura en :data:`VALIDATION`)."""
    return VALIDATION.get(strategy_id, UNTESTED)


__all__ = [
    "EXP002_REPORT",
    "EXP004_REPORT",
    "EXP033_REPORT",
    "EXP035_REPORT",
    "EXP055_REPORT",
    "PHASE1_REPORT",
    "PROD_REPORT",
    "UNTESTED",
    "VALIDATION",
    "VALIDATION_STATUSES",
    "Validation",
    "ValidationStatus",
    "validation_for",
]
