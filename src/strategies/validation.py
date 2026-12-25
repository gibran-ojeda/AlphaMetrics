"""Estado de validación de cada estrategia (una sola fuente de verdad).

Es independiente de ``Strategy.evidence`` (respaldo bibliográfico de la idea): aquí
se anota si la estrategia, tal como está implementada, superó un backtest neto de
costes con criterios fijados de antemano. Lo no validado se MARCA, no se oculta.

Valores: ``validated`` | ``not_validated`` | ``untested`` (por defecto: una estrategia
que no figura en :data:`VALIDATION`, p. ej. una recién escrita). ``Strategy.meta()``
lo expone con las claves ``validation``, ``validation_note`` y ``validation_report``.

Para cambiar UNA estrategia (p. ej. tras un walk-forward propio): sustituir su entrada
en :data:`VALIDATION` por ``Validation("validated", "<nota>", "<ruta del informe>")``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, get_args

ValidationStatus = Literal["validated", "not_validated", "untested"]
VALIDATION_STATUSES: tuple[str, ...] = get_args(ValidationStatus)


@dataclass(frozen=True, slots=True)
class Validation:
    """Resultado de validación de una estrategia: estado, nota corta e informe."""

    status: ValidationStatus
    note: str
    report: str = ""


UNTESTED = Validation(
    "untested", "Sin validar: todavía no se ha probado en backtest.",
)
NOT_VALIDATED = Validation(
    "not_validated",
    "No validada: no superó los criterios de backtest netos de costes. Es material de "
    "estudio, no una recomendación.",
)

VALIDATION: dict[str, Validation] = dict.fromkeys(
    (
        "bollinger_reversion",
        "cvd_divergence",
        "donchian_break_retest",
        "dual_thrust",
        "ema_ribbon_pullback",
        "fvg_bos_continuation",
        "ibs_reversion",
        "liquidity_sweep_reclaim",
        "ma_cross_fast",
        "macd_momentum",
        "opening_range_breakout",
        "pivot_bounce",
        "rsi2_connors_reversion",
        "rsi_divergence",
        "session_levels_break",
        "squeeze_breakout",
        "sr_zone_reaction",
        "stoch_range_fade",
        "supertrend_follow",
        "volume_profile_rotation",
        "vwap_band_reversion",
        "vwap_trend_pullback",
    ),
    NOT_VALIDATED,
)


def validation_for(strategy_id: str) -> Validation:
    """Validación de la estrategia (``untested`` si no figura en :data:`VALIDATION`)."""
    return VALIDATION.get(strategy_id, UNTESTED)


__all__ = [
    "NOT_VALIDATED",
    "UNTESTED",
    "VALIDATION",
    "VALIDATION_STATUSES",
    "Validation",
    "ValidationStatus",
    "validation_for",
]
