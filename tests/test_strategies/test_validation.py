"""Estado de validación: campo del catálogo, mapa central y valor por defecto."""
from __future__ import annotations

import json
import re

import pytest

from strategies import catalog, get_strategy, list_strategies
from strategies.validation import (
    EXP002_REPORT,
    EXP004_REPORT,
    EXP033_REPORT,
    EXP035_REPORT,
    EXP055_REPORT,
    PHASE1_REPORT,
    PROD_REPORT,
    UNTESTED,
    VALIDATION,
    VALIDATION_STATUSES,
    validation_for,
)

STRATEGIES = list_strategies()


def test_estados_admitidos():
    assert VALIDATION_STATUSES == ("validated", "not_validated", "untested")


@pytest.mark.parametrize("sid", STRATEGIES)
def test_toda_estrategia_expone_el_campo_con_un_valor_valido(sid):
    meta = get_strategy(sid).meta()
    assert meta["validation"] in VALIDATION_STATUSES
    assert isinstance(meta["validation_note"], str) and meta["validation_note"]
    assert isinstance(meta["validation_report"], str)
    json.dumps(meta, allow_nan=False)


def test_evidence_conserva_su_significado():
    for item in catalog():
        assert item["evidence"] in ("publicada", "mixta", "folclore")
        assert item["evidence_note"]


#: estrategias del catálogo escritas después de la fase 1 (con su propio informe y nota)
NEW_AFTER_PHASE1 = {"ma_cross_scalp", "ma_cross_fast_ny", "dual_thrust", "ibs_reversion",
                    "ma_cross_trend", "range_edge_limit", "trend_pullback_limit"}

#: las que el laboratorio probó aparte: informe y celdas que lee el frontend (mejor celda de
#: desarrollo con los parámetros por defecto, copiada del informe)
LAB_ONLY = {
    "trend_pullback_limit": (EXP002_REPORT, [("cripto", "-0.000", "4h", "203")]),
    "range_edge_limit": (EXP002_REPORT, [("cripto", "+0.028", "4h", "78")]),
    "ma_cross_trend": (EXP035_REPORT, [("cripto", "+0.023", "2h", "312"),
                                       ("metales", "+0.219", "2h", "44")]),
    "dual_thrust": (EXP055_REPORT, [("cripto", "+0.074", "2h", "637")]),
    "ibs_reversion": (EXP055_REPORT, [("cripto", "-0.029", "2h", "2817")]),
}


def _celdas(nota: str) -> list[tuple[str, ...]]:
    """Lo que lee el frontend (src/dashboard/frontend/src/lib/journal.ts → labCells): desde el
    literal «Mejor E[R] neto:», cada «ámbito ±x R (tf, n=N)» es una celda."""
    inicio = re.search(r"Mejor E\[R\] neto:", nota, re.IGNORECASE)
    assert inicio is not None
    return re.findall(r"(\S+)\s+([+-]?\d+(?:\.\d+)?)\s*R\s*\(([^,()]+),\s*n\s*=\s*(\d+)\)",
                      nota[inicio.start():])


def test_las_21_estan_no_validadas_con_nota_e_informe():
    assert len(STRATEGIES) == 28
    phase1 = [item for item in catalog() if item["id"] not in NEW_AFTER_PHASE1]
    assert len(phase1) == 21
    for item in phase1:
        assert item["validation"] == "not_validated", item["id"]
        assert item["validation_report"] == PHASE1_REPORT
        assert item["validation_note"].startswith("No validada en fase 1")
        assert "cripto" in item["validation_note"] and "metales" in item["validation_note"]


def test_las_nuevas_traen_su_propio_informe_y_nota():
    por_id = {i["id"]: i for i in catalog()}
    for sid in {"ma_cross_scalp"}:
        assert por_id[sid]["validation"] == "not_validated"
        assert por_id[sid]["validation_report"] == EXP004_REPORT != PHASE1_REPORT
        nota = por_id[sid]["validation_note"]
        assert nota.startswith("No validada en EXP-004") and "fase 1" not in nota
        assert "cripto" in nota and "XAUUSDT" in nota


def test_ma_cross_fast_ny_no_validada_en_exp_033():
    por_id = {i["id"]: i for i in catalog()}
    item = por_id["ma_cross_fast_ny"]
    assert item["validation"] == "not_validated"
    assert item["validation_report"] == EXP033_REPORT not in (PROD_REPORT, PHASE1_REPORT)
    nota = item["validation_note"]
    assert nota.startswith("No validada en EXP-033") and "fase 1" not in nota
    assert "EXP-034" in nota and "-0.336 R en 5m y -0.359 R en 15m" in nota
    # solo deben salir dos celdas
    assert _celdas(nota) == [("cripto", "-0.093", "15m", "1915"),
                             ("metales", "-0.222", "15m", "183")]


@pytest.mark.parametrize("sid", sorted(LAB_ONLY))
def test_las_probadas_en_el_laboratorio_no_validadas_con_su_informe(sid):
    informe, celdas = LAB_ONLY[sid]
    item = {i["id"]: i for i in catalog()}[sid]
    assert item["validation"] == "not_validated"
    assert item["validation_report"] == informe
    nota = item["validation_note"]
    assert nota.startswith("No validada en EXP-0") and "fase 1" not in nota
    assert _celdas(nota) == celdas


def test_las_28_estan_en_el_mapa():
    assert set(VALIDATION) == set(STRATEGIES)
    assert len(VALIDATION) == 28


def test_las_notas_difieren_por_estrategia():
    notas = {item["validation_note"] for item in catalog()}
    assert len(notas) == len(STRATEGIES)


def test_estrategia_ausente_del_mapa_es_untested():
    assert validation_for("no_existe_xyz") is UNTESTED
    assert UNTESTED.status == "untested" and UNTESTED.report == ""


def test_cambiar_una_sola_estrategia(monkeypatch):
    from strategies.validation import Validation

    monkeypatch.setitem(VALIDATION, "ema_ribbon_pullback",
                        Validation("validated", "ok", "docs/x.md"))
    por_id = {i["id"]: i for i in catalog()}
    assert por_id["ema_ribbon_pullback"]["validation"] == "validated"
    assert por_id["ema_ribbon_pullback"]["validation_report"] == "docs/x.md"
    assert por_id["macd_momentum"]["validation"] == "not_validated"
