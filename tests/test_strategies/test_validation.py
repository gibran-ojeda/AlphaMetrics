"""Estado de validación: campo del catálogo, mapa central y valor por defecto."""
from __future__ import annotations

import json

import pytest

from strategies import catalog, get_strategy, list_strategies
from strategies.validation import (
    NOT_VALIDATED,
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


def test_ninguna_esta_validada_y_la_nota_no_trae_cifras():
    for item in catalog():
        assert item["validation"] == "not_validated", item["id"]
        assert item["validation_note"] == NOT_VALIDATED.note
        assert not any(ch.isdigit() for ch in item["validation_note"])
        assert item["validation_report"] == ""


def test_todas_estan_en_el_mapa():
    assert set(VALIDATION) == set(STRATEGIES)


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
