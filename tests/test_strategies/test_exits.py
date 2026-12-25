"""ExitPolicy: validación estricta, forma canónica, clave y neutralidad."""
from __future__ import annotations

import hashlib
from typing import Any

import pytest

from strategies.exits import ExitPolicy, check_book_exit


class TestExitPolicy:
    def test_por_defecto_es_neutra(self) -> None:
        p = ExitPolicy()
        assert p.is_neutral and p.canonical() == {} and not p.manages_stop
        assert ExitPolicy.from_dict({}) == p and ExitPolicy.from_dict(None) == p
        assert ExitPolicy.from_dict({"max_hold_mult": 1, "target": "keep"}).is_neutral

    def test_canonica_solo_lo_distinto_y_floats(self) -> None:
        p = ExitPolicy.from_dict({"trail_r": 2, "target": "none", "update": "tf",
                                  "opposite_exit": True})
        assert p.canonical() == {"opposite_exit": True, "target": "none", "trail_r": 2.0}
        assert list(p.canonical()) == sorted(p.canonical())
        assert isinstance(p.canonical()["trail_r"], float)
        assert ExitPolicy(target=3).canonical() == {"target": 3.0}
        assert p.canonical_json() == '{"opposite_exit":true,"target":"none","trail_r":2.0}'
        assert p.key() == hashlib.sha256(p.canonical_json().encode()).hexdigest()[:8]
        assert ExitPolicy(trail_r=2).key() == ExitPolicy(trail_r=2.0).key()
        assert ExitPolicy(trail_r=2).key() != ExitPolicy(trail_r=2.5).key()
        assert p.text() == "opposite_exit target=none trail_r=2"

    @pytest.mark.parametrize("data", [
        {"trail": 2}, {"trail_r": 0}, {"trail_r": -1}, {"trail_r": float("inf")},
        {"trail_r": "2"}, {"trail_r": True}, {"trail_activate_r": -0.5},
        {"breakeven_r": 0}, {"target": "far"}, {"target": 0}, {"target": float("nan")},
        {"max_hold_mult": 0}, {"opposite_exit": 1}, {"update": "5m"},
    ])
    def test_estricta(self, data: dict[str, Any]) -> None:
        with pytest.raises(ValueError):
            ExitPolicy.from_dict(data)

    def test_no_es_un_objeto(self) -> None:
        with pytest.raises(ValueError):
            ExitPolicy.from_dict([("trail_r", 2)])  # type: ignore[arg-type]


class TestBookExit:
    def test_claves_existentes_no_cambian(self) -> None:
        # calculadas ANTES de añadir book_exit: el campo nuevo no entra en la forma canónica
        # cuando vale False, así que ninguna política existente cambia de clave
        pinned = {
            '{"max_hold_mult":4.0,"target":"none","trail_r":1.0}': "71bc4d54",
            '{"opposite_exit":true,"target":"none"}': "93bb4416",
            '{"target":"none","trail_r":2.0}': "c93e5511",
            '{"target":"none"}': "b1b0c812",
        }
        for data in ({"trail_r": 1.0, "target": "none", "max_hold_mult": 4.0},
                     {"opposite_exit": True, "target": "none"},
                     {"trail_r": 2, "target": "none"}, {"target": "none"}):
            p = ExitPolicy.from_dict(data)
            assert pinned[p.canonical_json()] == p.key()
            assert ExitPolicy.from_dict({**data, "book_exit": False}).key() == p.key()

    def test_canonica_clave_texto_y_neutralidad(self) -> None:
        p = ExitPolicy.from_dict({"target": "none", "book_exit": True})
        assert not p.is_neutral and p.book_exit and not p.manages_stop
        assert p.canonical() == {"book_exit": True, "target": "none"}
        assert p.canonical_json() == '{"book_exit":true,"target":"none"}'
        assert p.key() == hashlib.sha256(p.canonical_json().encode()).hexdigest()[:8]
        assert p.key() != ExitPolicy(target="none").key()
        assert p.text() == "book_exit (salida clásica de la estrategia) target=none"
        assert not ExitPolicy(book_exit=True).is_neutral
        assert ExitPolicy.from_dict({"book_exit": False}).is_neutral
        assert ExitPolicy.from_dict(p.canonical()) == p

    @pytest.mark.parametrize("value", [1, 0, "true", None, 1.0])
    def test_bool_estricto(self, value: Any) -> None:
        with pytest.raises(ValueError, match="book_exit"):
            ExitPolicy.from_dict({"book_exit": value})

    def test_check_book_exit(self) -> None:
        check_book_exit(None, "rsi_divergence")
        check_book_exit({"trail_r": 2}, "rsi_divergence")  # sin book_exit: nada que comprobar
        check_book_exit({"book_exit": True}, "rsi2_connors_reversion")
        with pytest.raises(ValueError, match="no tiene salida clásica") as exc:
            check_book_exit(ExitPolicy(book_exit=True), "rsi_divergence")
        assert "supertrend_follow" in str(exc.value)
        with pytest.raises(KeyError):
            check_book_exit({"book_exit": True}, "no_existe")
