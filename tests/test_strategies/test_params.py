"""ParamSpec, Params y resolve_params: tipos, límites, coerción y errores en español."""
from __future__ import annotations

import pytest

from strategies.params import ParamSpec, Params, resolve_params

SPECS = (
    ParamSpec(name="period", label="Periodo", kind="int", default=14, min=2, max=200),
    ParamSpec(name="k", label="Multiplicador", kind="float", default=2.0, min=0.5, max=4.0),
    ParamSpec(name="htf", label="Filtro", kind="bool", default=True),
    ParamSpec(name="mode", label="Modo", kind="choice", default="rr", choices=("rr", "swing"),
              choice_labels=("R:R", "Swing")),
)


class TestResolve:
    def test_defaults(self):
        p = resolve_params(SPECS, None)
        assert p.to_dict() == {"period": 14, "k": 2.0, "htf": True, "mode": "rr"}
        assert isinstance(p, Params) and len(p) == 4 and set(p) == {"period", "k", "htf", "mode"}

    def test_getters_tipados(self):
        p = resolve_params(SPECS, {"period": 20, "k": 3, "htf": False, "mode": "swing"})
        assert p.get_int("period") == 20 and isinstance(p.get_int("period"), int)
        assert p.get_float("k") == 3.0 and isinstance(p["k"], float)
        assert p.get_bool("htf") is False
        assert p.get_str("mode") == "swing"

    @pytest.mark.parametrize("raw, expected", [
        ({"period": "20"}, 20), ({"period": 20.0}, 20), ({"period": " 7 "}, 7),
    ])
    def test_coercion_enteros(self, raw, expected):
        assert resolve_params(SPECS, raw).get_int("period") == expected

    @pytest.mark.parametrize("raw, expected", [
        ("true", True), ("1", True), ("sí", True), ("NO", False), (0, False), (True, True),
    ])
    def test_coercion_bool(self, raw, expected):
        assert resolve_params(SPECS, {"htf": raw}).get_bool("htf") is expected

    @pytest.mark.parametrize("raw", [
        {"period": 1}, {"period": 201}, {"period": 2.5}, {"period": "abc"}, {"period": True},
        {"k": 0.49}, {"k": "nan"}, {"k": float("inf")},
        {"htf": "quizás"}, {"htf": 2},
        {"mode": "trailing"}, {"mode": True},
    ])
    def test_invalidos(self, raw):
        with pytest.raises(ValueError):
            resolve_params(SPECS, raw)

    def test_limites_inclusivos(self):
        p = resolve_params(SPECS, {"period": 2, "k": 4.0})
        assert p.get_int("period") == 2 and p.get_float("k") == 4.0

    def test_clave_desconocida(self):
        with pytest.raises(ValueError, match="desconocidos"):
            resolve_params(SPECS, {"periodo": 10})

    def test_mensaje_fuera_de_rango(self):
        with pytest.raises(ValueError, match="fuera de rango"):
            resolve_params(SPECS, {"period": 500})


class TestParamSpec:
    def test_default_invalido(self):
        with pytest.raises(ValueError):
            ParamSpec(name="x", label="X", kind="int", default=0, min=1)

    def test_choice_sin_opciones(self):
        with pytest.raises(ValueError):
            ParamSpec(name="x", label="X", kind="choice", default="a")

    def test_etiquetas_no_cuadran(self):
        with pytest.raises(ValueError):
            ParamSpec(name="x", label="X", kind="choice", default="a", choices=("a", "b"),
                      choice_labels=("A",))

    def test_nombre_invalido(self):
        with pytest.raises(ValueError):
            ParamSpec(name="mi param", label="X", kind="bool", default=True)

    def test_min_mayor_que_max(self):
        with pytest.raises(ValueError):
            ParamSpec(name="x", label="X", kind="float", default=1.0, min=2.0, max=1.0)

    def test_to_dict(self):
        d = SPECS[3].to_dict()
        assert d["choices"] == ["rr", "swing"] and d["choice_labels"] == ["R:R", "Swing"]
        assert SPECS[0].to_dict()["choices"] is None and SPECS[0].to_dict()["min"] == 2
