"""params_version / Strategy.version: id corto, determinista y canónico de la configuración."""
from __future__ import annotations

import hashlib
import re

import numpy as np
import pytest

from strategies import (
    ParamSpec,
    canonical_params,
    get_strategy,
    list_strategies,
    params_version,
)
from strategies.base import Strategy, register
from strategies.params import Params, resolve_params

HEX12 = re.compile(r"^[0-9a-f]{12}$")
STRAT = get_strategy("rsi_divergence")


def _float_spec(s: Strategy) -> ParamSpec:
    return next(p for p in s.param_specs if p.kind == "float")


def _int_spec(s: Strategy) -> ParamSpec:
    return next(p for p in s.param_specs if p.kind == "int")


class TestParamsVersion:
    def test_formato_y_estabilidad(self):
        v = params_version("x", {"a": 1.5, "b": "rr", "c": True}, 1)
        assert HEX12.match(v)
        assert v == params_version("x", {"a": 1.5, "b": "rr", "c": True}, 1)

    def test_valor_fijo_entre_procesos(self):
        # sha256 del JSON canónico (claves ordenadas, números como float): no depende de
        # hash() ni de la semilla del proceso; si este valor cambia, cambian todas las versiones
        canon = '{"code_rev":1,"params":{"a":1.5,"b":"rr","c":true,"d":20.0},"strategy":"demo"}'
        expected = hashlib.sha256(canon.encode()).hexdigest()[:12]
        v = params_version("demo", {"d": 20, "c": True, "b": "rr", "a": 1.5}, 1)
        assert v == expected == "042f63ba25d4"

    def test_insensible_al_orden(self):
        a = params_version("x", {"a": 1.0, "b": 2.0, "c": "z"}, 1)
        b = params_version("x", {"c": "z", "b": 2.0, "a": 1.0}, 1)
        assert a == b

    def test_entero_y_float_iguales(self):
        assert params_version("x", {"a": 2}, 1) == params_version("x", {"a": 2.0}, 1)
        assert params_version("x", {"a": np.float64(2.0)}, 1) == params_version("x", {"a": 2}, 1)
        assert params_version("x", {"a": np.int64(2)}, 1) == params_version("x", {"a": 2.0}, 1)
        assert params_version("x", {"a": -0.0}, 1) == params_version("x", {"a": 0}, 1)

    def test_bool_no_es_numero(self):
        assert params_version("x", {"a": True}, 1) != params_version("x", {"a": 1}, 1)
        assert params_version("x", {"a": np.bool_(True)}, 1) == params_version("x", {"a": True}, 1)

    def test_cambia_con_valor_clave_estrategia_y_code_rev(self):
        base = params_version("x", {"a": 1.0}, 1)
        assert params_version("x", {"a": 1.5}, 1) != base
        assert params_version("x", {"b": 1.0}, 1) != base
        assert params_version("y", {"a": 1.0}, 1) != base
        assert params_version("x", {"a": 1.0}, 2) != base

    def test_canonical_params(self):
        assert canonical_params({"a": 2, "b": "s", "c": False}) == {"a": 2.0, "b": "s", "c": False}
        assert isinstance(canonical_params({"a": 2})["a"], float)

    @pytest.mark.parametrize("bad", [float("nan"), float("inf")])
    def test_no_finitos(self, bad: float):
        with pytest.raises(ValueError):
            params_version("x", {"a": bad}, 1)

    def test_tipo_no_versionable(self):
        with pytest.raises(TypeError):
            params_version("x", {"a": [1, 2]}, 1)

    @pytest.mark.parametrize("rev", [0, -1, True, 1.0])
    def test_code_rev_no_valido(self, rev: object):
        with pytest.raises(ValueError):
            params_version("x", {}, rev)  # type: ignore[arg-type]


class TestStrategyVersion:
    def test_none_igual_a_defaults(self):
        defaults = STRAT.resolve(None).to_dict()
        assert STRAT.version(None) == STRAT.version() == STRAT.version({})
        assert STRAT.version(None) == STRAT.version(defaults)

    def test_igual_a_params_version_de_los_efectivos(self):
        p = STRAT.resolve(None)
        assert STRAT.version(None) == params_version(STRAT.id, p, STRAT.code_rev)
        assert STRAT.code_rev == 1

    def test_override_igual_al_default_no_cambia(self):
        spec = _float_spec(STRAT)
        assert STRAT.version({spec.name: spec.default}) == STRAT.version(None)

    def test_float_como_entero_o_texto(self):
        # `rr` es un ParamSpec float: 3, 3.0 y "3" resuelven al mismo valor efectivo
        assert STRAT.version({"rr": 3}) == STRAT.version({"rr": 3.0}) == STRAT.version({"rr": "3"})
        assert STRAT.version({"rr": 3}) != STRAT.version(None)

    def test_cambia_al_cambiar_un_valor(self):
        spec = _int_spec(STRAT)
        other = int(spec.default) + 1
        if spec.max is not None and other > spec.max:
            other = int(spec.default) - 1
        assert STRAT.version({spec.name: other}) != STRAT.version(None)

    def test_cambia_con_code_rev(self):
        class Rev2(type(STRAT)):  # type: ignore[misc]
            code_rev = 2

        assert Rev2().version(None) != STRAT.version(None)
        assert Rev2().version(None) == params_version(STRAT.id, STRAT.resolve(None), 2)

    def test_params_no_validos(self):
        with pytest.raises(ValueError):
            STRAT.version({"no_existe": 1})

    def test_todas_las_estrategias_tienen_version_distinta(self):
        versions = {sid: get_strategy(sid).version() for sid in list_strategies()}
        assert all(HEX12.match(v) for v in versions.values())
        assert len(set(versions.values())) == len(versions)

    def test_params_ya_resueltos(self):
        p: Params = resolve_params(STRAT.param_specs, None)
        assert STRAT.version(p) == STRAT.version(None)

    def test_register_rechaza_code_rev_no_valido(self):
        class Mala(type(STRAT)):  # type: ignore[misc]
            id = "version_mala_tmp"
            code_rev = 0

        with pytest.raises(ValueError, match="code_rev"):
            register(Mala)
