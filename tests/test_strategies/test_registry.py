"""Registro por autodescubrimiento, validación de metadatos y catálogo."""
from __future__ import annotations

import json
from collections.abc import Iterator

import pandas as pd
import pytest

from strategies import (
    Analysis,
    ParamSpec,
    Params,
    Strategy,
    StrategyContext,
    catalog,
    get_strategy,
    list_strategies,
    register,
)
from strategies import base as base_mod


@pytest.fixture
def clean_registry() -> Iterator[None]:
    """Aísla el registro global: los dummies de estos tests no se filtran a otros."""
    list_strategies()  # fuerza el descubrimiento antes de copiar
    saved = dict(base_mod._REGISTRY)
    yield
    base_mod._REGISTRY.clear()
    base_mod._REGISTRY.update(saved)


def _dummy(**attrs: object) -> type[Strategy]:
    class Dummy(Strategy):
        id = "dummy_test"
        name = "Dummy"
        summary = "s"
        description = "d"
        category = "trend"
        recommended_tfs = ("5m",)
        evidence = "folclore"
        evidence_note = "n"
        param_specs = (ParamSpec(name="n", label="N", kind="int", default=3, min=1, max=9),)

        def compute(self, df: pd.DataFrame, params: Params, ctx: StrategyContext) -> Analysis:
            return Analysis()

    for k, v in attrs.items():
        setattr(Dummy, k, v)
    return Dummy


class TestDescubrimiento:
    def test_lista_ordenada_y_estable(self):
        ids = list_strategies()
        assert ids == sorted(ids) and list_strategies() == ids

    def test_get_desconocida(self):
        with pytest.raises(KeyError, match="desconocida"):
            get_strategy("no_existe")

    def test_catalogo_json(self):
        cat = catalog()
        assert [c["id"] for c in cat] == list_strategies()
        json.dumps(cat, allow_nan=False, ensure_ascii=False)
        for c in cat:
            assert all("kind" in p and "default" in p for p in c["params"])


class TestRegister:
    def test_registra_y_reemplaza_misma_clase(self, clean_registry):
        cls = _dummy()
        register(cls)
        assert "dummy_test" in list_strategies()
        register(cls)  # recarga del mismo módulo: permitido
        assert isinstance(get_strategy("dummy_test"), cls)

    def test_id_duplicado_de_otra_clase(self, clean_registry):
        register(_dummy())
        other = _dummy()
        other.__qualname__ = "OtraDummy"
        with pytest.raises(ValueError, match="duplicado"):
            register(other)

    @pytest.mark.parametrize("attrs", [
        {"id": "Con Espacios"}, {"id": ""}, {"category": "magia"}, {"evidence": "probada"},
        {"recommended_tfs": ("7h",)}, {"recommended_tfs": ("1d",)}, {"recommended_tfs": ()},
        {"session_based": 1}, {"experimental": "si"}, {"requires_aux": ["funding"]},
        {"requires_aux": ("",)},
        {"param_specs": (ParamSpec(name="a", label="A", kind="bool", default=True),
                         ParamSpec(name="a", label="A", kind="bool", default=False))},
    ])
    def test_metadatos_invalidos(self, clean_registry, attrs):
        with pytest.raises(ValueError):
            register(_dummy(**attrs))

    def test_check_params_de_los_defaults(self, clean_registry):
        def bad_check(self: Strategy, params: Params) -> None:
            raise ValueError("combinación inválida")

        with pytest.raises(ValueError, match="combinación"):
            register(_dummy(check_params=bad_check))

    def test_estrategia_nueva_sale_sin_validar(self, clean_registry):
        register(_dummy())
        meta = get_strategy("dummy_test").meta()
        assert meta["validation"] == "untested" and meta["validation_note"]
        assert meta["validation_report"] == ""

    def test_dummy_vacio_cumple_el_contrato(self, clean_registry):
        register(_dummy(min_bars=3))
        idx = pd.date_range("2026-11-02", periods=5, freq="5min", tz="UTC")
        df = pd.DataFrame({"open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0, "volume": 0.0},
                          index=idx)
        res = get_strategy("dummy_test").analyze(
            df, {"n": 4}, StrategyContext(symbol="X", tf="5m", tick_size=0.1))
        assert res.status == "ok" and res.params.get_int("n") == 4
        assert res.to_dict()["t"] == [int(t.timestamp()) for t in idx]


class TestTemporalidadesDelLaboratorio:
    def test_acepta_2h_y_4h(self, clean_registry):
        register(_dummy(recommended_tfs=("1h", "2h", "4h")))
        assert get_strategy("dummy_test").recommended_tfs == ("1h", "2h", "4h")

    def test_meta_publica_tfs_y_history_bars_hasta_4h(self, clean_registry):
        """Desde la fase 12 la web sirve 2h / 4h: ``tfs`` y ``history_bars`` llegan a 4h."""
        register(_dummy(recommended_tfs=("4h",)))
        meta = get_strategy("dummy_test").meta()
        every = ["1m", "2m", "3m", "5m", "15m", "30m", "1h", "2h", "4h"]
        assert meta["tfs"] == every
        assert list(meta["history_bars"]) == every

    def test_sesion_solo_hasta_1h(self, clean_registry):
        """La regla del barrido (sin sesión en tf >= 2h) es la de la app en vivo."""
        register(_dummy(session_based=True))
        s = get_strategy("dummy_test")
        hasta_1h = ("1m", "2m", "3m", "5m", "15m", "30m", "1h")
        assert s.supported_tfs() == hasta_1h
        assert s.supports_tf("1h") and not s.supports_tf("2h") and not s.supports_tf("4h")
        assert not s.supports_tf("7m")
        meta = s.meta()
        assert meta["tfs"] == list(hasta_1h) and list(meta["history_bars"]) == list(hasta_1h)
        assert "session_based" not in meta  # la marca sigue fuera del payload

    def test_catalogo_real(self):
        for sid in list_strategies(include_experimental=True):
            s = get_strategy(sid)
            assert s.supports_tf("1h")
            assert s.supports_tf("4h") is (not s.session_based), sid


class TestMarcas:
    def test_defaults_no_cambian_nada(self, clean_registry):
        register(_dummy())
        s = get_strategy("dummy_test")
        assert (s.session_based, s.experimental, s.requires_aux) == (False, False, ())
        meta = s.meta()
        assert not {"session_based", "experimental", "requires_aux"} & set(meta)

    def test_experimental_fuera_del_catalogo(self, clean_registry):
        register(_dummy(experimental=True, requires_aux=("funding",)))
        assert "dummy_test" not in list_strategies()
        assert "dummy_test" not in [c["id"] for c in catalog()]
        assert "dummy_test" in list_strategies(include_experimental=True)
        assert "dummy_test" in [c["id"] for c in catalog(include_experimental=True)]
        assert get_strategy("dummy_test").experimental  # get_strategy la devuelve siempre

    def test_registro_global_limpio(self):
        """Fuera del fixture no queda el dummy (no ensucia el registro)."""
        assert "dummy_test" not in list_strategies(include_experimental=True)

    def test_estrategias_de_sesion(self):
        session = {sid for sid in list_strategies(include_experimental=True)
                   if get_strategy(sid).session_based}
        assert session == {
            "cvd_divergence", "liquidity_sweep_reclaim", "opening_range_breakout",
            "pivot_bounce", "rsi_divergence", "session_levels_break", "volume_climax_reversal",
            "volume_profile_rotation", "vwap_band_reversion", "vwap_trend_pullback"}
        assert not any(get_strategy(sid).experimental for sid in list_strategies())

    @pytest.mark.parametrize("sid,version", [
        ("vwap_band_reversion", "10ef625cfd61"),
        ("opening_range_breakout", "4b41a110cdc4"),
        ("cvd_divergence", "9dce82765bd6"),
        ("supertrend_follow", "5ec901d49704"),
    ])
    def test_versiones_por_defecto_fijadas(self, sid, version):
        """Marcar ``session_based`` no cambia ``params_version`` (las cachés siguen valiendo)."""
        assert get_strategy(sid).version() == version
