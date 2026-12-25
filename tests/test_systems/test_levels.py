"""Niveles comunes — redondeo, validaciones y simetría long/short."""
from __future__ import annotations

import pytest

from systems.levels import (
    Levels,
    cap_stop,
    clamp01,
    make_levels,
    round_to_tick,
    target_from_rr,
)


class TestRoundToTick:
    def test_al_mas_cercano(self):
        assert round_to_tick(100.037, 0.01) == pytest.approx(100.04)
        assert round_to_tick(100.032, 0.01) == pytest.approx(100.03)

    def test_tick_medio(self):
        assert round_to_tick(101.3, 0.5) == pytest.approx(101.5)

    def test_tick_cero_pasa_igual(self):
        assert round_to_tick(100.037, 0.0) == pytest.approx(100.037)

    def test_tick_negativo_pasa_igual(self):
        assert round_to_tick(100.037, -0.01) == pytest.approx(100.037)

    def test_resultado_sin_ruido_de_flotante(self):
        # 0.1 + 0.2 = 0.30000000000000004; 30 ticks de 0.01 → 0.3 exacto tras redondear a 12 dec.
        assert round_to_tick(0.1 + 0.2, 0.01) == 0.3


class TestClamp01:
    def test_recorta_a_los_extremos(self):
        assert clamp01(-0.5) == 0.0
        assert clamp01(0.4) == pytest.approx(0.4)
        assert clamp01(7.0) == 1.0

    def test_bordes_se_conservan(self):
        assert clamp01(0.0) == 0.0
        assert clamp01(1.0) == 1.0


class TestCapStop:
    def test_long_acota_stop_lejano(self):
        # estructural 95 a 5 de distancia; máximo 2 → 98
        assert cap_stop(100.0, 95.0, "long", 2.0) == pytest.approx(98.0)

    def test_long_respeta_stop_cercano(self):
        assert cap_stop(100.0, 99.0, "long", 2.0) == pytest.approx(99.0)

    def test_short_simetrico(self):
        assert cap_stop(100.0, 105.0, "short", 2.0) == pytest.approx(102.0)
        assert cap_stop(100.0, 101.0, "short", 2.0) == pytest.approx(101.0)

    def test_distancia_exacta_no_cambia(self):
        # estructural justo a max_dist: ni se acerca ni se aleja
        assert cap_stop(100.0, 98.0, "long", 2.0) == pytest.approx(98.0)
        assert cap_stop(100.0, 102.0, "short", 2.0) == pytest.approx(102.0)


class TestTargetFromRr:
    def test_long_y_short(self):
        # entry ± rr·risk = 100 ± 1.5·2
        assert target_from_rr(100.0, 2.0, 1.5, "long") == pytest.approx(103.0)
        assert target_from_rr(100.0, 2.0, 1.5, "short") == pytest.approx(97.0)

    def test_rr_cero_devuelve_entry(self):
        assert target_from_rr(100.0, 2.0, 0.0, "long") == pytest.approx(100.0)


class TestMakeLevels:
    def test_long_valido(self):
        lv = make_levels("long", 100.0, 99.0, 102.0, tick_size=0.01, min_stop_bps=15.0)
        assert isinstance(lv, Levels)
        assert lv.stop == pytest.approx(99.0)
        assert lv.target == pytest.approx(102.0)
        assert lv.risk_dist == pytest.approx(1.0)

    def test_short_espejo(self):
        lv = make_levels("short", 100.0, 101.0, 98.0, tick_size=0.01, min_stop_bps=15.0)
        assert lv is not None
        assert lv.stop == pytest.approx(101.0)
        assert lv.target == pytest.approx(98.0)
        assert lv.risk_dist == pytest.approx(1.0)

    def test_redondea_stop_y_target_al_tick(self):
        # stop 98.996→99.00, target 102.004→102.00 (tick 0.01); risk = |100−99| = 1
        lv = make_levels("long", 100.0, 98.996, 102.004, tick_size=0.01, min_stop_bps=15.0)
        assert lv is not None
        assert lv.stop == pytest.approx(99.0)
        assert lv.target == pytest.approx(102.0)
        assert lv.risk_dist == pytest.approx(1.0)

    def test_stop_muy_cercano_rechaza(self):
        # 0.1/100 = 10 bps < min 15 bps → None
        assert make_levels("long", 100.0, 99.9, 102.0, tick_size=0.01, min_stop_bps=15.0) is None

    def test_stop_en_el_minimo_exacto_acepta(self):
        # 15 bps de 100 = 0.15 → stop 99.85 está justo en el mínimo (no es "menor")
        lv = make_levels("long", 100.0, 99.85, 102.0, tick_size=0.01, min_stop_bps=15.0)
        assert lv is not None
        assert lv.risk_dist == pytest.approx(0.15)

    def test_lados_incoherentes_rechazan(self):
        assert make_levels("long", 100.0, 101.0, 102.0, tick_size=0.01, min_stop_bps=15.0) is None
        assert make_levels("long", 100.0, 99.0, 99.5, tick_size=0.01, min_stop_bps=15.0) is None
        assert make_levels("short", 100.0, 99.0, 98.0, tick_size=0.01, min_stop_bps=15.0) is None
        assert make_levels("short", 100.0, 101.0, 100.5, tick_size=0.01, min_stop_bps=15.0) is None

    def test_stop_igual_a_entry_tras_redondeo(self):
        # stop 99.999 con tick 0.01 → 100.00 == entry → None
        assert make_levels("long", 100.0, 99.999, 102.0, tick_size=0.01, min_stop_bps=1.0) is None

    def test_stop_igual_a_entry_rechaza_aun_con_min_bps_cero(self):
        assert make_levels("short", 100.0, 100.0, 98.0, tick_size=0.01, min_stop_bps=0.0) is None

    def test_entry_no_positivo_rechaza(self):
        assert make_levels("long", 0.0, -1.0, 1.0, tick_size=0.01, min_stop_bps=0.0) is None

    def test_side_invalido_rechaza(self):
        assert (
            make_levels("flat", 100.0, 99.0, 102.0, tick_size=0.01, min_stop_bps=0.0)  # type: ignore[arg-type]
            is None
        )

    def test_levels_es_inmutable(self):
        lv = make_levels("long", 100.0, 99.0, 102.0, tick_size=0.01, min_stop_bps=15.0)
        assert lv is not None
        with pytest.raises(AttributeError):
            lv.stop = 90.0  # type: ignore[misc]
