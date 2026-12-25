"""Riesgo por operación: tamaño, R, comisiones en R y breakeven — valores a mano."""

import dataclasses

import pytest

from systems.risk_sizing import (
    PositionSizeResult,
    breakeven_price,
    breakeven_winrate,
    fees_in_r,
    min_rr_for_winrate,
    partial_targets,
    position_size_for_risk,
    r_multiple,
    rr_ratio,
)


class TestPositionSizeForRisk:
    def test_valores_a_mano_largo(self):
        # riesgo objetivo = 10000·1% = 100 ; riesgo por unidad = |100−98| = 2 ⇒ qty = 50
        # nocional = 50·100 = 5000 ; apalancamiento = 5000/10000 = 0.5
        res = position_size_for_risk(10_000, 0.01, 100.0, 98.0)
        assert isinstance(res, PositionSizeResult)
        assert res.qty == pytest.approx(50.0)
        assert res.notional == pytest.approx(5000.0)
        assert res.risk_amount == pytest.approx(100.0)
        assert res.leverage_used == pytest.approx(0.5)
        assert res.risk_target == pytest.approx(100.0)
        assert res.reason is None
        assert not res.capped_by_leverage

    def test_corto_simetrico(self):
        long_ = position_size_for_risk(10_000, 0.01, 100.0, 98.0)
        short = position_size_for_risk(10_000, 0.01, 100.0, 102.0)
        assert short.qty == pytest.approx(long_.qty)

    def test_redondeo_hacia_abajo_a_step(self):
        # 50 / 0.3 = 166.67 → 166 pasos → 49.8 ; riesgo real = 49.8·2 = 99.6 ≤ 100
        res = position_size_for_risk(10_000, 0.01, 100.0, 98.0, step_size=0.3)
        assert res.qty == pytest.approx(49.8)
        assert res.risk_amount == pytest.approx(99.6)
        assert res.risk_amount <= res.risk_target

    def test_step_no_pierde_un_paso_por_error_de_coma_flotante(self):
        # riesgo 0.3 por unidad de 1 ⇒ qty = 0.3 exacto; 0.3/0.1 = 2.9999999999999996 en float
        res = position_size_for_risk(30.0, 0.01, 10.0, 9.0, step_size=0.1)
        assert res.qty == pytest.approx(0.3)

    def test_tope_de_apalancamiento(self):
        # tope de nocional = 10000·0.25 = 2500 ⇒ qty ≤ 25 (en vez de 50)
        res = position_size_for_risk(10_000, 0.01, 100.0, 98.0, max_leverage=0.25)
        assert res.qty == pytest.approx(25.0)
        assert res.capped_by_leverage
        assert res.leverage_used == pytest.approx(0.25)
        assert res.risk_amount == pytest.approx(50.0)

    def test_tope_no_activo_si_no_se_alcanza(self):
        res = position_size_for_risk(10_000, 0.01, 100.0, 98.0, max_leverage=5.0)
        assert res.qty == pytest.approx(50.0)
        assert not res.capped_by_leverage

    def test_contract_size(self):
        # contrato de 0.01 unidades: riesgo por contrato = 2·0.01 = 0.02 ⇒ 100/0.02 = 5000 contratos
        # nocional = 5000·100·0.01 = 5000
        res = position_size_for_risk(10_000, 0.01, 100.0, 98.0, contract_size=0.01)
        assert res.qty == pytest.approx(5000.0)
        assert res.notional == pytest.approx(5000.0)
        assert res.risk_amount == pytest.approx(100.0)

    def test_por_debajo_del_minimo_devuelve_cero_con_motivo(self):
        res = position_size_for_risk(10_000, 0.01, 100.0, 98.0, min_qty=60.0)
        assert (res.qty, res.notional, res.risk_amount, res.leverage_used) == (0.0, 0.0, 0.0, 0.0)
        assert res.reason == "below_min_qty"
        res = position_size_for_risk(10_000, 0.01, 100.0, 98.0, min_notional=6000.0)
        assert res.qty == 0.0
        assert res.reason == "below_min_notional"

    def test_minimo_exacto_se_acepta(self):
        res = position_size_for_risk(10_000, 0.01, 100.0, 98.0, min_qty=50.0, min_notional=5000.0)
        assert res.qty == pytest.approx(50.0)

    def test_menos_de_un_paso_da_cero(self):
        # qty = 1·1%/1 = 0.01 < step 0.1 ⇒ 0
        res = position_size_for_risk(1.0, 0.01, 100.0, 99.0, step_size=0.1)
        assert res.qty == 0.0
        assert res.reason == "below_step"

    def test_resultado_inmutable(self):
        res = position_size_for_risk(10_000, 0.01, 100.0, 98.0)
        with pytest.raises(dataclasses.FrozenInstanceError):
            res.qty = 1.0  # type: ignore[misc]

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"equity": 0.0},
            {"equity": -5.0},
            {"risk_pct": 0.0},
            {"risk_pct": 1.5},
            {"entry": 0.0},
            {"stop": 100.0},  # stop == entry
            {"stop": float("nan")},
            {"entry": float("inf")},
            {"contract_size": 0.0},
            {"step_size": 0.0},
            {"max_leverage": -1.0},
            {"min_qty": -1.0},
        ],
    )
    def test_parametros_invalidos(self, kwargs):
        base = {"equity": 10_000.0, "risk_pct": 0.01, "entry": 100.0, "stop": 98.0}
        base.update(kwargs)
        with pytest.raises(ValueError):
            position_size_for_risk(**base)


class TestRMultiple:
    def test_largo_y_corto_a_mano(self):
        # largo entry 100 stop 98 (R = 2): 104 ⇒ +2R ; 98 ⇒ −1R ; 101 ⇒ +0.5R
        assert r_multiple(100.0, 98.0, 104.0, "long") == pytest.approx(2.0)
        assert r_multiple(100.0, 98.0, 98.0, "long") == pytest.approx(-1.0)
        assert r_multiple(100.0, 98.0, 101.0, "long") == pytest.approx(0.5)
        # corto entry 100 stop 102: 96 ⇒ +2R ; 103 ⇒ −1.5R
        assert r_multiple(100.0, 102.0, 96.0, "short") == pytest.approx(2.0)
        assert r_multiple(100.0, 102.0, 103.0, "short") == pytest.approx(-1.5)

    def test_alias_de_lado(self):
        assert r_multiple(100.0, 98.0, 104.0, "BUY") == pytest.approx(2.0)
        assert r_multiple(100.0, 102.0, 96.0, -1) == pytest.approx(2.0)

    def test_stop_del_lado_equivocado_o_lado_invalido(self):
        with pytest.raises(ValueError):
            r_multiple(100.0, 102.0, 104.0, "long")
        with pytest.raises(ValueError):
            r_multiple(100.0, 98.0, 96.0, "short")
        with pytest.raises(ValueError):
            r_multiple(100.0, 100.0, 96.0, "long")
        with pytest.raises(ValueError):
            r_multiple(100.0, 98.0, 96.0, "otro")
        with pytest.raises(ValueError):
            r_multiple(100.0, 98.0, 96.0, 0)


class TestRrRatio:
    def test_a_mano(self):
        assert rr_ratio(100.0, 98.0, 106.0) == pytest.approx(3.0)  # 6 / 2
        assert rr_ratio(100.0, 102.0, 94.0) == pytest.approx(3.0)  # corto
        assert rr_ratio(100.0, 98.0, 99.0) == pytest.approx(
            -0.5
        )  # objetivo del lado de la pérdida

    def test_stop_igual_a_entrada_revienta(self):
        with pytest.raises(ValueError):
            rr_ratio(100.0, 100.0, 105.0)


class TestBreakevenPrice:
    def test_valores_a_mano(self):
        # largo: P = 100·(1+0.0005)/(1−0.0005) ; corto: P = 100·(1−0.0005)/(1+0.0005)
        assert breakeven_price(100.0, "long", 5.0, 5.0) == pytest.approx(100.0 * 1.0005 / 0.9995)
        assert breakeven_price(100.0, "short", 5.0, 5.0) == pytest.approx(100.0 * 0.9995 / 1.0005)
        assert breakeven_price(100.0, "long", 5.0, 5.0) == pytest.approx(100.1, abs=1e-3)

    def test_sin_comisiones_es_la_entrada(self):
        assert breakeven_price(123.4, "long", 0.0, 0.0) == pytest.approx(123.4)
        assert breakeven_price(123.4, "short", 0.0, 0.0) == pytest.approx(123.4)

    def test_pnl_neto_cero_en_el_breakeven(self):
        entry, fe, fx = 100.0, 4.0, 6.0
        p = breakeven_price(entry, "long", fe, fx)
        assert p * (1 - fx * 1e-4) - entry * (1 + fe * 1e-4) == pytest.approx(0.0, abs=1e-9)
        q = breakeven_price(entry, "short", fe, fx)
        assert entry * (1 - fe * 1e-4) - q * (1 + fx * 1e-4) == pytest.approx(0.0, abs=1e-9)

    def test_lado_invalido(self):
        with pytest.raises(ValueError):
            breakeven_price(100.0, "x", 1.0, 1.0)


class TestFeesInR:
    def test_a_mano(self):
        # entry 100, stop 99.5 ⇒ R = 0.5 ; 10 bps ida y vuelta sobre 100 = 0.1 ⇒ 0.2 R
        assert fees_in_r(100.0, 99.5, 10.0) == pytest.approx(0.2)
        # stop 10 veces más lejos ⇒ 10 veces menos R
        assert fees_in_r(100.0, 95.0, 10.0) == pytest.approx(0.02)

    def test_invalidos(self):
        with pytest.raises(ValueError):
            fees_in_r(100.0, 100.0, 10.0)
        with pytest.raises(ValueError):
            fees_in_r(0.0, -1.0, 10.0)


class TestWinrate:
    def test_breakeven_winrate_a_mano(self):
        # E = p·rr − (1−p) − c = 0 ⇒ p = (1+c)/(1+rr)
        assert breakeven_winrate(2.0) == pytest.approx(1 / 3)
        assert breakeven_winrate(1.0) == pytest.approx(0.5)
        assert breakeven_winrate(2.0, cost_r=0.1) == pytest.approx(1.1 / 3)

    def test_min_rr_a_mano(self):
        # rr = (1+c)/p − 1
        assert min_rr_for_winrate(0.5) == pytest.approx(1.0)
        assert min_rr_for_winrate(0.4, cost_r=0.1) == pytest.approx(1.75)
        assert min_rr_for_winrate(1.0) == pytest.approx(0.0)

    def test_son_inversas(self):
        for p in (0.3, 0.45, 0.6):
            for c in (0.0, 0.15):
                assert breakeven_winrate(min_rr_for_winrate(p, c), c) == pytest.approx(p)

    def test_con_costes_hace_falta_mas_winrate_que_sin_ellos(self):
        assert breakeven_winrate(1.5, 0.2) > breakeven_winrate(1.5)

    def test_invalidos(self):
        with pytest.raises(ValueError):
            breakeven_winrate(0.0)
        with pytest.raises(ValueError):
            breakeven_winrate(1.0, cost_r=-0.1)
        with pytest.raises(ValueError):
            min_rr_for_winrate(0.0)
        with pytest.raises(ValueError):
            min_rr_for_winrate(1.2)


class TestPartialTargets:
    def test_a_mano(self):
        assert partial_targets(100.0, 98.0, "long") == pytest.approx((102.0, 104.0, 106.0))
        assert partial_targets(100.0, 102.0, "short") == pytest.approx((98.0, 96.0, 94.0))
        assert partial_targets(100.0, 98.0, "long", r_levels=(0.5,)) == pytest.approx((101.0,))
        assert isinstance(partial_targets(100.0, 98.0, "long"), tuple)

    def test_consistente_con_r_multiple(self):
        for price, r in zip(partial_targets(100.0, 98.0, "long", (1.0, 2.5)), (1.0, 2.5)):
            assert r_multiple(100.0, 98.0, price, "long") == pytest.approx(r)

    def test_stop_del_lado_equivocado(self):
        with pytest.raises(ValueError):
            partial_targets(100.0, 102.0, "long")
