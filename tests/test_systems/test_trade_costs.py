"""Modelo de costes maker/taker y economía del plan en R."""
from __future__ import annotations

import pytest

from systems.trade_costs import CostModel, realized_r, trade_economics

COSTS = CostModel(fee_bps_taker=5.0, fee_bps_maker=2.0, slippage_bps=1.0)


class TestCostModel:
    def test_patas(self):
        assert COSTS.entry_bps("market") == pytest.approx(6.0)
        assert COSTS.entry_bps("stop") == pytest.approx(6.0)
        assert COSTS.entry_bps("limit") == pytest.approx(2.0)
        assert COSTS.exit_bps("target") == pytest.approx(2.0)
        assert COSTS.exit_bps("stop") == pytest.approx(6.0)
        assert COSTS.exit_bps("time") == pytest.approx(6.0)

    def test_invalidos(self):
        with pytest.raises(ValueError):
            CostModel(fee_bps_taker=-1.0)
        with pytest.raises(ValueError):
            CostModel(slippage_bps=float("nan"))
        with pytest.raises(ValueError):
            COSTS.entry_bps("iceberg")  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            COSTS.exit_bps("manual")  # type: ignore[arg-type]

    def test_maker_negativo_permitido(self):
        assert CostModel(fee_bps_maker=-0.5).entry_bps("limit") == pytest.approx(-0.5)


class TestTradeEconomics:
    def test_valores_a_mano_largo_mercado(self):
        # entry 100, stop 99 (riesgo 1 = 1 %), target 102 (rr 2)
        # pérdida: 6 pb·100 + 6 pb·99 = 0.06 + 0.0594 = 0.1194 → cost_r 0.1194
        # ganancia: 6 pb·100 + 2 pb·102 = 0.06 + 0.0204 = 0.0804 → win_r_net 1.9196
        e = trade_economics("long", 100.0, 99.0, 102.0, "market", COSTS)
        assert e.risk == pytest.approx(1.0) and e.risk_pct == pytest.approx(1.0)
        assert e.rr == pytest.approx(2.0)
        assert e.cost_r == pytest.approx(0.1194)
        assert e.cost_win_r == pytest.approx(0.0804)
        assert e.win_r_net == pytest.approx(1.9196)
        assert e.loss_r_net == pytest.approx(-1.1194)
        assert e.rr_net == pytest.approx(1.9196 / 1.1194)
        assert e.breakeven_winrate == pytest.approx(1.1194 / (1.9196 + 1.1194))

    def test_coincide_con_tabla_de_la_investigacion(self):
        # stop 0,10 %, coste 0,10 % ida y vuelta (taker+taker, sin slippage, maker=taker)
        costs = CostModel(fee_bps_taker=5.0, fee_bps_maker=5.0, slippage_bps=0.0)
        e = trade_economics("long", 1000.0, 999.0, 1002.0, "market", costs)
        # c = (5 pb·1000 + 5 pb·999) / 1 = 0.5 + 0.4995 ≈ 1R (fila "0,10 %" de §3.3)
        assert e.cost_r == pytest.approx(0.9995)
        # p* = (1 + c)/(rr + 1) ≈ 2/3 con c ≈ 1 y rr = 2
        assert e.breakeven_winrate == pytest.approx(2 / 3, abs=2e-3)

    def test_corto_espejo(self):
        e = trade_economics("short", 100.0, 101.0, 98.0, "limit", COSTS)
        # pérdida: 2 pb·100 + 6 pb·101 = 0.02 + 0.0606
        assert e.cost_r == pytest.approx(0.0806)
        assert e.rr == pytest.approx(2.0)

    def test_objetivo_que_no_cubre_costes(self):
        e = trade_economics("long", 100.0, 99.99, 100.001, "market", COSTS)
        assert e.win_r_net < 0 and e.breakeven_winrate == 1.0

    @pytest.mark.parametrize("args", [
        ("long", 100.0, 101.0, 102.0),   # stop del lado equivocado
        ("short", 100.0, 99.0, 98.0),
        ("long", 100.0, 99.0, 99.5),     # target bajo la entrada
        ("long", -1.0, -2.0, 1.0),       # precios no positivos
        ("flat", 100.0, 99.0, 102.0),
    ])
    def test_niveles_incoherentes(self, args):
        with pytest.raises(ValueError):
            trade_economics(*args, "market", COSTS)


class TestRealizedR:
    def test_stop_mercado(self):
        # entra 100, sale en stop 99: bruto −1; costes 6 pb·100 + 6 pb·99 = 0.1194
        g, n = realized_r("long", 100.0, 99.0, 99.0, "market", "stop", COSTS)
        assert g == pytest.approx(-1.0) and n == pytest.approx(-1.1194)

    def test_target_limit_corto(self):
        # corto limit a 100, stop 101, sale en target 98 (maker): 2 pb·100 + 2 pb·98
        g, n = realized_r("short", 100.0, 98.0, 101.0, "limit", "target", COSTS)
        assert g == pytest.approx(2.0) and n == pytest.approx(2.0 - 0.0396)

    def test_riesgo_cero_nan(self):
        g, n = realized_r("long", 100.0, 101.0, 100.0, "market", "time", COSTS)
        assert g != g and n != n

    def test_lado_invalido(self):
        with pytest.raises(ValueError):
            realized_r("both", 100.0, 101.0, 99.0, "market", "time", COSTS)  # type: ignore[arg-type]
