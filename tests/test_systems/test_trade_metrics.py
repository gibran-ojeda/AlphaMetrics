"""Métricas de trades — 10 trades fijos con valores calculados a mano."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from systems.trade_metrics import (
    DrawdownMC,
    Metrics,
    TradeR,
    compute_metrics,
    max_losing_streak,
    monte_carlo_drawdown,
    wilson_lower_bound,
)

T0 = datetime(2026, 9, 1, 12, 0, tzinfo=timezone.utc)

RS = [2.0, 1.0, -1.0, -1.0, 0.5, -0.5, 3.0, -1.0, 1.0, -1.0]


def _trades(rs: list[float] = RS) -> list[TradeR]:
    out = []
    for i, r in enumerate(rs):
        net = r * 100.0
        out.append(
            TradeR(
                r=r, pnl_net=net, pnl_gross=net + 10.0, costs=10.0,
                holding_minutes=30, exit_time=T0 + timedelta(minutes=i),
                mae_r=0.4, mfe_r=1.2,
            )
        )
    return out


class TestWilson:
    def test_valor_a_mano(self):
        # p=0.5, n=10, z=1.96 → 0.23660 (fórmula de Wilson evaluada a mano)
        assert wilson_lower_bound(5, 10) == pytest.approx(0.23660, abs=1e-4)

    def test_sin_muestras_es_cero(self):
        assert wilson_lower_bound(0, 0) == 0.0

    def test_penaliza_n_chico(self):
        # mismo hit rate, menos muestras ⇒ cota menor
        assert wilson_lower_bound(5, 10) < wilson_lower_bound(50, 100)

    def test_un_acierto_de_uno(self):
        # p=1, n=1: denom = 1+3.8416 = 4.8416; centro = 1+1.9208 = 2.9208;
        # margen = 1.96·√(3.8416/4) = 1.9208 → (2.9208−1.9208)/4.8416 = 0.20655
        assert wilson_lower_bound(1, 1) == pytest.approx(0.20655, abs=1e-4)

    def test_n_efectivo_fraccional(self):
        # 0.75 aciertos de 1.5 muestras = p 0.5 pero con n efectivo menor ⇒ cota < n=10
        assert 0.0 <= wilson_lower_bound(0.75, 1.5) < wilson_lower_bound(5, 10)

    def test_cero_aciertos_acotado_en_cero(self):
        assert wilson_lower_bound(0, 10) == pytest.approx(0.0, abs=1e-12)


class TestComputeMetrics:
    def test_diez_trades_a_mano(self):
        m = compute_metrics(_trades(), window_days=30)
        assert m.n == 10
        assert m.win_rate == pytest.approx(0.5)
        assert m.wilson_lb == pytest.approx(0.23660, abs=1e-4)
        # E[r] = 0.5·avg(2,1,0.5,3,1) − 0.5·avg(1,1,0.5,1,1) = 0.75 − 0.45
        assert m.expectancy_r == pytest.approx(0.3)
        # PF = Σpnl⁺/Σ|pnl⁻| = 750/450
        assert m.profit_factor == pytest.approx(750.0 / 450.0)
        # curva acumulada de r: [2,3,2,1,1.5,1,4,3,4,3] → DD máx = 3−1
        assert m.max_dd_r == pytest.approx(2.0)
        assert m.avg_hold_min == pytest.approx(30.0)
        # std muestral: Σdev² = 18.6, var = 18.6/9 → 1.43759
        assert m.sharpe_trade == pytest.approx(0.3 / 1.437591 * (10 / 30) ** 0.5, rel=1e-4)
        assert m.t_stat == pytest.approx(0.3 / (1.437591 / 10 ** 0.5), rel=1e-4)
        # cost_share = 100 / Σ|gross| = 100/1200
        assert m.cost_share == pytest.approx(100.0 / 1200.0)
        assert m.mae_r == pytest.approx(0.4)
        assert m.mfe_r == pytest.approx(1.2)
        assert m.slippage_bps is None  # ninguno real
        # perdedores consecutivos: (−1, −1) y (−1, −1)… la racha más larga es 2
        assert m.max_losing_streak == 2

    def test_vacio(self):
        m = compute_metrics([], window_days=30)
        assert m.n == 0 and m.win_rate is None and m.expectancy_r is None
        assert m.wilson_lb is None and m.max_dd_r is None
        assert m.max_losing_streak is None

    def test_todo_ganadores_pf_none(self):
        m = compute_metrics(_trades([1.0, 2.0]), window_days=30)
        assert m.win_rate == pytest.approx(1.0)
        assert m.profit_factor is None  # sin pérdidas: PF indefinido

    def test_todo_perdedores(self):
        # win_rate 0, E[r] = −avg(1, 2) = −1.5; PF = 0/300 = 0
        m = compute_metrics(_trades([-1.0, -2.0]), window_days=30)
        assert m.win_rate == pytest.approx(0.0)
        assert m.expectancy_r == pytest.approx(-1.5)
        assert m.profit_factor == pytest.approx(0.0)
        # curva [−1, −3], pico 0 → DD máx 3
        assert m.max_dd_r == pytest.approx(3.0)

    def test_pesos_de_fuente(self):
        # +1R con peso 1.0 y −1R con peso 0.5 ⇒ win_rate = 1/1.5,
        # E[r] = 2/3·1 − 1/3·1 = 1/3
        a = TradeR(r=1.0, pnl_net=100, pnl_gross=110, costs=10, holding_minutes=10,
                   exit_time=T0, weight=1.0)
        b = TradeR(r=-1.0, pnl_net=-100, pnl_gross=-90, costs=10, holding_minutes=10,
                   exit_time=T0 + timedelta(minutes=1), weight=0.5)
        m = compute_metrics([a, b], window_days=30)
        assert m.win_rate == pytest.approx(2.0 / 3.0)
        assert m.expectancy_r == pytest.approx(1.0 / 3.0)

    def test_slippage_solo_reales(self):
        a = TradeR(r=1.0, pnl_net=100, pnl_gross=110, costs=10, holding_minutes=10,
                   exit_time=T0, slippage_bps=4.0)
        b = TradeR(r=-1.0, pnl_net=-100, pnl_gross=-90, costs=10, holding_minutes=10,
                   exit_time=T0 + timedelta(minutes=1))
        m = compute_metrics([a, b], window_days=30)
        assert m.slippage_bps == pytest.approx(4.0)

    def test_un_solo_trade_sin_dispersion(self):
        # n=1: std muestral no definida ⇒ Sharpe y t-stat None; Wilson(1/1)=0.20655
        m = compute_metrics(_trades([1.0]), window_days=30)
        assert m.n == 1
        assert m.win_rate == pytest.approx(1.0)
        assert m.expectancy_r == pytest.approx(1.0)
        assert m.sharpe_trade is None and m.t_stat is None
        assert m.wilson_lb == pytest.approx(0.20655, abs=1e-4)

    def test_ventana_cero_sin_sharpe(self):
        # sin ventana no hay trades/día ⇒ Sharpe None; el t-stat no depende de la ventana
        m = compute_metrics(_trades(), window_days=0)
        assert m.sharpe_trade is None
        assert m.t_stat is not None

    def test_drawdown_usa_orden_cronologico(self):
        # r por exit_time: 1.º +2 (t=1), 2.º −1 (t=2), 3.º −1 (t=3) → curva 2,1,0 → DD 2.
        # La lista llega desordenada; en orden de entrada daría DD 1.
        rs = [-1.0, 2.0, -1.0]
        minutes = [2, 1, 3]
        trades = [
            TradeR(r=r, pnl_net=r * 100.0, pnl_gross=r * 100.0, costs=0.0, holding_minutes=5,
                   exit_time=T0 + timedelta(minutes=mn))
            for r, mn in zip(rs, minutes, strict=True)
        ]
        assert compute_metrics(trades, window_days=1).max_dd_r == pytest.approx(2.0)

    def test_exit_time_numerico_epoch(self):
        # mismo caso con epoch-segundos (int/float) en vez de datetime
        rs = [-1.0, 2.0, -1.0]
        secs = [200.0, 100.0, 300.0]
        trades = [
            TradeR(r=r, pnl_net=r * 100.0, pnl_gross=r * 100.0, costs=0.0, holding_minutes=5,
                   exit_time=s)
            for r, s in zip(rs, secs, strict=True)
        ]
        assert compute_metrics(trades, window_days=1).max_dd_r == pytest.approx(2.0)

    def test_exit_time_datetime_naive_se_toma_utc(self):
        naive = datetime(2026, 9, 1, 12, 0)
        trades = [
            TradeR(r=1.0, pnl_net=100.0, pnl_gross=100.0, costs=0.0, holding_minutes=5,
                   exit_time=naive),
            TradeR(r=-1.0, pnl_net=-100.0, pnl_gross=-100.0, costs=0.0, holding_minutes=5,
                   exit_time=naive + timedelta(minutes=1)),
        ]
        # curva 1, 0 → DD 1
        assert compute_metrics(trades, window_days=1).max_dd_r == pytest.approx(1.0)

    def test_cost_share_con_pnl_bruto_cero_es_none(self):
        t = TradeR(r=0.0, pnl_net=-10.0, pnl_gross=0.0, costs=10.0, holding_minutes=5,
                   exit_time=T0)
        assert compute_metrics([t], window_days=1).cost_share is None


class TestMetrics:
    def test_as_dict_tiene_todas_las_claves(self):
        m = compute_metrics(_trades(), window_days=30)
        d = m.as_dict()
        assert set(d) == {
            "n", "win_rate", "wilson_lb", "expectancy_r", "profit_factor", "sharpe_trade",
            "max_dd_r", "avg_hold_min", "mae_r", "mfe_r", "slippage_bps", "cost_share",
            "t_stat", "max_losing_streak",
        }
        assert d["n"] == 10
        assert d["win_rate"] == pytest.approx(0.5)

    def test_as_dict_vacio(self):
        d = compute_metrics([], window_days=30).as_dict()
        assert d["n"] == 0
        assert all(v is None for k, v in d.items() if k != "n")

    def test_es_inmutable(self):
        m = compute_metrics([], window_days=30)
        assert isinstance(m, Metrics)
        with pytest.raises(AttributeError):
            m.n = 5  # type: ignore[misc]


def _seq(rs: list[float], secs: list[float] | None = None) -> list[TradeR]:
    """Trades de 1 unidad de riesgo con exit_time numérico (por defecto 0, 1, 2...)."""
    times = secs if secs is not None else [float(i) for i in range(len(rs))]
    return [TradeR(r=r, pnl_net=r, pnl_gross=r, costs=0.0, holding_minutes=5, exit_time=t)
            for r, t in zip(rs, times, strict=True)]


class TestMaxLosingStreak:
    def test_vacio_es_cero(self):
        assert max_losing_streak([]) == 0

    def test_sin_perdedores(self):
        assert max_losing_streak(_seq([1.0, 0.5, 2.0])) == 0

    def test_racha_mas_larga(self):
        assert max_losing_streak(_seq([1.0, -1.0, -1.0, 2.0, -1.0, -0.5, -1.0, 1.0])) == 3

    def test_cero_cuenta_como_perdedor(self):
        # mismo criterio que win_rate: pnl_net <= 0 es pérdida
        assert max_losing_streak(_seq([-1.0, 0.0, -1.0, 1.0])) == 3

    def test_usa_orden_cronologico(self):
        # por exit_time: −1, −1, +2 → racha 2; en orden de llegada (−1, +2, −1) sería 1
        assert max_losing_streak(_seq([-1.0, 2.0, -1.0], [1.0, 3.0, 2.0])) == 2

    def test_metrics_lo_incluye(self):
        m = compute_metrics(_seq([-1.0, -1.0, 1.0, -1.0]), window_days=1)
        assert m.max_losing_streak == 2
        assert m.as_dict()["max_losing_streak"] == 2


def _ref_paths(rs: np.ndarray) -> tuple[float, int]:
    """Drawdown máximo (pico inicial 0) y racha perdedora de una secuencia, en bucle simple."""
    cum = peak = dd = 0.0
    run = best = 0
    for r in rs:
        cum += r
        peak = max(peak, cum)
        dd = max(dd, peak - cum)
        run = run + 1 if r <= 0 else 0
        best = max(best, run)
    return dd, best


class TestMonteCarloDrawdown:
    def test_determinista_con_semilla(self):
        trades = _seq(RS)
        a = monte_carlo_drawdown(trades, n=500, seed=3)
        b = monte_carlo_drawdown(trades, n=500, seed=3)
        assert a == b
        assert isinstance(a, DrawdownMC) and a.n_trades == 10 and a.n_sims == 500

    def test_semilla_distinta_cambia_la_muestra(self):
        trades = _seq(RS)
        a = monte_carlo_drawdown(trades, n=200, seed=1)
        b = monte_carlo_drawdown(trades, n=200, seed=2)
        assert a.as_dict() != b.as_dict()

    def test_orden_de_entrada_no_importa(self):
        trades = _seq(RS)
        shuffled = [trades[i] for i in (3, 0, 9, 1, 8, 2, 7, 4, 6, 5)]
        assert monte_carlo_drawdown(trades, n=300) == monte_carlo_drawdown(shuffled, n=300)

    def test_vacio(self):
        mc = monte_carlo_drawdown([], n=100)
        assert mc.n_trades == 0
        assert all(v is None for k, v in mc.as_dict().items() if k.startswith(("dd_", "streak_")))

    def test_percentiles_ordenados(self):
        for method in ("bootstrap", "permutation"):
            mc = monte_carlo_drawdown(_seq(RS), n=1000, seed=0, method=method)  # type: ignore[arg-type]
            assert mc.dd_p50 is not None and mc.dd_p95 is not None and mc.dd_p99 is not None
            assert 0.0 <= mc.dd_p50 <= mc.dd_p95 <= mc.dd_p99
            assert mc.streak_p50 is not None and mc.streak_p95 is not None
            assert mc.streak_p99 is not None
            assert 0 <= mc.streak_p50 <= mc.streak_p95 <= mc.streak_p99

    def test_permutacion_acotada_por_el_peor_orden(self):
        # 5 pérdidas de −1: ninguna permutación supera DD 5 ni racha 5
        mc = monte_carlo_drawdown(_seq(RS), n=2000, seed=0, method="permutation")
        assert mc.dd_p99 is not None and mc.dd_p99 <= 5.0 + 1e-9
        assert mc.streak_p99 is not None and mc.streak_p99 <= 5

    def test_todo_ganadores_sin_drawdown(self):
        mc = monte_carlo_drawdown(_seq([1.0, 2.0, 0.5]), n=200)
        assert mc.dd_p99 == 0.0 and mc.streak_p99 == 0

    def test_todo_perdedores_permutacion_es_exacta(self):
        # cualquier orden de [−1, −2, −1] da DD 4 y racha 3
        mc = monte_carlo_drawdown(_seq([-1.0, -2.0, -1.0]), n=50, method="permutation")
        assert mc.dd_p50 == pytest.approx(4.0) and mc.dd_p99 == pytest.approx(4.0)
        assert mc.streak_p50 == 3 and mc.streak_p99 == 3

    def test_coincide_con_un_calculo_de_referencia(self):
        # mismos índices que genera la función (mismo rng, un solo bloque) → mismos percentiles
        trades = _seq(RS)
        rs = np.array(RS)
        rng = np.random.default_rng(5)
        idx = rng.integers(0, len(rs), size=(400, len(rs)))
        ref = [_ref_paths(rs[row]) for row in idx]
        dd = np.percentile([d for d, _ in ref], [50, 95, 99])
        st = np.percentile([s for _, s in ref], [50, 95, 99], method="higher")
        mc = monte_carlo_drawdown(trades, n=400, seed=5)
        assert (mc.dd_p50, mc.dd_p95, mc.dd_p99) == pytest.approx(tuple(dd))
        assert (mc.streak_p50, mc.streak_p95, mc.streak_p99) == tuple(int(x) for x in st)

    def test_bloques_grandes(self):
        # muchos trades: varias pasadas por bloques, sigue siendo determinista
        rs = [1.5 if i % 3 == 0 else -1.0 for i in range(3000)]
        a = monte_carlo_drawdown(_seq(rs), n=1500, seed=9)
        assert a == monte_carlo_drawdown(_seq(rs), n=1500, seed=9)
        assert a.dd_p50 is not None and a.dd_p50 > 0

    @pytest.mark.parametrize("kw", [{"n": 0}, {"method": "otro"}])
    def test_argumentos_invalidos(self, kw):
        with pytest.raises(ValueError):
            monte_carlo_drawdown(_seq(RS), **kw)

    def test_r_no_finito(self):
        with pytest.raises(ValueError):
            monte_carlo_drawdown(_seq([1.0, float("nan")]), n=10)
