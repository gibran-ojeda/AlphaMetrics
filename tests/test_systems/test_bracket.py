"""Simulación de bracket sobre velas 1m: atraviesa-no-toca, empate ⇒ stop, tiempo/sesión."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import numpy as np
import pytest

from systems.bracket import (
    BracketResult,
    BracketSignal,
    entry_fill,
    simulate_bracket,
    simulate_brackets,
)

T0 = int(datetime(2026, 9, 1, 14, 0, tzinfo=timezone.utc).timestamp())  # signal_time (epoch s)
MIN = 60


def _frame(rows: list[tuple[int, float, float, float, float]]) -> tuple[Any, ...]:
    """Arrays (open_time, open, high, low, close) desde filas (minuto, o, h, l, c)."""
    arr = np.array(rows, dtype=np.float64).reshape(-1, 5)
    return (T0 + arr[:, 0].astype(np.int64) * MIN, arr[:, 1], arr[:, 2], arr[:, 3], arr[:, 4])


def _sim(rows: list[tuple[int, float, float, float, float]], **kw: Any) -> BracketResult | None:
    base: dict[str, Any] = dict(
        side="long", entry_type="limit", entry_ref=100.0, stop=98.0, target=103.0,
        signal_time=T0, expires_at=T0 + 3 * MIN, max_hold_minutes=90,
    )
    base.update(kw)
    return simulate_bracket(*_frame(rows), **base)


class TestEntradaLimit:
    def test_tocar_no_llena(self):
        # low == entry_ref exacto: NO atraviesa; al vencer ⇒ no_fill
        rows = [(0, 100.5, 100.6, 100.0, 100.4), (1, 100.4, 100.6, 100.2, 100.5)]
        res = _sim(rows, now=T0 + 10 * MIN)
        assert res is not None and not res.filled
        assert res.exit_reason == "no_fill"

    def test_no_fill_campos(self):
        rows = [(0, 100.5, 100.6, 100.0, 100.4)]
        res = _sim(rows, now=T0 + 10 * MIN)
        assert res is not None
        assert res.entry_time is None and res.entry_price is None and res.exit_price is None
        assert res.exit_time == T0 + 3 * MIN  # expires_at
        assert res.r_multiple == 0.0 and res.bars_held == 0 and res.holding_minutes == 0
        assert res.mae == 0.0 and res.mfe == 0.0

    def test_no_fill_sin_now_si_las_velas_cubren_la_expiracion(self):
        # horizonte = close de la última vela = T0+5m ≥ expires (T0+3m) ⇒ no_fill sin `now`
        rows = [(m, 100.5, 100.8, 100.2, 100.6) for m in range(5)]
        res = _sim(rows)
        assert res is not None and res.exit_reason == "no_fill"

    def test_atravesar_llena_al_limite(self):
        rows = [(0, 100.5, 100.6, 99.9, 100.2), (1, 100.2, 103.5, 100.1, 103.2)]
        res = _sim(rows)
        assert res is not None and res.filled
        assert res.entry_price == pytest.approx(100.0)
        assert res.entry_time == T0

    def test_gap_llena_al_open(self):
        rows = [(0, 99.4, 99.8, 99.2, 99.6), (1, 99.6, 103.5, 99.5, 103.2)]
        res = _sim(rows)
        assert res is not None
        assert res.entry_price == pytest.approx(99.4)  # mejor precio del gap
        # riesgo real = |99.4 − 98| = 1.4; ganancia = 103 − 99.4 = 3.6 → R = 3.6/1.4
        assert res.exit_reason == "target"
        assert res.r_multiple == pytest.approx(3.6 / 1.4)

    def test_vela_post_expiracion_no_llena(self):
        rows = [(5, 99.0, 99.5, 98.9, 99.2)]  # abre después de expires (T0+3m)
        res = _sim(rows, now=T0 + 10 * MIN)
        assert res is not None and res.exit_reason == "no_fill"

    def test_vela_en_el_instante_de_expiracion_no_llena(self):
        # una vela que abre justo en expires_at ya no puede llenar (open_time >= expires_at)
        rows = [(3, 99.0, 99.5, 98.9, 99.2)]
        res = _sim(rows, now=T0 + 10 * MIN)
        assert res is not None and res.exit_reason == "no_fill"

    def test_dentro_de_ventana_sin_velas_reintenta(self):
        assert _sim([], now=T0 + 1 * MIN) is None  # aún puede llenar: faltan velas

    def test_dentro_de_ventana_sin_cruce_reintenta(self):
        rows = [(0, 100.5, 100.6, 100.2, 100.5)]  # horizonte T0+1m < expires T0+3m
        assert _sim(rows) is None

    def test_ignora_velas_previas_a_la_senal(self):
        # la vela del minuto −1 cruzaría 100 pero es anterior a la señal ⇒ se ignora
        rows = [(-1, 100.5, 100.6, 99.0, 100.2), (0, 100.5, 100.6, 100.2, 100.5)]
        assert _sim(rows) is None

    def test_short_cruce_hacia_arriba(self):
        # short: entry_ref 100 se atraviesa con high > 100 (open 99.5 no es gap: 99.5 < 100)
        rows = [(0, 99.5, 100.2, 99.4, 99.8)]
        res = _sim(rows, side="short", stop=102.0, target=97.0)
        assert res is None  # llenó a 100 pero el bracket sigue abierto
        rows = [(0, 99.5, 100.0, 99.4, 99.8)]  # high == entry_ref: solo toca
        res = _sim(rows, side="short", stop=102.0, target=97.0, now=T0 + 10 * MIN)
        assert res is not None and res.exit_reason == "no_fill"

    def test_short_gap_llena_al_open(self):
        # short: open 100.6 > 100 ⇒ gap a favor, llena al open
        rows = [(0, 100.6, 100.8, 100.2, 100.3), (1, 100.3, 100.4, 96.5, 96.8)]
        res = _sim(rows, side="short", stop=102.0, target=97.0)
        assert res is not None
        assert res.entry_price == pytest.approx(100.6)
        assert res.exit_reason == "target"
        # R = (100.6 − 97) / |100.6 − 102| = 3.6/1.4
        assert res.r_multiple == pytest.approx(3.6 / 1.4)


class TestEntradaMarket:
    def test_entra_al_open_siguiente(self):
        rows = [(0, 100.7, 101.0, 100.5, 100.9)]
        res = _sim(rows, entry_type="market", now=T0 + 1 * MIN)
        assert res is None  # entra pero el bracket sigue abierto
        rows.append((1, 100.9, 103.2, 100.8, 103.1))
        res = _sim(rows, entry_type="market")
        assert res is not None
        assert res.entry_price == pytest.approx(100.7)
        assert res.exit_reason == "target"
        # R = (103 − 100.7)/|100.7 − 98| = 2.3/2.7
        assert res.r_multiple == pytest.approx(2.3 / 2.7)

    def test_sin_velas_devuelve_none(self):
        assert _sim([], entry_type="market") is None

    def test_ignora_expires_at(self):
        # market no usa la ventana de fill: una vela posterior a expires_at igual entra
        rows = [(5, 100.0, 103.5, 99.5, 103.2)]
        res = _sim(rows, entry_type="market", expires_at=T0 + 1 * MIN)
        assert res is not None and res.exit_reason == "target"
        assert res.entry_time == T0 + 5 * MIN

    def test_short(self):
        # short market: entry 100 (open); stop 102 no se toca; target 97 se cruza en la vela 1
        rows = [(0, 100.0, 100.5, 99.5, 99.8), (1, 99.8, 100.1, 96.8, 97.2)]
        res = _sim(rows, side="short", entry_type="market", stop=102.0, target=97.0)
        assert res is not None and res.exit_reason == "target"
        assert res.r_multiple == pytest.approx(1.5)  # (100 − 97)/2


class TestBracket:
    def test_empate_gana_el_stop(self):
        # misma vela toca stop (low<=98) y atraviesa target (high>103)
        rows = [(0, 100.5, 100.6, 99.9, 100.2), (1, 100.0, 103.5, 97.9, 101.0)]
        res = _sim(rows)
        assert res is not None
        assert res.exit_reason == "stop"
        assert res.exit_price == pytest.approx(98.0)
        assert res.r_multiple == pytest.approx(-1.0)  # (98 − 100)/2

    def test_empate_gana_el_stop_short(self):
        # short: entra a 100 en la vela 0; la vela 1 toca el stop (high>=102) y cruza el target
        rows = [(0, 99.5, 100.2, 99.4, 99.8), (1, 99.8, 102.5, 96.5, 98.0)]
        res = _sim(rows, side="short", stop=102.0, target=97.0)
        assert res is not None
        assert res.exit_reason == "stop"
        assert res.exit_price == pytest.approx(102.0)
        assert res.r_multiple == pytest.approx(-1.0)  # (100 − 102)/2

    def test_target_exige_atravesar(self):
        # high == 103 exacto no llena el target limit; la siguiente sí
        rows = [
            (0, 100.5, 100.6, 99.9, 100.2),
            (1, 100.2, 103.0, 100.1, 102.8),
            (2, 102.8, 103.4, 102.6, 103.2),
        ]
        res = _sim(rows)
        assert res is not None
        assert res.exit_reason == "target"
        assert res.exit_time == T0 + 3 * MIN  # close de la vela 2
        assert res.bars_held == 3
        assert res.r_multiple == pytest.approx(1.5)  # (103 − 100)/2

    def test_target_short_exige_atravesar(self):
        # short: low == 97 solo toca; low < 97 en la vela 2 cruza
        rows = [
            (0, 99.5, 100.2, 99.4, 99.8),
            (1, 99.8, 100.0, 97.0, 97.5),
            (2, 97.5, 97.8, 96.9, 97.2),
        ]
        res = _sim(rows, side="short", stop=102.0, target=97.0)
        assert res is not None and res.exit_reason == "target"
        assert res.bars_held == 3
        assert res.r_multiple == pytest.approx(1.5)  # (100 − 97)/2

    def test_stop_se_dispara_al_tocar(self):
        rows = [(0, 100.5, 100.6, 99.9, 100.2), (1, 100.2, 100.4, 98.0, 98.2)]
        res = _sim(rows)
        assert res is not None and res.exit_reason == "stop"
        assert res.exit_time == T0 + 2 * MIN

    def test_stop_en_la_vela_de_entrada(self):
        # la vela de entrada también se escanea: entra a 100 y toca el stop en la misma vela
        rows = [(0, 100.5, 100.6, 97.5, 98.0)]
        res = _sim(rows)
        assert res is not None and res.exit_reason == "stop"
        assert res.bars_held == 1
        assert res.exit_time == T0 + 1 * MIN

    def test_gap_bajo_el_stop_sale_al_precio_del_stop(self):
        # Semántica original: el gap llena al open (97) pero el stop sigue saliendo al
        # precio del stop (98), no al open. R = (98 − 97)/|97 − 98| = +1.
        rows = [(0, 97.0, 97.5, 96.5, 97.2)]
        res = _sim(rows)
        assert res is not None
        assert res.entry_price == pytest.approx(97.0)
        assert res.exit_reason == "stop"
        assert res.exit_price == pytest.approx(98.0)
        assert res.r_multiple == pytest.approx(1.0)

    def test_cierre_por_tiempo_al_close(self):
        rows = [(0, 100.5, 100.9, 99.9, 100.3)]
        rows += [(m, 100.3, 100.9, 100.1, 100.5) for m in range(1, 12)]
        res = _sim(rows, max_hold_minutes=10)
        assert res is not None
        assert res.exit_reason == "time"
        assert res.exit_price == pytest.approx(100.5)
        assert res.holding_minutes == 10
        # deadline = T0+10m; la vela 9 cierra en T0+10m (primera que lo alcanza)
        assert res.bars_held == 10
        assert res.exit_time == T0 + 10 * MIN
        assert res.r_multiple == pytest.approx(0.25)  # (100.5 − 100)/2

    def test_cierre_por_tiempo_short(self):
        # short entra a 100 en la vela 0 y a los 3 min sale al close 99.0: R = (100 − 99)/2
        rows = [(0, 99.5, 100.2, 99.4, 99.8)]
        rows += [(m, 99.5, 99.9, 99.0, 99.0) for m in range(1, 6)]
        res = _sim(rows, side="short", stop=102.0, target=90.0, max_hold_minutes=3)
        assert res is not None and res.exit_reason == "time"
        assert res.bars_held == 3 and res.holding_minutes == 3
        assert res.exit_price == pytest.approx(99.0)
        assert res.r_multiple == pytest.approx(0.5)

    def test_cierre_por_sesion_antes_del_hold(self):
        rows = [(0, 100.5, 100.9, 99.9, 100.3)]
        rows += [(m, 100.3, 100.9, 100.1, 100.5) for m in range(1, 8)]
        res = _sim(rows, max_hold_minutes=90, session_deadline=T0 + 5 * MIN)
        assert res is not None
        assert res.exit_reason == "session"
        assert res.bars_held == 5
        assert res.exit_time == T0 + 5 * MIN

    def test_sesion_posterior_al_hold_gana_el_hold(self):
        rows = [(0, 100.5, 100.9, 99.9, 100.3)]
        rows += [(m, 100.3, 100.9, 100.1, 100.5) for m in range(1, 8)]
        res = _sim(rows, max_hold_minutes=4, session_deadline=T0 + 6 * MIN)
        assert res is not None and res.exit_reason == "time"
        assert res.bars_held == 4

    def test_stop_gana_al_deadline_en_la_misma_vela(self):
        # la vela 2 alcanza el deadline (T0+3m) pero también toca el stop ⇒ stop
        rows = [
            (0, 100.5, 100.9, 99.9, 100.3),
            (1, 100.3, 100.8, 100.1, 100.5),
            (2, 100.5, 100.6, 97.0, 99.0),
        ]
        res = _sim(rows, max_hold_minutes=3)
        assert res is not None and res.exit_reason == "stop"

    def test_max_hold_cero_sale_en_la_vela_de_entrada(self):
        rows = [(0, 100.5, 100.9, 99.9, 100.3), (1, 100.3, 100.8, 100.1, 100.5)]
        res = _sim(rows, max_hold_minutes=0)
        assert res is not None and res.exit_reason == "time"
        assert res.bars_held == 1
        assert res.exit_price == pytest.approx(100.3)

    def test_mae_mfe_a_mano(self):
        rows = [
            (0, 100.5, 100.6, 99.9, 100.2),  # entra a 100 (atraviesa)
            (1, 100.2, 101.0, 99.5, 100.8),  # low 99.5, high 101
            (2, 100.8, 103.5, 100.6, 103.2),  # target
        ]
        res = _sim(rows)
        assert res is not None
        assert res.mae == pytest.approx(0.5)  # 100 − 99.5
        assert res.mfe == pytest.approx(3.5)  # 103.5 − 100

    def test_mae_mfe_short(self):
        rows = [
            (0, 99.5, 100.2, 99.4, 99.8),  # entra a 100 (high>100)
            (1, 99.8, 101.0, 98.0, 98.5),  # high 101 (adverso), low 98 (favorable)
            (2, 98.5, 98.6, 96.5, 96.8),  # cruza target 97
        ]
        res = _sim(rows, side="short", stop=102.0, target=97.0)
        assert res is not None and res.exit_reason == "target"
        assert res.mae == pytest.approx(1.0)  # 101 − 100
        assert res.mfe == pytest.approx(3.5)  # 100 − 96.5

    def test_short_espejo(self):
        # short: entry_ref 100 se atraviesa con high > 100
        rows = [(0, 99.5, 100.2, 99.4, 99.8), (1, 99.8, 102.1, 99.7, 102.0)]
        res = _sim(rows, side="short", stop=102.0, target=97.0)
        assert res is not None
        assert res.entry_price == pytest.approx(100.0)
        assert res.exit_reason == "stop"  # high 102.1 toca el stop corto
        assert res.exit_price == pytest.approx(102.0)
        assert res.r_multiple == pytest.approx(-1.0)

    def test_long_target_r_multiple(self):
        rows = [(0, 100.5, 100.6, 99.9, 100.2), (1, 100.2, 103.5, 100.1, 103.2)]
        res = _sim(rows)
        assert res is not None and res.exit_reason == "target"
        assert res.exit_price == pytest.approx(103.0)
        assert res.r_multiple == pytest.approx(1.5)  # (103 − 100)/|100 − 98|
        assert res.bars_held == 2 and res.holding_minutes == 2

    def test_short_target_r_multiple(self):
        rows = [(0, 99.5, 100.2, 99.4, 99.8), (1, 99.8, 100.5, 96.9, 97.1)]
        res = _sim(rows, side="short", stop=102.0, target=97.0)
        assert res is not None and res.exit_reason == "target"
        assert res.r_multiple == pytest.approx(1.5)  # (100 − 97)/|100 − 102|

    def test_abierta_sin_velas_devuelve_none(self):
        rows = [(0, 100.5, 100.6, 99.9, 100.2), (1, 100.2, 100.9, 100.1, 100.6)]
        assert _sim(rows) is None

    def test_deadline_con_huecos_de_velas(self):
        # faltan las velas de los minutos 2..5: la primera con close >= deadline (T0+4m) es
        # la del minuto 6 (close T0+7m)
        rows = [(0, 100.5, 100.9, 99.9, 100.3), (1, 100.3, 100.8, 100.1, 100.5),
                (6, 100.4, 100.9, 100.1, 100.7)]
        res = _sim(rows, max_hold_minutes=4)
        assert res is not None and res.exit_reason == "time"
        assert res.exit_price == pytest.approx(100.7)
        assert res.exit_time == T0 + 7 * MIN
        assert res.bars_held == 3  # índices de barra 0..2 (cuenta barras presentes)


class TestCostos:
    def test_costos_planos_restan_r(self):
        # fee 5 bps + slippage 5 bps = 10 bps por pata sobre el precio de cada pata:
        # costo = 0.001·(100 + 103) = 0.203 → R = (3 − 0.203)/2 = 1.3985
        rows = [(0, 100.5, 100.6, 99.9, 100.2), (1, 100.2, 103.5, 100.1, 103.2)]
        res = _sim(rows, fee_bps=5.0, slippage_bps=5.0)
        assert res is not None
        assert res.r_multiple == pytest.approx(1.3985)

    def test_costos_cero_por_defecto(self):
        rows = [(0, 100.5, 100.6, 99.9, 100.2), (1, 100.2, 103.5, 100.1, 103.2)]
        res = _sim(rows)
        assert res is not None and res.r_multiple == pytest.approx(1.5)

    def test_costos_empeoran_un_stop(self):
        # stop long: R bruto −1; costo = 0.0005·(100 + 98) = 0.099 → R = (−2 − 0.099)/2
        rows = [(0, 100.5, 100.6, 99.9, 100.2), (1, 100.2, 100.4, 98.0, 98.2)]
        res = _sim(rows, fee_bps=5.0)
        assert res is not None
        assert res.r_multiple == pytest.approx(-2.099 / 2.0)

    def test_no_fill_no_paga_costos(self):
        rows = [(0, 100.5, 100.6, 100.0, 100.4)]
        res = _sim(rows, now=T0 + 10 * MIN, fee_bps=10.0)
        assert res is not None and res.r_multiple == 0.0

    def test_stop_igual_a_entry_r_es_nan(self):
        # riesgo 0 (stop == entry de mercado) ⇒ R indefinido
        rows = [(0, 100.0, 100.5, 99.5, 100.2)]
        res = _sim(rows, entry_type="market", stop=100.0, target=103.0)
        assert res is not None and res.exit_reason == "stop"
        assert np.isnan(res.r_multiple)


class TestTiempos:
    def test_datetime64_de_distintas_resoluciones(self):
        base = np.datetime64("2026-09-01T14:00:00", "s")
        t_s = base + np.arange(2) * np.timedelta64(60, "s")
        o = np.array([100.5, 100.2])
        h = np.array([100.6, 103.5])
        lo = np.array([99.9, 100.1])
        c = np.array([100.2, 103.2])
        for unit in ("s", "ms", "ns"):
            res = simulate_bracket(
                t_s.astype(f"datetime64[{unit}]"), o, h, lo, c,
                side="long", entry_type="limit", entry_ref=100.0, stop=98.0, target=103.0,
                signal_time=np.datetime64("2026-09-01T14:00", "m"),
                expires_at=base + np.timedelta64(3, "m"), max_hold_minutes=90,
            )
            assert res is not None and res.exit_reason == "target"
            assert res.entry_time == T0
            assert res.exit_time == T0 + 2 * MIN

    def test_senal_y_expiracion_datetime(self):
        ot, o, h, lo, c = _frame([(0, 100.5, 100.6, 99.9, 100.2), (1, 100.2, 103.5, 100.1, 103.2)])
        res = simulate_bracket(
            ot, o, h, lo, c, side="long", entry_type="limit", entry_ref=100.0, stop=98.0,
            target=103.0, signal_time=datetime(2026, 9, 1, 14, 0, tzinfo=timezone.utc),
            expires_at=datetime(2026, 9, 1, 14, 3), max_hold_minutes=90,  # naive = UTC
        )
        assert res is not None and res.exit_reason == "target"

    def test_listas_python_como_entrada(self):
        res = simulate_bracket(
            [T0, T0 + MIN], [100.5, 100.2], [100.6, 103.5], [99.9, 100.1], [100.2, 103.2],
            side="long", entry_type="limit", entry_ref=100.0, stop=98.0, target=103.0,
            signal_time=T0, expires_at=T0 + 3 * MIN, max_hold_minutes=90,
        )
        assert res is not None and res.exit_reason == "target"


class TestValidacion:
    def test_arrays_de_distinto_largo(self):
        with pytest.raises(ValueError):
            simulate_bracket(
                [T0, T0 + MIN], [100.0], [100.0, 101.0], [99.0, 99.0], [100.0, 100.0],
                side="long", entry_type="market", entry_ref=100.0, stop=98.0, target=103.0,
                signal_time=T0, expires_at=T0 + MIN, max_hold_minutes=10,
            )

    def test_side_invalido(self):
        with pytest.raises(ValueError):
            _sim([(0, 100.0, 101.0, 99.0, 100.0)], side="flat")

    def test_entry_type_invalido(self):
        with pytest.raises(ValueError):
            _sim([(0, 100.0, 101.0, 99.0, 100.0)], entry_type="stop_limit")

    def test_bar_seconds_invalido(self):
        with pytest.raises(ValueError):
            _sim([(0, 100.0, 101.0, 99.0, 100.0)], bar_seconds=0)
        with pytest.raises(ValueError):
            simulate_brackets([], [T0], [1.0], [1.0], [1.0], [1.0], bar_seconds=-60)

    def test_resultado_inmutable(self):
        res = _sim([(0, 100.5, 100.6, 100.0, 100.4)], now=T0 + 10 * MIN)
        assert res is not None
        with pytest.raises(AttributeError):
            res.r_multiple = 1.0  # type: ignore[misc]


class TestEntradaStop:
    """Orden stop de ruptura: se dispara al TOCAR el nivel; un gap llena al open (peor)."""

    BASE: dict[str, Any] = dict(entry_type="stop", entry_ref=101.0, stop=99.0, target=105.0)

    def test_tocar_dispara_al_nivel(self):
        # vela 0 sin tocar (high 100.8); vela 1 high == 101 exacto ⇒ dispara a 101
        rows = [(0, 100.0, 100.8, 99.8, 100.5), (1, 100.5, 101.0, 100.4, 100.9)]
        res = _sim(rows, **self.BASE, now=T0 + 2 * MIN)
        assert res is None  # dispara pero la posición sigue abierta
        rows.append((2, 100.9, 105.5, 100.8, 105.2))
        res = _sim(rows, **self.BASE)
        assert res is not None and res.filled
        assert res.entry_time == T0 + MIN and res.entry_price == pytest.approx(101.0)
        # target 105 atravesado en la vela 2: R = (105 − 101) / (101 − 99) = 2
        assert res.exit_reason == "target" and res.r_multiple == pytest.approx(2.0)

    def test_gap_llena_al_open_peor(self):
        rows = [(0, 101.6, 102.0, 101.5, 101.8), (1, 101.8, 105.5, 101.7, 105.2)]
        res = _sim(rows, **self.BASE)
        assert res is not None and res.entry_price == pytest.approx(101.6)
        # riesgo real = 101.6 − 99 = 2.6; ganancia = 105 − 101.6 = 3.4
        assert res.r_multiple == pytest.approx(3.4 / 2.6)

    def test_sin_tocar_antes_de_expirar_no_fill(self):
        rows = [(m, 100.0, 100.9, 99.8, 100.5) for m in range(5)]
        res = _sim(rows, **self.BASE)
        assert res is not None and res.exit_reason == "no_fill" and not res.filled

    def test_pendiente_sin_velas_suficientes(self):
        rows = [(0, 100.0, 100.9, 99.8, 100.5)]
        assert _sim(rows, **self.BASE, now=T0 + MIN) is None

    def test_short_espejo(self):
        rows = [(0, 100.0, 100.2, 99.0, 99.2), (1, 99.2, 99.3, 94.5, 94.8)]
        res = _sim(
            rows, side="short", entry_type="stop", entry_ref=99.0, stop=101.0, target=95.0,
        )
        assert res is not None and res.entry_price == pytest.approx(99.0)
        assert res.exit_reason == "target" and res.r_multiple == pytest.approx(2.0)

    def test_misma_vela_dispara_y_toca_stop_gana_stop(self):
        rows = [(0, 100.0, 101.5, 98.5, 99.0)]
        res = _sim(rows, **self.BASE)
        assert res is not None and res.exit_reason == "stop"
        assert res.r_multiple == pytest.approx(-1.0)


class TestBarSeconds:
    def test_velas_de_5m_salida_por_tiempo(self):
        # velas de 5 min; max_hold 10 min ⇒ la 2.ª vela (cierre T0+10m) es la de salida
        rows = [(0, 100.0, 100.5, 99.5, 100.2), (5, 100.2, 100.6, 99.6, 100.4),
                (10, 100.4, 100.7, 99.7, 100.6)]
        res = _sim(rows, entry_type="market", max_hold_minutes=10, bar_seconds=300)
        assert res is not None and res.exit_reason == "time"
        assert res.exit_time == T0 + 10 * MIN and res.exit_price == pytest.approx(100.4)
        assert res.bars_held == 2 and res.holding_minutes == 10

    def test_por_defecto_60s_sin_cambios(self):
        rows = [(0, 100.0, 100.5, 99.5, 100.2), (1, 100.2, 100.6, 99.6, 100.4)]
        a = _sim(rows, entry_type="market", max_hold_minutes=2)
        b = _sim(rows, entry_type="market", max_hold_minutes=2, bar_seconds=60)
        assert a == b and a is not None and a.exit_time == T0 + 2 * MIN


class TestSimulateBrackets:
    ROWS = [
        (0, 100.5, 100.6, 99.9, 100.2),
        (1, 100.2, 101.0, 99.5, 100.8),
        (2, 100.8, 103.5, 100.6, 103.2),
    ]

    def _signals(self) -> list[BracketSignal]:
        return [
            # (a) long limit desde T0: entra a 100, target en la vela 2 → R 1.5
            BracketSignal("long", "limit", 100.0, 98.0, 103.0, T0, T0 + 3 * MIN, 90),
            # (b) long market desde T0+1m: entra a 100.2; target en la vela 2 → R = 2.8/2.2
            BracketSignal("long", "market", 0.0, 98.0, 103.0, T0 + MIN, T0 + 5 * MIN, 90),
            # (c) short limit: cruza en la vela 0 (gap, open 100.5) y queda abierto → None
            BracketSignal("short", "limit", 100.0, 105.0, 90.0, T0, T0 + 3 * MIN, 90),
            # (d) long limit lejos (90): nunca cruza; vence en T0+2m → no_fill
            BracketSignal("long", "limit", 90.0, 88.0, 95.0, T0, T0 + 2 * MIN, 90),
            # (e) señal posterior a la última vela: market sin velas → None
            BracketSignal("long", "market", 0.0, 98.0, 103.0, T0 + 60 * MIN, T0 + 65 * MIN, 90),
        ]

    def test_valores_a_mano(self):
        res = simulate_brackets(self._signals(), *_frame(self.ROWS), now=T0 + 10 * MIN)
        assert len(res) == 5
        a, b, c, d, e = res
        assert a is not None and a.exit_reason == "target"
        assert a.r_multiple == pytest.approx(1.5)
        assert b is not None and b.entry_price == pytest.approx(100.2)
        assert b.r_multiple == pytest.approx(2.8 / 2.2)
        assert c is None
        assert d is not None and d.exit_reason == "no_fill" and not d.filled
        assert e is None

    def test_equivale_a_simulate_bracket_senal_a_senal(self):
        frame = _frame(self.ROWS)
        signals = self._signals()
        batch = simulate_brackets(signals, *frame, now=T0 + 10 * MIN, fee_bps=2.0)
        for sig, got in zip(signals, batch, strict=True):
            single = simulate_bracket(
                *frame, side=sig.side, entry_type=sig.entry_type, entry_ref=sig.entry_ref,
                stop=sig.stop, target=sig.target, signal_time=sig.signal_time,
                expires_at=sig.expires_at, max_hold_minutes=sig.max_hold_minutes,
                session_deadline=sig.session_deadline, now=T0 + 10 * MIN, fee_bps=2.0,
            )
            assert got == single

    def test_orden_de_entrada_se_conserva(self):
        signals = self._signals()
        forward = simulate_brackets(signals, *_frame(self.ROWS), now=T0 + 10 * MIN)
        backward = simulate_brackets(signals[::-1], *_frame(self.ROWS), now=T0 + 10 * MIN)
        assert backward[::-1] == forward

    def test_sin_senales(self):
        assert simulate_brackets([], *_frame(self.ROWS)) == []

    def test_muchas_senales_sobre_un_frame_largo(self):
        # 600 velas de subida 0.1/min: cada señal market en el minuto k entra al open
        # 100 + 0.1k y llega al target (entry + 3) cuando high > target: high = open + 0.05
        # no basta en la misma vela; el cruce ocurre 30 velas después (open sube 0.1/vela).
        n = 600
        mins = np.arange(n)
        opens = 100.0 + 0.1 * mins
        highs = opens + 0.05
        lows = opens - 0.05
        closes = opens + 0.02
        ot = T0 + mins.astype(np.int64) * MIN
        sigs = [
            BracketSignal(
                "long", "market", 0.0, 100.0 + 0.1 * k - 5.0, 100.0 + 0.1 * k + 3.0,
                T0 + k * MIN, T0 + (k + 5) * MIN, 120,
            )
            for k in range(0, 200, 10)
        ]
        res = simulate_brackets(sigs, ot, opens, highs, lows, closes)
        assert len(res) == 20
        for k, r in zip(range(0, 200, 10), res, strict=True):
            assert r is not None and r.exit_reason == "target"
            # target = open_k + 3.0; high_j = open_k + 0.1(j−k) + 0.05 > open_k + 3 ⇒ j−k ≥ 30
            assert r.entry_time == T0 + k * MIN
            assert r.bars_held == 31  # velas k..k+30 inclusive
            assert r.exit_price == pytest.approx(100.0 + 0.1 * k + 3.0)
            assert r.r_multiple == pytest.approx(3.0 / 5.0)  # (3)/|entry−stop| = 3/5


class TestPenetracion:
    """Modelo de llenado conservador: la límite y el objetivo exigen pasar el nivel en ``p``."""

    ROWS_EXISTENTES: list[list[tuple[int, float, float, float, float]]] = [
        [(0, 100.5, 100.6, 100.0, 100.4), (1, 100.4, 100.6, 100.2, 100.5)],
        [(0, 100.5, 100.6, 99.9, 100.2), (1, 100.2, 103.5, 100.1, 103.2)],
        [(0, 99.4, 99.8, 99.2, 99.6), (1, 99.6, 103.5, 99.5, 103.2)],
        [(0, 100.5, 100.6, 99.9, 100.2), (1, 100.2, 103.0, 100.1, 102.8),
         (2, 102.8, 103.4, 102.6, 103.2)],
        [(0, 100.5, 100.6, 99.9, 100.2), (1, 100.0, 103.5, 97.9, 101.0)],
        [(0, 97.0, 97.5, 96.5, 97.2)],
    ]

    @pytest.mark.parametrize("rows", ROWS_EXISTENTES)
    @pytest.mark.parametrize("kw", [{}, {"side": "short", "stop": 102.0, "target": 97.0},
                                    {"entry_type": "market"}, {"entry_type": "stop",
                                     "entry_ref": 101.0, "stop": 99.0, "target": 105.0}])
    def test_cero_es_la_regla_de_siempre(self, rows, kw):
        a = _sim(rows, now=T0 + 10 * MIN, **kw)
        b = _sim(rows, now=T0 + 10 * MIN, limit_penetration=0.0, target_penetration=0.0, **kw)
        c = _sim(rows, now=T0 + 10 * MIN, limit_penetration=0, **kw)
        assert a == b == c

    def test_cruce_menor_que_la_penetracion_no_llena(self):
        # low 99.995: cruza 100 por 0,5 pb; con p = 0,01 (1 pb) hace falta low <= 99.99
        rows = [(0, 100.5, 100.6, 99.995, 100.2), (1, 100.2, 103.5, 100.1, 103.2)]
        assert _sim(rows).filled  # type: ignore[union-attr]
        res = _sim(rows, limit_penetration=0.01, now=T0 + 10 * MIN)
        assert res is not None and res.exit_reason == "no_fill"

    def test_borde_inclusivo_con_penetracion(self):
        # p = 0.5 (exacto en binario): low == 99.5 = entry − p llena; 99.5 + ε no
        rows = [(0, 100.5, 100.6, 99.5, 100.2), (1, 100.2, 103.6, 100.1, 103.2)]
        res = _sim(rows, limit_penetration=0.5)
        assert res is not None and res.filled and res.entry_price == pytest.approx(100.0)
        rows[0] = (0, 100.5, 100.6, 99.51, 100.2)
        res = _sim(rows, limit_penetration=0.5, now=T0 + 10 * MIN)
        assert res is not None and res.exit_reason == "no_fill"

    def test_cruce_con_holgura_llena_al_nivel(self):
        rows = [(0, 100.5, 100.6, 99.7, 100.2), (1, 100.2, 103.5, 100.1, 103.2)]
        res = _sim(rows, limit_penetration=0.01)
        assert res is not None and res.entry_price == pytest.approx(100.0)
        assert res.exit_reason == "target" and res.r_multiple == pytest.approx(1.5)

    def test_gap_que_no_cumple_la_penetracion_llena_al_nivel(self):
        # abre a 99.995 (bajo 100 pero no 1 pb) y el low 99.98 sí la cumple: precio = nivel
        rows = [(0, 99.995, 100.0, 99.98, 99.99), (1, 99.99, 103.5, 99.9, 103.2)]
        res = _sim(rows, limit_penetration=0.01)
        assert res is not None and res.entry_price == pytest.approx(100.0)
        # sin penetración ese mismo open es un gap a favor
        res0 = _sim(rows)
        assert res0 is not None and res0.entry_price == pytest.approx(99.995)

    def test_gap_que_cumple_la_penetracion_llena_al_open(self):
        rows = [(0, 99.4, 99.8, 99.2, 99.6), (1, 99.6, 103.5, 99.5, 103.2)]
        res = _sim(rows, limit_penetration=0.01)
        assert res is not None and res.entry_price == pytest.approx(99.4)

    def test_short_espejo(self):
        rows = [(0, 99.5, 100.005, 99.4, 99.8)]  # high cruza 100 por 0,5 pb
        res = _sim(rows, side="short", stop=102.0, target=97.0, limit_penetration=0.01,
                   now=T0 + 10 * MIN)
        assert res is not None and res.exit_reason == "no_fill"
        rows = [(0, 99.5, 100.5, 99.4, 99.8), (1, 99.8, 100.0, 96.5, 96.8)]
        res = _sim(rows, side="short", stop=102.0, target=97.0, limit_penetration=0.5)
        assert res is not None and res.entry_price == pytest.approx(100.0)
        assert res.exit_reason == "target"

    def test_target_cruzado_por_menos_que_la_penetracion(self):
        # target 103: high 103.005 lo cruza por 0,5 pb → sin penetración sale por objetivo;
        # con p = 0.01 no: la posición sigue hasta la salida por tiempo
        rows = [(0, 100.5, 100.6, 99.9, 100.2), (1, 100.2, 103.005, 100.1, 102.0)]
        rows += [(m, 102.0, 102.5, 101.5, 102.0) for m in range(2, 12)]
        a = _sim(rows, max_hold_minutes=10)
        assert a is not None and a.exit_reason == "target"
        b = _sim(rows, max_hold_minutes=10, target_penetration=0.01)
        assert b is not None and b.exit_reason == "time" and b.exit_price == pytest.approx(102.0)
        # target_penetration por defecto = limit_penetration (aquí el low 99.9 cumple 0.01)
        c = _sim(rows, max_hold_minutes=10, limit_penetration=0.01)
        assert c == b

    def test_target_short_con_penetracion(self):
        rows = [(0, 99.5, 100.2, 99.4, 99.8), (1, 99.8, 100.0, 96.995, 97.5),
                (2, 97.5, 97.8, 96.98, 97.2)]
        res = _sim(rows, side="short", stop=102.0, target=97.0, target_penetration=0.01)
        assert res is not None and res.exit_reason == "target"
        assert res.bars_held == 3  # la vela 1 solo cruza 0,5 pb; la 2 cruza 2 pb

    def test_el_stop_no_cambia(self):
        rows = [(0, 100.5, 100.6, 99.0, 100.2), (1, 100.2, 100.4, 98.0, 98.2)]
        res = _sim(rows, limit_penetration=0.5, target_penetration=0.5)
        assert res is not None and res.exit_reason == "stop"
        assert res.exit_price == pytest.approx(98.0)

    def test_orden_stop_y_mercado_lo_ignoran(self):
        rows = [(0, 100.0, 100.8, 99.8, 100.5), (1, 100.5, 101.0, 100.4, 100.9),
                (2, 100.9, 105.5, 100.8, 105.2)]
        # la penetración de ENTRADA solo afecta a las límite (el objetivo se aísla con 0)
        kw: dict[str, Any] = dict(entry_type="stop", entry_ref=101.0, stop=99.0, target=105.0,
                                  target_penetration=0.0)
        assert _sim(rows, **kw) == _sim(rows, **kw, limit_penetration=0.5)
        rows = [(0, 100.7, 101.0, 100.5, 100.9), (1, 100.9, 103.2, 100.8, 103.1)]
        assert _sim(rows, entry_type="market") == _sim(
            rows, entry_type="market", limit_penetration=0.5, target_penetration=0.0)

    def test_entry_fill_publico(self):
        ot, o, h, lo, _ = _frame([(0, 100.5, 100.6, 99.995, 100.2), (1, 100.2, 100.6, 99.9, 100.3)])
        kw: dict[str, Any] = dict(side="long", entry_type="limit", entry_ref=100.0,
                                  signal_time=T0, expires_at=T0 + 3 * MIN)
        assert entry_fill(ot, o, h, lo, **kw) == (T0, 100.0)
        assert entry_fill(ot, o, h, lo, **kw, limit_penetration=0.01) == (T0 + MIN, 100.0)
        assert entry_fill(ot, o, h, lo, **kw, limit_penetration=0.2) is None

    def test_lote_igual_a_senal_a_senal(self):
        frame = _frame(TestSimulateBrackets.ROWS)
        signals = TestSimulateBrackets()._signals()
        batch = simulate_brackets(signals, *frame, now=T0 + 10 * MIN, limit_penetration=0.2)
        for sig, got in zip(signals, batch, strict=True):
            single = simulate_bracket(
                *frame, side=sig.side, entry_type=sig.entry_type, entry_ref=sig.entry_ref,
                stop=sig.stop, target=sig.target, signal_time=sig.signal_time,
                expires_at=sig.expires_at, max_hold_minutes=sig.max_hold_minutes,
                now=T0 + 10 * MIN, limit_penetration=0.2,
            )
            assert got == single

    @pytest.mark.parametrize("bad", [-0.01, float("nan"), float("inf")])
    def test_penetracion_invalida(self, bad):
        rows = [(0, 100.5, 100.6, 99.9, 100.2)]
        with pytest.raises(ValueError):
            _sim(rows, limit_penetration=bad)
        with pytest.raises(ValueError):
            _sim(rows, target_penetration=bad)
