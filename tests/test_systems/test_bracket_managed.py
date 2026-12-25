"""simulate_managed: trailing / breakeven sin mirar al futuro, objetivo opcional, salidas extra."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import numpy as np
import pytest

from systems.bracket import BracketResult, simulate_bracket, simulate_managed

T0 = int(datetime(2026, 9, 1, 14, 0, tzinfo=timezone.utc).timestamp())  # múltiplo de 5m
MIN = 60

Rows = list[tuple[int, float, float, float, float]]


def _frame(rows: Rows) -> tuple[Any, ...]:
    arr = np.array(rows, dtype=np.float64).reshape(-1, 5)
    return (T0 + arr[:, 0].astype(np.int64) * MIN, arr[:, 1], arr[:, 2], arr[:, 3], arr[:, 4])


def _flat(m0: int, m1: int, p: float) -> Rows:
    return [(m, p, p + 0.05, p - 0.05, p) for m in range(m0, m1)]


def _sim(rows: Rows, **kw: Any) -> BracketResult | None:
    base: dict[str, Any] = dict(
        side="long", entry_type="market", entry_ref=100.0, stop=98.0, target=None,
        signal_time=T0, expires_at=T0 + MIN, max_hold_minutes=90,
    )
    base.update(kw)
    return simulate_managed(*_frame(rows), **base)


# largo a mercado en 100, stop 98 (R = 2); trailing a 1R = 2 de precio
LONG_RATCHET: Rows = [
    (0, 100.0, 101.0, 99.5, 101.0),   # entrada; nivel 98
    (1, 101.0, 104.0, 100.5, 103.5),  # nivel 99 (101 - 2)
    (2, 103.5, 103.6, 102.5, 103.0),  # nivel 102 (104 - 2)
    (3, 103.0, 103.2, 101.5, 102.0),  # toca 102
] + _flat(4, 30, 102.0)


class TestTrailing:
    def test_largo_sube_el_stop_y_sale_por_trail(self) -> None:
        res = _sim(LONG_RATCHET, trail_r=1.0)
        assert res is not None and res.exit_reason == "trail"
        assert res.exit_price == pytest.approx(102.0)
        assert res.exit_time == T0 + 4 * MIN and res.bars_held == 4
        assert res.r_multiple == pytest.approx(1.0)
        assert res.mfe == pytest.approx(4.0)

    def test_corto_simetrico(self) -> None:
        rows: Rows = [
            (0, 100.0, 100.5, 99.0, 99.0),
            (1, 99.0, 99.5, 96.0, 96.5),   # nivel 101
            (2, 96.5, 97.4, 96.2, 97.0),   # nivel 98 (96 + 2)
            (3, 97.0, 98.5, 96.8, 98.0),   # toca 98
        ] + _flat(4, 30, 98.0)
        res = _sim(rows, side="short", stop=102.0, trail_r=1.0)
        assert res is not None and res.exit_reason == "trail"
        assert res.exit_price == pytest.approx(98.0) and res.r_multiple == pytest.approx(1.0)

    def test_nunca_afloja(self) -> None:
        # tras subir a 104 el nivel es 102 aunque el precio vuelva: un mínimo de 102,2 no sale
        rows = LONG_RATCHET[:3] + [(3, 103.0, 103.2, 102.2, 102.4)] + _flat(4, 10, 102.3) \
            + [(10, 102.3, 102.4, 101.9, 102.0)] + _flat(11, 30, 102.0)
        res = _sim(rows, trail_r=1.0)
        assert res is not None and res.exit_reason == "trail"
        assert res.exit_time == T0 + 11 * MIN and res.exit_price == pytest.approx(102.0)

    def test_hueco_a_traves_del_trail_llena_a_la_apertura(self) -> None:
        rows = LONG_RATCHET[:3] + [(3, 101.0, 101.5, 100.8, 101.2)] + _flat(4, 30, 101.2)
        res = _sim(rows, trail_r=1.0)
        assert res is not None and res.exit_reason == "trail"
        assert res.exit_price == pytest.approx(101.0)  # la apertura, peor que el nivel 102

    def test_stop_inicial_conserva_la_regla_del_bracket(self) -> None:
        rows: Rows = [(0, 100.0, 100.5, 99.5, 100.0), (1, 97.0, 97.5, 96.0, 97.0)] \
            + _flat(2, 30, 97.0)
        res = _sim(rows, trail_r=2.0)  # nivel 96,5 < 98: el stop sigue siendo el inicial
        old = simulate_bracket(*_frame(rows), side="long", entry_type="market",
                               entry_ref=100.0, stop=98.0, target=200.0, signal_time=T0,
                               expires_at=T0 + MIN, max_hold_minutes=90)
        assert res is not None and old is not None
        assert res.exit_reason == old.exit_reason == "stop"
        assert res.exit_price == old.exit_price == pytest.approx(98.0)

    def test_actualizacion_por_vela_del_tf_frente_a_1m(self) -> None:
        rows: Rows = [
            (0, 100.0, 100.5, 99.8, 100.2),
            (1, 100.2, 105.0, 100.1, 104.0),  # mejor 105 → nivel 103 al cerrar
            (2, 104.0, 104.1, 102.5, 103.0),  # 1m: toca 103; tf (5m): aún 98
            (3, 103.0, 103.5, 102.5, 103.2),
            (4, 103.2, 103.5, 102.5, 103.2),
            (5, 103.2, 103.4, 102.8, 103.0),  # nueva vela de 5m: nivel 103 → toca
        ] + _flat(6, 30, 103.0)
        one = _sim(rows, trail_r=1.0)
        tf = _sim(rows, trail_r=1.0, update_seconds=5 * MIN)
        assert one is not None and tf is not None
        assert one.exit_time == T0 + 3 * MIN and one.exit_price == pytest.approx(103.0)
        assert tf.exit_time == T0 + 6 * MIN and tf.exit_price == pytest.approx(103.0)
        assert one.exit_reason == tf.exit_reason == "trail"

    def test_umbral_de_activacion(self) -> None:
        rows: Rows = [
            (0, 100.0, 101.0, 99.5, 100.5),
            (1, 100.5, 103.0, 100.2, 102.5),  # MFE 3 (1,5R)
            (2, 102.5, 102.6, 101.5, 102.0),  # sin umbral: nivel 102 → sale
            (3, 102.0, 104.5, 102.0, 104.2),  # MFE 4,5 (2,25R)
            (4, 104.2, 104.3, 103.4, 103.5),  # con umbral 2R: nivel 103,5 → sale
        ] + _flat(5, 30, 103.5)
        free = _sim(rows, trail_r=0.5)
        gated = _sim(rows, trail_r=0.5, trail_activate_r=2.0)
        assert free is not None and gated is not None
        assert free.exit_time == T0 + 3 * MIN and free.exit_price == pytest.approx(102.0)
        assert gated.exit_time == T0 + 5 * MIN and gated.exit_price == pytest.approx(103.5)


class TestBreakeven:
    def test_stop_a_la_entrada(self) -> None:
        rows: Rows = [
            (0, 100.0, 100.5, 99.6, 100.2),
            (1, 100.2, 102.2, 100.1, 101.8),  # MFE 2,2 ≥ 1R
            (2, 101.8, 101.9, 99.9, 100.0),   # nivel 100 → sale
        ] + _flat(3, 30, 100.0)
        res = _sim(rows, breakeven_r=1.0)
        assert res is not None and res.exit_reason == "trail"
        assert res.exit_price == pytest.approx(100.0) and res.r_multiple == pytest.approx(0.0)
        plain = _sim(rows, max_hold_minutes=10)
        assert plain is not None and plain.exit_reason == "time"


class TestObjetivoYTiempo:
    ROWS: Rows = [(0, 100.0, 100.5, 99.5, 100.2), (1, 100.2, 104.0, 100.1, 103.5)] \
        + _flat(2, 100, 103.5)

    def test_sin_objetivo_sale_por_tiempo(self) -> None:
        res = _sim(self.ROWS, target=None, max_hold_minutes=10)
        assert res is not None and res.exit_reason == "time"
        assert res.exit_time == T0 + 10 * MIN and res.exit_price == pytest.approx(103.5)

    def test_con_objetivo(self) -> None:
        res = _sim(self.ROWS, target=103.0, max_hold_minutes=10)
        assert res is not None and res.exit_reason == "target"
        assert res.exit_price == pytest.approx(103.0)

    def test_minutos_fraccionarios(self) -> None:
        res = _sim(self.ROWS, max_hold_minutes=10.5)
        # el plazo (10,5 min) lo alcanza el cierre de la vela 10 (minuto 11)
        assert res is not None and res.exit_time == T0 + 11 * MIN

    def test_abierta_sin_datos(self) -> None:
        assert _sim(self.ROWS[:5], max_hold_minutes=10) is None


class TestSalidaExtra:
    ROWS: Rows = _flat(0, 60, 100.0)

    def test_sale_a_mercado_en_la_apertura(self) -> None:
        rows = _flat(0, 3, 100.0) + [(3, 100.7, 101.0, 100.5, 100.8)] + _flat(4, 60, 100.8)
        res = _sim(rows, exit_times=[T0, T0 + 3 * MIN])  # T0 == entrada: no cuenta
        assert res is not None and res.exit_reason == "opposite"
        assert res.exit_time == T0 + 3 * MIN and res.exit_price == pytest.approx(100.7)
        assert res.bars_held == 3 and res.holding_minutes == 3
        assert res.mfe == pytest.approx(0.7)

    def test_el_stop_va_antes(self) -> None:
        rows = _flat(0, 2, 100.0) + [(2, 100.0, 100.1, 97.5, 98.0)] + _flat(3, 60, 98.0)
        res = _sim(rows, exit_times=[T0 + 3 * MIN])
        assert res is not None and res.exit_reason == "stop"

    def test_despues_del_plazo_no_cuenta(self) -> None:
        res = _sim(self.ROWS, exit_times=[T0 + 30 * MIN], max_hold_minutes=10)
        assert res is not None and res.exit_reason == "time"

    def test_sin_vela_todavia(self) -> None:
        assert _sim(self.ROWS[:5], exit_times=[T0 + 8 * MIN], max_hold_minutes=30) is None

    def test_desordenadas(self) -> None:
        with pytest.raises(ValueError, match="sorted"):
            _sim(self.ROWS, exit_times=[T0 + 5 * MIN, T0 + 2 * MIN])


class TestSalidaClasica:
    """``book_times``: salida clásica de la estrategia (motivo ``"book"``)."""

    ROWS: Rows = _flat(0, 3, 100.0) + [(3, 100.7, 101.0, 100.5, 100.8)] + _flat(4, 60, 100.8)

    def test_llena_en_la_apertura_de_la_primera_vela_en_o_tras_el_momento(self) -> None:
        res = _sim(self.ROWS, book_times=[T0, T0 + 2 * MIN + 30])  # T0 == entrada: no cuenta
        assert res is not None and res.exit_reason == "book"
        assert res.exit_time == T0 + 3 * MIN and res.exit_price == pytest.approx(100.7)
        assert res.bars_held == 3 and res.holding_minutes == 3
        exact = _sim(self.ROWS, book_times=[T0 + 3 * MIN])
        assert exact == res

    def test_solo_cuenta_estrictamente_despues_de_la_entrada(self) -> None:
        res = _sim(self.ROWS, book_times=[T0 - MIN, T0], max_hold_minutes=10)
        assert res is not None and res.exit_reason == "time"

    def test_el_stop_va_antes(self) -> None:
        rows = _flat(0, 2, 100.0) + [(2, 100.0, 100.1, 97.5, 98.0)] + _flat(3, 60, 98.0)
        res = _sim(rows, book_times=[T0 + 3 * MIN])
        assert res is not None and res.exit_reason == "stop"

    def test_el_trailing_va_antes(self) -> None:
        res = _sim(LONG_RATCHET, trail_r=1.0, book_times=[T0 + 5 * MIN])
        assert res is not None and res.exit_reason == "trail"
        assert res.exit_time == T0 + 4 * MIN
        later = _sim(LONG_RATCHET, trail_r=1.0, book_times=[T0 + 2 * MIN])
        assert later is not None and later.exit_reason == "book"
        assert later.exit_time == T0 + 2 * MIN and later.exit_price == pytest.approx(103.5)

    def test_la_salida_por_tiempo_va_antes(self) -> None:
        res = _sim(self.ROWS, book_times=[T0 + 30 * MIN], max_hold_minutes=10)
        assert res is not None and res.exit_reason == "time"
        assert res.exit_time == T0 + 10 * MIN

    def test_con_salida_opuesta_gana_la_primera(self) -> None:
        a = _sim(self.ROWS, exit_times=[T0 + 5 * MIN], book_times=[T0 + 3 * MIN])
        assert a is not None and a.exit_reason == "book" and a.exit_time == T0 + 3 * MIN
        b = _sim(self.ROWS, exit_times=[T0 + 3 * MIN], book_times=[T0 + 5 * MIN])
        assert b is not None and b.exit_reason == "opposite" and b.exit_time == T0 + 3 * MIN
        # misma vela de ejecución (mismo precio): el motivo es "book"
        tie = _sim(self.ROWS, exit_times=[T0 + 2 * MIN + 10], book_times=[T0 + 2 * MIN + 50])
        assert tie is not None and tie.exit_reason == "book" and tie.exit_time == T0 + 3 * MIN
        assert tie.exit_price == pytest.approx(100.7)

    def test_sin_vela_todavia(self) -> None:
        assert _sim(self.ROWS[:5], book_times=[T0 + 8 * MIN], max_hold_minutes=30) is None

    def test_desordenadas(self) -> None:
        with pytest.raises(ValueError, match="book_times must be sorted"):
            _sim(self.ROWS, book_times=[T0 + 5 * MIN, T0 + 2 * MIN])


class TestValidacion:
    @pytest.mark.parametrize("kw", [{"trail_r": 0.0}, {"trail_r": float("nan")},
                                    {"breakeven_r": -1.0}, {"trail_activate_r": -0.1},
                                    {"update_seconds": 0}])
    def test_argumentos_invalidos(self, kw: dict[str, Any]) -> None:
        with pytest.raises(ValueError):
            _sim(_flat(0, 10, 100.0), **kw)
