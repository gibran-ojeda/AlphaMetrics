"""Vocabulario de timeframes: nombres, minutos, barras por día, anualización."""

import pytest

from intraday import (
    EXTENDED_TF_MINUTES,
    TF_MINUTES,
    bars_per_day,
    minutes_to_tf,
    periods_per_year,
    tf_to_minutes,
)


class TestTimeframes:
    def test_tabla_estandar(self):
        assert TF_MINUTES == {"1m": 1, "2m": 2, "3m": 3, "5m": 5, "15m": 15, "30m": 30, "1h": 60}

    def test_tabla_extendida(self):
        """2h / 4h solo en la tabla extendida (la que espeja ``core.enums.Timeframe`` desde la
        fase 12); ``TF_MINUTES`` sigue llegando a 1h."""
        assert EXTENDED_TF_MINUTES == {**TF_MINUTES, "2h": 120, "4h": 240}
        for tf, minutes in EXTENDED_TF_MINUTES.items():
            assert tf_to_minutes(tf) == minutes
            assert minutes_to_tf(minutes) == tf
        assert bars_per_day("4h") == 6

    def test_ida_y_vuelta(self):
        for tf, minutes in TF_MINUTES.items():
            assert tf_to_minutes(tf) == minutes
            assert minutes_to_tf(minutes) == tf

    def test_formatos_no_estandar(self):
        assert tf_to_minutes("4h") == 240
        assert tf_to_minutes("1d") == 1440
        assert minutes_to_tf(240) == "4h"
        assert minutes_to_tf(1440) == "1d"
        assert minutes_to_tf(7) == "7m"

    def test_barras_por_dia(self):
        # 1440 min/día: 1m→1440, 5m→288, 1h→24
        assert bars_per_day("1m") == pytest.approx(1440.0)
        assert bars_per_day("5m") == pytest.approx(288.0)
        assert bars_per_day("1h") == pytest.approx(24.0)
        assert bars_per_day(15) == pytest.approx(96.0)

    def test_periodos_por_anio_24_7(self):
        # 365 · 1440 / minutos: 1h → 8760, 5m → 105120
        assert periods_per_year("1h") == pytest.approx(8760.0)
        assert periods_per_year("5m") == pytest.approx(105_120.0)

    def test_parametros_invalidos(self):
        with pytest.raises(ValueError):
            tf_to_minutes("abc")
        with pytest.raises(ValueError):
            tf_to_minutes("0m")
        with pytest.raises(ValueError):
            minutes_to_tf(0)
        with pytest.raises(ValueError):
            bars_per_day(0)
