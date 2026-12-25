"""Anclas de día/semana/mes, anclas arbitrarias, contador y fin de semana."""

import numpy as np
import pandas as pd
import pytest

from sessions import (
    anchor_from_times,
    bars_since_anchor,
    day_anchor,
    is_weekend,
    month_anchor,
    week_anchor,
)


def _idx(start: str, end: str, freq: str = "5min") -> pd.DatetimeIndex:
    return pd.date_range(start, end, freq=freq, tz="UTC", inclusive="left")


def _ts(s: str) -> pd.Timestamp:
    return pd.Timestamp(s, tz="UTC")


def _true_times(s: pd.Series) -> list[pd.Timestamp]:
    return list(s.index[s.to_numpy()])


class TestDayAnchor:
    def test_utc_primera_barra_de_cada_dia(self):
        idx = _idx("2024-01-01 22:00", "2024-01-03 02:00", "1h")
        a = day_anchor(idx)
        assert a.dtype == bool
        assert a.index.equals(idx)
        # la primera barra del índice cuenta como ancla (su día empieza antes)
        assert _true_times(a) == [
            _ts("2024-01-01 22:00"),
            _ts("2024-01-02 00:00"),
            _ts("2024-01-03 00:00"),
        ]

    def test_si_falta_la_barra_exacta_el_ancla_es_la_primera_presente(self):
        idx = _idx("2024-01-01 22:00", "2024-01-03 02:00", "1min")
        idx = idx.delete(idx.get_loc(_ts("2024-01-02 00:00")))  # falta 00:00
        a = day_anchor(idx)
        assert _true_times(a)[1] == _ts("2024-01-02 00:01")

    def test_zona_con_dst_new_york(self):
        # 10-mar-2024: cambio a EDT a las 02:00 local. Medianoche local del 10 = 05:00 UTC
        # (UTC-5) y la del 11 = 04:00 UTC (UTC-4): el día del cambio dura 23 h.
        idx = _idx("2024-03-10 00:00", "2024-03-12 00:00", "5min")
        a = day_anchor(idx, tz="America/New_York")
        assert _true_times(a) == [
            _ts("2024-03-10 00:00"),
            _ts("2024-03-10 05:00"),
            _ts("2024-03-11 04:00"),
        ]

    def test_offset_hours_dia_de_trading_a_las_17_ny(self):
        idx = _idx("2024-03-11 12:00", "2024-03-13 12:00", "1h")
        a = day_anchor(idx, tz="America/New_York", offset_hours=17)
        # 17:00 EDT = 21:00 UTC
        assert _true_times(a) == [
            _ts("2024-03-11 12:00"),
            _ts("2024-03-11 21:00"),
            _ts("2024-03-12 21:00"),
        ]

    def test_indice_naive_equivale_a_utc(self):
        idx = _idx("2024-01-01 22:00", "2024-01-03 02:00", "1h")
        naive = idx.tz_localize(None)
        assert day_anchor(naive).to_numpy().tolist() == day_anchor(idx).to_numpy().tolist()
        assert day_anchor(naive).index.equals(naive)

    def test_indice_en_otra_zona_se_normaliza(self):
        idx = _idx("2024-01-01 22:00", "2024-01-03 02:00", "1h")
        ny = idx.tz_convert("America/New_York")
        assert day_anchor(ny).to_numpy().tolist() == day_anchor(idx).to_numpy().tolist()

    def test_sin_lookahead(self):
        idx = _idx("2024-03-09 00:00", "2024-03-13 00:00", "15min")
        full = day_anchor(idx, tz="America/New_York")
        part = day_anchor(idx[:200], tz="America/New_York")
        assert full.iloc[:200].tolist() == part.tolist()

    def test_vacio_desordenado_y_tipo(self):
        assert len(day_anchor(pd.DatetimeIndex([], tz="UTC"))) == 0
        idx = _idx("2024-01-01", "2024-01-02", "1h")[::-1]
        with pytest.raises(ValueError, match="sorted"):
            day_anchor(idx)
        with pytest.raises(TypeError):
            day_anchor(pd.RangeIndex(3))


class TestWeekAnchor:
    def test_lunes_por_defecto(self):
        # 3-mar-2024 es domingo; los lunes son 4, 11 y 18
        idx = _idx("2024-03-03 00:00", "2024-03-19 00:00", "1h")
        a = week_anchor(idx)
        assert _true_times(a) == [
            _ts("2024-03-03 00:00"),
            _ts("2024-03-04 00:00"),
            _ts("2024-03-11 00:00"),
            _ts("2024-03-18 00:00"),
        ]

    def test_semana_que_empieza_en_domingo(self):
        idx = _idx("2024-03-03 00:00", "2024-03-19 00:00", "1h")
        a = week_anchor(idx, week_start=6)
        assert _true_times(a) == [
            _ts("2024-03-03 00:00"),
            _ts("2024-03-10 00:00"),
            _ts("2024-03-17 00:00"),
        ]

    def test_primera_barra_presente_si_falta_la_del_lunes(self):
        idx = _idx("2024-03-03 12:00", "2024-03-06 00:00", "1h")
        idx = idx.delete(idx.get_loc(_ts("2024-03-04 00:00")))
        assert _true_times(week_anchor(idx))[1] == _ts("2024-03-04 01:00")

    def test_week_start_invalido(self):
        with pytest.raises(ValueError):
            week_anchor(_idx("2024-03-03", "2024-03-04", "1h"), week_start=7)


class TestMonthAnchor:
    def test_bisiesto_utc(self):
        idx = _idx("2024-02-28 00:00", "2024-03-02 00:00", "6h")
        assert _true_times(month_anchor(idx)) == [_ts("2024-02-28 00:00"), _ts("2024-03-01 00:00")]

    def test_zona_ny(self):
        # medianoche local del 1-mar-2024 = 05:00 UTC
        idx = _idx("2024-02-29 20:00", "2024-03-01 12:00", "1h")
        a = month_anchor(idx, tz="America/New_York")
        assert _true_times(a) == [_ts("2024-02-29 20:00"), _ts("2024-03-01 05:00")]

    def test_cambio_de_anio(self):
        idx = _idx("2023-12-31 22:00", "2024-01-01 03:00", "1h")
        assert _true_times(month_anchor(idx)) == [_ts("2023-12-31 22:00"), _ts("2024-01-01 00:00")]


class TestAnchorFromTimes:
    def test_ancla_en_la_primera_barra_a_partir_del_instante(self):
        idx = _idx("2024-01-01 00:00", "2024-01-01 01:00", "5min")
        a = anchor_from_times(
            idx, ["2024-01-01 00:12", pd.Timestamp("2024-01-01 00:30", tz="UTC")]
        )
        assert _true_times(a) == [_ts("2024-01-01 00:15"), _ts("2024-01-01 00:30")]

    def test_instantes_fuera_del_rango_se_ignoran(self):
        idx = _idx("2024-01-01 00:00", "2024-01-01 01:00", "5min")
        a = anchor_from_times(idx, ["2023-12-31 23:00", "2024-01-01 02:00"])
        assert not a.any()

    def test_max_delay_descarta_instantes_dentro_de_un_hueco(self):
        idx = _idx("2024-01-01 00:00", "2024-01-01 01:00", "5min")
        idx = idx.delete([3, 4, 5])  # faltan 00:15, 00:20, 00:25
        a = anchor_from_times(idx, ["2024-01-01 00:16"], max_delay=pd.Timedelta(minutes=5))
        assert not a.any()
        b = anchor_from_times(idx, ["2024-01-01 00:16"])
        assert _true_times(b) == [_ts("2024-01-01 00:30")]

    def test_duplicados_naive_y_vacio(self):
        idx = _idx("2024-01-01 00:00", "2024-01-01 00:30", "5min")
        a = anchor_from_times(idx, ["2024-01-01 00:10", "2024-01-01 00:10"])
        assert a.sum() == 1
        assert not anchor_from_times(idx, []).any()
        assert len(anchor_from_times(idx.tz_localize(None)[:0], ["2024-01-01"])) == 0

    def test_sin_lookahead_el_ancla_no_cambia_al_recortar(self):
        idx = _idx("2024-01-01 00:00", "2024-01-01 02:00", "5min")
        times = ["2024-01-01 00:42"]
        full = anchor_from_times(idx, times)
        part = anchor_from_times(idx[:20], times)
        assert full.iloc[:20].tolist() == part.tolist()


class TestBarsSinceAnchor:
    def test_contador_a_mano(self):
        anchor = pd.Series([False, True, False, False, True, False])
        out = bars_since_anchor(anchor)
        assert out.iloc[1:].tolist() == pytest.approx([0, 1, 2, 0, 1])
        assert np.isnan(out.iloc[0])
        assert out.dtype == "float64"

    def test_sin_anclas_todo_nan_y_vacio(self):
        assert bars_since_anchor(pd.Series([False, False])).isna().all()
        assert len(bars_since_anchor(pd.Series([], dtype=bool))) == 0

    def test_sin_lookahead(self):
        anchor = pd.Series([True, False, False, True, False, False, False])
        full = bars_since_anchor(anchor)
        part = bars_since_anchor(anchor.iloc[:5])
        assert full.iloc[:5].tolist() == pytest.approx(part.tolist())


class TestIsWeekend:
    def test_sabado_y_domingo_utc(self):
        # 8-mar-2024 viernes; 9 sábado; 10 domingo; 11 lunes
        idx = pd.DatetimeIndex(
            ["2024-03-08 23:55", "2024-03-09 00:00", "2024-03-10 23:55", "2024-03-11 00:00"],
            tz="UTC",
        )
        assert is_weekend(idx).tolist() == [False, True, True, False]

    def test_zona_local_cambia_el_resultado(self):
        idx = pd.DatetimeIndex(["2024-03-09 04:00"], tz="UTC")  # sáb UTC = vie 23:00 en NY (EST)
        assert is_weekend(idx).tolist() == [True]
        assert is_weekend(idx, tz="America/New_York").tolist() == [False]
