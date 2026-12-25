"""Ventanas de sesión: máscara, ancla, id, minutos y solape; DST de EE. UU. y Reino Unido."""

from datetime import time

import numpy as np
import pandas as pd
import pytest

from sessions import (
    KILLZONES,
    SESSIONS,
    SessionSpec,
    get_session,
    in_session_minutes,
    session_anchor,
    session_id,
    session_mask,
    session_overlap,
)


def _idx(start: str, end: str, freq: str = "5min") -> pd.DatetimeIndex:
    return pd.date_range(start, end, freq=freq, tz="UTC", inclusive="left")


def _ts(s: str) -> pd.Timestamp:
    return pd.Timestamp(s, tz="UTC")


def _span(mask: pd.Series, day: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Primera y última barra True del día UTC `day`."""
    sel = mask[mask.index.strftime("%Y-%m-%d") == day]
    times = sel.index[sel.to_numpy()]
    return times[0], times[-1]


class TestCatalogo:
    def test_ventanas_estandar(self):
        assert SESSIONS["tokyo"].tz == "Asia/Tokyo"
        assert (SESSIONS["tokyo"].start, SESSIONS["tokyo"].end) == (time(9, 0), time(18, 0))
        assert (SESSIONS["london"].start, SESSIONS["london"].end) == (time(8, 0), time(16, 30))
        assert (SESSIONS["new_york"].start, SESSIONS["new_york"].end) == (time(9, 30), time(16, 0))
        assert (SESSIONS["ny_comex"].start, SESSIONS["ny_comex"].end) == (
            time(8, 20),
            time(13, 30),
        )
        assert "london_kz" in KILLZONES and "asian_kz" in KILLZONES

    def test_get_session(self):
        assert get_session("London") is SESSIONS["london"]
        assert get_session("ny_am_kz") is KILLZONES["ny_am_kz"]
        spec = SessionSpec("x", "UTC", time(1, 0), time(2, 0))
        assert get_session(spec) is spec
        with pytest.raises(KeyError, match="unknown session"):
            get_session("marte")

    def test_spec_invalida(self):
        with pytest.raises(ValueError):
            SessionSpec("x", "UTC", time(1, 0), time(1, 0))
        with pytest.raises(ValueError):
            SessionSpec("x", "UTC", time(1, 0), time(2, 0), weekdays=(7,))
        with pytest.raises(KeyError):  # ZoneInfoNotFoundError
            SessionSpec("x", "Marte/Olimpo", time(1, 0), time(2, 0))


class TestSessionMaskDst:
    def test_nueva_york_marzo_cambio_a_edt(self):
        # 8-mar (vie, EST=UTC-5): 09:30–16:00 ET = 14:30–21:00 UTC → barras 14:30 … 20:55
        # 11-mar (lun, EDT=UTC-4): 13:30–20:00 UTC → barras 13:30 … 19:55
        idx = _idx("2024-03-08 00:00", "2024-03-12 00:00")
        m = session_mask(idx, "new_york")
        assert m.dtype == bool
        assert _span(m, "2024-03-08") == (_ts("2024-03-08 14:30"), _ts("2024-03-08 20:55"))
        assert _span(m, "2024-03-11") == (_ts("2024-03-11 13:30"), _ts("2024-03-11 19:55"))
        # fin de semana (9 y 10) fuera
        assert not m[(idx >= _ts("2024-03-09")) & (idx < _ts("2024-03-11"))].any()

    def test_nueva_york_noviembre_vuelta_a_est(self):
        # 1-nov (vie, EDT): 13:30–20:00 UTC ; 4-nov (lun, EST): 14:30–21:00 UTC
        idx = _idx("2024-11-01 00:00", "2024-11-05 00:00")
        m = session_mask(idx, "new_york")
        assert _span(m, "2024-11-01") == (_ts("2024-11-01 13:30"), _ts("2024-11-01 19:55"))
        assert _span(m, "2024-11-04") == (_ts("2024-11-04 14:30"), _ts("2024-11-04 20:55"))

    def test_londres_marzo_bst(self):
        # 28-mar (jue, GMT): 08:00–16:30 UTC ; 1-abr (lun, BST=UTC+1): 07:00–15:30 UTC
        idx = _idx("2024-03-28 00:00", "2024-04-02 00:00")
        m = session_mask(idx, "london")
        assert _span(m, "2024-03-28") == (_ts("2024-03-28 08:00"), _ts("2024-03-28 16:25"))
        assert _span(m, "2024-04-01") == (_ts("2024-04-01 07:00"), _ts("2024-04-01 15:25"))

    def test_londres_octubre_vuelta_a_gmt(self):
        # 25-oct (vie, BST): 07:00–15:30 UTC ; 28-oct (lun, GMT): 08:00–16:30 UTC
        idx = _idx("2024-10-25 00:00", "2024-10-29 00:00")
        m = session_mask(idx, "london")
        assert _span(m, "2024-10-25") == (_ts("2024-10-25 07:00"), _ts("2024-10-25 15:25"))
        assert _span(m, "2024-10-28") == (_ts("2024-10-28 08:00"), _ts("2024-10-28 16:25"))

    def test_tokio_no_tiene_dst(self):
        # 09:00–18:00 JST = 00:00–09:00 UTC todo el año
        idx = _idx("2024-03-11 00:00", "2024-03-12 00:00")
        assert _span(session_mask(idx, "tokyo"), "2024-03-11") == (
            _ts("2024-03-11 00:00"),
            _ts("2024-03-11 08:55"),
        )

    def test_comex(self):
        # 8-mar-2024 EST: 08:20–13:30 ET = 13:20–18:30 UTC
        idx = _idx("2024-03-08 00:00", "2024-03-09 00:00")
        assert _span(session_mask(idx, "ny_comex"), "2024-03-08") == (
            _ts("2024-03-08 13:20"),
            _ts("2024-03-08 18:25"),
        )

    def test_indice_naive_y_en_otra_zona_son_equivalentes(self):
        idx = _idx("2024-03-08 00:00", "2024-03-12 00:00", "15min")
        base = session_mask(idx, "new_york").to_numpy().tolist()
        assert session_mask(idx.tz_localize(None), "new_york").to_numpy().tolist() == base
        assert session_mask(idx.tz_convert("Asia/Tokyo"), "new_york").to_numpy().tolist() == base

    def test_semana_completa_si_se_piden_todos_los_dias(self):
        spec = SessionSpec(
            "nyc24", "America/New_York", time(9, 30), time(16, 0), weekdays=(0, 1, 2, 3, 4, 5, 6)
        )
        idx = _idx("2024-03-09 00:00", "2024-03-10 00:00")  # sábado
        assert session_mask(idx, spec).any()

    def test_sin_lookahead(self):
        idx = _idx("2024-03-08 00:00", "2024-03-12 00:00")
        full = session_mask(idx, "new_york")
        part = session_mask(idx[:500], "new_york")
        assert full.iloc[:500].tolist() == part.tolist()

    def test_vacio_desordenado_y_tipo(self):
        assert len(session_mask(pd.DatetimeIndex([], tz="UTC"), "london")) == 0
        with pytest.raises(ValueError, match="sorted"):
            session_mask(_idx("2024-03-08", "2024-03-09", "1h")[::-1], "london")
        with pytest.raises(TypeError):
            session_mask(pd.RangeIndex(3), "london")  # type: ignore[arg-type]


class TestSessionAnchor:
    def test_primera_barra_de_cada_sesion_con_dst(self):
        idx = _idx("2024-03-08 00:00", "2024-03-13 00:00")
        a = session_anchor(idx, "new_york")
        times = list(a.index[a.to_numpy()])
        assert times == [_ts("2024-03-08 14:30"), _ts("2024-03-11 13:30"), _ts("2024-03-12 13:30")]

    def test_si_falta_la_vela_de_apertura_el_ancla_es_la_primera_presente(self):
        idx = _idx("2024-03-11 00:00", "2024-03-12 00:00")
        idx = idx.delete(idx.get_loc(_ts("2024-03-11 13:30")))
        a = session_anchor(idx, "new_york")
        assert list(a.index[a.to_numpy()]) == [_ts("2024-03-11 13:35")]

    def test_si_la_sesion_empieza_con_hueco_largo(self):
        idx = _idx("2024-03-11 00:00", "2024-03-12 00:00", "1min")
        idx = idx[(idx < _ts("2024-03-11 13:30")) | (idx >= _ts("2024-03-11 14:10"))]
        a = session_anchor(idx, "new_york")
        assert list(a.index[a.to_numpy()]) == [_ts("2024-03-11 14:10")]

    def test_sesion_cruzando_medianoche(self):
        # Asian killzone 20:00–00:00 NY. Jue 14-mar (EDT) 20:00 ET = vie 15-mar 00:00 UTC.
        idx = _idx("2024-03-14 12:00", "2024-03-16 12:00", "1h")
        a = session_anchor(idx, "asian_kz")
        assert list(a.index[a.to_numpy()]) == [_ts("2024-03-15 00:00")]
        # el viernes 15 por la noche (sáb UTC 00:00) no abre (weekdays = dom–jue)
        assert not session_mask(idx, "asian_kz")[idx >= _ts("2024-03-16 00:00")].any()

    def test_sin_lookahead(self):
        idx = _idx("2024-03-08 00:00", "2024-03-13 00:00")
        full = session_anchor(idx, "london")
        part = session_anchor(idx[:400], "london")
        assert full.iloc[:400].tolist() == part.tolist()


class TestSessionIdYMinutos:
    def test_ids_secuenciales_y_menos_uno_fuera(self):
        idx = _idx("2024-03-08 00:00", "2024-03-13 00:00", "30min")
        ids = session_id(idx, "new_york")
        assert ids.dtype == "int64"
        assert ids[_ts("2024-03-08 14:00")] == -1
        assert ids[_ts("2024-03-08 14:30")] == 0
        assert ids[_ts("2024-03-08 20:30")] == 0
        assert ids[_ts("2024-03-08 21:00")] == -1
        assert ids[_ts("2024-03-11 13:30")] == 1
        assert ids[_ts("2024-03-12 13:30")] == 2

    def test_ids_estables_al_extender_el_indice(self):
        idx = _idx("2024-03-08 00:00", "2024-03-13 00:00", "30min")
        full = session_id(idx, "new_york")
        part = session_id(idx[:150], "new_york")
        assert full.iloc[:150].tolist() == part.tolist()

    def test_minutos_desde_la_apertura_con_dst(self):
        idx = _idx("2024-03-08 00:00", "2024-03-12 00:00")
        mins = in_session_minutes(idx, "new_york")
        assert mins.dtype == "float64"
        # misma hora local ⇒ mismos minutos aunque cambie el offset UTC
        assert mins[_ts("2024-03-08 14:30")] == pytest.approx(0.0)
        assert mins[_ts("2024-03-11 13:30")] == pytest.approx(0.0)
        assert mins[_ts("2024-03-11 13:45")] == pytest.approx(15.0)
        assert mins[_ts("2024-03-11 19:55")] == pytest.approx(385.0)  # 6 h 25 min
        assert np.isnan(mins[_ts("2024-03-11 20:00")])  # el cierre es exclusivo
        assert np.isnan(mins[_ts("2024-03-11 13:25")])

    def test_minutos_con_hueco_siguen_contando_desde_la_apertura(self):
        idx = _idx("2024-03-11 00:00", "2024-03-12 00:00")
        idx = idx.delete(idx.get_loc(_ts("2024-03-11 13:30")))
        mins = in_session_minutes(idx, "new_york")
        assert mins[_ts("2024-03-11 13:35")] == pytest.approx(5.0)

    def test_minutos_en_sesion_nocturna(self):
        idx = _idx("2024-03-15 00:00", "2024-03-15 06:00", "1h")
        mins = in_session_minutes(idx, "asian_kz")  # jue 20:00 ET = vie 00:00 UTC
        assert mins.iloc[:4].tolist() == pytest.approx([0.0, 60.0, 120.0, 180.0])
        assert mins.iloc[4:].isna().all()

    def test_sin_lookahead_minutos(self):
        idx = _idx("2024-03-08 00:00", "2024-03-13 00:00", "30min")
        full = in_session_minutes(idx, "london")
        part = in_session_minutes(idx[:150], "london")
        pd.testing.assert_series_equal(full.iloc[:150], part)


class TestSessionOverlap:
    def test_solape_londres_nueva_york_cambia_con_el_dst(self):
        # 8-mar (EE. UU. en EST, UK en GMT): NY 14:30–21:00 UTC ∩ Londres 08:00–16:30 → 14:30–16:25
        # 15-mar (EE. UU. ya en EDT, UK aún en GMT): NY 13:30–20:00 ∩ Londres → 13:30–16:25
        idx = _idx("2024-03-08 00:00", "2024-03-16 00:00")
        ov = session_overlap(idx, "london", "new_york")
        assert _span(ov, "2024-03-08") == (_ts("2024-03-08 14:30"), _ts("2024-03-08 16:25"))
        assert _span(ov, "2024-03-15") == (_ts("2024-03-15 13:30"), _ts("2024-03-15 16:25"))

    def test_solape_vacio(self):
        idx = _idx("2024-03-11 00:00", "2024-03-12 00:00")
        assert not session_overlap(idx, "tokyo", "new_york").any()

    def test_es_simetrico(self):
        idx = _idx("2024-03-08 00:00", "2024-03-12 00:00")
        a = session_overlap(idx, "london", "new_york")
        b = session_overlap(idx, "new_york", "london")
        assert a.tolist() == b.tolist()
