"""ma_cross_fast_ny: ma_cross_fast restringida a una ventana horaria UTC de cierre de vela."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from strategies import StrategyContext, get_strategy, list_strategies, run
from strategies.library.ma_cross_fast_ny import close_hours, in_window

T0 = pd.Timestamp("2026-11-03 00:00", tz="UTC")
CTX = StrategyContext(symbol="XAUUSDT", tf="5m", tick_size=0.01)
CTX15 = StrategyContext(symbol="XAUUSDT", tf="15m", tick_size=0.01)
PARENT = get_strategy("ma_cross_fast")
NY = get_strategy("ma_cross_fast_ny")
# Aísla la regla: sin filtro de rango ni de volatilidad (como test_ma_cross_fast).
ISO = {"range_filter": "er", "er_min": 0.0, "vol_min_pct": 0.0}
#: params_version por defecto de ma_cross_fast (el mismo valor fijado en test_book_exit.PINNED)
PARENT_VERSION = "64c6b1384610"
SESSION_PARAMS = {"session_start_utc", "session_end_utc"}


def candles(closes: np.ndarray, freq: str = "5min", wick: float = 0.15) -> pd.DataFrame:
    prev = np.concatenate([[closes[0]], closes[:-1]])
    high = np.maximum(prev, closes) + wick
    low = np.minimum(prev, closes) - wick
    idx = pd.date_range(T0, periods=len(closes), freq=freq)
    return pd.DataFrame({"open": np.round(prev, 2), "high": np.round(high, 2),
                         "low": np.round(low, 2), "close": np.round(closes, 2),
                         "volume": 10.0}, index=idx)


def wave(n: int = 800, drift: float = 0.01, amp: float = 2.0, period: int = 30) -> np.ndarray:
    i = np.arange(n)
    return 100.0 + drift * i + amp * np.sin(2 * np.pi * i / period)


def close_hour_of(signal_time: int) -> int:
    return (signal_time // 3600) % 24


def signal_keys(res) -> list[tuple[int, str]]:
    return [(s.bar_time, s.side) for s in res.signals]


class TestRegistro:
    def test_registrada_y_en_el_catalogo(self) -> None:
        assert "ma_cross_fast_ny" in list_strategies()
        assert "ma_cross_fast" in list_strategies()
        assert type(NY).__name__ == "MaCrossFastNy"

    def test_metadatos(self) -> None:
        meta = NY.meta()
        assert meta["id"] == "ma_cross_fast_ny"
        assert meta["name"] == "Cruce de medias rápido · sesión de Nueva York"
        assert meta["category"] == "trend"
        assert meta["recommended_tfs"] == ["5m", "15m"]
        assert meta["evidence"] == "folclore"
        assert "13–21 UTC" in meta["evidence_note"]
        assert "prod_sugerencias.md" in meta["evidence_note"]
        assert "metales" in meta["description"] and "XAUUSDT" in meta["description"]
        assert "silencio" in meta["description"]
        json.dumps(meta, allow_nan=False)

    def test_el_padre_no_cambia(self) -> None:
        assert PARENT.id == "ma_cross_fast" and PARENT.name == "Cruce de medias rápido"
        assert PARENT.recommended_tfs == ("5m", "15m", "30m")
        assert not SESSION_PARAMS & {s.name for s in PARENT.param_specs}
        assert len(PARENT.param_specs) == len(NY.param_specs) - 2


class TestParametros:
    def test_hereda_los_del_padre_sin_cambiar_defaults(self) -> None:
        n = len(PARENT.param_specs)
        assert NY.param_specs[:n] == PARENT.param_specs
        padre, hijo = PARENT.resolve(None), NY.resolve(None)
        for spec in PARENT.param_specs:
            assert hijo[spec.name] == padre[spec.name], spec.name
        assert hijo.get_float("rr") == 2.0 and hijo.get_int("max_hold_bars") == 36
        assert hijo.get_float("atr_mult") == 1.5 and hijo.get_float("max_cost_r") == 0.35

    def test_parametros_nuevos(self) -> None:
        specs = {s.name: s for s in NY.param_specs}
        assert set(specs) - {s.name for s in PARENT.param_specs} == SESSION_PARAMS
        ini, fin = specs["session_start_utc"], specs["session_end_utc"]
        assert (ini.kind, ini.default, ini.min, ini.max) == ("int", 13, 0, 23)
        assert (fin.kind, fin.default, fin.min, fin.max) == ("int", 21, 0, 24)
        assert ini.group == fin.group == "Sesión"

    @pytest.mark.parametrize("raw", [{"session_start_utc": 24}, {"session_start_utc": -1},
                                     {"session_end_utc": 25}, {"session_end_utc": -1},
                                     {"session_end_utc": "tarde"}])
    def test_horas_invalidas(self, raw) -> None:
        with pytest.raises(ValueError):
            NY.resolve(raw)

    @pytest.mark.parametrize("raw", [{"session_start_utc": 0, "session_end_utc": 24},
                                     {"session_start_utc": 23, "session_end_utc": 0},
                                     {"session_start_utc": 5, "session_end_utc": 5}])
    def test_horas_validas(self, raw) -> None:
        p = NY.resolve(raw)
        assert (p.get_int("session_start_utc"), p.get_int("session_end_utc")) == (
            raw["session_start_utc"], raw["session_end_utc"])

    def test_validaciones_del_padre_siguen_vigentes(self) -> None:
        with pytest.raises(ValueError, match="rápida debe ser menor"):
            NY.resolve({"fast": 30, "slow": 20})
        with pytest.raises(ValueError, match="stop mínimo"):
            NY.resolve({"min_stop_atr": 2.0, "max_stop_atr": 1.0})

    def test_clave_desconocida(self) -> None:
        with pytest.raises(ValueError):
            NY.resolve({"session_start": 13})
        with pytest.raises(ValueError):
            PARENT.resolve({"session_start_utc": 13})  # el padre no los tiene


class TestVentana:
    def test_hora_de_cierre_es_apertura_mas_temporalidad(self) -> None:
        idx = pd.DatetimeIndex(["2026-11-03 16:10", "2026-11-03 15:55", "2026-11-03 20:55",
                                "2026-11-03 23:55"], tz="UTC")
        df = pd.DataFrame({"open": 1.0}, index=idx)
        assert close_hours(df, CTX).tolist() == [16, 16, 21, 0]
        # 15m: la vela de 20:45 cierra a las 21:00
        idx15 = pd.DatetimeIndex(["2026-11-03 20:30", "2026-11-03 20:45"], tz="UTC")
        assert close_hours(pd.DataFrame({"open": 1.0}, index=idx15), CTX15).tolist() == [20, 21]

    def test_ventana_normal(self) -> None:
        h = np.arange(24, dtype=np.int64)
        got = in_window(h, 13, 21)
        assert np.flatnonzero(got).tolist() == list(range(13, 21))

    def test_ventana_que_cruza_la_medianoche(self) -> None:
        h = np.arange(24, dtype=np.int64)
        got = in_window(h, 22, 6)
        assert np.flatnonzero(got).tolist() == [0, 1, 2, 3, 4, 5, 22, 23]

    def test_inicio_igual_a_fin_apaga_el_filtro(self) -> None:
        h = np.arange(24, dtype=np.int64)
        assert in_window(h, 9, 9).all() and in_window(h, 0, 0).all()

    def test_dia_completo_y_hora_suelta(self) -> None:
        h = np.arange(24, dtype=np.int64)
        assert in_window(h, 0, 24).all()
        assert np.flatnonzero(in_window(h, 7, 8)).tolist() == [7]


class TestSenales:
    def test_igual_al_padre_restringido_a_la_ventana(self) -> None:
        df = candles(wave())
        padre = PARENT.analyze(df, ISO, CTX)
        hijo = NY.analyze(df, ISO, CTX)
        assert padre.status == hijo.status == "ok"
        dentro = [s for s in padre.signals if 13 <= close_hour_of(s.signal_time) < 21]
        fuera = [s for s in padre.signals if not 13 <= close_hour_of(s.signal_time) < 21]
        assert dentro and fuera  # el escenario cubre las dos zonas
        assert signal_keys(hijo) == [(s.bar_time, s.side) for s in dentro]
        assert list(hijo.signals) == dentro
        assert all(13 <= close_hour_of(s.signal_time) < 21 for s in hijo.signals)

    def test_ventana_que_cruza_la_medianoche(self) -> None:
        df = candles(wave())
        padre = PARENT.analyze(df, ISO, CTX)
        hijo = NY.analyze(df, {**ISO, "session_start_utc": 22, "session_end_utc": 6}, CTX)
        horas = {22, 23, 0, 1, 2, 3, 4, 5}
        esperadas = [(s.bar_time, s.side) for s in padre.signals
                     if close_hour_of(s.signal_time) in horas]
        assert esperadas and signal_keys(hijo) == esperadas

    def test_inicio_igual_a_fin_es_el_padre(self) -> None:
        df = candles(wave())
        padre = PARENT.analyze(df, ISO, CTX)
        hijo = NY.analyze(df, {**ISO, "session_start_utc": 8, "session_end_utc": 8}, CTX)
        assert list(hijo.signals) == list(padre.signals)
        assert any("apagado" in n for n in hijo.notes)

    def test_la_hora_se_mide_al_cierre_de_la_vela_no_a_la_apertura(self) -> None:
        df = candles(wave())
        padre = PARENT.analyze(df, ISO, CTX)
        # ventana de una sola hora de cierre: [16, 17)
        hijo = NY.analyze(df, {**ISO, "session_start_utc": 16, "session_end_utc": 17}, CTX)
        assert all(close_hour_of(s.signal_time) == 16 for s in hijo.signals)
        # una vela abierta 15:55 (cierre 16:00) cuenta; una abierta 16:55 (cierre 17:00) no
        for s in padre.signals:
            opened = pd.Timestamp(s.bar_time, unit="s", tz="UTC")
            if opened.strftime("%H:%M") == "15:55":
                assert s.bar_time in {x.bar_time for x in hijo.signals}
            if opened.strftime("%H:%M") == "16:55":
                assert s.bar_time not in {x.bar_time for x in hijo.signals}

    def test_15m(self) -> None:
        df = candles(wave(n=400, period=12), freq="15min")
        padre = PARENT.analyze(df, ISO, CTX15)
        hijo = NY.analyze(df, ISO, CTX15)
        dentro = [(s.bar_time, s.side) for s in padre.signals
                  if 13 <= close_hour_of(s.signal_time) < 21]
        assert dentro and signal_keys(hijo) == dentro

    def test_niveles_iguales_a_los_del_padre(self) -> None:
        df = candles(wave())
        params = {**ISO, "rr": 2.5, "stop_mode": "nearest", "max_stop_atr": 6.0}
        padre = {(s.bar_time, s.side): s for s in PARENT.analyze(df, params, CTX).signals}
        hijo = NY.analyze(df, params, CTX).signals
        assert hijo
        for s in hijo:
            ref = padre[(s.bar_time, s.side)]
            assert (s.entry, s.stop, s.targets) == (ref.entry, ref.stop, ref.targets)
            assert s.economics.rr == pytest.approx(2.5, abs=0.02)

    def test_sin_senales_si_la_ventana_no_contiene_ningun_cierre(self) -> None:
        df = candles(wave(n=120))  # 10 h desde las 00:00 UTC
        res = NY.analyze(df, ISO, CTX)
        assert res.status == "ok" and res.signals == ()

    def test_filtros_del_padre_siguen_aplicando(self) -> None:
        df = candles(wave())
        sin_filtro = NY.analyze(df, ISO, CTX)
        con_vol = NY.analyze(df, {**ISO, "vol_min_pct": 100.0}, CTX)
        assert len(con_vol.signals) <= len(sin_filtro.signals)

    def test_determinista(self) -> None:
        df = candles(wave())
        a = json.dumps(run("ma_cross_fast_ny", df, ISO, CTX), sort_keys=True)
        b = json.dumps(run("ma_cross_fast_ny", df.copy(), ISO, CTX), sort_keys=True)
        assert a == b


class TestPresentacion:
    def test_checklist_y_notas(self) -> None:
        df = candles(wave(n=700))  # 58 h 20 min: la última vela cierra a las 10:20 UTC
        res = NY.analyze(df, ISO, CTX)
        item = res.checklist[-1]
        assert item.label == "Sesión de Nueva York: la vela cierra entre 13:00–21:00 UTC"
        assert item.met is False and "10h UTC" in item.detail
        assert len(res.checklist) == len(PARENT.analyze(df, ISO, CTX).checklist) + 1
        assert any("13:00–21:00 UTC" in n and "silencio" in n for n in res.notes)

    def test_checklist_cumplido_dentro_de_la_ventana(self) -> None:
        df = candles(wave(n=12 * 17))  # la última vela cierra a las 17:00 UTC
        item = NY.analyze(df, ISO, CTX).checklist[-1]
        assert item.met is True and "17h UTC" in item.detail


class TestPadreIntacto:
    def test_params_version_del_padre_no_cambia(self) -> None:
        # importar la variante (registrada al descubrir el catálogo) no altera al padre
        assert "ma_cross_fast_ny" in list_strategies()
        assert PARENT.version() == PARENT_VERSION
        assert PARENT.version() == get_strategy("ma_cross_fast").version(None)
        assert NY.version() != PARENT.version()

    def test_book_exit_heredado(self) -> None:
        assert NY.book_exit_rule == PARENT.book_exit_rule != ""
        df = candles(wave(n=300))
        a = NY.book_exit(df, NY.resolve(None), CTX)
        b = PARENT.book_exit(df, PARENT.resolve(None), CTX)
        assert a is not None and b is not None
        for side in ("long", "short"):
            pd.testing.assert_series_equal(a[side], b[side])
