"""Utilidades para autores: anclas de sesión, TF superior, segmentos, indicadores protegidos."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from strategies import StrategyContext, kit
from strategies.base import prepare_frame
from strategies.serialize import epoch_seconds, price_decimals, series_list

from .conftest import make_ctx, metal_1m, synth_1m, to_tf


def _ctx(asset: str = "crypto", tf: str = "5m") -> StrategyContext:
    return StrategyContext(symbol="X", tf=tf, tick_size=0.1, asset_class=asset)


class TestAnclas:
    IDX = pd.date_range("2026-11-02 22:00", periods=12 * 24, freq="5min", tz="UTC")

    def test_auto_cripto_es_dia_utc(self):
        a = kit.session_anchor_for(self.IDX, _ctx("crypto"), "auto")
        assert list(self.IDX[a.to_numpy()]) == [self.IDX[0], pd.Timestamp("2026-11-03", tz="UTC")]

    def test_auto_metal_es_londres(self):
        a = kit.session_anchor_for(self.IDX, _ctx("commodity"), "auto")
        # 3-nov-2026 es invierno: Londres abre a las 08:00 UTC
        assert pd.Timestamp("2026-11-03 08:00", tz="UTC") in set(self.IDX[a.to_numpy()])
        assert kit.resolve_anchor_mode("auto", _ctx("commodity")) == "london"
        assert kit.resolve_anchor_mode("auto", _ctx("equity")) == "new_york"

    def test_reinicio_tras_hueco(self):
        day = pd.date_range("2026-11-03 00:00", periods=100, freq="5min", tz="UTC")
        idx = day.delete(slice(10, 40))  # hueco de 2,5 h dentro del mismo día
        a = kit.session_anchor_for(idx, _ctx("crypto"), "utc_day")
        assert bool(a.iloc[10])
        none_gap = kit.session_anchor_for(idx, _ctx("crypto"), "utc_day", gap_minutes=1000)
        assert not bool(none_gap.iloc[10])

    def test_modo_desconocido(self):
        with pytest.raises(ValueError):
            kit.session_anchor_for(self.IDX, _ctx(), "tokyo")

    def test_metal_fin_de_semana(self):
        base = metal_1m(1440 * 10)
        df = to_tf(base, "5m")
        a = kit.session_anchor_for(df.index, make_ctx(base, asset_class="commodity"), "auto")
        secs = epoch_seconds(df.index)
        after_gap = np.flatnonzero(np.diff(secs) > 3600) + 1
        assert after_gap.size and a.to_numpy()[after_gap].all()

    def test_param_compartido(self):
        spec = kit.anchor_param()
        assert spec.default == "auto" and set(spec.choices) == set(kit.ANCHOR_CHOICES)


class TestPrimeraSesionParcial:
    """A1: una ventana que empieza a mitad de sesión no tiene ancla en su primera vela."""

    MID = pd.date_range("2026-11-02 10:00", periods=12 * 48, freq="5min", tz="UTC")
    FULL = pd.date_range("2026-11-02 00:00", periods=12 * 48, freq="5min", tz="UTC")

    @pytest.mark.parametrize("mode, start, partial", [
        ("utc_day", "2026-11-02 10:00", True), ("utc_day", "2026-11-02 00:00", False),
        ("london", "2026-11-02 12:00", True), ("london", "2026-11-02 08:00", False),
        ("london", "2026-11-02 05:00", False),  # antes de la ventana: no hay ancla en la 1.ª
        ("week", "2026-11-04 00:00", True), ("week", "2026-11-02 00:00", False),
    ])
    def test_deteccion(self, mode, start, partial):
        idx = pd.date_range(start, periods=50, freq="5min", tz="UTC")
        assert kit.first_session_partial(idx, _ctx(), mode) is partial

    def test_drop_partial_quita_la_primera_ancla(self):
        raw = kit.session_anchor_for(self.MID, _ctx(), "utc_day")
        ref = kit.session_anchor_for(self.MID, _ctx(), "utc_day", drop_partial=True)
        assert bool(raw.iat[0]) and not bool(ref.iat[0])
        assert raw.iloc[1:].equals(ref.iloc[1:])
        full = kit.session_anchor_for(self.FULL, _ctx(), "utc_day", drop_partial=True)
        assert bool(full.iat[0])

    def test_niveles_previos_sin_medio_dia(self):
        # regresión: con la ventana a mitad del día 1 sus H/L/C no son los de la sesión, así
        # que el día 2 no tiene niveles previos; el día 3 sí (los del día 2 completo).
        from structure import pivot_points, prev_session_levels

        n = len(self.MID)
        h = pd.Series(np.linspace(100, 200, n), index=self.MID)
        lo, c = h - 1, h - 0.5
        anchor = kit.session_anchor_for(self.MID, _ctx(), "utc_day", drop_partial=True)
        prev = prev_session_levels(h, lo, c, anchor)
        piv = pivot_points(h, lo, c, anchor)
        day2 = (self.MID >= pd.Timestamp("2026-11-03", tz="UTC")) & (
            self.MID < pd.Timestamp("2026-11-04", tz="UTC"))
        day3 = self.MID >= pd.Timestamp("2026-11-04", tz="UTC")
        assert prev["prev_high"][day2].isna().all() and piv["pp"][day2].isna().all()
        assert prev["prev_high"][day3].iloc[0] == pytest.approx(float(h[day2].max()))
        # sin drop_partial (comportamiento antiguo) el día 2 recibía niveles de medio día
        raw = kit.session_anchor_for(self.MID, _ctx(), "utc_day")
        assert prev_session_levels(h, lo, c, raw)["prev_high"][day2].notna().all()

    def test_session_frame(self):
        # ventana del 2-nov 10:00 al 4-nov 09:55: el día 2 es parcial (gid 0), 3 y 4 completos
        sess = kit.sessions(self.MID, _ctx(), "utc_day")
        assert sess.first_partial and sess.n_sessions == 2
        assert (sess.gid[self.MID < pd.Timestamp("2026-11-03", tz="UTC")] == 0).all()
        i3 = int(np.flatnonzero(self.MID == pd.Timestamp("2026-11-03 12:00", tz="UTC"))[0])
        assert sess.valid[i3] and not sess.prev_valid()[i3] and sess.prev_valid()[-1]
        day = int(pd.Timestamp("2026-11-03", tz="UTC").timestamp())
        assert sess.open_time[i3] == day and sess.end_time[i3] == day + 86400
        chunks = sess.chunks()
        assert [g for g, _ in chunks] == [1, 2] and chunks[0][1][0] == sess.starts[0]
        full = kit.sessions(self.FULL, _ctx(), "utc_day")
        assert not full.first_partial and full.n_sessions == 2 and full.prev_valid()[-1]
        mask = np.zeros(len(self.FULL), dtype=bool)
        mask[[3, 5, 300, 301]] = True
        assert np.flatnonzero(full.first_per_session(mask)).tolist() == [3, 300]
        times = kit.times_of(pd.DataFrame(index=self.FULL))
        # la última vela (23:55) cierra la sesión: el tramo termina en ella
        assert full.span_end(len(times) - 1, times, 300) == int(times[-1])
        assert full.span_end(10, times, 300) == int(times[10])
        mid_t = kit.times_of(pd.DataFrame(index=self.MID))
        assert sess.span_end(len(mid_t) - 1, mid_t, 300) is None  # sesión aún abierta

    def test_hueco_invalida_la_sesion(self):
        idx = self.FULL.delete(slice(120, 160))  # 3 h 20 min sin datos el día 1
        sess = kit.sessions(idx, _ctx(), "utc_day")
        assert sess.n_sessions == 3 and not sess.valid[120] and sess.valid[0]

    def test_session_bars_y_minimo_de_referencia(self):
        assert kit.session_bars(5, 2) == 576 and kit.session_bars(60, 1, mode="week") == 168
        assert kit.reference_min_bars(5, "utc_day") == 144


class TestTfSuperior:
    def test_desde_base_1m_sin_lookahead(self):
        base = synth_1m(600, seed=1)
        df = to_tf(base, "5m")
        ctx = make_ctx(base, "5m")
        htf = kit.htf_frame(df, ctx, 20)
        assert htf is not None and len(htf) == 30
        ltf = kit.to_ltf(htf["close"], df.index, 20)
        # la vela de 5m de las 00:20 solo ve la vela de 20m cerrada (00:00-00:20)
        assert ltf.iloc[4] == pytest.approx(htf["close"].iloc[0])
        assert np.isnan(ltf.iloc[3])

    def test_sin_base_usa_el_propio_tf(self):
        base = synth_1m(600, seed=1)
        df = to_tf(base, "5m")
        htf = kit.htf_frame(df, make_ctx(None, "5m"), 20)
        assert htf is not None and len(htf) == 30
        assert kit.htf_frame(df, make_ctx(None, "5m"), 12) is None  # no es múltiplo de 5

    def test_serie_vacia(self):
        idx = pd.date_range("2026-11-02", periods=3, freq="5min", tz="UTC")
        assert kit.to_ltf(pd.Series(dtype=float), idx, 20).isna().all()


class TestSegmentos:
    def test_tramos(self):
        idx = pd.date_range("2026-11-02", periods=7, freq="5min", tz="UTC")
        vals = [np.nan, 1.0, 1.0, 2.0, 2.0, np.nan, 3.0]
        segs = kit.steps_to_segments(vals, idx, label="L")
        t = epoch_seconds(idx)
        assert [(s.t0, s.t1, s.price) for s in segs] == [
            (t[1], t[2], 1.0), (t[3], t[4], 2.0), (t[6], None, 3.0),
        ]
        assert kit.steps_to_segments(vals, idx, min_bars=2)[-1].price == 2.0
        assert kit.steps_to_segments([], idx[:0]) == []


class TestAyudantesB4:
    def test_run_length(self):
        m = np.array([True, True, False, True, True, True, False])
        assert kit.run_length(m).tolist() == [1, 2, 0, 1, 2, 3, 0]
        assert kit.run_length(pd.Series([np.nan, 1.0, 1.0])).tolist() == [0, 1, 2]
        assert kit.run_length(np.array([], dtype=bool)).size == 0

    def test_true_runs(self):
        m = np.array([1, 1, 0, 1, 0, 0, 0, 1, 1, 1], dtype=bool)
        assert kit.true_runs(m) == [(0, 1), (3, 3), (7, 9)]
        assert kit.true_runs(m, merge_gap=1) == [(0, 3), (7, 9)]
        assert kit.true_runs(m, min_len=3) == [(7, 9)]
        assert kit.true_runs(np.zeros(3, dtype=bool)) == []

    def test_anchor_param_modos(self):
        full = kit.anchor_param()
        assert full.choices == kit.ANCHOR_CHOICES
        sub = kit.anchor_param(modes=("auto", "utc_day"), description="x")
        assert sub.choices == ("auto", "utc_day") and sub.description == "x"
        assert sub.choice_labels == (kit.ANCHOR_NAMES["auto"], kit.ANCHOR_NAMES["utc_day"])
        with pytest.raises(ValueError):
            kit.anchor_param(modes=("utc_day", "luna"))
        with pytest.raises(ValueError):
            kit.anchor_param("week", modes=("auto", "utc_day"))

    def test_segments_con_grosor(self):
        ov = kit.segments("s", "S", [], width=2)
        assert ov.width == 2


class TestIndicadoresProtegidos:
    def test_series_cortas_dan_nan(self):
        df = prepare_frame(to_tf(synth_1m(25, seed=2), "5m"))  # 5 velas
        assert kit.safe_ema(df["close"], 9).isna().all()
        assert kit.safe_atr(df, 14).isna().all()
        assert kit.safe_adx(df, 14).isna().all()
        assert kit.safe_rsi(df["close"], 14).isna().all()
        assert kit.safe_er(df["close"], 10).isna().all()

    def test_div_y_at(self):
        assert kit.div(1.0, 0.0) != kit.div(1.0, 0.0)
        assert kit.div(3.0, 2.0) == 1.5
        assert np.isnan(kit.at(pd.Series([1.0]), 5))

    def test_ultima_cerrada(self):
        df = prepare_frame(to_tf(synth_1m(25, seed=2), "5m"))
        assert kit.last_closed_pos(df) == 4
        df.loc[df.index[-1], "complete"] = False
        assert kit.last_closed_pos(df) == 3


class TestSerializacion:
    @pytest.mark.parametrize("tick, dec", [(0.1, 1), (0.01, 2), (0.25, 2), (1.0, 0),
                                           (10.0, 0), (0.00001, 5)])
    def test_decimales_de_tick(self, tick, dec):
        assert price_decimals(tick) == dec

    def test_series_nan_a_none(self):
        assert series_list(np.array([1.234, np.nan, np.inf, -2.0]), 1) == [1.2, None, None, -2.0]

    def test_contexto_invalido(self):
        with pytest.raises(ValueError):
            StrategyContext(symbol="X", tf="7x", tick_size=0.1)
        with pytest.raises(ValueError):
            StrategyContext(symbol="X", tf="5m", tick_size=0.0)
        ctx = StrategyContext(symbol="X", tf="1h", tick_size=0.01)
        assert ctx.tf_minutes == 60 and ctx.tf_seconds == 3600 and ctx.price_decimals == 2


class TestAlignAux:
    """Alineación causal de series auxiliares: conocido al CIERRE de la vela (apertura + tf)."""

    IDX = pd.date_range("2026-11-02 00:00", periods=12, freq="5min", tz="UTC")

    @staticmethod
    def _aux(marks, values=None, name="v"):
        idx = pd.DatetimeIndex(marks, tz="UTC") if not isinstance(marks, pd.DatetimeIndex) else marks
        vals = np.arange(len(idx), dtype=float) + 1.0 if values is None else values
        return pd.DataFrame({name: vals}, index=idx)

    def test_marca_en_el_cierre_si_entra(self):
        # marca 00:05 = cierre de la vela 00:00 -> la vela 00:00 ya la ve
        aux = self._aux(["2026-11-02 00:05"])
        out = kit.align_aux(self.IDX, aux, tf_minutes=5)
        assert out["v"].iloc[0] == 1.0 and out["v"].iloc[1] == 1.0

    def test_marca_posterior_al_cierre_no_entra(self):
        aux = self._aux(["2026-11-02 00:06"])
        out = kit.align_aux(self.IDX, aux, tf_minutes=5)
        assert np.isnan(out["v"].iloc[0])  # cierra 00:05 < 00:06
        assert out["v"].iloc[1] == 1.0     # cierra 00:10 >= 00:06

    def test_lag_retrasa_la_disponibilidad(self):
        aux = self._aux(["2026-11-02 00:05"])
        sin = kit.align_aux(self.IDX, aux, tf_minutes=5, lag=pd.Timedelta(0))
        con = kit.align_aux(self.IDX, aux, tf_minutes=5, lag=pd.Timedelta(minutes=5))
        assert sin["v"].iloc[0] == 1.0
        assert np.isnan(con["v"].iloc[0]) and con["v"].iloc[1] == 1.0
        with pytest.raises(ValueError):
            kit.align_aux(self.IDX, aux, tf_minutes=5, lag=pd.Timedelta(minutes=-1))

    def test_lag_por_defecto_desde_attrs(self):
        aux = self._aux(["2026-11-02 00:05"])
        aux.attrs["publication_lag"] = pd.Timedelta(minutes=5)
        out = kit.align_aux(self.IDX, aux, tf_minutes=5)
        assert np.isnan(out["v"].iloc[0]) and out["v"].iloc[1] == 1.0

    def test_prefijo_estable_al_anadir_futuro(self):
        marks = pd.date_range("2026-11-02 00:00", periods=40, freq="5min", tz="UTC")
        aux = self._aux(marks, np.sin(np.arange(40.0)))
        lag = pd.Timedelta(minutes=5)
        full = kit.align_aux(self.IDX, aux, tf_minutes=5, lag=lag)
        for k in (3, 7, 12, 25):
            part = kit.align_aux(self.IDX, aux.iloc[:k], tf_minutes=5, lag=lag)
            # las velas que cierran antes de la marca k-ésima+lag no pueden cambiar
            safe = (self.IDX + pd.Timedelta(minutes=5)) < (marks[k] + lag)
            pd.testing.assert_series_equal(part["v"][safe], full["v"][safe])

    def test_huecos_son_nan_y_max_age(self):
        aux = self._aux(["2026-11-02 00:00", "2026-11-02 00:10"], [1.0, np.nan])
        out = kit.align_aux(self.IDX, aux, tf_minutes=5)
        assert out["v"].iloc[0] == 1.0 and np.isnan(out["v"].iloc[1])  # NaN no se rellena
        stale = self._aux(["2026-11-02 00:00"], [9.0])
        out2 = kit.align_aux(self.IDX, stale, tf_minutes=5, max_age=pd.Timedelta(minutes=10))
        # vela 00:00 cierra 00:05 (edad 5 min), 00:05 cierra 00:10 (10 min): entran;
        # 00:10 cierra 00:15 (15 min > 10 min): ya es dato viejo
        assert out2["v"].iloc[:2].tolist() == [9.0, 9.0]
        assert out2["v"].iloc[2:].isna().all()

    def test_sin_datos_y_orden(self):
        empty = pd.DataFrame({"v": []}, index=pd.DatetimeIndex([], tz="UTC"))
        out = kit.align_aux(self.IDX, empty, tf_minutes=5)
        assert out.shape == (12, 1) and out["v"].isna().all()
        assert kit.align_aux(self.IDX[:0], self._aux(["2026-11-02 00:00"]),
                             tf_minutes=5).empty
        # índice de velas desordenado: cada fila conserva su posición
        aux = self._aux(pd.date_range("2026-11-02", periods=12, freq="5min", tz="UTC"))
        rev = kit.align_aux(self.IDX[::-1], aux, tf_minutes=5)
        fwd = kit.align_aux(self.IDX, aux, tf_minutes=5)
        np.testing.assert_array_equal(rev["v"].to_numpy(), fwd["v"].to_numpy()[::-1])

    def test_unidades_distintas_y_naive(self):
        aux = self._aux(["2026-11-02 00:00"])
        aux.index = aux.index.as_unit("us")
        out = kit.align_aux(self.IDX.tz_localize(None), aux, tf_minutes=5)
        assert out["v"].iloc[0] == 1.0

    def test_ctx_aux(self):
        ctx = _ctx()
        assert kit.ctx_aux(ctx, "metrics") is None
        frame = self._aux(["2026-11-02 00:00"])
        assert kit.ctx_aux(ctx.with_aux({"metrics": frame}), "metrics") is frame
        assert kit.ctx_aux(ctx.with_aux({"metrics": frame.iloc[:0]}), "metrics") is None
        assert kit.ctx_aux(ctx.with_aux({"metrics": frame}), "funding") is None
