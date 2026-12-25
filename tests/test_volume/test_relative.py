"""RVOL por franja, RVOL simple y picos de volumen robustos — valores a mano."""
import numpy as np
import pandas as pd
import pytest

from volume import rvol, rvol_simple, volume_spike

# 3 días con 2 franjas (00:00 y 12:00)
IDX_12H = pd.date_range("2026-01-05", periods=6, freq="12h", tz="UTC")
V_12H = pd.Series([10.0, 100.0, 20.0, 200.0, 30.0, 50.0], index=IDX_12H)


class TestRvol:
    def test_valores_a_mano_por_hora_del_dia(self):
        # día 3, 00:00 → 30 / media(10, 20) = 2 ; 12:00 → 50 / media(100, 200) = 1/3
        res = rvol(V_12H, lookback=2)
        assert res.iloc[:4].isna().all()  # warm-up: < 2 días previos por franja
        assert res.iloc[4] == pytest.approx(2.0)
        assert res.iloc[5] == pytest.approx(50.0 / 150.0)

    def test_lookback_uno_y_min_periods(self):
        # lookback=1: 30/20 = 1.5 ; min_periods=1 con lookback=2: día 2 → 20/10, 200/100
        assert rvol(V_12H, lookback=1).iloc[4] == pytest.approx(1.5)
        res = rvol(V_12H, lookback=2, min_periods=1)
        assert res.iloc[2] == pytest.approx(2.0)
        assert res.iloc[3] == pytest.approx(2.0)

    def test_por_dia_de_la_semana(self):
        # índice diario de 3 semanas, v = 1..21: el primer día de la semana 3
        # (v=15) se compara con el mismo día de las semanas 1 y 2: (1 + 8)/2
        idx = pd.date_range("2026-01-05", periods=21, freq="D")
        v = pd.Series(np.arange(1.0, 22.0), index=idx)
        res = rvol(v, lookback=2, by="time_of_week")
        assert res.iloc[:14].isna().all()
        assert res.iloc[14] == pytest.approx(15.0 / 4.5)

    def test_cualquier_timeframe(self):
        # 5m: cada franja de 5 minutos tiene su propia base
        idx = pd.date_range("2026-01-01", periods=288 * 3, freq="5min")
        v = pd.Series(np.tile(np.arange(1.0, 289.0), 3), index=idx)
        res = rvol(v, lookback=2)
        assert res.iloc[288 * 2 :].tolist() == pytest.approx([1.0] * 288)

    def test_sin_lookahead(self):
        idx = pd.date_range("2026-01-01", periods=24 * 10, freq="1h")
        v = pd.Series(np.random.default_rng(1).uniform(1, 10, len(idx)), index=idx)
        full = rvol(v, lookback=3)
        cut = rvol(v.iloc[:150], lookback=3)
        assert full.iloc[:150].tolist() == pytest.approx(cut.tolist(), nan_ok=True)

    def test_base_cero_da_nan(self):
        v = pd.Series([0.0, 0.0, 0.0, 5.0, 0.0, 0.0], index=IDX_12H)
        res = rvol(v, lookback=1)
        assert np.isnan(res.iloc[4])  # base (día 2, 00:00) = 0
        assert np.isinf(res).sum() == 0

    def test_requiere_datetimeindex(self):
        with pytest.raises(TypeError, match="DatetimeIndex"):
            rvol(pd.Series([1.0, 2.0]))

    def test_parametros_invalidos(self):
        with pytest.raises(ValueError):
            rvol(V_12H, lookback=0)
        with pytest.raises(ValueError):
            rvol(V_12H, lookback=2, min_periods=3)
        with pytest.raises(ValueError):
            rvol(V_12H, by="hour")  # type: ignore[arg-type]


class TestRvolFallback:
    """A6: ``fallback="simple"`` rellena con el RVOL simple y marca dónde."""

    IDX = pd.date_range("2026-01-01", periods=5 * 24, freq="1h", tz="UTC")

    def test_a_mano(self):
        v = pd.Series(np.arange(1.0, len(self.IDX) + 1), index=self.IDX)
        res = rvol(v, lookback=3, min_periods=2, fallback="simple", fallback_period=4)
        slot = rvol(v, lookback=3, min_periods=2)
        simple = rvol_simple(v, 4)
        # días 0 y 1: la franja no tiene 2 ocurrencias previas -> RVOL simple (desde la vela 4)
        first_slot = int(np.flatnonzero(slot.notna().to_numpy())[0])
        assert first_slot == 48
        assert not res.fallback.iloc[:4].any() and res.rvol.iloc[:4].isna().all()
        assert res.fallback.iloc[4:48].all()
        assert res.rvol.iloc[4:48].tolist() == pytest.approx(simple.iloc[4:48].tolist())
        assert not res.fallback.iloc[48:].any()
        assert res.rvol.iloc[48:].tolist() == pytest.approx(slot.iloc[48:].tolist())
        # vela 30 a mano: 31 / mean(27, 28, 29, 30)
        assert res.rvol.iloc[30] == pytest.approx(31 / 28.5)

    def test_sin_fallback_devuelve_serie(self):
        v = pd.Series(1.0, index=self.IDX)
        assert isinstance(rvol(v, lookback=3), pd.Series)
        with pytest.raises(ValueError):
            rvol(v, fallback="otro")  # type: ignore[call-overload]

    def test_kit_rvol_auto(self):
        from strategies import kit

        v = pd.Series(np.arange(1.0, len(self.IDX) + 1), index=self.IDX)
        res = kit.rvol_auto(v, 20, min_days=2, period=4)
        assert res.fallback.iloc[4:48].all() and not res.fallback.iloc[48:].any()
        flat = kit.rvol_auto(pd.Series(0.0, index=self.IDX))
        assert flat.rvol.isna().all() and not flat.fallback.any()


class TestRvolSimple:
    def test_valores_a_mano(self):
        # periodo 2: [NaN, NaN, 3/1.5, 4/2.5, 10/3.5]
        v = pd.Series([1.0, 2.0, 3.0, 4.0, 10.0])
        res = rvol_simple(v, period=2)
        assert res.iloc[:2].isna().all()
        assert res.iloc[2:].tolist() == pytest.approx([2.0, 1.6, 10.0 / 3.5])

    def test_volumen_cero_y_serie_corta(self):
        res = rvol_simple(pd.Series([0.0, 0.0, 3.0]), period=2)
        assert res.isna().all()
        assert rvol_simple(pd.Series([1.0]), period=5).isna().all()

    def test_sin_lookahead(self):
        v = pd.Series(np.random.default_rng(2).uniform(1, 10, 40))
        full = rvol_simple(v, 5)
        cut = rvol_simple(v[:25], 5)
        assert full.iloc[:25].tolist() == pytest.approx(cut.tolist(), nan_ok=True)


class TestVolumeSpike:
    def test_valores_a_mano(self):
        # barra 5: ventana [10,12,11,13,9] → mediana 11, MAD 1 → z = 19/1.4826 ≫ 2
        # barra 6: ventana [12,11,13,9,30] → mediana 12; v=11 por debajo → False
        v = pd.Series([10.0, 12.0, 11.0, 13.0, 9.0, 30.0, 11.0])
        res = volume_spike(v, period=5, z=2.0)
        assert res.dtype == bool
        assert res.tolist() == [False] * 5 + [True, False]

    def test_mad_cero_usa_desviacion_media(self):
        # ventana [10,10,10,12,30]: MAD 0 → escala 1.2533·(22/5) = 5.5145
        # v=20 → z=1.81 (no) ; v=22 → z=2.18 (sí)
        base = [10.0, 10.0, 10.0, 12.0, 30.0]
        assert not volume_spike(pd.Series(base + [20.0]), period=5).iloc[-1]
        assert volume_spike(pd.Series(base + [22.0]), period=5).iloc[-1]

    def test_ventana_constante_y_volumen_cero(self):
        # metales con volumen 0: cualquier volumen > 0 tras una ventana plana es pico
        v = pd.Series([0.0] * 5 + [0.0, 3.0])
        assert volume_spike(v, period=5).tolist() == [False] * 6 + [True]

    def test_sin_lookahead(self):
        v = pd.Series(np.random.default_rng(4).lognormal(0, 1, 60))
        full = volume_spike(v, 10)
        cut = volume_spike(v[:40], 10)
        assert full.iloc[:40].tolist() == cut.tolist()

    def test_parametros_invalidos(self):
        with pytest.raises(ValueError):
            volume_spike(pd.Series([1.0]), period=0)
        with pytest.raises(ValueError):
            volume_spike(pd.Series([1.0]), z=0.0)

    def test_serie_corta_y_nan(self):
        assert not volume_spike(pd.Series([1.0, 2.0]), period=5).any()
        v = pd.Series([1.0, np.nan, 1.0, 1.0, 1.0, 50.0])
        assert not volume_spike(v, period=5).any()  # NaN en la ventana → False
