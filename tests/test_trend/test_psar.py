"""Parabolic SAR de Wilder — valores a mano."""
import numpy as np
import pandas as pd
import pytest

from trend import PsarResult, psar


class TestPsar:
    def test_valores_a_mano(self):
        # af_start=.02, step=.02, max=.2
        high = pd.Series([10.0, 11.0, 12.0, 12.5, 11.0, 10.0, 13.0])
        low = pd.Series([8.0, 9.0, 10.0, 11.0, 7.0, 6.0, 9.0])
        # Inicio: low0-low1 = -1 → no domina bajista → LARGO ; SAR1 = low0 = 8, EP = 10, AF=.02
        # t1: high 11 > EP → EP=11, AF=.04 ; sar=8 ; sig = 8+.04*3 = 8.12 → tope min(low1=9, low0=8) = 8
        # t2: EP=12, AF=.06 ; sar=8 ; sig = 8+.06*4 = 8.24 (tope min(10,9) no actúa)
        # t3: EP=12.5, AF=.08 ; sar=8.24 ; sig = 8.24+.08*(12.5-8.24) = 8.5808
        # t4: low 7 < 8.5808 → REVERSO: sar = EP = 12.5, corto, EP=7, AF=.02
        #     sig = 12.5+.02*(7-12.5) = 12.39 → piso max(high4=11, high3=12.5) = 12.5
        # t5: low 6 < EP → EP=6, AF=.04 ; sar=12.5 ; sig = 12.5+.04*(6-12.5) = 12.24
        # t6: high 13 > 12.24 → REVERSO a largo: sar = EP = 6
        res = psar(high, low)
        assert isinstance(res, PsarResult)
        assert np.isnan(res.sar.iloc[0]) and np.isnan(res.direction.iloc[0])
        assert res.sar.iloc[1:].tolist() == pytest.approx([8.0, 8.0, 8.24, 12.5, 12.5, 6.0])
        assert res.direction.iloc[1:].tolist() == [1.0, 1.0, 1.0, -1.0, -1.0, 1.0]

    def test_inicio_corto_si_el_movimiento_bajista_domina(self):
        # low0-low1 = 2 > 0 y > high1-high0 = -1 → CORTO ; SAR1 = high0 = 10
        res = psar(pd.Series([10.0, 9.0]), pd.Series([8.0, 6.0]))
        assert res.sar.iloc[1] == pytest.approx(10.0)
        assert res.direction.iloc[1] == -1.0

    def test_tendencia_alcista_perpetua_sar_monotono(self):
        # Tendencia alcista perpetua: nunca revierte y el SAR solo sube
        n = 40
        high = pd.Series(np.arange(n) + 2.0)
        low = pd.Series(np.arange(n) + 1.0)
        res = psar(high, low, af_start=0.02, af_step=0.02, af_max=0.2)
        assert (res.direction.iloc[1:] == 1.0).all()
        # el SAR nunca supera el mínimo de la barra y es monótono creciente
        assert (res.sar.iloc[1:] <= low.iloc[1:]).all()
        assert (res.sar.iloc[1:].diff().dropna() >= 0).all()

    def test_sar_por_debajo_en_largo_y_por_encima_en_corto(self, sample_ohlcv):
        res = psar(sample_ohlcv["high"], sample_ohlcv["low"])
        long_ = res.direction == 1.0
        short = res.direction == -1.0
        assert long_.any() and short.any()
        # el SAR de una barra puede quedar dentro del rango solo en la barra del reverso;
        # fuera de ella, largo ⇒ SAR <= low y corto ⇒ SAR >= high
        flipped = res.direction != res.direction.shift(1)
        assert (res.sar[long_ & ~flipped] <= sample_ohlcv["low"][long_ & ~flipped]).all()
        assert (res.sar[short & ~flipped] >= sample_ohlcv["high"][short & ~flipped]).all()

    def test_sin_lookahead(self, sample_ohlcv):
        h, lo = sample_ohlcv["high"], sample_ohlcv["low"]
        full = psar(h, lo)
        cut = psar(h.iloc[:55], lo.iloc[:55])
        assert full.sar.iloc[:55].tolist() == pytest.approx(cut.sar.tolist(), nan_ok=True)
        assert full.direction.iloc[:55].tolist() == pytest.approx(
            cut.direction.tolist(), nan_ok=True
        )

    def test_serie_de_una_barra_da_nan(self):
        res = psar(pd.Series([1.0]), pd.Series([0.5]))
        assert res.sar.isna().all()

    def test_rango_cero_no_lanza(self):
        flat = pd.Series([5.0] * 10)
        res = psar(flat, flat)
        assert not np.isinf(res.sar.to_numpy()).any()

    def test_nan_inicial_se_salta(self):
        high = pd.Series([np.nan, 10.0, 11.0])
        low = pd.Series([np.nan, 8.0, 9.0])
        res = psar(high, low)
        assert res.sar.iloc[:2].isna().all()
        assert res.sar.iloc[2] == pytest.approx(8.0)

    def test_parametros_invalidos(self):
        s = pd.Series([1.0, 2.0])
        with pytest.raises(ValueError):
            psar(s + 1, s, af_start=0.3, af_max=0.2)
        with pytest.raises(ValueError):
            psar(s + 1, s, af_start=0.0)
        with pytest.raises(ValueError):
            psar(s + 1, s, af_step=-0.01)
        with pytest.raises(ValueError, match="index"):
            psar(s + 1, s.set_axis([5, 6]))
