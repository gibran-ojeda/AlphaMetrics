"""Aroon, Vortex y pendiente normalizada por ATR."""
import numpy as np
import pandas as pd
import pytest

from trend import (
    AroonResult,
    VortexResult,
    aroon,
    trend_slope_normalized,
    vortex,
)
from volatility.atr import atr


class TestAroon:
    def test_valores_a_mano(self):
        # period=2 → ventana de 3 barras
        # t=2: high [1,3,2] máx hace 1 barra → up=50 ; low [0,2,1] mín hace 2 → down=0
        # t=3: high [3,2,1] máx hace 2 → up=0 ; low [2,1,.5] mín hace 0 → down=100
        # t=4: high [2,1,4] máx hace 0 → up=100 ; low [1,.5,3] mín hace 1 → down=50
        high = pd.Series([1.0, 3.0, 2.0, 1.0, 4.0])
        low = pd.Series([0.0, 2.0, 1.0, 0.5, 3.0])
        res = aroon(high, low, 2)
        assert isinstance(res, AroonResult)
        assert res.up.isna().sum() == 2
        assert res.up.iloc[2:].tolist() == pytest.approx([50.0, 0.0, 100.0])
        assert res.down.iloc[2:].tolist() == pytest.approx([0.0, 100.0, 50.0])
        assert res.oscillator.iloc[2:].tolist() == pytest.approx([50.0, -100.0, 50.0])

    def test_empate_resuelve_a_la_barra_mas_reciente(self):
        # serie plana: máximo y mínimo empatados → la barra actual → up=down=100
        flat = pd.Series([5.0] * 6)
        res = aroon(flat, flat, 3)
        assert res.up.iloc[3:].tolist() == pytest.approx([100.0] * 3)
        assert res.down.iloc[3:].tolist() == pytest.approx([100.0] * 3)

    def test_rango_y_sin_lookahead(self, sample_ohlcv):
        h, lo = sample_ohlcv["high"], sample_ohlcv["low"]
        full = aroon(h, lo, 25)
        assert full.up.dropna().between(0, 100).all()
        assert full.down.dropna().between(0, 100).all()
        cut = aroon(h.iloc[:60], lo.iloc[:60], 25)
        assert full.up.iloc[:60].tolist() == pytest.approx(cut.up.tolist(), nan_ok=True)
        assert full.oscillator.iloc[:60].tolist() == pytest.approx(
            cut.oscillator.tolist(), nan_ok=True
        )

    def test_nan_en_la_ventana_da_nan(self):
        high = pd.Series([1.0, 2.0, np.nan, 3.0, 4.0, 5.0])
        low = high - 1.0
        res = aroon(high, low, 2)
        assert res.up.iloc[2:5].isna().all()
        assert res.up.iloc[5] == pytest.approx(100.0)

    def test_serie_corta_y_periodo_invalido(self):
        assert aroon(pd.Series([1.0, 2.0]), pd.Series([0.5, 1.0]), 25).up.isna().all()
        with pytest.raises(ValueError):
            aroon(pd.Series([1.0]), pd.Series([1.0]), 0)

    def test_indices_desalineados_revienta(self):
        with pytest.raises(ValueError, match="index"):
            aroon(pd.Series([1.0, 2.0]), pd.Series([1.0, 2.0], index=[4, 5]), 1)


class TestVortex:
    def test_valores_a_mano(self):
        # H=[10,12,11,13] L=[8,9,10,11] C=[9,11,10.5,12.5], period=2
        # VM+ = |H_t - L_{t-1}| : t1=4, t2=2, t3=3
        # VM- = |L_t - H_{t-1}| : t1=1, t2=2, t3=0
        # TR  : t1=3, t2=1, t3=2.5
        # t=2: VI+=(4+2)/(3+1)=1.5 ; VI-=(1+2)/4=.75
        # t=3: VI+=(2+3)/(1+2.5)=5/3.5 ; VI-=(2+0)/3.5
        high = pd.Series([10.0, 12.0, 11.0, 13.0])
        low = pd.Series([8.0, 9.0, 10.0, 11.0])
        close = pd.Series([9.0, 11.0, 10.5, 12.5])
        res = vortex(high, low, close, 2)
        assert isinstance(res, VortexResult)
        assert res.plus.isna().sum() == 2
        assert res.plus.iloc[2:].tolist() == pytest.approx([1.5, 5 / 3.5])
        assert res.minus.iloc[2:].tolist() == pytest.approx([0.75, 2 / 3.5])

    def test_ventana_plana_da_nan(self):
        flat = pd.Series([5.0] * 6)
        res = vortex(flat, flat, flat, 3)
        assert res.plus.isna().all() and res.minus.isna().all()

    def test_sin_lookahead(self, sample_ohlcv):
        h, lo, c = sample_ohlcv["high"], sample_ohlcv["low"], sample_ohlcv["close"]
        full = vortex(h, lo, c)
        cut = vortex(h.iloc[:50], lo.iloc[:50], c.iloc[:50])
        assert full.plus.iloc[:50].tolist() == pytest.approx(cut.plus.tolist(), nan_ok=True)
        assert full.minus.iloc[:50].tolist() == pytest.approx(cut.minus.tolist(), nan_ok=True)

    def test_serie_corta_y_periodo_invalido(self):
        s = pd.Series([1.0])
        assert vortex(s, s, s, 14).plus.isna().all()
        with pytest.raises(ValueError):
            vortex(s, s, s, 0)

    def test_tendencia_alcista_plus_mayor_que_minus(self):
        c = pd.Series(np.arange(40.0) + 10)
        res = vortex(c + 0.5, c - 0.5, c, 14)
        assert (res.plus.dropna() > res.minus.dropna()).all()


class TestTrendSlopeNormalized:
    def test_valores_a_mano(self):
        # EMA(2) de x=1..5 (alpha=2/3, semilla SMA): [_,1.5,2.5,3.5,4.5] → sube 1.0 por barra
        # con ATR=2 → pendiente = 1/2 = 0.5 ; con lag=2 → 2/(2*2) = 0.5 también
        x = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
        a = pd.Series([2.0] * 5)
        res = trend_slope_normalized(x, 2, a)
        assert res.isna().sum() == 2
        assert res.iloc[2:].tolist() == pytest.approx([0.5, 0.5, 0.5])
        res2 = trend_slope_normalized(x, 2, a, lag=2)
        assert res2.iloc[3:].tolist() == pytest.approx([0.5, 0.5])

    def test_signo_y_atr_cero(self):
        x = pd.Series([5.0, 4.0, 3.0, 2.0, 1.0])
        a = pd.Series([1.0, 1.0, 1.0, 0.0, 1.0])
        res = trend_slope_normalized(x, 2, a)
        assert res.iloc[2] < 0
        assert np.isnan(res.iloc[3])  # ATR 0 → NaN, no inf

    def test_con_atr_real_y_sin_lookahead(self, sample_ohlcv):
        h, lo, c = sample_ohlcv["high"], sample_ohlcv["low"], sample_ohlcv["close"]
        a = atr(h, lo, c, 14)
        full = trend_slope_normalized(c, 20, a)
        cut = trend_slope_normalized(c.iloc[:60], 20, a.iloc[:60])
        assert full.iloc[:60].tolist() == pytest.approx(cut.tolist(), nan_ok=True)
        assert full.dropna().abs().max() < 5.0  # unidades de ATR por barra: orden de magnitud sano

    def test_parametros_invalidos(self):
        s = pd.Series([1.0, 2.0, 3.0])
        with pytest.raises(ValueError):
            trend_slope_normalized(s, 0, s)
        with pytest.raises(ValueError, match="lag"):
            trend_slope_normalized(s, 2, s, lag=0)
        with pytest.raises(ValueError, match="index"):
            trend_slope_normalized(s, 2, s.set_axis([7, 8, 9]))
