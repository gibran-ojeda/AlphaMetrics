"""WMA, HMA, DEMA, TEMA, ZLEMA, VWMA y KAMA — valores a mano."""
import numpy as np
import pandas as pd
import pytest

from trend import dema, hma, kama, tema, vwma, wma, zlema
from trend.ema import ema


def _nan_count(s: pd.Series) -> int:
    return int(s.isna().sum())


class TestWma:
    def test_valores_a_mano(self):
        # pesos 1,2,3 (el más reciente pesa más), divisor 6
        # t=2: (1*1 + 2*2 + 3*3)/6 = 14/6 ; t=3: (2*1 + 3*2 + 4*3)/6 = 20/6
        res = wma(pd.Series([1.0, 2.0, 3.0, 4.0]), 3)
        assert _nan_count(res) == 2
        assert res.iloc[2:].tolist() == pytest.approx([14 / 6, 20 / 6])

    def test_periodo_uno_es_la_serie(self):
        s = pd.Series([3.0, 1.0, 2.0])
        assert wma(s, 1).tolist() == pytest.approx(s.tolist())

    def test_sin_lookahead(self, sample_close):
        full = wma(sample_close, 9)
        cut = wma(sample_close.iloc[:50], 9)
        assert full.iloc[:50].tolist() == pytest.approx(cut.tolist(), nan_ok=True)

    def test_serie_corta_da_nan_sin_lanzar(self):
        assert wma(pd.Series([1.0, 2.0]), 5).isna().all()

    def test_periodo_invalido(self):
        with pytest.raises(ValueError):
            wma(pd.Series([1.0, 2.0]), 0)


class TestHma:
    def test_serie_lineal_sin_retraso(self):
        # n=4 → half=2, raiz=2. Para x_t = t+1: WMA2 = x - 1/3, WMA4 = x - 1
        # raw = 2(x - 1/3) - (x - 1) = x + 1/3 ; WMA2(raw) = raw - 1/3 = x
        # warm-up = (4-1) + (2-1) = 4 barras
        res = hma(pd.Series([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]), 4)
        assert _nan_count(res) == 4
        assert res.iloc[4:].tolist() == pytest.approx([5.0, 6.0])

    def test_sin_lookahead(self, sample_close):
        full = hma(sample_close, 16)
        cut = hma(sample_close.iloc[:60], 16)
        assert full.iloc[:60].tolist() == pytest.approx(cut.tolist(), nan_ok=True)

    def test_periodo_uno(self):
        s = pd.Series([1.0, 2.0, 4.0])
        assert hma(s, 1).tolist() == pytest.approx(s.tolist())


class TestDemaTema:
    def test_dema_valores_a_mano(self):
        # period=2, alpha=2/3, x=1..5
        # e1 (semilla SMA en t=1): [_,1.5,2.5,3.5,4.5]
        # e2 (semilla = mean(e1[1:3]) = 2.0 en t=2): [_,_,2.0,3.0,4.0]
        # dema = 2*e1 - e2 = [_,_,3,4,5]
        res = dema(pd.Series([1.0, 2.0, 3.0, 4.0, 5.0]), 2)
        assert _nan_count(res) == 2
        assert res.iloc[2:].tolist() == pytest.approx([3.0, 4.0, 5.0])

    def test_tema_valores_a_mano(self):
        # e3 semilla = mean(e2[2:4]) = 2.5 en t=3 ; t=4: 2.5 + 2/3*(4-2.5) = 3.5
        # tema t=3: 3*3.5 - 3*3.0 + 2.5 = 4 ; t=4: 3*4.5 - 3*4.0 + 3.5 = 5
        res = tema(pd.Series([1.0, 2.0, 3.0, 4.0, 5.0]), 2)
        assert _nan_count(res) == 3
        assert res.iloc[3:].tolist() == pytest.approx([4.0, 5.0])

    def test_sin_lookahead(self, sample_close):
        for fn in (dema, tema):
            full = fn(sample_close, 5)
            cut = fn(sample_close.iloc[:40], 5)
            assert full.iloc[:40].tolist() == pytest.approx(cut.tolist(), nan_ok=True)

    def test_serie_corta_da_nan(self):
        assert dema(pd.Series([1.0, 2.0, 3.0]), 10).isna().all()
        assert tema(pd.Series([1.0, 2.0, 3.0]), 10).isna().all()

    def test_dema_coincide_con_ema_en_serie_constante(self):
        s = pd.Series([5.0] * 12)
        assert dema(s, 3).dropna().tolist() == pytest.approx([5.0] * 8)


class TestZlema:
    def test_valores_a_mano(self):
        # period=3 → lag=1; dato = 2x_t - x_{t-1} = [_,3,4,5,6,7]
        # EMA(3) alpha=.5 con semilla mean(3,4,5)=4 en t=3 → 4, 5, 6
        res = zlema(pd.Series([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]), 3)
        assert _nan_count(res) == 3
        assert res.iloc[3:].tolist() == pytest.approx([4.0, 5.0, 6.0])

    def test_periodo_uno_sin_lag(self):
        s = pd.Series([1.0, 3.0, 2.0])
        assert zlema(s, 1).tolist() == pytest.approx(s.tolist())

    def test_sin_lookahead(self, sample_close):
        full = zlema(sample_close, 10)
        cut = zlema(sample_close.iloc[:45], 10)
        assert full.iloc[:45].tolist() == pytest.approx(cut.tolist(), nan_ok=True)


class TestVwma:
    def test_valores_a_mano(self):
        # period=2: t=1 → (10*1 + 11*2)/3 ; t=2 → (11*2 + 12*3)/5 = 11.6
        c = pd.Series([10.0, 11.0, 12.0])
        v = pd.Series([1.0, 2.0, 3.0])
        res = vwma(c, v, 2)
        assert np.isnan(res.iloc[0])
        assert res.iloc[1:].tolist() == pytest.approx([32 / 3, 11.6])

    def test_volumen_cero_en_la_ventana_da_nan(self):
        c = pd.Series([10.0, 11.0, 12.0])
        v = pd.Series([0.0, 0.0, 3.0])
        res = vwma(c, v, 2)
        assert np.isnan(res.iloc[1])  # ventana toda a volumen 0
        assert res.iloc[2] == pytest.approx(12.0)

    def test_volumen_cero_tras_volumen_enorme_es_nan_exacto(self):
        # la suma móvil no debe dejar residuos: ventana de ceros ⇒ NaN
        c = pd.Series([1.0, 2.0, 3.0, 4.0])
        v = pd.Series([1e12, 0.1, 0.0, 0.0])
        res = vwma(c, v, 2)
        assert np.isnan(res.iloc[3])

    def test_sin_lookahead(self, sample_ohlcv):
        c, v = sample_ohlcv["close"], sample_ohlcv["volume"]
        full = vwma(c, v, 8)
        cut = vwma(c.iloc[:30], v.iloc[:30], 8)
        assert full.iloc[:30].tolist() == pytest.approx(cut.tolist(), nan_ok=True)

    def test_indices_desalineados_revienta(self):
        c = pd.Series([1.0, 2.0])
        v = pd.Series([1.0, 1.0], index=[3, 4])
        with pytest.raises(ValueError, match="index"):
            vwma(c, v, 2)


class TestKama:
    def test_valores_a_mano(self):
        # period=2, fast=2 (2/3), slow=30 (2/31); x=[10,11,12,12,12]
        # t=2: ER=|12-10|/(1+1)=1 → sc=(2/3)^2=4/9 ; semilla x_1=11
        #      kama=11 + 4/9*(12-11)
        # t=3: ER=|12-11|/(0+1)=1 → sc=4/9 ; kama=k2 + 4/9*(12-k2)
        # t=4: ventana plana (camino 0) → ER=0 → sc=(2/31)^2
        k2 = 11 + (4 / 9) * (12 - 11)
        k3 = k2 + (4 / 9) * (12 - k2)
        k4 = k3 + (2 / 31) ** 2 * (12 - k3)
        res = kama(pd.Series([10.0, 11.0, 12.0, 12.0, 12.0]), period=2)
        assert _nan_count(res) == 2
        assert res.iloc[2:].tolist() == pytest.approx([k2, k3, k4])

    def test_serie_constante(self):
        res = kama(pd.Series([7.0] * 15))
        assert res.iloc[10:].tolist() == pytest.approx([7.0] * 5)

    def test_sin_lookahead(self, sample_close):
        full = kama(sample_close)
        cut = kama(sample_close.iloc[:50])
        assert full.iloc[:50].tolist() == pytest.approx(cut.tolist(), nan_ok=True)

    def test_serie_corta_da_nan(self):
        assert kama(pd.Series([1.0, 2.0, 3.0])).isna().all()

    def test_parametros_invalidos(self):
        s = pd.Series([1.0] * 20)
        with pytest.raises(ValueError):
            kama(s, period=0)
        with pytest.raises(ValueError, match="fast"):
            kama(s, fast=30, slow=2)

    def test_nan_intermedio_no_propaga_para_siempre(self):
        x = np.linspace(100.0, 120.0, 40)
        x[20] = np.nan
        res = kama(pd.Series(x), period=5)
        assert np.isnan(res.iloc[20])
        assert np.isfinite(res.iloc[30])  # tras la ventana con NaN se recupera


class TestConsistenciaConEma:
    def test_ema_propia_de_la_cinta_igual_a_ema_publica(self, sample_close):
        from trend import ma_ribbon

        rib = ma_ribbon(sample_close, (5, 10), "ema")
        assert rib["ema_10"].dropna().tolist() == pytest.approx(
            ema(sample_close, 10).dropna().tolist()
        )
