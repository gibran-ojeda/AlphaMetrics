"""Regresión lineal móvil y canal de regresión."""
import numpy as np
import pandas as pd
import pytest

from trend import LinRegChannelResult, LinRegResult, linreg, linreg_channel


class TestLinreg:
    def test_recta_perfecta(self):
        res = linreg(pd.Series([1.0, 2.0, 3.0, 4.0]), 3)
        assert isinstance(res, LinRegResult)
        assert res.value.isna().sum() == 2
        assert res.value.iloc[2:].tolist() == pytest.approx([3.0, 4.0])
        assert res.slope.iloc[2:].tolist() == pytest.approx([1.0, 1.0])
        assert res.intercept.iloc[2:].tolist() == pytest.approx([1.0, 2.0])
        assert res.r_squared.iloc[2:].tolist() == pytest.approx([1.0, 1.0])

    def test_valores_a_mano_con_ruido(self):
        # y=[1,3,2], x=[0,1,2]: ybar=2, w=[-1,0,1], Sxx=2
        # Sxy = (-1)(-1) + 0*1 + 1*0 = 1 → slope=.5 ; value=2+.5*1=2.5 ; intercept=2-.5=1.5
        # Syy = 1+1+0 = 2 → r2 = 1/(2*2) = .25
        res = linreg(pd.Series([1.0, 3.0, 2.0]), 3)
        assert res.slope.iloc[2] == pytest.approx(0.5)
        assert res.value.iloc[2] == pytest.approx(2.5)
        assert res.intercept.iloc[2] == pytest.approx(1.5)
        assert res.r_squared.iloc[2] == pytest.approx(0.25)

    def test_coincide_con_polyfit(self, sample_close):
        period = 14
        res = linreg(sample_close, period)
        x = np.arange(period)
        for t in (period - 1, 40, 99):
            window = sample_close.iloc[t - period + 1 : t + 1].to_numpy()
            slope, intercept = np.polyfit(x, window, 1)
            pred = slope * x + intercept
            ss_res = float(np.sum((window - pred) ** 2))
            ss_tot = float(np.sum((window - window.mean()) ** 2))
            assert res.slope.iloc[t] == pytest.approx(slope, rel=1e-9, abs=1e-9)
            assert res.intercept.iloc[t] == pytest.approx(intercept, rel=1e-9)
            assert res.value.iloc[t] == pytest.approx(slope * (period - 1) + intercept)
            assert res.r_squared.iloc[t] == pytest.approx(1 - ss_res / ss_tot, abs=1e-9)

    def test_serie_constante_r2_nan_y_pendiente_cero(self):
        res = linreg(pd.Series([0.1] * 10), 5)
        assert res.slope.iloc[4:].tolist() == pytest.approx([0.0] * 6, abs=1e-12)
        assert res.value.iloc[4:].tolist() == pytest.approx([0.1] * 6)
        assert res.r_squared.iloc[4:].isna().all()

    def test_precision_con_precios_altos(self):
        # nivel de BTC con variación mínima: no debe perder dígitos
        y = pd.Series(60000.0 + np.arange(30) * 0.01)
        res = linreg(y, 20)
        assert res.slope.iloc[-1] == pytest.approx(0.01, rel=1e-6)
        assert res.r_squared.iloc[-1] == pytest.approx(1.0)

    def test_sin_lookahead(self, sample_close):
        full = linreg(sample_close, 10)
        cut = linreg(sample_close.iloc[:40], 10)
        for a, b in ((full.value, cut.value), (full.slope, cut.slope),
                     (full.r_squared, cut.r_squared)):
            assert a.iloc[:40].tolist() == pytest.approx(b.tolist(), nan_ok=True)

    def test_serie_corta_da_nan(self):
        assert linreg(pd.Series([1.0, 2.0]), 5).value.isna().all()

    def test_periodo_invalido(self):
        with pytest.raises(ValueError):
            linreg(pd.Series([1.0, 2.0, 3.0]), 1)
        with pytest.raises(ValueError):
            linreg(pd.Series([1.0, 2.0, 3.0]), 0)


class TestLinregChannel:
    def test_valores_a_mano(self):
        # y=[1,3,2]: Syy=2, slope=.5, Sxy=1 → SS_res = 2 - .5*1 = 1.5
        # sigma = sqrt(1.5/3) = sqrt(.5) ; middle = 2.5 ; num_std=2
        res = linreg_channel(pd.Series([1.0, 3.0, 2.0]), 3, 2.0)
        assert isinstance(res, LinRegChannelResult)
        sigma = np.sqrt(0.5)
        assert res.middle.iloc[2] == pytest.approx(2.5)
        assert res.upper.iloc[2] == pytest.approx(2.5 + 2 * sigma)
        assert res.lower.iloc[2] == pytest.approx(2.5 - 2 * sigma)

    def test_sigma_coincide_con_residuos_de_polyfit(self, sample_close):
        period = 20
        res = linreg_channel(sample_close, period, 1.0)
        t = 70
        window = sample_close.iloc[t - period + 1 : t + 1].to_numpy()
        x = np.arange(period)
        slope, intercept = np.polyfit(x, window, 1)
        sigma = float(np.std(window - (slope * x + intercept)))  # ddof=0
        assert res.upper.iloc[t] - res.middle.iloc[t] == pytest.approx(sigma)

    def test_recta_perfecta_canal_colapsa(self):
        res = linreg_channel(pd.Series(np.arange(10.0)), 5)
        assert (res.upper - res.lower).dropna().tolist() == pytest.approx([0.0] * 6, abs=1e-9)

    def test_sin_lookahead(self, sample_close):
        full = linreg_channel(sample_close, 12)
        cut = linreg_channel(sample_close.iloc[:50], 12)
        assert full.upper.iloc[:50].tolist() == pytest.approx(cut.upper.tolist(), nan_ok=True)
        assert full.lower.iloc[:50].tolist() == pytest.approx(cut.lower.tolist(), nan_ok=True)

    def test_parametros_invalidos(self):
        s = pd.Series([1.0, 2.0, 3.0])
        with pytest.raises(ValueError):
            linreg_channel(s, 1)
        with pytest.raises(ValueError, match="num_std"):
            linreg_channel(s, 3, -1.0)
