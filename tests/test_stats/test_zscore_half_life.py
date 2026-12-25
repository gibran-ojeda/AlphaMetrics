"""rolling_zscore y half_life — casos exactos a mano + recuperación de φ."""
import numpy as np
import pandas as pd
import pytest

from stats.half_life import HalfLifeResult, half_life
from stats.zscore import rolling_zscore


class TestRollingZscore:
    def test_valores_a_mano(self):
        # ventana [1,2,3]: media 2, std muestral 1 → z=1 ; [2,3,4] → z=1
        # ventana [3,4,10]: media 17/3, var muestral 129/9 → z = (13/3)/sqrt(129/9)
        s = pd.Series([1.0, 2.0, 3.0, 4.0, 10.0])
        z = rolling_zscore(s, window=3)
        assert z.iloc[:2].isna().all()
        assert z.iloc[2] == pytest.approx(1.0)
        assert z.iloc[3] == pytest.approx(1.0)
        assert z.iloc[4] == pytest.approx((13.0 / 3.0) / np.sqrt(129.0 / 9.0))

    def test_std_muestral_no_poblacional(self):
        # Con ddof=0 el z de [1,2,3] sería (3−2)/0.8165 ≈ 1.2247 — debe ser 1
        z = rolling_zscore(pd.Series([1.0, 2.0, 3.0]), window=3)
        assert z.iloc[2] == pytest.approx(1.0)

    def test_serie_constante_da_nan(self):
        z = rolling_zscore(pd.Series([5.0, 5.0, 5.0, 5.0]), window=3)
        assert z.iloc[2:].isna().all()


class TestHalfLife:
    def test_recupera_phi_de_ou_sintetico(self):
        # x_t = 0.9·x_{t−1} + ε ⇒ Δx = −0.1·(x_{t−1} − 0) + ε ⇒ φ ≈ −0.1,
        # half-life teórica = −ln2/ln(0.9) ≈ 6.58 barras
        rng = np.random.default_rng(42)
        x = np.zeros(600)
        for i in range(1, 600):
            x[i] = 0.9 * x[i - 1] + rng.normal(0.0, 0.1)
        res = half_life(pd.Series(x), window=120)
        assert isinstance(res, HalfLifeResult)
        tail_phi = res.phi.iloc[-200:].mean()
        tail_hl = res.half_life.iloc[-200:].dropna().median()
        assert -0.2 < tail_phi < -0.03
        assert 3.0 < tail_hl < 15.0

    def test_tendencia_lineal_sin_half_life(self):
        # x=t: Δx constante ⇒ cov(Δx, dev)=0 ⇒ φ=0 ∉ (−1,0) ⇒ NaN
        res = half_life(pd.Series(np.arange(50, dtype=float)), window=10)
        assert res.half_life.isna().all()

    def test_phi_menor_que_menos_uno_da_nan(self):
        # x alternante ±1: Δx = 2·x_t = −2·x_{t−1} ⇒ φ→−2 (sobre-reversión) ⇒ NaN
        x = pd.Series([1.0, -1.0] * 25)
        res = half_life(x, window=10)
        assert res.half_life.iloc[15:].isna().all()
        assert (res.phi.iloc[15:].dropna() < -1.0).all()
