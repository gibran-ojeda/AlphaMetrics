"""CMF, Force Index y Ease of Movement — valores a mano."""
import numpy as np
import pandas as pd
import pytest

from volume import cmf, ease_of_movement, force_index

NAN = float("nan")


class TestCmf:
    # b0 cierra en el máximo (MFM=+1, V=10); b1 en el mínimo (MFM=−1, V=30);
    # b2 rango 0 (MFM=0, V=20)
    H = pd.Series([10.0, 10.0, 5.0])
    L = pd.Series([0.0, 0.0, 5.0])
    C = pd.Series([10.0, 0.0, 5.0])
    V = pd.Series([10.0, 30.0, 20.0])

    def test_valores_a_mano(self):
        # cmf1 = (10 − 30)/40 = −0.5 ; cmf2 = (−30 + 0)/50 = −0.6
        res = cmf(self.H, self.L, self.C, self.V, period=2)
        assert np.isnan(res.iloc[0])
        assert res.iloc[1:].tolist() == pytest.approx([-0.5, -0.6])

    def test_volumen_cero_da_nan(self):
        res = cmf(self.H, self.L, self.C, self.V * 0.0, period=2)
        assert res.isna().all()

    def test_sin_lookahead(self):
        full = cmf(self.H, self.L, self.C, self.V, period=2)
        cut = cmf(self.H[:2], self.L[:2], self.C[:2], self.V[:2], period=2)
        assert full.iloc[:2].tolist() == pytest.approx(cut.tolist(), nan_ok=True)

    def test_periodo_invalido(self):
        with pytest.raises(ValueError):
            cmf(self.H, self.L, self.C, self.V, period=0)


class TestForceIndex:
    C = pd.Series([10.0, 11.0, 13.0, 12.0])
    V = pd.Series([5.0, 2.0, 3.0, 4.0])

    def test_valores_a_mano(self):
        # raw = Δc·v = [NaN, 2, 6, −4]; semilla SMA(2, 6) = 4 en la barra 2;
        # α = 2/3 → barra 3 = 2/3·(−4) + 1/3·4 = −4/3
        res = force_index(self.C, self.V, period=2)
        assert res.tolist() == pytest.approx([NAN, NAN, 4.0, -4.0 / 3.0], nan_ok=True)

    def test_periodo_uno_es_la_fuerza_cruda(self):
        res = force_index(self.C, self.V, period=1)
        assert res.tolist() == pytest.approx([NAN, 2.0, 6.0, -4.0], nan_ok=True)

    def test_serie_corta_todo_nan(self):
        assert force_index(self.C[:2], self.V[:2], period=5).isna().all()

    def test_hueco_nan_se_salta(self):
        # volumen NaN en la barra 3 → salida NaN ahí; la EMA sigue desde 4:
        # barra 4: raw = (14−12)·1 = 2 → 2/3·2 + 1/3·4 = 8/3
        c = pd.Series([10.0, 11.0, 13.0, 12.0, 14.0])
        v = pd.Series([5.0, 2.0, 3.0, NAN, 1.0])
        res = force_index(c, v, period=2)
        assert np.isnan(res.iloc[3])
        assert res.iloc[4] == pytest.approx(8.0 / 3.0)

    def test_sin_lookahead(self):
        rng = np.random.default_rng(5)
        c = pd.Series(100 + np.cumsum(rng.normal(0, 1, 80)))
        v = pd.Series(rng.uniform(1, 10, 80))
        full = force_index(c, v, 13)
        cut = force_index(c[:50], v[:50], 13)
        assert full.iloc[:50].tolist() == pytest.approx(cut.tolist(), nan_ok=True)


class TestEaseOfMovement:
    H = pd.Series([10.0, 12.0, 12.0, 14.0])
    L = pd.Series([8.0, 10.0, 8.0, 12.0])
    V = pd.Series([1.0, 2.0, 4.0, 1.0])

    def test_valores_a_mano(self):
        # hl2 = [9, 11, 10, 13] → Δ = [NaN, 2, −1, 3]; rango = [2, 2, 4, 2]
        # raw = Δ·rango/V = [NaN, 2, −1, 6] ; SMA2 = [NaN, NaN, 0.5, 2.5]
        res = ease_of_movement(self.H, self.L, self.V, period=2, divisor=1.0)
        assert res.tolist() == pytest.approx([NAN, NAN, 0.5, 2.5], nan_ok=True)

    def test_divisor_escala(self):
        a = ease_of_movement(self.H, self.L, self.V, period=2, divisor=1.0)
        b = ease_of_movement(self.H, self.L, self.V, period=2)
        assert b.iloc[3] == pytest.approx(10_000.0 * a.iloc[3])

    def test_volumen_cero_y_rango_cero(self):
        # V=0 → NaN (sin inf); H==L con V>0 → 0 para esa barra
        v = pd.Series([1.0, 0.0, 4.0, 1.0])
        res = ease_of_movement(self.H, self.L, v, period=1, divisor=1.0)
        assert np.isnan(res.iloc[1]) and not np.isinf(res).any()
        flat = ease_of_movement(
            pd.Series([10.0, 11.0]), pd.Series([10.0, 11.0]), pd.Series([1.0, 1.0]), period=1
        )
        assert flat.iloc[1] == pytest.approx(0.0)

    def test_sin_lookahead(self):
        full = ease_of_movement(self.H, self.L, self.V, period=2)
        cut = ease_of_movement(self.H[:3], self.L[:3], self.V[:3], period=2)
        assert full.iloc[:3].tolist() == pytest.approx(cut.tolist(), nan_ok=True)

    def test_parametros_invalidos(self):
        with pytest.raises(ValueError):
            ease_of_movement(self.H, self.L, self.V, period=0)
        with pytest.raises(ValueError):
            ease_of_movement(self.H, self.L, self.V, divisor=0.0)
