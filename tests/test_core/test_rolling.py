"""Utilidades rolling / recursiones ndarray canonicas de ``core``."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from core.rolling import (
    pivot_positions,
    rolling_linreg,
    rolling_max,
    rolling_mean,
    rolling_min,
    rolling_percent_rank,
    rolling_sum,
    safe_div,
    shift,
)
from core.smoothing import (
    atr_values,
    ema_values,
    ema_smooth,
    rsi_values,
    true_range_values,
)
from trend.rsi import rsi
from volatility.atr import atr, true_range


def _walk(n: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return 100.0 + np.cumsum(rng.normal(0.0, 1.0, n))


class TestShiftYSafeDiv:
    def test_shift_valores_a_mano(self) -> None:
        x = np.array([1.0, 2.0, 3.0, 4.0])
        assert shift(x, 1).tolist() == pytest.approx([np.nan, 1.0, 2.0, 3.0], nan_ok=True)
        assert shift(x).tolist() == pytest.approx([np.nan, 1.0, 2.0, 3.0], nan_ok=True)
        assert shift(x, 0).tolist() == [1.0, 2.0, 3.0, 4.0]
        assert np.isnan(shift(x, 9)).all()

    def test_safe_div_cero_da_nan_sin_inf(self) -> None:
        out = safe_div(np.array([1.0, 2.0, -3.0]), np.array([2.0, 0.0, -1.5]))
        assert out[0] == pytest.approx(0.5)
        assert np.isnan(out[1])
        assert out[2] == pytest.approx(2.0)


class TestRolling:
    def test_sum_mean_max_min_a_mano(self) -> None:
        x = np.array([1.0, 3.0, 2.0, 5.0])
        # ventana 2: sumas 4, 5, 7 ; medias 2, 2.5, 3.5 ; max 3, 3, 5 ; min 1, 2, 2
        assert rolling_sum(x, 2)[1:].tolist() == pytest.approx([4.0, 5.0, 7.0])
        assert rolling_mean(x, 2)[1:].tolist() == pytest.approx([2.0, 2.5, 3.5])
        assert rolling_max(x, 2)[1:].tolist() == pytest.approx([3.0, 3.0, 5.0])
        assert rolling_min(x, 2)[1:].tolist() == pytest.approx([1.0, 2.0, 2.0])
        assert np.isnan(rolling_sum(x, 2)[0])

    def test_serie_corta_todo_nan_y_nan_en_ventana(self) -> None:
        assert np.isnan(rolling_sum(np.array([1.0, 2.0]), 5)).all()
        out = rolling_sum(np.array([1.0, np.nan, 3.0, 4.0]), 2)
        assert np.isnan(out[:3]).all() and out[3] == pytest.approx(7.0)

    def test_ventana_de_ceros_es_exactamente_cero(self) -> None:
        assert rolling_sum(np.zeros(10), 4)[3:].tolist() == [0.0] * 7

    def test_sin_lookahead(self) -> None:
        x = _walk(200)
        np.testing.assert_array_equal(rolling_mean(x, 7)[:120], rolling_mean(x[:120], 7)[:120])


class TestRollingLinreg:
    def test_valor_a_mano(self) -> None:
        # y=[1,2,4], x=0,1,2: pendiente 1.5, media 7/3 -> valor en x=2: 7/3 + 1.5
        value, slope, intercept, r2, std = rolling_linreg(np.array([1.0, 2.0, 4.0]), 3)
        assert np.isnan(value[:2]).all()
        assert value[2] == pytest.approx(7.0 / 3.0 + 1.5)
        assert slope[2] == pytest.approx(1.5)
        assert intercept[2] == pytest.approx(value[2] - 2 * 1.5)
        # SSE = 1/6 + 1/3 + 1/6... : residuos (-1/6, 1/3, -1/6) -> std = sqrt((1/36*2+1/9)/3)
        assert std[2] == pytest.approx(np.sqrt((2 / 36 + 1 / 9) / 3))
        assert 0.0 < r2[2] < 1.0

    def test_serie_corta_todo_nan(self) -> None:
        for out in rolling_linreg(np.array([1.0, 2.0]), 5):
            assert np.isnan(out).all()


class TestRollingPercentRank:
    def test_minimo_maximo_y_constante(self) -> None:
        out = rolling_percent_rank(np.array([1.0, 2.0, 3.0]), 3)
        assert out[2] == pytest.approx(100.0)
        out = rolling_percent_rank(np.array([3.0, 2.0, 1.0]), 3)
        assert out[2] == pytest.approx(0.0)
        assert rolling_percent_rank(np.full(5, 2.0), 3)[2:].tolist() == [50.0] * 3

    def test_nan_en_ventana(self) -> None:
        out = rolling_percent_rank(np.array([1.0, np.nan, 3.0, 2.0]), 3)
        assert np.isnan(out[:3]).all() and np.isnan(out[3])

    def test_vacio(self) -> None:
        assert rolling_percent_rank(np.array([]), 5).size == 0


class TestPivotPositions:
    @staticmethod
    def _bruto(x: np.ndarray, left: int, right: int, kind: str) -> list[int]:
        out = []
        for p in range(left, len(x) - right):
            w_left, w_right, c = x[p - left : p], x[p + 1 : p + right + 1], x[p]
            if np.isnan(x[p - left : p + right + 1]).any():
                continue
            if kind == "low" and (c < w_left).all() and (c <= w_right).all():
                out.append(p)
            if kind == "high" and (c > w_left).all() and (c >= w_right).all():
                out.append(p)
        return out

    @pytest.mark.parametrize("kind", ["low", "high"])
    def test_contra_fuerza_bruta_con_empates_y_nan(self, kind: str) -> None:
        rng = np.random.default_rng(11)
        for n in (1, 5, 40, 200):
            x = rng.integers(0, 5, n).astype(float)
            x[rng.random(n) < 0.05] = np.nan
            for left, right in ((1, 1), (2, 3), (4, 2)):
                got = pivot_positions(x, left, right, kind).tolist()  # type: ignore[arg-type]
                assert got == self._bruto(x, left, right, kind)

    def test_meseta_da_un_solo_pivote_en_su_primera_barra(self) -> None:
        x = np.array([5.0, 4.0, 1.0, 1.0, 1.0, 4.0, 5.0])
        assert pivot_positions(x, 2, 2, "low").tolist() == [2]


class TestRecursionesNdarray:
    def test_ema_values_igual_que_ema_smooth_en_datos_limpios(self) -> None:
        x = _walk(300)
        for period in (1, 5, 20):
            ref = ema_smooth(pd.Series(x), period).to_numpy()
            np.testing.assert_allclose(ema_values(x, period), ref, rtol=1e-12, equal_nan=True)

    def test_ema_values_salta_nan_inicial_y_no_se_envenena(self) -> None:
        x = _walk(60)
        x[:5] = np.nan
        x[30] = np.nan
        out = ema_values(x, 4)
        assert np.isnan(out[:8]).all() and np.isfinite(out[8])
        assert np.isnan(out[30]) and np.isfinite(out[31:]).all()

    def test_ema_values_nan_en_la_semilla_la_reinicia(self) -> None:
        x = np.array([1.0, 2.0, np.nan, 4.0, 6.0, 8.0, 10.0])
        out = ema_values(x, 3)
        assert np.isnan(out[:5]).all()
        assert out[5] == pytest.approx(6.0)  # media de 4, 6, 8

    def test_rsi_values_coincide_con_rsi_en_datos_limpios(self) -> None:
        x = _walk(400, seed=3)
        for period in (1, 3, 14):
            np.testing.assert_allclose(
                rsi_values(x, period), rsi(pd.Series(x), period).to_numpy(), equal_nan=True
            )

    def test_true_range_values_igual_que_true_range(self) -> None:
        c = _walk(100, seed=5)
        h, lo = c + 1.0, c - 0.7
        ref = true_range(pd.Series(h), pd.Series(lo), pd.Series(c)).to_numpy()
        np.testing.assert_array_equal(true_range_values(h, lo, c), ref)
        assert true_range_values(np.array([]), np.array([]), np.array([])).size == 0

    def test_atr_values_igual_que_atr_en_datos_limpios(self) -> None:
        c = _walk(300, seed=6)
        h, lo = c + 1.0, c - 0.7
        ref = atr(pd.Series(h), pd.Series(lo), pd.Series(c), 14).to_numpy()
        np.testing.assert_allclose(atr_values(h, lo, c, 14), ref, rtol=1e-12, equal_nan=True)
