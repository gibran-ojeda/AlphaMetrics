"""Swings, fractales, últimos niveles de swing y ZigZag causal — valores a mano."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from structure import fractals, last_swing_levels, swing_points, zigzag

# Serie base (left = right = 2):
#   idx :  0    1    2    3    4    5    6    7    8    9    10   11
#   high:  1    2    3    5    3    2    1    2    6    2    1    1
#   low = high - 0.5
# Swing high en 3 (5 > [2,3] y 5 >= [3,2]) -> confirmado en 3+2 = 5.
# Swing high en 8 (6 > [1,2] y 6 >= [2,1]) -> confirmado en 10.
# Swing low en 6 (0.5 < [2.5,1.5] y 0.5 <= [1.5,5.5]) -> confirmado en 8.
# El low de 10 (0.5) necesitaría las barras 11 y 12: no se confirma (n = 12).
H = [1.0, 2.0, 3.0, 5.0, 3.0, 2.0, 1.0, 2.0, 6.0, 2.0, 1.0, 1.0]


def _hl(values: list[float]) -> tuple[pd.Series, pd.Series]:
    h = pd.Series(values, dtype=float)
    return h, h - 0.5


class TestSwingPoints:
    def test_valores_a_mano_publicados_en_confirmacion(self) -> None:
        h, lo = _hl(H)
        sp = swing_points(h, lo, left=2, right=2)
        assert sp.index.equals(h.index)
        assert list(np.flatnonzero(sp["swing_high"].notna())) == [5, 10]
        assert sp["swing_high"].iloc[5] == pytest.approx(5.0)
        assert sp["swing_high_idx"].iloc[5] == 3
        assert sp["swing_high"].iloc[10] == pytest.approx(6.0)
        assert sp["swing_high_idx"].iloc[10] == 8
        assert list(np.flatnonzero(sp["swing_low"].notna())) == [8]
        assert sp["swing_low"].iloc[8] == pytest.approx(0.5)
        assert sp["swing_low_idx"].iloc[8] == 6
        # sin evento -> NaN / -1
        assert sp["swing_high_idx"].iloc[4] == -1
        assert sp["swing_high_idx"].dtype == np.int64

    def test_empate_meseta_da_un_solo_pivote_en_su_primera_barra(self) -> None:
        # [1, 3, 3, 1, 1], left = right = 1: barra 1 -> 3 > 1 y 3 >= 3 (pivote);
        # barra 2 -> 3 no es estrictamente > 3 a su izquierda (no pivote).
        h = pd.Series([1.0, 3.0, 3.0, 1.0, 1.0])
        sp = swing_points(h, h - 1.0, left=1, right=1)
        assert list(np.flatnonzero(sp["swing_high"].notna())) == [2]
        assert sp["swing_high_idx"].iloc[2] == 1

    def test_barra_puede_ser_swing_high_y_low(self) -> None:
        # Barra exterior en 1: high 5 > 2 y >= 2; low 0 < 1 y <= 1
        h = pd.Series([2.0, 5.0, 2.0])
        lo = pd.Series([1.0, 0.0, 1.0])
        sp = swing_points(h, lo, 1, 1)
        assert sp["swing_high_idx"].iloc[2] == 1
        assert sp["swing_low_idx"].iloc[2] == 1

    def test_serie_plana_sin_swings_ni_inf(self) -> None:
        flat = pd.Series([5.0] * 20)
        sp = swing_points(flat, flat, 3, 3)
        assert sp["swing_high"].isna().all()
        assert sp["swing_low"].isna().all()

    def test_nan_en_la_ventana_descalifica(self) -> None:
        values = H.copy()
        values[4] = np.nan  # dentro de la ventana derecha del pivote 3
        h, lo = _hl(values)
        sp = swing_points(h, lo, 2, 2)
        assert sp["swing_high_idx"].iloc[5] == -1
        assert sp["swing_high_idx"].iloc[10] == 8

    def test_serie_corta_no_revienta(self) -> None:
        for n in (0, 1, 4):
            s = pd.Series([1.0] * n, dtype=float)
            sp = swing_points(s, s, 2, 2)
            assert len(sp) == n

    @pytest.mark.parametrize("left,right", [(0, 2), (2, 0), (-1, 1), (1.5, 1)])
    def test_parametro_invalido(self, left: int, right: int) -> None:
        h, lo = _hl(H)
        with pytest.raises(ValueError):
            swing_points(h, lo, left, right)

    def test_indice_desalineado(self) -> None:
        h, lo = _hl(H)
        with pytest.raises(ValueError, match="index"):
            swing_points(h, lo.set_axis(range(100, 112)), 2, 2)


class TestFractals:
    def test_es_swing_2_2(self) -> None:
        h, lo = _hl(H)
        pd.testing.assert_frame_equal(fractals(h, lo), swing_points(h, lo, 2, 2))


class TestLastSwingLevels:
    def test_valores_a_mano(self) -> None:
        h, lo = _hl(H)
        lv = last_swing_levels(h, lo, 2, 2)
        # Antes de la barra 5 no hay swing high confirmado
        assert lv["last_high"].iloc[:5].isna().all()
        # Desde 5: último = 5.0 (pivote 3); desde 10: último = 6.0 (pivote 8), previo = 5.0
        assert lv["last_high"].iloc[5:10].tolist() == pytest.approx([5.0] * 5)
        assert lv["last_high_idx"].iloc[9] == 3
        assert lv["prev_high"].iloc[9] != lv["prev_high"].iloc[9]  # NaN
        assert lv["last_high"].iloc[10] == pytest.approx(6.0)
        assert lv["last_high_idx"].iloc[10] == 8
        assert lv["prev_high"].iloc[11] == pytest.approx(5.0)
        assert lv["prev_high_idx"].iloc[11] == 3
        assert lv["last_low"].iloc[8] == pytest.approx(0.5)
        assert lv["last_low_idx"].iloc[11] == 6
        assert lv["prev_low_idx"].iloc[11] == -1


class TestZigzag:
    def test_porcentaje_a_mano(self) -> None:
        # p = [100,102,104,103,101,99,100,102,104,106], umbral 3 %, high = low = p
        # t2: rango 104-100 >= 3 (3 % de 100), el mínimo es anterior -> low 100 (idx 0)
        # t5: 99 <= 104 - 3.12 -> high 104 (idx 2); t7: 102 >= 99 + 2.97 -> low 99 (idx 5)
        p = pd.Series([100.0, 102, 104, 103, 101, 99, 100, 102, 104, 106])
        zz = zigzag(p, p, threshold_pct=3.0)
        assert list(np.flatnonzero(zz["zz_low"].notna())) == [2, 7]
        assert zz["zz_low_idx"].iloc[2] == 0
        assert zz["zz_low"].iloc[7] == pytest.approx(99.0)
        assert zz["zz_low_idx"].iloc[7] == 5
        assert list(np.flatnonzero(zz["zz_high"].notna())) == [5]
        assert zz["zz_high"].iloc[5] == pytest.approx(104.0)
        assert zz["zz_high_idx"].iloc[5] == 2
        assert zz["direction"].tolist() == [0, 0, 1, 1, 1, -1, -1, 1, 1, 1]

    def test_barra_que_extiende_no_confirma_su_propia_reversion(self) -> None:
        # En tendencia alcista: la barra 3 hace nuevo máximo (110) y su low (90) cae
        # >3 % — orden intrabarra desconocido -> no confirma; lo hace la barra 4.
        h = pd.Series([100.0, 103, 105, 110, 104])
        lo = pd.Series([100.0, 103, 105, 90, 104])
        zz = zigzag(h, lo, threshold_pct=3.0)
        assert zz["zz_high"].iloc[3] != zz["zz_high"].iloc[3]  # NaN
        assert zz["zz_high"].iloc[4] == pytest.approx(110.0)
        assert zz["zz_high_idx"].iloc[4] == 3

    def test_modo_atr(self) -> None:
        # atr_period = 1 -> ATR_t = TR_t. Barras con high = low = close:
        # TR = |Δp|. p = [10, 12, 9]: t1 rango 2 >= 1*TR1=2 -> low 10 (idx 0);
        # t2: 9 <= 12 - TR2 (3) -> high 12 (idx 1).
        p = pd.Series([10.0, 12.0, 9.0])
        zz = zigzag(p, p, atr_mult=1.0, close=p, atr_period=1)
        assert zz["zz_low_idx"].iloc[1] == 0
        assert zz["zz_high_idx"].iloc[2] == 1

    def test_parametros_invalidos(self) -> None:
        p = pd.Series([1.0, 2.0])
        with pytest.raises(ValueError):
            zigzag(p, p)
        with pytest.raises(ValueError):
            zigzag(p, p, threshold_pct=1.0, atr_mult=1.0, close=p)
        with pytest.raises(ValueError):
            zigzag(p, p, threshold_pct=0.0)
        with pytest.raises(ValueError, match="close"):
            zigzag(p, p, atr_mult=2.0)

    def test_plana_y_corta(self) -> None:
        flat = pd.Series([3.0] * 10)
        zz = zigzag(flat, flat, threshold_pct=1.0)
        assert zz["zz_high"].isna().all() and zz["zz_low"].isna().all()
        assert (zz["direction"] == 0).all()
        assert len(zigzag(flat[:0], flat[:0], threshold_pct=1.0)) == 0
