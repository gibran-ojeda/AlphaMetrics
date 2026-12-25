"""crossover / crossunder / threshold_cross."""
import numpy as np
import pandas as pd
import pytest

from momentum import crossover, crossunder, threshold_cross


def _s(values: list[float]) -> pd.Series:
    return pd.Series(values, dtype=float)


class TestCrossover:
    def test_contra_escalar_a_mano(self):
        # a=[1,2,3,2,1] vs 2: idx2 (3>2 y 2<=2) cruza al alza; idx3 no (2>2 falso)
        out = crossover(_s([1, 2, 3, 2, 1]), 2.0)
        assert out.dtype == bool
        assert out.tolist() == [False, False, True, False, False]

    def test_entre_series(self):
        a = _s([1, 2, 4, 3])
        b = _s([2, 2, 3, 3])
        # idx2: 4>3 y 2<=2 -> True ; idx3: 3>3 falso
        assert crossover(a, b).tolist() == [False, False, True, False]

    def test_escalar_a_la_izquierda(self):
        # 2 cruza al alza una serie que baja: (2 > b_t) y (2 <= b_{t-1})
        out = crossover(2.0, _s([3, 3, 1, 1]))
        assert out.tolist() == [False, False, True, False]

    def test_nan_es_false(self):
        out = crossover(_s([1, np.nan, 3, 1, 3]), 2.0)
        assert out.tolist() == [False, False, False, False, True]

    def test_sin_lookahead(self):
        a = _s([1, 3, 1, 3, 1, 3])
        full = crossover(a, 2.0)
        for k in range(1, 6):
            assert crossover(a.iloc[:k], 2.0).tolist() == full.iloc[:k].tolist()

    def test_dos_escalares(self):
        with pytest.raises(TypeError):
            crossover(1.0, 2.0)

    def test_indices_distintos(self):
        with pytest.raises(ValueError, match="index"):
            crossover(_s([1, 2]), pd.Series([1.0, 2.0], index=[5, 6]))

    def test_vacia_y_un_elemento(self):
        assert len(crossover(_s([]), 1.0)) == 0
        assert crossover(_s([5]), 1.0).tolist() == [False]


class TestCrossunder:
    def test_contra_escalar_a_mano(self):
        # idx4: 1<2 y 2>=2 -> True ; idx3: 2<2 falso
        out = crossunder(_s([1, 2, 3, 2, 1]), 2.0)
        assert out.tolist() == [False, False, False, False, True]

    def test_toque_exacto_y_salida(self):
        # a baja hasta igualar (no cruza), luego baja de verdad
        out = crossunder(_s([3, 2, 1]), 2.0)
        assert out.tolist() == [False, False, True]

    def test_entre_series(self):
        a = _s([4, 3, 1])
        b = _s([3, 3, 2])
        assert crossunder(a, b).tolist() == [False, False, True]


class TestThresholdCross:
    def test_direcciones(self):
        x = _s([25, 35, 75, 65, 25])
        assert threshold_cross(x, 30, "up").tolist() == [False, True, False, False, False]
        assert threshold_cross(x, 70, "down").tolist() == [False, False, False, True, False]
        both = threshold_cross(x, 50, "both")
        assert both.tolist() == [False, False, True, False, True]

    def test_default_es_up(self):
        x = _s([25, 35])
        assert threshold_cross(x, 30).tolist() == [False, True]

    def test_nivel_serie(self):
        x = _s([1, 3, 5])
        lvl = _s([2, 2, 4])
        assert threshold_cross(x, lvl, "up").tolist() == [False, True, False]

    def test_direccion_invalida(self):
        with pytest.raises(ValueError, match="direction"):
            threshold_cross(_s([1, 2]), 1.5, "sideways")  # type: ignore[arg-type]
