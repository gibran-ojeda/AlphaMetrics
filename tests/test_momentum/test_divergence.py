"""Divergencias precio/oscilador: series construidas a mano y causalidad."""
import numpy as np
import pandas as pd
import pytest

from momentum import divergence
from core.rolling import pivot_positions
from trend.rsi import rsi

FLAGS = ["bullish_regular", "bearish_regular", "bullish_hidden", "bearish_hidden"]


def _s(values: list[float]) -> pd.Series:
    return pd.Series(values, dtype=float)


def _only(res: pd.DataFrame, name: str, t: int) -> None:
    """Exactamente `name` está activo, y solo en la barra t."""
    for col in FLAGS:
        expected = [i == t for i in range(len(res))] if col == name else [False] * len(res)
        assert res[col].tolist() == expected, col


class TestPivotes:
    def test_minimo_y_maximo_confirmados(self):
        # idx: 0  1  2  3  4  5  6  7  8
        x = np.array([10, 9, 8, 9, 10, 9, 7, 8, 9], dtype=float)
        assert pivot_positions(x, 2, 2, "low").tolist() == [2, 6]
        assert pivot_positions(x, 2, 2, "high").tolist() == [4]

    def test_meseta_da_un_solo_pivote(self):
        x = np.array([5, 4, 3, 3, 3, 4, 5], dtype=float)
        # El primer 3 (idx2) es el pivote: izquierda estricta, derecha no estricta
        assert pivot_positions(x, 2, 2, "low").tolist() == [2]

    def test_nan_en_la_ventana_descalifica(self):
        x = np.array([10, 9, np.nan, 9, 10, 9, 8, 9, 10], dtype=float)
        assert 2 not in pivot_positions(x, 2, 2, "low").tolist()

    def test_serie_corta_o_constante(self):
        assert pivot_positions(np.array([1.0, 2.0]), 2, 2, "low").size == 0
        assert pivot_positions(np.full(20, 3.0), 2, 2, "low").size == 0


class TestDivergenciaAMano:
    def test_alcista_regular(self):
        # Mínimos de precio en idx2 (8) y idx6 (7): precio hace mínimo más bajo.
        # Oscilador en esas barras: 20 -> 30 (mínimo más alto) => alcista regular.
        # El 2º pivote (idx6) se confirma 2 barras después: idx8.
        price = _s([10, 9, 8, 9, 10, 9, 7, 8, 9])
        osc = _s([50, 45, 20, 40, 60, 40, 30, 35, 40])
        res = divergence(price, osc, pivot_left=2, pivot_right=2)
        _only(res, "bullish_regular", 8)
        assert res["low_pivot_pos"].iloc[8] == 6
        assert res["low_prev_pivot_pos"].iloc[8] == 2
        assert res["low_pivot_pos"].drop(index=8).isna().all()

    def test_alcista_oculta(self):
        # Precio: mínimo más alto (8 -> 9); oscilador: mínimo más bajo (30 -> 20)
        price = _s([10, 9, 8, 9, 10, 10, 9, 10, 11])
        osc = _s([50, 45, 30, 40, 60, 40, 20, 35, 40])
        res = divergence(price, osc, pivot_left=2, pivot_right=2)
        _only(res, "bullish_hidden", 8)

    def test_bajista_regular(self):
        # Máximos de precio idx2 (2) y idx6 (3): máximo más alto; osc 70 -> 60
        price = _s([0, 1, 2, 1, 0, 1, 3, 2, 1])
        osc = _s([50, 60, 70, 60, 40, 50, 60, 55, 50])
        res = divergence(price, osc, pivot_left=2, pivot_right=2)
        _only(res, "bearish_regular", 8)
        assert res["high_pivot_pos"].iloc[8] == 6
        assert res["high_prev_pivot_pos"].iloc[8] == 2

    def test_bajista_oculta(self):
        # Máximos de precio idx2 (3) y idx6 (2): máximo más bajo; osc 60 -> 70
        price = _s([0, 1, 3, 1, 0, 1, 2, 1, 0])
        osc = _s([50, 55, 60, 55, 40, 50, 70, 55, 50])
        res = divergence(price, osc, pivot_left=2, pivot_right=2)
        _only(res, "bearish_hidden", 8)

    def test_sin_divergencia_si_confirman(self):
        # Precio mínimo más bajo y oscilador mínimo más bajo: no hay divergencia
        price = _s([10, 9, 8, 9, 10, 9, 7, 8, 9])
        osc = _s([50, 45, 30, 40, 60, 40, 20, 35, 40])
        res = divergence(price, osc, pivot_left=2, pivot_right=2)
        assert not res[FLAGS].any().any()

    def test_max_bars_limita_la_separacion(self):
        price = _s([10, 9, 8, 9, 10, 9, 7, 8, 9])
        osc = _s([50, 45, 20, 40, 60, 40, 30, 35, 40])
        # separación entre pivotes = 4 barras
        assert divergence(price, osc, 2, 2, max_bars=4)["bullish_regular"].any()
        assert not divergence(price, osc, 2, 2, max_bars=3)["bullish_regular"].any()

    def test_oscilador_nan_en_pivote_no_senala(self):
        price = _s([10, 9, 8, 9, 10, 9, 7, 8, 9])
        osc = _s([50, 45, np.nan, 40, 60, 40, 30, 35, 40])
        assert not divergence(price, osc, 2, 2)[FLAGS].any().any()

    def test_con_cvd_acumulado(self):
        # CVD = suma acumulada de delta de volumen: idx2=-5, idx6=-2 (mínimo más alto)
        price = _s([10, 9, 8, 9, 10, 9, 7, 8, 9])
        cvd = pd.Series(np.cumsum([0, -2, -3, 2, 3, -1, -1, 3, 1]), dtype=float)
        res = divergence(price, cvd, 2, 2)
        _only(res, "bullish_regular", 8)

    def test_mechas_con_high_y_low(self):
        # Los pivotes de mínimo se toman de `low`, los de máximo de `high`
        close = _s([9.5] * 9)
        low = _s([10, 9, 8, 9, 10, 9, 7, 8, 9])
        high = low + 1.0
        osc = _s([50, 45, 20, 40, 60, 40, 30, 35, 40])
        res = divergence(close, osc, 2, 2, high=high, low=low)
        assert res["bullish_regular"].iloc[8]

    @pytest.mark.parametrize(
        "kwargs",
        [{"pivot_left": 0}, {"pivot_right": 0}, {"max_bars": 0}, {"pivot_left": 1.5}],
    )
    def test_parametros_invalidos(self, kwargs):
        s = _s([1, 2, 3, 2, 1])
        with pytest.raises(ValueError):
            divergence(s, s, **kwargs)

    def test_indices_desalineados(self):
        a = _s([1, 2, 3])
        b = pd.Series([1.0, 2.0, 3.0], index=[7, 8, 9])
        with pytest.raises(ValueError, match="index"):
            divergence(a, b)

    def test_serie_corta_y_vacia(self):
        res = divergence(_s([1, 2, 3]), _s([1, 2, 3]))
        assert len(res) == 3 and not res[FLAGS].any().any()
        assert len(divergence(_s([]), _s([]))) == 0

    def test_tipos_y_forma(self):
        price = _s([10, 9, 8, 9, 10, 9, 7, 8, 9])
        res = divergence(price, price * 0 + 1, 2, 2)
        assert list(res[FLAGS].dtypes.unique()) == [np.dtype(bool)]
        assert res.index.equals(price.index)


class TestCausalidad:
    def _random_case(self) -> tuple[pd.Series, pd.Series]:
        rng = np.random.default_rng(11)
        price = pd.Series(100 + np.cumsum(rng.standard_normal(400)))
        return price, rsi(price, 14)

    def test_sin_lookahead_prefijos(self):
        price, osc = self._random_case()
        full = divergence(price, osc, 3, 3, 60)
        assert full[FLAGS].to_numpy().sum() > 3  # el caso ejercita señales reales
        for cut in range(40, 400, 7):
            part = divergence(price.iloc[:cut], osc.iloc[:cut], 3, 3, 60)
            pd.testing.assert_frame_equal(part, full.iloc[:cut], check_exact=True)

    def test_senal_aparece_solo_en_confirmacion(self):
        price = _s([10, 9, 8, 9, 10, 9, 7, 8, 9])
        osc = _s([50, 45, 20, 40, 60, 40, 30, 35, 40])
        # Con una barra menos el segundo pivote aún no está confirmado
        part = divergence(price.iloc[:8], osc.iloc[:8], 2, 2)
        assert not part[FLAGS].any().any()
        # Cambiar el futuro (idx>=9) no altera nada de lo ya publicado
        price2 = pd.concat([price, _s([1.0, 1.0])], ignore_index=True)
        osc2 = pd.concat([osc, _s([99.0, 99.0])], ignore_index=True)
        res2 = divergence(price2, osc2, 2, 2)
        assert res2["bullish_regular"].iloc[:9].tolist() == [False] * 8 + [True]

    def test_rendimiento_100k_barras(self):
        rng = np.random.default_rng(0)
        price = pd.Series(100 + np.cumsum(rng.standard_normal(100_000)))
        osc = pd.Series(rng.standard_normal(100_000))
        res = divergence(price, osc, 3, 3, 60)
        assert len(res) == 100_000
