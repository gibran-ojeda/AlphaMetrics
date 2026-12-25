"""Cinta de medias, estado de la cinta y cruces de medias."""
import numpy as np
import pandas as pd
import pytest

from trend import ma_cross, ma_ribbon, ribbon_state, ribbon_width


class TestMaRibbon:
    def test_columnas_ordenadas_de_rapida_a_lenta(self):
        close = pd.Series(np.linspace(1.0, 50.0, 80))
        rib = ma_ribbon(close, periods=(21, 8, 13), kind="sma")
        assert list(rib.columns) == ["sma_8", "sma_13", "sma_21"]
        assert rib.index.equals(close.index)

    def test_sma_a_mano(self):
        # sma_2 = [_,1.5,2.5,3.5] ; sma_3 = [_,_,2,3]
        rib = ma_ribbon(pd.Series([1.0, 2.0, 3.0, 4.0]), periods=(2, 3), kind="sma")
        assert rib["sma_2"].iloc[1:].tolist() == pytest.approx([1.5, 2.5, 3.5])
        assert rib["sma_3"].iloc[2:].tolist() == pytest.approx([2.0, 3.0])

    @pytest.mark.parametrize("kind", ["ema", "sma", "wma", "hma", "dema", "tema", "zlema"])
    def test_todos_los_tipos_y_serie_corta_sin_lanzar(self, kind):
        rib = ma_ribbon(pd.Series([1.0, 2.0, 3.0]), periods=(8, 13), kind=kind)
        assert rib.shape == (3, 2)
        assert rib.isna().all().all()

    def test_sin_lookahead(self, sample_close):
        full = ma_ribbon(sample_close)
        cut = ma_ribbon(sample_close.iloc[:70])
        assert full.iloc[:70].to_numpy() == pytest.approx(cut.to_numpy(), nan_ok=True)

    def test_parametros_invalidos(self):
        s = pd.Series([1.0] * 10)
        with pytest.raises(ValueError, match="kind"):
            ma_ribbon(s, kind="foo")
        with pytest.raises(ValueError, match="at least two"):
            ma_ribbon(s, periods=(5,))
        with pytest.raises(ValueError, match="distinct"):
            ma_ribbon(s, periods=(5, 5))
        with pytest.raises(ValueError):
            ma_ribbon(s, periods=(0, 5))


class TestRibbonState:
    def test_valores_a_mano(self):
        rib = pd.DataFrame(
            {
                "a": [3.0, 1.0, 2.0, np.nan, 3.0],
                "b": [2.0, 2.0, 1.0, 2.0, 3.0],
                "c": [1.0, 3.0, 3.0, 1.0, 1.0],
            }
        )
        # fila0: 3>2>1 → +1 ; fila1: 1<2<3 → -1 ; fila2: 2>1 pero 1<3 → 0
        # fila3: NaN → 0 ; fila4: 3==3 (empate) → 0
        state = ribbon_state(rib)
        assert state.dtype == np.int8
        assert state.tolist() == [1, -1, 0, 0, 0]

    def test_tendencia_alcista_sostenida(self):
        close = pd.Series(np.linspace(1.0, 100.0, 120))
        state = ribbon_state(ma_ribbon(close))
        assert state.iloc[:54].eq(0).all()  # warm-up de la media de 55
        assert state.iloc[60:].eq(1).all()

    def test_tendencia_bajista_sostenida(self):
        close = pd.Series(np.linspace(100.0, 1.0, 120))
        assert ribbon_state(ma_ribbon(close)).iloc[60:].eq(-1).all()

    def test_una_columna_revienta(self):
        with pytest.raises(ValueError):
            ribbon_state(pd.DataFrame({"a": [1.0]}))


class TestRibbonWidth:
    def test_valores_a_mano(self):
        # fila0: max-min = 3-1 = 2 ; escala = media(1,2,3) = 2 → 1.0
        # con close=4 → 0.5
        rib = pd.DataFrame({"a": [1.0, 5.0], "b": [2.0, 5.0], "c": [3.0, 5.0]})
        assert ribbon_width(rib).tolist() == pytest.approx([1.0, 0.0])
        assert ribbon_width(rib, pd.Series([4.0, 5.0])).iloc[0] == pytest.approx(0.5)

    def test_nan_y_escala_cero(self):
        rib = pd.DataFrame({"a": [np.nan, 0.0], "b": [1.0, 0.0]})
        assert ribbon_width(rib).isna().all()


class TestMaCross:
    def test_valores_a_mano(self):
        fast = pd.Series([1.0, 2.0, 3.0, 2.0, 1.0])
        slow = pd.Series([2.0, 2.0, 2.0, 2.0, 2.0])
        # diff = [-1, 0, +1, 0, -1]
        # t=2: pasa de - (con toque 0 en medio) a + → +1 ; t=4: de + a - → -1
        res = ma_cross(fast, slow)
        assert res.dtype == np.int8
        assert res.tolist() == [0, 0, 1, 0, -1]

    def test_toque_que_vuelve_al_mismo_lado_no_es_cruce(self):
        fast = pd.Series([3.0, 2.0, 3.0])
        slow = pd.Series([2.0, 2.0, 2.0])
        assert ma_cross(fast, slow).tolist() == [0, 0, 0]

    def test_warmup_nan_no_genera_cruce(self):
        fast = pd.Series([np.nan, 1.0, 3.0])
        slow = pd.Series([np.nan, 2.0, 2.0])
        assert ma_cross(fast, slow).tolist() == [0, 0, 1]

    def test_nan_intermedio_reinicia_memoria(self):
        fast = pd.Series([1.0, np.nan, 3.0])
        slow = pd.Series([2.0, np.nan, 2.0])
        assert ma_cross(fast, slow).tolist() == [0, 0, 0]

    def test_sin_lookahead(self, sample_close):
        f = ma_ribbon(sample_close, (5, 20), "ema")
        full = ma_cross(f["ema_5"], f["ema_20"])
        cut = ma_cross(f["ema_5"].iloc[:60], f["ema_20"].iloc[:60])
        assert full.iloc[:60].tolist() == cut.tolist()
        assert full.abs().sum() > 0  # la serie sintética sí cruza

    def test_indices_desalineados_revienta(self):
        with pytest.raises(ValueError, match="index"):
            ma_cross(pd.Series([1.0, 2.0]), pd.Series([1.0, 2.0], index=[7, 8]))
