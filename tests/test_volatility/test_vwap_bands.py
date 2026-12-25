"""VWAP anclado con bandas σ ponderadas por volumen — valores a mano."""
import numpy as np
import pandas as pd
import pytest

from core.types import VwapBandsResult
from volatility.vwap_bands import vwap_bands


def _flat(prices: list[float]) -> tuple[pd.Series, pd.Series, pd.Series]:
    """high=low=close=p ⇒ typical price = p exacto (facilita la mano)."""
    s = pd.Series(prices, dtype=float)
    return s, s, s


class TestVwapBands:
    def test_valores_a_mano_con_reset(self):
        # Grupo 1: p=[10,12] v=[1,3] → vwap=[10, 11.5], σ₁=sqrt(0.75)
        #   σ² = (1·(10−11.5)² + 3·(12−11.5)²)/4 = (2.25+0.75)/4 = 0.75
        # Grupo 2 (reset): p=[20,22] v=[2,2] → vwap=[20, 21], σ=[0, 1]
        h, lo, c = _flat([10.0, 12.0, 20.0, 22.0])
        v = pd.Series([1.0, 3.0, 2.0, 2.0])
        anchor = pd.Series([True, False, True, False])
        res = vwap_bands(h, lo, c, v, anchor, ks=(2.0,))
        assert isinstance(res, VwapBandsResult)
        assert res.vwap.tolist() == pytest.approx([10.0, 11.5, 20.0, 21.0])
        assert res.sigma.iloc[0] == pytest.approx(0.0)
        assert res.sigma.iloc[1] == pytest.approx(np.sqrt(0.75))
        assert res.sigma.iloc[2] == pytest.approx(0.0)  # el ancla reinicia acumulados
        assert res.sigma.iloc[3] == pytest.approx(1.0)
        assert res.upper["2.0"].iloc[3] == pytest.approx(23.0)
        assert res.lower["2.0"].iloc[3] == pytest.approx(19.0)

    def test_volumen_cero_da_nan(self):
        h, lo, c = _flat([10.0, 12.0])
        v = pd.Series([0.0, 0.0])
        anchor = pd.Series([True, False])
        res = vwap_bands(h, lo, c, v, anchor)
        assert res.vwap.isna().all()

    def test_sin_lookahead(self):
        # El valor en t no cambia al añadir barras futuras (acumulado causal)
        h, lo, c = _flat([10.0, 12.0, 11.0, 13.0])
        v = pd.Series([1.0, 2.0, 1.0, 5.0])
        anchor = pd.Series([True, False, False, False])
        full = vwap_bands(h, lo, c, v, anchor)
        cut = vwap_bands(h[:3], lo[:3], c[:3], v[:3], anchor[:3])
        assert full.vwap.iloc[:3].tolist() == pytest.approx(cut.vwap.tolist())
        assert full.sigma.iloc[:3].tolist() == pytest.approx(cut.sigma.tolist())

    def test_indice_desalineado_revienta(self):
        h, lo, c = _flat([10.0, 12.0])
        v = pd.Series([1.0, 1.0])
        anchor = pd.Series([True, False], index=[5, 6])
        with pytest.raises(ValueError, match="anchor index"):
            vwap_bands(h, lo, c, v, anchor)
