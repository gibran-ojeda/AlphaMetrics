"""Keltner Channels — valores a mano con TR constante y cierre constante."""
import pandas as pd
import pytest

from core.types import KeltnerResult
from volatility.keltner import keltner

# 8 barras: close=100, high=101, low=99 → TR=2 en todas (sin gaps),
# EMA(3)=100 (serie constante), ATR(3)=2 desde i=3 (semilla Wilder).
H = pd.Series([101.0] * 8)
L = pd.Series([99.0] * 8)
C = pd.Series([100.0] * 8)


class TestKeltner:
    def test_devuelve_keltner_result(self):
        assert isinstance(keltner(H, L, C, period=3), KeltnerResult)

    def test_bandas_a_mano(self):
        # upper = 100 + 1.5·2 = 103 ; lower = 97 desde que el ATR está caliente
        res = keltner(H, L, C, period=3, atr_mult=1.5)
        assert res.middle.iloc[4] == pytest.approx(100.0)
        assert res.upper.iloc[4] == pytest.approx(103.0)
        assert res.lower.iloc[4] == pytest.approx(97.0)

    def test_warmup_nan(self):
        # El ATR de Wilder deja NaN las primeras `period` barras → bandas NaN
        res = keltner(H, L, C, period=3)
        assert res.upper.iloc[:3].isna().all()
        assert res.lower.iloc[:3].isna().all()

    def test_orden_de_bandas(self):
        res = keltner(H, L, C, period=3)
        valid = ~res.upper.isna()
        assert (res.upper[valid] >= res.middle[valid]).all()
        assert (res.middle[valid] >= res.lower[valid]).all()
