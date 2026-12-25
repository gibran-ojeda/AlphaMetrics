"""Chandelier stop — extremos rodantes ± ATR, valores a mano."""
import pandas as pd
import pytest

from systems.chandelier import chandelier_stop

# Serie con TR=2 constante y máximos crecientes: h_t=100+t, l_t=98+t, c_t=99+t
N = 8
H = pd.Series([100.0 + t for t in range(N)])
L = pd.Series([98.0 + t for t in range(N)])
C = pd.Series([99.0 + t for t in range(N)])


class TestChandelier:
    def test_long_a_mano(self):
        # ATR(3)=2; max(high,3) en t = h_t → stop = h_t − 2·2 = 96+t
        stop = chandelier_stop(H, L, C, period=3, atr_mult=2.0, side="long")
        assert stop.iloc[4] == pytest.approx(100.0)
        assert stop.iloc[7] == pytest.approx(103.0)

    def test_short_a_mano(self):
        # min(low,3) en t = l_{t−2} = 96+t → stop = (96+t) + 4 = 100+t
        stop = chandelier_stop(H, L, C, period=3, atr_mult=2.0, side="short")
        assert stop.iloc[4] == pytest.approx(104.0)

    def test_warmup_nan(self):
        stop = chandelier_stop(H, L, C, period=3, side="long")
        assert stop.iloc[:3].isna().all()

    def test_side_invalido(self):
        with pytest.raises(ValueError, match="side"):
            chandelier_stop(H, L, C, side="sideways")
