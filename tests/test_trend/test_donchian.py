"""Canales de Donchian — rolling max/min a mano."""
import pandas as pd
import pytest

from core.types import DonchianResult
from trend.donchian import donchian


class TestDonchian:
    def test_valores_a_mano(self):
        high = pd.Series([1.0, 3.0, 2.0, 5.0])
        low = pd.Series([0.0, 2.0, 1.0, 4.0])
        res = donchian(high, low, period=2)
        assert isinstance(res, DonchianResult)
        assert res.upper.iloc[0] != res.upper.iloc[0]  # NaN (ventana incompleta)
        assert res.upper.tolist()[1:] == pytest.approx([3.0, 3.0, 5.0])
        assert res.lower.tolist()[1:] == pytest.approx([0.0, 1.0, 1.0])
        assert res.mid.iloc[3] == pytest.approx(3.0)  # (5+1)/2

    def test_incluye_barra_actual(self):
        # Convención documentada: la ventana incluye t; el breakout contra el
        # canal previo debe hacer shift(1) en el sitio de uso.
        high = pd.Series([1.0, 10.0])
        low = pd.Series([0.0, 9.0])
        res = donchian(high, low, period=2)
        assert res.upper.iloc[1] == pytest.approx(10.0)
