"""Helpers internos: ATR de Wilder sobre ndarray y búsqueda de primera mitigación."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from core.smoothing import atr_values
from structure._common import first_at_or_below
from volatility.atr import atr


class TestWilderAtr:
    def test_igual_que_volatility_atr_en_datos_limpios(self, ohlc: pd.DataFrame) -> None:
        ref = atr(ohlc.high, ohlc.low, ohlc.close, 14).to_numpy()
        mine = atr_values(
            ohlc.high.to_numpy(), ohlc.low.to_numpy(), ohlc.close.to_numpy(), 14
        )
        np.testing.assert_allclose(mine, ref, rtol=1e-12, equal_nan=True)

    def test_serie_corta_da_nan_sin_lanzar(self) -> None:
        x = np.array([1.0, 2.0, 3.0])
        assert np.isnan(atr_values(x, x, x, 14)).all()

    def test_nan_intermedio_arrastra_el_valor_previo(self) -> None:
        h = np.array([2.0, 3.0, np.nan, 4.0])
        lo = h - 1.0
        out = atr_values(h, lo, h - 0.5, 1)
        assert np.isfinite(out[1:]).all()
        assert out[2] == pytest.approx(out[1])


class TestFirstAtOrBelow:
    def test_contra_fuerza_bruta(self) -> None:
        rng = np.random.default_rng(3)
        for n in (1, 2, 7, 64, 257):
            values = rng.normal(size=n)
            values[rng.random(n) < 0.1] = np.nan
            starts = rng.integers(0, n + 2, size=50).astype(np.int64)
            thr = rng.normal(size=50) - 0.5
            got = first_at_or_below(values, starts, thr)
            for s, t, g in zip(starts, thr, got, strict=True):
                hits = [i for i in range(s, n) if not np.isnan(values[i]) and values[i] <= t]
                assert g == (hits[0] if hits else -1)

    def test_vacios(self) -> None:
        empty_i = np.array([], dtype=np.int64)
        assert first_at_or_below(np.array([]), empty_i, np.array([])).size == 0
        out = first_at_or_below(np.array([]), np.array([0], dtype=np.int64), np.array([1.0]))
        assert out.tolist() == [-1]
