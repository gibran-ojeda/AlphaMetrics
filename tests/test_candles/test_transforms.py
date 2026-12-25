"""Heikin-Ashi y anatomía de la vela — valores a mano."""

import numpy as np
import pandas as pd
import pytest

from candles import (
    body,
    body_ratio,
    candle_range,
    heikin_ashi,
    lower_wick,
    upper_wick,
)


def _s(values: list[float]) -> pd.Series:
    return pd.Series(values, dtype=float)


class TestHeikinAshi:
    def test_valores_a_mano(self):
        # O=[10,11,12] H=[12,13,14] L=[9,10,11] C=[11,12,13]
        # ha_close = (O+H+L+C)/4 = [10.5, 11.5, 12.5]
        # ha_open[0] = (10+11)/2 = 10.5 ; ha_open[1] = (10.5+10.5)/2 = 10.5
        # ha_open[2] = (ha_open[1]+ha_close[1])/2 = (10.5+11.5)/2 = 11.0
        # ha_high = max(H, ha_open, ha_close) = H ; ha_low = min(L, ...) = L
        ha = heikin_ashi(_s([10, 11, 12]), _s([12, 13, 14]), _s([9, 10, 11]), _s([11, 12, 13]))
        assert list(ha.columns) == ["ha_open", "ha_high", "ha_low", "ha_close"]
        assert ha["ha_close"].tolist() == pytest.approx([10.5, 11.5, 12.5])
        assert ha["ha_open"].tolist() == pytest.approx([10.5, 10.5, 11.0])
        assert ha["ha_high"].tolist() == pytest.approx([12.0, 13.0, 14.0])
        assert ha["ha_low"].tolist() == pytest.approx([9.0, 10.0, 11.0])
        assert ha.dtypes.eq("float64").all()

    def test_ha_high_low_envuelven_ha_open_y_close(self):
        # O=10 H=10.2 L=9.8 C=10.1 → ha_close=10.025; ha_open=10.05 → ambos dentro de [L,H]
        # segunda barra con ha_open alto: fuerza ha_high = ha_open si supera H
        o, h, lo, c = _s([10.0, 10.0]), _s([10.2, 10.0]), _s([9.8, 10.0]), _s([10.1, 10.0])
        ha = heikin_ashi(o, h, lo, c)
        # barra 1: ha_open = (10.05+10.025)/2 = 10.0375 > H=10 → ha_high = 10.0375
        assert ha["ha_high"].iloc[1] == pytest.approx(10.0375)
        assert ha["ha_low"].iloc[1] == pytest.approx(10.0)

    def test_nan_reinicia_la_recursion(self):
        # La barra 1 es NaN; en la 2 se re-siembra con (O+C)/2 = (12+13)/2 = 12.5
        ha = heikin_ashi(
            _s([10, np.nan, 12]), _s([12, np.nan, 14]), _s([9, np.nan, 11]), _s([11, np.nan, 13])
        )
        assert np.isnan(ha.iloc[1]).all()
        assert ha["ha_open"].iloc[2] == pytest.approx(12.5)
        assert ha["ha_close"].iloc[2] == pytest.approx(12.5)

    def test_sin_lookahead(self):
        rng = np.random.default_rng(1)
        c = pd.Series(100 + np.cumsum(rng.normal(size=80)))
        o = c.shift(1).fillna(c.iloc[0])
        h = np.maximum(o, c) + 0.3
        lo = np.minimum(o, c) - 0.3
        full = heikin_ashi(o, h, lo, c)
        part = heikin_ashi(o[:50], h[:50], lo[:50], c[:50])
        pd.testing.assert_frame_equal(full.iloc[:50], part)

    def test_serie_vacia_y_rango_cero(self):
        empty = pd.Series([], dtype=float)
        assert len(heikin_ashi(empty, empty, empty, empty)) == 0
        flat = _s([5, 5, 5])
        ha = heikin_ashi(flat, flat, flat, flat)
        assert ha.to_numpy().tolist() == [[5.0] * 4] * 3

    def test_indices_desalineados_revientan(self):
        a = _s([1, 2])
        b = pd.Series([1.0, 2.0], index=[5, 6])
        with pytest.raises(ValueError, match="index"):
            heikin_ashi(a, a, a, b)
        with pytest.raises(TypeError):
            heikin_ashi(a, a, a, [1.0, 2.0])  # type: ignore[arg-type]


class TestAnatomia:
    def test_valores_a_mano(self):
        # Vela alcista O=10 H=15 L=8 C=12: cuerpo 2, mecha sup 15-12=3, mecha inf 10-8=2, rango 7
        o, h, lo, c = _s([10.0, 12.0]), _s([15.0, 15.0]), _s([8.0, 8.0]), _s([12.0, 10.0])
        assert body(o, c).tolist() == pytest.approx([2.0, 2.0])
        assert upper_wick(o, h, c).tolist() == pytest.approx([3.0, 3.0])
        assert lower_wick(o, lo, c).tolist() == pytest.approx([2.0, 2.0])
        assert candle_range(h, lo).tolist() == pytest.approx([7.0, 7.0])
        assert body_ratio(o, h, lo, c).tolist() == pytest.approx([2 / 7, 2 / 7])

    def test_rango_cero_da_nan_sin_lanzar(self):
        flat = _s([5.0, 5.0])
        assert body(flat, flat).tolist() == [0.0, 0.0]
        assert upper_wick(flat, flat, flat).tolist() == [0.0, 0.0]
        assert candle_range(flat, flat).tolist() == [0.0, 0.0]
        r = body_ratio(flat, flat, flat, flat)
        assert r.isna().all()
        assert not np.isinf(r).any()

    def test_nan_propaga(self):
        s = _s([np.nan, 1.0])
        assert np.isnan(body(s, s).iloc[0])
        assert np.isnan(body_ratio(s, s, s, s).iloc[0])
