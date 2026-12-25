"""VWAP anclado con fuente de precio seleccionable — valores a mano."""
import numpy as np
import pandas as pd
import pytest

from volatility.vwap_bands import vwap_bands
from volume import anchored_vwap, anchored_vwap_from

IDX = pd.date_range("2026-01-01 00:00", periods=4, freq="1min")
P = pd.Series([10.0, 12.0, 20.0, 22.0], index=IDX)  # high=low=close=p
V = pd.Series([1.0, 3.0, 2.0, 2.0], index=IDX)


class TestAnchoredVwap:
    def test_valores_a_mano(self):
        # ancla en la barra 1: [NaN, 12, (36+40)/5 = 15.2, (36+40+44)/7]
        anchor = pd.Series([False, True, False, False], index=IDX)
        res = anchored_vwap(P, P, P, V, anchor)
        assert res.tolist() == pytest.approx([np.nan, 12.0, 15.2, 120.0 / 7.0], nan_ok=True)

    def test_fuentes_de_precio(self):
        # H=12, L=6, C=12, O=6 → hlc3 = 10, hl2 = 9, close = 12, ohlc4 = 9
        one = pd.Series([True])
        h, lo, c, o, v = (pd.Series([x]) for x in (12.0, 6.0, 12.0, 6.0, 5.0))
        assert anchored_vwap(h, lo, c, v, one).iloc[0] == pytest.approx(10.0)
        assert anchored_vwap(h, lo, c, v, one, source="hl2").iloc[0] == pytest.approx(9.0)
        assert anchored_vwap(h, lo, c, v, one, source="close").iloc[0] == pytest.approx(12.0)
        res = anchored_vwap(h, lo, c, v, one, source="ohlc4", open_=o)
        assert res.iloc[0] == pytest.approx(9.0)

    def test_coincide_con_vwap_bands_tras_el_ancla(self):
        rng = np.random.default_rng(6)
        c = pd.Series(100 + np.cumsum(rng.normal(0, 1, 30)))
        h, lo = c + 1, c - 1
        v = pd.Series(rng.uniform(1, 5, 30))
        anchor = pd.Series(np.arange(30) % 10 == 0)
        ref = vwap_bands(h, lo, c, v, anchor).vwap
        assert anchored_vwap(h, lo, c, v, anchor).tolist() == pytest.approx(ref.tolist())

    def test_volumen_cero_da_nan(self):
        anchor = pd.Series([True, False, False, False], index=IDX)
        res = anchored_vwap(P, P, P, V * 0.0, anchor)
        assert res.isna().all()

    def test_sin_lookahead(self):
        anchor = pd.Series([True, False, True, False], index=IDX)
        full = anchored_vwap(P, P, P, V, anchor)
        cut = anchored_vwap(P[:3], P[:3], P[:3], V[:3], anchor[:3])
        assert full.iloc[:3].tolist() == pytest.approx(cut.tolist(), nan_ok=True)

    def test_errores(self):
        anchor = pd.Series([True, False, False, False], index=IDX)
        with pytest.raises(ValueError, match="source"):
            anchored_vwap(P, P, P, V, anchor, source="vwap")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="open_"):
            anchored_vwap(P, P, P, V, anchor, source="ohlc4")
        with pytest.raises(ValueError, match="anchor index"):
            anchored_vwap(P, P, P, V, pd.Series([True] * 4))


class TestAnchoredVwapFrom:
    def test_instante_exacto(self):
        res = anchored_vwap_from(P, P, P, V, IDX[1])
        assert res.tolist() == pytest.approx([np.nan, 12.0, 15.2, 120.0 / 7.0], nan_ok=True)

    def test_instante_entre_barras_usa_la_siguiente(self):
        res = anchored_vwap_from(P, P, P, V, IDX[1] + pd.Timedelta(seconds=30))
        # ancla en la barra 2: [NaN, NaN, 20, (40+44)/4 = 21]
        assert res.tolist() == pytest.approx([np.nan, np.nan, 20.0, 21.0], nan_ok=True)

    def test_instante_posterior_todo_nan(self):
        res = anchored_vwap_from(P, P, P, V, IDX[-1] + pd.Timedelta(minutes=5))
        assert res.isna().all()

    def test_indice_no_ordenado_revienta(self):
        idx = IDX[::-1]
        p = pd.Series(P.to_numpy(), index=idx)
        with pytest.raises(ValueError, match="monotonic"):
            anchored_vwap_from(p, p, p, pd.Series(V.to_numpy(), index=idx), IDX[1])
