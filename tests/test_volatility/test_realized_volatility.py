"""Volatilidad realizada (close-to-close y estimadores de rango) — valores a mano."""
import math

import numpy as np
import pandas as pd
import pytest

from volatility import (
    garman_klass,
    parkinson,
    periods_per_year_for,
    realized_volatility,
    rogers_satchell,
    yang_zhang,
)

E = math.e
LN2 = math.log(2.0)


def _const_bar(n: int, o: float, h: float, lo: float, c: float) -> tuple[pd.Series, ...]:
    return tuple(pd.Series([v] * n, dtype=float) for v in (o, h, lo, c))


class TestPeriodsPerYearFor:
    def test_cripto_5m(self):
        # 365 días · 1440 min / 5 min = 105 120 barras/año
        assert periods_per_year_for(5) == pytest.approx(105_120.0)

    def test_acciones_1m(self):
        # 252 · 390 / 1 = 98 280
        assert periods_per_year_for(1, 390, 252) == pytest.approx(98_280.0)

    def test_una_hora(self):
        assert periods_per_year_for(60) == pytest.approx(8_760.0)

    @pytest.mark.parametrize("args", [(0,), (-5,), (5, 0), (5, 1440, 0), (float("nan"),)])
    def test_invalidos(self, args):
        with pytest.raises(ValueError):
            periods_per_year_for(*args)


class TestRealizedVolatility:
    def test_valor_a_mano(self):
        # close = [1, e, 1, e] → log-returns = [nan, 1, -1, 1]
        # ventana 3 en i=3: valores [1,-1,1], media 1/3, Σ(x-m)² = 4/9+16/9+4/9 = 24/9
        # var(ddof=1) = (24/9)/2 = 4/3 ; periods_per_year=4 → vol = sqrt(4/3)·2
        c = pd.Series([1.0, E, 1.0, E])
        out = realized_volatility(c, window=3, periods_per_year=4)
        assert out.iloc[:3].isna().all()
        assert out.iloc[3] == pytest.approx(2.0 * math.sqrt(4.0 / 3.0))

    def test_precio_plano_da_cero(self):
        out = realized_volatility(pd.Series([5.0] * 6), 3, 100)
        assert out.iloc[3:].tolist() == pytest.approx([0.0] * 3)

    def test_precio_no_positivo_da_nan_sin_inf(self):
        out = realized_volatility(pd.Series([5.0, 0.0, 5.0, 5.0, 5.0, 5.0]), 2, 100)
        assert not np.isinf(out.to_numpy()).any()

    def test_periods_per_year_es_obligatorio(self):
        with pytest.raises(TypeError):
            realized_volatility(pd.Series([1.0, 2.0, 3.0]), 2)  # type: ignore[call-arg]

    def test_sin_lookahead(self, intraday_ohlc):
        c = intraday_ohlc["close"]
        full = realized_volatility(c, 20, 105_120)
        cut = realized_volatility(c[:200], 20, 105_120)
        pd.testing.assert_series_equal(full.iloc[:200], cut)

    def test_serie_corta_da_nan(self):
        out = realized_volatility(pd.Series([1.0, 2.0]), 5, 100)
        assert out.isna().all()

    @pytest.mark.parametrize("window,ppy", [(1, 100), (0, 100), (3, 0), (3, -1), (3, float("inf"))])
    def test_parametros_invalidos(self, window, ppy):
        with pytest.raises(ValueError):
            realized_volatility(pd.Series([1.0, 2.0, 3.0, 4.0]), window, ppy)


class TestParkinson:
    def test_valor_a_mano(self):
        # H/L = e → ln(H/L)² = 1 ; var = 1/(4 ln2) ; ppy=4 → vol = 2/sqrt(4 ln2)
        _, h, lo, _ = _const_bar(3, 1.0, E, 1.0, 1.0)
        out = parkinson(h, lo, window=2, periods_per_year=4)
        assert out.iloc[0] != out.iloc[0]  # NaN en el warm-up
        assert out.iloc[1:].tolist() == pytest.approx([2.0 / math.sqrt(4.0 * LN2)] * 2)

    def test_rango_cero_da_cero_no_inf(self):
        s = pd.Series([10.0] * 5)
        out = parkinson(s, s, 3, 100)
        assert out.iloc[2:].tolist() == pytest.approx([0.0] * 3)
        assert not np.isinf(out.to_numpy()).any()

    def test_sin_lookahead(self, intraday_ohlc):
        d = intraday_ohlc
        full = parkinson(d["high"], d["low"], 20, 105_120)
        cut = parkinson(d["high"][:200], d["low"][:200], 20, 105_120)
        pd.testing.assert_series_equal(full.iloc[:200], cut)

    def test_ventana_invalida(self):
        s = pd.Series([1.0, 2.0])
        with pytest.raises(ValueError):
            parkinson(s, s, 0, 100)
        with pytest.raises(ValueError):
            parkinson(s, s, 2, 0)

    def test_indices_desalineados(self):
        with pytest.raises(ValueError, match="same index"):
            parkinson(pd.Series([2.0, 2.0]), pd.Series([1.0, 1.0], index=[3, 4]), 2, 10)


class TestGarmanKlass:
    def test_valor_a_mano_open_igual_close(self):
        # ln(H/L)=1, ln(C/O)=0 → término = 0.5 ; ppy=2 → vol = sqrt(0.5·2) = 1
        o, h, lo, c = _const_bar(3, 1.5, E, 1.0, 1.5)
        out = garman_klass(o, h, lo, c, 2, 2)
        assert out.iloc[1:].tolist() == pytest.approx([1.0, 1.0])

    def test_valor_a_mano_con_cuerpo(self):
        # O=1, C=e, H=e, L=1: ln(H/L)=1, ln(C/O)=1 → 0.5 - (2 ln2 - 1) = 1.5 - 2 ln2
        o, h, lo, c = _const_bar(2, 1.0, E, 1.0, E)
        out = garman_klass(o, h, lo, c, 1, 1)
        assert out.iloc[0] == pytest.approx(math.sqrt(1.5 - 2.0 * LN2))

    def test_rango_cero_da_cero(self):
        o, h, lo, c = _const_bar(5, 10.0, 10.0, 10.0, 10.0)
        out = garman_klass(o, h, lo, c, 3, 100)
        assert out.iloc[2:].tolist() == pytest.approx([0.0] * 3)

    def test_sin_lookahead(self, intraday_ohlc):
        d = intraday_ohlc
        args = (d["open"], d["high"], d["low"], d["close"])
        full = garman_klass(*args, 20, 105_120)
        cut = garman_klass(*(a[:200] for a in args), 20, 105_120)
        pd.testing.assert_series_equal(full.iloc[:200], cut)

    def test_parametros_invalidos(self):
        o, h, lo, c = _const_bar(3, 1.0, 2.0, 1.0, 1.5)
        with pytest.raises(ValueError):
            garman_klass(o, h, lo, c, 0, 10)
        with pytest.raises(ValueError):
            garman_klass(o, h, lo, c, 2, -1)


class TestRogersSatchell:
    def test_valor_a_mano(self):
        # L=1, H=e², O=C=e: ln(H/C)=1, ln(H/O)=1 → 1 ; ln(L/C)=-1, ln(L/O)=-1 → 1
        # término = 2 ; ppy=1 → vol = sqrt(2)
        o, h, lo, c = _const_bar(3, E, E**2, 1.0, E)
        out = rogers_satchell(o, h, lo, c, 2, 1)
        assert out.iloc[1:].tolist() == pytest.approx([math.sqrt(2.0)] * 2)

    def test_rango_cero_da_cero(self):
        o, h, lo, c = _const_bar(4, 7.0, 7.0, 7.0, 7.0)
        out = rogers_satchell(o, h, lo, c, 2, 100)
        assert out.iloc[1:].tolist() == pytest.approx([0.0] * 3)

    def test_sin_lookahead(self, intraday_ohlc):
        d = intraday_ohlc
        args = (d["open"], d["high"], d["low"], d["close"])
        full = rogers_satchell(*args, 20, 105_120)
        cut = rogers_satchell(*(a[:200] for a in args), 20, 105_120)
        pd.testing.assert_series_equal(full.iloc[:200], cut)

    def test_precio_no_positivo_da_nan(self):
        o, h, lo, c = _const_bar(3, 1.0, 2.0, 0.0, 1.5)
        out = rogers_satchell(o, h, lo, c, 1, 10)
        assert out.isna().all()


class TestYangZhang:
    def test_valor_a_mano_solo_rs(self):
        # O=C=e, H=e², L=1 constantes: overnight=0, ln(C/O)=0 → var_o=var_c=0, RS=2.
        # window=2: k = 0.34/(1.34 + 3/1) ; vol(ppy=1) = sqrt((1-k)·2)
        o, h, lo, c = _const_bar(4, E, E**2, 1.0, E)
        out = yang_zhang(o, h, lo, c, 2, 1)
        k = 0.34 / (1.34 + 3.0)
        assert out.iloc[:2].isna().all()  # el término nocturno necesita el cierre previo
        assert out.iloc[2:].tolist() == pytest.approx([math.sqrt(2.0 * (1.0 - k))] * 2)

    def test_valor_a_mano_solo_nocturno(self):
        # Velas planas (O=H=L=C) con cierres [1, e, 1]: overnight = ln(C_t/C_{t-1}) = [nan, 1, -1]
        # window=2 en i=2: valores [1,-1] → var(ddof=1) = 2 ; var_c = 0 ; RS = 0 → sqrt(2)
        c = pd.Series([1.0, E, 1.0])
        out = yang_zhang(c, c, c, c, 2, 1)
        assert out.iloc[2] == pytest.approx(math.sqrt(2.0))

    def test_rango_cero_y_sin_gaps_da_cero(self):
        o, h, lo, c = _const_bar(6, 10.0, 10.0, 10.0, 10.0)
        out = yang_zhang(o, h, lo, c, 3, 100)
        assert out.iloc[3:].tolist() == pytest.approx([0.0] * 3)
        assert not np.isinf(out.to_numpy()).any()

    def test_sin_lookahead(self, intraday_ohlc):
        d = intraday_ohlc
        args = (d["open"], d["high"], d["low"], d["close"])
        full = yang_zhang(*args, 20, 105_120)
        cut = yang_zhang(*(a[:200] for a in args), 20, 105_120)
        pd.testing.assert_series_equal(full.iloc[:200], cut)

    def test_serie_corta_da_nan(self):
        o, h, lo, c = _const_bar(2, 1.0, 2.0, 1.0, 1.5)
        assert yang_zhang(o, h, lo, c, 5, 10).isna().all()

    def test_ventana_minima_2(self):
        o, h, lo, c = _const_bar(4, 1.0, 2.0, 1.0, 1.5)
        with pytest.raises(ValueError):
            yang_zhang(o, h, lo, c, 1, 10)

    def test_valores_positivos_y_finitos(self, intraday_ohlc):
        d = intraday_ohlc
        out = yang_zhang(d["open"], d["high"], d["low"], d["close"], 20, 105_120).dropna()
        assert len(out) > 0 and (out > 0).all() and np.isfinite(out).all()
