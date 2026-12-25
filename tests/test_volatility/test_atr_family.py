"""NATR, bandas ATR, percentil de ATR y régimen de volatilidad — valores a mano."""
import numpy as np
import pandas as pd
import pytest

from volatility import (
    AtrBandsResult,
    atr_bands,
    atr_percentile,
    natr,
    volatility_regime,
)

# 8 barras: close=100, high=101, low=99 → TR=2 en todas (sin gaps);
# ATR(3) de Wilder = 2 desde i=3 (semilla = media de TR[1..3]).
H = pd.Series([101.0] * 8)
L = pd.Series([99.0] * 8)
C = pd.Series([100.0] * 8)


def _ohlc_from_ranges(ranges: list[float]) -> tuple[pd.Series, pd.Series, pd.Series]:
    """close=100 fijo, high=100+r/2, low=100-r/2 ⇒ TR=r (|H-PC|=r/2 < r)."""
    r = pd.Series(ranges, dtype=float)
    return 100.0 + r / 2.0, 100.0 - r / 2.0, pd.Series(100.0, index=r.index)


class TestNatr:
    def test_valor_a_mano(self):
        # ATR=2, close=100 → NATR = 100·2/100 = 2 %
        out = natr(H, L, C, period=3)
        assert out.iloc[3:].tolist() == pytest.approx([2.0] * 5)

    def test_warmup_nan(self):
        out = natr(H, L, C, period=3)
        assert out.iloc[:3].isna().all()

    def test_close_cero_da_nan_no_inf(self):
        c = pd.Series([100.0, 100.0, 100.0, 100.0, 0.0, 100.0])
        out = natr(c + 1, c - 1, c, period=2)
        assert not np.isinf(out.to_numpy()).any()
        assert np.isnan(out.iloc[4])

    def test_serie_corta_da_nan(self):
        out = natr(H[:3], L[:3], C[:3], period=3)
        assert len(out) == 3 and out.isna().all()

    def test_serie_vacia(self):
        e = pd.Series(dtype=float)
        assert len(natr(e, e, e)) == 0

    def test_sin_lookahead(self, intraday_ohlc):
        d = intraday_ohlc
        full = natr(d["high"], d["low"], d["close"], 14)
        cut = natr(d["high"][:250], d["low"][:250], d["close"][:250], 14)
        pd.testing.assert_series_equal(full.iloc[:250], cut)

    def test_periodo_invalido(self):
        with pytest.raises(ValueError):
            natr(H, L, C, period=0)

    def test_indices_desalineados(self):
        with pytest.raises(ValueError, match="same index"):
            natr(H, L, C.set_axis(range(10, 18)), period=3)


class TestAtrBands:
    def test_devuelve_resultado(self):
        assert isinstance(atr_bands(H, L, C, period=3), AtrBandsResult)

    def test_base_close_a_mano(self):
        # ATR=2, mult=2 → 100 ± 4
        res = atr_bands(H, L, C, period=3, mult=2.0, basis="close")
        assert res.upper.iloc[4] == pytest.approx(104.0)
        assert res.lower.iloc[4] == pytest.approx(96.0)
        assert res.atr.iloc[4] == pytest.approx(2.0)

    def test_base_hl2_a_mano(self):
        # hl2 = 100 → igual que close en estos datos; con mult=1.5: 100 ± 3
        res = atr_bands(H, L, C, period=3, mult=1.5, basis="hl2")
        assert res.upper.iloc[5] == pytest.approx(103.0)
        assert res.lower.iloc[5] == pytest.approx(97.0)

    def test_base_high_low_a_mano(self):
        # upper = high + 2·2 = 105 ; lower = low − 2·2 = 95
        res = atr_bands(H, L, C, period=3, mult=2.0, basis="high_low")
        assert res.upper.iloc[4] == pytest.approx(105.0)
        assert res.lower.iloc[4] == pytest.approx(95.0)

    def test_warmup_nan(self):
        res = atr_bands(H, L, C, period=3)
        assert res.upper.iloc[:3].isna().all() and res.lower.iloc[:3].isna().all()

    def test_sin_lookahead(self, intraday_ohlc):
        d = intraday_ohlc
        full = atr_bands(d["high"], d["low"], d["close"], basis="high_low")
        cut = atr_bands(d["high"][:200], d["low"][:200], d["close"][:200], basis="high_low")
        pd.testing.assert_series_equal(full.upper.iloc[:200], cut.upper)
        pd.testing.assert_series_equal(full.lower.iloc[:200], cut.lower)

    def test_serie_corta_da_nan(self):
        res = atr_bands(H[:2], L[:2], C[:2], period=3)
        assert res.upper.isna().all()

    @pytest.mark.parametrize("kwargs", [{"mult": 0.0}, {"mult": -1.0}, {"basis": "otro"}])
    def test_parametros_invalidos(self, kwargs):
        with pytest.raises(ValueError):
            atr_bands(H, L, C, period=3, **kwargs)


class TestAtrPercentile:
    def test_valores_a_mano(self):
        # period=1 ⇒ ATR_t = TR_t = r_t para t>=1: ATR = [nan, 2, 4, 1, 3, 5]
        # lookback=3 (ventana completa desde i=3):
        #   i=3 ventana [2,4,1], actual 1 → por debajo 0 → 0
        #   i=4 ventana [4,1,3], actual 3 → por debajo 1 → 100·1/2 = 50
        #   i=5 ventana [1,3,5], actual 5 → por debajo 2 → 100
        h, lo, c = _ohlc_from_ranges([2, 2, 4, 1, 3, 5])
        out = atr_percentile(h, lo, c, period=1, lookback=3)
        assert out.iloc[:3].isna().all()
        assert out.iloc[3:].tolist() == pytest.approx([0.0, 50.0, 100.0])

    def test_empate_cuenta_medio(self):
        # ATR = [nan, 3, 5, 3]; i=3 ventana [3,5,3], actual 3: por debajo 0,
        # iguales (sin contarse) 1 → 100·(0 + 0.5)/2 = 25
        h, lo, c = _ohlc_from_ranges([2, 3, 5, 3])
        out = atr_percentile(h, lo, c, period=1, lookback=3)
        assert out.iloc[3] == pytest.approx(25.0)

    def test_atr_constante_da_50(self):
        out = atr_percentile(H, L, C, period=3, lookback=4)
        valid = out.dropna()
        assert len(valid) > 0
        assert valid.tolist() == pytest.approx([50.0] * len(valid))

    def test_min_periods_permite_ventana_parcial(self):
        h, lo, c = _ohlc_from_ranges([2, 2, 4, 1, 3, 5])
        out = atr_percentile(h, lo, c, period=1, lookback=3, min_periods=2)
        # i=2: ventana [nan,2,4] → n=2, actual 4 → 100·1/1 = 100
        assert out.iloc[2] == pytest.approx(100.0)

    def test_rango_0_100(self, intraday_ohlc):
        d = intraday_ohlc
        out = atr_percentile(d["high"], d["low"], d["close"], 14, 100).dropna()
        assert len(out) > 0
        assert out.between(0.0, 100.0).all()

    def test_sin_lookahead(self, intraday_ohlc):
        d = intraday_ohlc
        full = atr_percentile(d["high"], d["low"], d["close"], 14, 60)
        cut = atr_percentile(d["high"][:250], d["low"][:250], d["close"][:250], 14, 60)
        pd.testing.assert_series_equal(full.iloc[:250], cut)

    def test_serie_corta_da_nan(self):
        out = atr_percentile(H[:5], L[:5], C[:5], period=3, lookback=50)
        assert out.isna().all()

    def test_100k_barras_es_rapido(self):
        rng = np.random.default_rng(1)
        s = pd.Series(rng.random(100_000))
        from core.rolling import rolling_percent_rank

        out = pd.Series(rolling_percent_rank(s.to_numpy(), 200))
        assert out.iloc[:199].isna().all() and out.iloc[199:].between(0, 100).all()

    @pytest.mark.parametrize(
        "kwargs", [{"period": 0}, {"lookback": 1}, {"lookback": 5, "min_periods": 9}]
    )
    def test_parametros_invalidos(self, kwargs):
        with pytest.raises(ValueError):
            atr_percentile(H, L, C, **kwargs)


class TestVolatilityRegime:
    def test_valores_a_mano(self):
        # Percentiles del test anterior: [nan,nan,nan,0,50,100] con 25/75
        # → [0,0,0,-1,0,+1] (el warm-up es neutro, no NaN)
        h, lo, c = _ohlc_from_ranges([2, 2, 4, 1, 3, 5])
        out = volatility_regime(h, lo, c, atr_period=1, lookback=3)
        assert out.tolist() == [0, 0, 0, -1, 0, 1]
        assert out.dtype == np.int64

    def test_atr_constante_es_normal(self):
        out = volatility_regime(H, L, C, atr_period=3, lookback=4)
        assert (out == 0).all()

    def test_solo_valores_validos(self, intraday_ohlc):
        d = intraday_ohlc
        out = volatility_regime(d["high"], d["low"], d["close"], 14, 100)
        assert set(out.unique()) <= {-1, 0, 1}
        assert {-1, 1} <= set(out.unique())  # el fixture alterna calma / agitación

    def test_sin_lookahead(self, intraday_ohlc):
        d = intraday_ohlc
        full = volatility_regime(d["high"], d["low"], d["close"], 14, 60)
        cut = volatility_regime(d["high"][:250], d["low"][:250], d["close"][:250], 14, 60)
        pd.testing.assert_series_equal(full.iloc[:250], cut)

    @pytest.mark.parametrize("low_pct,high_pct", [(75, 25), (50, 50), (-1, 50), (10, 101)])
    def test_percentiles_invalidos(self, low_pct, high_pct):
        with pytest.raises(ValueError):
            volatility_regime(H, L, C, low_pct=low_pct, high_pct=high_pct)
