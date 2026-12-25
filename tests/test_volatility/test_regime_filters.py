"""Choppiness, eficiencia de Kaufman, expansión/NR-n, Ulcer y percentil de bandwidth."""
import math

import numpy as np
import pandas as pd
import pytest

from volatility import (
    bollinger_bandwidth_percentile,
    choppiness_index,
    efficiency_ratio,
    narrow_range,
    range_expansion,
    ulcer_index,
)


class TestChoppinessIndex:
    def test_mercado_lateral_da_100(self):
        # H=11, L=9, C=10 siempre: TR=2 (|H-PC|=1), n=4 → Σ TR = 8, rango = 2
        # CI = 100·log10(8/2)/log10(4) = 100
        h = pd.Series([11.0] * 6)
        lo = pd.Series([9.0] * 6)
        c = pd.Series([10.0] * 6)
        out = choppiness_index(h, lo, c, period=4)
        assert out.iloc[:3].isna().all()
        assert out.iloc[3:].tolist() == pytest.approx([100.0] * 3)

    def test_tendencia_a_mano(self):
        # Barras (c+0.5, c-0.5, c), c=10,11,12,13 : TR0 = 1 ; TR_i = max(1, 1.5, 0.5) = 1.5
        # n=4 en i=3: ΣTR = 1 + 4.5 = 5.5 ; rango = 13.5 − 9.5 = 4
        # CI = 100·log10(5.5/4)/log10(4)
        c = pd.Series([10.0, 11.0, 12.0, 13.0])
        out = choppiness_index(c + 0.5, c - 0.5, c, period=4)
        assert out.iloc[3] == pytest.approx(100.0 * math.log10(5.5 / 4.0) / math.log10(4.0))

    def test_mercado_plano_da_nan_no_inf(self):
        s = pd.Series([10.0] * 6)
        out = choppiness_index(s, s, s, period=3)
        assert out.isna().all()

    def test_rango_0_100(self, intraday_ohlc):
        d = intraday_ohlc
        out = choppiness_index(d["high"], d["low"], d["close"], 14).dropna()
        assert len(out) > 0 and out.between(0.0, 100.0).all()

    def test_sin_lookahead(self, intraday_ohlc):
        d = intraday_ohlc
        full = choppiness_index(d["high"], d["low"], d["close"], 14)
        cut = choppiness_index(d["high"][:200], d["low"][:200], d["close"][:200], 14)
        pd.testing.assert_series_equal(full.iloc[:200], cut)

    def test_serie_corta_y_periodo_invalido(self):
        s = pd.Series([1.0, 2.0])
        assert choppiness_index(s + 1, s, s, 14).isna().all()
        with pytest.raises(ValueError):
            choppiness_index(s + 1, s, s, 1)


class TestEfficiencyRatio:
    def test_movimiento_direccional_da_1(self):
        # [10,11,12,13]: |13−10| = 3, camino = 3 → 1
        out = efficiency_ratio(pd.Series([10.0, 11.0, 12.0, 13.0]), period=3)
        assert out.iloc[:3].isna().all()
        assert out.iloc[3] == pytest.approx(1.0)

    def test_ruido_a_mano(self):
        # [10,12,10,12,10], n=3: i=3 → |12−10|=2 ; camino 2+2+2 = 6 → 1/3
        #                         i=4 → |10−12|=2 ; camino 6 → 1/3
        out = efficiency_ratio(pd.Series([10.0, 12.0, 10.0, 12.0, 10.0]), period=3)
        assert out.iloc[3:].tolist() == pytest.approx([1.0 / 3.0, 1.0 / 3.0])

    def test_vuelve_al_inicio_da_cero(self):
        out = efficiency_ratio(pd.Series([10.0, 12.0, 11.0, 10.0]), period=3)
        assert out.iloc[3] == pytest.approx(0.0)

    def test_precio_constante_da_nan(self):
        out = efficiency_ratio(pd.Series([5.0] * 6), period=3)
        assert out.isna().all()

    def test_sin_lookahead(self, intraday_ohlc):
        c = intraday_ohlc["close"]
        pd.testing.assert_series_equal(
            efficiency_ratio(c, 10).iloc[:200], efficiency_ratio(c[:200], 10)
        )

    def test_rango_0_1_y_periodo_invalido(self, intraday_ohlc):
        out = efficiency_ratio(intraday_ohlc["close"], 10).dropna()
        assert out.between(0.0, 1.0).all()
        with pytest.raises(ValueError):
            efficiency_ratio(intraday_ohlc["close"], 0)


class TestRangeExpansion:
    def test_valor_a_mano(self):
        # rangos [2,2,2,6], period=3: i=3 → baseline = media(2,2,2) = 2 → 6/2 = 3
        h = pd.Series([12.0, 12.0, 12.0, 16.0])
        lo = pd.Series([10.0, 10.0, 10.0, 10.0])
        out = range_expansion(h, lo, period=3)
        assert out.iloc[:3].isna().all()
        assert out.iloc[3] == pytest.approx(3.0)

    def test_baseline_excluye_barra_actual(self):
        # rangos [1,3,5], period=2: i=2 → baseline = media(1,3) = 2 → 5/2 = 2.5
        h = pd.Series([11.0, 13.0, 15.0])
        lo = pd.Series([10.0, 10.0, 10.0])
        assert range_expansion(h, lo, period=2).iloc[2] == pytest.approx(2.5)

    def test_baseline_cero_da_nan_no_inf(self):
        s = pd.Series([10.0] * 5)
        out = range_expansion(s, s, period=2)
        assert out.isna().all()

    def test_sin_lookahead(self, intraday_ohlc):
        d = intraday_ohlc
        full = range_expansion(d["high"], d["low"], 20)
        cut = range_expansion(d["high"][:200], d["low"][:200], 20)
        pd.testing.assert_series_equal(full.iloc[:200], cut)

    def test_parametros_e_indices_invalidos(self):
        s = pd.Series([1.0, 2.0, 3.0])
        with pytest.raises(ValueError):
            range_expansion(s + 1, s, period=0)
        with pytest.raises(ValueError, match="same index"):
            range_expansion(s + 1, s.set_axis([5, 6, 7]), period=2)


class TestNarrowRange:
    def test_valores_a_mano(self):
        # rangos [3,2,4,1,1,5], n=3 (menor de las últimas 3, estricto):
        #   i=2: 4 < min(3,2)=2 → F ; i=3: 1 < min(2,4)=2 → T
        #   i=4: 1 < min(4,1)=1 → F (empate) ; i=5: 5 < min(1,1) → F ; i<2 → F (warm-up)
        lo = pd.Series([10.0] * 6)
        h = lo + pd.Series([3.0, 2.0, 4.0, 1.0, 1.0, 5.0])
        out = narrow_range(h, lo, n=3)
        assert out.tolist() == [False, False, False, True, False, False]
        assert out.dtype == bool

    def test_mercado_plano_no_marca_nada(self):
        s = pd.Series([10.0] * 10)
        assert not narrow_range(s, s, n=7).any()

    def test_nr7_por_defecto(self):
        lo = pd.Series([10.0] * 8)
        h = lo + pd.Series([5.0, 4.0, 6.0, 5.0, 7.0, 4.5, 6.0, 1.0])
        out = narrow_range(h, lo)
        assert out.iloc[7] and not out.iloc[:7].any()

    def test_sin_lookahead(self, intraday_ohlc):
        d = intraday_ohlc
        full = narrow_range(d["high"], d["low"], 7)
        cut = narrow_range(d["high"][:200], d["low"][:200], 7)
        pd.testing.assert_series_equal(full.iloc[:200], cut)

    def test_parametro_invalido_y_serie_corta(self):
        s = pd.Series([1.0, 2.0])
        with pytest.raises(ValueError):
            narrow_range(s + 1, s, n=1)
        assert not narrow_range(s + 1, s, n=7).any()


class TestUlcerIndex:
    def test_valor_a_mano(self):
        # cierres [100,90,99,99], n=2: pico móvil [nan,100,99,99]
        # drawdown % = [nan,-10,0,0] ; i=2: sqrt((100+0)/2) = sqrt(50) ; i=3: 0
        out = ulcer_index(pd.Series([100.0, 90.0, 99.0, 99.0]), period=2)
        assert out.iloc[:2].isna().all()
        assert out.iloc[2] == pytest.approx(math.sqrt(50.0))
        assert out.iloc[3] == pytest.approx(0.0)

    def test_precio_creciente_da_cero(self):
        out = ulcer_index(pd.Series(np.arange(1.0, 20.0)), period=5)
        assert out.dropna().tolist() == pytest.approx([0.0] * len(out.dropna()))

    def test_sin_lookahead(self, intraday_ohlc):
        c = intraday_ohlc["close"]
        pd.testing.assert_series_equal(ulcer_index(c, 14).iloc[:200], ulcer_index(c[:200], 14))

    def test_serie_corta_y_periodo_invalido(self):
        assert ulcer_index(pd.Series([1.0, 2.0]), 14).isna().all()
        with pytest.raises(ValueError):
            ulcer_index(pd.Series([1.0, 2.0]), 0)


class TestBollingerBandwidthPercentile:
    def test_valores_a_mano(self):
        # period=2, num_std=1: ancho = 2·std_pob = |a−b| ; bandwidth = |a−b| / ((a+b)/2)
        # cierres [10,12,10,11,12.5] → [nan, 2/11, 2/11, 1/10.5, 1.5/11.75]
        #   = [nan, .1818, .1818, .0952, .1277]
        # lookback=3 (ventana completa en i=3):
        #   i=3 ventana [.1818,.1818,.0952], actual mínimo → 0
        #   i=4 ventana [.1818,.0952,.1277], actual: 1 por debajo → 100·1/2 = 50
        c = pd.Series([10.0, 12.0, 10.0, 11.0, 12.5])
        out = bollinger_bandwidth_percentile(c, period=2, num_std=1.0, lookback=3)
        assert out.iloc[:3].isna().all()
        assert out.iloc[3:].tolist() == pytest.approx([0.0, 50.0])

    def test_serie_constante_da_50_sin_inf(self):
        # bandwidth = 0 para todos → ventana constante → 50 (neutro), nunca inf
        out = bollinger_bandwidth_percentile(pd.Series([5.0] * 10), 3, 2.0, 4)
        assert not np.isinf(out.to_numpy()).any()
        assert out.dropna().tolist() == pytest.approx([50.0] * len(out.dropna()))

    def test_rango_0_100(self, intraday_ohlc):
        out = bollinger_bandwidth_percentile(intraday_ohlc["close"], 20, 2.0, 60).dropna()
        assert len(out) > 0 and out.between(0.0, 100.0).all()

    def test_sin_lookahead(self, intraday_ohlc):
        c = intraday_ohlc["close"]
        full = bollinger_bandwidth_percentile(c, 20, 2.0, 60)
        cut = bollinger_bandwidth_percentile(c[:250], 20, 2.0, 60)
        pd.testing.assert_series_equal(full.iloc[:250], cut)

    def test_serie_corta_y_parametros_invalidos(self):
        assert bollinger_bandwidth_percentile(pd.Series([1.0, 2.0]), 20).isna().all()
        with pytest.raises(ValueError):
            bollinger_bandwidth_percentile(pd.Series([1.0, 2.0, 3.0]), 2, lookback=1)
        with pytest.raises(ValueError):
            bollinger_bandwidth_percentile(pd.Series([1.0, 2.0, 3.0]), 0)
