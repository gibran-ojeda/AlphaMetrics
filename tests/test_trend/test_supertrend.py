"""SuperTrend — valores a mano con ATR de periodo 1 (ATR = TR)."""
import numpy as np
import pandas as pd
import pytest

from trend import SuperTrendResult, supertrend


def _bars() -> tuple[pd.Series, pd.Series, pd.Series]:
    high = pd.Series([10.0, 11.0, 12.0, 11.0, 10.0, 8.0])
    low = pd.Series([8.0, 9.0, 10.0, 9.5, 7.0, 7.0])
    close = pd.Series([9.0, 10.5, 11.8, 9.8, 7.5, 7.2])
    return high, low, close


class TestSupertrend:
    def test_valores_a_mano(self):
        # period=1, mult=1 → ATR_t = TR_t (primer valor válido en t=1)
        # TR: t1=2, t2=2, t3=2.3, t4=3, t5=1 ; hl2: 10, 11, 10.25, 8.5, 7.5
        # t1: bandas 12/8 ; close 10.5 >= hl2 10 → alcista, línea = 8
        # t2: básicas 13/9 → final_up = 12 (13 no < 12 y prev_close 10.5 !> 12),
        #     final_lo = 9 (9 > 8) ; alcista (11.8 !< 9), línea 9
        # t3: básicas 12.55/7.95 → final_up 12, final_lo 9 ; 9.8 !< 9 → alcista, línea 9
        # t4: básicas 11.5/5.5 → final_up 11.5 (< 12), final_lo 9 ; close 7.5 < 9 → bajista, línea 11.5
        # t5: básicas 8.5/6.5 → final_up 8.5 (< 11.5), final_lo 6.5 (prev_close 7.5 < 9)
        #     bajista (7.2 !> 8.5), línea 8.5
        h, lo, c = _bars()
        res = supertrend(h, lo, c, period=1, multiplier=1.0)
        assert isinstance(res, SuperTrendResult)
        assert res.line.iloc[1:].tolist() == pytest.approx([8.0, 9.0, 9.0, 11.5, 8.5])
        assert res.direction.iloc[1:].tolist() == [1.0, 1.0, 1.0, -1.0, -1.0]
        assert res.upper.iloc[1:].tolist() == pytest.approx([12.0, 12.0, 12.0, 11.5, 8.5])
        assert res.lower.iloc[1:].tolist() == pytest.approx([8.0, 9.0, 9.0, 9.0, 6.5])

    def test_warmup_es_nan(self):
        h, lo, c = _bars()
        res = supertrend(h, lo, c, period=1, multiplier=1.0)
        for s in (res.line, res.direction, res.upper, res.lower):
            assert np.isnan(s.iloc[0])
        sample = pd.Series(np.arange(30.0) + 1.0)
        res2 = supertrend(sample + 1.0, sample, sample + 0.5, period=10)
        assert res2.line.iloc[:10].isna().all()
        assert res2.line.iloc[10:].notna().all()

    def test_serie_mas_corta_que_el_warmup_da_nan_sin_lanzar(self):
        s = pd.Series([1.0, 2.0, 3.0])
        res = supertrend(s + 1, s, s + 0.5, period=10)
        assert res.line.isna().all() and res.direction.isna().all()

    def test_linea_por_debajo_del_precio_en_tendencia_alcista(self, sample_ohlcv):
        res = supertrend(sample_ohlcv["high"], sample_ohlcv["low"], sample_ohlcv["close"])
        up = res.direction == 1.0
        assert up.any()
        assert (res.line[up] <= res.upper[up]).all()
        assert (res.line[up] == res.lower[up]).all()
        down = res.direction == -1.0
        assert (res.line[down] == res.upper[down]).all()

    def test_bandas_finales_con_trinquete(self, sample_ohlcv):
        # la banda inferior solo baja al cruzarse el precio; la superior solo sube idem
        res = supertrend(sample_ohlcv["high"], sample_ohlcv["low"], sample_ohlcv["close"])
        direction = res.direction
        lower_step = res.lower.diff()
        same_up = (direction == 1.0) & (direction.shift(1) == 1.0)
        assert (lower_step[same_up] >= -1e-12).all()
        upper_step = res.upper.diff()
        same_down = (direction == -1.0) & (direction.shift(1) == -1.0)
        assert (upper_step[same_down] <= 1e-12).all()

    def test_sin_lookahead(self, sample_ohlcv):
        h, lo, c = sample_ohlcv["high"], sample_ohlcv["low"], sample_ohlcv["close"]
        full = supertrend(h, lo, c)
        cut = supertrend(h.iloc[:60], lo.iloc[:60], c.iloc[:60])
        for a, b in ((full.line, cut.line), (full.direction, cut.direction),
                     (full.upper, cut.upper), (full.lower, cut.lower)):
            assert a.iloc[:60].tolist() == pytest.approx(b.tolist(), nan_ok=True)

    def test_rango_cero_no_lanza_ni_da_inf(self):
        flat = pd.Series([5.0] * 30)
        res = supertrend(flat, flat, flat, period=5)
        assert not np.isinf(res.line.to_numpy()).any()
        assert res.line.iloc[5:].tolist() == pytest.approx([5.0] * 25)

    def test_parametros_invalidos(self):
        h, lo, c = _bars()
        with pytest.raises(ValueError):
            supertrend(h, lo, c, period=0)
        with pytest.raises(ValueError, match="multiplier"):
            supertrend(h, lo, c, period=1, multiplier=0.0)
        with pytest.raises(ValueError, match="index"):
            supertrend(h, lo, c.set_axis(range(10, 16)), period=1)
