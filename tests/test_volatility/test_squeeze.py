"""TTM Squeeze — estado, disparo, contador y momentum (LazyBear)."""
import numpy as np
import pandas as pd
import pytest

from core.rolling import rolling_linreg
from volatility import SqueezeResult, squeeze


def rolling_linreg_end(values: pd.Series, window: int) -> pd.Series:
    """Valor de la recta de regresion rolling en la ultima barra de cada ventana."""
    return pd.Series(rolling_linreg(values.to_numpy(dtype=float), window)[0], index=values.index)


P = dict(bb_period=3, bb_std=2.0, kc_period=3, kc_mult=1.5, mom_period=3)


def _squeeze_then_breakout() -> tuple[pd.Series, pd.Series, pd.Series]:
    """10 cierres oscilando 100/101 con rango ±2 y luego una tendencia de +10 por barra."""
    close = [100.0, 101.0] * 5 + [111.0, 121.0, 131.0, 141.0]
    c = pd.Series(close)
    wide = [2.0] * 10 + [0.5] * 4
    w = pd.Series(wide)
    return c + w, c - w, c


class TestSqueeze:
    def test_devuelve_resultado_y_dtypes(self):
        h, lo, c = _squeeze_then_breakout()
        res = squeeze(h, lo, c, **P)
        assert isinstance(res, SqueezeResult)
        assert res.on.dtype == bool and res.fired.dtype == bool
        assert res.momentum.dtype == np.float64
        assert res.bars_in_squeeze.dtype == np.int64

    def test_on_a_mano_en_i3(self):
        # i=3: cierres [101,100,101] → media 100.667, σ_pob = 0.4714 → BB = 100.667 ± 0.943
        # TR = 4 en todas las barras ⇒ ATR(3) = 4 ; EMA(3) = 100.667 ⇒ KC = 100.667 ± 6
        # BB dentro de KC ⇒ on. Antes de i=3 el ATR de Wilder no existe ⇒ off.
        h, lo, c = _squeeze_then_breakout()
        res = squeeze(h, lo, c, **P)
        assert not res.on.iloc[:3].any()
        assert res.on.iloc[3]

    def test_on_durante_la_compresion_y_off_en_la_ruptura(self):
        h, lo, c = _squeeze_then_breakout()
        res = squeeze(h, lo, c, **P)
        assert res.on.iloc[3:10].all()
        assert not res.on.iloc[11:].any()

    def test_fired_solo_en_la_barra_de_salida(self):
        h, lo, c = _squeeze_then_breakout()
        res = squeeze(h, lo, c, **P)
        fired_at = list(np.flatnonzero(res.fired.to_numpy()))
        assert len(fired_at) == 1
        k = fired_at[0]
        assert res.on.iloc[k - 1] and not res.on.iloc[k]

    def test_bars_in_squeeze_cuenta_y_se_reinicia(self):
        h, lo, c = _squeeze_then_breakout()
        res = squeeze(h, lo, c, **P)
        # on desde i=3 → contador 1,2,3,... y 0 donde está off
        n_on = int(res.on.sum())
        first_on = int(np.flatnonzero(res.on.to_numpy())[0])
        assert first_on == 3
        assert res.bars_in_squeeze.iloc[first_on : first_on + n_on].tolist() == list(
            range(1, n_on + 1)
        )
        assert (res.bars_in_squeeze[~res.on] == 0).all()

    def test_momentum_a_mano_con_tendencia_lineal(self):
        # high=low=close=10,11,12,...: HH=c, LL=c−2 → punto medio c−1 ; SMA(3) = c−1
        # delta = c − (c−1) = 1 constante ⇒ linreg de una constante = 1
        # delta válido desde i=2 ⇒ momentum válido desde i=4
        c = pd.Series(np.arange(10.0, 20.0))
        res = squeeze(c, c, c, **P)
        assert res.momentum.iloc[:4].isna().all()
        assert res.momentum.iloc[4:].tolist() == pytest.approx([1.0] * 6)

    def test_momentum_signo(self):
        h, lo, c = _squeeze_then_breakout()
        res = squeeze(h, lo, c, **P)
        assert res.momentum.iloc[-1] > 0  # la ruptura es alcista

    def test_mercado_plano_no_es_squeeze(self):
        # Rango 0 y σ=0 → BB y KC tienen ancho 0; comparación estricta ⇒ off
        s = pd.Series([10.0] * 30)
        res = squeeze(s, s, s, 5, 2.0, 5, 1.5, 5)
        assert not res.on.any() and not res.fired.any()
        assert (res.bars_in_squeeze == 0).all()

    def test_sin_lookahead(self, intraday_ohlc):
        d = intraday_ohlc
        full = squeeze(d["high"], d["low"], d["close"])
        cut = squeeze(d["high"][:250], d["low"][:250], d["close"][:250])
        pd.testing.assert_series_equal(full.on.iloc[:250], cut.on)
        pd.testing.assert_series_equal(full.fired.iloc[:250], cut.fired)
        pd.testing.assert_series_equal(full.momentum.iloc[:250], cut.momentum)
        pd.testing.assert_series_equal(full.bars_in_squeeze.iloc[:250], cut.bars_in_squeeze)

    def test_serie_corta_no_lanza(self):
        s = pd.Series([1.0, 2.0, 3.0])
        res = squeeze(s + 1, s - 1, s)
        assert not res.on.any() and not res.fired.any()
        assert res.momentum.isna().all()
        assert (res.bars_in_squeeze == 0).all()

    def test_serie_vacia_no_lanza(self):
        e = pd.Series(dtype=float)
        res = squeeze(e, e, e)
        assert len(res.on) == 0 and len(res.momentum) == 0

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"bb_period": 0},
            {"kc_period": 0},
            {"mom_period": 1},
            {"bb_std": 0.0},
            {"kc_mult": -1.0},
        ],
    )
    def test_parametros_invalidos(self, kwargs):
        h, lo, c = _squeeze_then_breakout()
        with pytest.raises(ValueError):
            squeeze(h, lo, c, **kwargs)


class TestRollingLinreg:
    def test_valor_a_mano(self):
        # y=[1,2,4], x=0,1,2: pendiente = 1.5, media = 7/3 → valor en x=2: 7/3 + 1.5 = 3.8333
        out = rolling_linreg_end(pd.Series([1.0, 2.0, 4.0]), 3)
        assert out.iloc[:2].isna().all()
        assert out.iloc[2] == pytest.approx(7.0 / 3.0 + 1.5)

    def test_recta_exacta(self):
        out = rolling_linreg_end(pd.Series(2.0 * np.arange(10.0) + 3.0), 4)
        assert out.iloc[3:].tolist() == pytest.approx((2.0 * np.arange(3, 10.0) + 3.0).tolist())
