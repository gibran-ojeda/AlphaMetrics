"""Propiedades comunes a todos los osciladores: causalidad, bordes y robustez."""
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
import pytest

import momentum as mom

Ohlcv = dict[str, pd.Series]


def _ohlcv(n: int, seed: int = 7, volume_zero: bool = False) -> Ohlcv:
    rng = np.random.default_rng(seed)
    close = 100 + np.cumsum(rng.standard_normal(n))
    high = close + np.abs(rng.standard_normal(n)) * 0.5
    low = close - np.abs(rng.standard_normal(n)) * 0.5
    vol = np.zeros(n) if volume_zero else rng.integers(100, 1000, n).astype(float)
    return {
        "high": pd.Series(high),
        "low": pd.Series(low),
        "close": pd.Series(close),
        "volume": pd.Series(vol),
    }


def _flatten(result: Any) -> dict[str, pd.Series]:
    if isinstance(result, pd.Series):
        return {"value": result}
    return {k: v for k, v in vars(result).items() if isinstance(v, pd.Series)}


# nombre -> función que recibe el dict OHLCV (y kwargs opcionales de periodos pequeños)
INDICATORS: dict[str, Callable[[Ohlcv], Any]] = {
    "roc": lambda d: mom.roc(d["close"]),
    "momentum": lambda d: mom.momentum(d["close"]),
    "cci": lambda d: mom.cci(d["high"], d["low"], d["close"]),
    "williams_r": lambda d: mom.williams_r(d["high"], d["low"], d["close"]),
    "mfi": lambda d: mom.mfi(d["high"], d["low"], d["close"], d["volume"]),
    "stoch_rsi": lambda d: mom.stoch_rsi(d["close"]),
    "tsi": lambda d: mom.tsi(d["close"]),
    "awesome": lambda d: mom.awesome_oscillator(d["high"], d["low"]),
    "accelerator": lambda d: mom.accelerator_oscillator(d["high"], d["low"]),
    "cmo": lambda d: mom.cmo(d["close"]),
    "connors": lambda d: mom.connors_rsi(d["close"], rank_period=50),
    "rsi_streak": lambda d: mom.rsi_streak(d["close"]),
    "streak": lambda d: mom.updown_streak(d["close"]),
    "percent_rank": lambda d: mom.percent_rank(d["close"], 20),
    "ultimate": lambda d: mom.ultimate_oscillator(d["high"], d["low"], d["close"]),
    "ppo": lambda d: mom.ppo(d["close"]),
    "trix": lambda d: mom.trix(d["close"]),
    "fisher": lambda d: mom.fisher_transform(d["high"], d["low"]),
}


@pytest.mark.parametrize("name", list(INDICATORS))
class TestPropiedades:
    def test_sin_lookahead(self, name):
        fn = INDICATORS[name]
        data = _ohlcv(300)
        full = _flatten(fn(data))
        for cut in (120, 200, 299):
            part = _flatten(fn({k: v.iloc[:cut] for k, v in data.items()}))
            for key, series in part.items():
                np.testing.assert_allclose(
                    series.to_numpy(),
                    full[key].iloc[:cut].to_numpy(),
                    rtol=1e-10,
                    atol=1e-10,
                    equal_nan=True,
                    err_msg=f"{name}.{key} cut={cut}",
                )

    def test_forma_dtype_e_indice(self, name):
        idx = pd.date_range("2024-01-01", periods=150, freq="5min")
        data = {k: v.set_axis(idx) for k, v in _ohlcv(150).items()}
        for key, s in _flatten(INDICATORS[name](data)).items():
            assert s.index.equals(idx), key
            assert s.dtype == np.float64, key

    def test_serie_corta_da_nan_sin_lanzar(self, name):
        data = _ohlcv(3)
        for s in _flatten(INDICATORS[name](data)).values():
            assert len(s) == 3

    def test_serie_vacia(self, name):
        data = {k: v.iloc[:0] for k, v in _ohlcv(5).items()}
        for s in _flatten(INDICATORS[name](data)).values():
            assert len(s) == 0

    def test_serie_plana_y_volumen_cero_sin_inf(self, name):
        flat = pd.Series([100.0] * 200)
        data = {"high": flat, "low": flat, "close": flat, "volume": flat * 0}
        for key, s in _flatten(INDICATORS[name](data)).items():
            assert not np.isinf(s.to_numpy()).any(), key

    def test_nan_intermedio_no_lanza_ni_inf(self, name):
        data = _ohlcv(200)
        for k in data:
            data[k] = data[k].copy()
            data[k].iloc[90] = np.nan
        for key, s in _flatten(INDICATORS[name](data)).items():
            assert not np.isinf(s.to_numpy()).any(), key

    def test_entrada_no_serie_lanza(self, name):
        data: dict[str, Any] = {k: v.to_numpy() for k, v in _ohlcv(50).items()}
        with pytest.raises(TypeError):
            INDICATORS[name](data)


class TestRsiInterno:
    def test_coincide_con_rsi_del_repo(self):
        from core.smoothing import rsi_values
        from trend.rsi import rsi

        rng = np.random.default_rng(4)
        c = pd.Series(100 + np.cumsum(rng.standard_normal(500)))
        for period in (1, 2, 3, 14):
            np.testing.assert_allclose(
                rsi_values(c.to_numpy(), period), rsi(c, period).to_numpy(), equal_nan=True
            )

    def test_extremos_y_plano(self):
        from core.smoothing import rsi_values

        assert rsi_values(np.arange(1.0, 10.0), 3)[-1] == pytest.approx(100.0)
        assert rsi_values(np.arange(10.0, 1.0, -1.0), 3)[-1] == pytest.approx(0.0)
        assert np.isnan(rsi_values(np.full(10, 4.0), 3)).all()

    def test_nan_intermedio_no_envenena(self):
        from core.smoothing import rsi_values

        rng = np.random.default_rng(8)
        x = 100 + np.cumsum(rng.standard_normal(100))
        x[50] = np.nan
        out = rsi_values(x, 14)
        assert np.isnan(out[50]) and np.isnan(out[51])
        assert np.isfinite(out[52:]).all()


def test_indices_distintos_lanzan():
    d = _ohlcv(20)
    d["high"] = d["high"].set_axis(range(100, 120))
    with pytest.raises(ValueError, match="index"):
        mom.cci(d["high"], d["low"], d["close"])


@pytest.mark.parametrize(
    "call",
    [
        lambda c: mom.roc(c, period=0),
        lambda c: mom.momentum(c, period=-1),
        lambda c: mom.cmo(c, period=0),
        lambda c: mom.stoch_rsi(c, rsi_period=0),
        lambda c: mom.stoch_rsi(c, k_smooth=0),
        lambda c: mom.tsi(c, long=0),
        lambda c: mom.ppo(c, fast=0),
        lambda c: mom.trix(c, period=0),
        lambda c: mom.connors_rsi(c, rank_period=0),
        lambda c: mom.percent_rank(c, 0),
        lambda c: mom.cci(c, c, c, period=0),
        lambda c: mom.williams_r(c, c, c, period=0),
        lambda c: mom.mfi(c, c, c, c, period=0),
        lambda c: mom.awesome_oscillator(c, c, fast=0),
        lambda c: mom.accelerator_oscillator(c, c, smooth=0),
        lambda c: mom.ultimate_oscillator(c, c, c, p1=0),
        lambda c: mom.fisher_transform(c, c, period=0),
    ],
)
def test_parametro_invalido_lanza_value_error(call):
    close = pd.Series(np.linspace(1, 2, 50))
    with pytest.raises(ValueError):
        call(close)


def test_rendimiento_100k_barras_todos_los_indicadores():
    data = _ohlcv(100_000)
    for fn in INDICATORS.values():
        for s in _flatten(fn(data)).values():
            assert len(s) == 100_000
