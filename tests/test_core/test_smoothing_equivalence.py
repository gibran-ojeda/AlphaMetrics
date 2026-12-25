"""Bit-exact equivalence of the vectorised smoothers against the original loops.

The ``_old_*`` functions below are the ORIGINAL implementations (element-wise
``Series.iloc`` loops) copied verbatim. The current implementations must reproduce them
bit for bit (``np.array_equal(..., equal_nan=True)``, no tolerance), including the
warm-up NaNs, NaN handling and the SMA seed.
"""
from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
import pytest

from core.smoothing import ema_smooth, wilder_smooth
from trend.rsi import rsi
from volatility.adx import adx
from volatility.atr import atr, true_range
from core.validation import validate_period, validate_series


# ---------------------------------------------------------------------------
# Reference implementations (ORIGINAL code, copied as-is)
# ---------------------------------------------------------------------------
def _old_wilder_smooth(series: pd.Series, period: int) -> pd.Series:
    result = pd.Series(np.nan, index=series.index)

    first_valid = series.first_valid_index()
    if first_valid is None:
        return result

    start_pos = series.index.get_loc(first_valid)
    if start_pos + period > len(series):
        return result

    seed_slice = series.iloc[start_pos : start_pos + period]
    seed_pos = start_pos + period - 1
    result.iloc[seed_pos] = seed_slice.mean()

    for i in range(seed_pos + 1, len(series)):
        result.iloc[i] = (result.iloc[i - 1] * (period - 1) + series.iloc[i]) / period

    return result


def _old_ema_smooth(series: pd.Series, period: int, sma_seed: bool = True) -> pd.Series:
    alpha = 2.0 / (period + 1)
    result = pd.Series(np.nan, index=series.index)

    if sma_seed:
        if len(series) < period:
            return result
        result.iloc[period - 1] = series.iloc[:period].mean()
        start = period
    else:
        result.iloc[0] = series.iloc[0]
        start = 1

    for i in range(start, len(series)):
        result.iloc[i] = alpha * series.iloc[i] + (1 - alpha) * result.iloc[i - 1]

    return result


def _old_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    validate_period(period)
    close = validate_series(close, "close", min_length=period + 1)

    delta = close.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = (-delta).where(delta < 0, 0.0)

    avg_gain = pd.Series(np.nan, index=close.index)
    avg_loss = pd.Series(np.nan, index=close.index)

    avg_gain.iloc[period] = gain.iloc[1 : period + 1].mean()
    avg_loss.iloc[period] = loss.iloc[1 : period + 1].mean()

    for i in range(period + 1, len(close)):
        avg_gain.iloc[i] = (avg_gain.iloc[i - 1] * (period - 1) + gain.iloc[i]) / period
        avg_loss.iloc[i] = (avg_loss.iloc[i - 1] * (period - 1) + loss.iloc[i]) / period

    rs = avg_gain / avg_loss
    return 100.0 - (100.0 / (1.0 + rs))


def _old_atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    validate_period(period)
    tr = true_range(high, low, close)

    atr_vals = pd.Series(np.nan, index=close.index)
    atr_vals.iloc[period] = tr.iloc[1 : period + 1].mean()

    for i in range(period + 1, len(close)):
        atr_vals.iloc[i] = (tr.iloc[i] + atr_vals.iloc[i - 1] * (period - 1)) / period

    return atr_vals


def _old_adx(
    high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14
) -> tuple[pd.Series, pd.Series, pd.Series]:
    validate_period(period)
    high = validate_series(high, "high")
    low = validate_series(low, "low")
    close = validate_series(close, "close")
    n = len(close)

    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = pd.Series(0.0, index=close.index)
    minus_dm = pd.Series(0.0, index=close.index)
    plus_dm[(up_move > down_move) & (up_move > 0)] = up_move
    minus_dm[(down_move > up_move) & (down_move > 0)] = down_move

    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)

    smooth_tr = pd.Series(np.nan, index=close.index)
    smooth_plus = pd.Series(np.nan, index=close.index)
    smooth_minus = pd.Series(np.nan, index=close.index)

    smooth_tr.iloc[period] = tr.iloc[1 : period + 1].sum()
    smooth_plus.iloc[period] = plus_dm.iloc[1 : period + 1].sum()
    smooth_minus.iloc[period] = minus_dm.iloc[1 : period + 1].sum()

    for i in range(period + 1, n):
        smooth_tr.iloc[i] = smooth_tr.iloc[i - 1] - smooth_tr.iloc[i - 1] / period + tr.iloc[i]
        smooth_plus.iloc[i] = (
            smooth_plus.iloc[i - 1] - smooth_plus.iloc[i - 1] / period + plus_dm.iloc[i]
        )
        smooth_minus.iloc[i] = (
            smooth_minus.iloc[i - 1] - smooth_minus.iloc[i - 1] / period + minus_dm.iloc[i]
        )

    plus_di = 100.0 * smooth_plus / smooth_tr.replace(0, np.nan)
    minus_di = 100.0 * smooth_minus / smooth_tr.replace(0, np.nan)

    di_sum = plus_di + minus_di
    dx = 100.0 * (plus_di - minus_di).abs() / di_sum.replace(0, np.nan)

    adx_vals = pd.Series(np.nan, index=close.index)
    first_dx_idx = 2 * period
    if first_dx_idx < n:
        adx_vals.iloc[first_dx_idx] = dx.iloc[period + 1 : first_dx_idx + 1].mean()
        for i in range(first_dx_idx + 1, n):
            adx_vals.iloc[i] = (adx_vals.iloc[i - 1] * (period - 1) + dx.iloc[i]) / period

    return adx_vals, plus_di, minus_di


# ---------------------------------------------------------------------------
# Scenarios
# ---------------------------------------------------------------------------
def _ohlc(close: np.ndarray, seed: int = 7) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Build high/low/close Series (DatetimeIndex) around a close array."""
    rng = np.random.default_rng(seed)
    n = len(close)
    idx = pd.date_range("2024-01-01", periods=n, freq="1min")
    spread_hi = rng.uniform(0.0, 0.5, n)
    spread_lo = rng.uniform(0.0, 0.5, n)
    c = pd.Series(close, index=idx, dtype="float64")
    return c + spread_hi, c - spread_lo, c


def _random_walk(n: int, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return 100.0 + np.cumsum(rng.normal(0.0, 0.3, n))


def _scenario(name: str) -> np.ndarray:
    if name == "random_5000":
        return _random_walk(5000)
    if name == "nan_inicial":
        arr = _random_walk(600)
        arr[:25] = np.nan
        return arr
    if name == "nan_intermedio":
        arr = _random_walk(600)
        arr[[200, 201, 350]] = np.nan
        return arr
    if name == "nan_en_semilla":
        arr = _random_walk(300)
        arr[[5, 9]] = np.nan  # dentro de la ventana de la semilla SMA
        return arr
    if name == "constante":
        return np.full(400, 50.0)
    if name == "corta":
        return _random_walk(8)
    if name == "len_igual_periodo":
        return _random_walk(14)
    if name == "len_periodo_mas_uno":
        return _random_walk(15)
    if name == "todo_nan":
        return np.full(100, np.nan)
    if name == "plana_con_ceros":
        arr = _random_walk(500)
        arr[100:160] = arr[100]  # velas planas (subyacente cerrado)
        return arr
    raise KeyError(name)


SCENARIOS = [
    "random_5000",
    "nan_inicial",
    "nan_intermedio",
    "nan_en_semilla",
    "constante",
    "corta",
    "len_igual_periodo",
    "len_periodo_mas_uno",
    "todo_nan",
    "plana_con_ceros",
]
PERIODS = [14, 5, 1]


def _series(name: str) -> pd.Series:
    arr = _scenario(name)
    idx = pd.date_range("2024-01-01", periods=len(arr), freq="1min")
    return pd.Series(arr, index=idx, dtype="float64")


def _outcome(fn: Callable[[], Any]) -> tuple[str, Any]:
    """Run ``fn`` and return ("ok", value) or ("err", exception type)."""
    try:
        return "ok", fn()
    except Exception as exc:  # noqa: BLE001 - comparing failure modes on purpose
        return "err", type(exc)


def _assert_same_series(old: pd.Series, new: pd.Series) -> None:
    assert isinstance(new, pd.Series)
    assert new.dtype == old.dtype == np.dtype("float64")
    assert new.name == old.name
    assert new.index.equals(old.index)
    assert np.array_equal(old.to_numpy(), new.to_numpy(), equal_nan=True)


def _assert_same_outcome(old: tuple[str, Any], new: tuple[str, Any], index: pd.Index) -> None:
    if old[0] == "err":
        # Serie corta: el original lanzaba (ValueError / IndexError). Ahora debe devolver
        # una serie toda NaN con el mismo indice, sin lanzar.
        assert new[0] == "ok", f"old={old}, new={new}"
        outs = new[1] if isinstance(new[1], tuple) else (new[1],)
        for out in outs:
            assert isinstance(out, pd.Series)
            assert out.index.equals(index)
            assert out.isna().all()
        return
    assert new[0] == "ok", f"old={old}, new={new}"
    if isinstance(old[1], pd.Series):
        _assert_same_series(old[1], new[1])
    else:
        assert len(old[1]) == len(new[1])
        for o, n in zip(old[1], new[1]):
            _assert_same_series(o, n)


# ---------------------------------------------------------------------------
# Equivalence tests
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("scenario", SCENARIOS)
@pytest.mark.parametrize("period", PERIODS)
class TestEquivalenciaBitABit:
    def test_wilder_smooth_identico(self, scenario: str, period: int) -> None:
        s = _series(scenario)
        _assert_same_outcome(
            _outcome(lambda: _old_wilder_smooth(s, period)),
            _outcome(lambda: wilder_smooth(s, period)),
            s.index,
        )

    @pytest.mark.parametrize("sma_seed", [True, False])
    def test_ema_smooth_identico(self, scenario: str, period: int, sma_seed: bool) -> None:
        s = _series(scenario)
        _assert_same_outcome(
            _outcome(lambda: _old_ema_smooth(s, period, sma_seed)),
            _outcome(lambda: ema_smooth(s, period, sma_seed)),
            s.index,
        )

    def test_rsi_identico(self, scenario: str, period: int) -> None:
        s = _series(scenario)
        _assert_same_outcome(
            _outcome(lambda: _old_rsi(s, period)),
            _outcome(lambda: rsi(s, period)),
            s.index,
        )

    def test_atr_identico(self, scenario: str, period: int) -> None:
        h, lo, c = _ohlc(_scenario(scenario))
        _assert_same_outcome(
            _outcome(lambda: _old_atr(h, lo, c, period)),
            _outcome(lambda: atr(h, lo, c, period)),
            c.index,
        )

    def test_adx_tres_salidas_identicas(self, scenario: str, period: int) -> None:
        h, lo, c = _ohlc(_scenario(scenario))

        def new() -> tuple[pd.Series, pd.Series, pd.Series]:
            r = adx(h, lo, c, period)
            return r.adx, r.plus_di, r.minus_di

        _assert_same_outcome(
            _outcome(lambda: _old_adx(h, lo, c, period)), _outcome(new), c.index
        )


class TestEquivalenciaCasosEspeciales:
    def test_wilder_smooth_entero_conserva_dtype_float64(self) -> None:
        s = pd.Series(np.arange(1, 60), dtype="int64")
        _assert_same_series(_old_wilder_smooth(s, 7), wilder_smooth(s, 7))

    def test_ema_smooth_indice_no_datetime_y_nombre(self) -> None:
        s = pd.Series(_random_walk(120), index=np.arange(1000, 1120), name="px")
        new = ema_smooth(s, 10)
        _assert_same_series(_old_ema_smooth(s, 10), new)
        assert new.name is None

    def test_parametro_invalido_lanza_value_error(self) -> None:
        s = _series("random_5000")
        with pytest.raises(ValueError):
            wilder_smooth(s, 0)
        with pytest.raises(ValueError):
            ema_smooth(s, 0)

    @pytest.mark.parametrize("n", [0, 1, 2, 14])
    def test_series_cortas_devuelven_nan_sin_lanzar(self, n: int) -> None:
        # len <= period: toda NaN (el original lanzaba IndexError / ValueError)
        idx = pd.date_range("2024-01-01", periods=n, freq="1min")
        c = pd.Series(np.linspace(100.0, 101.0, n), index=idx)
        res_adx = adx(c + 1, c - 1, c, 14)
        outs = [atr(c + 1, c - 1, c, 14), rsi(c, 14), res_adx.adx, res_adx.plus_di]
        for out in outs:
            assert out.index.equals(idx)
            assert out.isna().all()

    def test_atr_series_larga_con_inf_y_cero_rango(self) -> None:
        # high == low (rango 0) y velas planas no deben cambiar nada respecto al original
        arr = _random_walk(400)
        arr[50:120] = arr[50]
        idx = pd.date_range("2024-01-01", periods=400, freq="1min")
        c = pd.Series(arr, index=idx)
        _assert_same_series(_old_atr(c, c, c, 14), atr(c, c, c, 14))
        old = _old_adx(c, c, c, 14)
        new = adx(c, c, c, 14)
        for o, n in zip(old, (new.adx, new.plus_di, new.minus_di)):
            _assert_same_series(o, n)


# ---------------------------------------------------------------------------
# Performance (lax: only guards against falling back to per-element .iloc loops)
# ---------------------------------------------------------------------------
class TestRendimiento:
    N = 100_000

    @staticmethod
    def _timed(fn: Callable[[], Any]) -> float:
        start = time.perf_counter()
        fn()
        return time.perf_counter() - start

    def test_atr_100k_barras_menos_de_un_segundo(self) -> None:
        h, lo, c = _ohlc(_random_walk(self.N))
        assert self._timed(lambda: atr(h, lo, c, 14)) < 1.0

    def test_adx_100k_barras_menos_de_un_segundo(self) -> None:
        h, lo, c = _ohlc(_random_walk(self.N))
        assert self._timed(lambda: adx(h, lo, c, 14)) < 1.0

    def test_rsi_100k_barras_menos_de_un_segundo(self) -> None:
        _, _, c = _ohlc(_random_walk(self.N))
        assert self._timed(lambda: rsi(c, 14)) < 1.0

    def test_wilder_y_ema_100k_barras_menos_de_un_segundo(self) -> None:
        _, _, c = _ohlc(_random_walk(self.N))
        assert self._timed(lambda: wilder_smooth(c, 14)) < 1.0
        assert self._timed(lambda: ema_smooth(c, 20)) < 1.0
