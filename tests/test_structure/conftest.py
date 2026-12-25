"""Fixtures del subpaquete structure: OHLC sintético intradía y anclas de sesión."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


def make_ohlc(n: int = 400, seed: int = 7) -> pd.DataFrame:
    """Paseo aleatorio 1m con mechas, OHLC coherente y algún tramo plano."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2026-01-05 00:00", periods=n, freq="min")
    steps = rng.normal(0.0, 1.0, n) + np.sin(np.arange(n) / 25.0) * 0.6
    close = 100.0 + np.cumsum(steps)
    open_ = np.concatenate([[close[0]], close[:-1]])
    high = np.maximum(open_, close) + rng.exponential(0.5, n)
    low = np.minimum(open_, close) - rng.exponential(0.5, n)
    # tramo plano (mercado cerrado del subyacente: high == low == close)
    high[200:206] = low[200:206] = open_[200:206] = close[200:206] = close[199]
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close}, index=idx
    )


def make_anchor(index: pd.Index, every: int = 60, first: int = 15) -> pd.Series:
    """Ancla cada ``every`` barras empezando en ``first`` (sesión inicial parcial)."""
    pos = np.arange(len(index))
    return pd.Series((pos >= first) & ((pos - first) % every == 0), index=index)


@pytest.fixture(params=[7, 11])
def ohlc(request: pytest.FixtureRequest) -> pd.DataFrame:
    return make_ohlc(seed=request.param)


@pytest.fixture
def anchor(ohlc: pd.DataFrame) -> pd.Series:
    return make_anchor(ohlc.index)
