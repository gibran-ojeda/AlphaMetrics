"""Fixtures para los tests de volatilidad intradía."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def intraday_ohlc() -> pd.DataFrame:
    """400 barras de 5 min con paseo aleatorio y régimen de volatilidad cambiante."""
    rng = np.random.default_rng(7)
    n = 400
    scale = np.where(np.arange(n) % 150 < 75, 0.2, 0.9)  # alterna calma / agitación
    close = 100.0 + np.cumsum(rng.normal(0.0, 1.0, n) * scale)
    open_ = np.concatenate([[100.0], close[:-1]]) + rng.normal(0.0, 0.05, n)
    spread = np.abs(rng.normal(0.0, 0.4, n)) * scale + 0.02
    high = np.maximum(open_, close) + spread
    low = np.minimum(open_, close) - spread
    idx = pd.date_range("2025-01-01", periods=n, freq="5min")
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close}, index=idx)
