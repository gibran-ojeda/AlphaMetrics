"""Generadores de velas sintéticas realistas y escenarios reutilizables para estrategias.

Todas las series se generan en 1m (la base) y se agregan al tf con
``resample_ohlcv``, igual que hará la API. Los generadores son deterministas
(semilla fija) y producen precios en múltiplos del tick.

- ``synth_1m(kind="trend")``: deriva + oscilación lenta (pullbacks) + ruido.
- ``synth_1m(kind="range")``: proceso de Ornstein-Uhlenbeck alrededor de un nivel.
- ``synth_1m(kind="sessions")``: rango con volumen y volatilidad estacionales
  (Londres / Nueva York más activas).
- ``metal_1m()``: oro 24/5 con hueco de fin de semana y una hora diaria de
  velas planas con volumen 0 (mercado subyacente cerrado).
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd
import pytest

from intraday import resample_ohlcv, tf_to_minutes
from strategies import StrategyContext

START = "2026-11-02 00:00"  # lunes


def synth_1m(
    n: int,
    *,
    kind: str = "trend",
    seed: int = 7,
    start: str = START,
    price: float = 60_000.0,
    tick: float = 0.1,
    drift: float = 3e-5,
) -> pd.DataFrame:
    """Velas de 1 minuto con OHLCV + taker_buy_volume (índice UTC de aperturas)."""
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=np.float64)
    idx = pd.date_range(start, periods=n, freq="1min", tz="UTC")
    hour = idx.hour.to_numpy() + idx.minute.to_numpy() / 60.0
    season = 1.0 + 0.8 * np.exp(-((hour - 8.5) ** 2) / 4) + 1.2 * np.exp(-((hour - 14.5) ** 2) / 4)
    if kind == "trend":
        noise = np.cumsum(rng.normal(0.0, 3.5e-4, n))
        logp = drift * t + 0.004 * np.sin(2 * np.pi * t / 240.0) + noise
    elif kind in ("range", "sessions"):
        x = np.zeros(n)
        eps = rng.normal(0.0, 5e-4, n) * (np.sqrt(season) if kind == "sessions" else 1.0)
        for i in range(1, n):
            x[i] = x[i - 1] * (1 - 0.02) + eps[i]
        logp = x
    else:
        raise ValueError(kind)
    close = price * np.exp(logp)
    open_ = np.empty(n)
    open_[0] = close[0]
    open_[1:] = close[:-1]
    wick = np.abs(rng.normal(0.0, 2.5e-4, (2, n))) * close
    high = np.maximum(open_, close) + wick[0]
    low = np.minimum(open_, close) - wick[1]
    vol = rng.lognormal(3.0, 0.4, n) * season
    ret = np.sign(close - open_)
    taker = vol * np.clip(0.5 + 0.15 * ret + rng.normal(0, 0.08, n), 0.05, 0.95)
    df = pd.DataFrame(
        {
            "open": _tick(open_, tick), "high": _tick(high, tick), "low": _tick(low, tick),
            "close": _tick(close, tick), "volume": np.round(vol, 3),
            "taker_buy_volume": np.round(taker, 3), "trades": np.round(vol * 3),
        },
        index=idx,
    )
    df["high"] = df[["open", "high", "close"]].max(axis=1)
    df["low"] = df[["open", "low", "close"]].min(axis=1)
    return df


def _tick(x: np.ndarray, tick: float) -> np.ndarray:
    decimals = max(0, -int(np.floor(np.log10(tick))))
    return np.round(np.round(x / tick) * tick, decimals)


def metal_1m(n: int, *, seed: int = 11) -> pd.DataFrame:
    """Oro 24/5: sin velas de viernes 21:00 a domingo 22:00 UTC; 21:00-22:00 planas."""
    df = synth_1m(n, kind="range", seed=seed, price=2650.0, tick=0.01)
    idx = df.index
    wd, hr = idx.day_of_week, idx.hour
    weekend = ((wd == 4) & (hr >= 21)) | (wd == 5) | ((wd == 6) & (hr < 22))
    df = df[~weekend].copy()
    flat = (df.index.hour == 21) & (df.index.day_of_week < 4)
    last_close = df["close"].where(~flat).ffill()
    for col in ("open", "high", "low", "close"):
        df.loc[flat, col] = last_close[flat]
    df.loc[flat, ["volume", "taker_buy_volume", "trades"]] = 0.0
    return df


def to_tf(df_1m: pd.DataFrame, tf: str) -> pd.DataFrame:
    """Agrega 1m al tf (columnas de la API: OHLCV, taker, trades y ``complete``)."""
    out = resample_ohlcv(df_1m, tf_to_minutes(tf), base_minutes=1)
    return out.drop(columns=["n_bars"])


def make_ctx(
    df_1m: pd.DataFrame | None, tf: str = "5m", *, symbol: str = "BTCUSDT", tick: float = 0.1,
    asset_class: str = "crypto", fee_bps_taker: float = 5.0, fee_bps_maker: float = 2.0,
    slippage_bps: float = 1.0,
) -> StrategyContext:
    return StrategyContext(symbol=symbol, tf=tf, tick_size=tick, asset_class=asset_class,
                           base_1m=df_1m, fee_bps_taker=fee_bps_taker,
                           fee_bps_maker=fee_bps_maker, slippage_bps=slippage_bps)


# Costes de los escenarios de la batería: la volatilidad sintética (≈ 10 pb por vela de 5m)
# es menor que la real, y con las comisiones de Binance el suelo de stop por coste (B1)
# rechazaría casi todas las señales y dejaría la batería sin señales que comprobar. Con costes
# reducidos las señales siguen existiendo; el suelo por coste tiene sus tests en test_plan.py.
SCENARIO_COSTS = {"fee_bps_taker": 1.5, "fee_bps_maker": 0.5, "slippage_bps": 0.5}


@dataclass(frozen=True, eq=False)
class Scenario:
    name: str
    df: pd.DataFrame
    ctx: StrategyContext
    base_1m: pd.DataFrame

    def prefix(self, k: int) -> tuple[pd.DataFrame, StrategyContext]:
        """Las primeras k velas del tf y su base 1m hasta el cierre de la vela k-1."""
        sub = self.df.iloc[:k]
        end = sub.index[-1] + pd.Timedelta(minutes=self.ctx.tf_minutes)
        return sub, self.ctx.with_base(self.base_1m[self.base_1m.index < end])


@lru_cache(maxsize=None)
def build_scenario(name: str) -> Scenario:
    if name == "tendencia":
        base = synth_1m(5 * 700, kind="trend", seed=3)
        tf, tick, asset = "5m", 0.1, "crypto"
    elif name == "rango":
        base = synth_1m(5 * 700, kind="range", seed=5)
        tf, tick, asset = "5m", 0.1, "crypto"
    elif name == "sesiones_3m":
        base = synth_1m(3 * 900, kind="sessions", seed=9, price=3000.0, tick=0.01)
        tf, tick, asset = "3m", 0.01, "crypto"
    elif name == "metal_hueco":
        base = metal_1m(1440 * 10)  # lunes a miércoles de la semana siguiente
        tf, tick, asset = "5m", 0.01, "commodity"
    else:
        raise ValueError(name)
    df = to_tf(base, tf)
    ctx = make_ctx(base, tf, symbol=name.upper(), tick=tick, asset_class=asset,
                   **SCENARIO_COSTS)
    return Scenario(name=name, df=df, ctx=ctx, base_1m=base)


SCENARIOS = ("tendencia", "rango", "sesiones_3m", "metal_hueco")


@pytest.fixture(params=SCENARIOS)
def scenario(request: pytest.FixtureRequest) -> Scenario:
    return build_scenario(str(request.param))
