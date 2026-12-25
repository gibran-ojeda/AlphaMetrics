<div align="center">

# 📐 AlphaMetrics

### Pure, typed, TA-Lib-correct primitives for technical analysis & quantitative finance

*`numpy` / `pandas` / `scipy` in, `pd.Series` / frozen dataclasses / floats out.*

![Python](https://img.shields.io/badge/Python-3.12+-3776AB?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-2.x-013243?logo=numpy&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-3.x-150458?logo=pandas&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-1.17-8CAAE6?logo=scipy&logoColor=white)
![tests](https://img.shields.io/badge/tests-4487_passing-16a34a)
![mypy](https://img.shields.io/badge/mypy-strict-2a6db0)
![style](https://img.shields.io/badge/code_style-black-000000)
![lint](https://img.shields.io/badge/lint-ruff-D7FF64)

**218 public functions · 14 subpackages · 22 strategies · no global state · no I/O · validated against TA-Lib**

</div>

---

> **Pure library: no global state, no I/O.** No module reads `.env`, a database, the network or
> disk. Functions take a `pd.Series` / `pd.DataFrame`, validate it, and return **new** objects
> (`pd.Series`, frozen dataclasses, `float`). Your inputs are never mutated. You own the I/O and the
> thresholds (RSI/ADX/Bollinger). That makes every function deterministic, composable and trivially
> testable.

AlphaMetrics is a self-contained calculation core: technical indicators, risk & performance metrics,
time-series models, option pricing, portfolio optimization and a long-only backtest engine, each a
small, typed, side-effect-free function.

Version **0.2.0** adds the intraday toolkit built in the DayTrading project: momentum oscillators,
volume (delta / CVD, profiles, anchored VWAP), market structure (swings, BOS / CHoCH, FVG, order
blocks, S/R), candle patterns, sessions, OHLCV resampling, bracket simulation with maker / taker
costs, and a `strategies` package (contract, registry, runner and 22 well-known strategies as worked
examples, with standard default parameters).

## 🎯 What it is / What it's NOT

| ✅ What it **is** | ❌ What it's **NOT** |
|---|---|
| A **pure calculation library** (numpy/pandas/scipy) | A data fetcher: it does **no** network/disk I/O |
| **Deterministic & type-safe** (frozen dataclasses) | A live trading bot or order router |
| **Numerically correct** (Wilder vs EMA, TA-Lib-checked) | An investment recommendation engine |
| A **composable toolkit** you wire into your own pipeline | A framework that owns your data or config |

## 🗺️ Architecture

`core` provides the shared primitives (validation, return types, smoothing and float64 coercion)
that every domain subpackage builds on. Indicator subpackages only reuse each other's primitives
(e.g. `structure` uses ATR); `systems` and `strategies` sit on top and compose them.

```mermaid
flowchart TD
    subgraph CORE["🧱 core: shared primitives"]
        direction LR
        V[validation]:::c
        T[types]:::c
        S[smoothing]:::c
        P[precision]:::c
    end

    CORE --> TR["📈 trend<br/>sma · ema · rsi · macd · stochastic · ichimoku"]:::dom
    CORE --> VO["🌪️ volatility<br/>bollinger · atr · adx · vwap · obv · adl"]:::dom
    CORE --> RI["🛡️ risk<br/>sharpe · sortino · drawdown · var · cvar"]:::dom
    CORE --> ST["📊 stats<br/>returns · vol-models · correlation · regression · ARIMA/GARCH"]:::dom
    CORE --> QU["🎲 quant<br/>black-scholes · portfolio · capm · monte-carlo"]:::dom
    CORE --> MO["⚡ momentum<br/>ppo · tsi · cci · mfi · stoch-rsi · connors · divergence"]:::dom
    CORE --> VL["📦 volume<br/>delta / cvd · rvol · cmf · anchored vwap · volume profile"]:::dom
    CORE --> SR["🏗️ structure<br/>swings · bos / choch · fvg · order blocks · pivots · s/r"]:::dom
    CORE --> CA["🕯️ candles<br/>anatomy · heikin-ashi · patterns"]:::dom
    CORE --> SE["🕒 sessions · intraday<br/>anchors · killzones · resample · htf align"]:::dom
    CORE --> SY["🧪 systems<br/>backtest · brackets · sizing · stops · costs · walk-forward"]:::dom
    SY --> STG["♟️ strategies<br/>contract · registry · runner · 22-strategy library"]:::dom

    classDef c fill:#8b5cf6,stroke:#fff,stroke-width:1px,color:#fff
    classDef dom fill:#1e293b,stroke:#475569,color:#e2e8f0
    style CORE fill:#2e1065,stroke:#a78bfa,color:#fff
```

## 🔄 How data flows

Every function follows the same contract: **validate → compute → return a fresh object**.

```mermaid
flowchart LR
    IN["📥 Input<br/>pd.DataFrame · pd.Series<br/>OHLCV / prices / returns"]:::in --> VAL{"✅ validate_ohlcv<br/>validate_series<br/>validate_period"}:::val
    VAL --> FN["⚙️ Pure function<br/>trend · volatility · risk<br/>stats · quant · systems"]:::fn
    FN --> OUT["📤 Output<br/>pd.Series · frozen dataclass · float<br/>inputs untouched"]:::out

    classDef in fill:#0ea5e9,stroke:#fff,color:#fff
    classDef val fill:#16a34a,stroke:#fff,color:#fff
    classDef fn fill:#f59e0b,stroke:#fff,color:#000
    classDef out fill:#8b5cf6,stroke:#fff,color:#fff
```

## 🧩 Use cases

> All snippets below run as a sequence: this first block sets up the sample data they share.
> Imports use the **flat scheme** (`from <subpackage>.<module> import ...`); see
> [Project layout & imports](#project-layout--imports).

```python
import numpy as np
import pandas as pd

# Synthetic OHLCV: swap in your own data (validate_ohlcv enforces high >= open/low/close)
rng = np.random.default_rng(42)
n = 250
idx = pd.date_range("2024-01-01", periods=n, freq="B")
close = pd.Series(100 + np.cumsum(rng.standard_normal(n)), index=idx)
high = close + rng.random(n)
low = close - rng.random(n)
openp = low + rng.random(n) * (high - low)
volume = pd.Series(rng.integers(100_000, 1_000_000, n).astype(float), index=idx)
ohlcv = pd.DataFrame({"open": openp, "high": high, "low": low, "close": close, "volume": volume})
```

### 📈 1. Technical indicators

Trend & volatility indicators over a validated OHLCV frame. Multi-output indicators return frozen
dataclasses (autocomplete + type safety), not loose DataFrames.

```python
from core.validation import validate_ohlcv
from trend.sma import sma
from trend.rsi import rsi
from trend.macd import macd
from volatility.bollinger import bollinger_bands
from volatility.atr import atr
from volatility.adx import adx

px = validate_ohlcv(ohlcv)                       # clean copy: float64, sorted, integrity-checked
sma_20 = sma(px["close"], period=20)             # pd.Series
rsi_14 = rsi(px["close"], period=14)             # pd.Series (Wilder smoothing)
m = macd(px["close"])                            # MACDResult(macd, signal, histogram)
bb = bollinger_bands(px["close"], 20, 2.0)       # BollingerResult(upper, middle, lower, pct_b, bandwidth)
atr_14 = atr(px["high"], px["low"], px["close"], period=14)
adx_14 = adx(px["high"], px["low"], px["close"], period=14)   # ADXResult(adx, plus_di, minus_di)
```

### 🛡️ 2. Risk & performance metrics

Turn a price series into returns, then score it. VaR/CVaR follow the loss-positive convention
(Basel-style); drawdown returns peak/trough/recovery dates.

```python
from stats.returns import simple_returns
from risk.sharpe import sharpe_ratio
from risk.sortino import sortino_ratio
from risk.drawdown import max_drawdown
from risk.var import var_historical
from risk.cvar import cvar_historical

rets = simple_returns(px["close"]).dropna()
sharpe = sharpe_ratio(rets)                       # float, annualized (252)
sortino = sortino_ratio(rets)                     # downside-only deviation
dd = max_drawdown(rets)                           # DrawdownResult(max_drawdown, peak_date, trough_date, ...)
var_95 = var_historical(rets, 0.95)               # positive = loss magnitude
cvar_95 = cvar_historical(rets, 0.95)             # expected shortfall (tail mean)
```

### 🧪 3. Backtest a signal strategy

A long-only engine with **anti-lookahead** baked in (`position.shift(1)`), per-bar transaction costs,
and Kelly-based position sizing.

```python
from systems.backtest import backtest_signals
from systems.costs import TransactionCostModel
from systems.position_sizing import kelly_discrete, position_size

fast, slow = sma(px["close"], period=10), sma(px["close"], period=30)
entries = (fast > slow) & (fast.shift(1) <= slow.shift(1))    # golden cross
exits = (fast < slow) & (fast.shift(1) >= slow.shift(1))      # death cross

costs = TransactionCostModel(commission_per_share=0.005, half_spread_bps=2.5)
bt = backtest_signals(px["close"], entries, exits, init_cash=10_000, cost_model=costs)
# bt.total_return · bt.annual_return · bt.win_rate · bt.n_trades · bt.equity_curve

size = position_size(kelly_discrete(win_rate=0.55, avg_win=1.8, avg_loss=1.0))   # half-Kelly, capped 25%
```

### ⏳ 4. Time-series models: ARIMA / GARCH

Volatility & mean models. These live in `stats.timeseries` and require the optional **`stats`** extra
(`statsmodels`, `arch`, `pmdarima`); each raises a clear `ImportError` if the dependency is missing.

```python
from stats.returns import log_returns
from stats.timeseries import fit_arima, fit_garch, auto_arima

r = log_returns(px["close"]).dropna()
arima = fit_arima(r, order=(1, 0, 1))             # ARIMAResult(aic, bic, params, model)
garch = fit_garch(r * 100, p=1, q=1)              # GARCHResult(conditional_volatility, converged, ...)
best = auto_arima(r, max_p=3, max_q=3)            # pmdarima stepwise search (BIC)
```

### 🎲 5. Quant finance & options

Black-Scholes pricing & Greeks, implied vol, Markowitz optimization, CAPM beta and Monte-Carlo paths.

```python
from quant.black_scholes import bs_price, bs_greeks, implied_vol
from quant.portfolio import max_sharpe_portfolio
from quant.capm import capm_beta
from quant.monte_carlo import gbm_paths

fair = bs_price(S=100, K=105, T=0.5, r=0.04, sigma=0.2, option_type="call")
greeks = bs_greeks(100, 105, 0.5, 0.04, 0.2)      # BSResult(price, delta, gamma, theta, vega, rho)
iv = implied_vol(market_price=fair, S=100, K=105, T=0.5, r=0.04)

mu, cov = np.array([0.10, 0.12, 0.08]), np.diag([0.04, 0.06, 0.03])
opt = max_sharpe_portfolio(mu, cov)               # PortfolioResult(weights, expected_return, volatility, sharpe)

mkt = simple_returns(px["close"]).dropna()
beta = capm_beta(mkt * 1.2 + 0.001, mkt)          # BetaResult(beta, alpha, r_squared, adjusted_beta)
paths = gbm_paths(S0=100, mu=0.08, sigma=0.2, T=1.0, n_steps=252, n_paths=1000, seed=7)
```

## 📚 Function map

Quick reference (highlights). The complete inventory, with signatures, outputs and warm-up, is in
[`docs/Reference.md`](docs/Reference.md); formulas, edge cases and TA-Lib validation notes of the
original core live in [`docs/AlphaMetrics.md`](docs/AlphaMetrics.md). Items marked `*` need the optional `stats`/`sklearn` extras.

| Subpackage | Public functions | Typical return |
|---|---|---|
| 🧱 **core** | `validate_ohlcv` · `validate_series` · `validate_period` · `ensure_float64` · `wilder_smooth` · `ema_smooth` | `pd.Series` / `pd.DataFrame` |
| 📈 **trend** | `sma` · `ema` · `wma` · `hma` · `dema` · `tema` · `vwma` · `zlema` · `kama` · `rsi` · `macd` · `stochastic` · `stochastic_fast` · `ichimoku` · `donchian` · `ma_ribbon` · `supertrend` · `psar` · `linreg` · `aroon` · `vortex` | `pd.Series` · `MACDResult` · `StochasticResult` · `IchimokuResult` · `SuperTrendResult` |
| ⚡ **momentum** | `ppo` · `trix` · `tsi` · `roc` · `cmo` · `cci` · `mfi` · `williams_r` · `awesome_oscillator` · `stoch_rsi` · `connors_rsi` · `fisher_transform` · `ultimate_oscillator` · `crossover` · `crossunder` · `divergence` | `pd.Series` · `PpoResult` · `TsiResult` · `StochRsiResult` |
| 🌪️ **volatility** | `bollinger_bands` · `true_range` · `atr` · `natr` · `atr_bands` · `adx` · `keltner` · `vwap` · `vwap_bands` · `obv` · `adl` · `squeeze` · `choppiness_index` · `efficiency_ratio` · `realized_volatility` · `parkinson` · `garman_klass` · `yang_zhang` · `volatility_regime` | `pd.Series` · `BollingerResult` · `ADXResult` · `KeltnerResult` · `SqueezeResult` |
| 📦 **volume** | `volume_delta` · `cvd` · `rvol` · `volume_spike` · `cmf` · `force_index` · `ease_of_movement` · `anchored_vwap` · `volume_profile` · `session_volume_profile` · `high_volume_nodes` | `pd.Series` · `VolumeProfileResult` |
| 🏗️ **structure** | `swing_points` · `fractals` · `zigzag` · `market_structure` · `liquidity_sweep` · `equal_highs/lows` · `fair_value_gaps` · `order_blocks` · `pivot_points` · `session_levels` · `initial_balance` · `fib_retracement` · `sr_levels` · `round_levels` · `range_breakout` · `retest` | `pd.Series` · `pd.DataFrame` |
| 🕯️ **candles** | `heikin_ashi` · `body` · `upper_wick` · `lower_wick` · `engulfing` · `doji` · `hammer` · `shooting_star` · `pin_bar` · `morning_star` · `evening_star` · `inside_bar` · `outside_bar` | `pd.Series` · `pd.DataFrame` |
| 🕒 **sessions** · **intraday** | `day_anchor` · `week_anchor` · `session_anchor` · `session_mask` · `KILLZONES` · `resample_ohlcv` · `align_htf` · `find_gaps` · `tf_to_minutes` | `pd.Series` · `pd.DataFrame` |
| 🛡️ **risk** | `sharpe_ratio` · `sortino_ratio` · `max_drawdown` · `var_historical/parametric/monte_carlo` · `cvar_historical/parametric` | `float` · `DrawdownResult` |
| 📊 **stats** | `simple_returns` · `log_returns` · `rolling_zscore` · `half_life` · `rolling/ewma/parkinson_volatility` · `correlation_matrix` · `simple_ols` · `fit_arima*` · `fit_garch*` · `auto_arima*` | `pd.Series` · `RegressionResult` · `ARIMAResult*` · `GARCHResult*` |
| 🎲 **quant** | `bs_price` · `bs_greeks` · `implied_vol` · `max_sharpe_portfolio` · `min_variance_portfolio` · `capm_beta` · `rolling_beta` · `gbm_paths` · `bootstrap_paths` | `float` · `BSResult` · `PortfolioResult` · `BetaResult` · `np.ndarray` |
| 🧪 **systems** | `simulate_bracket(s)` · `make_levels` · `position_size_for_risk` · `compute_metrics` · `opening_range` · `chandelier_stop` · `backtest_signals` · `TransactionCostModel` · `kelly_discrete/continuous` · `position_size` · `fixed_stop` · `trailing_stop` · `atr_stop` · `OrderSimulator` · `rolling/expanding_walk_forward` | `BacktestResult` · `BracketResult` · `Metrics` · `StopResult` · `FillResult` · `float` |
| ♟️ **strategies** | `run` · `catalog` · `list_strategies` · `Strategy` · `register` · `StrategyContext` · `evaluate_signals` · `make_signal` | JSON-serializable payload (`strategies/SCHEMA.md`) |

## 🎯 Numerical correctness

The most common TA bug is confusing **Wilder smoothing** (`α = 1/N`, used by RSI/ATR/ADX) with the
**standard EMA** (`α = 2/(N+1)`). AlphaMetrics centralizes both in `core/smoothing.py` and uses each
deliberately, so values match TA-Lib where a reference exists. All inputs pass through centralized
validation. Functions raise `ValueError`/`TypeError` on bad data rather than silently returning `NaN`
(NaNs in output only ever come from an indicator's natural warm-up period).

---

# 🛠️ Usage & development

## Installation

Requires **Python ≥ 3.12**.

```bash
python -m venv .venv
# Windows:  .venv\Scripts\Activate.ps1
# Unix:     source .venv/bin/activate

pip install -e ".[dev,stats]"
```

Reproducible alternative via pinned lock files:

```bash
pip install -r requirements.txt        # runtime (includes the stats stack)
pip install -r requirements-dev.txt    # + dev tooling (pytest, black, ruff, mypy)
```

## Project layout & imports

```
src/         core · trend · momentum · volatility · volume · structure · candles
             sessions · intraday · risk · stats · quant · systems · strategies
             alphametrics (top-level re-exports)                          ← Sources Root
tests/       pytest suite (mirrors src/), fixtures in conftest.py
docs/        AlphaMetrics.md · Reference.md · Strategies.md
```

`src/` is a **flat layout**: each subpackage is a top-level importable package. Import directly:

```python
from trend.sma import sma
from risk.sharpe import sharpe_ratio
```

Every public function is also re-exported by the `alphametrics` convenience package:

```python
from alphametrics import atr, swing_points, simulate_bracket
```

Strategies run through `strategies.run` (see [`docs/Strategies.md`](docs/Strategies.md)):

```python
from strategies import StrategyContext, catalog, run

ctx = StrategyContext(symbol="BTCUSDT", tf="5m", tick_size=0.1, base_1m=df_1m)
payload = run("ema_ribbon_pullback", df_5m, {"rr": 2.5}, ctx, tail=500)
[c["id"] for c in catalog()]
```

> In PyCharm, mark `src/` as **Sources Root** (right-click → *Mark Directory as → Sources Root*) so the
> IDE resolves these imports. On the CLI the editable install and `pytest` (`pythonpath = ["src"]`)
> handle it automatically.

## Optional dependencies

The core (`numpy`, `pandas`, `scipy`) covers everything except a few advanced models, which are guarded
by `ImportError` so the library works without them:

| Extra | Adds | Unlocks |
|---|---|---|
| `stats` | `statsmodels` · `arch` · `pmdarima` | `stats.timeseries` (`fit_arima`, `fit_garch`, `auto_arima`), HAC regression |
| `sklearn` | `scikit-learn` | `stats.correlation.covariance_shrinkage` (Ledoit-Wolf) |

```bash
pip install -e ".[stats]"      # or ".[sklearn]" / ".[all]"
```

## Running tests

```bash
pytest                 # 4487 tests across the 14 subpackages
```

## Dev tooling

```bash
ruff check .           # lint
black .                # format (line length 99)
mypy src               # strict type checking
```

## Documentation

- [`docs/AlphaMetrics.md`](docs/AlphaMetrics.md): formulas, edge cases, Wilder-vs-EMA deep dive and
  TA-Lib validation of the original core.
- [`docs/Reference.md`](docs/Reference.md): full 0.2.0 API inventory (signature, output, warm-up).
- [`docs/Strategies.md`](docs/Strategies.md): strategy contract, catalog, stops, costs and exits.

## License

To be defined: no `LICENSE` file yet. Add one before publishing or sharing.
