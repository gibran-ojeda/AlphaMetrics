# AlphaMetrics — Referencia de la API (0.2.0)

Inventario de la API pública de AlphaMetrics (`src/`, layout plano), generado leyendo el código real (`inspect` sobre cada `__init__`) y midiendo el warm-up ejecutando cada indicador. Cada función se puede importar del nivel superior (`from alphametrics import atr, swing_points`) o de su subpaquete (`from volatility import atr`).

## Convenciones

- **Entradas**: `pd.Series` por columna (`high`, `low`, `close`, `volume`, ...) alineadas al mismo índice; `anchor` es una `Series` bool con `True` en la primera barra de cada sesión / periodo. Las funciones son puras y no mutan sus argumentos.
- **Salidas**: `Series` float64 con el mismo índice, salvo señales bool / int8 (`+1` / `-1` / `0`) documentadas; `DataFrame` o dataclass frozen de `Series` cuando hay varias salidas.
- **Causalidad**: el valor en la barra *t* solo depende de barras <= *t*. Lo que necesita confirmación futura (swings, fractales, ZigZag, divergencias) se publica en la barra de confirmación y expone aparte la posición real del pivote. Nunca se usa `shift(-k)` salvo la salida `chikou` de Ichimoku, que es un desplazamiento hacia atrás por definición.
- **Series cortas**: devuelven NaN (series / dataclasses de series NaN con el mismo índice), no lanzan. Los parámetros inválidos (`period < 1`, etc.) siguen lanzando `ValueError`.
- **Robustez**: volumen 0, rango 0 (`high == low`), series constantes y NaN intermedios no producen `inf`; dan NaN o el valor neutro documentado.
- **Warm-up** (columna de las tablas): número de barras iniciales NaN con los parámetros por defecto, es decir, el primer valor válido está en esa posición (`19` = primer valor en la barra 20). Se mide ejecutando la función sobre un frame sintético de 1m de 3 000 barras (los parámetros obligatorios sin valor por defecto, como `period` o `window`, valen 20). `a–b` indica que las salidas del resultado tienen distinto warm-up (de la más rápida a la más lenta). `—` = señal bool / int sin NaN de arranque (si el warm-up se rellena con `False` / `0` se indica aparte); `n/a` = función sin serie temporal (escalares, tablas de zonas, utilidades).
- **Nombres**: ningún nombre se repite entre subpaquetes. Dos no se reexportan en el nivel superior y se usan por subpaquete: `momentum.momentum` (`alphametrics.momentum` es el subpaquete) y `systems.Side` (alias genérico).

## Resumen por subpaquete

| Subpaquete | Funciones públicas | Tipos y constantes | Contenido |
|---|---:|---:|---|
| `core` | 5 | 9 | Validación de entradas, suavizados de Wilder / EMA y dataclasses de resultado compartidas. |
| `stats` | 4 | 0 | Retornos, z-score rolling y semivida de reversión a la media. |
| `trend` | 26 | 6 | Medias móviles, MACD, RSI, estocástico, Ichimoku, Donchian, SuperTrend, PSAR, regresión lineal, Aroon y Vortex. |
| `momentum` | 22 | 6 | Osciladores de momentum, cruces y divergencias precio / oscilador. |
| `volatility` | 26 | 2 | Bandas, ATR / ADX, VWAP, estimadores de volatilidad por rango, squeeze y regímenes. |
| `volume` | 17 | 1 | Delta y CVD de taker, volumen relativo, flujo de dinero, VWAP anclado y perfiles de volumen. |
| `structure` | 29 | 2 | Swings, estructura de mercado (BOS / CHoCH), liquidez, FVG, order blocks, niveles de sesión, Fibonacci, soportes / resistencias, números redondos y rangos. |
| `candles` | 21 | 0 | Anatomía de la vela y patrones de velas (todo vectorizado, causal). |
| `sessions` | 12 | 3 | Anclas de sesión / día / semana / mes y ventanas de sesión (killzones) para mercados 24/7. |
| `intraday` | 9 | 2 | Resampleo OHLCV, alineación de temporalidad mayor sin look-ahead, huecos y aritmética de temporalidades. |
| `systems` | 30 | 12 | Niveles, simulación de brackets, dimensionado por riesgo, métricas de operaciones, rango de apertura, Chandelier, costes y backtest. |
| `risk` | 8 | 0 | Sharpe, Sortino, drawdown, VaR y CVaR (sobre retornos, no sobre velas). |
| `quant` | 9 | 3 | Black-Scholes, CAPM, trayectorias Monte Carlo y optimización de carteras (sobre retornos / escalares). |
| **Total** | **218** | **46** | 217 funciones en el nivel superior (`momentum` solo por subpaquete) |

## `core`

Validación de entradas, suavizados de Wilder / EMA y dataclasses de resultado compartidas.

| Función | Firma | Devuelve | Warm-up | Qué mide |
|---|---|---|---|---|
| `validate_ohlcv` | `validate_ohlcv(df, require_volume=True)` | `DataFrame` (`open`, `high`, `low`, `close`, `volume`) | n/a | Valida y limpia un DataFrame OHLCV (columnas, NaN, high >= low/open/close, volumen >= 0) y lo devuelve en float64 y ordenado. |
| `validate_period` | `validate_period(period, name='period')` | `None` | n/a | Comprueba que un periodo sea un entero positivo; lanza `ValueError` si no. |
| `validate_series` | `validate_series(series, name='input', min_length=1)` | `Series` float64 | n/a | Comprueba que la entrada sea una `Series` y devuelve una copia float64; lanza si es más corta que `min_length`. |
| `wilder_smooth` | `wilder_smooth(series, period)` | `Series` float64 | 19 | Suavizado de Wilder (alpha = 1/periodo) sembrado con la media de los primeros `period` valores. |
| `ema_smooth` | `ema_smooth(series, period, sma_seed=True)` | `Series` float64 | 19 | EMA estándar (alpha = 2/(periodo+1)) con semilla SMA o con el primer valor (`sma_seed`). |

Tipos y constantes:

| Nombre | Tipo | Campos | Descripción |
|---|---|---|---|
| `ADXResult` | dataclass (frozen) | `adx`, `plus_di`, `minus_di` | Salida de `adx`: ADX, +DI, -DI. |
| `BollingerResult` | dataclass (frozen) | `upper`, `middle`, `lower`, `pct_b`, `bandwidth` | Salida de `bollinger_bands`. |
| `DonchianResult` | dataclass (frozen) | `upper`, `lower`, `mid` | Salida de `donchian`. |
| `DrawdownResult` | dataclass (frozen) | `drawdown`, `max_drawdown`, `peak_date`, `trough_date`, `recovery_date`, `duration` | Salida de `max_drawdown`: serie de drawdown, máximo y fechas. |
| `IchimokuResult` | dataclass (frozen) | `tenkan`, `kijun`, `senkou_a`, `senkou_b`, `chikou` | Salida de `ichimoku`. |
| `KeltnerResult` | dataclass (frozen) | `upper`, `middle`, `lower` | Salida de `keltner`. |
| `MACDResult` | dataclass (frozen) | `macd`, `signal`, `histogram` | Salida de `macd`. |
| `StochasticResult` | dataclass (frozen) | `k`, `d` | Salida de `stochastic` / `stochastic_fast`. |
| `VwapBandsResult` | dataclass (frozen) | `vwap`, `sigma`, `upper`, `lower` | Salida de `vwap_bands`: VWAP, sigma y bandas por cada `k`. |

## `stats`

Retornos, z-score rolling y semivida de reversión a la media.

| Función | Firma | Devuelve | Warm-up | Qué mide |
|---|---|---|---|---|
| `log_returns` | `log_returns(prices)` | `Series` float64 | 1 | Retornos logarítmicos ln(P_t / P_{t-1}). |
| `simple_returns` | `simple_returns(prices)` | `Series` float64 | 1 | Retornos simples (P_t - P_{t-1}) / P_{t-1}. |
| `rolling_zscore` | `rolling_zscore(series, window)` | `Series` float64 | 19 | Z-score rolling (x - media) / desviación muestral (ddof = 1) sobre `window` barras. |
| `half_life` | `half_life(series, window)` | `HalfLifeResult` (`phi`, `half_life`) | 39 | Phi de un AR(1) rolling y semivida de reversión a la media en barras (NaN si phi no está en (-1, 0)). |

## `trend`

Medias móviles, MACD, RSI, estocástico, Ichimoku, Donchian, SuperTrend, PSAR, regresión lineal, Aroon y Vortex.

| Función | Firma | Devuelve | Warm-up | Qué mide |
|---|---|---|---|---|
| `sma` | `sma(close, period=20)` | `Series` float64 | 19 | Media móvil simple. |
| `ema` | `ema(close, period=20, sma_seed=True)` | `Series` float64 | 19 | Media móvil exponencial (alpha = 2/(periodo+1)), semilla SMA compatible con TA-Lib. |
| `rsi` | `rsi(close, period=14)` | `Series` float64 | 14 | RSI con suavizado de Wilder (0-100), compatible con TA-Lib. |
| `macd` | `macd(close, fast_period=12, slow_period=26, signal_period=9)` | `MACDResult` (`macd`, `signal`, `histogram`) | 25 (macd) / 33 (señal e histograma) | MACD: EMA rápida - EMA lenta, línea de señal e histograma. |
| `stochastic` | `stochastic(high, low, close, fastk_period=14, slowk_period=3, slowd_period=3)` | `StochasticResult` (`k`, `d`) | 15–17 | Oscilador estocástico lento (%K suavizado y %D, 0-100). NaN si el rango de la ventana es 0 (mercado plano), como `williams_r`, `stoch_rsi` y `cci`. |
| `stochastic_fast` | `stochastic_fast(high, low, close, fastk_period=14, fastd_period=3)` | `StochasticResult` (`k`, `d`) | 13–15 | Oscilador estocástico rápido (%K y %D = SMA de %K, 0-100). NaN con rango 0. |
| `ichimoku` | `ichimoku(high, low, close, tenkan_period=9, kijun_period=26, senkou_b_period=52, displacement=26)` | `IchimokuResult` (`tenkan`, `kijun`, `senkou_a`, `senkou_b`, `chikou`) | tenkan 8, kijun 25, senkou A 51, senkou B 77; chikou 0 pero NaN en las últimas `displacement` barras | Ichimoku Kinko Hyo: tenkan, kijun, senkou A/B (desplazadas hacia delante) y chikou. |
| `donchian` | `donchian(high, low, period=20)` | `DonchianResult` (`upper`, `lower`, `mid`) | 19 | Canal de Donchian: máximo de high, mínimo de low y punto medio sobre `period` barras (incluye la barra actual). |
| `wma` | `wma(close, period=20)` | `Series` float64 | 19 | Media móvil ponderada linealmente (pesos 1..period, la más reciente pesa más). |
| `hma` | `hma(close, period=20)` | `Series` float64 | 22 | Media móvil de Hull (WMA de 2·WMA(n/2) - WMA(n) con ventana sqrt(n)): poco retardo y suave. |
| `dema` | `dema(close, period=20)` | `Series` float64 | 38 | EMA doble de Mulloy (2·EMA - EMA(EMA)). |
| `tema` | `tema(close, period=20)` | `Series` float64 | 57 | EMA triple de Mulloy (3·EMA - 3·EMA² + EMA³). |
| `vwma` | `vwma(close, volume, period=20)` | `Series` float64 | 19 | Media móvil ponderada por volumen. |
| `zlema` | `zlema(close, period=20)` | `Series` float64 | 28 | EMA de retardo cero (Ehlers / Way) sobre el precio desfasado. |
| `kama` | `kama(close, period=10, fast=2, slow=30)` | `Series` float64 | 10 | Media móvil adaptativa de Kaufman (alpha según el ratio de eficiencia). |
| `ma_ribbon` | `ma_ribbon(close, periods=(8, 13, 21, 34, 55), kind='ema')` | `DataFrame` (`ema_8`, `ema_13`, `ema_21`, `ema_34`, `ema_55`) | periodo mínimo - 1 (7 con los valores por defecto) hasta periodo máximo - 1 (54) | Cinta de medias móviles: una columna por periodo (ema, sma, wma, hma, dema, tema o zlema). |
| `ribbon_state` | `ribbon_state(ribbon)` | `Series` int | sin warm-up (0 con la cinta incompleta) | Clasifica el orden de la cinta en cada barra: +1 apilada alcista, -1 apilada bajista, 0 enredada. |
| `ribbon_width` | `ribbon_width(ribbon, close=None)` | `Series` float64 | 54 | Anchura relativa de la cinta (compresión / expansión). |
| `ma_cross` | `ma_cross(fast, slow)` | `Series` int | sin warm-up (0 mientras haya NaN) | Detecta cruces entre dos medias móviles (+1 cruce al alza, -1 a la baja, 0 nada). |
| `supertrend` | `supertrend(high, low, close, period=10, multiplier=3.0)` | `SuperTrendResult` (`line`, `direction`, `upper`, `lower`) | 10 | SuperTrend: línea y dirección según bandas de ATR de Wilder con memoria. |
| `psar` | `psar(high, low, af_start=0.02, af_step=0.02, af_max=0.2)` | `PsarResult` (`sar`, `direction`) | 1 | Parabolic SAR de Wilder y su dirección (+1 largo / -1 corto). |
| `linreg` | `linreg(close, period=20)` | `LinRegResult` (`value`, `slope`, `intercept`, `r_squared`) | 19 | Recta de regresión por mínimos cuadrados rolling: valor, pendiente, ordenada y R². |
| `linreg_channel` | `linreg_channel(close, period=20, num_std=2.0)` | `LinRegChannelResult` (`middle`, `upper`, `lower`) | 19 | Canal de regresión lineal: recta ± `num_std` desviaciones típicas de los residuos. |
| `aroon` | `aroon(high, low, period=25)` | `AroonResult` (`up`, `down`, `oscillator`) | 25 | Aroon: antigüedad del máximo / mínimo de las últimas `period` barras (0-100) y su oscilador. |
| `vortex` | `vortex(high, low, close, period=14)` | `VortexResult` (`plus`, `minus`) | 14 | Indicador Vortex (VI+ y VI-): movimiento direccional sobre el rango verdadero. |
| `trend_slope_normalized` | `trend_slope_normalized(series, period, atr_series, lag=1)` | `Series` float64 | 20 | Pendiente de la EMA expresada en unidades de ATR por barra. |

Tipos y constantes:

| Nombre | Tipo | Campos | Descripción |
|---|---|---|---|
| `SuperTrendResult` | dataclass (frozen) | `line`, `direction`, `upper`, `lower` | Salida de `supertrend`. |
| `PsarResult` | dataclass (frozen) | `sar`, `direction` | Salida de `psar`. |
| `LinRegResult` | dataclass (frozen) | `value`, `slope`, `intercept`, `r_squared` | Salida de `linreg`. |
| `LinRegChannelResult` | dataclass (frozen) | `middle`, `upper`, `lower` | Salida de `linreg_channel`. |
| `AroonResult` | dataclass (frozen) | `up`, `down`, `oscillator` | Salida de `aroon`. |
| `VortexResult` | dataclass (frozen) | `plus`, `minus` | Salida de `vortex`. |

## `momentum`

Osciladores de momentum, cruces y divergencias precio / oscilador.

| Función | Firma | Devuelve | Warm-up | Qué mide |
|---|---|---|---|---|
| `accelerator_oscillator` | `accelerator_oscillator(high, low, fast=5, slow=34, smooth=5)` | `Series` float64 | 37 | Oscilador acelerador (Williams): AO menos su SMA. |
| `awesome_oscillator` | `awesome_oscillator(high, low, fast=5, slow=34)` | `Series` float64 | 33 | Oscilador Awesome: SMA rápida - SMA lenta del precio medio (high+low)/2. |
| `cci` | `cci(high, low, close, period=20, constant=0.015)` | `Series` float64 | 19 | Commodity Channel Index de Lambert sobre el precio típico. |
| `cmo` | `cmo(close, period=14)` | `Series` float64 | 14 | Oscilador de momentum de Chande (-100 a 100). |
| `connors_rsi` | `connors_rsi(close, rsi_period=3, streak_period=2, rank_period=100)` | `ConnorsRsiResult` (`connors_rsi`, `rsi`, `streak`, `streak_rsi`, `percent_rank`) | 101 (línea compuesta); componentes: racha 0, RSI 3, RSI de la racha 2, percent rank 101 | RSI de Connors = media de RSI(close), RSI(racha) y percent rank del ROC de 1 barra. |
| `crossover` | `crossover(a, b)` | `Series` bool | sin warm-up (False en la primera barra) | `a` cruza por encima de `b` en esta barra (bool). |
| `crossunder` | `crossunder(a, b)` | `Series` bool | sin warm-up (False en la primera barra) | `a` cruza por debajo de `b` en esta barra (bool). |
| `divergence` | `divergence(price, oscillator, pivot_left=3, pivot_right=3, max_bars=60, *, high=None, low=None)` | `DataFrame` (`bullish_regular`, `bearish_regular`, `bullish_hidden`, `bearish_hidden`, `low_pivot_pos`, `low_prev_pivot_pos`, `high_pivot_pos`, `high_prev_pivot_pos`) | sin warm-up fijo: primera señal tras dos pivotes confirmados (>= 2·(pivot_left + pivot_right) + 2 barras) | Divergencias regulares y ocultas alcistas / bajistas entre precio y oscilador, publicadas en la barra de confirmación. |
| `fisher_transform` | `fisher_transform(high, low, period=9)` | `FisherResult` (`fisher`, `trigger`) | 8–9 | Transformada de Fisher de Ehlers (formulación TradingView) y su línea trigger. |
| `mfi` | `mfi(high, low, close, volume, period=14)` | `Series` float64 | 14 | Money Flow Index (RSI ponderado por volumen); NaN si no hay flujo en toda la ventana. |
| `momentum` | `momentum(close, period=10)` | `Series` float64 | 10 | Momentum: diferencia de precio a `period` barras. Solo accesible como `momentum.momentum`. |
| `percent_rank` | `percent_rank(series, period=100)` | `Series` float64 | 100 | Percent rank de Connors: % de las `period` barras previas estrictamente menores que la actual. |
| `ppo` | `ppo(close, fast=12, slow=26, signal=9)` | `PpoResult` (`ppo`, `signal`, `histogram`) | 25 (ppo) / 33 (señal e histograma) | Percentage Price Oscillator: (EMA rápida - EMA lenta)/EMA lenta, señal e histograma. |
| `roc` | `roc(close, period=12)` | `Series` float64 | 12 | Rate of Change en porcentaje a `period` barras. |
| `rsi_streak` | `rsi_streak(close, period=2)` | `Series` float64 | 2 | RSI de Wilder de la racha de cierres alcistas / bajistas (2.º componente del RSI de Connors). |
| `stoch_rsi` | `stoch_rsi(close, rsi_period=14, stoch_period=14, k_smooth=3, d_smooth=3)` | `StochRsiResult` (`k`, `d`) | 29–31 | RSI estocástico (Chande y Kroll) con %K y %D suavizados, 0-100. |
| `threshold_cross` | `threshold_cross(series, level, direction='up')` | `Series` bool | sin warm-up (False mientras haya NaN) | Cruce de una serie con un nivel (fijo o variable) hacia arriba, abajo o ambos. |
| `trix` | `trix(close, period=15, signal=9)` | `TrixResult` (`trix`, `signal`) | 43–51 | TRIX: variación porcentual a 1 barra de una EMA triple, y su señal. |
| `tsi` | `tsi(close, long=25, short=13, signal=13)` | `TsiResult` (`tsi`, `signal`) | 37–49 | True Strength Index de Blau (-100 a 100) y su señal EMA. |
| `ultimate_oscillator` | `ultimate_oscillator(high, low, close, p1=7, p2=14, p3=28)` | `Series` float64 | 28 | Oscilador Ultimate de Williams (media ponderada de tres ventanas de presión compradora). |
| `updown_streak` | `updown_streak(close)` | `Series` float64 | 0 | Racha de cierres consecutivos al alza (+k) o a la baja (-k); 0 si el cierre no cambia. |
| `williams_r` | `williams_r(high, low, close, period=14)` | `Series` float64 | 13 | Williams %R (-100 a 0) sobre el rango de `period` barras. |

Tipos y constantes:

| Nombre | Tipo | Campos | Descripción |
|---|---|---|---|
| `ConnorsRsiResult` | dataclass (frozen) | `connors_rsi`, `rsi`, `streak`, `streak_rsi`, `percent_rank` | Salida de `connors_rsi` con todos sus componentes. |
| `FisherResult` | dataclass (frozen) | `fisher`, `trigger` | Salida de `fisher_transform`. |
| `PpoResult` | dataclass (frozen) | `ppo`, `signal`, `histogram` | Salida de `ppo`. |
| `StochRsiResult` | dataclass (frozen) | `k`, `d` | Salida de `stoch_rsi`. |
| `TrixResult` | dataclass (frozen) | `trix`, `signal` | Salida de `trix`. |
| `TsiResult` | dataclass (frozen) | `tsi`, `signal` | Salida de `tsi`. |

## `volatility`

Bandas, ATR / ADX, VWAP, estimadores de volatilidad por rango, squeeze y regímenes.

| Función | Firma | Devuelve | Warm-up | Qué mide |
|---|---|---|---|---|
| `bollinger_bands` | `bollinger_bands(close, period=20, num_std=2.0)` | `BollingerResult` (`upper`, `middle`, `lower`, `pct_b`, `bandwidth`) | 19 | Bandas de Bollinger (SMA ± k·desviación poblacional, ddof = 0), %B y ancho de banda. |
| `true_range` | `true_range(high, low, close)` | `Series` float64 | 0 | Rango verdadero: max(H-L, \|H-C_prev\|, \|L-C_prev\|); la primera barra usa H-L. |
| `atr` | `atr(high, low, close, period=14)` | `Series` float64 | 14 | Average True Range con suavizado de Wilder. |
| `adx` | `adx(high, low, close, period=14)` | `ADXResult` (`adx`, `plus_di`, `minus_di`) | 14 (+DI, -DI) / 28 (ADX) | ADX, +DI y -DI de Wilder: fuerza de la tendencia (no su dirección). |
| `keltner` | `keltner(high, low, close, period=20, atr_mult=1.5)` | `KeltnerResult` (`upper`, `middle`, `lower`) | 19–20 | Canal de Keltner: EMA ± `atr_mult`·ATR de Wilder. |
| `vwap` | `vwap(high, low, close, volume)` | `Series` float64 | 0 | VWAP con reinicio diario automático. |
| `vwap_bands` | `vwap_bands(high, low, close, volume, anchor, ks=(1.0, 2.0, 3.0))` | `VwapBandsResult` (`vwap`, `sigma`, `upper`, `lower`) | 0 | VWAP anclado con bandas de sigma ponderadas por volumen (una columna por `k`). |
| `obv` | `obv(close, volume)` | `Series` float64 | 0 | On Balance Volume: volumen acumulado con signo según el cierre. |
| `adl` | `adl(high, low, close, volume)` | `Series` float64 | 0 | Línea de acumulación / distribución (flujo de dinero acumulado). |
| `atr_bands` | `atr_bands(high, low, close, period=14, mult=2.0, basis='close')` | `AtrBandsResult` (`upper`, `lower`, `atr`) | 14 | Bandas a `mult` ATR de una base de precio (útiles como stops). |
| `atr_percentile` | `atr_percentile(high, low, close, period=14, lookback=200, min_periods=None)` | `Series` float64 | 213 | Percentil rolling (0-100) del ATR actual dentro de su ventana `lookback`. |
| `bollinger_bandwidth_percentile` | `bollinger_bandwidth_percentile(close, period=20, num_std=2.0, lookback=120, min_periods=None)` | `Series` float64 | 138 | Percentil rolling (0-100) del ancho de banda de Bollinger (detecta compresión). |
| `choppiness_index` | `choppiness_index(high, low, close, period=14)` | `Series` float64 | 13 | Choppiness Index (0-100): alto = mercado lateral, bajo = tendencia. |
| `efficiency_ratio` | `efficiency_ratio(close, period=10)` | `Series` float64 | 10 | Ratio de eficiencia de Kaufman: desplazamiento neto / recorrido total. |
| `garman_klass` | `garman_klass(open_, high, low, close, window, periods_per_year)` | `Series` float64 | 19 | Volatilidad Garman-Klass rolling anualizada (usa OHLC). |
| `narrow_range` | `narrow_range(high, low, n=7)` | `Series` bool | n - 1 barras con False | Marca las barras NR-n de Crabel: el rango más estrecho de las últimas `n`. |
| `natr` | `natr(high, low, close, period=14)` | `Series` float64 | 14 | ATR normalizado: ATR como % del cierre. |
| `parkinson` | `parkinson(high, low, window, periods_per_year)` | `Series` float64 | 19 | Volatilidad de Parkinson rolling anualizada (rango high-low). |
| `periods_per_year_for` | `periods_per_year_for(tf_minutes, trading_minutes_per_day=1440, days_per_year=365)` | `float` | n/a | Número de barras de `tf_minutes` minutos que caben en un año (1440 min/día, 365 días por defecto). |
| `range_expansion` | `range_expansion(high, low, period=20)` | `Series` float64 | 20 | Rango de la barra dividido entre el rango medio de las barras previas. |
| `realized_volatility` | `realized_volatility(close, window, periods_per_year)` | `Series` float64 | 20 | Desviación típica rolling anualizada de los retornos logarítmicos. |
| `rogers_satchell` | `rogers_satchell(open_, high, low, close, window, periods_per_year)` | `Series` float64 | 19 | Volatilidad Rogers-Satchell rolling anualizada (robusta a la deriva). |
| `squeeze` | `squeeze(high, low, close, bb_period=20, bb_std=2.0, kc_period=20, kc_mult=1.5, mom_period=20)` | `SqueezeResult` (`on`, `fired`, `momentum`, `bars_in_squeeze`) | 38 (momentum); `on`/`fired` False y contador 0 mientras las bandas calientan | TTM Squeeze: Bollinger dentro de Keltner (`on`), disparo (`fired`), contador y momentum por regresión lineal. |
| `ulcer_index` | `ulcer_index(close, period=14)` | `Series` float64 | 26 | Ulcer Index: raíz cuadrática media de la caída porcentual desde el máximo rolling. |
| `volatility_regime` | `volatility_regime(high, low, close, atr_period=14, lookback=200, low_pct=25, high_pct=75)` | `Series` int | 0 (neutral hasta que existe el percentil: atr_period + lookback - 1 barras) | Régimen de volatilidad por percentil de ATR: -1 baja, 0 normal, +1 alta. |
| `yang_zhang` | `yang_zhang(open_, high, low, close, window, periods_per_year)` | `Series` float64 | 20 | Volatilidad Yang-Zhang rolling anualizada (robusta a deriva y gaps). |

Tipos y constantes:

| Nombre | Tipo | Campos | Descripción |
|---|---|---|---|
| `AtrBandsResult` | dataclass (frozen) | `upper`, `lower`, `atr` | Salida de `atr_bands`. |
| `SqueezeResult` | dataclass (frozen) | `on`, `fired`, `momentum`, `bars_in_squeeze` | Salida de `squeeze`. |

## `volume`

Delta y CVD de taker, volumen relativo, flujo de dinero, VWAP anclado y perfiles de volumen.

| Función | Firma | Devuelve | Warm-up | Qué mide |
|---|---|---|---|---|
| `volume_delta` | `volume_delta(volume, taker_buy_volume)` | `Series` float64 | 0 | Delta de volumen por barra: compras agresivas menos ventas agresivas. |
| `delta_ratio` | `delta_ratio(volume, taker_buy_volume)` | `Series` float64 | 0 | Delta normalizado por el volumen de la barra, en [-1, 1] (NaN si volumen 0). |
| `cvd` | `cvd(volume, taker_buy_volume, anchor=None, on_gap='carry')` | `Series` float64 | 0 | Delta de volumen acumulado (CVD), con reinicio opcional en cada ancla de sesión. |
| `delta_divergence_bars` | `delta_divergence_bars(close, delta, open_=None)` | `Series` bool | sin warm-up (False en la primera barra) | Marca las barras cuya dirección de cierre contradice el signo del delta. |
| `rvol` | `rvol(volume, lookback=20, by='time_of_day', min_periods=None, *, fallback='none', fallback_period=20)` | `Series` float64 (`RvolResult(rvol, fallback)` con `fallback='simple'`) | min_periods ocurrencias previas del mismo hueco (20 días con los valores por defecto) | Volumen relativo frente al mismo hueco horario de días / semanas anteriores. `fallback='simple'` usa `rvol_simple` donde falta historia del hueco y devuelve la máscara de esas barras. |
| `rvol_simple` | `rvol_simple(volume, period=20)` | `Series` float64 | 20 | Volumen relativo frente a la media de las `period` barras previas. |
| `volume_spike` | `volume_spike(volume, period=20, z=2.0)` | `Series` bool | `period` barras con False | Marca barras con volumen atípico al alza (z-score robusto con MAD). |
| `cmf` | `cmf(high, low, close, volume, period=20)` | `Series` float64 | 19 | Chaikin Money Flow en [-1, 1] (flujo de dinero sobre el volumen de la ventana). |
| `force_index` | `force_index(close, volume, period=13)` | `Series` float64 | 13 | Force Index de Elder: EMA de (cambio de cierre · volumen). |
| `ease_of_movement` | `ease_of_movement(high, low, volume, period=14, divisor=10000.0)` | `Series` float64 | 14 | Ease of Movement de Arms (suavizado con SMA). |
| `anchored_vwap` | `anchored_vwap(high, low, close, volume, anchor, source='hlc3', open_=None)` | `Series` float64 | sin warm-up (NaN antes de la primera ancla) | VWAP que se reinicia en cada `True` de `anchor`. |
| `anchored_vwap_from` | `anchored_vwap_from(high, low, close, volume, start, source='hlc3', open_=None)` | `Series` float64 | NaN hasta la barra `start` | VWAP anclado en un único instante (por ejemplo un swing o un evento). |
| `volume_profile` | `volume_profile(high, low, close, volume, bins=50, tick_size=None, value_area=0.7, method='uniform', taker_buy_volume=None, max_bins=10000)` | `VolumeProfileResult` (`prices`, `volumes`, `bin_edges`, `poc`, `vah`, `val`, `total_volume`, `value_area_volume`, `buy_volumes`, `sell_volumes`) | n/a (se calcula sobre el tramo que se pase) | Perfil de volumen por precio de un tramo de barras: histograma, POC, VAH y VAL. |
| `session_volume_profile` | `session_volume_profile(high, low, close, volume, anchor, tick_size=None, bin_pct=0.001, value_area=0.7, method='uniform', max_bins=10000)` | `DataFrame` (`poc`, `vah`, `val`) | sin warm-up (NaN antes de la primera ancla) | POC / VAH / VAL en desarrollo de la sesión actual (causal). |
| `prev_session_profile` | `prev_session_profile(high, low, close, volume, anchor, tick_size=None, bin_pct=0.001, value_area=0.7, method='uniform', max_bins=10000, min_bars=None)` | `DataFrame` (`poc`, `vah`, `val`) | 1ª sesión completa (1440 barras en 1m con ancla diaria) | POC / VAH / VAL de la sesión previa COMPLETA, mantenidos durante la actual. `min_bars` descarta sesiones de referencia cortas (huecos). |
| `high_volume_nodes` | `high_volume_nodes(profile, smooth=3, min_prominence=0.1, max_nodes=None)` | `DataFrame` (`price`, `volume`, `smoothed`, `prominence`) | n/a | Nodos de alto volumen: máximos locales del perfil suavizado. |
| `low_volume_nodes` | `low_volume_nodes(profile, smooth=3, min_prominence=0.1, max_nodes=None)` | `DataFrame` (`price`, `volume`, `smoothed`, `prominence`) | n/a | Nodos de bajo volumen: mínimos locales del perfil suavizado. |

Tipos y constantes:

| Nombre | Tipo | Campos | Descripción |
|---|---|---|---|
| `VolumeProfileResult` | dataclass (frozen) | `prices`, `volumes`, `bin_edges`, `poc`, `vah`, `val`, `total_volume`, `value_area_volume`, `buy_volumes`, `sell_volumes` | Histograma volumen-precio de un tramo con POC, VAH, VAL y reparto compra / venta. |

## `structure`

Swings, estructura de mercado (BOS / CHoCH), liquidez, FVG, order blocks, niveles de sesión, Fibonacci, soportes / resistencias, números redondos y rangos.

| Función | Firma | Devuelve | Warm-up | Qué mide |
|---|---|---|---|---|
| `swing_points` | `swing_points(high, low, left=3, right=3)` | `DataFrame` (`swing_high`, `swing_high_idx`, `swing_low`, `swing_low_idx`) | sin warm-up fijo: primer pivote confirmable en la barra left + right | Swing highs / lows (pivotes) publicados en su barra de confirmación, con su posición real. |
| `last_swing_levels` | `last_swing_levels(high, low, left=3, right=3)` | `DataFrame` (`last_high`, `last_high_idx`, `prev_high`, `prev_high_idx`, `last_low`, `last_low_idx`, `prev_low`, `prev_low_idx`) | NaN hasta confirmar 1 (último) o 2 (penúltimo) swings de cada tipo | Último y penúltimo swing high / low confirmados, propagados hacia delante. |
| `fractals` | `fractals(high, low)` | `DataFrame` (`swing_high`, `swing_high_idx`, `swing_low`, `swing_low_idx`) | sin warm-up fijo: primer fractal confirmable en la barra 4 | Fractales de Williams: `swing_points` con left = right = 2. |
| `zigzag` | `zigzag(high, low, threshold_pct=None, atr_mult=None, close=None, atr_period=14)` | `DataFrame` (`zz_high`, `zz_high_idx`, `zz_low`, `zz_low_idx`, `direction`) | sin warm-up fijo: NaN hasta confirmar el primer pivote | ZigZag causal: pivotes publicados cuando la reversión (% o múltiplos de ATR) los confirma. |
| `market_structure` | `market_structure(high, low, close, left=3, right=3, break_on='close')` | `DataFrame` (`trend`, `swing_trend`, `bos_up`, `bos_down`, `choch_up`, `choch_down`, `broken_level`, `broken_idx`) | NaN / False hasta confirmar los primeros swings (17 barras en el frame de prueba) | Tendencia, BOS y CHoCH a partir de swings confirmados. |
| `liquidity_sweep` | `liquidity_sweep(high, low, close, left=3, right=3, lookback=50, reclaim_within=1)` | `DataFrame` (`sweep_high`, `swept_level_high`, `swept_idx_high`, `sweep_extreme_high`, `sweep_low`, `swept_level_low`, `swept_idx_low`, `sweep_extreme_low`) | sin warm-up fijo: eventos tras el primer swing (left + right barras) | Barridos de liquidez de swing highs / lows confirmados (mecha que los supera y recupera). |
| `sweep_levels` | `sweep_levels(high, low, close, levels, reclaim_within=1)` | `SweepResult(events, levels, pierced)` | n/a (cada nivel vive desde su `birth`) | La regla de `liquidity_sweep` para niveles arbitrarios (`price`, `side` ±1, `birth`, `expiry`; opcionales `origin`, `kind`, `merge_into`): eventos de barrido, vida de cada nivel (estado, perforación, fin, extremo de la mecha, fusiones) y perforación por vela. Causal. `liquidity_sweep` es un envoltorio con los swings confirmados. |
| `equal_highs` | `equal_highs(high, low, close, left=3, right=3, tolerance_atr=0.1, atr_period=14, lookback=50)` | `DataFrame` (`equal_high`, `level`, `first_idx`, `second_idx`) | sin warm-up fijo: eventos esporádicos | Máximos iguales (doble techo) entre swing highs confirmados, con tolerancia en ATR. |
| `equal_lows` | `equal_lows(high, low, close, left=3, right=3, tolerance_atr=0.1, atr_period=14, lookback=50)` | `DataFrame` (`equal_low`, `level`, `first_idx`, `second_idx`) | sin warm-up fijo: eventos esporádicos | Mínimos iguales (doble suelo); espejo de `equal_highs`. |
| `fair_value_gaps` | `fair_value_gaps(high, low, close, min_size_atr=0.0, atr_period=14)` | `DataFrame` (`fvg_bull`, `fvg_bear`, `gap_top`, `gap_bottom`) | sin warm-up fijo: primer FVG posible en la 3.ª barra | Eventos de Fair Value Gap (hueco entre la vela 1 y la 3) alineados al índice. |
| `fvg_zones` | `fvg_zones(high, low, close, min_size_atr=0.0, atr_period=14, fill='touch')` | `DataFrame` (`created_at`, `created_time`, `origin_idx`, `origin_time`, `top`, `bottom`, `side`, `filled_at`, `filled_time`) | n/a (tabla de zonas; puede estar vacía) | FVG como tabla de zonas (una fila por zona) con su mitigación. |
| `active_zones_at` | `active_zones_at(zones, t)` | `DataFrame` (`created_at`, `created_time`, `origin_idx`, `origin_time`, `top`, `bottom`, `side`, `filled_at`, `filled_time`) | n/a | Zonas conocidas y aún sin mitigar al cierre de la barra `t`. |
| `order_blocks` | `order_blocks(open, high, low, close, left=3, right=3, break_on='close', fill='touch')` | `DataFrame` (`created_at`, `created_time`, `origin_idx`, `origin_time`, `top`, `bottom`, `side`, `filled_at`, `filled_time`) | n/a (tabla de zonas; puede estar vacía) | Order blocks (heurístico) generados por rupturas de estructura, como tabla de zonas. |
| `pivot_points` | `pivot_points(high, low, close, anchor, method='classic', min_bars=None)` | `DataFrame` (`pp`, `r1`, `r2`, `r3`, `s1`, `s2`, `s3`) | 1ª sesión completa (1440 barras en 1m con ancla diaria) | Puntos pivote (clásico, fibonacci...) de cada sesión a partir de H/L/C de la previa. |
| `prev_session_levels` | `prev_session_levels(high, low, close, anchor, min_bars=None)` | `DataFrame` (`prev_high`, `prev_low`, `prev_close`) | 1ª sesión completa (1440 barras en 1m con ancla diaria) | High, low y close de la sesión previa completa, constantes dentro de la sesión actual. Regla de sesión de referencia: el tramo previo al primer ancla nunca es referencia; no marcar ancla en una primera vela a mitad de sesión (`kit.session_anchor_for(..., drop_partial=True)`); `min_bars` descarta referencias con poca cobertura. |
| `session_levels` | `session_levels(open, high, low, anchor)` | `DataFrame` (`session_open`, `session_high`, `session_low`) | 0 | Open, high y low en desarrollo de la sesión actual. |
| `initial_balance` | `initial_balance(high, low, anchor, bars)` | `DataFrame` (`ib_high`, `ib_low`, `ib_complete`) | bars - 1 barras NaN en cada sesión | Initial Balance: rango de las primeras `bars` barras de cada sesión. |
| `ib_ext` | `ib_ext(ib_high, ib_low, mult=(1.5, 2.0))` | `DataFrame` (`ext_up_1.5`, `ext_down_1.5`, `ext_up_2.0`, `ext_down_2.0`) | NaN mientras el IB no está completo | Extensiones del rango del Initial Balance (múltiplos de su amplitud). |
| `fib_retracement` | `fib_retracement(swing_high_price, swing_low_price, direction, levels=(0.236, 0.382, 0.5, 0.618, 0.786))` | `dict[float, float]` | n/a | Precios de retroceso de Fibonacci de un impulso. |
| `fib_extensions` | `fib_extensions(swing_high_price, swing_low_price, direction, levels=(1.272, 1.618, 2.0, 2.618))` | `dict[float, float]` | n/a | Precios de extensión (proyección) de Fibonacci de un impulso. |
| `fib_levels_last_swing` | `fib_levels_last_swing(high, low, close, left=3, right=3, levels=(0.236, 0.382, 0.5, 0.618, 0.786), extensions=(1.272, 1.618, 2.0, 2.618))` | `DataFrame` (`direction`, `swing_high`, `swing_high_idx`, `swing_low`, `swing_low_idx`, `fib_0.236`, `fib_0.382`, `fib_0.5`, `fib_0.618`, `fib_0.786`, `ext_1.272`, `ext_1.618`, `ext_2.0`, `ext_2.618`) | NaN hasta confirmar un swing high y un swing low | Niveles de Fibonacci (retrocesos y extensiones) del último impulso confirmado, alineados al índice. |
| `sr_levels` | `sr_levels(high, low, close, left=3, right=3, tolerance_atr=0.5, min_touches=2, lookback=500, atr_period=14)` | `DataFrame` (`price`, `n_touches`, `n_highs`, `n_lows`, `first_touch`, `last_touch`, `first_time`, `last_time`, `type`, `distance_atr`) | n/a (tabla de niveles; puede estar vacía) | Tabla de soportes / resistencias a partir de swings agrupados (toques mínimos, tolerancia en ATR). |
| `sr_levels_causal` | `sr_levels_causal(high, low, close, left=3, right=3, tolerance_atr=0.5, min_touches=2, lookback=500, atr_period=14)` | `DataFrame` largo (`asof`, `asof_time`, `price`, `n_touches`, `n_highs`, `n_lows`, `first_touch`, `last_touch`, `tolerance`) | sin foto mientras el ATR no es válido | `sr_levels` tal como se conocía en cada vela de confirmación de un swing (causal): las filas con `asof == c` son `sr_levels(df[:c + 1])`. Para señales históricas. |
| `nearest_levels` | `nearest_levels(price, levels, atr=None)` | `NearestLevels` | n/a | Soporte (<= precio) y resistencia (> precio) más cercanos y su distancia en ATR. |
| `round_levels` | `round_levels(price, step, n=5)` | `list[float]` | n/a | Niveles redondos alrededor de un precio. |
| `auto_round_step` | `auto_round_step(price)` | `RoundStep` | n/a | Paso psicológico mayor / menor según la magnitud del precio. |
| `nearest_round` | `nearest_round(price, step)` | `float \| Series` | n/a | Múltiplo más cercano de `step` (las mitades redondean hacia arriba). |
| `range_breakout` | `range_breakout(high, low, close, period=20, confirm='close')` | `DataFrame` (`upper`, `lower`, `break_up`, `break_down`) | 20 | Ruptura del rango de las `period` barras previas (por cierre o por mecha). |
| `retest` | `retest(close, high, low, level_series, tolerance_atr=0.25, within=10, atr_period=14, *, level_down=None)` | `DataFrame` (`retest_up`, `retest_down`, `retest_level`, `break_idx`, `break_up`, `break_down`, `end_up`, `end_up_idx`, `end_down`, `end_down_idx`) | sin warm-up fijo: eventos tras una ruptura | Retest de un nivel roto: vuelta al nivel y rechazo en una ventana de `within` barras. Un seguimiento por lado con el nivel congelado en la ruptura (un nivel móvil ya no crea una espera contraria espuria); `level_down` para canales; `end_*` da el desenlace (`retest`/`failed`/`expired`) en la vela en que se conoce. |
| `consolidation` | `consolidation(high, low, close, period=20, max_range_atr=2.0, atr_period=14)` | `Series` bool | max(period - 1, atr_period) barras con False | Marca consolidaciones: rango de las últimas `period` barras <= `max_range_atr`·ATR. |
| `inside_range` | `inside_range(high, low, period=1)` | `Series` bool | `period` barras con False | Barra dentro del rango de las `period` barras previas. |

Tipos y constantes:

| Nombre | Tipo | Campos | Descripción |
|---|---|---|---|
| `NearestLevels` | dataclass (frozen) | `price`, `support`, `resistance`, `support_distance_atr`, `resistance_distance_atr` | Salida de `nearest_levels`: soporte / resistencia y distancias en ATR. |
| `RoundStep` | dataclass (frozen) | `major`, `minor` | Salida de `auto_round_step`: paso mayor y menor. |

## `candles`

Anatomía de la vela y patrones de velas (todo vectorizado, causal).

| Función | Firma | Devuelve | Warm-up | Qué mide |
|---|---|---|---|---|
| `body` | `body(open_, close)` | `Series` float64 | 0 | Cuerpo absoluto \|close - open\|. |
| `body_ratio` | `body_ratio(open_, high, low, close)` | `Series` float64 | 0 | Cuerpo como fracción del rango \|C-O\|/(H-L) en [0, 1] (NaN si rango 0). |
| `candle_range` | `candle_range(high, low)` | `Series` float64 | 0 | Rango completo high - low. |
| `consecutive_candles` | `consecutive_candles(open_, close)` | `Series` int | sin warm-up | Longitud con signo de la racha de velas del mismo color (+n alcista, -n bajista, 0 doji). |
| `doji` | `doji(open_, high, low, close, max_body_ratio=0.1)` | `Series` bool | sin warm-up (bool) | Doji: cuerpo no mayor que `max_body_ratio` del rango. |
| `engulfing` | `engulfing(open_, close)` | `Series` int | sin warm-up (1 barra previa) | Envolvente alcista (+1) / bajista (-1). |
| `evening_star` | `evening_star(open_, high, low, close, long_body_ratio=0.6, small_body_ratio=0.3)` | `Series` bool | sin warm-up (2 barras previas) | Estrella vespertina (3 velas, reversión bajista); bool en la 3.ª vela. |
| `hammer` | `hammer(open_, high, low, close, wick_ratio=2.0, max_upper_ratio=0.1)` | `Series` bool | sin warm-up (bool) | Martillo: cuerpo pequeño arriba y mecha inferior larga (forma alcista). |
| `heikin_ashi` | `heikin_ashi(open_, high, low, close)` | `DataFrame` (`ha_open`, `ha_high`, `ha_low`, `ha_close`) | 0 | Velas Heikin-Ashi (ha_open, ha_high, ha_low, ha_close). |
| `inside_bar` | `inside_bar(high, low, strict=True)` | `Series` bool | sin warm-up (1 barra previa) | Barra interior: su rango está contenido en el de la barra previa. |
| `lower_wick` | `lower_wick(open_, low, close)` | `Series` float64 | 0 | Mecha inferior min(open, close) - low. |
| `marubozu` | `marubozu(open_, high, low, close, min_body_ratio=0.95)` | `Series` int | sin warm-up (int8) | Marubozu: cuerpo que llena al menos `min_body_ratio` del rango (+1 alcista, -1 bajista). |
| `momentum_candle` | `momentum_candle(open_, high, low, close, atr, mult=1.5)` | `Series` int | sin warm-up (0 con ATR NaN) | Vela de impulso: rango > `mult`·ATR y cierre en su tercio extremo (+1 / -1). |
| `morning_star` | `morning_star(open_, high, low, close, long_body_ratio=0.6, small_body_ratio=0.3)` | `Series` bool | sin warm-up (2 barras previas) | Estrella matutina (3 velas, reversión alcista); bool en la 3.ª vela. |
| `outside_bar` | `outside_bar(high, low, strict=True)` | `Series` bool | sin warm-up (1 barra previa) | Barra exterior: su rango envuelve al de la barra previa. |
| `pin_bar` | `pin_bar(open_, high, low, close, wick_ratio=2.0, max_opposite=0.5)` | `Series` int | sin warm-up (int8) | Pin bar: mecha de rechazo larga en un lado (+1 alcista, -1 bajista). |
| `shooting_star` | `shooting_star(open_, high, low, close, wick_ratio=2.0, max_lower_ratio=0.1)` | `Series` bool | sin warm-up (bool) | Estrella fugaz: cuerpo pequeño abajo y mecha superior larga (forma bajista). |
| `three_crows` | `three_crows(open_, high, low, close, min_body_ratio=0.6)` | `Series` bool | sin warm-up (2 barras previas) | Tres cuervos negros (bajista); espejo de `three_soldiers`. |
| `three_soldiers` | `three_soldiers(open_, high, low, close, min_body_ratio=0.6)` | `Series` bool | sin warm-up (2 barras previas) | Tres soldados blancos (alcista); bool en la 3.ª vela. |
| `tweezer` | `tweezer(open_, high, low, close, tolerance=0.05)` | `Series` int | sin warm-up (1 barra previa) | Pinzas: +1 suelo (vela bajista y luego alcista con mínimos iguales), -1 techo (alcista y luego bajista con máximos iguales). |
| `upper_wick` | `upper_wick(open_, high, close)` | `Series` float64 | 0 | Mecha superior high - max(open, close). |

## `sessions`

Anclas de sesión / día / semana / mes y ventanas de sesión (killzones) para mercados 24/7.

| Función | Firma | Devuelve | Warm-up | Qué mide |
|---|---|---|---|---|
| `anchor_from_times` | `anchor_from_times(index, times, *, max_delay=None)` | `Series` bool | sin warm-up (bool) | Ancla en instantes arbitrarios (p. ej. un swing) para un VWAP anclado. |
| `bars_since_anchor` | `bars_since_anchor(anchor)` | `Series` float64 | NaN antes de la primera ancla | Barras transcurridas desde la última ancla (0 en la propia ancla). |
| `day_anchor` | `day_anchor(index, tz='UTC', offset_hours=0.0)` | `Series` bool | sin warm-up (bool) | True en la primera barra de cada día natural de la zona `tz`. |
| `get_session` | `get_session(session)` | `SessionSpec` (`name`, `tz`, `start`, `end`, `weekdays`) | n/a | Resuelve el nombre de una sesión (`SESSIONS` / `KILLZONES`) a su `SessionSpec`. |
| `in_session_minutes` | `in_session_minutes(index, session)` | `Series` float64 | NaN fuera de la sesión | Minutos transcurridos desde la apertura de la sesión (hora local), NaN fuera de ella. |
| `is_weekend` | `is_weekend(index, tz='UTC')` | `Series` bool | sin warm-up (bool) | True en sábado y domingo (día local en la zona `tz`). |
| `month_anchor` | `month_anchor(index, tz='UTC', offset_hours=0.0)` | `Series` bool | sin warm-up (bool) | True en la primera barra de cada mes natural de la zona `tz`. |
| `session_anchor` | `session_anchor(index, session)` | `Series` bool | sin warm-up (bool) | True en la primera barra PRESENTE de cada ocurrencia de la sesión. |
| `session_id` | `session_id(index, session)` | `Series` int | sin warm-up (int) | Número secuencial de sesión (0 para la primera del índice, 1, 2, ...). |
| `session_mask` | `session_mask(index, session)` | `Series` bool | sin warm-up (bool) | True cuando la hora de apertura de la barra cae dentro de la ventana de la sesión. |
| `session_overlap` | `session_overlap(index, session_a, session_b)` | `Series` bool | sin warm-up (bool) | True cuando dos sesiones están abiertas a la vez (p. ej. Londres y Nueva York). |
| `week_anchor` | `week_anchor(index, tz='UTC', offset_hours=0.0, week_start=0)` | `Series` bool | sin warm-up (bool) | True en la primera barra de cada semana de la zona `tz` (día de inicio configurable). |

Tipos y constantes:

| Nombre | Tipo | Campos | Descripción |
|---|---|---|---|
| `KILLZONES` | dict | — | Diccionario de killzones ICT (`asian_kz`, `london_kz`, `ny_am_kz`, `london_close_kz`, `ny_pm_kz`) como `SessionSpec`. |
| `SESSIONS` | dict | — | Diccionario de sesiones (`tokyo`, `london`, `new_york`, `ny_comex`) como `SessionSpec`. |
| `SessionSpec` | dataclass (frozen) | `name`, `tz`, `start`, `end`, `weekdays` | Ventana recurrente de trading en hora local de su mercado (zona IANA, inicio, fin, días). |

## `intraday`

Resampleo OHLCV, alineación de temporalidad mayor sin look-ahead, huecos y aritmética de temporalidades.

| Función | Firma | Devuelve | Warm-up | Qué mide |
|---|---|---|---|---|
| `align_htf` | `align_htf(series_htf, index_ltf, *, htf_minutes=None)` | `Series` float64 | NaN hasta cerrar la primera vela HTF | Proyecta una serie de temporalidad mayor sobre el índice menor, sin look-ahead (solo velas HTF ya cerradas). |
| `bars_per_day` | `bars_per_day(tf)` | `float` | n/a | Barras en un día de 24 h: 1440 / minutos. |
| `find_gaps` | `find_gaps(index, minutes)` | `list` | n/a | Lista los huecos (barras ausentes) de una rejilla regular de `minutes` minutos. |
| `infer_base_minutes` | `infer_base_minutes(index)` | `int` | n/a | Infiere la temporalidad base (en minutos) de un índice de barras. |
| `is_flat_bar` | `is_flat_bar(open_, high, low, close, volume=None)` | `Series` bool | sin warm-up (bool) | Marca velas planas: open = high = low = close (y volumen 0 si se pasa). |
| `minutes_to_tf` | `minutes_to_tf(minutes)` | `str` | n/a | Inversa de `tf_to_minutes` (60 -> "1h", 5 -> "5m"). |
| `periods_per_year` | `periods_per_year(tf)` | `float` | n/a | Barras por año en un mercado 24/7: 365 · 1440 / minutos. |
| `resample_ohlcv` | `resample_ohlcv(df, minutes, *, origin='epoch', base_minutes=None, now=None)` | `DataFrame` (`open`, `high`, `low`, `close`, `volume`, `n_bars`, `complete`) | sin warm-up | Agrega barras OHLCV en barras mayores de `minutes` minutos (con `n_bars` y `complete`). |
| `tf_to_minutes` | `tf_to_minutes(tf)` | `int` | n/a | Convierte un nombre de temporalidad ("5m", "1h", "1d") a minutos. |

Tipos y constantes:

| Nombre | Tipo | Campos | Descripción |
|---|---|---|---|
| `TF_MINUTES` | dict | — | Diccionario de temporalidades estándar -> minutos. |
| `Gap` | dataclass (frozen) | `start`, `end`, `missing` | Racha de barras ausentes consecutivas en una rejilla regular (`find_gaps`). |

## `systems`

Niveles, simulación de brackets, dimensionado por riesgo, métricas de operaciones, rango de apertura, Chandelier, costes y backtest.

| Función | Firma | Devuelve | Warm-up | Qué mide |
|---|---|---|---|---|
| `backtest_signals` | `backtest_signals(close, entries, exits, init_cash=10000.0, cost_model=None)` | `BacktestResult` (`equity_curve`, `returns`, `total_return`, `annual_return`, `n_trades`, `win_rate`) | n/a | Backtest simple solo largo a partir de señales de entrada / salida, con modelo de costes opcional. |
| `simulate_bracket` | `simulate_bracket(open_times, opens, highs, lows, closes, *, side, entry_type, entry_ref, stop, target, signal_time, expires_at, max_hold_minutes, session_deadline=None, now=None, fee_bps=0.0, slippage_bps=0.0)` | `BracketResult \| None` | n/a | Simula una entrada con bracket (stop / target / salida por tiempo) sobre velas de 1m tras una señal. |
| `simulate_brackets` | `simulate_brackets(signals, open_times, opens, highs, lows, closes, *, now=None, fee_bps=0.0, slippage_bps=0.0)` | `list[BracketResult \| None]` | n/a | Resuelve muchas señales de bracket contra el mismo frame de 1m. |
| `chandelier_stop` | `chandelier_stop(high, low, close, period=22, atr_mult=3.0, side='long')` | `Series` float64 | 22 | Stop de arrastre Chandelier: extremo de `period` barras ∓ `atr_mult`·ATR. |
| `market_impact_sqroot` | `market_impact_sqroot(sigma, order_qty, market_volume, eta=0.1)` | `float` | n/a | Impacto de mercado de raíz cuadrada (Almgren). |
| `slippage_percentage` | `slippage_percentage(price, slippage_pct, side='buy')` | `float` | n/a | Aplica un deslizamiento porcentual a un precio. |
| `cap_stop` | `cap_stop(entry, structural_stop, side, max_dist)` | `float` | n/a | Recorta un stop estructural a una distancia máxima de la entrada. |
| `clamp01` | `clamp01(x)` | `float` | n/a | Recorta una puntuación al intervalo [0, 1]. |
| `make_levels` | `make_levels(side, entry, stop, target, *, tick_size, min_stop_bps)` | `Levels \| None` | n/a | Redondea al tick y valida stop / target (devuelve `Levels` o None si no es válido). |
| `round_to_tick` | `round_to_tick(price, tick)` | `float` | n/a | Redondea un precio al múltiplo más cercano del tick. |
| `target_from_rr` | `target_from_rr(entry, risk_dist, rr, side)` | `float` | n/a | Objetivo simétrico: entrada ± rr · distancia de riesgo. |
| `opening_range` | `opening_range(df, anchor, minutes)` | `DataFrame` (`or_high`, `or_low`, `or_mid`, `or_range_pct`, `or_complete`) | 5 | Rango de apertura por sesión sobre barras de 1 minuto. |
| `kelly_continuous` | `kelly_continuous(returns)` | `float` | n/a | Fracción de Kelly continua f* = mu / sigma². |
| `kelly_discrete` | `kelly_discrete(win_rate, avg_win, avg_loss)` | `float` | n/a | Fracción de Kelly discreta f* = (b·p - q) / b. |
| `position_size` | `position_size(kelly_fraction, fraction=0.5, max_pct=0.25)` | `float` | n/a | Tamaño práctico de posición a partir de Kelly (fracción y tope). |
| `breakeven_price` | `breakeven_price(entry, side, fee_bps_entry, fee_bps_exit)` | `float` | n/a | Precio de salida que deja el resultado exactamente en cero tras comisiones. |
| `breakeven_winrate` | `breakeven_winrate(rr, cost_r=0.0)` | `float` | n/a | Win rate con expectativa cero para un ratio beneficio:riesgo dado. |
| `fees_in_r` | `fees_in_r(entry, stop, fee_bps_roundtrip)` | `float` | n/a | Comisiones ida y vuelta expresadas en R (clave en scalping con stops cortos). |
| `min_rr_for_winrate` | `min_rr_for_winrate(win_rate, cost_r=0.0)` | `float` | n/a | Ratio beneficio:riesgo mínimo para no perder con un win rate dado. |
| `partial_targets` | `partial_targets(entry, stop, side, r_levels=(1.0, 2.0, 3.0))` | `tuple[float, ...]` | n/a | Precios objetivo en múltiplos de R dados. |
| `position_size_for_risk` | `position_size_for_risk(equity, risk_pct, entry, stop, *, contract_size=1.0, step_size=None, min_qty=None, max_leverage=None, min_notional=None)` | `PositionSizeResult` | n/a | Tamaño de posición para que tocar el stop pierda `risk_pct` del capital (lotes, apalancamiento, mínimos). |
| `r_multiple` | `r_multiple(entry, stop, price, side)` | `float` | n/a | Resultado de una operación a un precio, en unidades de riesgo inicial (R). |
| `rr_ratio` | `rr_ratio(entry, stop, target)` | `float` | n/a | Ratio beneficio:riesgo (objetivo - entrada) / \|entrada - stop\| en la dirección de la operación. |
| `atr_stop` | `atr_stop(entry_price, atr_values, multiplier=3.0)` | `Series` | n/a | Nivel de stop basado en ATR. |
| `fixed_stop` | `fixed_stop(entry_price, prices, stop_pct=0.02)` | `StopResult` | n/a | Stop loss porcentual fijo. |
| `trailing_stop` | `trailing_stop(prices, trail_pct=0.03)` | `StopResult` (`stop_level`, `triggered_date`, `triggered_price`) | 0 | Stop loss de arrastre porcentual. |
| `compute_metrics` | `compute_metrics(trades, window_days)` | `Metrics` | n/a | Métricas agregadas de un conjunto de operaciones cerradas (win rate, Wilson, expectativa en R, profit factor...). |
| `wilson_lower_bound` | `wilson_lower_bound(hits, samples, z=1.96)` | `float` | n/a | Cota inferior de Wilson de una proporción de aciertos. |
| `expanding_walk_forward` | `expanding_walk_forward(data, min_train_size=252, test_size=63, step_size=21, gap=0)` | `Generator[tuple[Any, ...], None, None]` | n/a | Validación walk-forward con ventana de entrenamiento creciente. |
| `rolling_walk_forward` | `rolling_walk_forward(data, train_size=252, test_size=63, step_size=21, gap=0)` | `Generator[tuple[Any, ...], None, None]` | n/a | Validación walk-forward con ventana de entrenamiento deslizante. |

Tipos y constantes:

| Nombre | Tipo | Campos | Descripción |
|---|---|---|---|
| `BacktestResult` | dataclass (frozen) | `equity_curve`, `returns`, `total_return`, `annual_return`, `n_trades`, `win_rate` | Salida de `backtest_signals`: curva de capital, retornos y estadísticas. |
| `BracketResult` | dataclass (frozen) | `filled`, `entry_time`, `entry_price`, `exit_time`, `exit_price`, `exit_reason`, `r_multiple`, `bars_held`, `holding_minutes`, `mae`, `mfe` | Resultado terminal de un bracket simulado (relleno, precios, motivo de salida, R, MAE / MFE). |
| `BracketSignal` | dataclass (frozen) | `side`, `entry_type`, `entry_ref`, `stop`, `target`, `signal_time`, `expires_at`, `max_hold_minutes`, `session_deadline` | Una señal para resolver con `simulate_brackets`. |
| `TransactionCostModel` | dataclass (frozen) | `commission_per_share`, `half_spread_bps`, `min_commission` | Modelo de costes configurable (comisión por acción, medio spread en bps, comisión mínima). |
| `Levels` | dataclass (frozen) | `stop`, `target`, `risk_dist` | Stop / target validados y redondeados al tick (`make_levels`). |
| `Side` | alias | — | Alias `Literal["long", "short"]`. Solo en `systems` (no se reexporta en el nivel superior). |
| `FillResult` | dataclass (frozen) | `filled`, `fill_price` | Resultado de un relleno simulado (`OrderSimulator`). |
| `OrderSimulator` | clase | — | Simula rellenos de órdenes contra barras OHLC. |
| `PositionSizeResult` | dataclass (frozen) | `qty`, `notional`, `risk_amount`, `leverage_used`, `risk_target`, `capped_by_leverage`, `reason` | Salida de `position_size_for_risk`. |
| `StopResult` | dataclass (frozen) | `stop_level`, `triggered_date`, `triggered_price` | Salida de los stops fijo / de arrastre. |
| `Metrics` | dataclass (frozen) | `n`, `win_rate`, `wilson_lb`, `expectancy_r`, `profit_factor`, `sharpe_trade`, `max_dd_r`, `avg_hold_min`, `mae_r`, `mfe_r`, `slippage_bps`, `cost_share`, `t_stat` | Métricas agregadas de un conjunto de operaciones (`compute_metrics`). |
| `TradeR` | dataclass (frozen) | `r`, `pnl_net`, `pnl_gross`, `costs`, `holding_minutes`, `exit_time`, `mae_r`, `mfe_r`, `slippage_bps`, `weight` | Entrada mínima que describe una operación cerrada para `compute_metrics`. |

## `risk`

Sharpe, Sortino, drawdown, VaR y CVaR (sobre retornos, no sobre velas).

| Función | Firma | Devuelve | Warm-up | Qué mide |
|---|---|---|---|---|
| `sharpe_ratio` | `sharpe_ratio(returns, rf=0.0, periods_per_year=252)` | `float` | n/a | Ratio de Sharpe anualizado. |
| `sortino_ratio` | `sortino_ratio(returns, rf=0.0, target=None, periods_per_year=252)` | `float` | n/a | Ratio de Sortino anualizado. |
| `max_drawdown` | `max_drawdown(returns)` | `DrawdownResult` | n/a | Máxima caída con detalle (serie, fechas de pico, valle y recuperación, duración). |
| `var_historical` | `var_historical(returns, confidence=0.95)` | `float` | n/a | VaR histórico (cuantil empírico). |
| `var_parametric` | `var_parametric(returns, confidence=0.95)` | `float` | n/a | VaR paramétrico (gaussiano). |
| `var_monte_carlo` | `var_monte_carlo(returns, confidence=0.95, n_sims=10000, seed=42)` | `float` | n/a | VaR por Monte Carlo. |
| `cvar_historical` | `cvar_historical(returns, confidence=0.95)` | `float` | n/a | Expected Shortfall (CVaR) histórico. |
| `cvar_parametric` | `cvar_parametric(returns, confidence=0.95)` | `float` | n/a | Expected Shortfall (CVaR) paramétrico (gaussiano). |

## `quant`

Black-Scholes, CAPM, trayectorias Monte Carlo y optimización de carteras (sobre retornos / escalares).

| Función | Firma | Devuelve | Warm-up | Qué mide |
|---|---|---|---|---|
| `bs_greeks` | `bs_greeks(S, K, T, r, sigma, option_type='call')` | `BSResult` | n/a | Precio Black-Scholes y todas las griegas. |
| `bs_price` | `bs_price(S, K, T, r, sigma, option_type='call')` | `float` | n/a | Precio de una opción por Black-Scholes. |
| `implied_vol` | `implied_vol(market_price, S, K, T, r, option_type='call')` | `float` | n/a | Volatilidad implícita por el método de Brent. |
| `capm_beta` | `capm_beta(stock_returns, market_returns)` | `BetaResult` | n/a | Beta CAPM por regresión OLS (beta, alfa, R², beta ajustada). |
| `rolling_beta` | `rolling_beta(stock_returns, market_returns, window=60)` | `Series` | n/a | Beta CAPM rolling vectorizada por covarianza. |
| `bootstrap_paths` | `bootstrap_paths(S0, hist_log_returns, n_days, n_paths, seed=None)` | `np.ndarray` | n/a | Trayectorias de simulación por bootstrap (no paramétrico, conserva colas gruesas). |
| `gbm_paths` | `gbm_paths(S0, mu, sigma, T, n_steps, n_paths, seed=None)` | `np.ndarray` | n/a | Trayectorias de movimiento browniano geométrico vectorizadas. |
| `max_sharpe_portfolio` | `max_sharpe_portfolio(mu, cov, rf=0.0)` | `PortfolioResult` | n/a | Cartera de máximo ratio de Sharpe. |
| `min_variance_portfolio` | `min_variance_portfolio(cov)` | `PortfolioResult` | n/a | Cartera de mínima varianza. |

Tipos y constantes:

| Nombre | Tipo | Campos | Descripción |
|---|---|---|---|
| `BSResult` | dataclass (frozen) | `price`, `delta`, `gamma`, `theta`, `vega`, `rho` | Salida de `bs_greeks`: precio y griegas. |
| `BetaResult` | dataclass (frozen) | `beta`, `alpha`, `r_squared`, `adjusted_beta` | Salida de `capm_beta`. |
| `PortfolioResult` | dataclass (frozen) | `weights`, `expected_return`, `volatility`, `sharpe` | Salida de las optimizaciones de cartera. |

## Núcleo numérico compartido (`core`)

Implementaciones canónicas sobre `ndarray` float64 que usan los subpaquetes (no se reexportan en el nivel superior; se importan de su módulo). Todas son causales y devuelven NaN, sin lanzar, con series más cortas que la ventana.

| Función | Firma | Qué hace |
|---|---|---|
| `rolling.shift` | `shift(x, k=1)` | Retardo causal `out[t] = x[t-k]` (NaN en las primeras `k` barras). |
| `rolling.safe_div` | `safe_div(num, den)` | División elemento a elemento con NaN donde el denominador es 0 (nunca `inf`). |
| `rolling.rolling_apply` | `rolling_apply(x, window, reducer)` | Aplica un reductor 2-D a cada ventana completa, por bloques (memoria acotada). |
| `rolling.rolling_sum` | `rolling_sum(x, window)` | Suma rolling exacta (NaN en la ventana -> NaN). |
| `rolling.rolling_mean` | `rolling_mean(x, window)` | Media rolling exacta. |
| `rolling.rolling_max` | `rolling_max(x, window)` | Máximo rolling. |
| `rolling.rolling_min` | `rolling_min(x, window)` | Mínimo rolling. |
| `rolling.rolling_linreg` | `rolling_linreg(y, period)` | Regresión lineal rolling: valor en la última barra, pendiente, ordenada, R² y desviación de residuos (sumas centradas). |
| `rolling.rolling_percent_rank` | `rolling_percent_rank(values, lookback, min_periods=None)` | Percentil rolling 0-100 con la barra actual incluida y empates a medias (mín = 0, máx = 100, constante = 50). No es el percent rank de Connors. |
| `rolling.pivot_positions` | `pivot_positions(values, left, right, kind)` | Posiciones de pivotes confirmados (estricto a la izquierda, no estricto a la derecha). Regla única de `momentum.divergence` y `structure.swing_points`. |
| `smoothing.wilder_recursion` | `wilder_recursion(values, out, start, period)` | Recursión de Wilder in situ sobre un buffer (base de RSI / ATR / ADX). |
| `smoothing.wilder_sum_recursion` | `wilder_sum_recursion(values, out, start, period)` | Recursión de suma de Wilder in situ (TR y DM del ADX). |
| `smoothing.true_range_values` | `true_range_values(high, low, close)` | Rango verdadero sobre ndarrays (primera barra = H - L). |
| `smoothing.atr_values` | `atr_values(high, low, close, period)` | ATR de Wilder tolerante a NaN: un TR NaN arrastra el ATR previo en vez de envenenar la serie. |
| `smoothing.ema_values` | `ema_values(values, period)` | EMA sembrada con SMA tolerante a NaN (salta NaN iniciales; un NaN en la semilla la reinicia). |
| `smoothing.rsi_values` | `rsi_values(values, period)` | RSI de Wilder tolerante a NaN, base de Stoch RSI y Connors RSI. |

Dos familias conviven a propósito en `smoothing`: la API de `Series` (`wilder_smooth`, `ema_smooth`, `rsi`, `atr`, `adx`) es la formulación original bit a bit, en la que un NaN envenena el resto de la recursión; las funciones `*_values` son las variantes tolerantes a NaN para datos en vivo. Con datos limpios coinciden salvo el último ulp. El percent rank de `momentum.percent_rank` (excluye la barra actual, cuenta estrictamente menores) y el de `core.rolling` (incluye la barra actual, empates a medias) son definiciones distintas y se mantienen separadas.
