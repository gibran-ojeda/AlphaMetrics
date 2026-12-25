# AlphaMetrics — Estrategias y contrato del módulo

**Este documento cubre `src/`: la librería de indicadores, el contrato de estrategias, el catálogo que ve la aplicación y las reglas con las que se calculan stops, costes, salidas y versiones.**

Es una librería pura: recibe velas y devuelve series, señales y estadísticas. No abre conexiones ni lee configuración.

---

## Origen y propósito

La versión `0.2.0` amplía la librería original (indicadores, riesgo y cuantitativo) con lo desarrollado en el proyecto DayTrading para operar intradía en futuros perpetuos: más indicadores, estructura de mercado, sesiones, simulación de brackets y el paquete `strategies`. Una misma estrategia se usa sin cambios en un panel de análisis, en un seguimiento en vivo y en un laboratorio de backtest, así que las señales y la simulación son las mismas en los tres sitios.

> Las menciones a «la aplicación», «la API», «el tracker», «el panel», «el MCP» y «el laboratorio», así como los informes `docs/backtests/...` y los experimentos `EXP-xxx`, se refieren al proyecto DayTrading, que consume esta librería. Aquí no hay I/O: solo el cálculo.

---

## Posición en el flujo

```mermaid
flowchart LR
    V["velas del TF + base 1m<br/>StrategyContext"] --> S["Strategy.compute<br/>indicadores y señales"]
    S --> MS["make_signal<br/>stop, costes, redondeo al tick"]
    MS --> EV["evaluate_signals<br/>simulación en 1m neta de costes"]
    EV --> P["payload JSON<br/>(SCHEMA.md)"]
    P --> API["API /analysis → panel y MCP"]
    S --> TR["tracker"]
    EV --> TR
    S --> LAB["laboratorio<br/>(+ políticas de salida)"]
    EV --> LAB
```

---

## Dependencias

```
Depende de:
  numpy, pandas
  scipy, statsmodels, arch, pmdarima, scikit-learn   → solo en partes de stats, quant, risk y volume

strategies depende de los demás subpaquetes de src/; ninguno depende de strategies.
```

---

## Estructura de archivos

```
src/                     ← layout plano: cada subpaquete se importa directamente
  alphametrics/__init__.py ← reexporta las funciones públicas de todos los subpaquetes
  core/ stats/           ← validación, suavizados, retornos y z-score
  trend/ momentum/       ← medias, osciladores y divergencias
  volatility/ volume/    ← bandas, ATR/ADX, VWAP, delta, perfiles de volumen
  structure/ candles/    ← niveles, estructura de mercado y patrones de vela
  sessions/ intraday/    ← anclas de sesión, resampleo y temporalidades
  systems/               ← brackets, costes, métricas y dimensionado
  risk/ quant/           ← riesgo sobre retornos y finanzas cuantitativas
  strategies/
    SCHEMA.md            ← contrato del payload JSON
    base.py              ← clase Strategy, registro y descubrimiento
    params.py            ← ParamSpec y validación de parámetros
    plan.py              ← make_signal, StopRules y propuesta vigente
    kit.py               ← utilidades para escribir estrategias
    evaluate.py          ← resultado simulado de cada señal
    exits.py             ← políticas de salida (solo laboratorio)
    runner.py            ← run(): análisis + evaluación + payload
    validation.py        ← estado de validación de cada estrategia
    versioning.py        ← params_version
    types.py, serialize.py, text.py
    library/             ← una estrategia por archivo
```

---

## Indicadores

Todas las funciones son puras y causales: el valor de una vela solo depende de esa vela y las anteriores. Lo que necesita confirmación posterior (swings, fractales, divergencias) se publica en la vela en que se confirma.

El inventario función por función, con firma, salida y calentamiento, está en la [Referencia de alphametrics](Reference.md).

| Familia | Subpaquete | Qué incluye |
|---|---|---|
| Tendencia | `trend` | SMA, EMA, WMA, HMA, DEMA, TEMA, VWMA, ZLEMA, KAMA, MACD, RSI, estocástico, Ichimoku, Donchian, cinta de medias, SuperTrend, PSAR, regresión lineal, Aroon, Vortex |
| Momentum | `momentum` | PPO, TRIX, TSI, ROC, CMO, CCI, MFI, Williams %R, Awesome, Stoch RSI, Connors RSI, Fisher, Ultimate, cruces y divergencias |
| Volatilidad | `volatility` | Bollinger, ATR, ADX, Keltner, VWAP y bandas, OBV, ADL, estimadores por rango, squeeze, choppiness, efficiency ratio, régimen |
| Volumen | `volume` | Delta y CVD, RVOL, picos de volumen, CMF, Force Index, VWAP anclado, perfil de volumen (POC, área de valor, nodos) |
| Estructura | `structure` | Swings, ZigZag, BOS / CHoCH, barridos de liquidez, FVG, order blocks, pivotes, niveles de sesión, Fibonacci, soportes y resistencias, números redondos, rangos |
| Velas | `candles` | Heikin-Ashi, anatomía y patrones (engulfing, doji, martillo, estrellas y otros) |
| Sesiones e intradía | `sessions`, `intraday` | Anclas de día, semana, mes y sesión; resampleo, temporalidad mayor sin mirar al futuro, huecos |
| Sistemas | `systems` | Simulación de brackets, costes maker y taker, métricas de operaciones, tamaño de posición, rango de apertura, walk-forward |
| Riesgo y cuantitativo | `risk`, `quant` | Sharpe, Sortino, drawdown, VaR, CVaR, Black-Scholes, CAPM, Monte Carlo, carteras |

---

## Contrato de estrategias

El contrato completo del JSON está en [`strategies/SCHEMA.md`](../src/strategies/SCHEMA.md) (`schema_version` 1). Lo esencial:

| Regla | Detalle |
|---|---|
| Registro | Subclase de `Strategy` con `@register` en `strategies/library/`; el registro importa el paquete solo |
| Metadatos | `id`, `name`, `summary`, `description`, `category`, `recommended_tfs`, `param_specs`, `min_bars`, `evidence`, `evidence_note`, `code_rev` |
| Categorías | `trend`, `mean_reversion`, `breakout`, `structure`, `volume` |
| Evidencia | `publicada`, `mixta` o `folclore`: respaldo bibliográfico de la idea, no resultado de backtest |
| Causalidad | Una señal se decide al cierre de su vela; nunca sobre una vela en formación |
| Datos cortos | No lanzan error: `meta.status = "insufficient_data"` |
| Parámetros inválidos | Lanzan `ValueError` con mensaje en español; no se recortan a los límites |
| Formulario | Como mucho 9 parámetros visibles; el resto, marcados `advanced` |

La entrada es `run(id, df, params, ctx, evaluate=True, tail=None)`. `df` son las velas de la temporalidad con su historia; `ctx` (`StrategyContext`) lleva símbolo, `tf`, `tick_size`, clase de activo, costes y la base de 1m. La salida incluye `meta`, velas, overlays, paneles, lecturas, checklist, señales con su resultado, propuesta vigente y estadísticas.

---

## Catálogo

La aplicación muestra **28 estrategias**. Hoy ninguna está marcada como experimental (las que lo están solo existen para el laboratorio y no salen en la API, el panel ni el MCP).

«Sesión» indica que la lógica se ancla a la sesión (VWAP, rango de apertura, niveles del día anterior) y por eso solo admite hasta `1h`.

### Estrategias visibles

| Id | Nombre | Familia | Temporalidades | Recomendadas | Evidencia | Validación |
|---|---|---|---|---|---|---|
| `ema_ribbon_pullback` | Pullback a la cinta de EMAs | trend | 1m–4h | 3m, 5m, 15m, 30m | folclore | no validada |
| `ma_cross_fast` | Cruce de medias rápido | trend | 1m–4h | 5m, 15m, 30m | folclore | no validada |
| `ma_cross_fast_ny` | Cruce de medias rápido · sesión de Nueva York | trend | 1m–4h | 5m, 15m | folclore | no validada |
| `ma_cross_scalp` | Cruce de medias para scalping (1m–3m) | trend | 1m–4h | 1m, 2m, 3m | folclore | no validada |
| `macd_momentum` | Impulso con MACD | trend | 1m–4h | 5m, 15m, 30m | folclore | no validada |
| `supertrend_follow` | Seguimiento con Supertrend | trend | 1m–4h | 5m, 15m, 30m, 1h | folclore | no validada |
| `vwap_trend_pullback` | Pullback al VWAP en tendencia | trend | 1m–1h (sesión) | 3m, 5m, 15m, 30m | mixta | no validada |
| `ma_cross_trend` | Cruce de medias con filtro de tendencia | trend | 1m–4h | 1h, 2h | folclore | no validada |
| `trend_pullback_limit` | Retroceso a la EMA en tendencia (límite) | trend | 1m–4h | 1h, 2h, 4h | folclore | no validada |
| `bollinger_reversion` | Reversión Bollinger en rango | mean_reversion | 1m–4h | 3m, 5m, 15m | mixta | no validada |
| `rsi2_connors_reversion` | Reversión RSI(2) estilo Connors | mean_reversion | 1m–4h | 5m, 15m, 30m | mixta | no validada |
| `rsi_divergence` | Divergencia precio / RSI | mean_reversion | 1m–1h (sesión) | 5m, 15m, 30m | folclore | no validada |
| `stoch_range_fade` | Fade de rango con estocástico | mean_reversion | 1m–4h | 3m, 5m, 15m | folclore | no validada |
| `vwap_band_reversion` | Reversión al VWAP desde bandas σ | mean_reversion | 1m–1h (sesión) | 1m, 3m, 5m, 15m | folclore | no validada |
| `range_edge_limit` | Fade del borde del rango (límite) | mean_reversion | 1m–4h | 1h, 2h, 4h | mixta | no validada |
| `ibs_reversion` | Reversión por fuerza interna de la vela (IBS) | mean_reversion | 1m–4h | 2h, 4h | mixta | no validada |
| `donchian_break_retest` | Ruptura de Donchian con retest | breakout | 1m–4h | 5m, 15m, 30m | folclore | no validada |
| `opening_range_breakout` | Ruptura del rango de apertura (ORB) | breakout | 1m–1h (sesión) | 1m, 3m, 5m, 15m | mixta | no validada |
| `session_levels_break` | Ruptura de niveles de la sesión previa | breakout | 1m–1h (sesión) | 5m, 15m, 30m, 1h | folclore | no validada |
| `squeeze_breakout` | Ruptura de squeeze (Bollinger dentro de Keltner) | breakout | 1m–4h | 5m, 15m, 30m, 1h | folclore | no validada |
| `dual_thrust` | Dual Thrust (ruptura desde la apertura UTC) | breakout | 1m–4h | 1h, 2h | folclore | no validada |
| `fvg_bos_continuation` | Continuación BOS + retroceso al FVG | structure | 1m–4h | 3m, 5m, 15m, 30m | folclore | no validada |
| `liquidity_sweep_reclaim` | Barrido de liquidez con recuperación | structure | 1m–1h (sesión) | 3m, 5m, 15m, 30m | folclore | no validada |
| `pivot_bounce` | Rebote en pivotes de sesión | structure | 1m–1h (sesión) | 5m, 15m, 30m | folclore | no validada |
| `sr_zone_reaction` | Reacción en soporte / resistencia | structure | 1m–4h | 5m, 15m, 30m, 1h | folclore | no validada |
| `cvd_divergence` | Divergencia precio / CVD | volume | 1m–1h (sesión) | 3m, 5m, 15m | folclore | no validada |
| `volume_climax_reversal` | Reversión tras clímax de volumen | volume | 1m–1h (sesión) | 3m, 5m, 15m | folclore | no validada |
| `volume_profile_rotation` | Rotación del perfil de volumen (regla del 80 %) | volume | 1m–1h (sesión) | 5m, 15m, 30m | folclore | no validada |

Las temporalidades son `1m`, `2m`, `3m`, `5m`, `15m`, `30m`, `1h`, `2h` y `4h`.

`ma_cross_trend`, `trend_pullback_limit`, `range_edge_limit`, `dual_thrust` e `ibs_reversion` eran experimentales y entraron en el catálogo en la fase 23, como no validadas (EXP-002, EXP-009, EXP-035, EXP-036 y EXP-055).

### Qué significa la validación

El estado vive en `strategies/validation.py` (`validated`, `not_validated` o `untested`; lo que no figura es `untested`) y viaja en el catálogo como `validation`, `validation_note` y `validation_report`. Lo no validado se marca, no se oculta. **Hoy ninguna estrategia está validada.** La nota de cada una trae las cifras y su informe; los criterios están en el [Laboratorio](DayTrading_Module_Lab.md) y los resultados en [Validación de estrategias](DayTrading_Strategies_Validation.md) y [`experiments/`](experiments/).

---

## Stops y costes

Toda señal sale por `plan.make_signal`, que aplica estas reglas en orden (`StopRules`):

| Regla | Default | Efecto |
|---|---|---|
| `min_atr` | 1,0 | Un stop estructural más estrecho se amplía hasta esa distancia en ATR |
| `max_atr` | 3,0 | Un stop más ancho descarta la señal |
| `min_stop_bps` | 0 | Distancia mínima fija en puntos básicos |
| `min_stop_from_cost` | activado | Amplía el stop hasta que las comisiones de una salida en stop no superen `max_cost_r` |
| `max_cost_r` | 0,35 | Coste máximo de ida y vuelta, en múltiplos del riesgo (R) |

Cada estrategia puede exponer estos valores como parámetros. El stop se redondea al tick alejándose de la entrada y los objetivos acercándose. Si el stop que cubre costes no cabe (supera `max_atr` o deja el objetivo por debajo del R:R neto mínimo), la señal se descarta y se cuenta en `meta.rejected_by_cost`. También se descarta el corto cuyo objetivo caería por debajo de cero (un stop enorme en una moneda barata). El R:R mínimo de las estrategias se compara con el **neto**.

Modelo de costes (`systems/trade_costs.py`), en puntos básicos por pata:

| Orden | Coste | Default |
|---|---|---|
| Entrada a mercado o `stop` | taker + slippage | 5 + 1 |
| Entrada límite | maker, sin slippage | 2 |
| Salida por stop o por tiempo | taker + slippage | 5 + 1 |
| Salida en el objetivo | maker | 2 |

En la API y el tracker estos tres valores salen de `ANALYSIS_FEE_BPS_TAKER`, `ANALYSIS_FEE_BPS_MAKER` y `ANALYSIS_SLIPPAGE_BPS`.

### Simulación

`evaluate_signals` resuelve cada señal sobre las velas de 1m: la entrada límite exige que el precio cruce el nivel, el stop salta al tocarlo, el objetivo exige cruzarlo y, si ambos caen en la misma vela, gana el stop. Mientras hay una operación abierta, las señales nuevas se marcan `skipped`. Sin base de 1m se usan las velas del TF y el resultado lo indica en `stats.resolution`.

---

## Políticas de salida (`exits`)

`ExitPolicy` cambia cómo se gestiona una operación después de entrar, sin tocar la estrategia ni su `params_version`. La entrada, el stop inicial y 1R siguen siendo los de la señal. La usa el laboratorio a través de `EvalConfig.exit`; una política neutra reproduce el bracket simple.

| Campo | Default | Efecto |
|---|---|---|
| `trail_r` | ninguno | Stop de seguimiento a esa distancia en R desde el mejor precio |
| `trail_activate_r` | 0 | Ganancia mínima antes de activar el seguimiento |
| `breakeven_r` | ninguno | Al alcanzar esa ganancia, el stop sube a la entrada |
| `target` | `keep` | Mantiene el objetivo, lo quita (`none`) o lo fija en `x` R |
| `max_hold_mult` | 1 | Multiplica la duración máxima |
| `opposite_exit` | no | Cierra a mercado ante la señal contraria |
| `book_exit` | no | Cierra con la salida clásica de la estrategia |
| `update` | `tf` | Cada cuánto se actualizan los niveles (`tf` o `1m`) |

`book_exit` solo lo admiten las estrategias que definen su salida clásica: `bollinger_reversion`, `donchian_break_retest`, `ema_ribbon_pullback`, `ma_cross_fast`, `ma_cross_fast_ny`, `ma_cross_trend`, `macd_momentum`, `rsi2_connors_reversion` y `supertrend_follow`.

Una política se identifica por los primeros 8 caracteres del SHA-256 de sus campos distintos del default.

---

## Versiones: `params_version` y `code_rev`

`params_version` son 12 caracteres hexadecimales del SHA-256 de un JSON canónico con el `id` de la estrategia, su `code_rev` y los parámetros efectivos (defaults más cambios). Omitir un parámetro o pasar su default da la misma versión, y `2` y `2.0` cuentan igual.

`code_rev` se sube a mano cuando cambia la lógica de una estrategia de forma que altera sus señales. Hoy las 28 están en `code_rev = 1`.

El tracker guarda la versión con cada seguimiento y cada sugerencia, y el laboratorio registra las versiones probadas en `docs/experiments/parametros.jsonl`.

---

## Ejemplo de uso

```python
from strategies import StrategyContext, catalog, history_bars, run

ctx = StrategyContext(symbol="BTCUSDT", tf="5m", tick_size=0.1, base_1m=df_1m)
extra = history_bars("ema_ribbon_pullback", {"rr": 2.5}, "5m")  # velas previas necesarias (la API carga el doble)
payload = run("ema_ribbon_pullback", df_5m, {"rr": 2.5}, ctx, tail=500)

[c["id"] for c in catalog()]  # solo las visibles; catalog(include_experimental=True) las trae todas
```

---

## Cómo añadir una estrategia

1. Crear `src/strategies/library/<id>.py`. Los archivos que empiezan por `_` se ignoran.
2. Subclase de `Strategy` con `@register` y sus metadatos. Marcar `experimental = True` mientras solo sea de laboratorio y `session_based = True` si depende de la sesión.
3. Implementar `compute(df, params, ctx)`, que devuelve un `Analysis`. Usar los indicadores protegidos de `kit` (`safe_ema`, `safe_atr`, …), que devuelven NaN en series cortas en lugar de fallar.
4. Emitir las señales solo con `plan.make_signal`.
5. Declarar `history_bars` si algo recuerda más velas que `warmup_bars`: medias (también las del TF superior), ATR, ADX o RSI de Wilder, sesiones anteriores, niveles o enfriamientos. Cuenta todos los parámetros que alargan esa memoria, también lejos de su valor por defecto. `kit` tiene las cuentas hechas (`ema_bars`, `cross_bars`, `wilder_bars`, `session_history`, `cooldown_history`). `test_history_contract.py` lo comprueba: con esa historia deben salir las mismas señales que con mucha más.
6. Ejecutar `pytest tests/test_strategies`: las pruebas de contrato se aplican solas a la estrategia nueva.
7. Tras pasarla por el laboratorio, anotar el resultado en `strategies/validation.py`.

Una estrategia no experimental aparece sola en `GET /analysis/strategies`, en el panel y en el MCP.

---

## Límites conocidos

- Ninguna estrategia del catálogo está validada: en el barrido de la fase 1 y en los experimentos posteriores ninguna cumplió los criterios.
- La simulación no conoce el orden de los precios dentro de una vela de 1m.
- El delta y el perfil de volumen se calculan desde velas, no desde el libro de órdenes, así que son aproximaciones.
