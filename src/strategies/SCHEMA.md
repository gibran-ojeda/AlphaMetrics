# Contrato de estrategias — esquema del payload (schema_version 1)

Este documento describe el JSON que produce `strategies.run(...)` (y, sin
`candles`/`stats`/`outcome`, `StrategyResult.to_dict()`). Es el único contrato entre la
librería y el frontend (React + lightweight-charts v5). Cualquier cambio incompatible
incrementa `schema_version`.

```python
from strategies import StrategyContext, run, catalog

ctx = StrategyContext(symbol="BTCUSDT", tf="5m", tick_size=0.1, base_1m=df_1m)
extra = history_bars("ema_ribbon_pullback", {"rr": 2.5}, "5m")   # velas de historia
payload = run("ema_ribbon_pullback", df_5m_con_historia, {"rr": 2.5}, ctx, tail=500)
catalog()   # metadatos + ParamSpec de todas las estrategias, para construir el formulario
```

### Ventana de cálculo y ventana visible

`run(..., tail=N)` calcula la estrategia (indicadores, señales y estadísticas) sobre
**todas** las velas de `df`, pero el payload solo muestra las **N últimas**: `t`,
`candles`, las series de los overlays (`values`, `upper`, `lower`, `bar_roles`), los
`markers` y las `signals` con `t` dentro de la ventana, y los `segments` / `zones` /
`profile` recortados (se descartan los que terminan antes; los demás empiezan en la primera
vela visible). `proposal` y `stats` no se recortan: `stats` cubre todas las señales
evaluadas e informa de su ventana (`from`, `to`, `bars`, `days`), así que
`stats.counts.signals` puede ser mayor que `len(signals)`.

Cuántas velas cargar: `N + HISTORY_MARGIN × history_bars(id, params, tf)` (margen 2; el vivo
y el laboratorio cargan lo mismo). Cada estrategia declara
`history_bars(params, tf_minutes)` = velas ANTERIORES a la ventana visible necesarias para
que las señales sean las mismas que con mucha más historia (lo comprueba
`test_history_contract.py`; por defecto su calentamiento; con medias largas o de un TF
superior, `kit.ema_bars`; las de sesión
piden las sesiones que necesitan expresadas en velas del TF: VWAP de sesión → 1 sesión;
niveles / pivotes / perfil de la sesión previa → 2; ORB con RVOL de 14 sesiones → 15). El
catálogo lo publica por TF con los parámetros por defecto (`history_bars: {"1m": …,
"5m": …}`) y `meta.history_bars` lo da para los parámetros usados.

Temporalidades de cada estrategia: `catalog()[i].tfs` (`Strategy.supported_tfs()`), de `1m` a
`4h`; las de sesión (`session_based`) solo hasta `1h`, porque con 6–12 velas por día su lógica
de sesión degenera (el laboratorio tampoco las barre ahí). `history_bars` trae una entrada por
cada una de ellas. La API responde 422 si se pide una estrategia en un TF que no admite.

Cada entrada del catálogo trae además el estado de validación del laboratorio (backtest de la fase 1 o del experimento que probó la estrategia; distinto de `evidence`, que es el respaldo bibliográfico): `validation` (`validated | not_validated | untested`), `validation_note` (nota corta con las cifras) y `validation_report` (ruta del informe). Se define en `strategies/validation.py` (mapa `VALIDATION`; lo que no figura es `untested`). Un cliente que no conozca estas claves puede ignorarlas.

### Parámetros del formulario (`catalog()[i].params`)

Cada parámetro es un `ParamSpec.to_dict()`: `name`, `label`, `kind`
(`int | float | bool | choice`), `default`, `min`, `max`, `step`, `choices`,
`choice_labels`, `description`, `group` y **`advanced`** (bool). Regla común a todas las
estrategias: como mucho **9** parámetros visibles (`advanced: false`); el resto se marca
`advanced: true` y el formulario los muestra plegados bajo «Avanzado». Son avanzados, por
este orden de preferencia, el ajuste fino de la gestión (margen del stop, stop mínimo y
máximo en ATR, duración máxima, coste máximo en R), los periodos secundarios (ATR, ER,
EMA de objetivo, multiplicador del TF superior) y las ventanas internas del patrón
(enfriamiento, velas del pivote izquierdo…). Un parámetro avanzado se valida y se aplica
igual que los demás.

## Reglas generales

| Regla | Detalle |
|---|---|
| Tiempo | Entero, **segundos epoch UTC**, siempre el **open** de la vela. |
| Series | Columnares, alineadas a `t`: `values[i]` pertenece a `t[i]`; misma longitud. |
| Faltantes | `NaN`/`inf` → `null`. El JSON se genera con `allow_nan=False`. |
| Redondeo | Precios a los decimales del tick (`meta.price_decimals`); subpaneles a 4. |
| Tipos | Solo `int`, `float`, `str`, `bool`, `null`, listas y objetos (nada de numpy). |
| Causalidad | Una señal se decide al **cierre** de su vela `t`: `signal_time = t + tf`. Nunca hay señal sobre una vela con `complete=false`. Prefijo estable: añadir velas no cambia señales pasadas. |
| Errores | Datos malos o cortos **no lanzan**: `meta.status = "insufficient_data"` con mensaje. Parámetros inválidos **sí** lanzan `ValueError` (mensaje en español, para mostrarlo). |
| Idioma | Todo texto visible (labels, readings, reasons, warnings) en español. |

## Raíz

| Clave | Tipo | Descripción |
|---|---|---|
| `schema_version` | int | `1`. |
| `meta` | object | Ver abajo. |
| `t` | int[] | Open de cada vela del TF (ascendente). |
| `panes` | Pane[] | Subpaneles bajo el precio (el panel `"price"` está implícito). |
| `overlays` | Overlay[] | Dibujos, en orden de pintado (los primeros, debajo). |
| `panel` | PanelItem[] | Lecturas de la última vela cerrada. |
| `checklist` | CheckItem[] | Condiciones del setup en la última vela cerrada. |
| `signals` | Signal[] | Señales históricas (orden cronológico), con `outcome`. |
| `proposal` | Proposal \| null | Plan vigente ahora (ver abajo). |
| `candles` | object \| null | `{o,h,l,c,v: float[], complete: bool[]}` alineado a `t` (`include_candles=False` lo omite). |
| `stats` | Stats \| null | Evaluación de las señales (`evaluate=False` → null; también null sin datos). |

### `meta`

`strategy`, `name`, `category` (`trend|mean_reversion|breakout|structure|volume`),
`evidence` (`publicada|mixta|folclore`), `status` (`ok|insufficient_data`), `message`,
`symbol`, `tf`, `tf_minutes`, `tick_size`, `price_decimals`, `asset_class`,
`params` (valores resueltos, defaults incluidos), `n_bars` (velas del payload),
`n_bars_total` y `tail` (solo con `tail`: velas calculadas y ventana pedida),
`history_bars` (velas de historia recomendadas para estos parámetros y TF),
`last_closed_t` (open de la última vela cerrada o null), `notes` (avisos en español), `rejected_by_cost` (int: setups
descartados porque el stop necesario para cubrir comisiones no cabía en la estructura; si
es > 0 `notes` lo explica), `costs` (`fee_bps_taker`, `fee_bps_maker`, `slippage_bps`).

## Paneles

```json
{"id": "regime", "title": "Régimen: ADX(14) y ER×100",
 "ref_lines": [{"value": 20.0, "label": "ADX máx.", "role": "warn"}],
 "fixed_range": [0, 100]}
```

`fixed_range: null` = autoescala. `ref_lines` son líneas horizontales fijas.

## Roles (colores semánticos)

La librería **no** emite colores: emite `role` y el frontend lo mapea a su paleta
(claro/oscuro).

| role | uso |
|---|---|
| `primary` | serie principal de la estrategia (VWAP, EMA rápida) |
| `secondary`, `tertiary` | series de apoyo |
| `bull` / `bear` | alcista / bajista (histogramas, señales largas / cortas) |
| `neutral` | marcadores y niveles sin sesgo |
| `muted` | contexto discreto (bandas, rellenos, señales **no viables**) |
| `warn` | condiciones extremas / atención |

En `items[]` (markers, segments, zones) un `role` no nulo sobrescribe el del overlay.

Convenciones comunes a todas las estrategias (las comprueba `test_contract.py` donde se
pueden comprobar):

| elemento | convención |
|---|---|
| máximos / resistencias (PDH, techo, máximo de sesión, liquidez arriba) | `bear` |
| mínimos / soportes (PDL, suelo, mínimo de sesión, liquidez abajo) | `bull` |
| VWAP de sesión | línea `primary`, id `vwap`, etiqueta «VWAP de sesión»; bandas `muted` «VWAP ±kσ» |
| ADX | línea id `adx`, `primary`, en el panel `regime` titulado «Régimen: ADX(14)…» |
| marcadores de señales | id `signals`, «Señales» (`kit.signal_markers`: largo `bull`, corto `bear`, no viable `muted`) |
| condiciones extremas / zona de bloqueo | `warn` / `muted` |

Grupos del panel con el mismo nombre en todas: `Volatilidad` (ATR), `Régimen` (ADX, ER,
Choppiness), `Sesión` (ancla, velas desde el ancla, extremos de la sesión en curso),
`Flujo` (delta de agresión, CVD), `Filtros` (condiciones que bloquean), `Contexto` (TF
superior). Las etiquetas usan «VWAP», «ATR(n)», «ADX(n)», «EMA n» y «sesión» (nunca
«día» salvo en PDH/PDL).

### Tipos cerrados

Todos los valores enumerados del payload son cadenas de un conjunto cerrado (en Python,
`Literal` en `strategies.types`; el frontend puede tiparlos igual):

| tipo | valores | dónde |
|---|---|---|
| `Role` | `primary`, `secondary`, `tertiary`, `bull`, `bear`, `neutral`, `muted`, `warn` | `role` de overlays, items y `ref_lines`; `neg_role`, `bar_roles[]` |
| `Tone` | `bull`, `bear`, `neutral`, `warn` | `panel[].tone` |
| `Side` | `long`, `short` | `signals[].side`, `proposal.side`, `outcomes[].side` |
| `LineStyle` | `solid`, `dashed`, `dotted` | `style` de `line`, `band` y `segments` |

### Tiempos

Todo tiempo es **epoch en segundos (UTC) de la apertura de la vela**, el mismo eje que
`t[]`: `markers.items[].t` (en Python `Marker.time`, serializado como `t`),
`segments` / `zones` `t0` / `t1`, `signals[].t`. Un marcador cae siempre sobre una vela
de `t[]` (o fuera de la ventana si se recorta con `tail`).

## Overlays

Campos comunes: `type`, `id` (único y estable: el frontend guarda el toggle de leyenda
con él), `label`, `pane` (`"price"` o un `panes[].id`), `role`, `visible` (estado
inicial; los secundarios pueden arrancar ocultos).

| type | campos propios | dibujo sugerido (lightweight-charts v5) |
|---|---|---|
| `line` | `values[]`, `style` (`solid\|dashed\|dotted`), `width` | `LineSeries`; `null` = hueco (whitespace) |
| `band` | `upper[]`, `lower[]`, `fill`, `style` | dos `LineSeries` (+ relleno si `fill`) |
| `histogram` | `values[]`, `neg_role`, `bar_roles[]\|null` | `HistogramSeries`; color por barra = `bar_roles[i]` ?? (`values[i] >= 0` ? `role` : `neg_role`) |
| `markers` | `items[]: {t, position (above\|below\|at), shape (arrow_up\|arrow_down\|circle\|square), text, role, price}` | `createSeriesMarkers` sobre la serie de velas; `price` (opcional) fija la altura |
| `hline` | `price`, `style`, `width` | `createPriceLine` |
| `segments` | `style`, `width`, `items[]: {t0, t1, price, label, role}` | línea horizontal de `t0` a `t1`; `t1: null` = abierta hasta el borde derecho |
| `zones` | `items[]: {t0, t1, top, bottom, label, role}` | rectángulo (primitive); `t1: null` = abierta |
| `profile` | `items[]: {t0, t1, bin_size, prices[], volumes[], poc, vah, val}` | histograma horizontal anclado a `[t0, t1]`; `prices` = centros de bin ascendentes |

## Panel y checklist

```json
{"group": "VWAP", "label": "Distancia al VWAP", "value": 1.4158, "fmt": "sigma",
 "reading": "precio 1.4σ por encima del VWAP", "tone": "neutral"}
```

`value` ya está en **unidades de presentación** de su `fmt`:

| fmt | unidad de `value` | ejemplo de presentación |
|---|---|---|
| `price` | moneda de cotización (decimales del tick) | `60.022.5` |
| `pct` | porcentaje (1.8 = 1.8 %) | `1.80 %` |
| `bps` | puntos básicos | `6.0 pb` |
| `r` | múltiplos de R | `1.25R` |
| `ratio` | 0..1 o cociente | `0.29` |
| `sigma` | desviaciones típicas | `1.42σ` |
| `atr` | múltiplos de ATR | `0.8 ATR` |
| `int` / `float` | número | `123` / `18.85` |
| `text` / `bool` / `time` | cadena / booleano / epoch s | — |

`tone`: `bull | bear | neutral | warn`. `group` agrupa tarjetas. `reading` es la
interpretación en lenguaje natural; mostrarla siempre junto al número.

Checklist: `{"label", "met": bool, "detail"}` evaluado sobre la última vela cerrada (las
condiciones de la estrategia, en el mismo orden en que las aplica).

## Señales

| Clave | Descripción |
|---|---|
| `id` | `"<t>-<side>"`, estable entre ejecuciones. |
| `t` | Open de la vela que generó la señal (para el marcador). |
| `signal_time` | `t + tf`: cierre de esa vela = momento de decisión. |
| `side` | `long \| short`. |
| `entry_type` | `market` (al open siguiente) \| `limit` (en `entry`) \| `stop` (al tocar `entry`). |
| `entry`, `stop`, `targets[]` | Precios en tick. `long`: `stop < entry < targets[0] < targets[1]`; `short`, al revés. `targets[0]` es T1 (el que usa la evaluación). |
| `expires_at` | Epoch s: si la entrada no se ejecuta antes, la orden caduca. |
| `cancel_if_close_beyond` | Precio o null. Solo órdenes `limit` / `stop` pendientes: se cancelan al cierre de la primera vela del TF que cierra más allá de ese nivel visto desde la entrada (por debajo si el nivel está bajo la entrada, por encima si está sobre ella). La evaluación da `no_fill` con nota «orden cancelada…» y la propuesta desaparece. Hoy lo usa fvg_bos_continuation (cierre al otro lado del FVG). El frontend puede dibujarlo como línea de invalidación de la orden. |
| `max_hold_bars`, `deadline` | Salida por tiempo (velas del TF) o en un instante fijo (o null). |
| `reason`, `invalidation`, `tags[]` | Texto del setup, qué lo anula, etiquetas. |
| `trigger` | Nombre corto del patrón de entrada en las estrategias que tienen varios (`"giro"` / `"pullback"` en supertrend_follow, `"ruptura"` / `"retest"` en donchian_break_retest, `"reentrada"` / `"rechazo"` en volume_profile_rotation, `"continuación"` / `"fallo"` en session_levels_break); `null` en las demás. Para etiquetar o filtrar sin leer `reason`. |
| `risk`, `risk_pct` | Distancia al stop en precio y en % de la entrada. |
| `rr`, `rr_t2` | R:R bruto a T1 / T2 (null si no hay T2). |
| `cost_r` | Coste ida y vuelta en R si sale en stop (taker + slippage en ambas patas). |
| `rr_net` | `win_r_net / (1 + cost_r)`. |
| `breakeven_winrate` | Acierto mínimo para no perder, con costes: `(1+c)/(win_r_net+1+c)`. |
| `viable`, `warnings[]` | `viable=false` si `cost_r > max_cost_r` o el objetivo no cubre costes; `warnings` lo explica en español. Pintar las no viables atenuadas (`muted`). Con el suelo de stop por coste (por defecto, ver abajo) `cost_r ≤ max_cost_r` siempre. |
| `outcome` | Resultado simulado (solo en `run`), ver abajo. |

### Suelo de stop por coste (`StopRules.min_stop_from_cost`, activo por defecto)

`make_signal` amplía el stop hasta la distancia mínima con la que las comisiones y el
slippage de una salida en stop no superan `max_cost_r` R:
`d_min = (pb_entrada + pb_salida) · entrada / (1e4 · max_cost_r ± pb_salida)` (`+` largos,
`−` cortos; con 5 pb taker + 1 pb de slippage por pata y 0.35R ≈ 34 pb de la entrada). Si el
objetivo es un múltiplo del riesgo (`rr`) se recalcula y el R:R se conserva. La señal se
**descarta** (y se cuenta en `meta.rejected_by_cost` / `stats.counts.rejected_by_cost`) si
ese stop supera el máximo en ATR de la estrategia o si un objetivo estructural queda por
debajo del R:R neto mínimo. Resultado: menos señales, pero operables. `StopRules` admite
también `min_stop_bps` (suelo fijo en pb). El `min_rr` de las estrategias se compara con el
R:R **neto** (`rr_net`).

### `outcome`

`status`: `closed` (cerrada), `open` (**abierta**: sin datos suficientes para resolver; si la
orden ya se ejecutó trae `entry_time` / `entry_price` — posición en curso —, si no son null —
orden pendiente —),
`no_fill` (no se ejecutó: limit/stop no tocado, hueco de datos, o la apertura ya superaba
stop/objetivo), `skipped` (otra operación seguía abierta — regla anti-solape —, o no viable
con `only_viable`). Campos: `exit_reason` (`target|stop|time`), `entry_time`,
`entry_price`, `exit_time`, `exit_price`, `r_gross`, `r_net` (con comisiones maker/taker y
slippage), `holding_minutes`, `bars_held` (velas del TF), `mae_r`, `mfe_r`, `note`.

La simulación usa velas de **1m** (`ctx.base_1m`); sin base usa las del TF
(`stats.resolution` lo indica). Si stop y objetivo caen en la misma vela, gana el stop.

## Propuesta (`proposal`)

Es la **última señal** más `valid_until`, `bars_left` y `last_price`, presente solo si sigue
vigente al cierre de la última vela cerrada: `signal_time ≤ ahora < expires_at` y ninguna
vela posterior ha tocado ya el stop o T1. El frontend dibuja él mismo sus niveles
(entrada/stop/T1/T2 como price lines) a partir de estos campos; las estrategias no emiten
overlays para la propuesta.

## Estadísticas (`stats`)

`resolution` (`"1m"` o el TF), `window_days` (amplitud de las velas usadas en la
simulación), `from` / `to` (epoch s: open de la primera vela calculada y cierre de la
última), `bars` (velas calculadas), `days` (`(to - from) / 86400`), `counts`
(`closed, open, no_fill, skipped, signals`, `rejected_by_cost`), `total_r`, `equity` (`[[exit_time, R
acumulado], ...]`) y `all` / `long` / `short` con: `n`, `win_rate`, `wilson_lb` (cota
inferior 95 % del acierto), `expectancy_r`, `profit_factor` (null sin pérdidas),
`max_dd_r`, `avg_hold_min`, `mae_r`, `mfe_r`, `cost_share` (fracción del R bruto que se
comen los costes), `t_stat`. Todas las R son **netas**.

## Ejemplo real recortado

`vwap_band_reversion` en 5m sobre datos sintéticos de rango (700 velas, base 1m). Series
recortadas a las 3 últimas velas, listas a 3 elementos y una sola señal; el resto es la
salida literal.

```json
{
  "schema_version": 1,
  "meta": {
    "strategy": "vwap_band_reversion", "status": "ok", "message": "",
    "symbol": "RANGO", "tf": "5m", "tf_minutes": 5, "tick_size": 0.1, "price_decimals": 1,
    "params": {"anchor": "auto", "band_k": 2.0, "t2_k": 1.0, "warmup_minutes": 45,
               "adx_max": 20.0, "er_max": 0.35, "er_period": 20, "vwap_slope_max": 0.1,
               "confirm_delta": false, "atr_period": 14, "stop_pad_atr": 0.25,
               "min_stop_atr": 0.5, "max_stop_atr": 3.0, "min_rr": 0.8,
               "max_hold_bars": 24, "max_cost_r": 0.35},
    "n_bars": 700, "last_closed_t": 1793787300, "notes": [],
    "name": "Reversión al VWAP desde bandas σ", "category": "mean_reversion",
    "evidence": "folclore", "asset_class": "crypto",
    "costs": {"fee_bps_taker": 5.0, "fee_bps_maker": 2.0, "slippage_bps": 1.0}
  },
  "t": [1793786700, 1793787000, 1793787300],
  "panes": [
    {"id": "zscore", "title": "Distancia al VWAP (σ)",
     "ref_lines": [{"value": 2.0, "label": "+2.0σ", "role": "warn"},
                   {"value": 0.0, "label": "", "role": "muted"},
                   {"value": -2.0, "label": "-2.0σ", "role": "warn"}],
     "fixed_range": null},
    {"id": "regime", "title": "Régimen: ADX(14) y ER×100",
     "ref_lines": [{"value": 20.0, "label": "ADX máx.", "role": "warn"},
                   {"value": 35.0, "label": "ER máx.", "role": "warn"}],
     "fixed_range": [0, 100]}
  ],
  "overlays": [
    {"type": "band", "id": "band_k", "label": "VWAP ±2.0σ", "pane": "price",
     "role": "secondary", "visible": true, "fill": false, "style": "dashed",
     "upper": [60288.0, 60288.8, 60290.7], "lower": [59752.5, 59753.5, 59754.4]},
    {"type": "line", "id": "vwap", "label": "VWAP de sesión", "pane": "price",
     "role": "primary", "visible": true, "style": "solid", "width": 2,
     "values": [60020.2, 60021.1, 60022.5]},
    {"type": "segments", "id": "session_open", "label": "Apertura de sesión",
     "pane": "price", "role": "neutral", "visible": true, "style": "dotted", "width": 1,
     "items": [{"t0": 1793750400, "t1": null, "price": 60042.9, "label": "Apertura",
                "role": null}]},
    {"type": "markers", "id": "signals", "label": "Señales", "pane": "price",
     "role": "neutral", "visible": true,
     "items": [{"t": 1793755500, "position": "below", "shape": "arrow_up", "text": "L",
                "role": "muted", "price": null}]},
    {"type": "histogram", "id": "zscore", "label": "Distancia al VWAP (σ)",
     "pane": "zscore", "role": "tertiary", "visible": true, "neg_role": "tertiary",
     "values": [1.15, 0.78, 1.42], "bar_roles": [null, null, null]},
    {"type": "line", "id": "adx", "label": "ADX(14)", "pane": "regime", "role": "primary",
     "visible": true, "style": "solid", "width": 1, "values": [19.96, 19.21, 18.85]}
  ],
  "panel": [
    {"group": "VWAP", "label": "VWAP de sesión", "value": 60022.5, "fmt": "price",
     "reading": "cierre +0.32 % respecto al VWAP", "tone": "neutral"},
    {"group": "VWAP", "label": "σ de sesión", "value": 0.2227, "fmt": "pct",
     "reading": "una σ equivale a 0.223 % del precio", "tone": "neutral"},
    {"group": "Flujo", "label": "Delta de la vela", "value": 28.849, "fmt": "pct",
     "reading": "agresión compradora neta del 29 % del volumen", "tone": "bull"}
  ],
  "checklist": [
    {"label": "ADX < 20", "met": true, "detail": "ADX = 18.9"},
    {"label": "Vela previa cerró fuera de +2.0σ", "met": false,
     "detail": "z previo = 0.78σ; evaluado para cortos"}
  ],
  "signals": [
    {"id": "1793755500-long", "t": 1793755500, "signal_time": 1793755800,
     "side": "long", "entry_type": "market",
     "entry": 59954.3, "stop": 59854.1, "targets": [60079.2, 60152.1],
     "expires_at": 1793756100, "max_hold_bars": 24, "deadline": null,
     "reason": "Cierre de vuelta dentro de la banda -2.0σ tras una excursión, en régimen lateral",
     "trigger": null, "cancel_if_close_beyond": null,
     "tags": ["mean_reversion", "vwap"],
     "invalidation": "Se invalida si el precio toca el stop o el VWAP antes de ejecutar, o si la sesión se reinicia.",
     "risk": 100.2, "risk_pct": 0.1671, "rr": 1.247, "rr_t2": 1.974, "rr_net": 0.447,
     "cost_r": 0.717, "breakeven_winrate": 0.6911, "viable": false,
     "warnings": ["Las comisiones y el slippage consumen 0.72R (máx. 0.35R): stop demasiado ajustado para 5m",
                  "R:R neto 0.45 < 1: hace falta un acierto superior al 69 %"],
     "outcome": {"status": "closed", "exit_reason": "target",
                 "entry_time": 1793755800, "entry_price": 59954.3,
                 "exit_time": 1793756400, "exit_price": 60079.2,
                 "r_gross": 1.247, "r_net": 0.768, "holding_minutes": 10, "bars_held": 2,
                 "mae_r": 0.146, "mfe_r": 1.469, "note": ""}}
  ],
  "proposal": null,
  "candles": {"o": [60159.6, 60173.7, 60125.2], "h": [60199.2, 60202.3, 60227.8],
              "l": [60142.0, 60108.2, 60115.1], "c": [60173.7, 60125.2, 60212.4],
              "v": [135.309, 122.49, 147.478], "complete": [true, true, true]},
  "stats": {
    "resolution": "1m", "window_days": 2.431,
    "counts": {"closed": 5, "open": 0, "no_fill": 0, "skipped": 0, "signals": 5},
    "total_r": 2.085,
    "all": {"n": 5, "win_rate": 0.8, "wilson_lb": 0.3755, "expectancy_r": 0.417,
            "profit_factor": 2.011, "max_dd_r": 2.062, "avg_hold_min": 18.4,
            "mae_r": 0.512, "mfe_r": 1.542, "cost_share": 0.3743, "t_stat": 0.654},
    "long": {"n": 2, "...": "mismas claves"},
    "short": {"n": 3, "...": "mismas claves"},
    "equity": [[1793703300, 0.356], [1793722440, 1.317], [1793756400, 2.085]]
  }
}
```

## Escribir una estrategia nueva

1. Crear `strategies/library/<id>.py` (se descubre solo; `_x.py` se ignora).
2. Subclase de `Strategy` decorada con `@register`; rellenar `id` (snake_case), `name`,
   `summary`, `description`, `category`, `recommended_tfs`, `evidence`, `evidence_note`,
   `param_specs` (`ParamSpec`, como mucho 9 sin `advanced=True`) y `min_bars`; opcional
   `check_params` / `warmup_bars` / `history_bars`.
3. Implementar `compute(df, params, ctx) -> Analysis`. `df` llega normalizado (UTC,
   minúsculas, float64, columna `complete`). No validar parámetros ni ordenar señales:
   lo hace `analyze`.
4. Indicadores con `kit.safe_*` (NaN en series cortas), divisiones escalares con
   `kit.div`, TF superior con `kit.htf_frame` + `kit.to_ltf`, sesiones con
   `kit.session_anchor_for`.
5. Señales con `plan.make_signal(df, pos, ctx, side=..., stop=..., rr=... | target=...,
   atr=..., rules=StopRules(...))`: redondea a tick, aplica el stop híbrido por ATR,
   calcula costes y rechaza velas en formación. Descartar los `Rejected`.
6. Overlays con `kit.line/band/histogram/markers/segments/zones` y
   `kit.signal_markers(signals)`; panel con `kit.item`, checklist con `kit.check`.
7. Ejecutar `pytest tests/test_strategies`: la batería de
   `test_contract.py` se aplica automáticamente a la estrategia nueva.
