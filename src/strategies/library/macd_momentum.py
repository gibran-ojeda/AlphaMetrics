"""T12 — Impulso con MACD a favor de una EMA de tendencia.

Reglas (largo; el corto es el espejo), evaluadas al cierre de la vela ``t``:

1. Tendencia: cierre por encima de la EMA ``trend_ema`` (50) y EMA con pendiente positiva
   (en 3 velas).
2. Impulso, según ``entry_mode``:

   * ``cross``: la línea MACD cruza al alza su señal en la vela ``t`` (el histograma pasa de
     negativo a positivo).
   * ``turn``: con el histograma aún negativo, toca fondo (al menos 0,05 ATR) y sube dos
     velas seguidas (el impulso se reanuda antes del cruce).

   Con ``zero_side`` activo la línea MACD debe estar por encima de cero (retroceso dentro de
   una tendencia, no un rebote contra ella).
3. ADX(14) ``>= adx_min`` (0 desactiva): en rango el MACD cruza una y otra vez.

Entrada a mercado. Stop a ``atr_mult`` ATR de la entrada (``stop_mode = atr``) o bajo el
último swing mínimo confirmado menos 0,2 ATR (``swing``), forzado a
``[min_stop_atr, max_stop_atr]`` ATR. Objetivo a ``rr`` R. Sin repetición del mismo lado
durante 3 velas.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from strategies import kit
from strategies.base import Strategy, register
from strategies.params import ParamSpec, Params
from strategies.plan import StopRules, make_signal
from strategies.text import fnum, fpct, fsigned
from strategies.types import (
    Analysis,
    CheckItem,
    Marker,
    Overlay,
    PanelItem,
    PaneSpec,
    RefLine,
    Role,
    Side,
    Signal,
    StrategyContext,
    Tone,
)
from structure import last_swing_levels
from trend import ma_cross, macd

ATR_PERIOD = 14
ADX_PERIOD = 14
SLOPE_BARS = 3  # velas de pendiente de la EMA de tendencia
SWING_BARS = 3  # velas a cada lado para confirmar un swing
SWING_PAD_ATR = 0.2  # colchón del stop bajo el swing
TURN_MIN_ATR = 0.05  # profundidad mínima del fondo del histograma (en ATR)
COOLDOWN_BARS = 3  # sin repetición del mismo lado


@register
class MacdMomentum(Strategy):
    id = "macd_momentum"
    name = "Impulso con MACD"
    summary = "Entra en la reanudación del impulso (cruce MACD/señal sobre cero) a favor de una EMA de tendencia."
    description = (
        "El MACD mide el impulso como diferencia de EMAs. Con el precio sobre una EMA de "
        "tendencia (50) con pendiente, un cruce de MACD sobre su señal estando MACD por encima "
        "de cero marca que un retroceso termina y el impulso se reanuda (espejo para cortos). "
        "Modo alternativo: el histograma toca fondo y sube dos velas seguidas. Filtro de ADX "
        "contra el rango. Stop por ATR o bajo el último swing; objetivo a R:R fijo. NO usar en "
        "mercados laterales (cruces constantes y falsos), ni como señal de sobrecompra o "
        "sobreventa (el MACD no está acotado), ni en cruces tardíos con el impulso ya agotado "
        "tras un tramo largo."
    )
    category = "trend"
    recommended_tfs = ("5m", "15m", "30m")
    min_bars = 80
    evidence = "folclore"
    evidence_note = (
        "Indicador documentado (StockCharts) sin test publicado de su uso intradía neto de "
        "costes; la propia fuente avisa de falsos cruces en mercados laterales."
    )
    param_specs = (
        ParamSpec(name="macd_fast", label="EMA rápida del MACD", kind="int", default=12,
                  min=2, max=60, group="MACD", description="Periodo de la EMA rápida."),
        ParamSpec(name="macd_slow", label="EMA lenta del MACD", kind="int", default=26,
                  min=5, max=120, group="MACD", description="Periodo de la EMA lenta."),
        ParamSpec(name="macd_signal", label="Señal del MACD", kind="int", default=9, min=2,
                  max=50, group="MACD",
                  advanced=True, description="Periodo de la EMA de la línea MACD."),
        ParamSpec(name="entry_mode", label="Gatillo", kind="choice", default="cross",
                  choices=("cross", "turn"),
                  choice_labels=("Cruce MACD / señal", "Giro del histograma"), group="Señal",
                  description="Cruce de la línea MACD sobre su señal, o histograma que toca "
                              "fondo y sube dos velas (antes del cruce)."),
        ParamSpec(name="zero_side", label="MACD del lado de la tendencia", kind="bool",
                  default=True, group="Señal",
                  description="Exigir la línea MACD por encima (largos) o por debajo (cortos) "
                              "de cero: solo retrocesos dentro de la tendencia."),
        ParamSpec(name="trend_ema", label="EMA de tendencia", kind="int", default=50, min=10,
                  max=300, group="Filtros",
                  description="Periodo de la EMA; el precio debe estar del lado de la "
                              "operación y la EMA tener pendiente a favor."),
        ParamSpec(name="adx_min", label="ADX mínimo", kind="float", default=20.0, min=0.0,
                  max=60.0, step=1.0, group="Filtros",
                  description="ADX(14) mínimo para operar; 0 desactiva el filtro."),
        ParamSpec(name="stop_mode", label="Stop", kind="choice", default="atr",
                  choices=("atr", "swing"), choice_labels=("Múltiplo de ATR", "Último swing"),
                  group="Gestión", description="Distancia fija en ATR o último swing "
                                               "confirmado."),
        ParamSpec(name="atr_mult", label="Stop (ATR)", kind="float", default=1.5, min=0.5,
                  max=5.0, step=0.1, group="Gestión",
                  description="Distancia del stop a la entrada en ATR (modo ATR)."),
        ParamSpec(name="min_stop_atr", label="Stop mínimo (ATR)", kind="float", default=1.0,
                  min=0.0, max=3.0, step=0.1, group="Gestión", advanced=True,
                  description="Un stop más estrecho se amplía hasta aquí."),
        ParamSpec(name="max_stop_atr", label="Stop máximo (ATR)", kind="float", default=3.0,
                  min=0.5, max=10.0, step=0.1, group="Gestión", advanced=True,
                  description="Un stop más ancho descarta la operación."),
        ParamSpec(name="rr", label="R:R objetivo", kind="float", default=2.0, min=0.5,
                  max=10.0, step=0.1, group="Gestión", description="Múltiplo de R del T1."),
        ParamSpec(name="max_hold_bars", label="Duración máxima (velas)", kind="int",
                  default=36, min=1, max=1000, group="Gestión", advanced=True,
                  description="Salida por tiempo si no se alcanza stop ni objetivo."),
        ParamSpec(name="max_cost_r", label="Coste máximo (R)", kind="float", default=0.35,
                  min=0.05, max=2.0, step=0.05, group="Gestión", advanced=True,
                  description="Por encima de este coste ida y vuelta en R el plan no es viable."),
    )

    def check_params(self, params: Params) -> None:
        if params.get_int("macd_fast") >= params.get_int("macd_slow"):
            raise ValueError("la EMA rápida del MACD debe ser menor que la lenta")
        if params.get_float("min_stop_atr") > params.get_float("max_stop_atr"):
            raise ValueError("el stop mínimo no puede superar al máximo")

    book_exit_rule = ("largo: línea MACD bajo su señal; corto: sobre su señal "
                      "(macd_fast, macd_slow, macd_signal)")

    def book_exit(self, df: pd.DataFrame, params: Params,
                  ctx: StrategyContext) -> dict[Side, pd.Series] | None:
        """Momentum gone: a long exits while the MACD line is below its signal line, a short
        while it is above (the strategy's own ``macd_fast`` / ``macd_slow`` / ``macd_signal``)."""
        m = macd(df["close"], params.get_int("macd_fast"), params.get_int("macd_slow"),
                 params.get_int("macd_signal"))
        return kit.book_sides(df, m.macd < m.signal, m.macd > m.signal)

    def warmup_bars(self, params: Params) -> int:
        return max(params.get_int("macd_slow") + params.get_int("macd_signal") + 3,
                   params.get_int("trend_ema") + SLOPE_BARS, 2 * ADX_PERIOD + 1,
                   ATR_PERIOD + 1) + 1

    def history_bars(self, params: Params, tf_minutes: int) -> int:
        """El MACD y su señal (una EMA sobre otra: se suman), la EMA de tendencia, el ADX y el
        ATR asentados, más la cadena del enfriamiento."""
        return max(super().history_bars(params, tf_minutes),
                   kit.cross_bars(params.get_int("macd_slow") + params.get_int("macd_signal")),
                   kit.ema_bars(params.get_int("trend_ema")),
                   kit.wilder_bars(max(ADX_PERIOD, ATR_PERIOD))) + kit.cooldown_history(COOLDOWN_BARS)

    def compute(self, df: pd.DataFrame, params: Params, ctx: StrategyContext) -> Analysis:
        p = params
        c = df["close"]
        m = macd(c, p.get_int("macd_fast"), p.get_int("macd_slow"), p.get_int("macd_signal"))
        line, sig, hist = m.macd, m.signal, m.histogram
        trend_p = p.get_int("trend_ema")
        ema = kit.safe_ema(c, trend_p)
        atr = kit.safe_atr(df, ATR_PERIOD)
        adx = kit.safe_adx(df, ADX_PERIOD)
        adx_min = p.get_float("adx_min")
        cross = ma_cross(line, sig)
        zero = p.get_bool("zero_side")
        with np.errstate(invalid="ignore", divide="ignore"):
            ema_slope = (ema - ema.shift(SLOPE_BARS)) / SLOPE_BARS / atr
            hist_atr = hist / atr
        h1, h2, h3 = hist.shift(1), hist.shift(2), hist.shift(3)
        bottom = TURN_MIN_ATR * atr
        turn_up = (hist < 0) & (hist > h1) & (h1 > h2) & (h2 <= h3) & (h2 < -bottom)
        turn_dn = (hist > 0) & (hist < h1) & (h1 < h2) & (h2 >= h3) & (h2 > bottom)
        adx_ok = (adx >= adx_min) if adx_min > 0 else _true(df)
        is_cross = p.get_str("entry_mode") == "cross"
        conds: dict[Side, dict[str, pd.Series]] = {
            "long": {
                "trend": (c > ema) & (ema_slope > 0),
                "zero": (line > 0) if zero else _true(df),
                "trigger": (cross > 0) if is_cross else turn_up,
                "adx": adx_ok,
            },
            "short": {
                "trend": (c < ema) & (ema_slope < 0),
                "zero": (line < 0) if zero else _true(df),
                "trigger": (cross < 0) if is_cross else turn_dn,
                "adx": adx_ok,
            },
        }
        signals = self._signals(df, p, ctx, conds, atr)

        last = kit.last_closed_pos(df)
        assert last is not None  # analyze guarantees enough closed bars
        return Analysis(
            overlays=self._overlays(df, p, ema, line, sig, hist, adx, cross, signals),
            panes=(
                PaneSpec(id="macd", title=f"MACD({p.get_int('macd_fast')}, "
                                          f"{p.get_int('macd_slow')}, {p.get_int('macd_signal')})",
                         ref_lines=(RefLine(value=0.0),)),
                PaneSpec(id="regime", title=f"Régimen: ADX({ADX_PERIOD})", ref_lines=(
                    RefLine(value=adx_min, label="mínimo", role="warn"),) if adx_min > 0
                    else ()),
            ),
            panel=self._panel(df, p, last, ema, ema_slope, line, sig, hist, hist_atr, adx, atr,
                              cross),
            checklist=self._checklist(p, last, c, ema, conds, adx),
            signals=signals, notes=[],
        )

    # ------------------------------------------------------------------ pieces
    def _signals(
        self, df: pd.DataFrame, p: Params, ctx: StrategyContext,
        conds: dict[Side, dict[str, pd.Series]], atr: pd.Series,
    ) -> list[Signal]:
        rules = StopRules(min_atr=p.get_float("min_stop_atr"),
                          max_atr=p.get_float("max_stop_atr"),
                          max_cost_r=p.get_float("max_cost_r"))
        swings = last_swing_levels(df["high"], df["low"], left=SWING_BARS, right=SWING_BARS)
        closes = df["close"].to_numpy(dtype=np.float64)
        closed = kit.closed_mask(df)
        candidates: list[tuple[int, Side]] = []
        for side in ("long", "short"):
            mask = closed.copy()
            for cond in conds[side].values():
                mask &= cond.fillna(False).to_numpy(dtype=bool)
            candidates += [(int(i), side) for i in np.flatnonzero(mask)]
        candidates.sort()

        by_swing = p.get_str("stop_mode") == "swing"
        mult = p.get_float("atr_mult")
        is_cross = p.get_str("entry_mode") == "cross"
        out: list[Signal] = []
        last_pos: dict[Side, int] = {"long": -10**9, "short": -10**9}
        for pos, side in candidates:
            if pos - last_pos[side] <= COOLDOWN_BARS:
                continue
            a, entry = kit.at(atr, pos), float(closes[pos])
            if side == "long":
                stop = entry - mult * a
                swing = kit.at(swings["last_low"], pos)
                if by_swing and np.isfinite(swing) and swing < entry:
                    stop = swing - SWING_PAD_ATR * a
            else:
                stop = entry + mult * a
                swing = kit.at(swings["last_high"], pos)
                if by_swing and np.isfinite(swing) and swing > entry:
                    stop = swing + SWING_PAD_ATR * a
            word = "alcista" if side == "long" else "bajista"
            what = ("Cruce del MACD sobre su señal" if side == "long" and is_cross else
                    "Cruce del MACD bajo su señal" if is_cross else
                    f"Giro {word} del histograma del MACD")
            res = make_signal(
                df, pos, ctx, side=side, stop=stop, rr=p.get_float("rr"), atr=a, rules=rules,
                max_hold_bars=p.get_int("max_hold_bars"),
                reason=f"{what} a favor de la EMA {p.get_int('trend_ema')} {word}",
                tags=("macd", "momentum", "trend"),
                invalidation="Se invalida si el precio toca el stop o el MACD vuelve a cruzar "
                             "en contra antes de ejecutar.",
            )
            if isinstance(res, Signal):
                out.append(res)
                last_pos[side] = pos
        return out

    def _overlays(
        self, df: pd.DataFrame, p: Params, ema: pd.Series, line: pd.Series, sig: pd.Series,
        hist: pd.Series, adx: pd.Series, cross: pd.Series, signals: list[Signal],
    ) -> list[Overlay]:
        times = kit.times_of(df)
        cr = cross.to_numpy(dtype=np.int64)
        crosses = [
            Marker(time=int(times[i]), position="below" if cr[i] > 0 else "above",
                   shape="circle", role="bull" if cr[i] > 0 else "bear")
            for i in np.flatnonzero(cr != 0).tolist()
        ]
        hv = hist.to_numpy(dtype=np.float64)
        roles: list[Role | None] = [None] * len(hv)
        for i in range(len(hv)):
            if not np.isfinite(hv[i]):
                continue
            prev = hv[i - 1] if i > 0 else float("nan")
            rising = np.isfinite(prev) and hv[i] > prev
            if hv[i] >= 0:
                roles[i] = "bull" if rising else "muted"
            else:
                roles[i] = "muted" if rising else "bear"
        return [
            kit.line("trend_ema", f"EMA {p.get_int('trend_ema')} (tendencia)", ema,
                     role="tertiary", width=2),
            kit.markers("crosses", "Cruces MACD / señal", crosses, role="neutral",
                        visible=False),
            kit.signal_markers(signals),
            kit.histogram("macd_hist", "Histograma", hist, pane="macd", bar_roles=roles,
                          decimals=4),
            kit.line("macd_line", "MACD", line, pane="macd", role="primary", decimals=4),
            kit.line("macd_signal", "Señal", sig, pane="macd", role="secondary", decimals=4),
            kit.line("adx", f"ADX({ADX_PERIOD})", adx, pane="regime", role="primary", decimals=2),
        ]

    def _panel(
        self, df: pd.DataFrame, p: Params, i: int, ema: pd.Series, ema_slope: pd.Series,
        line: pd.Series, sig: pd.Series, hist: pd.Series, hist_atr: pd.Series, adx: pd.Series,
        atr: pd.Series, cross: pd.Series,
    ) -> list[PanelItem]:
        close = kit.at(df["close"], i)
        a, e = kit.at(atr, i), kit.at(ema, i)
        ml, sl, hi = kit.at(line, i), kit.at(sig, i), kit.at(hist, i)
        hprev = kit.at(hist, i - 1)
        accel = kit.div(hi - hprev, a)
        sl_ema, ax = kit.at(ema_slope, i), kit.at(adx, i)
        dist = (kit.div(close, e) - 1) * 100
        tone: Tone
        if np.isfinite(hi) and np.isfinite(hprev):
            rising = hi > hprev
            if hi >= 0:
                h_read = ("impulso alcista y acelerando" if rising
                          else "impulso alcista pero frenando")
            else:
                h_read = ("impulso bajista que se debilita" if rising
                          else "impulso bajista y acelerando")
            tone = ("bull" if hi >= 0 else "bear") if rising == (hi >= 0) else "neutral"
        else:
            h_read, tone = "sin datos suficientes", "neutral"
        cr = cross.to_numpy(dtype=np.int64)
        idx = np.flatnonzero(cr[: i + 1] != 0)
        if idx.size:
            since = int(i - idx[-1])
            cross_side = "al alza" if cr[idx[-1]] > 0 else "a la baja"
            cross_val: int | None = since
            cross_read = f"último cruce {cross_side} hace {since} velas"
        else:
            cross_val, cross_read = None, "sin cruces en los datos"
        return [
            kit.item("MACD", "Línea MACD", kit.div(ml, a), "atr",
                     "por encima de cero: impulso alcista" if ml > 0 else
                     "por debajo de cero: impulso bajista" if ml < 0 else "en cero",
                     kit.tone_of(ml)),
            kit.item("MACD", "Línea de señal", kit.div(sl, a), "atr",
                     "MACD por encima de su señal" if ml > sl else "MACD por debajo de su señal",
                     kit.tone_of(ml - sl)),
            kit.item("MACD", "Histograma", kit.div(hi, a), "atr", h_read, tone),
            kit.item("MACD", "Aceleración del histograma", accel, "atr",
                     f"{fsigned(accel)} ATR respecto a la vela anterior"
                     if np.isfinite(accel) else "sin datos", kit.tone_of(accel)),
            kit.item("MACD", "Último cruce", cross_val, "int", cross_read),
            kit.item("Tendencia", f"Precio vs EMA {p.get_int('trend_ema')}", dist, "pct",
                     f"cierre {fsigned(dist)} % respecto a la EMA", kit.tone_of(dist)),
            kit.item("Tendencia", f"Pendiente EMA {p.get_int('trend_ema')}", sl_ema, "atr",
                     f"{'sube' if sl_ema > 0 else 'baja'} {fnum(abs(sl_ema), 3)} ATR por vela",
                     kit.tone_of(sl_ema)),
            kit.item("Régimen", f"ADX({ADX_PERIOD})", ax, "float",
                     "tendencia fuerte" if ax > 25 else "sin tendencia" if ax < 20
                     else "zona gris",
                     "warn" if p.get_float("adx_min") > 0 and ax < p.get_float("adx_min")
                     else "neutral"),
            kit.item("Volatilidad", f"ATR({ATR_PERIOD})", a, "price",
                     f"{fpct(kit.div(a, close) * 100, 3)} del precio"),
        ]

    def _checklist(
        self, p: Params, i: int, c: pd.Series, ema: pd.Series,
        conds: dict[Side, dict[str, pd.Series]], adx: pd.Series,
    ) -> list[CheckItem]:
        side: Side = "long" if kit.at(c, i) >= kit.at(ema, i) else "short"
        cs = {name: bool(series.fillna(False).iat[i]) for name, series in conds[side].items()}
        up = side == "long"
        trend_p = p.get_int("trend_ema")
        items = [
            kit.check(f"Precio {'sobre' if up else 'bajo'} la EMA {trend_p} con pendiente "
                      f"{'alcista' if up else 'bajista'}", cs["trend"],
                      f"evaluado para {'largos' if up else 'cortos'}"),
        ]
        if p.get_bool("zero_side"):
            items.append(kit.check(f"MACD {'sobre' if up else 'bajo'} cero", cs["zero"]))
        if p.get_str("entry_mode") == "cross":
            items.append(kit.check(
                f"MACD cruza {'sobre' if up else 'bajo'} su señal en esta vela", cs["trigger"]))
        else:
            items.append(kit.check(
                "Histograma toca fondo y gira a favor dos velas seguidas", cs["trigger"],
                "con el histograma aún del lado contrario"))
        if p.get_float("adx_min") > 0:
            items.append(kit.check(f"ADX ≥ {fnum(p.get_float('adx_min'), 0)}", cs["adx"],
                                   f"ADX = {fnum(kit.at(adx, i), 1)}"))
        return items


def _true(df: pd.DataFrame) -> pd.Series:
    return pd.Series(True, index=df.index)

