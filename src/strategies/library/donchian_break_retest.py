"""T14 — Ruptura del canal de Donchian, directa o con retest del nivel roto.

Reglas (largo; el corto es el espejo), evaluadas al cierre de la vela ``t``:

1. Canal previo: máximo / mínimo de las ``period`` velas anteriores (``structure.range_breakout``,
   sin contar la vela actual). Ruptura: cierre fuera del canal en una vela que no continúa
   una ruptura previa; el nivel roto queda congelado (``structure.retest`` con un seguimiento
   por lado: el canal superior para largos y el inferior para cortos).
2. Filtro de la vela de ruptura: expansión de rango (rango verdadero >= ``min_range_atr`` ATR
   previos) y, opcional, volumen relativo >= ``rvol_min`` frente a las 20 velas previas.
3. ``mode="ruptura"``: entrada a mercado al cierre de la vela de ruptura.
   ``mode="retest"``: se espera hasta ``retest_within`` velas a que el precio vuelva al nivel
   (mínimo <= nivel + ``retest_tol_atr`` ATR) y la vela cierre de nuevo a favor; un cierre al
   otro lado del nivel cancela la espera. Cada ruptura da como mucho una entrada.
4. Sin repetir el mismo lado durante ``cooldown_bars`` velas.

Stop bajo el nivel roto (o bajo el mínimo desde la ruptura) menos ``stop_pad_atr`` ATR, dentro de
``[0,75; max_stop_atr]`` ATR. Objetivo a ``rr`` R o ``height_mult`` veces la altura del canal
roto, medida desde el nivel. Cierre por tiempo a las ``max_hold_bars`` velas.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from strategies import kit
from strategies.base import Strategy, register
from strategies.params import ParamSpec, Params
from strategies.plan import StopRules, make_signal
from strategies.text import fnum, fpct
from strategies.types import (
    Analysis,
    CheckItem,
    Marker,
    Overlay,
    PanelItem,
    PaneSpec,
    RefLine,
    Role,
    Segment,
    Side,
    Signal,
    StrategyContext,
    Tone,
)
from structure import range_breakout, retest
from volatility import true_range
from volume import rvol_simple

ATR_PERIOD = 14
RVOL_PERIOD = 20
MIN_STOP_ATR = 0.75

FloatArr = NDArray[np.float64]
BoolArr = NDArray[np.bool_]


@dataclass
class _Event:
    """Una ruptura del canal y lo que pasó después con su retest."""

    side: Side
    brk: int          # posición de la vela de ruptura
    level: float      # nivel roto, congelado en la ruptura
    height: float     # altura del canal roto
    end: int | None = None    # vela del retest / de la cancelación; None = sigue pendiente
    outcome: str = "pending"  # pending | retest | failed | expired


def _events(rt: pd.DataFrame, upper: FloatArr, lower: FloatArr) -> list[_Event]:
    """Rupturas y su desenlace a partir de ``structure.retest`` (un seguimiento por lado)."""
    found: list[tuple[int, int, _Event]] = []
    cols: tuple[tuple[Side, str, str], ...] = (("long", "break_up", "up"),
                                               ("short", "break_down", "down"))
    for k, (side, col, key) in enumerate(cols):
        ends = rt[f"end_{key}"].to_numpy(dtype=object)
        idx = rt[f"end_{key}_idx"].to_numpy(dtype=np.int64)
        closed_at = {int(idx[t]): (t, str(ends[t])) for t in np.flatnonzero(idx >= 0).tolist()}
        for b in np.flatnonzero(rt[col].to_numpy(dtype=bool)).tolist():
            end, outcome = closed_at.get(b, (None, "pending"))
            found.append((b, k, _Event(
                side=side, brk=b, level=float(upper[b] if side == "long" else lower[b]),
                height=float(upper[b] - lower[b]), end=end, outcome=outcome)))
    return [ev for _, _, ev in sorted(found, key=lambda x: (x[0], x[1]))]


@register
class DonchianBreakRetest(Strategy):
    id = "donchian_break_retest"
    name = "Ruptura de Donchian con retest"
    summary = "Entra en la ruptura del canal de N velas o en el retroceso al nivel roto."
    description = (
        "Un nuevo máximo (o mínimo) de N velas marca el inicio de un movimiento en el método "
        "clásico de Donchian. Hay dos modos: 'ruptura' entra al cierre de la vela que rompe el "
        "canal, con filtro de expansión de rango y volumen; 'retest' espera el retroceso al "
        "nivel roto y una vela que cierra de nuevo a favor, lo que filtra parte de las rupturas "
        "falsas a costa de perder las que no vuelven. El stop va bajo el nivel roto con un "
        "colchón de ATR y el objetivo es un R:R o la altura del canal. NO usar en rangos con "
        "ruido (muchas rupturas falsas seguidas), en horas de baja liquidez ni con canales "
        "muy estrechos frente al ATR, donde el stop queda cerca y las comisiones lo devoran."
    )
    category = "breakout"
    recommended_tfs = ("5m", "15m", "30m")
    min_bars = 30
    evidence = "folclore"
    evidence_note = (
        "La ruptura de N barras tiene tradición histórica en futuros de largo plazo (Donchian, "
        "Turtles), pero no se ha verificado en intradía neto de costes; el retest es una "
        "regla de practicantes."
    )
    param_specs = (
        ParamSpec(name="mode", label="Modo de entrada", kind="choice", default="ruptura",
                  choices=("ruptura", "retest"),
                  choice_labels=("Ruptura (al cierre fuera del canal)",
                                 "Retest (retroceso al nivel roto)"), group="Señal",
                  description="Ruptura: entra en la vela que rompe. Retest: espera el "
                              "retroceso al nivel y el cierre a favor."),
        ParamSpec(name="period", label="Canal de Donchian (velas)", kind="int", default=20,
                  min=5, max=100, group="Señal",
                  description="Velas previas cuyo máximo / mínimo forman el canal."),
        ParamSpec(name="min_range_atr", label="Expansión mínima de la vela (ATR)", kind="float",
                  default=1.0, min=0.0, max=4.0, step=0.1, group="Filtros",
                  description="La vela de ruptura debe tener un rango verdadero de al menos "
                              "estos ATR previos; 0 desactiva."),
        ParamSpec(name="rvol_min", label="RVOL mínimo de la ruptura", kind="float",
                  default=0.0, min=0.0, max=5.0, step=0.1, group="Filtros",
                  description="Volumen de la vela / media de las 20 previas; 0 desactiva "
                              "(sin volumen utilizable bloquea las señales)."),
        ParamSpec(name="cooldown_bars", label="Pausa tras una señal (velas)", kind="int",
                  default=10, min=0, max=200, group="Filtros", advanced=True,
                  description="No repite señal del mismo lado durante estas velas; 0 desactiva."),
        ParamSpec(name="retest_within", label="Ventana del retest (velas)", kind="int",
                  default=8, min=1, max=30, group="Retest",
                  description="Velas máximas tras la ruptura para que el precio vuelva al nivel."),
        ParamSpec(name="retest_tol_atr", label="Tolerancia del retest (ATR)", kind="float",
                  default=0.25, min=0.0, max=1.5, step=0.05, group="Retest", advanced=True,
                  description="El mínimo debe llegar a nivel + esta tolerancia."),
        ParamSpec(name="stop_mode", label="Stop", kind="choice", default="level",
                  choices=("level", "swing"),
                  choice_labels=("Bajo el nivel roto", "Bajo el mínimo desde la ruptura"),
                  group="Gestión", description="Referencia estructural del stop."),
        ParamSpec(name="stop_pad_atr", label="Colchón del stop (ATR)", kind="float",
                  default=0.5, min=0.0, max=2.0, step=0.05, group="Gestión", advanced=True,
                  description="Margen más allá de la referencia del stop."),
        ParamSpec(name="max_stop_atr", label="Stop máximo (ATR)", kind="float", default=3.0,
                  min=1.0, max=10.0, step=0.1, group="Gestión", advanced=True,
                  description="Un stop más ancho descarta la operación."),
        ParamSpec(name="target_mode", label="Objetivo", kind="choice", default="rr",
                  choices=("rr", "height"),
                  choice_labels=("Múltiplo del riesgo (R)", "Altura del canal"),
                  group="Gestión",
                  description="R:R fijo o 'measured move' desde el nivel roto."),
        ParamSpec(name="rr", label="R:R del objetivo", kind="float", default=2.0, min=0.5,
                  max=6.0, step=0.25, group="Gestión", description="Múltiplo del riesgo."),
        ParamSpec(name="height_mult", label="Altura del canal proyectada", kind="float",
                  default=1.0, min=0.25, max=5.0, step=0.25, group="Gestión", advanced=True,
                  description="Veces la altura del canal roto sumadas al nivel (modo altura)."),
        ParamSpec(name="max_hold_bars", label="Duración máxima (velas)", kind="int",
                  default=24, min=1, max=500, group="Gestión", advanced=True,
                  description="Salida por tiempo si no se alcanza stop ni objetivo."),
        ParamSpec(name="max_cost_r", label="Coste máximo (R)", kind="float", default=0.35,
                  min=0.05, max=2.0, step=0.05, group="Gestión", advanced=True,
                  description="Por encima de este coste ida y vuelta en R el plan no es viable."),
    )

    book_exit_rule = ("salida de las tortugas: largo con cierre bajo el mínimo de las "
                      "max(2, period // 2) velas anteriores; corto con cierre sobre su máximo")

    def book_exit(self, df: pd.DataFrame, params: Params,
                  ctx: StrategyContext) -> dict[Side, pd.Series] | None:
        """Turtle exit with half the entry channel: a long exits on a close below the lowest
        low of the previous ``max(2, period // 2)`` bars (current bar excluded), a short on a
        close above their highest high (:func:`range_breakout` with that period)."""
        n = max(2, params.get_int("period") // 2)
        rb = range_breakout(df["high"], df["low"], df["close"], period=n, confirm="close")
        return kit.book_sides(df, rb["break_down"], rb["break_up"])

    def warmup_bars(self, params: Params) -> int:
        return max(params.get_int("period"), 2 * ATR_PERIOD, RVOL_PERIOD) + 2

    # ------------------------------------------------------------------ compute
    def history_bars(self, params: Params, tf_minutes: int) -> int:
        """El canal y el ATR de Wilder asentado (fija el stop), más las velas en que ya puede
        haber señales antes de la ventana: la cadena del enfriamiento y, en modo retest, la
        rotura previa."""
        return max(super().history_bars(params, tf_minutes), kit.wilder_bars(ATR_PERIOD)) + max(
            kit.cooldown_history(params.get_int("cooldown_bars")), params.get_int("retest_within"))

    def compute(self, df: pd.DataFrame, params: Params, ctx: StrategyContext) -> Analysis:
        p = params
        h, lo, c = df["high"], df["low"], df["close"]
        rb = range_breakout(h, lo, c, period=p.get_int("period"), confirm="close")
        upper = rb["upper"].to_numpy(dtype=np.float64)
        lower = rb["lower"].to_numpy(dtype=np.float64)
        brk_up = rb["break_up"].to_numpy(dtype=bool)
        brk_dn = rb["break_down"].to_numpy(dtype=bool)
        atr = kit.safe_atr(df, ATR_PERIOD)
        atr_v = atr.to_numpy(dtype=np.float64)
        atr_prev = np.concatenate(([np.nan], atr_v[:-1]))
        tr = true_range(h, lo, c).to_numpy(dtype=np.float64)
        with np.errstate(invalid="ignore", divide="ignore"):
            expansion = tr / atr_prev
        rv = rvol_simple(df["volume"].fillna(0.0), RVOL_PERIOD).to_numpy(dtype=np.float64)
        tol = np.nan_to_num(p.get_float("retest_tol_atr") * atr_v, nan=0.0)
        # seguimiento por lado con el nivel congelado en la ruptura (librería)
        rt = retest(c, h, lo, rb["upper"], tolerance_atr=p.get_float("retest_tol_atr"),
                    within=p.get_int("retest_within"), atr_period=ATR_PERIOD,
                    level_down=rb["lower"])
        events = _events(rt, upper, lower)
        min_exp, rvol_min = p.get_float("min_range_atr"), p.get_float("rvol_min")

        def passes(pos: int) -> bool:
            ok_exp = min_exp <= 0 or (np.isfinite(expansion[pos]) and expansion[pos] >= min_exp)
            ok_vol = rvol_min <= 0 or (np.isfinite(rv[pos]) and rv[pos] >= rvol_min)
            return bool(ok_exp and ok_vol)

        closed = kit.closed_mask(df)
        signals = self._signals(df, p, ctx, events, passes, closed, atr_v, upper, lower)

        last = kit.last_closed_pos(df)
        assert last is not None
        notes: list[str] = []
        if rvol_min > 0 and not np.isfinite(rv).any():
            notes.append("Sin volumen utilizable: el filtro RVOL bloquea las señales "
                         "(ponlo a 0 para ignorarlo).")
        if p.get_str("mode") == "retest":
            notes.append("En modo retest la señal llega tras el retroceso: las rupturas que no "
                         "vuelven al nivel no se operan.")
        return Analysis(
            overlays=self._overlays(df, p, upper, lower, events, expansion, signals),
            panes=(PaneSpec(id="expansion", title="Expansión de rango (rango verdadero / ATR)",
                            ref_lines=(RefLine(value=1.0, role="muted"),
                                       *((RefLine(value=min_exp, label="mínimo", role="warn"),)
                                         if min_exp > 0 and min_exp != 1.0 else ()))),),
            panel=self._panel(df, p, last, upper, lower, atr_v, expansion, rv, events),
            checklist=self._checklist(df, p, last, upper, lower, brk_up, brk_dn, atr_v, tol,
                                      expansion, rv, events, signals),
            signals=signals, notes=notes,
        )

    # ------------------------------------------------------------------ pieces
    def _signals(
        self, df: pd.DataFrame, p: Params, ctx: StrategyContext, events: list[_Event],
        passes: Callable[[int], bool], closed: BoolArr, atr: FloatArr, upper: FloatArr, lower: FloatArr,
    ) -> list[Signal]:
        rules = StopRules(min_atr=MIN_STOP_ATR, max_atr=p.get_float("max_stop_atr"),
                          max_cost_r=p.get_float("max_cost_r"))
        retest_mode = p.get_str("mode") == "retest"
        pad, cooldown = p.get_float("stop_pad_atr"), p.get_int("cooldown_bars")
        stop_mode, target_mode = p.get_str("stop_mode"), p.get_str("target_mode")
        rr, hm = p.get_float("rr"), p.get_float("height_mult")
        lows = df["low"].to_numpy(dtype=np.float64)
        highs = df["high"].to_numpy(dtype=np.float64)
        period = p.get_int("period")
        cands: list[tuple[int, _Event]] = []
        for ev in events:
            if not passes(ev.brk):
                continue
            if retest_mode:
                if ev.outcome == "retest" and ev.end is not None:
                    cands.append((ev.end, ev))
            else:
                cands.append((ev.brk, ev))
        cands.sort(key=lambda x: (x[0], x[1].side))
        out: list[Signal] = []
        last: dict[Side, int] = {"long": -10**9, "short": -10**9}
        for t, ev in cands:
            if not closed[t] or (cooldown > 0 and t - last[ev.side] <= cooldown):
                continue
            a = float(atr[t])
            long = ev.side == "long"
            sgn = 1.0 if long else -1.0
            if stop_mode == "level":
                anchor = ev.level
            else:
                win = slice(max(ev.brk - 1, 0), t + 1)
                anchor = float(np.nanmin(lows[win]) if long else np.nanmax(highs[win]))
            stop = anchor - sgn * pad * a
            target: float | None = None
            rr_arg: float | None = rr
            if target_mode == "height":
                target, rr_arg = ev.level + sgn * hm * ev.height, None
            word = "al alza" if long else "a la baja"
            if retest_mode:
                reason = (f"Retest del nivel roto {word} ({fnum(ev.level, 2)}) tras "
                          f"{t - ev.brk} velas y cierre de nuevo a favor")
            else:
                reason = (f"Cierre fuera del canal de Donchian({period}) {word} con "
                          "expansión de rango")
            res = make_signal(
                df, t, ctx, side=ev.side, stop=stop, target=target, rr=rr_arg, atr=a,
                rules=rules, max_hold_bars=p.get_int("max_hold_bars"), reason=reason,
                tags=("breakout", "donchian", "retest" if retest_mode else "ruptura"),
                trigger="retest" if retest_mode else "ruptura",
                invalidation="Se invalida si el precio vuelve a cerrar dentro del canal roto, "
                             "toca el stop antes de ejecutar o el nivel deja de sostener.",
            )
            if isinstance(res, Signal):
                out.append(res)
                last[ev.side] = t
        return out

    def _overlays(
        self, df: pd.DataFrame, p: Params, upper: FloatArr, lower: FloatArr,
        events: list[_Event], expansion: FloatArr, signals: Sequence[Signal],
    ) -> list[Overlay]:
        secs = kit.times_of(df)
        n = len(df)
        period = p.get_int("period")
        segs: list[Segment] = []
        brk_marks: list[Marker] = []
        rt_marks: list[Marker] = []
        tag = {"retest": " (retest)", "failed": " (fallida)", "expired": " (sin retest)",
               "pending": ""}
        for ev in events:
            role: Role = "bull" if ev.side == "long" else "bear"
            end = ev.end if ev.end is not None else None
            segs.append(Segment(
                t0=int(secs[ev.brk]), t1=None if end is None and ev.brk >= n - 1 else
                int(secs[end if end is not None else n - 1]), price=ev.level,
                label=f"Nivel roto{tag[ev.outcome]}", role=role))
            brk_marks.append(Marker(
                time=int(secs[ev.brk]), position="above" if ev.side == "long" else "below",
                shape="circle", text="R", role=role))
            if ev.outcome == "retest" and end is not None:
                rt_marks.append(Marker(
                    time=int(secs[end]), position="below" if ev.side == "long" else "above",
                    shape="square", text="RT", role=role))
        min_exp = p.get_float("min_range_atr")
        bar_roles: list[Role | None] = [
            "warn" if min_exp > 0 and np.isfinite(x) and x >= min_exp else None
            for x in expansion.tolist()
        ]
        mid = (upper + lower) / 2.0
        return [
            kit.band("channel", f"Canal de Donchian({period}) previo", upper, lower,
                     role="secondary", fill=False, style="solid"),
            kit.line("channel_mid", "Punto medio del canal", mid, role="muted", style="dotted",
                     visible=False),
            kit.segments("broken_levels", "Nivel roto (de la ruptura a su retest)", segs,
                         role="neutral", style="dashed"),
            kit.markers("breaks", "Rupturas del canal", brk_marks, role="neutral"),
            kit.markers("retests", "Retests del nivel roto", rt_marks, role="neutral",
                        visible=p.get_str("mode") == "retest"),
            kit.signal_markers(signals),
            kit.histogram("expansion", "Rango verdadero / ATR", expansion, pane="expansion",
                          role="muted", neg_role="muted", bar_roles=bar_roles, decimals=2),
        ]

    def _panel(
        self, df: pd.DataFrame, p: Params, i: int, upper: FloatArr, lower: FloatArr,
        atr: FloatArr, expansion: FloatArr, rv: FloatArr, events: list[_Event],
    ) -> list[PanelItem]:
        close = float(df["close"].iat[i])
        up, dn, a = float(upper[i]), float(lower[i]), float(atr[i])
        height = up - dn
        height_atr = kit.div(height, a)
        pos_in = kit.div(close - dn, height)
        within = p.get_int("retest_within")
        recent = [e for e in events if e.brk <= i]
        ev = recent[-1] if recent else None
        state_tone: Tone = "neutral"
        if ev is None or i - ev.brk > 3 * within:
            state, reading = "sin ruptura reciente", "el precio no ha roto el canal hace poco"
        else:
            word = "alcista" if ev.side == "long" else "bajista"
            state_tone = "bull" if ev.side == "long" else "bear"
            age = i - ev.brk
            if ev.outcome == "pending":
                state = f"ruptura {word} hace {age} velas: esperando retest"
                reading = f"nivel roto en {fnum(ev.level, 2)}"
            elif ev.outcome == "retest":
                state = f"retest {word} completado"
                reading = f"el precio volvió al nivel {fnum(ev.level, 2)} y cerró a favor"
            elif ev.outcome == "failed":
                state, reading = f"ruptura {word} fallida", "cerró de nuevo al otro lado del nivel"
                state_tone = "warn"
            else:
                state, reading = f"ruptura {word} sin retest", "caducó la ventana del retest"
        exp, rvv = float(expansion[i]), float(rv[i])
        min_exp = p.get_float("min_range_atr")
        level_dist = (kit.div(close - ev.level, a)
                      if ev is not None and ev.outcome == "pending" else float("nan"))
        return [
            kit.item("Canal", "Techo del canal", up, "price",
                     f"máximo de las {p.get_int('period')} velas previas"),
            kit.item("Canal", "Suelo del canal", dn, "price",
                     f"mínimo de las {p.get_int('period')} velas previas"),
            kit.item("Canal", "Altura del canal", height_atr, "atr",
                     ("canal estrecho: stops cercanos, las comisiones pesan" if height_atr < 2
                      else "canal con recorrido suficiente") if np.isfinite(height_atr)
                     else "sin canal todavía",
                     "warn" if np.isfinite(height_atr) and height_atr < 2 else "neutral"),
            kit.item("Canal", "Posición del cierre", pos_in, "ratio",
                     "por encima del canal" if close > up else "por debajo del canal"
                     if close < dn else "dentro del canal"),
            kit.item("Ruptura", "Estado", state, "text", reading, state_tone),
            kit.item("Ruptura", "Expansión de la vela", exp, "atr",
                     "vela con rango expandido" if min_exp > 0 and exp >= min_exp
                     else "rango normal" if np.isfinite(exp) else "sin ATR todavía",
                     "warn" if min_exp > 0 and np.isfinite(exp) and exp < min_exp
                     else "neutral"),
            kit.item("Ruptura", "RVOL de la vela", rvv, "ratio",
                     "volumen por encima de la media" if rvv >= 1 else
                     "volumen por debajo de la media" if np.isfinite(rvv)
                     else "sin volumen utilizable",
                     "warn" if p.get_float("rvol_min") > 0 and np.isfinite(rvv)
                     and rvv < p.get_float("rvol_min") else "neutral"),
            kit.item("Retest", "Distancia al nivel roto", level_dist, "atr",
                     "retroceso pendiente hacia el nivel" if np.isfinite(level_dist)
                     else "sin retest pendiente"),
            kit.item("Volatilidad", f"ATR({ATR_PERIOD})", a, "price",
                     f"{fpct(kit.div(a, close) * 100, 3)} del precio por vela"),
        ]

    def _checklist(
        self, df: pd.DataFrame, p: Params, i: int, upper: FloatArr, lower: FloatArr,
        brk_up: BoolArr, brk_dn: BoolArr, atr: FloatArr, tol: FloatArr, expansion: FloatArr,
        rv: FloatArr, events: list[_Event], signals: Sequence[Signal],
    ) -> list[CheckItem]:
        close = float(df["close"].iat[i])
        low_i, high_i = float(df["low"].iat[i]), float(df["high"].iat[i])
        within = p.get_int("retest_within")
        period = p.get_int("period")
        min_exp, rvol_min = p.get_float("min_range_atr"), p.get_float("rvol_min")
        pend = [e for e in events if e.brk <= i and i - e.brk <= within and e.end is None]
        retest_mode = p.get_str("mode") == "retest"
        ev: _Event | None = pend[-1] if retest_mode and pend else None
        side: Side = (ev.side if ev is not None
                      else "long" if close >= (upper[i] + lower[i]) / 2 else "short")
        long = side == "long"
        items: list[CheckItem] = []
        if retest_mode:
            brk_pos = ev.brk if ev is not None else None
            items.append(kit.check(
                f"Ruptura del canal en las últimas {within} velas", ev is not None,
                f"nivel roto {fnum(ev.level, 2)} hace {i - ev.brk} velas" if ev is not None
                else f"evaluado para {'largos' if long else 'cortos'}; sin ruptura pendiente"))
            if min_exp > 0:
                x = float(expansion[brk_pos]) if brk_pos is not None else float("nan")
                items.append(kit.check(f"Vela de ruptura con expansión ≥ {fnum(min_exp, 1)} ATR",
                                       bool(np.isfinite(x) and x >= min_exp),
                                       f"expansión = {fnum(x, 2)} ATR"))
            if rvol_min > 0:
                x = float(rv[brk_pos]) if brk_pos is not None else float("nan")
                items.append(kit.check(f"RVOL de la ruptura ≥ {fnum(rvol_min, 1)}",
                                       bool(np.isfinite(x) and x >= rvol_min),
                                       f"RVOL = {fnum(x, 2)}"))
            lvl = ev.level if ev is not None else float("nan")
            touched = (low_i <= lvl + tol[i]) if long else (high_i >= lvl - tol[i])
            items.append(kit.check("Retroceso hasta el nivel roto", bool(ev and touched),
                                   f"{'mínimo' if long else 'máximo'} "
                                   f"{fnum(low_i if long else high_i, 2)} frente a "
                                   f"{fnum(lvl, 2)}"))
            items.append(kit.check("Cierre de nuevo a favor del nivel",
                                   bool(ev and (close > lvl if long else close < lvl)),
                                   f"cierre {fnum(close, 2)}"))
        else:
            flag = bool((brk_up if long else brk_dn)[i])
            prev = bool((brk_up if long else brk_dn)[i - 1]) if i > 0 else False
            items.append(kit.check(
                f"Cierre {'sobre el techo' if long else 'bajo el suelo'} del canal de "
                f"{period} velas", flag, f"cierre {fnum(close, 2)} frente a "
                f"{fnum(float(upper[i] if long else lower[i]), 2)}; evaluado para "
                f"{'largos' if long else 'cortos'}"))
            items.append(kit.check("Primera vela de la ruptura (no continuación)",
                                   flag and not prev))
            if min_exp > 0:
                x = float(expansion[i])
                items.append(kit.check(f"Expansión de rango ≥ {fnum(min_exp, 1)} ATR",
                                       bool(np.isfinite(x) and x >= min_exp),
                                       f"expansión = {fnum(x, 2)} ATR"))
            if rvol_min > 0:
                x = float(rv[i])
                items.append(kit.check(f"RVOL ≥ {fnum(rvol_min, 1)}",
                                       bool(np.isfinite(x) and x >= rvol_min),
                                       f"RVOL = {fnum(x, 2)}"))
        cooldown = p.get_int("cooldown_bars")
        if cooldown > 0:
            times = kit.times_of(df)
            ages = [i - int(np.searchsorted(times, s.bar_time)) for s in signals
                    if s.side == side]
            since = [a for a in ages if a > 0]  # la señal de la propia vela no cuenta
            items.append(kit.check(f"Sin señal del mismo lado en las últimas {cooldown} velas",
                                   not since or min(since) > cooldown))
        return items
