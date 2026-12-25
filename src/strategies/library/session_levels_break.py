"""T20 — Ruptura (o fallo de ruptura) de los niveles de la sesión previa: PDH, PDL y Asia.

Niveles (por sesión, conocidos desde su apertura): máximo / mínimo / cierre de la sesión
anterior completa (``structure.prev_session_levels``), apertura de la sesión actual
(``structure.session_levels``) y, opcional, máximo / mínimo de la sesión asiática (Tokio,
disponibles solo cuando esa ventana ya cerró). Una sesión que los datos empiezan a medias, o
cuya sesión previa no está completa, no se opera.

Reglas, evaluadas al cierre de la vela ``t``; una señal como máximo por nivel y sesión, y solo
si antes hubo un cierre del lado "interior" del nivel (un hueco de apertura no cuenta):

* ``modo="continuacion"``: primer cierre más allá del nivel por al menos ``buffer_atr`` ATR
  (por encima de PDH / máx. asiático para largos, por debajo de PDL / mín. asiático para
  cortos); entrada a mercado. Stop al otro lado del nivel con ``stop_pad_atr`` ATR de colchón.
* ``modo="fallo"``: una vela perfora el nivel al menos ``buffer_atr`` ATR y, dentro de
  ``fail_bars`` velas (misma vela incluida), un cierre vuelve al lado interior: entrada contra
  la ruptura fallida. Stop más allá del extremo de la perforación con colchón.

Objetivo a ``rr`` R o al siguiente nivel de la lista (PDH, PDL, PDC, apertura, Asia) que quede
a al menos 1 R en la dirección de la operación (si no hay, ``rr``). Cierre por tiempo al final
de la sesión.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from sessions import get_session, session_id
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
    Role,
    Segment,
    Side,
    Signal,
    StrategyContext,
    Tone,
)
from structure import prev_session_levels, session_levels

ATR_PERIOD = 14
MIN_STOP_ATR = 0.75
MAX_STOP_ATR = 3.5
ASIA_SESSION = "tokyo"
ASIA_MIN_COVERAGE = 0.9   # fracción mínima de la ventana asiática presente en los datos
ASIA_MAX_AGE_S = 24 * 3600
ANCHOR_MODES = ("auto", "utc_day", "london", "new_york")

FloatArr = NDArray[np.float64]
IntArr = NDArray[np.int64]
BoolArr = NDArray[np.bool_]


@dataclass(frozen=True)
class _Level:
    key: str          # pdh | pdl | ah | al
    label: str
    up: bool          # nivel "techo" (se rompe al alza) o "suelo"
    values: FloatArr


@dataclass(frozen=True)
class _Event:
    pos: int          # vela en la que se dispara (cierre)
    side: Side
    level: _Level
    extreme: float    # extremo de la perforación (solo modo fallo; si no, el propio nivel)
    pierce_pos: int   # vela de la primera perforación


def _asia_levels(df: pd.DataFrame, ctx: StrategyContext) -> tuple[FloatArr, FloatArr]:
    """Máximo / mínimo de la última ventana asiática COMPLETA, desde la vela posterior a ella."""
    n = len(df)
    hi_out = np.full(n, np.nan)
    lo_out = np.full(n, np.nan)
    sid = session_id(df.index, ASIA_SESSION).to_numpy(dtype=np.int64)
    inside = sid >= 0
    if not inside.any():
        return hi_out, lo_out
    spec = get_session(ASIA_SESSION)
    window_min = (spec.end_seconds - spec.start_seconds) / 60.0
    secs = kit.times_of(df)
    high = df["high"].to_numpy(dtype=np.float64)
    low = df["low"].to_numpy(dtype=np.float64)
    last_hi = last_lo = float("nan")
    last_end = -1
    pending: dict[int, list[int]] = {}
    for i in np.flatnonzero(inside).tolist():
        pending.setdefault(int(sid[i]), []).append(i)
    # a partir de la vela siguiente a la última de cada ventana, el nivel está disponible
    release: dict[int, tuple[float, float, int]] = {}
    for pos in pending.values():
        covered = len(pos) * ctx.tf_minutes / window_min
        nxt = pos[-1] + 1
        if covered >= ASIA_MIN_COVERAGE and nxt < n and not inside[nxt]:
            release[nxt] = (float(np.max(high[pos])), float(np.min(low[pos])),
                            int(secs[pos[-1]]) + ctx.tf_seconds)
    for i in range(n):
        if i in release:
            last_hi, last_lo, last_end = release[i]
        if last_end >= 0 and not inside[i] and secs[i] - last_end < ASIA_MAX_AGE_S:
            hi_out[i], lo_out[i] = last_hi, last_lo
    return hi_out, lo_out


@register
class SessionLevelsBreak(Strategy):
    id = "session_levels_break"
    name = "Ruptura de niveles de la sesión previa"
    summary = "Opera la ruptura o el fallo de PDH / PDL y del rango asiático, una vez por sesión."
    description = (
        "Los máximos, mínimos y cierres de la sesión anterior (PDH, PDL, PDC) y el rango asiático "
        "son niveles que muchos participantes vigilan. En modo 'continuación' se entra en el "
        "primer cierre más allá del nivel, con el stop al otro lado; en modo 'fallo' se entra "
        "contra una perforación que vuelve a cerrar dentro, con el stop tras el extremo de la "
        "perforación. Una señal como máximo por nivel y sesión, con cierre por tiempo al final "
        "de la sesión. NO usar con sesiones previas muy estrechas (el nivel cae dentro del ruido "
        "y el stop queda a pocos ticks), tras huecos de apertura grandes ni en días con noticias "
        "de alto impacto, donde las rupturas y los fallos se suceden sin criterio."
    )
    category = "breakout"
    recommended_tfs = ("5m", "15m", "30m", "1h")
    session_based = True
    min_bars = 60
    evidence = "folclore"
    evidence_note = (
        "PDH/PDL y el rango asiático son práctica habitual de traders discrecionales (ICT, "
        "price action); no hay evidencia publicada neta de costes en perpetuos de cripto o "
        "metales, y el 'fallo' es una variante de reversión sin respaldo cuantitativo."
    )
    param_specs = (
        kit.anchor_param(modes=ANCHOR_MODES,
                         description="Define la sesión previa. Automático: día UTC en cripto, "
                                     "Londres en metales, Nueva York en acciones."),
        ParamSpec(name="modo", label="Modo", kind="choice", default="continuacion",
                  choices=("continuacion", "fallo"),
                  choice_labels=("Continuación (a favor de la ruptura)",
                                 "Fallo (contra una ruptura fallida)"), group="Señal",
                  description="Continuación: primer cierre más allá del nivel. Fallo: la "
                              "perforación vuelve a cerrar dentro del nivel."),
        ParamSpec(name="use_asia", label="Incluir rango asiático", kind="bool", default=False,
                  group="Señal",
                  description="Añade el máximo y mínimo de la sesión de Tokio como niveles "
                              "(disponibles cuando esa ventana ya cerró)."),
        ParamSpec(name="buffer_atr", label="Margen sobre el nivel (ATR)", kind="float",
                  default=0.1, min=0.0, max=1.0, step=0.05, group="Señal",
                  description="Distancia mínima más allá del nivel: cierre (continuación) o "
                              "perforación (fallo)."),
        ParamSpec(name="fail_bars", label="Velas para el fallo", kind="int", default=3, min=0,
                  max=20, group="Señal",
                  description="Modo fallo: velas máximas desde la perforación hasta el cierre "
                              "de vuelta; 0 = la misma vela."),
        ParamSpec(name="stop_pad_atr", label="Colchón del stop (ATR)", kind="float",
                  default=0.5, min=0.0, max=2.0, step=0.05, group="Gestión",
                  description="Margen añadido al otro lado del nivel (o del extremo en fallo)."),
        ParamSpec(name="target_mode", label="Objetivo", kind="choice", default="rr",
                  choices=("rr", "next_level"),
                  choice_labels=("Múltiplo del riesgo (R)", "Siguiente nivel"), group="Gestión",
                  description="R:R fijo, o el siguiente nivel a 1 R o más (si no hay, R:R)."),
        ParamSpec(name="rr", label="R:R del objetivo", kind="float", default=2.0, min=0.5,
                  max=6.0, step=0.25, group="Gestión", description="Múltiplo del riesgo."),
        ParamSpec(name="max_cost_r", label="Coste máximo (R)", kind="float", default=0.35,
                  min=0.05, max=2.0, step=0.05, group="Gestión", advanced=True,
                  description="Por encima de este coste ida y vuelta en R el plan no es viable."),
    )

    def warmup_bars(self, params: Params) -> int:
        return 2 * ATR_PERIOD + 2

    # ------------------------------------------------------------------ compute
    def history_bars(self, params: Params, tf_minutes: int) -> int:
        # la sesión previa completa + la actual desde su apertura
        return kit.session_history(tf_minutes, 2, mode=params.get_str("anchor")) + max(
            self.min_bars, self.warmup_bars(params),
            kit.wilder_bars(ATR_PERIOD))

    def compute(self, df: pd.DataFrame, params: Params, ctx: StrategyContext) -> Analysis:
        p = params
        n = len(df)
        mode = kit.resolve_anchor_mode(p.get_str("anchor"), ctx)
        sess = kit.sessions(df.index, ctx, mode)
        prev = prev_session_levels(df["high"], df["low"], df["close"], sess.anchor,
                                   min_bars=kit.reference_min_bars(ctx.tf_minutes, mode))
        sl = session_levels(df["open"], df["high"], df["low"], sess.anchor)
        pdh = prev["prev_high"].to_numpy(dtype=np.float64)
        pdl = prev["prev_low"].to_numpy(dtype=np.float64)
        pdc = prev["prev_close"].to_numpy(dtype=np.float64)
        s_open = sl["session_open"].to_numpy(dtype=np.float64)
        # la sesión previa también debe haber empezado en su apertura teórica
        prev_ok = sess.prev_valid()
        secs = kit.times_of(df)
        in_sess = sess.valid & prev_ok & (secs + ctx.tf_seconds <= sess.end_time)
        ok_lv = in_sess & np.isfinite(pdh) & np.isfinite(pdl)
        use_asia = p.get_bool("use_asia")
        ah, al = _asia_levels(df, ctx) if use_asia else (np.full(n, np.nan), np.full(n, np.nan))
        gate_asia = np.where(in_sess, 1.0, np.nan)
        levels = [
            _Level("pdh", "PDH", True, np.where(ok_lv, pdh, np.nan)),
            _Level("pdl", "PDL", False, np.where(ok_lv, pdl, np.nan)),
        ]
        if use_asia:
            levels += [_Level("ah", "Máx. Asia", True, ah * gate_asia),
                       _Level("al", "Mín. Asia", False, al * gate_asia)]
        atr = kit.safe_atr(df, ATR_PERIOD)
        atr_v = atr.to_numpy(dtype=np.float64)
        events = self._events(df, p, sess, levels, atr_v)
        closed = kit.closed_mask(df)
        refs = {"pdh": np.where(ok_lv, pdh, np.nan), "pdl": np.where(ok_lv, pdl, np.nan),
                "pdc": np.where(ok_lv, pdc, np.nan), "open": np.where(ok_lv, s_open, np.nan),
                "ah": ah * gate_asia, "al": al * gate_asia}
        signals = self._signals(df, p, ctx, sess, [e for e in events if closed[e.pos]], refs,
                                atr_v)

        last = kit.last_closed_pos(df)
        assert last is not None
        notes: list[str] = []
        if not (sess.valid & prev_ok).any():
            notes.append("Los datos no contienen una sesión completa con su sesión previa "
                         f"completa ({kit.ANCHOR_NAMES.get(mode, mode)}): sin niveles que operar.")
        if use_asia and not np.isfinite(ah).any():
            notes.append("No hay una ventana asiática completa en los datos (Tokio, lunes a "
                         "viernes): sin niveles de Asia.")
        if p.get_str("modo") == "fallo" and p.get_int("fail_bars") == 0:
            notes.append("Con 0 velas de fallo la perforación debe cerrar de vuelta en la misma "
                         "vela.")
        return Analysis(
            overlays=self._overlays(df, ctx, sess, refs, events, signals, use_asia, in_sess),
            panes=(),
            panel=self._panel(df, ctx, p, sess, last, refs, atr_v, events, mode, in_sess),
            checklist=self._checklist(df, p, sess, last, refs, atr_v, events, in_sess, levels),
            signals=signals, notes=notes,
        )

    # ------------------------------------------------------------------ pieces
    def _events(
        self, df: pd.DataFrame, p: Params, sess: kit.SessionFrame, levels: Sequence[_Level],
        atr: FloatArr,
    ) -> list[_Event]:
        """Máquina de estados por nivel y sesión (causal): como mucho un evento por nivel."""
        n = len(df)
        close = df["close"].to_numpy(dtype=np.float64)
        high = df["high"].to_numpy(dtype=np.float64)
        low = df["low"].to_numpy(dtype=np.float64)
        buf, window = p.get_float("buffer_atr"), p.get_int("fail_bars")
        fallo = p.get_str("modo") == "fallo"
        out: list[_Event] = []
        for lv in levels:
            armed = done = False
            pierce = -1
            extreme = float("nan")
            g_prev = -1
            for t in range(n):
                g = int(sess.gid[t])
                if g != g_prev:
                    armed = done = False
                    pierce, extreme, g_prev = -1, float("nan"), g
                lvl, a = float(lv.values[t]), float(atr[t])
                if done or not (math.isfinite(lvl) and math.isfinite(a) and a > 0):
                    continue
                c = float(close[t])
                inside = c <= lvl if lv.up else c >= lvl
                if inside and pierce < 0:
                    armed = True
                if not armed:
                    continue
                if not fallo:
                    beyond = (c - lvl if lv.up else lvl - c)
                    if not inside and beyond >= buf * a:
                        out.append(_Event(t, "long" if lv.up else "short", lv, lvl, t))
                        done = True
                    continue
                ext_t = float(high[t] if lv.up else low[t])
                depth = (ext_t - lvl) if lv.up else (lvl - ext_t)
                if pierce < 0 and depth >= buf * a and depth > 0:
                    pierce, extreme = t, ext_t
                elif pierce >= 0:
                    extreme = max(extreme, ext_t) if lv.up else min(extreme, ext_t)
                if pierce >= 0:
                    if inside:
                        out.append(_Event(t, "short" if lv.up else "long", lv, extreme, pierce))
                        done = True
                    elif t - pierce >= window:
                        done = True  # la ruptura se sostuvo: no hay fallo
        out.sort(key=lambda e: (e.pos, e.side))
        return out

    def _signals(
        self, df: pd.DataFrame, p: Params, ctx: StrategyContext, sess: kit.SessionFrame,
        events: Sequence[_Event], refs: dict[str, FloatArr], atr: FloatArr,
    ) -> list[Signal]:
        secs = kit.times_of(df)
        close = df["close"].to_numpy(dtype=np.float64)
        rules = StopRules(min_atr=MIN_STOP_ATR, max_atr=MAX_STOP_ATR,
                          max_cost_r=p.get_float("max_cost_r"))
        pad, rr = p.get_float("stop_pad_atr"), p.get_float("rr")
        next_level = p.get_str("target_mode") == "next_level"
        fallo = p.get_str("modo") == "fallo"
        out: list[Signal] = []
        taken: set[tuple[int, Side]] = set()
        for ev in events:
            if (ev.pos, ev.side) in taken:
                continue
            t, a = ev.pos, float(atr[ev.pos])
            long = ev.side == "long"
            sgn = 1.0 if long else -1.0
            entry = float(close[t])
            stop = ev.extreme - sgn * pad * a
            risk = max(abs(entry - stop), MIN_STOP_ATR * a)
            target: float | None = None
            rr_arg: float | None = rr
            if next_level:
                cands = sorted(
                    (float(v[t]) for k, v in refs.items()
                     if k != ev.level.key and np.isfinite(v[t])
                     and (float(v[t]) - entry) * sgn >= risk),
                    key=lambda x: abs(x - entry))
                if cands:
                    target, rr_arg = cands[0], None
            end = int(sess.end_time[t])
            signal_time = int(secs[t]) + ctx.tf_seconds
            left = max(1, math.ceil((end - signal_time) / ctx.tf_seconds))
            word = ev.level.label
            if fallo:
                reason = (f"Fallo de ruptura del {word} ({fnum(ev.level.values[t], 2)}): "
                          f"perforó hasta {fnum(ev.extreme, 2)} y volvió a cerrar dentro")
            else:
                reason = (f"Cierre {'por encima' if long else 'por debajo'} del {word} "
                          f"({fnum(ev.level.values[t], 2)}) tras estar dentro del rango")
            res = make_signal(
                df, t, ctx, side=ev.side, stop=stop, target=target, rr=rr_arg, atr=a,
                rules=rules, max_hold_bars=left, deadline=end, reason=reason,
                tags=("session_levels", "fallo" if fallo else "continuacion", ev.level.key),
                trigger="fallo" if fallo else "continuación",
                invalidation="Se invalida si el precio cierra de nuevo del otro lado del nivel, "
                             "toca el stop o acaba la sesión.",
            )
            if isinstance(res, Signal):
                out.append(res)
                taken.add((ev.pos, ev.side))
        return out

    def _overlays(
        self, df: pd.DataFrame, ctx: StrategyContext, sess: kit.SessionFrame,
        refs: dict[str, FloatArr], events: Sequence[_Event], signals: Sequence[Signal],
        use_asia: bool, in_sess: BoolArr,
    ) -> list[Overlay]:
        secs = kit.times_of(df)
        names = {"pdh": "PDH", "pdl": "PDL", "pdc": "PDC", "open": "Apertura",
                 "ah": "Máx. Asia", "al": "Mín. Asia"}
        segs: dict[str, list[Segment]] = {k: [] for k in names}
        # tramos contiguos de velas dentro de sesión, uno por sesión
        for _, chunk in sess.chunks(in_sess):
            t1 = sess.span_end(int(chunk[-1]), secs, ctx.tf_seconds)
            for k, arr in refs.items():
                seg = self._level_segment(secs, arr, chunk, t1, names[k])
                if seg is not None:
                    segs[k].append(seg)
        marks: list[Marker] = []
        for e in events:
            role: Role = "bull" if e.side == "long" else "bear"
            marks.append(Marker(time=int(secs[e.pos]), position="below" if e.side == "long"
                                else "above", shape="circle", text=e.level.label, role=role))
        specs: list[tuple[str, str, Role, Literal["solid", "dashed", "dotted"], bool]] = [
            ("pdh", "Máximo de la sesión previa (PDH)", "bear", "solid", True),
            ("pdl", "Mínimo de la sesión previa (PDL)", "bull", "solid", True),
            ("pdc", "Cierre de la sesión previa (PDC)", "muted", "dotted", True),
            ("open", "Apertura de la sesión", "secondary", "dashed", True),
            ("ah", "Máximo asiático", "warn", "dashed", use_asia),
            ("al", "Mínimo asiático", "warn", "dashed", use_asia),
        ]
        overlays: list[Overlay] = [kit.segments(f"lvl_{k}", title, segs[k], role=role, style=style, visible=vis)
                    for k, title, role, style, vis in specs]
        mid = (refs["pdh"] + refs["pdl"]) / 2.0
        overlays.append(kit.line("prev_mid", "Punto medio del rango previo", mid, role="muted",
                                 style="dotted", visible=False))
        overlays.append(kit.markers("level_events", "Rupturas / fallos de nivel", marks,
                                    role="neutral"))
        overlays.append(kit.signal_markers(signals))
        return overlays

    @staticmethod
    def _level_segment(
        secs: IntArr, arr: FloatArr, chunk: IntArr, t1: int | None, label: str,
    ) -> Segment | None:
        vals = arr[chunk]
        ok = np.flatnonzero(np.isfinite(vals))
        if ok.size == 0:
            return None
        k = int(ok[0])
        return Segment(t0=int(secs[int(chunk[k])]), t1=t1, price=float(vals[k]), label=label)

    def _panel(
        self, df: pd.DataFrame, ctx: StrategyContext, p: Params, sess: kit.SessionFrame, i: int,
        refs: dict[str, FloatArr], atr: FloatArr, events: Sequence[_Event], mode: str,
        in_sess: BoolArr,
    ) -> list[PanelItem]:
        close = float(df["close"].iat[i])
        a = float(atr[i])
        pdh, pdl, pdc = float(refs["pdh"][i]), float(refs["pdl"][i]), float(refs["pdc"][i])
        opn = float(refs["open"][i])
        have = math.isfinite(pdh) and math.isfinite(pdl)
        rng_atr = kit.div(pdh - pdl, a)
        state_tone: Tone = "neutral"
        if not have:
            state, reading = "sin niveles", "sesión no válida o sin sesión previa completa"
        elif close > pdh:
            state, reading, state_tone = ("sobre el PDH", f"{fnum((close - pdh) / a, 1)} ATR "
                                          "por encima del máximo previo", "bull")
        elif close < pdl:
            state, reading, state_tone = ("bajo el PDL", f"{fnum((pdl - close) / a, 1)} ATR "
                                          "por debajo del mínimo previo", "bear")
        else:
            state, reading = "dentro del rango previo", "sin ruptura de los niveles previos"
        sess_events = [e for e in events if e.pos <= i and sess.gid[e.pos] == sess.gid[i]]
        if sess_events:
            e = sess_events[-1]
            ev_text = (f"{'fallo' if p.get_str('modo') == 'fallo' else 'ruptura'} del "
                       f"{e.level.label} hace {i - e.pos} velas")
            ev_tone: Tone = "bull" if e.side == "long" else "bear"
        else:
            ev_text, ev_tone = "ninguno en esta sesión", "neutral"
        gap = kit.div(opn - pdc, a)
        end_ts = int(sess.end_time[i]) if sess.gid[i] > 0 else None
        ah, al = float(refs["ah"][i]), float(refs["al"][i])
        items = [
            kit.item("Niveles previos", "PDH", pdh if have else None, "price",
                     f"{fnum(kit.div(pdh - close, a), 1)} ATR sobre el cierre" if have
                     else "sin sesión previa completa"),
            kit.item("Niveles previos", "PDL", pdl if have else None, "price",
                     f"{fnum(kit.div(close - pdl, a), 1)} ATR bajo el cierre" if have
                     else "sin sesión previa completa"),
            kit.item("Niveles previos", "PDC", pdc if math.isfinite(pdc) else None, "price",
                     "cierre de la sesión previa"),
            kit.item("Niveles previos", "Rango previo", rng_atr, "atr",
                     ("sesión previa estrecha: el stop queda cerca y pesan las comisiones"
                      if rng_atr < 3 else "recorrido previo suficiente")
                     if math.isfinite(rng_atr) else "pendiente",
                     "warn" if math.isfinite(rng_atr) and rng_atr < 3 else "neutral"),
            kit.item("Estado", "Posición del cierre", state, "text", reading, state_tone),
            kit.item("Estado", "Último evento", ev_text, "text",
                     "una señal como máximo por nivel y sesión", ev_tone),
            kit.item("Sesión", "Hueco de apertura", gap, "atr",
                     ("apertura por encima del cierre previo" if gap > 0.5 else
                      "apertura por debajo del cierre previo" if gap < -0.5 else
                      "apertura sin hueco") if math.isfinite(gap) else "sin apertura válida"),
            kit.item("Sesión", "Fin de sesión", end_ts, "time",
                     "las operaciones se cierran por tiempo en ese instante"
                     if end_ts is not None else "sin sesión válida"),
            kit.item("Sesión", "Ancla", kit.ANCHOR_NAMES.get(mode, mode), "text",
                     f"activo de clase {ctx.asset_class}"),
            kit.item("Volatilidad", f"ATR({ATR_PERIOD})", a, "price",
                     f"{fpct(kit.div(a, close) * 100, 3)} del precio por vela"),
        ]
        if p.get_bool("use_asia"):
            items.insert(4, kit.item(
                "Niveles previos", "Rango asiático",
                f"{fnum(al, 2)} - {fnum(ah, 2)}" if math.isfinite(ah) else None, "text",
                "máximo y mínimo de la última ventana de Tokio" if math.isfinite(ah)
                else "ventana asiática aún no completa"))
        return items

    def _checklist(
        self, df: pd.DataFrame, p: Params, sess: kit.SessionFrame, i: int, refs: dict[str, FloatArr],
        atr: FloatArr, events: Sequence[_Event], in_sess: BoolArr, levels: Sequence[_Level],
    ) -> list[CheckItem]:
        close = float(df["close"].iat[i])
        a = float(atr[i])
        fallo = p.get_str("modo") == "fallo"
        pdh, pdl = float(refs["pdh"][i]), float(refs["pdl"][i])
        have = math.isfinite(pdh) and math.isfinite(pdl)
        near_top = have and close >= (pdh + pdl) / 2
        # continuación: se rompe el nivel más cercano en el sentido del precio; fallo: el opuesto
        up = near_top != fallo
        lv = next((x for x in levels if x.key == ("pdh" if up else "pdl")), levels[0])
        level = float(lv.values[i])
        buf = p.get_float("buffer_atr")
        window = p.get_int("fail_bars")
        g = sess.gid[i]
        same = [e for e in events if e.pos <= i and sess.gid[e.pos] == g and e.level.key == lv.key]
        items = [
            kit.check("Sesión válida y niveles previos disponibles", bool(in_sess[i] and have),
                      "sesión y sesión previa completas" if have
                      else "faltan datos de la sesión actual o de la previa"),
        ]
        if not fallo:
            beyond = (close - level) if up else (level - close)
            items.append(kit.check(
                f"Cierre {'sobre' if up else 'bajo'} el {lv.label} (+{fnum(buf, 2)} ATR)",
                bool(math.isfinite(beyond) and a > 0 and beyond >= buf * a),
                f"{fnum(kit.div(beyond, a), 2)} ATR más allá del nivel"
                if math.isfinite(beyond) else "sin nivel"))
        else:
            start = max(0, i - window)
            ext = (float(np.max(df["high"].to_numpy()[start:i + 1])) - level) if up \
                else (level - float(np.min(df["low"].to_numpy()[start:i + 1])))
            pierced = bool(math.isfinite(ext) and a > 0 and ext >= buf * a and ext > 0)
            items.append(kit.check(
                f"Perforación del {lv.label} ≥ {fnum(buf, 2)} ATR en las últimas "
                f"{window + 1} velas", pierced,
                f"{fnum(kit.div(ext, a), 2)} ATR más allá del nivel"
                if math.isfinite(ext) else "sin nivel"))
            items.append(kit.check("Cierre de vuelta dentro del rango",
                                   bool(math.isfinite(level)
                                        and (close <= level if up else close >= level)),
                                   f"cierre {fnum(close, 2)} frente a {fnum(level, 2)}"))
        items.append(kit.check(f"Primera vez que se opera el {lv.label} en la sesión",
                               not [e for e in same if e.pos < i],
                               "ya hubo un evento en este nivel" if [e for e in same if e.pos < i]
                               else "nivel aún sin operar"))
        return items
