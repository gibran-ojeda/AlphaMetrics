"""T06 — Ruptura del rango de apertura (ORB) por sesión, con filtro de volumen relativo.

Reglas (largo; el corto es el espejo), evaluadas al cierre de la vela ``t``:

1. Sesión: día UTC en cripto, Londres en metales y Nueva York en acciones (``anchor``
   las fuerza). El rango de apertura (OR) es el máximo / mínimo de los primeros
   ``or_minutes`` minutos de la sesión (``structure.initial_balance`` con las velas del TF
   que caben en esos minutos; se publica en la vela que lo completa). Una sesión que los
   datos empiezan a medias, o que se reinicia tras un hueco, no se opera.
2. Filtro de volumen relativo (la ventaja publicada del ORB): volumen del OR dividido por la
   media del OR de las 14 sesiones previas (mínimo 2) ``>= rvol_min`` (0 desactiva), y
   amplitud del OR ``<= max_or_atr`` ATR.
3. Gatillo ``entry_mode="close"``: primera vela de la sesión que cierra por encima de
   ``OR high`` (por debajo de ``OR low`` en cortos); entrada a mercado. ``"stop"``: al cerrar
   el OR se deja una orden stop en el extremo del lado que marcó la vela de apertura
   (cierre del OR frente a su apertura), como en el paper original.
4. Una señal como máximo por lado y sesión; ``bias_or`` exige además la dirección del OR.

Stop en el lado opuesto del OR (o en su punto medio), recortado a ``stop_cap_atr`` ATR si el
rango es muy ancho. Objetivo a ``rr`` R o a ``rr`` veces la amplitud del OR más allá del
nivel roto; T2 = extensión de 2x el rango. Cierre por tiempo al final de la sesión.
"""
from __future__ import annotations

import math
from collections.abc import Sequence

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
    Segment,
    Side,
    Signal,
    StrategyContext,
    Tone,
    Zone,
)
from structure import initial_balance

ATR_PERIOD = 14
RVOL_SESSIONS = 14  # sesiones previas del OR que forman la base del RVOL (como el paper)
RVOL_MIN_SESSIONS = 2
MIN_STOP_ATR = 0.75  # un stop estructural más estrecho se amplía hasta aquí
STOP_ORDER_MINUTES = 60  # validez de la orden stop tras cerrar el OR
EXT_MULTS = (1.0, 2.0)

FloatArr = NDArray[np.float64]
IntArr = NDArray[np.int64]
BoolArr = NDArray[np.bool_]

ANCHOR_MODES = ("auto", "utc_day", "london", "new_york")


@register
class OpeningRangeBreakout(Strategy):
    id = "opening_range_breakout"
    name = "Ruptura del rango de apertura (ORB)"
    summary = "Opera la ruptura del rango de los primeros minutos de la sesión, con filtro de RVOL."
    description = (
        "Los primeros minutos de una sesión revelan el desequilibrio entre oferta y demanda; "
        "se opera la ruptura del máximo o mínimo de ese rango de apertura, una vez por lado y "
        "sesión, con el stop en el lado opuesto y cierre por tiempo al final de la sesión. "
        "La ventaja publicada del ORB no está en la ruptura sino en el filtro de volumen "
        "relativo: el volumen del rango de apertura debe superar al habitual de las sesiones "
        "previas (RVOL). En cripto no existe una apertura natural: se ancla al día UTC, y en "
        "metales a Londres. NO usar con un rango de apertura muy ancho (el stop se aleja y las "
        "comisiones pesan poco pero el recorrido que queda es corto), con RVOL bajo, en "
        "sesiones sin volumen fiable ni con el rango de apertura recién formado en datos "
        "incompletos."
    )
    category = "breakout"
    recommended_tfs = ("1m", "3m", "5m", "15m")
    session_based = True
    min_bars = 60
    evidence = "mixta"
    evidence_note = (
        "El ORB de Zarattini, Barbon y Aziz (2024) rinde en acciones solo con el filtro de "
        "volumen relativo (sin filtro: 3.2 %/año frente a 14.2 % del S&P 500); no hay "
        "evidencia publicada en perpetuos de cripto o metales."
    )
    param_specs = (
        kit.anchor_param(modes=ANCHOR_MODES,
                         description="Apertura de la sesión. Automático: día UTC en cripto, "
                                     "Londres en metales, Nueva York en acciones."),
        ParamSpec(name="or_minutes", label="Rango de apertura (min)", kind="int", default=30,
                  min=5, max=120, step=5, group="Sesión",
                  description="Minutos iniciales que forman el rango (se redondea a velas "
                              "enteras del TF, mínimo una)."),
        ParamSpec(name="entry_mode", label="Entrada", kind="choice", default="close",
                  choices=("close", "stop"),
                  choice_labels=("Cierre fuera del rango (mercado)",
                                 "Orden stop en el nivel"), group="Señal",
                  description="Cierre: entra a mercado en la primera vela que cierra fuera. "
                              "Stop: deja la orden en el extremo del lado de la vela de "
                              "apertura al cerrar el rango."),
        ParamSpec(name="bias_or", label="Solo a favor del sesgo del OR", kind="bool",
                  default=False, group="Señal",
                  description="Largos solo si el OR cerró por encima de su apertura (cortos al "
                              "revés). Con entrada stop siempre se aplica."),
        ParamSpec(name="rvol_min", label="RVOL mínimo de la apertura", kind="float",
                  default=1.0, min=0.0, max=5.0, step=0.1, group="Filtros",
                  description="Volumen del OR / media de las 14 sesiones previas; 0 desactiva "
                              "el filtro (necesita al menos 2 sesiones previas)."),
        ParamSpec(name="max_or_atr", label="Amplitud máxima del OR (ATR)", kind="float",
                  default=0.0, min=0.0, max=30.0, step=0.5, group="Filtros", advanced=True,
                  description="No opera si el rango de apertura mide más de estos ATR del TF; "
                              "0 desactiva."),
        ParamSpec(name="stop_mode", label="Stop", kind="choice", default="opposite",
                  choices=("opposite", "mid"),
                  choice_labels=("Lado opuesto del rango", "Punto medio del rango"),
                  group="Gestión", description="Dónde queda el stop estructural."),
        ParamSpec(name="stop_cap_atr", label="Tope del stop (ATR)", kind="float", default=3.0,
                  min=0.5, max=10.0, step=0.5, group="Gestión",
                  description="Si el stop estructural queda más lejos, se recorta a esta "
                              "distancia (menos riesgo por operación)."),
        ParamSpec(name="target_mode", label="Objetivo", kind="choice", default="rr",
                  choices=("rr", "range"),
                  choice_labels=("Múltiplo del riesgo (R)", "Múltiplo del rango"),
                  group="Gestión",
                  description="R:R fijo, o proyección del rango de apertura desde el nivel "
                              "roto."),
        ParamSpec(name="rr", label="Múltiplo del objetivo", kind="float", default=2.0, min=0.5,
                  max=6.0, step=0.25, group="Gestión",
                  description="R (modo R) o veces la amplitud del OR más allá del nivel roto "
                              "(modo rango)."),
        ParamSpec(name="max_cost_r", label="Coste máximo (R)", kind="float", default=0.35,
                  min=0.05, max=2.0, step=0.05, group="Gestión", advanced=True,
                  description="Por encima de este coste ida y vuelta en R el plan no es viable."),
    )

    def warmup_bars(self, params: Params) -> int:
        return max(ATR_PERIOD + 1, 2 * ATR_PERIOD) + 1

    # ------------------------------------------------------------------ compute
    def history_bars(self, params: Params, tf_minutes: int) -> int:
        # la sesión visible completa + las sesiones previas del RVOL
        return kit.session_history(tf_minutes, RVOL_SESSIONS + 1, mode=params.get_str("anchor")) + max(
            self.min_bars, self.warmup_bars(params),
            kit.wilder_bars(ATR_PERIOD))

    def compute(self, df: pd.DataFrame, params: Params, ctx: StrategyContext) -> Analysis:
        p = params
        mode = kit.resolve_anchor_mode(p.get_str("anchor"), ctx)
        sess = kit.sessions(df.index, ctx, mode)
        nb = max(1, round(p.get_int("or_minutes") / ctx.tf_minutes))
        anchor = pd.Series(np.zeros(len(df), dtype=bool), index=df.index)
        anchor.iloc[sess.starts] = True
        ib = initial_balance(df["high"], df["low"], anchor, nb)
        or_hi = ib["ib_high"].to_numpy(dtype=np.float64)
        or_lo = ib["ib_low"].to_numpy(dtype=np.float64)
        complete = ib["ib_complete"].to_numpy(dtype=bool) & sess.valid
        rng = or_hi - or_lo
        atr = kit.safe_atr(df, ATR_PERIOD)
        atr_v = atr.to_numpy(dtype=np.float64)
        secs = kit.times_of(df)
        close = df["close"].to_numpy(dtype=np.float64)

        rvol = self._rvol(df, sess, nb)
        or_dir = self._or_direction(df, sess, nb)
        in_sess = sess.valid & (secs + ctx.tf_seconds <= sess.end_time)
        entry_mode = p.get_str("entry_mode")
        bias = p.get_bool("bias_or") or entry_mode == "stop"
        rvol_min, max_or = p.get_float("rvol_min"), p.get_float("max_or_atr")
        with np.errstate(invalid="ignore", divide="ignore"):
            rvol_ok = (rvol >= rvol_min) if rvol_min > 0 else np.ones(len(df), dtype=bool)
            range_ok = (rng <= max_or * atr_v) if max_or > 0 else np.ones(len(df), dtype=bool)
            base_ok = complete & in_sess & (rng > 0) & rvol_ok & range_ok
            post = sess.offset >= nb
            up = post & (close > or_hi)
            dn = post & (close < or_lo)
        closed = kit.closed_mask(df)

        gate = base_ok & closed
        if entry_mode == "close":
            free = np.ones(len(df), dtype=bool)
            cand: dict[Side, BoolArr] = {
                "long": gate & up & ((or_dir > 0) if bias else free),
                "short": gate & dn & ((or_dir < 0) if bias else free),
            }
        else:
            place = gate & (sess.offset == nb - 1)
            cand = {"long": place & (or_dir > 0), "short": place & (or_dir < 0)}
        trig: dict[Side, BoolArr] = {s: sess.first_per_session(m) for s, m in cand.items()}
        signals = self._signals(df, p, ctx, sess, trig, or_hi, or_lo, atr_v, rvol, nb)

        last = kit.last_closed_pos(df)
        assert last is not None
        notes: list[str] = []
        vol = df["volume"].to_numpy(dtype=np.float64)
        if not np.nansum(vol) > 0:
            notes.append("Sin volumen en los datos: el filtro RVOL no puede calcularse"
                         + (" y bloquea las señales (ponlo a 0 para ignorarlo)."
                            if rvol_min > 0 else "."))
        elif rvol_min > 0 and not np.isfinite(rvol).any():
            notes.append("Aún no hay 2 sesiones previas con rango de apertura completo para "
                         "calcular el RVOL: sin señales hasta tenerlas (o pon el umbral a 0).")
        if p.get_int("or_minutes") < ctx.tf_minutes:
            notes.append(f"El rango de apertura se redondea a una vela de {ctx.tf} "
                         f"({ctx.tf_minutes} min).")
        if not sess.valid.any():
            notes.append("Los datos no contienen ninguna apertura de sesión completa "
                         f"({kit.ANCHOR_NAMES.get(mode, mode)}): sin rango de apertura.")
        if entry_mode == "stop" and not p.get_bool("bias_or"):
            notes.append("Con entrada stop solo se opera el lado que marcó la vela de apertura.")
        return Analysis(
            overlays=self._overlays(df, ctx, p, sess, nb, or_hi, or_lo, rvol, up, dn, complete,
                                    in_sess, signals),
            panes=(PaneSpec(id="rvol", title="RVOL del rango de apertura", ref_lines=(
                RefLine(value=1.0, role="muted"),
                *((RefLine(value=rvol_min, label="mínimo", role="warn"),)
                  if rvol_min > 0 and rvol_min != 1.0 else ()))),),
            panel=self._panel(df, ctx, p, sess, last, nb, or_hi, or_lo, atr_v, rvol, or_dir,
                              mode, complete, in_sess),
            checklist=self._checklist(df, ctx, p, sess, last, nb, or_hi, or_lo, atr_v, rvol,
                                      or_dir, complete, in_sess, trig, bias),
            signals=signals, notes=notes,
        )

    # ------------------------------------------------------------------ pieces
    def _rvol(self, df: pd.DataFrame, sess: kit.SessionFrame, nb: int) -> FloatArr:
        """RVOL del OR por sesión (volumen del OR / media de las sesiones previas), por vela.

        Solo existe desde la vela que completa el OR. La base usa únicamente sesiones previas
        válidas con OR completo, así que es causal.
        """
        n = len(df)
        vol = np.nan_to_num(df["volume"].to_numpy(dtype=np.float64), nan=0.0)
        in_or = (sess.gid > 0) & (sess.offset < nb)
        run = pd.Series(np.where(in_or, vol, 0.0)).groupby(sess.gid).cumsum().to_numpy()
        last_or = (sess.gid > 0) & (sess.offset == nb - 1) & sess.valid
        n_sess = int(sess.gid.max()) if n else 0
        or_vol = np.full(n_sess + 1, np.nan)
        or_vol[sess.gid[last_or]] = run[last_or]
        ratio = np.full(n_sess + 1, np.nan)
        for g in range(1, n_sess + 1):
            prev = or_vol[max(1, g - RVOL_SESSIONS):g]
            prev = prev[np.isfinite(prev) & (prev > 0)]
            if prev.size >= RVOL_MIN_SESSIONS and np.isfinite(or_vol[g]):
                ratio[g] = or_vol[g] / float(prev.mean())
        out = np.where(sess.gid > 0, ratio[sess.gid], np.nan)
        done = (sess.offset >= nb - 1) & sess.valid
        return np.asarray(np.where(done, out, np.nan), dtype=np.float64)

    def _or_direction(self, df: pd.DataFrame, sess: kit.SessionFrame, nb: int) -> IntArr:
        """+1 / -1 / 0: cierre del OR frente a su apertura (conocido al cerrar el OR)."""
        first_open = pd.Series(df["open"].to_numpy(dtype=np.float64)).groupby(
            sess.gid).transform("first").to_numpy()
        last_close = pd.Series(np.where(sess.offset == nb - 1, df["close"].to_numpy(), np.nan)
                               ).groupby(sess.gid).ffill().to_numpy()
        done = (sess.offset >= nb - 1) & sess.valid
        with np.errstate(invalid="ignore"):
            sign = np.sign(last_close - first_open)
        return np.where(done & np.isfinite(sign), sign, 0).astype(np.int64)

    def _signals(
        self, df: pd.DataFrame, p: Params, ctx: StrategyContext, sess: kit.SessionFrame,
        trig: dict[Side, BoolArr], or_hi: FloatArr, or_lo: FloatArr, atr: FloatArr,
        rvol: FloatArr, nb: int,
    ) -> list[Signal]:
        secs = kit.times_of(df)
        close = df["close"].to_numpy(dtype=np.float64)
        cap = p.get_float("stop_cap_atr")
        rules = StopRules(min_atr=MIN_STOP_ATR, max_atr=cap + 1.0,
                          max_cost_r=p.get_float("max_cost_r"))
        stop_mode, target_mode = p.get_str("stop_mode"), p.get_str("target_mode")
        k, stop_entry = p.get_float("rr"), p.get_str("entry_mode") == "stop"
        order_bars = max(1, math.ceil(STOP_ORDER_MINUTES / ctx.tf_minutes))
        out: list[Signal] = []
        for side in ("long", "short"):
            for pos in np.flatnonzero(trig[side]).tolist():
                hi, lo, a = float(or_hi[pos]), float(or_lo[pos]), float(atr[pos])
                width = hi - lo
                mid = (hi + lo) / 2.0
                long = side == "long"
                sgn = 1.0 if long else -1.0
                level = hi if long else lo
                entry = level if stop_entry else float(close[pos])
                stop = (lo if long else hi) if stop_mode == "opposite" else mid
                if math.isfinite(a) and a > 0 and abs(entry - stop) > cap * a:
                    stop = entry - sgn * cap * a
                ext2 = level + sgn * 2.0 * width
                target: float | None
                rr: float | None
                if target_mode == "range":
                    t1_guess = level + sgn * k * width
                    target, rr = t1_guess, None
                else:
                    target, rr = None, k
                    t1_guess = entry + sgn * k * max(abs(entry - stop), MIN_STOP_ATR * a
                                                     if math.isfinite(a) else 0.0)
                t2 = ext2 if (ext2 - t1_guess) * sgn > ctx.tick_size else None
                end = int(sess.end_time[pos])
                signal_time = int(secs[pos]) + ctx.tf_seconds
                left = max(1, math.ceil((end - signal_time) / ctx.tf_seconds))
                word = "al alza" if long else "a la baja"
                res = make_signal(
                    df, pos, ctx, side=side, stop=stop, target=target, rr=rr, target2=t2,
                    entry=entry if stop_entry else None,
                    entry_type="stop" if stop_entry else "market", atr=a, rules=rules,
                    expiry_bars=min(order_bars, left) if stop_entry else 1,
                    max_hold_bars=left, deadline=end,
                    reason=(f"Orden stop en el extremo del rango de apertura ({p.get_int('or_minutes')} "
                            f"min) {word}, a favor de la vela de apertura"
                            if stop_entry else
                            f"Cierre fuera del rango de apertura ({p.get_int('or_minutes')} min) "
                            f"{word}"
                            + (f" con RVOL {fnum(float(rvol[pos]), 1)}"
                               if np.isfinite(rvol[pos]) else "")),
                    tags=("breakout", "opening_range", "session"),
                    invalidation="Se invalida si el precio vuelve a cerrar dentro del rango de "
                                 "apertura, toca el stop antes de ejecutar o acaba la sesión.",
                )
                if isinstance(res, Signal):
                    out.append(res)
        return out

    def _overlays(
        self, df: pd.DataFrame, ctx: StrategyContext, p: Params, sess: kit.SessionFrame, nb: int,
        or_hi: FloatArr, or_lo: FloatArr, rvol: FloatArr, up: BoolArr, dn: BoolArr,
        complete: BoolArr, in_sess: BoolArr, signals: Sequence[Signal],
    ) -> list[Overlay]:
        n = len(df)
        secs = kit.times_of(df)
        zones: list[Zone] = []
        hi_seg: list[Segment] = []
        lo_seg: list[Segment] = []
        mid_seg: list[Segment] = []
        ext_seg: list[Segment] = []
        minutes = p.get_int("or_minutes")
        for g, start in enumerate(sess.starts.tolist(), start=1):
            if not sess.valid[start]:
                continue
            stop_pos = int(sess.starts[g]) - 1 if g < len(sess.starts) else n - 1
            done = start + nb - 1
            if done > stop_pos or not complete[done]:
                continue
            ins = np.flatnonzero(in_sess[start:stop_pos + 1])
            if ins.size == 0:
                continue
            last_in = start + int(ins[-1])
            running = g == len(sess.starts) and last_in == n - 1 \
                and secs[n - 1] + ctx.tf_seconds < sess.end_time[start]
            t1 = None if running else int(secs[last_in])
            hi, lo = float(or_hi[done]), float(or_lo[done])
            mid, width = (hi + lo) / 2.0, hi - lo
            t_done = int(secs[done])
            zones.append(Zone(t0=int(secs[start]), t1=t1, top=hi, bottom=lo,
                              label=f"OR {minutes} min"))
            hi_seg.append(Segment(t0=t_done, t1=t1, price=hi, label="OR alto"))
            lo_seg.append(Segment(t0=t_done, t1=t1, price=lo, label="OR bajo"))
            mid_seg.append(Segment(t0=t_done, t1=t1, price=mid, label="OR medio"))
            for m in EXT_MULTS:
                ext_seg.append(Segment(t0=t_done, t1=t1, price=hi + m * width,
                                       label=f"+{fnum(m, 0)}×", role="bull"))
                ext_seg.append(Segment(t0=t_done, t1=t1, price=lo - m * width,
                                       label=f"-{fnum(m, 0)}×", role="bear"))
        breaks: list[Marker] = []
        valid_up = sess.first_per_session(up & complete & in_sess)
        valid_dn = sess.first_per_session(dn & complete & in_sess)
        breaks += [Marker(time=int(secs[i]), position="above", shape="circle", role="bull")
                   for i in np.flatnonzero(valid_up).tolist()]
        breaks += [Marker(time=int(secs[i]), position="below", shape="circle", role="bear")
                   for i in np.flatnonzero(valid_dn).tolist()]
        rv = pd.Series(rvol, index=df.index)
        return [
            kit.zones("or_zone", f"Rango de apertura ({minutes} min)", zones, role="muted"),
            kit.segments("or_high", "OR alto", hi_seg, role="primary", style="solid"),
            kit.segments("or_low", "OR bajo", lo_seg, role="primary", style="solid"),
            kit.segments("or_mid", "OR medio", mid_seg, role="muted", style="dotted"),
            kit.segments("or_ext", "Extensiones 1× / 2× del rango", ext_seg, role="secondary",
                         style="dotted", visible=False),
            kit.markers("or_breaks", "Primera ruptura del OR por lado", breaks, role="neutral",
                        visible=False),
            kit.signal_markers(signals),
            kit.line("rvol_or", "RVOL del OR (sesión)", rv, pane="rvol", role="secondary",
                     width=2, decimals=2),
        ]

    def _panel(
        self, df: pd.DataFrame, ctx: StrategyContext, p: Params, sess: kit.SessionFrame, i: int,
        nb: int, or_hi: FloatArr, or_lo: FloatArr, atr: FloatArr, rvol: FloatArr,
        or_dir: IntArr, mode: str, complete: BoolArr, in_sess: BoolArr,
    ) -> list[PanelItem]:
        close = float(df["close"].iat[i])
        done = bool(complete[i])
        hi = float(or_hi[i]) if done else float("nan")
        lo = float(or_lo[i]) if done else float("nan")
        width = hi - lo
        a = float(atr[i])
        valid = bool(sess.valid[i])
        width_atr = kit.div(width, a)
        max_or = p.get_float("max_or_atr")
        pos_in = kit.div(close - lo, width)
        state_tone: Tone
        if not done:
            state, state_tone = ("sesión no válida o sin rango de apertura completo"
                                 if not valid else "rango de apertura aún formándose"), "neutral"
        elif not in_sess[i]:
            state, state_tone = "fuera del horario de la sesión", "neutral"
        elif close > hi:
            state, state_tone = "precio por encima del rango: ruptura alcista", "bull"
        elif close < lo:
            state, state_tone = "precio por debajo del rango: ruptura bajista", "bear"
        else:
            state, state_tone = "precio dentro del rango de apertura", "neutral"
        rv = float(rvol[i])
        rvol_min = p.get_float("rvol_min")
        if np.isfinite(rv):
            rv_read = (f"el rango de apertura movió {fnum(rv, 1)}x el volumen habitual"
                       + (" (supera el mínimo)" if rvol_min > 0 and rv >= rvol_min
                          else " (por debajo del mínimo)" if rvol_min > 0 else ""))
        else:
            rv_read = "sin base de sesiones previas o sin volumen"
        d = int(or_dir[i])
        mins = (int(kit.times_of(df)[i]) + ctx.tf_seconds - int(sess.open_time[i])) / 60.0 \
            if valid else float("nan")
        end_ts = int(sess.end_time[i]) if valid else None
        return [
            kit.item("Rango de apertura", "OR alto", hi if done else None, "price",
                     "techo del rango de apertura" if done else "aún sin rango completo"),
            kit.item("Rango de apertura", "OR bajo", lo if done else None, "price",
                     "suelo del rango de apertura" if done else "aún sin rango completo"),
            kit.item("Rango de apertura", "Amplitud del OR", width_atr, "atr",
                     (f"{fpct(kit.div(width, close) * 100, 3)} del precio"
                      + (" (demasiado ancho)" if max_or > 0 and width_atr > max_or else ""))
                     if done else "pendiente",
                     "warn" if max_or > 0 and np.isfinite(width_atr) and width_atr > max_or
                     else "neutral"),
            kit.item("Rango de apertura", "Posición del cierre", pos_in, "ratio",
                     state, state_tone),
            kit.item("Filtros", "RVOL de la apertura", rv, "ratio", rv_read,
                     "warn" if rvol_min > 0 and np.isfinite(rv) and rv < rvol_min
                     else "neutral"),
            kit.item("Filtros", "Sesgo de la vela de apertura",
                     "alcista" if d > 0 else "bajista" if d < 0 else "sin sesgo", "text",
                     "el OR cerró por encima de su apertura" if d > 0
                     else "el OR cerró por debajo de su apertura" if d < 0
                     else "sin dirección definida", "bull" if d > 0 else "bear" if d < 0
                     else "neutral"),
            kit.item("Filtros", f"ATR({ATR_PERIOD})", a, "price",
                     f"{fpct(kit.div(a, close) * 100, 3)} del precio por vela"),
            kit.item("Sesión", "Ancla", kit.ANCHOR_NAMES.get(mode, mode), "text",
                     f"activo de clase {ctx.asset_class}"),
            kit.item("Sesión", "Minutos desde la apertura", mins, "int",
                     "dentro de la ventana del rango de apertura"
                     if np.isfinite(mins) and mins <= p.get_int("or_minutes")
                     else "rango de apertura ya cerrado" if np.isfinite(mins)
                     else "sin sesión válida"),
            kit.item("Sesión", "Fin de sesión", end_ts, "time",
                     "las operaciones se cierran por tiempo en ese instante"
                     if end_ts is not None else "sin sesión válida"),
        ]

    def _checklist(
        self, df: pd.DataFrame, ctx: StrategyContext, p: Params, sess: kit.SessionFrame, i: int,
        nb: int, or_hi: FloatArr, or_lo: FloatArr, atr: FloatArr, rvol: FloatArr,
        or_dir: IntArr, complete: BoolArr, in_sess: BoolArr, trig: dict[Side, BoolArr],
        bias: bool,
    ) -> list[CheckItem]:
        close = float(df["close"].iat[i])
        done = bool(complete[i])
        hi, lo = float(or_hi[i]), float(or_lo[i])
        side: Side = "long" if not done or close >= (hi + lo) / 2 else "short"
        long = side == "long"
        g = int(sess.gid[i])
        before = (sess.gid == g) & (np.arange(len(sess.gid)) < i)
        taken = bool(trig[side][before].any()) if g > 0 else False
        items = [
            kit.check("Sesión válida y dentro de horario", bool(sess.valid[i] and in_sess[i]),
                      "apertura de sesión completa en los datos" if sess.valid[i]
                      else "los datos no cubren la apertura de esta sesión"),
            kit.check(f"Rango de apertura completo ({p.get_int('or_minutes')} min)", done,
                      f"OR {fnum(lo, 2)} - {fnum(hi, 2)}" if done else "aún formándose"),
        ]
        max_or = p.get_float("max_or_atr")
        if max_or > 0:
            w = kit.div(hi - lo, float(atr[i]))
            items.append(kit.check(f"Amplitud del OR ≤ {fnum(max_or, 1)} ATR",
                                   bool(done and np.isfinite(w) and w <= max_or),
                                   f"{fnum(w, 1)} ATR"))
        rvol_min = p.get_float("rvol_min")
        if rvol_min > 0:
            rv = float(rvol[i])
            items.append(kit.check(f"RVOL de la apertura ≥ {fnum(rvol_min, 1)}",
                                   bool(np.isfinite(rv) and rv >= rvol_min),
                                   f"RVOL = {fnum(rv, 2)}"))
        if p.get_str("entry_mode") == "close":
            outside = close > hi if long else close < lo
            items.append(kit.check(
                f"Cierre {'por encima del OR alto' if long else 'por debajo del OR bajo'}",
                bool(done and outside),
                f"cierre {fnum(close, 2)}; evaluado para {'largos' if long else 'cortos'}"))
            if bias:
                d = int(or_dir[i])
                items.append(kit.check("Ruptura a favor del sesgo del OR",
                                       bool(d != 0 and (d > 0) == long),
                                       "sesgo alcista" if d > 0 else "sesgo bajista" if d < 0
                                       else "sin sesgo"))
        else:
            items.append(kit.check("Vela de apertura con dirección (orden stop a su favor)",
                                   bool(done and or_dir[i] != 0),
                                   "alcista" if or_dir[i] > 0 else "bajista" if or_dir[i] < 0
                                   else "doji: no se coloca orden"))
        items.append(kit.check("Aún sin señal de ese lado en la sesión", not taken,
                               "una señal como máximo por lado y sesión"))
        return items
