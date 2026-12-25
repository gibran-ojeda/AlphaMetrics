"""T22 — Rotación con perfil de volumen: regla del «80 %» y rechazo en VAH/VAL.

El perfil se construye con el volumen de cada vela repartido uniformemente en
``[low, high]`` (aproximación: no hay datos del tape), sobre una rejilla fija por
sesión (``bin_pct`` del precio de apertura de la sesión). Niveles de la sesión
ANTERIOR completa: POC, VAH y VAL (``prev_session_profile``); además el perfil en
desarrollo de la sesión actual (``session_volume_profile``, causal).

Reglas (corto; el largo es el espejo), evaluadas al cierre de la vela ``t``:

1. Re-entrada («80 %»): el cierre de la vela ``t - k`` estaba por encima del VAH previo
   y las ``k`` últimas velas (``reentry_closes``, por defecto 2) cerraron dentro del
   área de valor, todas dentro de la sesión actual.
2. Rechazo desde dentro (opcional): la vela toca el VAH (con tolerancia en ATR), cierra
   de nuevo dentro del área, bajista, tras un cierre previo también dentro.
3. Régimen de balance: ADX(14) ``< adx_max`` (0 desactiva). Opcional: delta de la vela a favor.

Entrada a mercado. Stop más allá del borde (o del máximo de las velas de confirmación)
más ``stop_pad_atr`` ATR, forzado a ``[min_stop_atr, max_stop_atr]``. T1 = POC previo y
T2 = borde opuesto del área de valor (o T1 = borde opuesto con ``t1_mode="opposite"``).
Sin volumen no hay perfil: la estrategia lo avisa y no emite señales.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from sessions import bars_since_anchor
from strategies import kit
from strategies.base import Strategy, register
from strategies.params import ParamSpec, Params
from strategies.plan import StopRules, make_signal
from strategies.text import fnum, fpct, fsigned
from strategies.types import (
    Analysis,
    CheckItem,
    Overlay,
    PanelItem,
    PaneSpec,
    Profile,
    ProfileBlock,
    RefLine,
    Segment,
    Side,
    Signal,
    StrategyContext,
    Tone,
    Zone,
    Zones,
)
from volume import prev_session_profile, session_volume_profile, volume_profile

ADX_PERIOD = 14
EDGE_TOL_ATR = 0.15  # tolerancia para considerar que una mecha «toca» el borde del área
COOLDOWN_BARS = 6  # velas mínimas entre dos señales del mismo lado
_LEVELS = ("poc", "vah", "val")
SIDES: tuple[Side, Side] = ("long", "short")


@register
class VolumeProfileRotation(Strategy):
    id = "volume_profile_rotation"
    name = "Rotación del perfil de volumen (regla del 80 %)"
    summary = ("Opera la vuelta al POC y al borde opuesto del área de valor previa cuando el "
               "precio re-entra tras salir de ella.")
    description = (
        "El POC (precio de mayor volumen) y el área de valor (≈70 % del volumen) de la sesión "
        "anterior marcan el «valor aceptado». Si el precio sale del área y vuelve a cerrar "
        "dentro dos veces seguidas, la regla del 80 % de Market Profile espera una rotación "
        "hacia el POC y el borde opuesto; también se opera el rechazo en VAH/VAL desde "
        "dentro. El perfil se aproxima repartiendo el volumen de cada vela de forma uniforme "
        "entre su mínimo y su máximo (sin datos del tape), así que el POC es orientativo. "
        "NO usar en días de tendencia (el precio acepta fuera del área y no vuelve), al "
        "inicio de la sesión con un perfil previo pobre, con noticias, en velas de 30 min o "
        "más (el reparto uniforme distorsiona el perfil), ni sin volumen fiable."
    )
    category = "volume"
    recommended_tfs = ("5m", "15m", "30m")
    session_based = True
    min_bars = 60
    evidence = "folclore"
    evidence_note = (
        "Teoría de subasta con base conceptual sólida (Steidlmayer), pero la regla del 80 % no "
        "tiene validación empírica abierta y el perfil con velas es una aproximación."
    )
    param_specs = (
        kit.anchor_param(),
        ParamSpec(name="bin_pct", label="Tamaño de fila (% del precio)", kind="float",
                  default=0.001, min=0.0002, max=0.01, step=0.0002, group="Perfil",
                  description="Altura de cada fila del perfil como fracción del precio de "
                              "apertura de la sesión (0.001 = 0.1 %). Filas más finas, perfil "
                              "más detallado pero más ruidoso."),
        ParamSpec(name="value_area", label="Área de valor", kind="float", default=0.70,
                  min=0.5, max=0.95, step=0.05, group="Perfil",
                  description="Fracción del volumen que contiene el área de valor."),
        ParamSpec(name="reentry_closes", label="Cierres dentro para confirmar", kind="int",
                  default=2, min=1, max=5, group="Señal",
                  description="Cierres consecutivos dentro del área tras haber cerrado fuera "
                              "(la regla del 80 % pide dos)."),
        ParamSpec(name="edge_rejection", label="Operar rechazo en VAH/VAL", kind="bool",
                  default=True, group="Señal",
                  description="Además de la re-entrada, opera la vela que toca el borde del "
                              "área desde dentro y cierra de vuelta con cuerpo en contra."),
        ParamSpec(name="adx_max", label="ADX máximo", kind="float", default=25.0, min=0.0,
                  max=60.0, step=1.0, group="Filtros",
                  description="Solo con ADX(14) por debajo (régimen de balance); 0 desactiva."),
        ParamSpec(name="confirm_delta", label="Exigir delta a favor", kind="bool",
                  default=False, group="Filtros",
                  description="La vela de la señal debe tener delta de agresión a favor "
                              "(si no hay datos de taker no se exige)."),
        ParamSpec(name="atr_period", label="Periodo ATR", kind="int", default=14, min=5,
                  max=50, group="Gestión",
                  advanced=True, description="ATR para el margen y los límites."),
        ParamSpec(name="stop_pad_atr", label="Margen del stop (ATR)", kind="float",
                  default=0.25, min=0.0, max=2.0, step=0.05, group="Gestión", advanced=True,
                  description="Margen más allá del borde del área de valor."),
        ParamSpec(name="min_stop_atr", label="Stop mínimo (ATR)", kind="float", default=1.0,
                  min=0.0, max=3.0, step=0.1, group="Gestión", advanced=True,
                  description="Un stop más estrecho se amplía hasta aquí."),
        ParamSpec(name="max_stop_atr", label="Stop máximo (ATR)", kind="float", default=3.0,
                  min=0.5, max=10.0, step=0.1, group="Gestión", advanced=True,
                  description="Un stop más ancho descarta la operación."),
        ParamSpec(name="t1_mode", label="Objetivo T1", kind="choice", default="poc",
                  choices=("poc", "opposite"),
                  choice_labels=("POC previo (T2 = borde opuesto)", "Borde opuesto"),
                  group="Gestión", description="T1 es el objetivo con el que se evalúa la "
                                               "operación."),
        ParamSpec(name="min_rr", label="R:R mínimo a T1", kind="float", default=1.0, min=0.0,
                  max=5.0, step=0.1, group="Gestión",
                  description="Descarta la señal si el objetivo queda demasiado cerca."),
        ParamSpec(name="max_hold_bars", label="Duración máxima (velas)", kind="int",
                  default=36, min=1, max=1000, group="Gestión", advanced=True,
                  description="Salida por tiempo si no se alcanza stop ni objetivo."),
        ParamSpec(name="max_cost_r", label="Coste máximo (R)", kind="float", default=0.35,
                  min=0.05, max=2.0, step=0.05, group="Gestión", advanced=True,
                  description="Por encima de este coste ida y vuelta en R el plan no es viable."),
        ParamSpec(name="profile_sessions", label="Perfiles dibujados", kind="int", default=3,
                  min=0, max=10, group="Visualización", advanced=True,
                  description="Sesiones anteriores cuyo histograma se dibuja (la actual siempre "
                              "se dibuja; 0 solo dibuja la actual)."),
    )

    def check_params(self, params: Params) -> None:
        if params.get_float("min_stop_atr") > params.get_float("max_stop_atr"):
            raise ValueError("el stop mínimo no puede superar al máximo")

    def warmup_bars(self, params: Params) -> int:
        return max(2 * ADX_PERIOD + 1, params.get_int("atr_period") + 1) + 1

    def history_bars(self, params: Params, tf_minutes: int) -> int:
        # la sesión previa completa (POC/VAH/VAL) + la actual, más el ADX y el ATR asentados
        return kit.session_history(tf_minutes, 2, mode=params.get_str("anchor")) + max(
            self.min_bars, self.warmup_bars(params),
            kit.wilder_bars(max(ADX_PERIOD, params.get_int("atr_period"))),
            kit.cooldown_history(COOLDOWN_BARS))

    def compute(self, df: pd.DataFrame, params: Params, ctx: StrategyContext) -> Analysis:
        p = params
        o, h, lo, c, v = (df[k] for k in ("open", "high", "low", "close", "volume"))
        anchor_mode = kit.resolve_anchor_mode(p.get_str("anchor"), ctx)
        anchor = kit.session_anchor_for(df.index, ctx, anchor_mode, drop_partial=True)
        since = bars_since_anchor(anchor)
        has_volume = bool(np.nansum(v.to_numpy(dtype=np.float64)) > 0)
        if has_volume:
            bin_pct, va = p.get_float("bin_pct"), p.get_float("value_area")
            prev = prev_session_profile(h, lo, c, v, anchor, bin_pct=bin_pct, value_area=va,
                                        min_bars=kit.reference_min_bars(ctx.tf_minutes, anchor_mode))
            dev = session_volume_profile(h, lo, c, v, anchor, bin_pct=bin_pct, value_area=va)
        else:
            prev = dev = pd.DataFrame(np.nan, index=df.index, columns=list(_LEVELS))
        poc, vah, val = prev["poc"], prev["vah"], prev["val"]
        atr = kit.safe_atr(df, p.get_int("atr_period"))
        adx = kit.safe_adx(df, ADX_PERIOD)
        with np.errstate(invalid="ignore", divide="ignore"):
            delta = 2.0 * df["taker_buy_volume"] - v
            va_pos = (c - val) / (vah - val)

        k = p.get_int("reentry_closes")
        valid = poc.notna() & vah.notna() & val.notna() & (vah > val)
        above, below = (c > vah) & valid, (c < val) & valid
        inside = (c <= vah) & (c >= val) & valid
        in_run = inside.astype(int).rolling(k, min_periods=k).sum() == k
        same_session = since >= k  # la vela t-k pertenece a la sesión actual
        prev_inside = inside.shift(1, fill_value=False)
        tol = EDGE_TOL_ATR * atr
        adx_max = p.get_float("adx_max")
        regime = (adx < adx_max) if adx_max > 0 else _true(df)
        confirm = p.get_bool("confirm_delta")
        no_delta = delta.isna()
        rej_on = p.get_bool("edge_rejection")
        conds: dict[Side, dict[str, pd.Series]] = {
            "short": {
                "profile": valid,
                "regime": regime,
                "outside": above.shift(k, fill_value=False) & same_session,
                "inside": in_run,
                "rejection": ((h >= vah - tol) & (c < vah) & (c > val) & (c < o) & prev_inside
                              if rej_on else _false(df)),
                "delta": (delta < 0) | no_delta if confirm else _true(df),
            },
            "long": {
                "profile": valid,
                "regime": regime,
                "outside": below.shift(k, fill_value=False) & same_session,
                "inside": in_run,
                "rejection": ((lo <= val + tol) & (c > val) & (c < vah) & (c > o) & prev_inside
                              if rej_on else _false(df)),
                "delta": (delta > 0) | no_delta if confirm else _true(df),
            },
        }
        signals = self._signals(df, p, ctx, conds, atr, poc, vah, val)

        last = kit.last_closed_pos(df)
        assert last is not None
        notes: list[str] = []
        if not has_volume:
            notes.append("Sin volumen en los datos: no se puede construir el perfil de volumen; "
                         "la estrategia no emite señales.")
        elif not bool(valid.any()):
            notes.append("Aún no hay una sesión anterior completa en los datos: el perfil "
                         "previo (POC/VAH/VAL) aparecerá cuando termine la primera sesión.")
        if confirm and bool(no_delta.all()):
            notes.append("Sin datos de taker_buy_volume: el filtro de delta no se aplica.")
        if ctx.tf_minutes >= 30:
            notes.append("Con velas de 30 min o más el reparto uniforme del volumen dentro de "
                         "la vela distorsiona el perfil: tómalo como orientativo.")

        return Analysis(
            overlays=self._overlays(df, p, anchor, prev, dev, va_pos, adx, signals, has_volume),
            panes=(
                PaneSpec(id="va_pos", title="Posición en el área de valor previa "
                                            "(0 = VAL, 1 = VAH)",
                         ref_lines=(RefLine(value=0.0, label="VAL", role="warn"),
                                    RefLine(value=1.0, label="VAH", role="warn"))),
                PaneSpec(id="regime", title=f"Régimen: ADX({ADX_PERIOD})", fixed_range=(0, 100),
                         ref_lines=(RefLine(value=adx_max, label="ADX máx.", role="warn"),)
                         if adx_max > 0 else ()),
            ),
            panel=self._panel(df, p, ctx, last, prev, dev, atr, adx, delta, since, above,
                              below, inside, anchor_mode),
            checklist=self._checklist(p, last, conds, c, vah, val, adx, atr, poc),
            signals=signals, notes=notes,
        )

    # ------------------------------------------------------------------ signals
    def _signals(
        self, df: pd.DataFrame, p: Params, ctx: StrategyContext,
        conds: dict[Side, dict[str, pd.Series]], atr: pd.Series, poc: pd.Series,
        vah: pd.Series, val: pd.Series,
    ) -> list[Signal]:
        rules = StopRules(min_atr=p.get_float("min_stop_atr"),
                          max_atr=p.get_float("max_stop_atr"),
                          max_cost_r=p.get_float("max_cost_r"))
        pad, k = p.get_float("stop_pad_atr"), p.get_int("reentry_closes")
        closed = kit.closed_mask(df)
        lows = df["low"].to_numpy(dtype=np.float64)
        highs = df["high"].to_numpy(dtype=np.float64)
        masks: dict[Side, tuple[NDArray[np.bool_], NDArray[np.bool_]]] = {}
        for side in SIDES:
            cs = {n: s.fillna(False).to_numpy(dtype=bool) for n, s in conds[side].items()}
            base = closed & cs["profile"] & cs["regime"] & cs["delta"]
            reentry = base & cs["outside"] & cs["inside"]
            rejection = base & cs["rejection"]
            masks[side] = (reentry, rejection)
        both = (masks["long"][0] | masks["long"][1]) & (masks["short"][0] | masks["short"][1])
        candidates: list[tuple[int, Side, bool]] = []
        for side in SIDES:
            reentry, rejection = masks[side]
            for pos in np.flatnonzero((reentry | rejection) & ~both).tolist():
                candidates.append((int(pos), side, bool(reentry[pos])))
        candidates.sort()

        out: list[Signal] = []
        last_pos: dict[Side, int] = {"long": -10**9, "short": -10**9}
        for pos, side, is_reentry in candidates:
            if pos - last_pos[side] <= COOLDOWN_BARS:
                continue
            a, pc = kit.at(atr, pos), kit.at(poc, pos)
            hi_edge, lo_edge = kit.at(vah, pos), kit.at(val, pos)
            win = slice(max(0, pos - k + 1), pos + 1)
            if side == "short":
                stop = max(hi_edge, float(np.nanmax(highs[win]))) + pad * a
                far = lo_edge
                where, edge = "VAH", hi_edge
            else:
                stop = min(lo_edge, float(np.nanmin(lows[win]))) - pad * a
                far = hi_edge
                where, edge = "VAL", lo_edge
            if p.get_str("t1_mode") == "opposite":
                target, target2 = far, None
            else:
                target, target2 = pc, far
            how = (f"Re-entrada al área de valor previa tras cerrar fuera del {where} "
                   f"({k} cierres dentro): rotación hacia el POC"
                   if is_reentry else
                   f"Rechazo en el {where} previo ({fnum(edge, 2)}) desde dentro del área de "
                   "valor: rotación hacia el POC")
            res = make_signal(
                df, pos, ctx, side=side, stop=stop, target=target, target2=target2, atr=a,
                rules=rules, min_rr=p.get_float("min_rr") or None, promote_t2=True,
                max_hold_bars=p.get_int("max_hold_bars"), reason=how,
                tags=("volume_profile", "value_area", "reentry" if is_reentry else "rejection"),
                trigger="reentrada" if is_reentry else "rechazo",
                invalidation=f"Se invalida si el precio cierra otra vez fuera del {where} "
                             "o toca el stop antes de ejecutar.",
            )
            if isinstance(res, Signal):
                out.append(res)
                last_pos[side] = pos
        return out

    # ------------------------------------------------------------------ overlays
    def _overlays(
        self, df: pd.DataFrame, p: Params, anchor: pd.Series, prev: pd.DataFrame,
        dev: pd.DataFrame, va_pos: pd.Series, adx: pd.Series, signals: list[Signal],
        has_volume: bool,
    ) -> list[Overlay]:
        times = kit.times_of(df)
        n = len(df)
        starts = np.flatnonzero(anchor.to_numpy(dtype=bool))
        # Sin ninguna ancla (todo el marco es una sesión parcial que ``drop_partial`` descarta,
        # p. ej. un metal que cotiza desde media sesión de Londres un viernes) no hay sesiones.
        ends = np.append(starts[1:], n) if starts.size else starts
        sessions = [(int(s), int(e)) for s, e in zip(starts.tolist(), ends.tolist(),
                                                     strict=True)]
        seg: dict[str, list[Segment]] = {name: [] for name in _LEVELS}
        zones: list[Zone] = []
        for s, e in sessions:
            vals = {name: kit.at(prev[name], s) for name in _LEVELS}
            if not all(math.isfinite(x) for x in vals.values()):
                continue
            t0, t1 = int(times[s]), (None if e == n else int(times[e - 1]))
            for name, label in (("poc", "POC previo"), ("vah", "VAH previo"),
                                ("val", "VAL previo")):
                seg[name].append(Segment(t0=t0, t1=t1, price=vals[name], label=label))
            zones.append(Zone(t0=t0, t1=t1, top=vals["vah"], bottom=vals["val"],
                              label="Área de valor previa"))
        out: list[Overlay] = [
            Zones(id="prev_va", label="Área de valor previa (VAL–VAH)", items=tuple(zones),
                  role="muted"),
            kit.segments("prev_vah", "VAH previo", seg["vah"], role="secondary", style="dashed"),
            kit.segments("prev_val", "VAL previo", seg["val"], role="secondary", style="dashed"),
            kit.segments("prev_poc", "POC previo", seg["poc"], role="primary", style="solid"),
            kit.band("dev_va", "Área de valor en desarrollo", dev["vah"], dev["val"],
                     role="tertiary", fill=False, style="dotted", visible=False),
            kit.line("dev_poc", "POC en desarrollo", dev["poc"], role="tertiary",
                     style="dashed"),
        ]
        if has_volume:
            out.append(self._profiles(df, p, sessions, times))
        out += [
            kit.signal_markers(signals),
            kit.line("va_pos", "Posición en el área de valor", va_pos, pane="va_pos",
                     role="primary", decimals=2),
            kit.line("adx", f"ADX({ADX_PERIOD})", adx, pane="regime", role="primary",
                     decimals=2),
        ]
        return out

    def _profiles(self, df: pd.DataFrame, p: Params, sessions: list[tuple[int, int]],
                  times: NDArray[np.int64]) -> Profile:
        """Histogramas de las últimas sesiones completas y de la actual (cerrada)."""
        last = kit.last_closed_pos(df)
        assert last is not None
        n = len(df)
        wanted = sessions[-(p.get_int("profile_sessions") + 1):]
        blocks: list[ProfileBlock] = []
        for s, e in wanted:
            e = min(e, last + 1)
            if e <= s:
                continue
            closes = df["close"].to_numpy(dtype=np.float64)
            ref = closes[s] if np.isfinite(closes[s]) else float(df["high"].iat[s])
            width = float(ref * p.get_float("bin_pct"))
            if not (math.isfinite(width) and width > 0):
                continue
            sl = slice(s, e)
            try:
                res = volume_profile(df["high"].iloc[sl], df["low"].iloc[sl],
                                     df["close"].iloc[sl], df["volume"].iloc[sl],
                                     tick_size=width, value_area=p.get_float("value_area"))
            except ValueError:
                continue
            if not res.total_volume > 0:
                continue
            blocks.append(ProfileBlock(
                t0=int(times[s]), t1=None if e >= n else int(times[e - 1]), bin_size=width,
                prices=tuple(float(x) for x in res.prices),
                volumes=tuple(float(x) for x in res.volumes),
                poc=float(res.poc), vah=float(res.vah), val=float(res.val),
            ))
        return Profile(id="profile", label="Perfil de volumen por sesión", items=tuple(blocks),
                       role="muted")

    # ------------------------------------------------------------------ panel / checklist
    def _panel(
        self, df: pd.DataFrame, p: Params, ctx: StrategyContext, i: int, prev: pd.DataFrame,
        dev: pd.DataFrame, atr: pd.Series, adx: pd.Series, delta: pd.Series, since: pd.Series,
        above: pd.Series, below: pd.Series, inside: pd.Series, anchor_mode: str,
    ) -> list[PanelItem]:
        close, a = kit.at(df["close"], i), kit.at(atr, i)
        pc, vh, vl = kit.at(prev["poc"], i), kit.at(prev["vah"], i), kit.at(prev["val"], i)
        dpoc = kit.at(dev["poc"], i)
        ax = kit.at(adx, i)
        width_atr = kit.div(vh - vl, a)
        tone: Tone
        if not math.isfinite(vh):
            where, tone, dist = "sin perfil previo", "neutral", float("nan")
        elif bool(above.iat[i]):
            dist = kit.div(close - vh, a)
            where, tone = f"{fnum(dist)} ATR por encima del VAH: fuera del área de valor", "warn"
        elif bool(below.iat[i]):
            dist = kit.div(close - vl, a)
            where, tone = f"{fnum(abs(dist))} ATR por debajo del VAL: fuera del área de valor", \
                "warn"
        else:
            dist = 0.0
            where, tone = "dentro del área de valor previa", "neutral"
        run = 0
        flags = inside.to_numpy(dtype=bool)
        while i - run >= 0 and flags[i - run]:
            run += 1
        ratio = kit.div(kit.at(delta, i), kit.at(df["volume"], i)) * 100
        tone_t: Tone = "neutral"
        shift_atr = kit.div(dpoc - pc, a)
        if math.isfinite(shift_atr):
            tone_t = "bull" if shift_atr > 0.5 else "bear" if shift_atr < -0.5 else "neutral"
        return [
            kit.item("Perfil previo", "POC previo", pc, "price",
                     "precio de mayor volumen de la sesión anterior (imán de la rotación)"),
            kit.item("Perfil previo", "VAH previo", vh, "price", "techo del área de valor"),
            kit.item("Perfil previo", "VAL previo", vl, "price", "suelo del área de valor"),
            kit.item("Perfil previo", "Ancho del área de valor", width_atr, "atr",
                     "área estrecha: poco recorrido hacia el objetivo" if width_atr < 3
                     else "área amplia: hay recorrido para la rotación"
                     if math.isfinite(width_atr) else "sin perfil previo"),
            kit.item("Posición", "Distancia al área de valor", dist, "atr", where, tone),
            kit.item("Posición", "Cierres seguidos dentro", run, "int",
                     f"{run} cierre(s) consecutivos dentro del área"
                     if run else "el último cierre está fuera del área"),
            kit.item("Sesión", "POC en desarrollo", dpoc, "price",
                     f"{fsigned(shift_atr)} ATR respecto al POC previo: "
                     + ("el valor migra al alza" if tone_t == "bull" else
                        "el valor migra a la baja" if tone_t == "bear" else
                        "el valor no se desplaza") if math.isfinite(shift_atr)
                     else "sin perfil de la sesión actual", tone_t),
            kit.item("Sesión", "Velas desde el ancla",
                     int(kit.at(since, i)) if math.isfinite(kit.at(since, i)) else None, "int",
                     f"{fnum(kit.at(since, i) * ctx.tf_minutes / 60, 1)} h de sesión "
                     f"({kit.ANCHOR_NAMES.get(anchor_mode, anchor_mode)})"),
            kit.item("Régimen", f"ADX({ADX_PERIOD})", ax, "float",
                     "lateral: favorece la rotación" if ax < 20 else
                     "tendencia fuerte: la rotación suele fallar" if ax > 25 else "zona gris",
                     "warn" if p.get_float("adx_max") > 0 and ax >= p.get_float("adx_max")
                     else "neutral"),
            kit.item("Flujo", "Delta de la vela", ratio, "pct",
                     f"agresión {'compradora' if ratio > 0 else 'vendedora'} neta del "
                     f"{fnum(abs(ratio), 0)} % del volumen" if math.isfinite(ratio)
                     else "sin datos de taker o de volumen", kit.tone_of(ratio)),
            kit.item("Volatilidad", f"ATR({p.get_int('atr_period')})", a, "price",
                     f"{fpct(kit.div(a, close) * 100, 3)} del precio"),
        ]

    def _checklist(
        self, p: Params, i: int, conds: dict[Side, dict[str, pd.Series]], c: pd.Series,
        vah: pd.Series, val: pd.Series, adx: pd.Series, atr: pd.Series, poc: pd.Series,
    ) -> list[CheckItem]:
        k = p.get_int("reentry_closes")
        # lado evaluado: el del último cierre fuera del área en las últimas 3·k velas; si no hay,
        # el borde más cercano al cierre actual.
        side: Side | None = None
        for j in range(i, max(-1, i - 3 * k - 1), -1):
            cj, hj, lj = kit.at(c, j), kit.at(vah, j), kit.at(val, j)
            if cj > hj:
                side = "short"
                break
            if cj < lj:
                side = "long"
                break
        if side is None:
            mid = (kit.at(vah, i) + kit.at(val, i)) / 2
            side = "short" if kit.at(c, i) >= mid else "long"
        cs = {name: bool(series.fillna(False).iat[i]) for name, series in conds[side].items()}
        up = side == "short"
        edge = "VAH" if up else "VAL"
        items = [kit.check("Perfil de la sesión anterior disponible", cs["profile"],
                           f"POC {fnum(kit.at(poc, i))}, VAL {fnum(kit.at(val, i))}, "
                           f"VAH {fnum(kit.at(vah, i))}")]
        if p.get_float("adx_max") > 0:
            items.append(kit.check(f"Régimen de balance: ADX < {fnum(p.get_float('adx_max'), 0)}",
                                   cs["regime"], f"ADX = {fnum(kit.at(adx, i), 1)}"))
        items += [
            kit.check(f"Un cierre por {'encima del VAH' if up else 'debajo del VAL'} hace {k} "
                      f"vela(s)", cs["outside"], f"evaluado para {'cortos' if up else 'largos'}"),
            kit.check(f"{k} cierre(s) seguidos dentro del área de valor", cs["inside"]),
        ]
        if p.get_bool("edge_rejection"):
            items.append(kit.check(f"Alternativa: rechazo en el {edge} desde dentro",
                                   cs["rejection"], "mecha al borde, cierre dentro y vela en "
                                                    "contra"))
        if p.get_bool("confirm_delta"):
            items.append(kit.check("Delta de la vela a favor", cs["delta"]))
        return items


def _true(df: pd.DataFrame) -> pd.Series:
    return pd.Series(True, index=df.index)


def _false(df: pd.DataFrame) -> pd.Series:
    return pd.Series(False, index=df.index)
