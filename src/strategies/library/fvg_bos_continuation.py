"""T19 + T20 — Continuación tras ruptura de estructura con retroceso a un fair value gap.

Reglas (largo; el corto es el espejo), con datos hasta el cierre de cada vela:

1. Estructura (``structure.market_structure``, swings de ``swing_bars`` velas, ruptura
   por cierre): un BOS alcista en la vela ``b`` A FAVOR de la tendencia de estructura
   (``trend[b-1] = +1``). Con ``include_choch`` también vale un CHoCH (giro).
2. Impulso: desde el mínimo más bajo entre el pivote roto y ``b`` (origen ``m``) hasta la
   ruptura. Debe dejar un FVG alcista (``structure.fvg_zones``, tamaño
   ``>= fvg_min_atr`` ATR) creado entre ``m + 2`` y ``b + 2`` (la vela de ruptura puede
   ser la central del hueco). Se elige el FVG más reciente ya creado en ``b`` que siga
   sin tocar; si no lo hay, el primero que se cree en las 2 velas siguientes.
3. Se arma en ``a = max(b, creación del FVG)`` si desde su creación ninguna vela ha
   llegado al precio de entrada y el cierre de ``a`` sigue por encima.

Entrada limitada en el 50 % del FVG o en su borde cercano (``entry_level``), válida
``expiry_bars`` velas. Stop bajo el borde lejano del FVG (o bajo el origen del impulso)
menos ``stop_pad_atr`` ATR, en ``[min_stop_atr, max_stop_atr]``. Objetivo: el extremo del
impulso si paga ``min_rr`` (modo ``extreme``) o ``rr`` R. La idea se invalida si una vela
cierra al otro lado del FVG (el stop está justo detrás).
"""
from __future__ import annotations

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
    MarkerPosition,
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
    Zone,
)
from structure import (
    fvg_zones,
    last_swing_levels,
    market_structure,
    order_blocks,
    swing_points,
)

ATR_PERIOD = 14
FVG_AFTER_BREAK = 2  # velas tras la ruptura en las que aún puede crearse el FVG del impulso


@dataclass(frozen=True)
class _Setup:
    """One structure break and, if found, the FVG it armed (positions in the frame)."""

    brk: int
    side: Side
    kind: str               # BOS | CHoCH
    level: float
    pivot: int
    origin: int             # inicio del impulso
    zone: int = -1          # fila de la tabla de FVG (-1 = el impulso no dejó FVG útil)
    arm: int = -1           # vela de decisión
    entry: float = np.nan


@dataclass(frozen=True)
class _Zones:
    created: NDArray[np.int64]
    origin: NDArray[np.int64]
    top: NDArray[np.float64]
    bottom: NDArray[np.float64]
    bull: NDArray[np.bool_]
    filled: NDArray[np.int64]

    @classmethod
    def of(cls, table: pd.DataFrame) -> _Zones:
        return cls(
            created=table["created_at"].to_numpy(dtype=np.int64),
            origin=table["origin_idx"].to_numpy(dtype=np.int64),
            top=table["top"].to_numpy(dtype=np.float64),
            bottom=table["bottom"].to_numpy(dtype=np.float64),
            bull=(table["side"] == "bull").to_numpy(dtype=bool),
            filled=table["filled_at"].to_numpy(dtype=np.int64),
        )


@register
class FvgBosContinuation(Strategy):
    id = "fvg_bos_continuation"
    name = "Continuación BOS + retroceso al FVG"
    summary = ("Tras una ruptura de estructura a favor de la tendencia, compra (o vende) el "
               "retroceso al fair value gap que dejó el impulso.")
    description = (
        "Lectura SMC/ICT de la continuación: la tendencia de estructura (máximos y mínimos "
        "crecientes) se confirma con una ruptura por cierre del último swing (BOS). Si el "
        "impulso que rompe deja un fair value gap (hueco entre la vela 1 y la 3), se coloca "
        "una orden limitada en el 50 % o en el borde del hueco, con stop detrás del hueco y "
        "objetivo en el extremo del impulso. NO usar en rangos (la estructura cambia de "
        "signo cada pocas velas), con swings muy cortos en 1m (ruido), ni tras impulsos "
        "agotados muy extendidos; muchos FVG se rellenan por completo y el precio sigue."
    )
    category = "structure"
    recommended_tfs = ("3m", "5m", "15m", "30m")
    min_bars = 60
    evidence = "folclore"
    evidence_note = (
        "FVG y BOS/CHoCH son conceptos ICT descritos por practicantes (fxopen) sin "
        "validación independiente; se ven más claros a posteriori."
    )
    param_specs = (
        ParamSpec(name="swing_bars", label="Velas del swing", kind="int", default=3, min=2,
                  max=10, group="Estructura",
                  description="Velas a cada lado para confirmar los swings de la estructura."),
        ParamSpec(name="include_choch", label="Operar también CHoCH", kind="bool",
                  default=False, group="Estructura",
                  description="Además del BOS a favor, aceptar el primer quiebre en contra "
                              "(cambio de carácter)."),
        ParamSpec(name="fvg_min_atr", label="Tamaño mínimo del FVG (ATR)", kind="float",
                  default=0.3, min=0.0, max=3.0, step=0.05, group="Señal",
                  description="Huecos menores se ignoran (los diminutos son ruido)."),
        ParamSpec(name="entry_level", label="Entrada", kind="choice", default="mid",
                  choices=("mid", "edge"), choice_labels=("50 % del FVG", "Borde cercano"),
                  group="Señal",
                  description="Precio de la orden limitada dentro del hueco."),
        ParamSpec(name="expiry_bars", label="Validez de la orden (velas)", kind="int",
                  default=12, min=1, max=200, group="Señal",
                  description="Si el retroceso no llega en estas velas la orden caduca."),
        ParamSpec(name="stop_ref", label="Stop", kind="choice", default="fvg",
                  choices=("fvg", "origin"),
                  choice_labels=("Borde lejano del FVG", "Origen del impulso"),
                  group="Gestión", description="Referencia estructural del stop."),
        ParamSpec(name="stop_pad_atr", label="Margen del stop (ATR)", kind="float",
                  default=0.1, min=0.0, max=2.0, step=0.05, group="Gestión", advanced=True,
                  description="Margen más allá de la referencia del stop."),
        ParamSpec(name="min_stop_atr", label="Stop mínimo (ATR)", kind="float", default=1.0,
                  min=0.0, max=3.0, step=0.1, group="Gestión", advanced=True,
                  description="Un stop más estrecho se amplía hasta aquí."),
        ParamSpec(name="max_stop_atr", label="Stop máximo (ATR)", kind="float", default=3.0,
                  min=0.5, max=10.0, step=0.1, group="Gestión", advanced=True,
                  description="Un stop más ancho descarta la operación."),
        ParamSpec(name="target_mode", label="Objetivo", kind="choice", default="extreme",
                  choices=("extreme", "rr"),
                  choice_labels=("Extremo del impulso", "R:R fijo"), group="Gestión",
                  description="Extremo del impulso si paga el R:R mínimo; si no, R:R fijo."),
        ParamSpec(name="rr", label="R:R objetivo", kind="float", default=2.0, min=0.5,
                  max=10.0, step=0.1, group="Gestión", description="Múltiplo de R del T1."),
        ParamSpec(name="min_rr", label="R:R mínimo del extremo", kind="float", default=1.5,
                  min=0.5, max=5.0, step=0.1, group="Gestión",
                  description="El extremo del impulso solo sirve de objetivo si paga esto."),
        ParamSpec(name="max_hold_bars", label="Duración máxima (velas)", kind="int",
                  default=36, min=1, max=1000, group="Gestión", advanced=True,
                  description="Salida por tiempo desde la ejecución."),
        ParamSpec(name="max_cost_r", label="Coste máximo (R)", kind="float", default=0.35,
                  min=0.05, max=2.0, step=0.05, group="Gestión", advanced=True,
                  description="Por encima de este coste ida y vuelta en R el plan no es viable."),
    )

    def check_params(self, params: Params) -> None:
        if params.get_float("min_stop_atr") > params.get_float("max_stop_atr"):
            raise ValueError("el stop mínimo no puede superar al máximo")

    def warmup_bars(self, params: Params) -> int:
        return max(4 * params.get_int("swing_bars") + 2, ATR_PERIOD + 1) + 1

    def history_bars(self, params: Params, tf_minutes: int) -> int:
        """El ATR de Wilder asentado (tamaño del hueco y stops)."""
        return max(super().history_bars(params, tf_minutes), kit.wilder_bars(ATR_PERIOD))

    def compute(self, df: pd.DataFrame, params: Params, ctx: StrategyContext) -> Analysis:
        p = params
        o, h, lo, c = (df[k] for k in ("open", "high", "low", "close"))
        n_sw = p.get_int("swing_bars")
        ms = market_structure(h, lo, c, left=n_sw, right=n_sw, break_on="close")
        table = fvg_zones(h, lo, c, min_size_atr=p.get_float("fvg_min_atr"),
                          atr_period=ATR_PERIOD, fill="touch")
        zones = _Zones.of(table)
        atr = kit.safe_atr(df, ATR_PERIOD)
        setups = self._setups(df, p, ms, zones)
        signals, sig_setup = self._signals(df, p, ctx, setups, zones, atr)

        last = kit.last_closed_pos(df)
        assert last is not None  # analyze garantiza velas cerradas suficientes
        swings = last_swing_levels(h, lo, left=n_sw, right=n_sw)
        overlays = self._overlays(df, p, ctx, ms, zones, swings, signals, sig_setup)
        notes: list[str] = []
        if not len(table):
            notes.append(f"Sin FVG de al menos {fnum(p.get_float('fvg_min_atr'))} ATR en la "
                         "ventana.")
        return Analysis(
            overlays=overlays,
            panes=(PaneSpec(id="structure", title="Tendencia de estructura (+1 / −1)",
                            ref_lines=(RefLine(value=0.0),), fixed_range=(-1.2, 1.2)),),
            panel=self._panel(df, p, ctx, last, ms, zones, swings, setups, signals, atr),
            checklist=self._checklist(df, p, last, ms, zones, setups),
            signals=signals, notes=notes,
        )

    # ------------------------------------------------------------------ setups
    def _setups(self, df: pd.DataFrame, p: Params, ms: pd.DataFrame,
                zones: _Zones) -> list[_Setup]:
        h = df["high"].to_numpy(dtype=np.float64)
        lo = df["low"].to_numpy(dtype=np.float64)
        c = df["close"].to_numpy(dtype=np.float64)
        n = len(df)
        trend = ms["trend"].to_numpy(dtype=np.int64)
        level = ms["broken_level"].to_numpy(dtype=np.float64)
        pivot = ms["broken_idx"].to_numpy(dtype=np.int64)
        flags = {k: ms[k].to_numpy(dtype=bool)
                 for k in ("bos_up", "bos_down", "choch_up", "choch_down")}
        mid = p.get_str("entry_level") == "mid"
        out: list[_Setup] = []
        used: set[int] = set()
        events = flags["bos_up"] | flags["bos_down"] | flags["choch_up"] | flags["choch_down"]
        for b in np.flatnonzero(events).tolist():
            if b == 0:
                continue
            for up in (True, False):
                bos = flags["bos_up" if up else "bos_down"][b]
                choch = flags["choch_up" if up else "choch_down"][b]
                if bos and trend[b - 1] != (1 if up else -1):
                    bos = False  # BOS desde estructura indefinida: no es continuación
                if not (bos or (choch and p.get_bool("include_choch"))):
                    continue
                piv = int(pivot[b])
                seg = (lo if up else -h)[piv + 1 : b + 1]
                if piv < 0 or seg.size == 0 or bool(np.all(np.isnan(seg))):
                    continue
                m = piv + 1 + int(np.nanargmin(seg))
                side: Side = "long" if up else "short"
                setup = _Setup(brk=b, side=side, kind="BOS" if bos else "CHoCH",
                               level=float(level[b]), pivot=piv, origin=m)
                same = zones.bull if up else ~zones.bull
                cand = np.flatnonzero(same & (zones.created >= m + 2)
                                      & (zones.created <= b + FVG_AFTER_BREAK))
                chosen, arm, entry = -1, -1, np.nan
                before = [int(z) for z in cand if zones.created[z] <= b]
                after = [int(z) for z in cand if zones.created[z] > b]
                for z, a in ([(z, b) for z in reversed(before)]
                             + [(z, int(zones.created[z])) for z in after]):
                    if z in used or a >= n:
                        continue
                    top, bot = float(zones.top[z]), float(zones.bottom[z])
                    e = (top + bot) / 2 if mid else (top if up else bot)
                    after_bars = slice(int(zones.created[z]) + 1, a + 1)
                    if up:
                        touched = bool(np.nanmin(lo[after_bars], initial=np.inf) <= e)
                        beyond = c[a] > e
                    else:
                        touched = bool(np.nanmax(h[after_bars], initial=-np.inf) >= e)
                        beyond = c[a] < e
                    if not touched and beyond:
                        chosen, arm, entry = z, a, e
                        break
                if chosen >= 0:
                    used.add(chosen)
                    setup = _Setup(brk=b, side=side, kind=setup.kind, level=setup.level,
                                   pivot=piv, origin=m, zone=chosen, arm=arm, entry=entry)
                out.append(setup)
        return out

    def _signals(
        self, df: pd.DataFrame, p: Params, ctx: StrategyContext, setups: list[_Setup],
        zones: _Zones, atr: pd.Series,
    ) -> tuple[list[Signal], dict[int, _Setup]]:
        rules = StopRules(min_atr=p.get_float("min_stop_atr"),
                          max_atr=p.get_float("max_stop_atr"),
                          max_cost_r=p.get_float("max_cost_r"))
        pad = p.get_float("stop_pad_atr")
        closed = kit.closed_mask(df)
        h = df["high"].to_numpy(dtype=np.float64)
        lo = df["low"].to_numpy(dtype=np.float64)
        dec = ctx.price_decimals
        where = "50 %" if p.get_str("entry_level") == "mid" else "borde"
        out: list[Signal] = []
        by_time: dict[int, _Setup] = {}
        for s in setups:
            if s.zone < 0 or not closed[s.arm]:
                continue
            a = kit.at(atr, s.arm)
            up = s.side == "long"
            top, bot = float(zones.top[s.zone]), float(zones.bottom[s.zone])
            if p.get_str("stop_ref") == "fvg":
                ref = bot if up else top
            else:
                ref = float(lo[s.origin] if up else h[s.origin])
            stop = ref - pad * a if up else ref + pad * a
            span = slice(s.origin, s.arm + 1)
            extreme = float(np.nanmax(h[span]) if up else np.nanmin(lo[span]))
            word = "alcista" if up else "bajista"
            reason = (f"{s.kind} {word} de {fnum(s.level, dec)} con FVG "
                      f"{fnum(bot, dec)}–{fnum(top, dec)}: limit en el {where} del hueco")
            invalidation = ("Se invalida si una vela cierra al otro lado del FVG antes de "
                            "ejecutar o si la orden caduca sin retroceso.")
            attempts: list[tuple[float | None, float | None, float | None]] = []
            if p.get_str("target_mode") == "extreme":
                attempts.append((extreme, None, p.get_float("min_rr")))
            attempts.append((None, p.get_float("rr"), None))
            for target, rr, min_rr in attempts:
                res = make_signal(
                    df, s.arm, ctx, side=s.side, stop=stop, entry=s.entry,
                    entry_type="limit", target=target, rr=rr, min_rr=min_rr, atr=a,
                    rules=rules, expiry_bars=p.get_int("expiry_bars"),
                    max_hold_bars=p.get_int("max_hold_bars"), reason=reason,
                    tags=("fvg", s.kind.lower(),
                          "extreme_target" if target is not None else "rr_target"),
                    invalidation=invalidation,
                    # un cierre al otro lado del FVG lo invalida: se cancela la limit
                    cancel_if_close_beyond=bot if up else top,
                )
                if isinstance(res, Signal):
                    out.append(res)
                    by_time[res.bar_time] = s
                    break
        return out, by_time

    # ------------------------------------------------------------------ drawing
    def _overlays(
        self, df: pd.DataFrame, p: Params, ctx: StrategyContext, ms: pd.DataFrame,
        zones: _Zones, swings: pd.DataFrame, signals: list[Signal],
        sig_setup: dict[int, _Setup],
    ) -> list[Overlay]:
        times = kit.times_of(df)
        n = len(df)
        n_sw = p.get_int("swing_bars")

        def tt(pos: int) -> int:
            return int(times[min(max(pos, 0), n - 1)])

        setup_zones = {s.zone for s in sig_setup.values()}
        open_items: list[Zone] = []
        filled_items: list[Zone] = []
        for z in range(len(zones.created)):
            if z in setup_zones:
                continue
            label = "FVG"
            if zones.filled[z] < 0:
                open_items.append(Zone(t0=tt(int(zones.origin[z])), t1=None,
                                       top=float(zones.top[z]), bottom=float(zones.bottom[z]),
                                       label=label, role="bull" if zones.bull[z] else "bear"))
            else:
                filled_items.append(Zone(t0=tt(int(zones.origin[z])),
                                         t1=tt(int(zones.filled[z])), top=float(zones.top[z]),
                                         bottom=float(zones.bottom[z]), label=label))
        setup_items: list[Zone] = []
        for sig in signals:
            s = sig_setup[sig.bar_time]
            end_t = sig.expires_at - ctx.tf_seconds
            setup_items.append(Zone(
                t0=tt(int(zones.origin[s.zone])), t1=None if end_t >= int(times[-1]) else end_t,
                top=float(zones.top[s.zone]), bottom=float(zones.bottom[s.zone]),
                label=f"FVG {s.kind} · entrada {fnum(sig.entry, ctx.price_decimals)}",
                role=None if sig.viable else "muted"))
        breaks: list[Segment] = []
        for b in np.flatnonzero(np.isfinite(ms["broken_level"].to_numpy(dtype=np.float64))):
            i = int(b)
            up = bool(ms["bos_up"].iat[i] or ms["choch_up"].iat[i])
            choch = bool(ms["choch_up"].iat[i] or ms["choch_down"].iat[i])
            role: Role = "warn" if choch else ("bull" if up else "bear")
            breaks.append(Segment(t0=tt(int(ms["broken_idx"].iat[i])), t1=tt(i),
                                  price=float(ms["broken_level"].iat[i]),
                                  label="CHoCH" if choch else "BOS", role=role))
        sp = swing_points(df["high"], df["low"], left=n_sw, right=n_sw)
        swing_marks: list[Marker] = []
        kinds: tuple[tuple[str, MarkerPosition, Role], ...] = (
            ("swing_high", "above", "bear"), ("swing_low", "below", "bull"))
        for col, where, role_ in kinds:
            idx = sp[f"{col}_idx"].to_numpy(dtype=np.int64)
            swing_marks += [Marker(time=tt(int(idx[k])), position=where, shape="circle",
                                   role=role_) for k in np.flatnonzero(idx >= 0).tolist()]
        swing_marks.sort(key=lambda m: m.time)
        obs = order_blocks(df["open"], df["high"], df["low"], df["close"], left=n_sw,
                           right=n_sw)
        ob_items = [
            Zone(t0=tt(int(r.origin_idx)),
                 t1=None if int(r.filled_at) < 0 else tt(int(r.filled_at)),
                 top=float(r.top), bottom=float(r.bottom), label="OB",
                 role=("bull" if r.side == "bull" else "bear") if int(r.filled_at) < 0
                 else "muted")
            for r in obs.itertuples(index=False)
        ]
        trend = ms["trend"].to_numpy(dtype=np.float64)
        bar_roles: list[Role | None] = [None if t == 0 else ("bull" if t > 0 else "bear")
                                        for t in trend.tolist()]
        return [
            kit.zones("fvg_filled", "FVG mitigados", filled_items, role="muted"),
            kit.zones("fvg_open", "FVG abiertos", open_items, role="secondary"),
            kit.zones("order_blocks", "Order blocks (heurístico)", ob_items, role="muted",
                      visible=False),
            kit.zones("fvg_setup", "FVG del setup", setup_items, role="primary"),
            kit.line("last_swing_high", "Último swing máximo confirmado",
                     swings["last_high"], role="bear", style="dotted"),
            kit.line("last_swing_low", "Último swing mínimo confirmado",
                     swings["last_low"], role="bull", style="dotted"),
            kit.segments("breaks", "Rupturas de estructura (BOS / CHoCH)", breaks,
                         role="neutral", style="dashed"),
            kit.markers("swings", "Swings confirmados", swing_marks, role="neutral",
                        visible=False),
            kit.signal_markers(signals),
            kit.histogram("trend", "Tendencia de estructura", trend, pane="structure",
                          bar_roles=bar_roles, decimals=0),
        ]

    # ------------------------------------------------------------------ panel
    def _panel(
        self, df: pd.DataFrame, p: Params, ctx: StrategyContext, i: int, ms: pd.DataFrame,
        zones: _Zones, swings: pd.DataFrame, setups: list[_Setup], signals: list[Signal],
        atr: pd.Series,
    ) -> list[PanelItem]:
        dec = ctx.price_decimals
        close, a = kit.at(df["close"], i), kit.at(atr, i)
        tr = int(ms["trend"].iat[i])
        st = int(ms["swing_trend"].iat[i])
        tone: Tone = "bull" if tr > 0 else "bear" if tr < 0 else "neutral"
        items = [
            kit.item("Estructura", "Tendencia de estructura",
                     "Alcista" if tr > 0 else "Bajista" if tr < 0 else "Sin definir", "text",
                     "última ruptura por cierre hacia arriba" if tr > 0 else
                     "última ruptura por cierre hacia abajo" if tr < 0 else
                     "aún sin swings suficientes", tone),
            kit.item("Estructura", "Secuencia de swings",
                     "HH + HL" if st > 0 else "LH + LL" if st < 0 else "Mixta", "text",
                     "máximos y mínimos crecientes" if st > 0 else
                     "máximos y mínimos decrecientes" if st < 0 else
                     "swings contradictorios: estructura de rango",
                     "bull" if st > 0 else "bear" if st < 0 else "warn"),
        ]
        past = [s for s in setups if s.brk <= i]
        if past:
            s = past[-1]
            items.append(kit.item(
                "Estructura", "Última ruptura válida", f"{s.kind} {fnum(s.level, dec)}", "text",
                f"{'alcista' if s.side == 'long' else 'bajista'} hace {i - s.brk} velas; "
                + ("dejó FVG" if s.zone >= 0 else "sin FVG útil en el impulso"),
                "bull" if s.side == "long" else "bear"))
        known = zones.created <= i
        open_now = known & ((zones.filled < 0) | (zones.filled > i))
        n_bull = int((open_now & zones.bull).sum())
        n_bear = int((open_now & ~zones.bull).sum())
        items.append(kit.item("FVG", "FVG abiertos", n_bull + n_bear, "int",
                              f"{n_bull} alcistas (debajo) · {n_bear} bajistas (encima)"))
        if open_now.any():
            mids = (zones.top + zones.bottom) / 2
            k = int(np.flatnonzero(open_now)[np.argmin(np.abs(mids[open_now] - close))])
            dist = kit.div(abs(mids[k] - close), a)
            items.append(kit.item(
                "FVG", "FVG abierto más cercano", float(mids[k]), "price",
                f"{'alcista' if zones.bull[k] else 'bajista'} "
                f"{fnum(zones.bottom[k], dec)}–{fnum(zones.top[k], dec)}, a {fnum(dist)} ATR",
                "warn" if dist <= 0.5 else "neutral"))
        as_of = int(kit.times_of(df)[i]) + ctx.tf_seconds
        live = [sg for sg in signals if sg.signal_time <= as_of < sg.expires_at]
        if live:
            sg = live[-1]
            after = kit.times_of(df)[: i + 1] >= sg.signal_time
            hi = float(np.nanmax(df["high"].to_numpy()[: i + 1][after], initial=-np.inf))
            lw = float(np.nanmin(df["low"].to_numpy()[: i + 1][after], initial=np.inf))
            long_ = sg.side == "long"
            filled = lw <= sg.entry if long_ else hi >= sg.entry
            ran = hi >= sg.targets[0] if long_ else lw <= sg.targets[0]
            state = ("ejecutada: posición abierta en simulación" if filled else
                     "anulada: el precio llegó al objetivo sin retroceder" if ran else
                     f"pendiente; stop {fnum(sg.stop, dec)}, T1 {fnum(sg.targets[0], dec)}")
            items.append(kit.item("Setup", f"Orden {'compra' if long_ else 'venta'} limit",
                                  sg.entry, "price", state,
                                  "neutral" if ran and not filled else
                                  "bull" if long_ else "bear"))
        else:
            items.append(kit.item("Setup", "Orden limitada vigente", "ninguna", "text",
                                  "sin ruptura con FVG pendiente de retroceso"))
        lh, ll = kit.at(swings["last_high"], i), kit.at(swings["last_low"], i)
        items += [
            kit.item("Referencias", "Último swing máximo", lh, "price",
                     f"un cierre por encima sería ruptura alcista "
                     f"({fpct((kit.div(lh, close) - 1) * 100)})"),
            kit.item("Referencias", "Último swing mínimo", ll, "price",
                     f"un cierre por debajo sería ruptura bajista "
                     f"({fpct((kit.div(ll, close) - 1) * 100)})"),
            kit.item("Volatilidad", f"ATR({ATR_PERIOD})", a, "price",
                     f"{fpct(kit.div(a, close) * 100, 3)} del precio; FVG mínimo "
                     f"{fnum(p.get_float('fvg_min_atr') * a, dec)}"),
        ]
        return items

    def _checklist(
        self, df: pd.DataFrame, p: Params, i: int, ms: pd.DataFrame, zones: _Zones,
        setups: list[_Setup],
    ) -> list[CheckItem]:
        tr = int(ms["trend"].iat[i])
        side: Side = "short" if tr < 0 else "long"
        up = side == "long"
        k = p.get_int("expiry_bars")
        recent = [s for s in setups if s.side == side and i - k < s.brk <= i]
        s = recent[-1] if recent else None
        touched = False
        if s is not None and s.zone >= 0:
            span = slice(s.arm + 1, i + 1)
            if up:
                touched = bool(np.nanmin(df["low"].to_numpy()[span], initial=np.inf) <= s.entry)
            else:
                touched = bool(np.nanmax(df["high"].to_numpy()[span], initial=-np.inf)
                               >= s.entry)
        word = "alcista" if up else "bajista"
        return [
            kit.check(f"Tendencia de estructura {word}", tr == (1 if up else -1),
                      "trend = +1" if up else "trend = −1"),
            kit.check(f"Ruptura a favor en las últimas {k} velas", s is not None,
                      f"{s.kind} de {fnum(s.level)} hace {i - s.brk} velas" if s else
                      "esperando un BOS por cierre"),
            kit.check(f"El impulso dejó un FVG ≥ {fnum(p.get_float('fvg_min_atr'))} ATR",
                      s is not None and s.zone >= 0,
                      f"{fnum(zones.bottom[s.zone])}–{fnum(zones.top[s.zone])}"
                      if s is not None and s.zone >= 0 else ""),
            kit.check("Retroceso al precio de entrada", touched,
                      "la orden limitada se habría ejecutado" if touched else
                      "pendiente: el precio aún no ha vuelto al FVG"),
        ]
