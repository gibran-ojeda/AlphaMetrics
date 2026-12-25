"""T18 — Barrido de liquidez con recuperación (liquidity sweep + reclaim).

Reglas (corto tras barrer liquidez SOBRE máximos; el largo es el espejo bajo mínimos),
evaluadas al cierre de la vela ``t``:

1. Niveles de liquidez, cada uno publicado en su vela de confirmación (fuentes
   seleccionables con ``level_source``):
   - swing máximo confirmado (``structure.swing_points``), vivo ``lookback`` velas desde
     su pivote;
   - máximos iguales (``structure.equal_highs``, tolerancia ``equal_tol_atr``): el swing
     más alto del par se reetiqueta como EQH;
   - máximo de la sesión previa completa (``structure.prev_session_levels`` con el ancla
     de sesión), vivo hasta el siguiente ancla.
2. Barrido: una mecha perfora un nivel vivo (``high > nivel``) y una vela cierra de nuevo
   por debajo (``close < nivel``) en la misma vela o en las ``reclaim_within``
   siguientes; si no recupera a tiempo el nivel se da por roto (sin señal). Cada nivel
   produce como mucho un evento; si se barren varios en la misma vela cuenta el más
   extremo. Lo ejecuta ``structure.sweep_levels`` (la regla de
   ``structure.liquidity_sweep`` para niveles con nacimiento y caducidad; con
   ``level_source="swing"`` da exactamente los eventos de ``liquidity_sweep``).
3. Filtros: vela de recuperación con rango ``<= max_range_atr`` ATR (ignora cascadas de
   liquidaciones; 0 desactiva). Confirmación opcional: delta de agresión de la vela a
   favor de la reversión (si hay ``taker_buy_volume``) o vela de rechazo (pin bar, o
   vela del color de la reversión que cierra en su tercio extremo).
4. Una vela que barre a la vez liquidez arriba y abajo es ambigua: no opera.

Entrada a mercado al cierre de la vela de recuperación. Stop más allá del extremo de la
mecha (``sweep_extreme``) + ``stop_pad_atr`` ATR, en ``[min_stop_atr, max_stop_atr]``.
Objetivo: el primer nivel de liquidez contraria vivo que pague al menos ``min_rr``
(modo ``liquidity``) o, si no hay, ``rr`` R.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from candles import pin_bar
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
    Zone,
)
from structure import (
    equal_highs,
    equal_lows,
    prev_session_levels,
    sweep_levels,
    swing_points,
)
from volume import delta_ratio

ATR_PERIOD = 14
MAX_TARGET_CANDIDATES = 6
STOP_ZONE_BARS = 12
SOURCE_CHOICES = ("all", "swing", "equal", "session")
SOURCE_LABELS = (
    "Todas", "Swings confirmados", "Máximos / mínimos iguales", "Sesión previa",
)
_SESSION_TAGS = {"utc_day": ("PDH", "PDL"), "week": ("PWH", "PWL")}
_SOURCE_NAMES = {"swing": "swing", "equal": "extremos iguales", "session": "sesión previa"}


# --------------------------------------------------------------------------- level book
@dataclass
class _Level:
    """One liquidity level and its life (mutable while the book runs)."""

    price: float
    side: int        # +1: liquidez sobre un máximo; -1: bajo un mínimo
    source: str      # swing | equal | session
    origin: int      # posición desde la que se dibuja (pivote o ancla)
    max_pos: int     # última vela en la que aún puede perforarse (antigüedad)
    status: str = "active"  # active | pending | swept | broken | expired
    end: int = -1
    extreme: float = math.nan
    extreme_pos: int = -1


@dataclass(frozen=True)
class _Sweep:
    pos: int
    side: int
    level: _Level
    extreme: float
    extreme_pos: int


@dataclass(frozen=True)
class _Book:
    levels: list[_Level]
    sweeps: list[_Sweep]
    pierce: NDArray[np.bool_]                           # (2, n): fila 0 máximos, 1 mínimos
    snapshots: dict[int, tuple[list[float], list[float]]]  # pos -> (arriba asc, abajo desc)
    labels: dict[int, tuple[list[str], list[str]]]


Birth = tuple[float, int, str, int, int]  # price, side, source, origin, max_pos


def _run_book(
    h: NDArray[np.float64], lo: NDArray[np.float64], c: NDArray[np.float64],
    births: dict[int, list[Birth]], anchor: NDArray[np.bool_], reclaim_within: int,
    snap_at: int, tags: dict[tuple[int, str], str],
) -> _Book:
    """Run every level through ``structure.sweep_levels`` (causal) and keep its life.

    Session levels live until the next anchor; an equal-highs / lows level born while
    its swing is still active relabels that swing (``merge_into="swing"``).
    """
    n = len(c)
    anchors = np.flatnonzero(anchor)
    rows: list[tuple[float, int, str, int, int, int, str | None]] = []
    for t in sorted(births):
        for price, side, source, origin, max_pos in births[t]:
            if source == "session":
                nxt = anchors[anchors > t]
                max_pos = int(nxt[0]) - 1 if nxt.size else max_pos
            rows.append((price, side, source, origin, max_pos, t,
                         "swing" if source == "equal" else None))
    table = pd.DataFrame(rows, columns=["price", "side", "kind", "origin", "expiry", "birth",
                                        "merge_into"])
    table = table.astype({"price": "float64", "side": "int64", "origin": "int64",
                          "expiry": "int64", "birth": "int64"})
    res = sweep_levels(pd.Series(h), pd.Series(lo), pd.Series(c), table, reclaim_within)
    life = res.levels
    status = life["status"].to_numpy(dtype=object)
    kind_final = life["kind_final"].to_numpy(dtype=object)
    by_row: dict[int, _Level] = {}
    levels: list[_Level] = []
    for r in np.flatnonzero(status != "merged").tolist():
        lv = _Level(price=float(life["price"].iat[r]), side=int(life["side"].iat[r]),
                    source=str(kind_final[r]), origin=int(life["origin"].iat[r]),
                    max_pos=int(life["expiry_final"].iat[r]), status=str(status[r]),
                    end=int(life["end"].iat[r]), extreme=float(life["extreme"].iat[r]),
                    extreme_pos=int(life["extreme_pos"].iat[r]))
        by_row[r] = lv
        levels.append(lv)
    ev = res.events
    sweeps = [_Sweep(int(pos), int(side), by_row[int(row)], float(ext), int(ext_pos))
              for pos, side, row, ext, ext_pos in zip(
                  ev["pos"], ev["side"], ev["level"], ev["extreme"], ev["extreme_pos"],
                  strict=True)]
    pierce = np.vstack([res.pierced["pierce_high"].to_numpy(dtype=bool),
                        res.pierced["pierce_low"].to_numpy(dtype=bool)])
    # etiqueta en cada instante: un nivel fusionado cambia de fuente al nacer el gemelo
    relabel: dict[int, tuple[int, str]] = {}
    merged_into = life["merged_into"].to_numpy(dtype=np.int64)
    births_arr = life["birth"].to_numpy(dtype=np.int64)
    for r in np.flatnonzero(merged_into >= 0).tolist():
        target = int(merged_into[r])
        if target not in relabel:
            relabel[target] = (int(births_arr[r]), str(life["kind"].iat[r]))
    kind0 = life["kind"].to_numpy(dtype=object)
    pierce_pos = life["pierce_pos"].to_numpy(dtype=np.int64)
    snaps: dict[int, tuple[list[float], list[float]]] = {}
    labels: dict[int, tuple[list[str], list[str]]] = {}
    alive = np.flatnonzero(status != "merged")
    for t in sorted({snap_at, *(s.pos for s in sweeps)}):
        if not 0 <= t < n:
            continue
        act = [r for r in alive.tolist()
               if births_arr[r] <= t and t <= by_row[r].max_pos
               and (pierce_pos[r] < 0 or pierce_pos[r] > t)]

        def src(r: int, at: int = t) -> str:
            rl = relabel.get(r)
            return rl[1] if rl is not None and rl[0] <= at else str(kind0[r])

        up = sorted((r for r in act if by_row[r].side == 1), key=lambda r: by_row[r].price)
        dn = sorted((r for r in act if by_row[r].side == -1), key=lambda r: -by_row[r].price)
        snaps[t] = ([by_row[r].price for r in up], [by_row[r].price for r in dn])
        labels[t] = ([tags[(1, src(r))] for r in up], [tags[(-1, src(r))] for r in dn])
    return _Book(levels, sweeps, pierce, snaps, labels)


# --------------------------------------------------------------------------- strategy
@register
class LiquiditySweepReclaim(Strategy):
    id = "liquidity_sweep_reclaim"
    name = "Barrido de liquidez con recuperación"
    summary = ("Opera la vuelta tras una mecha que barre un máximo o mínimo obvio y cierra "
               "de nuevo dentro.")
    description = (
        "Sobre los máximos y mínimos evidentes (swings confirmados, máximos o mínimos "
        "iguales, extremos de la sesión previa) se acumulan stops. Cuando una mecha los "
        "perfora y la vela cierra de vuelta dentro, el movimiento ha fallado: se entra en "
        "contra con el stop más allá del extremo de la mecha y el objetivo en la liquidez "
        "del lado contrario. NO usar en tendencias fuertes, donde cada nivel se barre y el "
        "precio sigue; ni en cascadas de liquidaciones o noticias (velas de varios ATR); ni "
        "en horas muertas o fines de semana, cuando los extremos se barren sin información. "
        "Concepto ICT/SMC: muestra la lectura que hacen muchos traders, no una ventaja "
        "demostrada."
    )
    category = "structure"
    recommended_tfs = ("3m", "5m", "15m", "30m")
    session_based = True
    min_bars = 60
    evidence = "folclore"
    evidence_note = (
        "Descrito por practicantes ICT (pools de liquidez, barrido y reversión) sin "
        "evidencia independiente publicada; emparentado con la ruptura fallida de rangos."
    )
    param_specs = (
        ParamSpec(name="level_source", label="Niveles de liquidez", kind="choice",
                  default="all", choices=SOURCE_CHOICES, choice_labels=SOURCE_LABELS,
                  group="Niveles",
                  description="Qué niveles pueden barrerse: swings, extremos iguales, "
                              "máximo / mínimo de la sesión previa o todos."),
        ParamSpec(name="swing_bars", label="Velas del swing", kind="int", default=5, min=2,
                  max=10, group="Niveles",
                  description="Velas a cada lado para confirmar un swing (se publica esas "
                              "velas después del pivote); más velas = niveles más evidentes."),
        ParamSpec(name="lookback", label="Vida de un swing (velas)", kind="int", default=60,
                  min=10, max=500, group="Niveles", advanced=True,
                  description="Un swing deja de contar como liquidez pasadas estas velas "
                              "desde su pivote."),
        ParamSpec(name="equal_tol_atr", label="Tolerancia extremos iguales (ATR)",
                  kind="float", default=0.1, min=0.0, max=1.0, step=0.05, group="Niveles",
                  advanced=True,
                  description="Dos swings a menos de esta distancia forman máximos / mínimos "
                              "iguales."),
        kit.anchor_param(),
        ParamSpec(name="reclaim_within", label="Velas para recuperar", kind="int", default=1,
                  min=0, max=3, group="Señal",
                  description="Velas extra tras la perforación para cerrar de vuelta dentro "
                              "(0 = la misma vela)."),
        ParamSpec(name="confirm", label="Confirmación", kind="choice", default="none",
                  choices=("none", "delta", "candle"),
                  choice_labels=("Ninguna", "Delta a favor", "Vela de rechazo"),
                  group="Señal",
                  description="Exigir delta de agresión a favor de la reversión (sin datos de "
                              "taker no se exige) o una vela de rechazo."),
        ParamSpec(name="max_range_atr", label="Rango máx. de la vela (ATR)", kind="float",
                  default=3.0, min=0.0, max=10.0, step=0.5, group="Filtros",
                  description="Ignora barridos en velas mayores (cascadas, noticias); 0 "
                              "desactiva."),
        ParamSpec(name="target_mode", label="Objetivo", kind="choice", default="liquidity",
                  choices=("liquidity", "rr"),
                  choice_labels=("Liquidez contraria", "R:R fijo"), group="Gestión",
                  description="Primer nivel de liquidez del lado contrario que pague el R:R "
                              "mínimo, o R:R fijo."),
        ParamSpec(name="rr", label="R:R objetivo", kind="float", default=2.0, min=0.5,
                  max=10.0, step=0.1, group="Gestión",
                  description="T1 en R:R fijo (y respaldo si no hay liquidez contraria útil)."),
        ParamSpec(name="min_rr", label="R:R mínimo del nivel", kind="float", default=1.5,
                  min=0.5, max=5.0, step=0.1, group="Gestión",
                  description="La liquidez contraria solo sirve de objetivo si paga al menos "
                              "esto."),
        ParamSpec(name="stop_pad_atr", label="Margen del stop (ATR)", kind="float",
                  default=0.2, min=0.0, max=2.0, step=0.05, group="Gestión", advanced=True,
                  description="Margen más allá del extremo de la mecha."),
        ParamSpec(name="min_stop_atr", label="Stop mínimo (ATR)", kind="float", default=1.0,
                  min=0.0, max=3.0, step=0.1, group="Gestión", advanced=True,
                  description="Un stop más estrecho se amplía hasta aquí."),
        ParamSpec(name="max_stop_atr", label="Stop máximo (ATR)", kind="float", default=3.0,
                  min=0.5, max=10.0, step=0.1, group="Gestión", advanced=True,
                  description="Un stop más ancho descarta la operación."),
        ParamSpec(name="max_hold_bars", label="Duración máxima (velas)", kind="int",
                  default=36, min=1, max=1000, group="Gestión", advanced=True,
                  description="Salida por tiempo si no se alcanza stop ni objetivo."),
        ParamSpec(name="max_cost_r", label="Coste máximo (R)", kind="float", default=0.35,
                  min=0.05, max=2.0, step=0.05, group="Gestión", advanced=True,
                  description="Por encima de este coste ida y vuelta en R el plan no es viable."),
    )

    def check_params(self, params: Params) -> None:
        if params.get_float("min_stop_atr") > params.get_float("max_stop_atr"):
            raise ValueError("el stop mínimo no puede superar al máximo")

    def warmup_bars(self, params: Params) -> int:
        return max(2 * params.get_int("swing_bars") + 1, ATR_PERIOD + 1) + 1

    def history_bars(self, params: Params, tf_minutes: int) -> int:
        # la sesión previa completa (PDH/PDL) + la actual, y la memoria de los swings: unos
        # extremos iguales viven ``lookback`` velas desde su segundo swing, que puede estar a
        # otras ``lookback`` del primero
        return kit.session_history(tf_minutes, 2, mode=params.get_str("anchor")) + max(
            self.min_bars, self.warmup_bars(params),
            kit.wilder_bars(ATR_PERIOD),
            2 * (params.get_int("lookback") + 2 * params.get_int("swing_bars")))

    def compute(self, df: pd.DataFrame, params: Params, ctx: StrategyContext) -> Analysis:
        p = params
        o, h, lo, c = (df[k] for k in ("open", "high", "low", "close"))
        n = len(df)
        source = p.get_str("level_source")
        anchor_mode = kit.resolve_anchor_mode(p.get_str("anchor"), ctx)
        anchor = kit.session_anchor_for(df.index, ctx, anchor_mode)
        atr = kit.safe_atr(df, ATR_PERIOD)
        with np.errstate(invalid="ignore", divide="ignore"):
            range_atr = (h - lo) / atr
        dr = delta_ratio(df["volume"], df["taker_buy_volume"])
        ref_anchor = kit.session_anchor_for(df.index, ctx, anchor_mode, drop_partial=True)
        prev = prev_session_levels(h, lo, c, ref_anchor,
                                   min_bars=kit.reference_min_bars(ctx.tf_minutes, anchor_mode))
        tags = _tags(anchor_mode)

        births = self._births(df, p, prev, anchor, source)
        last = kit.last_closed_pos(df)
        assert last is not None  # analyze garantiza velas cerradas suficientes
        book = _run_book(
            h.to_numpy(dtype=np.float64), lo.to_numpy(dtype=np.float64),
            c.to_numpy(dtype=np.float64), births, anchor.to_numpy(dtype=bool),
            p.get_int("reclaim_within"), last, tags,
        )
        pins = pin_bar(o, h, lo, c).to_numpy()
        with np.errstate(invalid="ignore", divide="ignore"):
            loc = ((c - lo) / (h - lo)).to_numpy(dtype=np.float64)
        rejection = {
            "long": (pins == 1) | ((c > o).to_numpy(dtype=bool) & (loc >= 2 / 3)),
            "short": (pins == -1) | ((c < o).to_numpy(dtype=bool) & (loc <= 1 / 3)),
        }
        has_delta = bool(dr.notna().any())
        signals, sig_sweeps = self._signals(df, p, ctx, book, atr, range_atr, dr, rejection,
                                            tags)

        notes: list[str] = []
        if p.get_str("confirm") == "delta" and not has_delta:
            notes.append("Sin datos de taker_buy_volume: la confirmación por delta no se "
                         "aplica.")
        if source in ("all", "session") and not bool(np.isfinite(
                prev["prev_high"].to_numpy(dtype=np.float64)).any()):
            notes.append("Aún no hay una sesión previa completa: sin niveles de sesión.")
        if n and not book.levels:
            notes.append("No hay niveles de liquidez confirmados en la ventana.")
        return Analysis(
            overlays=self._overlays(df, p, ctx, book, prev, dr, signals, sig_sweeps, tags,
                                    source),
            panes=(PaneSpec(id="flow", title="Delta de agresión (% del volumen)",
                            ref_lines=(RefLine(value=0.0),)),),
            panel=self._panel(df, p, ctx, last, book, atr, range_atr, dr, prev, tags),
            checklist=self._checklist(p, last, book, c.to_numpy(dtype=np.float64), range_atr,
                                      dr, rejection, tags),
            signals=signals, notes=notes,
        )

    # ------------------------------------------------------------------ levels
    def _births(self, df: pd.DataFrame, p: Params, prev: pd.DataFrame, anchor: pd.Series,
                source: str) -> dict[int, list[Birth]]:
        h, lo, c = df["high"], df["low"], df["close"]
        n_sw, lookback = p.get_int("swing_bars"), p.get_int("lookback")
        out: dict[int, list[Birth]] = {}

        def add(pos: int, birth: Birth) -> None:
            out.setdefault(pos, []).append(birth)

        if source in ("all", "swing"):
            sw = swing_points(h, lo, left=n_sw, right=n_sw)
            for col, side in (("swing_high", 1), ("swing_low", -1)):
                vals = sw[col].to_numpy(dtype=np.float64)
                idx = sw[f"{col}_idx"].to_numpy(dtype=np.int64)
                for t in np.flatnonzero(np.isfinite(vals)).tolist():
                    add(t, (float(vals[t]), side, "swing", int(idx[t]), int(idx[t]) + lookback))
        if source in ("all", "equal"):
            tol = p.get_float("equal_tol_atr")
            for fn, col, side in ((equal_highs, "equal_high", 1), (equal_lows, "equal_low", -1)):
                eq = fn(h, lo, c, left=n_sw, right=n_sw, tolerance_atr=tol,
                        atr_period=ATR_PERIOD, lookback=lookback)
                lvl = eq["level"].to_numpy(dtype=np.float64)
                first = eq["first_idx"].to_numpy(dtype=np.int64)
                second = eq["second_idx"].to_numpy(dtype=np.int64)
                ext = (h if side == 1 else lo).to_numpy(dtype=np.float64)
                for t in np.flatnonzero(eq[col].to_numpy(dtype=bool)).tolist():
                    origin = int(first[t]) if ext[first[t]] == lvl[t] else int(second[t])
                    add(t, (float(lvl[t]), side, "equal", origin, int(second[t]) + lookback))
        if source in ("all", "session"):
            ph = prev["prev_high"].to_numpy(dtype=np.float64)
            pl = prev["prev_low"].to_numpy(dtype=np.float64)
            never = len(df) + 1  # vive hasta el siguiente ancla
            for t in np.flatnonzero(anchor.to_numpy(dtype=bool)).tolist():
                if np.isfinite(ph[t]) and np.isfinite(pl[t]):
                    add(t, (float(ph[t]), 1, "session", t, never))
                    add(t, (float(pl[t]), -1, "session", t, never))
        return out

    # ------------------------------------------------------------------ signals
    def _signals(
        self, df: pd.DataFrame, p: Params, ctx: StrategyContext, book: _Book, atr: pd.Series,
        range_atr: pd.Series, dr: pd.Series, rejection: dict[str, NDArray[np.bool_]],
        tags: dict[tuple[int, str], str],
    ) -> tuple[list[Signal], dict[int, _Sweep]]:
        rules = StopRules(min_atr=p.get_float("min_stop_atr"),
                          max_atr=p.get_float("max_stop_atr"),
                          max_cost_r=p.get_float("max_cost_r"))
        pad, max_rng = p.get_float("stop_pad_atr"), p.get_float("max_range_atr")
        confirm = p.get_str("confirm")
        closed = kit.closed_mask(df)
        sides_at: dict[int, int] = {}
        for sw in book.sweeps:
            sides_at[sw.pos] = sides_at.get(sw.pos, 0) + 1
        dec = ctx.price_decimals
        out: list[Signal] = []
        used: dict[int, _Sweep] = {}
        for sw in book.sweeps:
            pos = sw.pos
            if not closed[pos] or sides_at[pos] > 1:
                continue
            side: Side = "short" if sw.side == 1 else "long"
            a = kit.at(atr, pos)
            if not (np.isfinite(a) and a > 0):
                continue
            if max_rng > 0 and not kit.at(range_atr, pos) <= max_rng:
                continue
            d = kit.at(dr, pos)
            if confirm == "delta" and np.isfinite(d) and not d * sw.side < 0:
                continue
            if confirm == "candle" and not bool(rejection[side][pos]):
                continue
            stop = sw.extreme + sw.side * pad * a
            tag = tags[(sw.side, sw.level.source)]
            reason = (f"Barrido de {tag} {fnum(sw.level.price, dec)} con mecha a "
                      f"{fnum(sw.extreme, dec)} y cierre de vuelta "
                      f"{'por debajo' if side == 'short' else 'por encima'}")
            attempts: list[tuple[float | None, float | None, float | None]] = []
            if p.get_str("target_mode") == "liquidity":
                up, dn = book.snapshots.get(pos, ([], []))
                opposite = dn if side == "short" else up
                attempts += [(lvl, None, p.get_float("min_rr"))
                             for lvl in opposite[:MAX_TARGET_CANDIDATES]]
            attempts.append((None, p.get_float("rr"), None))
            for target, rr, min_rr in attempts:
                res = make_signal(
                    df, pos, ctx, side=side, stop=stop, target=target, rr=rr, min_rr=min_rr,
                    atr=a, rules=rules, max_hold_bars=p.get_int("max_hold_bars"),
                    reason=reason,
                    tags=("sweep", sw.level.source,
                          "liquidity_target" if target is not None else "rr_target"),
                    invalidation=("Se invalida si el precio supera el extremo de la mecha "
                                  "antes de ejecutar: el barrido sería una ruptura aceptada."),
                )
                if isinstance(res, Signal):
                    out.append(res)
                    used[res.bar_time] = sw
                    break
        return out, used

    # ------------------------------------------------------------------ drawing
    def _overlays(
        self, df: pd.DataFrame, p: Params, ctx: StrategyContext, book: _Book,
        prev: pd.DataFrame, dr: pd.Series, signals: list[Signal], sig_sweeps: dict[int, _Sweep],
        tags: dict[tuple[int, str], str], source: str,
    ) -> list[Overlay]:
        times = kit.times_of(df)
        n = len(df)

        def tt(pos: int) -> int:
            return int(times[min(max(pos, 0), n - 1)])

        def seg(lv: _Level, role: Role | None) -> Segment:
            t1 = None if lv.status in ("active", "pending") else tt(lv.end)
            return Segment(t0=tt(lv.origin), t1=t1, price=lv.price,
                           label=tags[(lv.side, lv.source)], role=role)

        highs = [seg(lv, None if lv.status in ("active", "pending") else "muted")
                 for lv in book.levels if lv.side == 1 and lv.status != "swept"]
        lows = [seg(lv, None if lv.status in ("active", "pending") else "muted")
                for lv in book.levels if lv.side == -1 and lv.status != "swept"]
        swept = [Segment(t0=tt(s.level.origin), t1=tt(s.pos), price=s.level.price,
                         label=f"barrido {tags[(s.side, s.level.source)]}", role=None)
                 for s in book.sweeps]
        wicks = [Marker(time=tt(s.extreme_pos), position="above" if s.side == 1 else "below",
                        shape="circle", text="", role="warn", price=s.extreme)
                 for s in book.sweeps]
        stop_zones: list[Zone] = []
        for sig in signals:
            sw = sig_sweeps.get(sig.bar_time)
            if sw is None:
                continue
            end = sw.pos + STOP_ZONE_BARS
            stop_zones.append(Zone(
                t0=sig.bar_time, t1=None if end >= n - 1 else tt(end),
                top=max(sw.extreme, sig.stop), bottom=min(sw.extreme, sig.stop),
                label="stop", role="muted" if not sig.viable else None))
        sweep_pos = {s.pos for s in book.sweeps}
        bar_roles: list[Role | None] = ["warn" if i in sweep_pos else None for i in range(n)]
        show_session = source in ("all", "session")
        s_hi, s_lo = tags[(1, "session")], tags[(-1, "session")]
        return [
            kit.line("prev_high", f"Máximo de la sesión previa ({s_hi})", prev["prev_high"],
                     role="bear", style="dotted", visible=show_session),
            kit.line("prev_low", f"Mínimo de la sesión previa ({s_lo})", prev["prev_low"],
                     role="bull", style="dotted", visible=show_session),
            kit.segments("liquidity_high", "Liquidez sobre máximos", highs, role="bear",
                         style="dashed"),
            kit.segments("liquidity_low", "Liquidez bajo mínimos", lows, role="bull",
                         style="dashed"),
            kit.segments("swept_levels", "Nivel barrido", swept, role="warn"),
            kit.markers("sweep_wicks", "Mecha del barrido", wicks, role="warn"),
            kit.zones("stop_zones", "Zona de stop (mecha + margen)", stop_zones, role="warn"),
            kit.signal_markers(signals),
            kit.histogram("delta", "Delta de la vela (%)", dr * 100, pane="flow",
                          bar_roles=bar_roles, decimals=1),
        ]

    # ------------------------------------------------------------------ panel
    def _panel(
        self, df: pd.DataFrame, p: Params, ctx: StrategyContext, i: int, book: _Book,
        atr: pd.Series, range_atr: pd.Series, dr: pd.Series, prev: pd.DataFrame,
        tags: dict[tuple[int, str], str],
    ) -> list[PanelItem]:
        dec = ctx.price_decimals
        close, a = kit.at(df["close"], i), kit.at(atr, i)
        up, dn = book.snapshots.get(i, ([], []))
        up_l, dn_l = book.labels.get(i, ([], []))

        def nearest(prices: list[float], names: list[str], word: str) -> PanelItem:
            if not prices:
                return kit.item("Liquidez", f"Liquidez {word} más cercana", None, "price",
                                f"sin niveles vivos {word}")
            dist = kit.div(abs(prices[0] - close), a)
            pct = abs(kit.div(prices[0], close) - 1) * 100
            tone: Tone = "warn" if dist <= 0.5 else "neutral"
            return kit.item("Liquidez", f"Liquidez {word} más cercana", prices[0], "price",
                            f"{names[0]} a {fnum(dist)} ATR ({fpct(pct)})", tone)

        items = [
            nearest(up, up_l, "arriba"),
            nearest(dn, dn_l, "abajo"),
            kit.item("Liquidez", "Niveles vivos", len(up) + len(dn), "int",
                     f"{len(up)} sobre máximos · {len(dn)} bajo mínimos"),
        ]
        past = [s for s in book.sweeps if s.pos <= i]
        if past:
            s = past[-1]
            tag = tags[(s.side, s.level.source)]
            ago = i - s.pos
            a_s = kit.at(atr, s.pos)
            depth = kit.div(abs(s.extreme - s.level.price), a_s)
            items += [
                kit.item("Último barrido", "Último barrido",
                         f"{tag} {fnum(s.level.price, dec)}", "text",
                         f"{'liquidez arriba' if s.side == 1 else 'liquidez abajo'} barrida "
                         f"hace {ago} velas ({_SOURCE_NAMES[s.level.source]})",
                         ("bear" if s.side == 1 else "bull") if ago <= 3 else "neutral"),
                kit.item("Último barrido", "Penetración de la mecha", depth, "atr",
                         f"la mecha superó el nivel en {fnum(depth)} ATR"),
            ]
        else:
            items.append(kit.item("Último barrido", "Último barrido", "ninguno", "text",
                                  "sin barridos en la ventana"))
        ra = kit.at(range_atr, i)
        max_rng = p.get_float("max_range_atr")
        d = kit.at(dr, i) * 100
        ph, pl = kit.at(prev["prev_high"], i), kit.at(prev["prev_low"], i)
        items += [
            kit.item("Vela", "Rango de la vela", ra, "atr",
                     "vela extrema: barrido no operable" if max_rng > 0 and ra > max_rng
                     else "rango normal",
                     "warn" if max_rng > 0 and ra > max_rng else "neutral"),
            kit.item("Flujo", "Delta de la vela", d, "pct",
                     f"agresión {'compradora' if d > 0 else 'vendedora'} neta del "
                     f"{fnum(abs(d), 0)} % del volumen" if np.isfinite(d)
                     else "sin datos de taker", kit.tone_of(d)),
            kit.item("Volatilidad", f"ATR({ATR_PERIOD})", a, "price",
                     f"{fpct(kit.div(a, close) * 100, 3)} del precio"),
            kit.item("Sesión", "Rango de la sesión previa",
                     f"{fnum(pl, dec)} – {fnum(ph, dec)}" if np.isfinite(ph) else "—", "text",
                     f"{tags[(1, 'session')]} / {tags[(-1, 'session')]}: precio "
                     f"{'dentro' if pl <= close <= ph else 'fuera'} del rango previo"
                     if np.isfinite(ph) else "aún sin sesión previa completa"),
        ]
        return items

    def _checklist(
        self, p: Params, i: int, book: _Book, close_at: NDArray[np.float64],
        range_atr: pd.Series, dr: pd.Series, rejection: dict[str, NDArray[np.bool_]],
        tags: dict[tuple[int, str], str],
    ) -> list[CheckItem]:
        now = [s for s in book.sweeps if s.pos == i]
        up, dn = book.snapshots.get(i, ([], []))
        if now:
            close_side = now[0].side
        elif book.pierce[0, i] != book.pierce[1, i]:
            close_side = 1 if book.pierce[0, i] else -1
        else:
            # sin perforación clara: vigila el lado cuyo nivel vivo está más cerca
            close = float(close_at[i])
            hi_d = up[0] - close if up else math.inf
            lo_d = close - dn[0] if dn else math.inf
            close_side = 1 if hi_d <= lo_d else -1
        side: Side = "short" if close_side == 1 else "long"
        row = 0 if close_side == 1 else 1
        word = "máximo" if close_side == 1 else "mínimo"
        swept = next((s for s in now if s.side == close_side), None)
        items = [
            kit.check(f"Mecha más allá de un {word} con liquidez", bool(book.pierce[row, i]),
                      f"evaluado para {'cortos' if side == 'short' else 'largos'}"),
            kit.check("Cierre de vuelta dentro del nivel (recuperación)", swept is not None,
                      f"nivel {tags[(swept.side, swept.level.source)]}" if swept else
                      f"hasta {p.get_int('reclaim_within')} velas tras la perforación"),
        ]
        max_rng = p.get_float("max_range_atr")
        if max_rng > 0:
            ra = kit.at(range_atr, i)
            items.append(kit.check(f"Vela no extrema (rango ≤ {fnum(max_rng, 1)} ATR)",
                                   bool(ra <= max_rng), f"rango = {fnum(ra)} ATR"))
        confirm = p.get_str("confirm")
        if confirm == "delta":
            d = kit.at(dr, i)
            items.append(kit.check("Delta a favor de la reversión",
                                   bool(not np.isfinite(d) or d * close_side < 0),
                                   f"delta = {fnum(d * 100, 0)} %" if np.isfinite(d)
                                   else "sin datos de taker: no se exige"))
        elif confirm == "candle":
            items.append(kit.check("Vela de rechazo", bool(rejection[side][i]),
                                   "pin bar o cierre en el tercio extremo"))
        return items


def _tags(anchor_mode: str) -> dict[tuple[int, str], str]:
    hi, lo = _SESSION_TAGS.get(anchor_mode, ("PSH", "PSL"))
    return {(1, "swing"): "SH", (-1, "swing"): "SL", (1, "equal"): "EQH",
            (-1, "equal"): "EQL", (1, "session"): hi, (-1, "session"): lo}
