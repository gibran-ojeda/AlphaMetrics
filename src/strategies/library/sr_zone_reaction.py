"""T16 — Reacción en zonas de soporte / resistencia (swings agrupados) y números redondos.

Niveles CAUSALES. ``structure.sr_levels`` es una foto tomada con todas las velas que
recibe (ATR de la última vela, swings confirmados hasta ella), así que llamarlo sobre el
frame completo usaría niveles del futuro para señales pasadas. Aquí se usa
``structure.sr_levels_causal``: los niveles se recalculan en cada vela ``c`` en la que se
confirma un swing nuevo (solo entonces cambia el conjunto de toques), con exactamente la
regla de ``sr_levels`` y solo datos ``<= c``. Esa foto rige hasta la siguiente
confirmación; en cada ``c`` coincide con ``sr_levels(df[: c + 1])``. Números redondos
(``structure.auto_round_step``, paso mayor según el precio de ``c``): con
``round_mode="confluence"`` un redondo dentro de la tolerancia suma un toque al nivel;
con ``"level"`` además son niveles por sí mismos.

Reglas (largo en soporte; el corto es el espejo en resistencia), al cierre de ``t``:

1. Hay un nivel vigente con ``>= min_touches`` toques por debajo del cierre.
2. Primer toque: ``low <= nivel + tolerancia`` y la vela previa aún no tocaba la zona
   (``low[t-1] > nivel + tolerancia``): evita repetir señales mientras el precio se
   arrastra por el nivel.
3. Cierra de vuelta por encima del nivel con vela de rechazo (pin bar alcista, o vela
   alcista que cierra en su tercio superior), si ``require_rejection``.

Si varios niveles cumplen, el de más toques. Sin repetición del mismo lado en 3 velas.
Entrada a mercado. Stop bajo ``min(low, nivel − tolerancia)`` − ``stop_pad_atr`` ATR, en
``[min_stop_atr, max_stop_atr]``. Objetivo: el siguiente nivel por encima que pague
``min_rr`` (modo ``level``) o ``rr`` R.
"""
from __future__ import annotations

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
    auto_round_step,
    nearest_round,
    round_levels,
    sr_levels_causal,
    swing_points,
)

ATR_PERIOD = 14
COOLDOWN_BARS = 3
MAX_TARGET_CANDIDATES = 6
ROUND_AROUND = 3   # redondos a cada lado del precio en modo "level"
ROUND_DRAWN = 4    # redondos dibujados a cada lado del último cierre


@dataclass(frozen=True)
class Snapshot:
    """Levels known from bar ``pos`` on (until the next snapshot)."""

    pos: int
    prices: NDArray[np.float64]    # ascendentes
    touches: NDArray[np.int64]     # swings del grupo (+1 por confluencia con un redondo)
    first: NDArray[np.int64]       # primer pivote del grupo (-1 en redondos puros)
    is_round: NDArray[np.bool_]
    tol: float
    step: float


@dataclass
class _Run:
    """A drawn level while consecutive snapshots keep it (mutable)."""

    price: float
    start: int
    touches: int
    latest: float


def causal_levels(
    high: NDArray[np.float64], low: NDArray[np.float64], close: NDArray[np.float64],
    atr: NDArray[np.float64], *, left: int, right: int, tolerance_atr: float,
    min_touches: int, lookback: int, round_mode: str = "off",
) -> list[Snapshot]:
    """S/R levels as they could be known at each swing confirmation bar (causal).

    Swing clusters from :func:`structure.sr_levels_causal` (Wilder ATR
    ``ATR_PERIOD``, the same as ``atr``); round numbers added on top per ``round_mode``.
    """
    rounds = round_mode != "off"
    tbl = sr_levels_causal(pd.Series(high), pd.Series(low), pd.Series(close), left=left,
                           right=right, tolerance_atr=tolerance_atr,
                           min_touches=1 if rounds else min_touches, lookback=lookback,
                           atr_period=ATR_PERIOD)
    t_asof = tbl["asof"].to_numpy(dtype=np.int64)
    t_price = tbl["price"].to_numpy(dtype=np.float64)
    t_touch = tbl["n_touches"].to_numpy(dtype=np.int64)
    t_first = tbl["first_touch"].to_numpy(dtype=np.int64)
    sw = swing_points(pd.Series(high), pd.Series(low), left=left, right=right)
    conf = np.flatnonzero((sw["swing_high_idx"].to_numpy(dtype=np.int64) >= 0)
                          | (sw["swing_low_idx"].to_numpy(dtype=np.int64) >= 0))
    out: list[Snapshot] = []
    for c in conf.tolist():
        a = float(atr[c])
        if not np.isfinite(a):
            continue
        tol = tolerance_atr * a
        step = auto_round_step(float(close[c])).major if np.isfinite(close[c]) else np.nan
        lo_i, hi_i = np.searchsorted(t_asof, [c, c + 1])
        lv: list[float] = []
        tc: list[int] = []
        fp: list[int] = []
        for j in range(int(lo_i), int(hi_i)):
            price, touches = float(t_price[j]), int(t_touch[j])
            if rounds and np.isfinite(step):
                touches += int(abs(float(nearest_round(price, step)) - price) <= tol)
            if touches >= min_touches:
                lv.append(price)
                tc.append(touches)
                fp.append(int(t_first[j]))
        rnd = np.zeros(len(lv), dtype=bool)
        if round_mode == "level" and np.isfinite(step):
            for r in round_levels(float(close[c]), step, n=ROUND_AROUND):
                if all(abs(r - x) > tol for x in lv):
                    lv.append(r)
                    tc.append(0)
                    fp.append(-1)
            rnd = np.array([t == 0 for t in tc], dtype=bool)
        srt = np.argsort(np.asarray(lv, dtype=np.float64), kind="stable")
        out.append(Snapshot(
            pos=int(c), prices=np.asarray(lv, dtype=np.float64)[srt],
            touches=np.asarray(tc, dtype=np.int64)[srt],
            first=np.asarray(fp, dtype=np.int64)[srt], is_round=rnd[srt], tol=tol, step=step,
        ))
    return out


@register
class SrZoneReaction(Strategy):
    id = "sr_zone_reaction"
    name = "Reacción en soporte / resistencia"
    summary = ("Opera el rechazo en zonas de swings agrupados con varios toques, con números "
               "redondos como confluencia.")
    description = (
        "Los precios donde el mercado ya giró varias veces (swings agrupados dentro de una "
        "tolerancia en ATR) y los números redondos concentran órdenes. Cuando una vela toca "
        "la zona y cierra de vuelta con una mecha de rechazo, se entra a favor del rechazo "
        "con el stop al otro lado de la zona y el objetivo en el siguiente nivel. Los niveles "
        "se reconstruyen de forma causal con cada swing confirmado. NO usar en tendencias "
        "fuertes o tras noticias (los niveles se perforan), cuando hay tantos niveles que "
        "siempre hay uno cerca, ni con stops pequeños en 1m-3m, donde las comisiones "
        "dominan; los números redondos pueden actuar de imán y perforarse."
    )
    category = "structure"
    recommended_tfs = ("5m", "15m", "30m", "1h")
    min_bars = 60
    evidence = "folclore"
    evidence_note = (
        "Sin fuente específica abierta en la investigación; hay literatura de FX sobre "
        "órdenes agrupadas en números redondos (Osler) que no se ha verificado aquí."
    )
    param_specs = (
        ParamSpec(name="swing_bars", label="Velas del swing", kind="int", default=3, min=2,
                  max=10, group="Niveles",
                  description="Velas a cada lado para confirmar un swing (un toque)."),
        ParamSpec(name="tolerance_atr", label="Ancho de zona (ATR)", kind="float",
                  default=0.25, min=0.05, max=2.0, step=0.05, group="Niveles",
                  description="Swings a menos de esta distancia forman un nivel; también es "
                              "la tolerancia del toque."),
        ParamSpec(name="min_touches", label="Toques mínimos", kind="int", default=3, min=2,
                  max=10, group="Niveles",
                  description="Swings necesarios para que un grupo cuente como nivel."),
        ParamSpec(name="lookback", label="Memoria (velas)", kind="int", default=300, min=50,
                  max=2000, group="Niveles", advanced=True,
                  description="Solo cuentan swings con pivote en estas últimas velas."),
        ParamSpec(name="round_mode", label="Números redondos", kind="choice",
                  default="confluence", choices=("confluence", "level", "off"),
                  choice_labels=("Suman un toque", "También son niveles", "No usar"),
                  group="Niveles",
                  description="Papel de los múltiplos del paso redondo (1000 en BTC, 50 en "
                              "oro...)."),
        ParamSpec(name="require_rejection", label="Exigir vela de rechazo", kind="bool",
                  default=True, group="Señal",
                  description="Pin bar o vela que cierra en su tercio extremo a favor."),
        ParamSpec(name="stop_pad_atr", label="Margen del stop (ATR)", kind="float",
                  default=0.3, min=0.0, max=2.0, step=0.05, group="Gestión", advanced=True,
                  description="Margen más allá de la zona o de la mecha."),
        ParamSpec(name="min_stop_atr", label="Stop mínimo (ATR)", kind="float", default=1.0,
                  min=0.0, max=3.0, step=0.1, group="Gestión", advanced=True,
                  description="Un stop más estrecho se amplía hasta aquí."),
        ParamSpec(name="max_stop_atr", label="Stop máximo (ATR)", kind="float", default=3.0,
                  min=0.5, max=10.0, step=0.1, group="Gestión", advanced=True,
                  description="Un stop más ancho descarta la operación."),
        ParamSpec(name="target_mode", label="Objetivo", kind="choice", default="level",
                  choices=("level", "rr"), choice_labels=("Siguiente nivel", "R:R fijo"),
                  group="Gestión",
                  description="Siguiente nivel que pague el R:R mínimo, o R:R fijo."),
        ParamSpec(name="rr", label="R:R objetivo", kind="float", default=2.0, min=0.5,
                  max=10.0, step=0.1, group="Gestión",
                  description="T1 en R:R fijo (y respaldo si no hay nivel útil)."),
        ParamSpec(name="min_rr", label="R:R mínimo del nivel", kind="float", default=1.5,
                  min=0.5, max=5.0, step=0.1, group="Gestión",
                  description="Un nivel solo sirve de objetivo si paga al menos esto."),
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
        return max(4 * params.get_int("swing_bars") + 2, ATR_PERIOD + 1) + 1

    def history_bars(self, params: Params, tf_minutes: int) -> int:
        """La memoria de los niveles (``lookback`` velas de pivotes) más un margen.

        El margen cubre que los niveles se fijan en la última confirmación de un swing (varias
        velas antes de la señal), las velas a la izquierda del primer pivote y la cadena del
        enfriamiento.
        """
        return max(params.get_int("lookback"), kit.wilder_bars(ATR_PERIOD)) + max(
            self.min_bars, 8 * params.get_int("swing_bars"))

    def compute(self, df: pd.DataFrame, params: Params, ctx: StrategyContext) -> Analysis:
        p = params
        o, h, lo, c = (df[k] for k in ("open", "high", "low", "close"))
        n = len(df)
        atr = kit.safe_atr(df, ATR_PERIOD)
        hv, lv, cv = (s.to_numpy(dtype=np.float64) for s in (h, lo, c))
        av = atr.to_numpy(dtype=np.float64)
        n_sw = p.get_int("swing_bars")
        snaps = causal_levels(hv, lv, cv, av, left=n_sw, right=n_sw,
                              tolerance_atr=p.get_float("tolerance_atr"),
                              min_touches=p.get_int("min_touches"),
                              lookback=p.get_int("lookback"), round_mode=p.get_str("round_mode"))
        snap_pos = np.array([s.pos for s in snaps], dtype=np.int64)
        which = np.searchsorted(snap_pos, np.arange(n), side="right") - 1  # -1 = sin foto
        pins = pin_bar(o, h, lo, c).to_numpy()
        with np.errstate(invalid="ignore", divide="ignore"):
            loc = ((c - lo) / (h - lo)).to_numpy(dtype=np.float64)
        rejection = {
            "long": (pins == 1) | ((c > o).to_numpy(dtype=bool) & (loc >= 2 / 3)),
            "short": (pins == -1) | ((c < o).to_numpy(dtype=bool) & (loc <= 1 / 3)),
        }
        sup_d, res_d, sup_i, res_i = _distances(cv, av, snaps, which)
        signals = self._signals(df, p, ctx, snaps, which, atr, rejection)

        last = kit.last_closed_pos(df)
        assert last is not None  # analyze garantiza velas cerradas suficientes
        notes: list[str] = []
        if not snaps or not any(s.prices.size for s in snaps):
            notes.append(f"Ningún grupo de swings llega a {p.get_int('min_touches')} toques "
                         "en la ventana: no hay niveles.")
        return Analysis(
            overlays=self._overlays(df, p, ctx, snaps, which, sup_d, res_d, signals),
            panes=(PaneSpec(id="distance", title="Distancia al nivel más cercano (ATR)",
                            ref_lines=(RefLine(value=p.get_float("tolerance_atr"),
                                               label="toque", role="warn"),
                                       RefLine(value=0.0))),),
            panel=self._panel(df, p, ctx, last, snaps, which, atr, sup_i, res_i, pins, loc),
            checklist=self._checklist(df, p, last, snaps, which, rejection, sup_i, res_i),
            signals=signals, notes=notes,
        )

    # ------------------------------------------------------------------ signals
    def _signals(
        self, df: pd.DataFrame, p: Params, ctx: StrategyContext, snaps: list[Snapshot],
        which: NDArray[np.int64], atr: pd.Series, rejection: dict[str, NDArray[np.bool_]],
    ) -> list[Signal]:
        rules = StopRules(min_atr=p.get_float("min_stop_atr"),
                          max_atr=p.get_float("max_stop_atr"),
                          max_cost_r=p.get_float("max_cost_r"))
        pad = p.get_float("stop_pad_atr")
        need_rej = p.get_bool("require_rejection")
        closed = kit.closed_mask(df)
        h = df["high"].to_numpy(dtype=np.float64)
        lo = df["low"].to_numpy(dtype=np.float64)
        c = df["close"].to_numpy(dtype=np.float64)
        dec = ctx.price_decimals
        out: list[Signal] = []
        last_pos: dict[Side, int] = {"long": -10**9, "short": -10**9}
        for t in range(1, len(df)):
            k = int(which[t])
            if k < 0 or not closed[t] or snaps[k].prices.size == 0:
                continue
            snap = snaps[k]
            tol = snap.tol
            for side in ("long", "short"):
                if t - last_pos[side] <= COOLDOWN_BARS or (need_rej and not rejection[side][t]):
                    continue
                L = snap.prices
                # primer toque: la vela previa no tocaba la zona (llega desde fuera)
                if side == "long":
                    ok = (L <= c[t]) & (lo[t] <= L + tol) & (lo[t - 1] > L + tol)
                else:
                    ok = (L >= c[t]) & (h[t] >= L - tol) & (h[t - 1] < L - tol)
                cand = np.flatnonzero(ok)
                if cand.size == 0:
                    continue
                ext = lo[t] if side == "long" else h[t]
                j = int(max(cand.tolist(), key=lambda q: (snap.touches[q], -abs(L[q] - ext))))
                a = kit.at(atr, t)
                level = float(L[j])
                if side == "long":
                    stop = min(lo[t], level - tol) - pad * a
                    beyond = L[L > c[t]]
                else:
                    stop = max(h[t], level + tol) + pad * a
                    beyond = L[L < c[t]][::-1]
                kind = "redondo" if snap.is_round[j] else f"{snap.touches[j]} toques"
                word = "soporte" if side == "long" else "resistencia"
                reason = (f"Rechazo en {word} {fnum(level, dec)} ({kind}) con cierre de vuelta")
                attempts: list[tuple[float | None, float | None, float | None]] = []
                if p.get_str("target_mode") == "level":
                    attempts += [(float(x), None, p.get_float("min_rr"))
                                 for x in beyond[:MAX_TARGET_CANDIDATES]]
                attempts.append((None, p.get_float("rr"), None))
                for target, rr, min_rr in attempts:
                    res = make_signal(
                        df, t, ctx, side=side, stop=stop, target=target, rr=rr, min_rr=min_rr,
                        atr=a, rules=rules, max_hold_bars=p.get_int("max_hold_bars"),
                        reason=reason,
                        tags=("sr", "round" if snap.is_round[j] else "swing_cluster",
                              "level_target" if target is not None else "rr_target"),
                        invalidation=(f"Se invalida si una vela cierra al otro lado del {word} "
                                      "antes de ejecutar."),
                    )
                    if isinstance(res, Signal):
                        out.append(res)
                        last_pos[side] = t
                        break
        return out

    # ------------------------------------------------------------------ drawing
    def _overlays(
        self, df: pd.DataFrame, p: Params, ctx: StrategyContext, snaps: list[Snapshot],
        which: NDArray[np.int64], sup_d: NDArray[np.float64], res_d: NDArray[np.float64],
        signals: list[Signal],
    ) -> list[Overlay]:
        times = kit.times_of(df)
        n = len(df)
        dec = ctx.price_decimals
        last_close = float(df["close"].iat[-1])
        # Segmentos: un nivel sigue siendo el mismo mientras cada foto nueva conserva un
        # nivel a menos de media tolerancia de su precio dibujado (la media del grupo se
        # mueve un poco al entrar o caducar toques, o al cambiar el ATR).
        runs: list[_Run] = []
        items: list[Segment] = []
        for snap in snaps:
            new = [(float(x), int(tc)) for x, tc, r in
                   zip(snap.prices, snap.touches, snap.is_round, strict=True) if not r]
            half = snap.tol / 2
            used: set[int] = set()
            kept: list[_Run] = []
            for run in runs:
                near = [j for j, (x, _) in enumerate(new)
                        if j not in used and abs(x - run.price) <= half]
                if near:
                    j = min(near, key=lambda q: abs(new[q][0] - run.price))
                    used.add(j)
                    run.latest, run.touches = new[j][0], max(run.touches, new[j][1])
                    kept.append(run)
                else:
                    items.append(Segment(t0=int(times[run.start]), t1=int(times[snap.pos - 1]),
                                         price=run.price, label=f"{run.touches} toques",
                                         role="muted"))
            kept += [_Run(price=x, start=snap.pos, touches=tc, latest=x)
                     for j, (x, tc) in enumerate(new) if j not in used]
            runs = kept
        for run in runs:
            role: Role = "bull" if run.latest <= last_close else "bear"
            items.append(Segment(t0=int(times[run.start]), t1=None, price=run.latest,
                                 label=f"{run.touches} toques", role=role))
        items.sort(key=lambda s: (s.t0, s.price))
        active_zones: list[Zone] = []
        last_snap = snaps[int(which[-1])] if n and which[-1] >= 0 else None
        if last_snap is not None:
            half = last_snap.tol / 2
            for x, first, rnd in zip(last_snap.prices, last_snap.first, last_snap.is_round,
                                     strict=True):
                if rnd:
                    continue
                zrole: Role = "bull" if x <= last_close else "bear"
                active_zones.append(Zone(t0=int(times[max(int(first), 0)]), t1=None,
                                         top=float(x) + half, bottom=float(x) - half,
                                         label="soporte" if zrole == "bull" else "resistencia",
                                         role=zrole))
        step = auto_round_step(last_close).major if np.isfinite(last_close) else np.nan
        round_items = [
            Segment(t0=int(times[0]), t1=None, price=r, label=fnum(r, 0 if step >= 1 else dec),
                    role=None)
            for r in (round_levels(last_close, step, n=ROUND_DRAWN) if np.isfinite(step)
                      else [])
        ]
        return [
            kit.zones("sr_zones", "Zonas S/R vigentes", active_zones, role="neutral"),
            kit.segments("sr_levels", "Niveles S/R (nº de toques)", items, role="neutral"),
            kit.segments("round_levels", f"Números redondos (paso {fnum(step, 0)})",
                         round_items, role="muted", style="dotted",
                         visible=p.get_str("round_mode") != "off"),
            kit.signal_markers(signals),
            kit.line("support_distance", "Distancia al soporte (ATR)", sup_d,
                     pane="distance", role="bull", decimals=2),
            kit.line("resistance_distance", "Distancia a la resistencia (ATR)", res_d,
                     pane="distance", role="bear", decimals=2),
        ]

    # ------------------------------------------------------------------ panel
    def _panel(
        self, df: pd.DataFrame, p: Params, ctx: StrategyContext, i: int,
        snaps: list[Snapshot], which: NDArray[np.int64], atr: pd.Series,
        sup_i: NDArray[np.int64], res_i: NDArray[np.int64], pins: NDArray[np.int8],
        loc: NDArray[np.float64],
    ) -> list[PanelItem]:
        close, a = kit.at(df["close"], i), kit.at(atr, i)
        k = int(which[i])
        snap = snaps[k] if k >= 0 else None

        def level_item(j: int, word: str, gender: str) -> PanelItem:
            if snap is None or j < 0:
                return kit.item("Niveles", f"{word.capitalize()} más cercan{gender}", None,
                                "price", f"sin {word} vigente")
            price = float(snap.prices[j])
            dist = kit.div(abs(price - close), a)
            kind = "número redondo" if snap.is_round[j] else f"{snap.touches[j]} toques"
            tone: Tone = "warn" if dist <= p.get_float("tolerance_atr") else "neutral"
            return kit.item("Niveles", f"{word.capitalize()} más cercan{gender}", price,
                            "price", f"{kind}, a {fnum(dist)} ATR", tone)

        n_sup = int((snap.prices <= close).sum()) if snap is not None else 0
        n_res = int((snap.prices > close).sum()) if snap is not None else 0
        tol = snap.tol if snap is not None else np.nan
        step = auto_round_step(close).major if np.isfinite(close) and close > 0 else np.nan
        near_r = float(nearest_round(close, step)) if np.isfinite(step) else np.nan
        pin = int(pins[i])
        rej = ("pin bar alcista" if pin == 1 else "pin bar bajista" if pin == -1 else
               "cierre en el tercio superior" if loc[i] >= 2 / 3 else
               "cierre en el tercio inferior" if loc[i] <= 1 / 3 else "sin rechazo")
        items = [
            level_item(int(sup_i[i]), "soporte", "o"),
            level_item(int(res_i[i]), "resistencia", "a"),
            kit.item("Niveles", "Niveles vigentes", n_sup + n_res, "int",
                     f"{n_sup} soportes · {n_res} resistencias"
                     + (" (demasiados: siempre habrá uno cerca)" if n_sup + n_res > 12 else ""),
                     "warn" if n_sup + n_res > 12 else "neutral"),
            kit.item("Niveles", "Ancho de zona", tol, "price",
                     f"{fnum(p.get_float('tolerance_atr'))} ATR del swing que actualizó los "
                     f"niveles hace {i - snap.pos} velas" if snap is not None
                     else "aún sin swings confirmados"),
            kit.item("Redondos", "Paso redondo", step, "price",
                     "múltiplos psicológicos según la magnitud del precio"),
            kit.item("Redondos", "Redondo más cercano", near_r, "price",
                     f"a {fnum(kit.div(abs(near_r - close), a))} ATR "
                     f"({fpct((kit.div(near_r, close) - 1) * 100)})"),
            kit.item("Vela", "Lectura de la vela", rej, "text",
                     f"cierre al {fnum(loc[i] * 100, 0)} % del rango" if np.isfinite(loc[i])
                     else "vela sin rango",
                     "bull" if pin == 1 or loc[i] >= 2 / 3 else
                     "bear" if pin == -1 or loc[i] <= 1 / 3 else "neutral"),
            kit.item("Volatilidad", f"ATR({ATR_PERIOD})", a, "price",
                     f"{fpct(kit.div(a, close) * 100, 3)} del precio"),
        ]
        return items

    def _checklist(
        self, df: pd.DataFrame, p: Params, i: int, snaps: list[Snapshot],
        which: NDArray[np.int64], rejection: dict[str, NDArray[np.bool_]],
        sup_i: NDArray[np.int64], res_i: NDArray[np.int64],
    ) -> list[CheckItem]:
        c = df["close"].to_numpy(dtype=np.float64)
        h = df["high"].to_numpy(dtype=np.float64)
        lo = df["low"].to_numpy(dtype=np.float64)
        k = int(which[i])
        snap = snaps[k] if k >= 0 else None
        js, jr = int(sup_i[i]), int(res_i[i])
        d_s = c[i] - snap.prices[js] if snap is not None and js >= 0 else np.inf
        d_r = snap.prices[jr] - c[i] if snap is not None and jr >= 0 else np.inf
        side: Side = "long" if d_s <= d_r else "short"
        j = js if side == "long" else jr
        has = snap is not None and j >= 0
        level = float(snap.prices[j]) if snap is not None and has else np.nan
        tol = snap.tol if snap is not None else np.nan
        word = "soporte" if side == "long" else "resistencia"
        if side == "long":
            touch = has and lo[i] <= level + tol and lo[i - 1] > level + tol
            back = has and c[i] >= level
        else:
            touch = has and h[i] >= level - tol and h[i - 1] < level - tol
            back = has and c[i] <= level
        items = [
            kit.check(f"{word.capitalize()} con ≥ {p.get_int('min_touches')} toques", has,
                      f"{fnum(level)} ({snap.touches[j] if snap is not None and has else 0} "
                      "toques)" if has else "no hay nivel vigente de este lado"),
            kit.check(f"Primer toque de la zona (± {fnum(p.get_float('tolerance_atr'))} ATR)",
                      bool(touch), f"evaluado para {'largos' if side == 'long' else 'cortos'}; "
                      "la vela previa no la tocaba"),
            kit.check(f"Cierre de vuelta {'sobre' if side == 'long' else 'bajo'} el nivel",
                      bool(back)),
        ]
        if p.get_bool("require_rejection"):
            items.append(kit.check("Vela de rechazo", bool(rejection[side][i]),
                                   "pin bar o cierre en el tercio extremo a favor"))
        return items


def _distances(
    close: NDArray[np.float64], atr: NDArray[np.float64], snaps: list[Snapshot],
    which: NDArray[np.int64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.int64], NDArray[np.int64]]:
    """Per bar: distance (ATR) and index of the nearest support / resistance in force."""
    n = len(close)
    sup_d = np.full(n, np.nan)
    res_d = np.full(n, np.nan)
    sup_i = np.full(n, -1, dtype=np.int64)
    res_i = np.full(n, -1, dtype=np.int64)
    for t in range(n):
        k = int(which[t])
        if k < 0 or not np.isfinite(close[t]):
            continue
        L = snaps[k].prices
        if L.size == 0:
            continue
        pos = int(np.searchsorted(L, close[t], side="right"))
        a = atr[t] if np.isfinite(atr[t]) and atr[t] > 0 else np.nan
        if pos > 0:
            sup_i[t] = pos - 1
            sup_d[t] = (close[t] - L[pos - 1]) / a
        if pos < L.size:
            res_i[t] = pos
            res_d[t] = (L[pos] - close[t]) / a
    return sup_d, res_d, sup_i, res_i
