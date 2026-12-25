"""T15 — Rebote en pivotes de sesión (clásicos, Fibonacci o Camarilla) con vela de rechazo.

Los pivotes se calculan con el máximo, mínimo y cierre de la sesión previa completa
(``structure.pivot_points``; sesión = ancla del kit: día UTC en cripto, Londres en metales)
y son constantes durante la sesión actual. Reglas (largo; el corto es el espejo),
evaluadas al cierre de la vela ``t``:

1. Pivotes disponibles (hace falta una sesión previa completa).
2. Toque: el mínimo de la vela llega a ``touch_atr`` ATR del nivel de soporte (S1 y,
   opcionalmente, S2; en Camarilla, L3) y la vela cierra de nuevo por encima de él.
3. Rechazo: la vela es una pin bar alcista o una envolvente alcista (``candle``).
4. Sesgo respecto al pivote central (``bias``): el rebote va hacia PP (entrada bajo PP en
   largos) o, en modo 'apertura', la sesión abrió del lado del trade.
5. Opcional: ADX(14) ``< adx_max`` (reversión solo sin tendencia fuerte).

Entrada a mercado al cierre. Stop más allá del extremo de la vela / del nivel menos
``stop_pad_atr`` ATR (o más allá del siguiente nivel exterior, ``stop_mode``). T1 = el
primer pivote por encima de la entrada que da al menos ``min_rr`` (normalmente PP); T2 =
el siguiente. En Camarilla solo se implementa la reversión en H3 / L3; la ruptura en H4 /
L4 no se opera (los niveles sí se dibujan).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from candles import engulfing, pin_bar
from sessions import bars_since_anchor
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
)
from structure import pivot_points, prev_session_levels

ADX_PERIOD = 14
ATR_PERIOD = 14
GAP_MINUTES = 6 * 60  # solo un cierre real de mercado reinicia la sesión de pivotes

LADDER: dict[str, tuple[str, ...]] = {
    "classic": ("s3", "s2", "s1", "pp", "r1", "r2", "r3"),
    "fibonacci": ("s3", "s2", "s1", "pp", "r1", "r2", "r3"),
    "camarilla": ("s4", "s3", "s2", "s1", "pp", "r1", "r2", "r3", "r4"),
}
METHOD_NAMES = {"classic": "clásicos", "fibonacci": "Fibonacci", "camarilla": "Camarilla"}


def level_label(method: str, key: str) -> str:
    """``s1`` → ``S1`` (``L1`` / ``H1`` en Camarilla); ``pp`` → ``PP``."""
    if key == "pp":
        return "PP"
    if method == "camarilla":
        return ("L" if key[0] == "s" else "H") + key[1:]
    return key.upper()


def trade_levels(method: str, side: Side, use_second: bool) -> tuple[str, ...]:
    """Niveles que se operan, del más exterior al más cercano al precio."""
    if method == "camarilla":
        return ("s3",) if side == "long" else ("r3",)
    first, second = ("s1", "s2") if side == "long" else ("r1", "r2")
    return (second, first) if use_second else (first,)


@register
class PivotBounce(Strategy):
    id = "pivot_bounce"
    name = "Rebote en pivotes de sesión"
    summary = "Compra rebotes en S1/S2 y vende en R1/R2 de los pivotes de la sesión previa, con vela de rechazo."
    description = (
        "Los pivotes (clásicos, Fibonacci o Camarilla) se calculan con el máximo, mínimo y "
        "cierre de la sesión previa y funcionan como soportes y resistencias que mucha "
        "gente vigila. Se entra cuando una vela toca S1/S2 (largos) o R1/R2 (cortos), "
        "cierra de vuelta del lado correcto y es una pin bar o una envolvente, con el "
        "pivote central como sesgo: el objetivo es el siguiente pivote (normalmente PP). "
        "En modo Camarilla se opera la reversión en H3/L3. NO usar con niveles muy "
        "juntos (ruido), tras una sesión previa anómala (día de noticia: los niveles "
        "salen distorsionados), en días de tendencia fuerte ni en las primeras horas "
        "tras un hueco de datos. Las probabilidades que circulan sobre H3/L3 no están "
        "verificadas."
    )
    category = "structure"
    recommended_tfs = ("5m", "15m", "30m")
    session_based = True
    min_bars = 60
    evidence = "folclore"
    evidence_note = (
        "Fórmulas documentadas (StockCharts, comunidad Camarilla) pero sin evidencia "
        "empírica abierta sobre su capacidad de predicción."
    )
    param_specs = (
        kit.anchor_param(),
        ParamSpec(name="method", label="Tipo de pivotes", kind="choice", default="classic",
                  choices=("classic", "fibonacci", "camarilla"),
                  choice_labels=("Clásicos (floor trader)", "Fibonacci", "Camarilla"),
                  group="Pivotes",
                  description="Clásicos y Fibonacci operan S1/S2 y R1/R2; Camarilla opera "
                              "la reversión en L3/H3."),
        ParamSpec(name="use_second", label="Incluir S2 / R2", kind="bool", default=True,
                  group="Pivotes",
                  description="Además de S1 / R1 opera el segundo nivel (no aplica a Camarilla)."),
        ParamSpec(name="touch_atr", label="Tolerancia del toque (ATR)", kind="float",
                  default=0.15, min=0.0, max=1.0, step=0.05, group="Señal",
                  description="La vela debe llegar a esta distancia del nivel (en ATR) o "
                              "traspasarlo, y cerrar de vuelta del lado correcto."),
        ParamSpec(name="candle", label="Vela de rechazo", kind="choice", default="any",
                  choices=("any", "pin", "engulfing"),
                  choice_labels=("Pin bar o envolvente", "Solo pin bar", "Solo envolvente"),
                  group="Señal", description="Patrón exigido en la vela del toque."),
        ParamSpec(name="bias", label="Sesgo con el pivote central", kind="choice",
                  default="side", choices=("none", "side", "open"),
                  choice_labels=("Sin sesgo", "Rebote hacia PP", "Apertura de sesión del lado"),
                  group="Señal",
                  description="'Rebote hacia PP': el largo entra bajo PP y el corto sobre PP. "
                              "'Apertura': la sesión abrió del mismo lado de PP que el trade."),
        ParamSpec(name="adx_max", label="ADX máximo", kind="float", default=25.0, min=0.0,
                  max=60.0, step=1.0, group="Filtros",
                  description="Solo con ADX(14) por debajo: evita fadear tendencias muy "
                              "fuertes (25 es 'fuerte'; 35 deja pasar casi todo salvo "
                              "días de impulso); 0 desactiva."),
        ParamSpec(name="cooldown_bars", label="Enfriamiento (velas)", kind="int", default=0,
                  min=0, max=100, group="Filtros", advanced=True,
                  description="No repite señal del mismo lado durante estas velas."),
        ParamSpec(name="stop_mode", label="Stop", kind="choice", default="wick",
                  choices=("wick", "outer"),
                  choice_labels=("Más allá del extremo / nivel", "Más allá del nivel exterior"),
                  group="Gestión",
                  description="Referencia del stop: extremo de la vela y nivel, o el "
                              "siguiente nivel hacia fuera (S2 / L4...)."),
        ParamSpec(name="stop_pad_atr", label="Margen del stop (ATR)", kind="float",
                  default=0.25, min=0.0, max=2.0, step=0.05, group="Gestión", advanced=True,
                  description="Colchón más allá de la referencia estructural."),
        ParamSpec(name="min_stop_atr", label="Stop mínimo (ATR)", kind="float", default=0.5,
                  min=0.0, max=3.0, step=0.1, group="Gestión", advanced=True,
                  description="Un stop más estrecho se amplía hasta aquí."),
        ParamSpec(name="max_stop_atr", label="Stop máximo (ATR)", kind="float", default=3.0,
                  min=0.5, max=10.0, step=0.1, group="Gestión", advanced=True,
                  description="Un stop más ancho descarta la operación."),
        ParamSpec(name="min_rr", label="R:R mínimo a T1", kind="float", default=1.0,
                  min=0.0, max=5.0, step=0.1, group="Gestión",
                  description="T1 es el primer pivote que ofrece al menos este R:R; si "
                              "ninguno lo ofrece no hay señal."),
        ParamSpec(name="max_hold_bars", label="Duración máxima (velas)", kind="int",
                  default=24, min=1, max=1000, group="Gestión", advanced=True,
                  description="Salida por tiempo si no se alcanza stop ni objetivo."),
        ParamSpec(name="max_cost_r", label="Coste máximo (R)", kind="float", default=0.35,
                  min=0.05, max=2.0, step=0.05, group="Gestión", advanced=True,
                  description="Por encima de este coste ida y vuelta en R el plan no es viable."),
    )

    def check_params(self, params: Params) -> None:
        if params.get_float("min_stop_atr") > params.get_float("max_stop_atr"):
            raise ValueError("el stop mínimo no puede superar al máximo")

    def warmup_bars(self, params: Params) -> int:
        return max(2 * ADX_PERIOD + 1, ATR_PERIOD + 1) + 1

    def history_bars(self, params: Params, tf_minutes: int) -> int:
        # la sesión previa completa (H/L/C de los pivotes) + la actual, más el ADX y el ATR
        # asentados y la cadena del enfriamiento
        return kit.session_history(tf_minutes, 2, mode=params.get_str("anchor")) + max(
            self.min_bars, self.warmup_bars(params),
            kit.wilder_bars(max(ADX_PERIOD, ATR_PERIOD)),
            kit.cooldown_history(params.get_int("cooldown_bars")))

    def compute(self, df: pd.DataFrame, params: Params, ctx: StrategyContext) -> Analysis:
        p = params
        method = p.get_str("method")
        o, h, lo, c = (df[k] for k in ("open", "high", "low", "close"))
        anchor_mode = kit.resolve_anchor_mode(p.get_str("anchor"), ctx)
        # sin ancla en una primera vela a mitad de sesión: esa sesión parcial nunca es
        # referencia de los pivotes (regla de sesión de referencia de la librería)
        anchor = kit.session_anchor_for(df.index, ctx, anchor_mode, gap_minutes=GAP_MINUTES,
                                        drop_partial=True)
        since = bars_since_anchor(anchor)
        min_ref = kit.reference_min_bars(ctx.tf_minutes, anchor_mode)
        with np.errstate(invalid="ignore", divide="ignore"):
            lv = pivot_points(h, lo, c, anchor, method=method, min_bars=min_ref)
            prev = prev_session_levels(h, lo, c, anchor, min_bars=min_ref)
        atr = kit.safe_atr(df, ATR_PERIOD)
        adx = kit.safe_adx(df, ADX_PERIOD)
        pin, eng = pin_bar(o, h, lo, c), engulfing(o, c)
        session_open = o.where(anchor).ffill()

        pp = lv["pp"]
        adx_max = p.get_float("adx_max")
        yes = pd.Series(True, index=df.index)
        adx_ok = (adx < adx_max) if adx_max > 0 else yes
        chosen: dict[Side, NDArray[np.float64]] = {}
        conds: dict[Side, dict[str, pd.Series]] = {}
        for side in ("long", "short"):
            chosen[side] = self._touched_level(df, lv, atr, p, side)
            up = side == "long"
            pattern = self._pattern(p, pin, eng, up)
            bias = p.get_str("bias")
            if bias == "side":
                bias_ok = (c < pp) if up else (c > pp)
            elif bias == "open":
                bias_ok = (session_open >= pp) if up else (session_open <= pp)
            else:
                bias_ok = yes
            conds[side] = {
                "levels": pp.notna(),
                "touch": pd.Series(np.isfinite(chosen[side]), index=df.index),
                "candle": pattern,
                "bias": bias_ok,
                "adx": adx_ok,
            }
        signals = self._signals(df, p, ctx, lv, conds, chosen, atr, method)

        last = kit.last_closed_pos(df)
        assert last is not None  # analyze guarantees enough closed bars
        notes: list[str] = []
        if not bool(pp.notna().any()):
            notes.append("Sin pivotes todavía: hace falta una sesión previa completa en los "
                         "datos (la primera sesión de la ventana no tiene referencia).")
        if method == "camarilla":
            notes.append("Camarilla: solo se opera la reversión en H3 / L3; la ruptura en "
                         "H4 / L4 no está implementada (los niveles se dibujan).")
        return Analysis(
            overlays=self._overlays(df, p, lv, conds, pin, eng, adx, signals, method),
            panes=(PaneSpec(id="regime", title=f"Régimen: ADX({ADX_PERIOD})",
                            fixed_range=(0, 100), ref_lines=(
                                (RefLine(value=adx_max, label="ADX máx.", role="warn"),)
                                if adx_max > 0 else ())),),
            panel=self._panel(df, p, ctx, last, lv, prev, atr, adx, pin, eng, since, session_open,
                              anchor_mode, method),
            checklist=self._checklist(df, p, last, lv, conds, chosen, atr, adx, method),
            signals=signals, notes=notes,
        )

    # ------------------------------------------------------------------ pieces
    def _touched_level(self, df: pd.DataFrame, lv: pd.DataFrame, atr: pd.Series,
                       p: Params, side: Side) -> NDArray[np.float64]:
        """Precio del nivel rechazado por cada vela (NaN si no hay toque)."""
        low = df["low"].to_numpy(dtype=np.float64)
        high = df["high"].to_numpy(dtype=np.float64)
        close = df["close"].to_numpy(dtype=np.float64)
        tol = p.get_float("touch_atr") * atr.to_numpy(dtype=np.float64)
        out = np.full(len(df), np.nan)
        for key in trade_levels(p.get_str("method"), side, p.get_bool("use_second")):
            lvl = lv[key].to_numpy(dtype=np.float64)
            with np.errstate(invalid="ignore"):
                hit = (low <= lvl + tol) & (close > lvl) if side == "long" \
                    else (high >= lvl - tol) & (close < lvl)
            out = np.where(hit & np.isfinite(lvl), lvl, out)
        return out

    def _pattern(self, p: Params, pin: pd.Series, eng: pd.Series, up: bool) -> pd.Series:
        want = 1 if up else -1
        mode = p.get_str("candle")
        if mode == "pin":
            return pin == want
        if mode == "engulfing":
            return eng == want
        return (pin == want) | (eng == want)

    def _signals(
        self, df: pd.DataFrame, p: Params, ctx: StrategyContext, lv: pd.DataFrame,
        conds: dict[Side, dict[str, pd.Series]], chosen: dict[Side, NDArray[np.float64]],
        atr: pd.Series, method: str,
    ) -> list[Signal]:
        rules = StopRules(min_atr=p.get_float("min_stop_atr"),
                          max_atr=p.get_float("max_stop_atr"),
                          max_cost_r=p.get_float("max_cost_r"))
        pad, min_rr = p.get_float("stop_pad_atr"), p.get_float("min_rr")
        min_stop = p.get_float("min_stop_atr")
        closed = kit.closed_mask(df)
        lows = df["low"].to_numpy(dtype=np.float64)
        highs = df["high"].to_numpy(dtype=np.float64)
        closes = df["close"].to_numpy(dtype=np.float64)
        ladder = LADDER[method]
        vals = lv[[k for k in ladder]].to_numpy(dtype=np.float64)
        cooldown = p.get_int("cooldown_bars")
        candidates: list[tuple[int, Side]] = []
        for side in ("long", "short"):
            mask = closed.copy()
            for cond in conds[side].values():
                mask &= cond.fillna(False).to_numpy(dtype=bool)
            candidates += [(int(i), side) for i in np.flatnonzero(mask)]
        candidates.sort()

        out: list[Signal] = []
        last_pos: dict[Side, int] = {"long": -10**9, "short": -10**9}
        for pos, side in candidates:
            if pos - last_pos[side] <= cooldown:
                continue
            up = side == "long"
            a, entry, lvl = kit.at(atr, pos), closes[pos], float(chosen[side][pos])
            keys = trade_levels(method, side, p.get_bool("use_second"))
            if up:
                ref = min(lows[pos], lvl)
                if p.get_str("stop_mode") == "outer":
                    ref = min(ref, self._outer(lv, pos, ladder, lvl, up))
                stop = ref - pad * a
            else:
                ref = max(highs[pos], lvl)
                if p.get_str("stop_mode") == "outer":
                    ref = max(ref, self._outer(lv, pos, ladder, lvl, up))
                stop = ref + pad * a
            risk = max(abs(entry - stop), min_stop * a)
            row = vals[pos]
            ahead = np.sort(row[np.isfinite(row) & ((row > entry) if up else (row < entry))])
            if not up:
                ahead = ahead[::-1]
            good = [x for x in ahead.tolist() if abs(x - entry) >= min_rr * risk]
            if not good:
                continue
            t1, t2 = good[0], (good[1] if len(good) > 1 else None)
            name = level_label(method, next((k for k in keys if abs(lv[k].iat[pos] - lvl)
                                             < 1e-9), keys[-1]))
            word = "alcista" if up else "bajista"
            res = make_signal(
                df, pos, ctx, side=side, stop=stop, target=t1, target2=t2, atr=a, rules=rules,
                max_hold_bars=p.get_int("max_hold_bars"),
                reason=f"Rechazo {word} en {name} (pivotes {METHOD_NAMES[method]}), "
                       f"vela de rechazo y sesgo respecto a PP",
                tags=("pivots", method, "structure"),
                invalidation=f"Se invalida si el precio toca el stop o {fnum(t1, ctx.price_decimals)} "
                             "antes de ejecutar, o si cierra al otro lado del nivel.",
            )
            if isinstance(res, Signal):
                out.append(res)
                last_pos[side] = pos
        return out

    @staticmethod
    def _outer(lv: pd.DataFrame, pos: int, ladder: tuple[str, ...], lvl: float,
               up: bool) -> float:
        """Siguiente nivel hacia fuera del nivel operado (S1→S2, S2→S3, L3→L4...)."""
        keys = [k for k in ladder if k != "pp"]
        keys = [k for k in keys if k.startswith("s")] if up else [k for k in keys if k.startswith("r")]
        values = sorted((float(lv[k].iat[pos]) for k in keys), reverse=not up)
        beyond = [v for v in values if (v < lvl - 1e-9 if up else v > lvl + 1e-9)]
        return beyond[0] if beyond else lvl

    def _overlays(
        self, df: pd.DataFrame, p: Params, lv: pd.DataFrame,
        conds: dict[Side, dict[str, pd.Series]], pin: pd.Series, eng: pd.Series,
        adx: pd.Series, signals: list[Signal], method: str,
    ) -> list[Overlay]:
        def segs(keys: tuple[str, ...]) -> list[Segment]:
            items: list[Segment] = []
            for k in keys:
                items += kit.steps_to_segments(lv[k], df.index, label=level_label(method, k))
            items.sort(key=lambda s: (s.t0, s.price))
            return items

        ladder = LADDER[method]
        outer_keys = tuple(k for k in ladder if k in ("s4", "r4"))
        res_keys = tuple(k for k in ladder if k.startswith("r") and k not in outer_keys)
        sup_keys = tuple(k for k in ladder if k.startswith("s") and k not in outer_keys)
        times = kit.times_of(df)
        pins, engs = pin.to_numpy(), eng.to_numpy()
        pattern_markers: list[Marker] = []
        sides: tuple[tuple[Side, int], ...] = (("long", 1), ("short", -1))
        for side, want in sides:
            touch = conds[side]["touch"].to_numpy(dtype=bool)
            for i in np.flatnonzero(touch).tolist():
                is_pin, is_eng = pins[i] == want, engs[i] == want
                if not (is_pin or is_eng):
                    continue
                pattern_markers.append(Marker(
                    time=int(times[i]), position="below" if want == 1 else "above",
                    shape="square", text=("P" if is_pin else "") + ("E" if is_eng else ""),
                    role="bull" if want == 1 else "bear"))
        pattern_markers.sort(key=lambda m: m.time)
        out: list[Overlay] = [
            kit.segments("pivot_res", "Resistencias (R / H)", segs(res_keys), role="bear",
                         style="dashed"),
            kit.segments("pivot_sup", "Soportes (S / L)", segs(sup_keys), role="bull",
                         style="dashed"),
        ]
        if outer_keys:
            out.append(kit.segments("pivot_outer", "Niveles exteriores (H4 / L4)",
                                    segs(outer_keys), role="warn", style="dotted"))
        out += [
            kit.segments("pivot_pp", "Pivote central (PP)", segs(("pp",)), role="neutral",
                         style="solid"),
            kit.markers("patterns", "Vela de rechazo en un nivel (P pin bar, E envolvente)",
                        pattern_markers, role="neutral"),
            kit.signal_markers(signals),
            kit.line("adx", f"ADX({ADX_PERIOD})", adx, pane="regime", role="primary", decimals=2),
        ]
        return out

    def _panel(
        self, df: pd.DataFrame, p: Params, ctx: StrategyContext, i: int, lv: pd.DataFrame,
        prev: pd.DataFrame, atr: pd.Series, adx: pd.Series, pin: pd.Series, eng: pd.Series,
        since: pd.Series, session_open: pd.Series, anchor_mode: str, method: str,
    ) -> list[PanelItem]:
        close, a = kit.at(df["close"], i), kit.at(atr, i)
        row = {k: kit.at(lv[k], i) for k in lv.columns}
        pp = row["pp"]
        sup = [(k, v) for k, v in row.items() if k.startswith("s") and np.isfinite(v)
               and v < close]
        res = [(k, v) for k, v in row.items() if k.startswith("r") and np.isfinite(v)
               and v > close]
        near_s = max(sup, key=lambda kv: kv[1]) if sup else None
        near_r = min(res, key=lambda kv: kv[1]) if res else None
        items: list[PanelItem] = []
        if np.isfinite(pp):
            dist = (kit.div(close, pp) - 1) * 100
            items.append(kit.item(
                "Niveles", "Pivote central (PP)", pp, "price",
                f"cierre {'sobre' if close >= pp else 'bajo'} PP ({fnum(abs(dist))} %): "
                f"sesgo {'alcista' if close >= pp else 'bajista'} de la sesión",
                "bull" if close >= pp else "bear"))
        else:
            items.append(kit.item("Niveles", "Pivote central (PP)", None, "price",
                                  "sin sesión previa completa: aún no hay pivotes", "warn"))
        for label, near in (("Soporte más cercano", near_s), ("Resistencia más cercana", near_r)):
            if near is None:
                items.append(kit.item("Niveles", label, None, "price", "sin nivel de ese lado"))
                continue
            d_atr = kit.div(abs(close - near[1]), a)
            items.append(kit.item(
                "Niveles", label, near[1], "price",
                f"{level_label(method, near[0])} a {fnum(d_atr)} ATR del cierre",
                "bull" if near is near_s else "bear"))
        rng = kit.at(prev["prev_high"], i) - kit.at(prev["prev_low"], i)
        sess_range = kit.div(rng, close) * 100
        if np.isfinite(sess_range):
            items.append(kit.item(
                "Niveles", "Rango de la sesión previa", sess_range, "pct",
                f"{fnum(kit.div(rng, a), 1)} ATR: de él salen los niveles; un rango anómalo "
                "(noticia) los distorsiona"))
        so = kit.at(session_open, i)
        if np.isfinite(pp) and np.isfinite(so):
            items.append(kit.item(
                "Sesgo", "Apertura de sesión", so, "price",
                f"la sesión abrió {'sobre' if so >= pp else 'bajo'} PP",
                "bull" if so >= pp else "bear"))
        pn, en = kit.at(pin, i), kit.at(eng, i)
        pat = ("pin bar alcista" if pn > 0 else "pin bar bajista" if pn < 0 else None)
        env = ("envolvente alcista" if en > 0 else "envolvente bajista" if en < 0 else None)
        found = " y ".join(x for x in (pat, env) if x)
        items.append(kit.item("Vela", "Patrón de la última vela", found or "ninguno", "text",
                              "candidato de rechazo si está en un nivel" if found
                              else "sin pin bar ni envolvente",
                              ("bull" if (pn > 0 or en > 0) else "bear") if found else "neutral"))
        ax = kit.at(adx, i)
        items += [
            kit.item("Régimen", f"ADX({ADX_PERIOD})", ax, "float",
                     "sin tendencia fuerte" if ax < 20 else "tendencia fuerte" if ax > 25
                     else "zona gris",
                     "warn" if p.get_float("adx_max") > 0 and ax >= p.get_float("adx_max")
                     else "neutral"),
            kit.item("Volatilidad", f"ATR({ATR_PERIOD})", a, "price",
                     f"{fpct(kit.div(a, close) * 100, 3)} del precio"),
            kit.item("Sesión", "Ancla", kit.ANCHOR_NAMES.get(anchor_mode, anchor_mode), "text",
                     f"pivotes {METHOD_NAMES[method]}; sesión de {fnum(kit.at(since, i) * ctx.tf_minutes / 60, 1)} h"
                     if np.isfinite(kit.at(since, i)) else f"pivotes {METHOD_NAMES[method]}"),
        ]
        return items

    def _checklist(
        self, df: pd.DataFrame, p: Params, i: int, lv: pd.DataFrame,
        conds: dict[Side, dict[str, pd.Series]], chosen: dict[Side, NDArray[np.float64]],
        atr: pd.Series, adx: pd.Series, method: str,
    ) -> list[CheckItem]:
        close, pp, a = kit.at(df["close"], i), kit.at(lv["pp"], i), kit.at(atr, i)
        side: Side = "short" if np.isfinite(pp) and close > pp else "long"
        up = side == "long"
        cs = {k: bool(v.fillna(False).iat[i]) for k, v in conds[side].items()}
        keys = trade_levels(method, side, p.get_bool("use_second"))
        names = "/".join(level_label(method, k) for k in reversed(keys))
        # nivel más cercano al cierre (para explicar qué falta)
        dists = [(abs(close - kit.at(lv[k], i)), k) for k in keys
                 if np.isfinite(kit.at(lv[k], i))]
        near = min(dists) if dists else None
        items = [
            kit.check("Pivotes de la sesión previa disponibles", cs["levels"],
                      "" if cs["levels"] else "falta una sesión previa completa"),
            kit.check(f"Toque de {names} y cierre de vuelta", cs["touch"],
                      f"{level_label(method, near[1])} a {fnum(kit.div(near[0], a))} ATR del "
                      f"cierre; evaluado para {'largos' if up else 'cortos'}"
                      if near else "sin niveles"),
            kit.check(f"Vela de rechazo {'alcista' if up else 'bajista'} (pin bar / envolvente)",
                      cs["candle"]),
        ]
        bias = p.get_str("bias")
        if bias != "none":
            items.append(kit.check(
                "Sesgo del pivote central a favor",
                cs["bias"], f"{'entrada bajo PP' if up else 'entrada sobre PP'}" if bias == "side"
                else "la sesión abrió del lado del trade"))
        if p.get_float("adx_max") > 0:
            items.append(kit.check(f"ADX < {fnum(p.get_float('adx_max'), 0)}", cs["adx"],
                                   f"ADX = {fnum(kit.at(adx, i), 1)}"))
        return items
