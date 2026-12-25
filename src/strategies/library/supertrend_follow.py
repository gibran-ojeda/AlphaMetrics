"""T13 — Seguimiento de tendencia con Supertrend (ATR 10 × 3 por defecto).

Reglas (largo; el corto es el espejo), evaluadas al cierre de la vela ``t``:

* Dirección: Supertrend alcista (la línea, banda inferior con memoria, queda bajo el
  precio). El giro ocurre cuando el cierre cruza la línea activa.
* Filtros (se combinan con AND): ADX(14) ``>= adx_min`` (0 desactiva), efficiency ratio
  de 10 velas ``>= er_min`` (0 desactiva) y, opcional, Supertrend del TF superior
  (``tf * htf_mult``, desde ``base_1m``) en la misma dirección.
* Gatillo ``flip``: la vela ``t`` gira Supertrend a favor.
* Gatillo ``pullback``: tendencia vigente con al menos 3 velas, el mínimo de las últimas
  3 velas llegó a ``touch_atr`` ATR de la línea sin cerrar al otro lado, y la vela ``t`` es
  alcista y cierra sobre el cierre anterior; solo el PRIMER retroceso válido de cada
  tramo (entre dos giros).

Entrada a mercado. Stop en la línea de Supertrend menos ``stop_pad_atr`` ATR (forzado a
``[min_stop_atr, max_stop_atr]`` ATR). Objetivo a ``rr`` R. El uso clásico de Supertrend
es seguir la línea como trailing stop; aquí el objetivo es fijo para poder simular y
comparar la operación con el resto de estrategias.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from intraday import minutes_to_tf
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
    Side,
    Signal,
    StrategyContext,
    Tone,
)
from trend import supertrend

ADX_PERIOD = 14
ER_PERIOD = 10
PULLBACK_BARS = 3  # ventana en la que debe haberse tocado la línea
MIN_TREND_AGE = 3  # velas mínimas desde el giro para aceptar un retroceso
CHURN_BARS = 50  # ventana del contador de giros recientes
FLIP_SETTLE = 10  # historia para que la línea haya girado, en unidades de st_mult²


@register
class SupertrendFollow(Strategy):
    id = "supertrend_follow"
    name = "Seguimiento con Supertrend"
    summary = "Opera a favor de Supertrend: entra en el giro (o en el primer retroceso) con filtro de tendencia."
    description = (
        "Supertrend es una línea de trailing basada en ATR (por defecto 10 × 3) que cambia de "
        "lado cuando el cierre la cruza. Se entra en el giro a favor o en el primer retroceso "
        "que respeta la línea, solo si ADX o el efficiency ratio confirman que hay tendencia "
        "(y, opcionalmente, si el Supertrend del TF superior apunta igual). El stop es la propia "
        "línea; el objetivo es un R:R fijo, aunque el uso clásico es seguir la línea como "
        "trailing. Los stops son anchos (≈3 ATR): reduce el tamaño. NO usar en mercados "
        "laterales (sucesión de giros con pérdida), ni esperar entradas tempranas: el giro "
        "llega tarde por construcción."
    )
    category = "trend"
    recommended_tfs = ("5m", "15m", "30m", "1h")
    min_bars = 60
    evidence = "folclore"
    evidence_note = (
        "La fórmula está documentada (TradingView) y los parámetros 10 × 3 son los habituales, "
        "pero no hay evidencia independiente de su rentabilidad neta de costes."
    )
    param_specs = (
        ParamSpec(name="st_period", label="Periodo ATR de Supertrend", kind="int", default=10,
                  min=2, max=50, group="Supertrend",
                  description="Periodo del ATR (Wilder) con el que se construye la línea."),
        ParamSpec(name="st_mult", label="Multiplicador", kind="float", default=3.0, min=0.5,
                  max=8.0, step=0.1, group="Supertrend",
                  description="Distancia de la línea al precio medio en ATR. 2–3 en 5m, 3 en "
                              "15m–1h."),
        ParamSpec(name="entry_mode", label="Entrada", kind="choice", default="both",
                  choices=("flip", "pullback", "both"),
                  choice_labels=("Giro de Supertrend", "Primer retroceso a la línea",
                                 "Giro o primer retroceso"), group="Señal",
                  description="Gatillo: el giro de la línea, el primer retroceso que la "
                              "respeta, o cualquiera de los dos."),
        ParamSpec(name="touch_atr", label="Cercanía a la línea (ATR)", kind="float",
                  default=1.0, min=0.0, max=3.0, step=0.1, group="Señal",
                  description="El retroceso debe llegar a esta distancia de la línea (en ATR) "
                              "sin cerrar al otro lado."),
        ParamSpec(name="adx_min", label="ADX mínimo", kind="float", default=20.0, min=0.0,
                  max=60.0, step=1.0, group="Filtros",
                  description="ADX(14) mínimo para operar; 0 desactiva el filtro."),
        ParamSpec(name="er_min", label="Efficiency ratio mínimo", kind="float", default=0.0,
                  min=0.0, max=1.0, step=0.05, group="Filtros",
                  description="Efficiency ratio (10 velas) mínimo: movimiento direccional; 0 "
                              "desactiva el filtro."),
        ParamSpec(name="htf_filter", label="Filtro TF superior", kind="bool", default=False,
                  group="Filtros",
                  description="Exigir que el Supertrend del TF superior apunte en la misma "
                              "dirección."),
        ParamSpec(name="htf_mult", label="Multiplicador TF superior", kind="int", default=4,
                  min=2, max=24, group="Filtros", advanced=True,
                  description="TF superior = tf × multiplicador (5m × 4 = 20m)."),
        ParamSpec(name="stop_pad_atr", label="Margen del stop (ATR)", kind="float",
                  default=0.1, min=0.0, max=2.0, step=0.05, group="Gestión", advanced=True,
                  description="Colchón más allá de la línea de Supertrend."),
        ParamSpec(name="min_stop_atr", label="Stop mínimo (ATR)", kind="float", default=1.0,
                  min=0.0, max=3.0, step=0.1, group="Gestión", advanced=True,
                  description="Un stop más estrecho se amplía hasta aquí."),
        ParamSpec(name="max_stop_atr", label="Stop máximo (ATR)", kind="float", default=5.0,
                  min=0.5, max=10.0, step=0.1, group="Gestión", advanced=True,
                  description="Un stop más ancho descarta la operación (la línea queda a "
                              "unos 3 ATR del precio)."),
        ParamSpec(name="rr", label="R:R objetivo", kind="float", default=2.0, min=0.5,
                  max=10.0, step=0.1, group="Gestión",
                  description="Múltiplo de R del T1 (el uso clásico es trailing con la línea)."),
        ParamSpec(name="max_hold_bars", label="Duración máxima (velas)", kind="int",
                  default=48, min=1, max=1000, group="Gestión", advanced=True,
                  description="Salida por tiempo si no se alcanza stop ni objetivo."),
        ParamSpec(name="max_cost_r", label="Coste máximo (R)", kind="float", default=0.35,
                  min=0.05, max=2.0, step=0.05, group="Gestión", advanced=True,
                  description="Por encima de este coste ida y vuelta en R el plan no es viable."),
    )

    def check_params(self, params: Params) -> None:
        if params.get_float("min_stop_atr") > params.get_float("max_stop_atr"):
            raise ValueError("el stop mínimo no puede superar al máximo")

    book_exit_rule = ("largo: Supertrend(st_period, st_mult) bajista; corto: alcista "
                      "(la línea como trailing stop, uso clásico)")

    def book_exit(self, df: pd.DataFrame, params: Params,
                  ctx: StrategyContext) -> dict[Side, pd.Series] | None:
        """Classic use: the line is the trailing stop. A long exits on every close with the
        Supertrend direction down (the close crossed below the line), a short with it up."""
        st = supertrend(df["high"], df["low"], df["close"], params.get_int("st_period"),
                        params.get_float("st_mult"))
        return kit.book_sides(df, st.direction < 0, st.direction > 0)

    def warmup_bars(self, params: Params) -> int:
        return max(2 * ADX_PERIOD + 1, params.get_int("st_period") + 1, ER_PERIOD + 1) + 1

    def history_bars(self, params: Params, tf_minutes: int) -> int:
        """El ATR y el ADX asentados más un giro de la línea, que depende de su propio pasado
        hasta el siguiente, y, con el filtro del TF superior, lo mismo en ese TF.

        Un precio sin tendencia tarda del orden de ``st_mult²`` velas en recorrer los
        ``st_mult`` ATR que separan un giro del siguiente; se piden ``FLIP_SETTLE`` veces eso."""
        period = params.get_int("st_period")
        flip = math.ceil(FLIP_SETTLE * params.get_float("st_mult") ** 2)
        need = max(super().history_bars(params, tf_minutes),
                   kit.wilder_bars(max(ADX_PERIOD, period)) + flip)
        if params.get_bool("htf_filter"):
            mult = params.get_int("htf_mult")
            need = max(need, kit.wilder_bars(period, mult) + flip * mult)
        return need

    def compute(self, df: pd.DataFrame, params: Params, ctx: StrategyContext) -> Analysis:
        p = params
        o, h, lo, c = (df[k] for k in ("open", "high", "low", "close"))
        period, mult = p.get_int("st_period"), p.get_float("st_mult")
        st = supertrend(h, lo, c, period, mult)
        direction, line = st.direction, st.line
        atr = kit.safe_atr(df, period)
        adx = kit.safe_adx(df, ADX_PERIOD)
        er = kit.safe_er(c, ER_PERIOD)
        adx_min, er_min = p.get_float("adx_min"), p.get_float("er_min")
        mode = p.get_str("entry_mode")

        htf_dir, htf_label = self._htf(df, p, ctx)
        up, dn = direction > 0, direction < 0
        prev_dir = direction.shift(1)
        seg = (direction != prev_dir).cumsum()
        age = direction.groupby(seg).cumcount().astype(float).where(direction.notna())
        flips = (direction != prev_dir) & direction.notna() & prev_dir.notna()
        flip_up, flip_dn = flips & up, flips & dn
        with np.errstate(invalid="ignore", divide="ignore"):
            dist_atr = (c - line) / atr  # positivo en tendencia alcista
        tol = p.get_float("touch_atr") * atr

        def rolling_any(mask: pd.Series) -> pd.Series:
            return mask.fillna(False).astype(float).rolling(PULLBACK_BARS, min_periods=1).max() > 0

        common = {
            "adx": (adx >= adx_min) if adx_min > 0 else _true(df),
            "er": (er >= er_min) if er_min > 0 else _true(df),
        }
        conds: dict[Side, dict[str, pd.Series]] = {}
        specs: tuple[tuple[Side, pd.Series, pd.Series, pd.Series, pd.Series], ...] = (
            ("long", up, flip_up, lo <= line + tol, (c > o) & (c > c.shift(1))),
            ("short", dn, flip_dn, h >= line - tol, (c < o) & (c < c.shift(1))),
        )
        for side, in_trend, flip, touched, bull in specs:
            is_long = side == "long"
            htf_ok = (htf_dir == (1.0 if is_long else -1.0)) if htf_dir is not None \
                else _true(df)
            pullback = (in_trend & (age >= MIN_TREND_AGE) & rolling_any(touched & in_trend)
                        & bull)
            conds[side] = {
                "flip": flip, "pullback": pullback,
                "adx": common["adx"], "er": common["er"], "htf": htf_ok,
            }
        signals = self._signals(df, p, ctx, conds, atr, line, seg, mode)

        last = kit.last_closed_pos(df)
        assert last is not None  # analyze guarantees enough closed bars
        notes = ["Objetivo fijo por R:R: el uso clásico de Supertrend es seguir la línea como "
                 "trailing stop y esta simulación no lo modela."]
        if p.get_bool("htf_filter"):
            if ctx.base_1m is None:
                notes.append("TF superior construido con las velas del propio tf (sin base 1m).")
            if htf_dir is not None and not bool(np.isfinite(htf_dir.iloc[last])):
                notes.append("Sin datos suficientes del TF superior: el filtro no deja operar.")
        panes = (
            PaneSpec(id="regime", title="Régimen: ADX(14) y ER×100", fixed_range=(0, 100),
                     ref_lines=tuple(RefLine(value=v, label=lbl, role="warn") for v, lbl in (
                         (adx_min, "ADX mín."), (er_min * 100, "ER mín.")) if v > 0)),
        )
        return Analysis(
            overlays=self._overlays(df, p, line, direction, flips, adx, er, signals),
            panes=panes,
            panel=self._panel(df, p, ctx, last, line, direction, dist_atr, age, adx, er, atr,
                              flips, htf_dir, htf_label),
            checklist=self._checklist(p, last, direction, conds, adx, er, htf_label),
            signals=signals, notes=notes,
        )

    # ------------------------------------------------------------------ pieces
    def _htf(self, df: pd.DataFrame, p: Params,
             ctx: StrategyContext) -> tuple[pd.Series | None, str]:
        if not p.get_bool("htf_filter"):
            return None, ""
        minutes = ctx.tf_minutes * p.get_int("htf_mult")
        label = f"Supertrend de {minutes_to_tf(minutes)}"
        bars = kit.htf_frame(df, ctx, minutes)
        if bars is None or len(bars) <= p.get_int("st_period"):
            return pd.Series(np.nan, index=df.index), label
        st = supertrend(bars["high"], bars["low"], bars["close"], p.get_int("st_period"),
                        p.get_float("st_mult"))
        return kit.to_ltf(st.direction, df.index, minutes), label

    def _signals(
        self, df: pd.DataFrame, p: Params, ctx: StrategyContext,
        conds: dict[Side, dict[str, pd.Series]], atr: pd.Series, line: pd.Series,
        seg: pd.Series, mode: str,
    ) -> list[Signal]:
        rules = StopRules(min_atr=p.get_float("min_stop_atr"),
                          max_atr=p.get_float("max_stop_atr"),
                          max_cost_r=p.get_float("max_cost_r"))
        pad = p.get_float("stop_pad_atr")
        closed = kit.closed_mask(df)
        n = len(df)
        seg_id = seg.to_numpy()
        candidates: list[tuple[int, Side, str]] = []
        for side in ("long", "short"):
            c = conds[side]
            gate = closed.copy()
            for name in ("adx", "er", "htf"):
                gate &= c[name].fillna(False).to_numpy(dtype=bool)
            if mode in ("flip", "both"):
                m = gate & c["flip"].fillna(False).to_numpy(dtype=bool)
                candidates += [(int(i), side, "flip") for i in np.flatnonzero(m)]
            if mode in ("pullback", "both"):
                m = gate & c["pullback"].fillna(False).to_numpy(dtype=bool)
                seen: set[int] = set()  # solo el primer retroceso válido de cada tramo
                for i in np.flatnonzero(m).tolist():
                    if int(seg_id[i]) not in seen:
                        seen.add(int(seg_id[i]))
                        candidates.append((int(i), side, "pullback"))
        candidates.sort()

        out: list[Signal] = []
        for pos, side, kind in candidates:
            if not 0 <= pos < n:
                continue
            a, ln = kit.at(atr, pos), kit.at(line, pos)
            stop = ln - pad * a if side == "long" else ln + pad * a
            word = "alcista" if side == "long" else "bajista"
            reason = (f"Giro de Supertrend a {word}" if kind == "flip" else
                      f"Primer retroceso que respeta la línea de Supertrend {word}")
            res = make_signal(
                df, pos, ctx, side=side, stop=stop, rr=p.get_float("rr"), atr=a, rules=rules,
                max_hold_bars=p.get_int("max_hold_bars"), reason=reason,
                tags=("supertrend", "trend", kind),
                trigger="giro" if kind == "flip" else "pullback",
                invalidation="Se invalida si el precio toca el stop o Supertrend gira en "
                             "contra antes de ejecutar.",
            )
            if isinstance(res, Signal):
                out.append(res)
        return out

    def _overlays(
        self, df: pd.DataFrame, p: Params, line: pd.Series, direction: pd.Series,
        flips: pd.Series, adx: pd.Series, er: pd.Series, signals: list[Signal],
    ) -> list[Overlay]:
        period, mult = p.get_int("st_period"), p.get_float("st_mult")
        times = kit.times_of(df)
        dirs = direction.to_numpy(dtype=np.float64)
        flip_markers = [
            Marker(time=int(times[i]), position="below" if dirs[i] > 0 else "above",
                   shape="circle", role="bull" if dirs[i] > 0 else "bear")
            for i in np.flatnonzero(flips.to_numpy(dtype=bool)).tolist()
        ]
        return [
            kit.line("st_bull", f"Supertrend alcista ({period}, {fnum(mult, 1)})",
                     line.where(direction > 0), role="bull", width=2),
            kit.line("st_bear", f"Supertrend bajista ({period}, {fnum(mult, 1)})",
                     line.where(direction < 0), role="bear", width=2),
            kit.markers("flips", "Giros de Supertrend", flip_markers, role="neutral",
                        visible=False),
            kit.signal_markers(signals),
            kit.line("adx", f"ADX({ADX_PERIOD})", adx, pane="regime", role="primary",
                     decimals=2),
            kit.line("er", "Efficiency ratio ×100", er * 100, pane="regime", role="secondary",
                     decimals=2, visible=p.get_float("er_min") > 0),
        ]

    def _panel(
        self, df: pd.DataFrame, p: Params, ctx: StrategyContext, i: int, line: pd.Series,
        direction: pd.Series, dist_atr: pd.Series, age: pd.Series, adx: pd.Series,
        er: pd.Series, atr: pd.Series, flips: pd.Series, htf_dir: pd.Series | None,
        htf_label: str,
    ) -> list[PanelItem]:
        close = kit.at(df["close"], i)
        d, ln, a = kit.at(direction, i), kit.at(line, i), kit.at(atr, i)
        da, ag = kit.at(dist_atr, i), kit.at(age, i)
        ax, eri = kit.at(adx, i), kit.at(er, i)
        tone: Tone
        if d > 0:
            dir_txt, tone = "Alcista", "bull"
        elif d < 0:
            dir_txt, tone = "Bajista", "bear"
        else:
            dir_txt, tone = "Sin datos", "neutral"
        churn = int(flips.iloc[max(0, i - CHURN_BARS + 1): i + 1].sum())
        items = [
            kit.item("Supertrend", "Dirección", dir_txt, "text",
                     "la línea queda bajo el precio y hace de soporte dinámico" if d > 0
                     else "la línea queda sobre el precio y hace de resistencia dinámica"
                     if d < 0 else "serie demasiado corta", tone),
            kit.item("Supertrend", "Línea de Supertrend", ln, "price",
                     f"cierre a {fpct(abs(kit.div(close - ln, close)) * 100)} de la línea "
                     "(distancia del stop)"),
            kit.item("Supertrend", "Distancia a la línea", abs(da), "atr",
                     f"el cierre está a {fnum(abs(da), 1)} ATR de la línea"
                     if np.isfinite(da) else "sin datos",
                     "warn" if np.isfinite(da) and abs(da) <= p.get_float("touch_atr")
                     else "neutral"),
            kit.item("Supertrend", "Edad del tramo", int(ag) if np.isfinite(ag) else None,
                     "int",
                     f"el último giro fue hace {int(ag)} velas "
                     f"({fnum(ag * ctx.tf_minutes / 60, 1)} h)" if np.isfinite(ag)
                     else "sin datos",
                     "neutral"),
            kit.item("Supertrend", f"Giros en {CHURN_BARS} velas", churn, "int",
                     "muchos giros: mercado lateral, riesgo de whipsaw" if churn >= 3
                     else "pocos giros: tendencia limpia" if churn <= 1 else "algunos giros",
                     "warn" if churn >= 3 else "neutral"),
            kit.item("Régimen", f"ADX({ADX_PERIOD})", ax, "float",
                     "tendencia fuerte" if ax > 25 else "sin tendencia" if ax < 20
                     else "zona gris",
                     "warn" if p.get_float("adx_min") > 0 and ax < p.get_float("adx_min")
                     else "neutral"),
            kit.item("Régimen", "Efficiency ratio", eri, "ratio",
                     "movimiento direccional" if eri >= 0.5 else "movimiento con ruido",
                     "warn" if p.get_float("er_min") > 0 and eri < p.get_float("er_min")
                     else "neutral"),
            kit.item("Volatilidad", f"ATR({p.get_int('st_period')})", a, "price",
                     f"{fpct(kit.div(a, close) * 100, 3)} del precio"),
        ]
        if htf_dir is not None:
            hd = kit.at(htf_dir, i)
            items.append(kit.item(
                "Contexto", htf_label,
                "Alcista" if hd > 0 else "Bajista" if hd < 0 else "Sin datos", "text",
                "el TF superior apunta al alza" if hd > 0 else
                "el TF superior apunta a la baja" if hd < 0 else
                "sin datos suficientes del TF superior",
                "bull" if hd > 0 else "bear" if hd < 0 else "neutral"))
        return items

    def _checklist(
        self, p: Params, i: int, direction: pd.Series,
        conds: dict[Side, dict[str, pd.Series]], adx: pd.Series, er: pd.Series,
        htf_label: str,
    ) -> list[CheckItem]:
        side: Side = "short" if kit.at(direction, i) < 0 else "long"
        cs = {name: bool(series.fillna(False).iat[i]) for name, series in conds[side].items()}
        up = side == "long"
        mode = p.get_str("entry_mode")
        items: list[CheckItem] = []
        if mode in ("flip", "both"):
            items.append(kit.check(f"Giro de Supertrend a {'alcista' if up else 'bajista'} "
                                   "en esta vela", cs["flip"],
                                   f"evaluado para {'largos' if up else 'cortos'}"))
        if mode in ("pullback", "both"):
            items.append(kit.check(
                "Retroceso a la línea con vela de reanudación", cs["pullback"],
                f"a ≤ {fnum(p.get_float('touch_atr'), 1)} ATR de la línea, sin cerrar al otro "
                "lado; solo el primero del tramo"))
        if p.get_float("adx_min") > 0:
            items.append(kit.check(f"ADX ≥ {fnum(p.get_float('adx_min'), 0)}", cs["adx"],
                                   f"ADX = {fnum(kit.at(adx, i), 1)}"))
        if p.get_float("er_min") > 0:
            items.append(kit.check(f"Efficiency ratio ≥ {fnum(p.get_float('er_min'))}",
                                   cs["er"], f"ER = {fnum(kit.at(er, i))}"))
        if p.get_bool("htf_filter"):
            items.append(kit.check(f"{htf_label} {'alcista' if up else 'bajista'}", cs["htf"]))
        return items


def _true(df: pd.DataFrame) -> pd.Series:
    return pd.Series(True, index=df.index)
