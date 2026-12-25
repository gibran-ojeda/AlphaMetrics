"""T02 — Cruce de medias rápido con filtro anti-rango y de volatilidad mínima.

Reglas (largo; el corto es el espejo), evaluadas al cierre de la vela ``t``:

1. Cruce: la media rápida (``fast``, 9) cruza al alza la lenta (``slow``, 21) en la vela
   ``t``. El tipo de media es seleccionable: ``ema``, ``hma`` (poco retardo) o ``kama``
   (adaptativa, se aplana en rango).
2. Filtro anti-rango (``range_filter``): Choppiness Index(14) ``<= chop_max`` o efficiency
   ratio(10) ``>= er_min``. En rango las medias se cruzan una y otra vez: sin este filtro la
   estrategia acumula pérdidas pequeñas y comisiones.
3. Volatilidad mínima: el ATR(14) está en el percentil ``>= vol_min_pct`` de sus últimas 100
   velas (0 desactiva); con volatilidad comprimida el cruce no recorre lo suficiente para
   cubrir costes.

Entrada a mercado. Stop a ``atr_mult`` ATR de la entrada (``atr``), bajo el último swing
mínimo confirmado menos 0,2 ATR (``swing``) o el MÁS CERCANO de ambos (``nearest``),
forzado a ``[min_stop_atr, max_stop_atr]`` ATR. Objetivo a ``rr`` R (la salida clásica es el
cruce inverso o un trailing, que la simulación por defecto no modela; el laboratorio sí, con
``ExitPolicy``: ``book_exit`` = :meth:`MaCrossFast.book_exit`, y ``trail_r``). Sin repetición
del mismo lado durante 3 velas.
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
    MarkerPosition,
    Overlay,
    PanelItem,
    PaneSpec,
    RefLine,
    Side,
    Signal,
    StrategyContext,
    Tone,
)
from structure import last_swing_levels
from trend import hma, kama, ma_cross
from volatility import atr_percentile, choppiness_index

ATR_PERIOD = 14
CHOP_PERIOD = 14
ER_PERIOD = 10
VOL_LOOKBACK = 100  # ventana del percentil de ATR
VOL_MIN_PERIODS = 50  # velas mínimas para publicar el percentil
SWING_BARS = 3
SWING_PAD_ATR = 0.2
COOLDOWN_BARS = 3
CHURN_BARS = 50  # ventana del contador de cruces


@register
class MaCrossFast(Strategy):
    id = "ma_cross_fast"
    name = "Cruce de medias rápido"
    summary = "Cruce EMA 9/21 (o HMA / KAMA) filtrado contra rangos y volatilidad comprimida."
    description = (
        "Cuando una media rápida cruza sobre una lenta, el impulso de corto plazo supera al "
        "de medio plazo: señal de cambio de dirección (espejo para cortos). El tipo de media "
        "es seleccionable (EMA, HMA o KAMA). En rango el cruce produce señales falsas una "
        "tras otra y las comisiones se comen el resultado; por eso la entrada exige un filtro "
        "anti-rango (Choppiness Index o efficiency ratio) y un ATR no comprimido (percentil "
        "mínimo). Stop por ATR o swing y objetivo a R:R fijo; la salida clásica es el cruce "
        "inverso. NO usar en mercados laterales, con volatilidad comprimida ni en 1m: el cruce "
        "llega tarde por construcción y el ruido domina."
    )
    category = "trend"
    recommended_tfs = ("5m", "15m", "30m")
    min_bars = 80
    evidence = "folclore"
    evidence_note = (
        "Definición estándar; las reglas de medias tienen literatura en diario, no en "
        "intradía neto de costes, y su beneficio desaparece con costes y sin selección ex ante."
    )
    param_specs = (
        ParamSpec(name="ma_type", label="Tipo de media", kind="choice", default="ema",
                  choices=("ema", "hma", "kama"),
                  choice_labels=("EMA", "HMA (Hull)", "KAMA (adaptativa)"), group="Medias",
                  description="EMA estándar; HMA reacciona antes; KAMA se aplana en rango."),
        ParamSpec(name="fast", label="Media rápida", kind="int", default=9, min=2, max=50,
                  group="Medias", description="Periodo de la media rápida."),
        ParamSpec(name="slow", label="Media lenta", kind="int", default=21, min=5, max=120,
                  group="Medias", description="Periodo de la media lenta."),
        ParamSpec(name="range_filter", label="Filtro anti-rango", kind="choice",
                  default="chop", choices=("chop", "er"),
                  choice_labels=("Choppiness Index", "Efficiency ratio"), group="Filtros",
                  description="Qué mide que el mercado no está en rango."),
        ParamSpec(name="chop_max", label="Choppiness máximo", kind="float", default=55.0,
                  min=20.0, max=100.0, step=1.0, group="Filtros",
                  description="Solo opera con Choppiness(14) por debajo (61.8 = lateral, "
                              "38.2 = tendencia)."),
        ParamSpec(name="er_min", label="Efficiency ratio mínimo", kind="float", default=0.3,
                  min=0.0, max=1.0, step=0.05, group="Filtros", advanced=True,
                  description="Solo opera con ER(10) por encima (movimiento direccional)."),
        ParamSpec(name="vol_min_pct", label="Percentil mínimo de ATR", kind="float",
                  default=30.0, min=0.0, max=100.0, step=5.0, group="Filtros", advanced=True,
                  description="El ATR debe estar en este percentil de sus últimas 100 velas "
                              "(descarta volatilidad comprimida); 0 desactiva."),
        ParamSpec(name="stop_mode", label="Stop", kind="choice", default="atr",
                  choices=("atr", "swing", "nearest"),
                  choice_labels=("Múltiplo de ATR", "Último swing", "El más cercano de ambos"),
                  group="Gestión",
                  description="Distancia fija en ATR, último swing confirmado, o el más "
                              "cercano a la entrada."),
        ParamSpec(name="atr_mult", label="Stop (ATR)", kind="float", default=1.5, min=0.5,
                  max=5.0, step=0.1, group="Gestión",
                  description="Distancia del stop a la entrada en ATR (modos ATR y cercano)."),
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
        if params.get_int("fast") >= params.get_int("slow"):
            raise ValueError("la media rápida debe ser menor que la lenta")
        if params.get_float("min_stop_atr") > params.get_float("max_stop_atr"):
            raise ValueError("el stop mínimo no puede superar al máximo")

    book_exit_rule = ("cruce inverso: largo con media rápida < media lenta; corto con rápida > "
                      "lenta (ma_type, fast, slow)")

    def book_exit(self, df: pd.DataFrame, params: Params,
                  ctx: StrategyContext) -> dict[Side, pd.Series] | None:
        """The inverse crossover: a long exits while the ``fast`` ``ma_type`` average is below
        the ``slow`` one, a short while it is above (same :func:`_ma` as :meth:`compute`;
        unfiltered: no range / volatility filters on the exit)."""
        kind = params.get_str("ma_type")
        fast_ma = _ma(df["close"], kind, params.get_int("fast"))
        slow_ma = _ma(df["close"], kind, params.get_int("slow"))
        return kit.book_sides(df, fast_ma < slow_ma, fast_ma > slow_ma)

    def warmup_bars(self, params: Params) -> int:
        return max(params.get_int("slow") * 2, CHOP_PERIOD + 1, ER_PERIOD + 1,
                   ATR_PERIOD + VOL_MIN_PERIODS) + 1

    def history_bars(self, params: Params, tf_minutes: int) -> int:
        """Las medias asentadas y la ventana del percentil de ATR entera, con el ATR ya
        asentado al empezarla (``warmup_bars`` se conforma con media ventana), más la cadena
        del enfriamiento."""
        return max(super().history_bars(params, tf_minutes),
                   kit.cross_bars(params.get_int("slow")),
                   VOL_LOOKBACK + kit.wilder_bars(ATR_PERIOD)) + kit.cooldown_history(COOLDOWN_BARS)

    def compute(self, df: pd.DataFrame, params: Params, ctx: StrategyContext) -> Analysis:
        p = params
        h, lo, c = df["high"], df["low"], df["close"]
        fast_p, slow_p = p.get_int("fast"), p.get_int("slow")
        fast_ma, slow_ma = _ma(c, p.get_str("ma_type"), fast_p), _ma(c, p.get_str("ma_type"),
                                                                       slow_p)
        atr = kit.safe_atr(df, ATR_PERIOD)
        chop = choppiness_index(h, lo, c, CHOP_PERIOD)
        er = kit.safe_er(c, ER_PERIOD)
        vol_pct = atr_percentile(h, lo, c, ATR_PERIOD, VOL_LOOKBACK, VOL_MIN_PERIODS)
        cross = ma_cross(fast_ma, slow_ma)
        use_chop = p.get_str("range_filter") == "chop"
        chop_max, er_min, vol_min = (p.get_float("chop_max"), p.get_float("er_min"),
                                     p.get_float("vol_min_pct"))
        regime_ok = (chop <= chop_max) if use_chop else (er >= er_min)
        vol_ok = (vol_pct >= vol_min) if vol_min > 0 else _true(df)
        conds: dict[Side, dict[str, pd.Series]] = {
            "long": {"cross": cross > 0, "regime": regime_ok, "vol": vol_ok},
            "short": {"cross": cross < 0, "regime": regime_ok, "vol": vol_ok},
        }
        signals = self._signals(df, p, ctx, conds, atr)

        last = kit.last_closed_pos(df)
        assert last is not None  # analyze guarantees enough closed bars
        notes = ["Objetivo fijo por R:R: la salida clásica de esta técnica es el cruce inverso "
                 "o un trailing, que esta simulación no modela."]
        if not bool(np.isfinite(chop.to_numpy(dtype=np.float64)).any()):
            notes.append("Mercado plano en la ventana: Choppiness no está definido y no hay "
                         "señales.")
        pane_lines = [(chop_max, "CHOP máx.") if use_chop else (er_min * 100, "ER mín.")]
        if vol_min > 0:
            pane_lines.append((vol_min, "ATR pct. mín."))
        return Analysis(
            overlays=self._overlays(df, p, fast_ma, slow_ma, chop, er, vol_pct, cross,
                                    conds, signals),
            panes=(
                PaneSpec(id="regime", title="Filtro: " + (
                    "Choppiness(14)" if use_chop else "ER×100") + " y percentil de ATR",
                    fixed_range=(0, 100),
                    ref_lines=tuple(RefLine(value=v, label=lbl, role="warn")
                                    for v, lbl in pane_lines)),
            ),
            panel=self._panel(df, p, last, fast_ma, slow_ma, atr, chop, er, vol_pct, cross),
            checklist=self._checklist(p, last, fast_ma, slow_ma, conds, chop, er, vol_pct),
            signals=signals, notes=notes,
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

        mode, mult = p.get_str("stop_mode"), p.get_float("atr_mult")
        kind = p.get_str("ma_type").upper()
        fast_p, slow_p = p.get_int("fast"), p.get_int("slow")
        out: list[Signal] = []
        last_pos: dict[Side, int] = {"long": -10**9, "short": -10**9}
        for pos, side in candidates:
            if pos - last_pos[side] <= COOLDOWN_BARS:
                continue
            a, entry = kit.at(atr, pos), float(closes[pos])
            if side == "long":
                stop = entry - mult * a
                swing = kit.at(swings["last_low"], pos)
                if mode != "atr" and np.isfinite(swing) and swing < entry:
                    sw_stop = swing - SWING_PAD_ATR * a
                    stop = sw_stop if mode == "swing" else max(stop, sw_stop)
            else:
                stop = entry + mult * a
                swing = kit.at(swings["last_high"], pos)
                if mode != "atr" and np.isfinite(swing) and swing > entry:
                    sw_stop = swing + SWING_PAD_ATR * a
                    stop = sw_stop if mode == "swing" else min(stop, sw_stop)
            word = "sobre" if side == "long" else "bajo"
            res = make_signal(
                df, pos, ctx, side=side, stop=stop, rr=p.get_float("rr"), atr=a, rules=rules,
                max_hold_bars=p.get_int("max_hold_bars"),
                reason=f"{kind} {fast_p} cruza {word} la {kind} {slow_p} fuera de rango y con "
                       "volatilidad suficiente",
                tags=("ma_cross", "trend", p.get_str("ma_type")),
                invalidation="Se invalida si el precio toca el stop o las medias vuelven a "
                             "cruzar en contra antes de ejecutar.",
            )
            if isinstance(res, Signal):
                out.append(res)
                last_pos[side] = pos
        return out

    def _overlays(
        self, df: pd.DataFrame, p: Params, fast_ma: pd.Series, slow_ma: pd.Series,
        chop: pd.Series, er: pd.Series, vol_pct: pd.Series, cross: pd.Series,
        conds: dict[Side, dict[str, pd.Series]], signals: list[Signal],
    ) -> list[Overlay]:
        kind = p.get_str("ma_type").upper()
        times = kit.times_of(df)
        cr = cross.to_numpy(dtype=np.int64)
        passed = {
            "long": (conds["long"]["regime"] & conds["long"]["vol"]).fillna(False),
            "short": (conds["short"]["regime"] & conds["short"]["vol"]).fillna(False),
        }
        rejected: list[Marker] = []
        for i in np.flatnonzero(cr != 0).tolist():
            side: Side = "long" if cr[i] > 0 else "short"
            if not bool(passed[side].iat[i]):
                where: MarkerPosition = "below" if side == "long" else "above"
                rejected.append(Marker(time=int(times[i]), position=where, shape="circle",
                                       role="muted"))
        use_chop = p.get_str("range_filter") == "chop"
        return [
            kit.line("ma_fast", f"{kind} {p.get_int('fast')}", fast_ma, role="primary"),
            kit.line("ma_slow", f"{kind} {p.get_int('slow')}", slow_ma, role="secondary",
                     width=2),
            kit.markers("filtered_crosses", "Cruces descartados por el filtro", rejected,
                        role="muted"),
            kit.signal_markers(signals),
            kit.line("chop", "Choppiness(14)", chop, pane="regime", role="primary",
                     decimals=2, visible=use_chop),
            kit.line("er", "Efficiency ratio ×100", er * 100, pane="regime", role="primary",
                     decimals=2, visible=not use_chop),
            kit.line("atr_pct", "Percentil de ATR", vol_pct, pane="regime", role="tertiary",
                     decimals=1),
        ]

    def _panel(
        self, df: pd.DataFrame, p: Params, i: int, fast_ma: pd.Series, slow_ma: pd.Series,
        atr: pd.Series, chop: pd.Series, er: pd.Series, vol_pct: pd.Series, cross: pd.Series,
    ) -> list[PanelItem]:
        kind = p.get_str("ma_type").upper()
        close = kit.at(df["close"], i)
        f, s, a = kit.at(fast_ma, i), kit.at(slow_ma, i), kit.at(atr, i)
        sep = kit.div(f - s, a)
        ch, eri, vp = kit.at(chop, i), kit.at(er, i), kit.at(vol_pct, i)
        cr = cross.to_numpy(dtype=np.int64)
        idx = np.flatnonzero(cr[: i + 1] != 0)
        if idx.size:
            since = int(i - idx[-1])
            side_txt = "al alza" if cr[idx[-1]] > 0 else "a la baja"
            cross_val: int | None = since
            cross_read = f"último cruce {side_txt} hace {since} velas"
        else:
            cross_val, cross_read = None, "sin cruces en los datos"
        n_cross = int(np.count_nonzero(cr[max(0, i - CHURN_BARS + 1): i + 1]))
        use_chop = p.get_str("range_filter") == "chop"
        tone: Tone = "neutral"
        if np.isfinite(sep):
            tone = "bull" if sep > 0 else "bear" if sep < 0 else "neutral"
        return [
            kit.item("Medias", f"{kind} {p.get_int('fast')}", f, "price",
                     f"cierre {fsigned((kit.div(close, f) - 1) * 100)} % respecto a la rápida"),
            kit.item("Medias", f"{kind} {p.get_int('slow')}", s, "price",
                     f"cierre {fsigned((kit.div(close, s) - 1) * 100)} % respecto a la lenta"),
            kit.item("Medias", "Separación rápida-lenta", sep, "atr",
                     ("la rápida está por encima: sesgo alcista" if sep > 0 else
                      "la rápida está por debajo: sesgo bajista")
                     + f" ({fnum(abs(sep), 2)} ATR)" if np.isfinite(sep) else "sin datos",
                     tone),
            kit.item("Medias", "Último cruce", cross_val, "int", cross_read),
            kit.item("Medias", f"Cruces en {CHURN_BARS} velas", n_cross, "int",
                     "muchos cruces: mercado lateral, señales falsas probables" if n_cross >= 4
                     else "pocos cruces", "warn" if n_cross >= 4 else "neutral"),
            kit.item("Filtros", "Choppiness(14)", ch, "float",
                     "mercado lateral" if ch >= 61.8 else "tendencia limpia" if ch <= 38.2
                     else "zona intermedia",
                     "warn" if use_chop and ch > p.get_float("chop_max") else "neutral"),
            kit.item("Filtros", "Efficiency ratio", eri, "ratio",
                     "movimiento direccional" if eri >= 0.5 else "movimiento con ruido",
                     "warn" if not use_chop and eri < p.get_float("er_min") else "neutral"),
            kit.item("Filtros", "Percentil de ATR", vp, "float",
                     f"volatilidad en el percentil {fnum(vp, 0)} de las últimas "
                     f"{VOL_LOOKBACK} velas" if np.isfinite(vp) else "sin ventana suficiente",
                     "warn" if p.get_float("vol_min_pct") > 0 and vp < p.get_float("vol_min_pct")
                     else "neutral"),
            kit.item("Filtros", f"ATR({ATR_PERIOD})", a, "price",
                     f"{fpct(kit.div(a, close) * 100, 3)} del precio"),
        ]

    def _checklist(
        self, p: Params, i: int, fast_ma: pd.Series, slow_ma: pd.Series,
        conds: dict[Side, dict[str, pd.Series]], chop: pd.Series, er: pd.Series,
        vol_pct: pd.Series,
    ) -> list[CheckItem]:
        side: Side = "long" if kit.at(fast_ma, i) >= kit.at(slow_ma, i) else "short"
        cs = {name: bool(series.fillna(False).iat[i]) for name, series in conds[side].items()}
        up = side == "long"
        kind = p.get_str("ma_type").upper()
        items = [
            kit.check(f"{kind} {p.get_int('fast')} cruza {'sobre' if up else 'bajo'} la "
                      f"{p.get_int('slow')} en esta vela", cs["cross"],
                      f"evaluado para {'largos' if up else 'cortos'}"),
        ]
        if p.get_str("range_filter") == "chop":
            items.append(kit.check(f"Choppiness ≤ {fnum(p.get_float('chop_max'), 0)}",
                                   cs["regime"], f"CHOP = {fnum(kit.at(chop, i), 1)}"))
        else:
            items.append(kit.check(f"Efficiency ratio ≥ {fnum(p.get_float('er_min'))}",
                                   cs["regime"], f"ER = {fnum(kit.at(er, i))}"))
        if p.get_float("vol_min_pct") > 0:
            items.append(kit.check(
                f"ATR en el percentil ≥ {fnum(p.get_float('vol_min_pct'), 0)}", cs["vol"],
                f"percentil = {fnum(kit.at(vol_pct, i), 0)}"))
        return items


def _ma(close: pd.Series, kind: str, period: int) -> pd.Series:
    """Media del tipo elegido (NaN en series más cortas que su calentamiento)."""
    if kind == "hma":
        return hma(close, period)
    if kind == "kama":
        return kama(close, period)
    return kit.safe_ema(close, period)


def _true(df: pd.DataFrame) -> pd.Series:
    return pd.Series(True, index=df.index)
