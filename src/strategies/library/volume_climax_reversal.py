"""Clímax de volumen (agotamiento) y reversión hacia la media.

Una vela con volumen relativo muy alto y rango expandido, tras un movimiento extendido, que NO
consigue continuar, suele marcar el agotamiento del movimiento. Reglas (corto = clímax comprador;
el largo es el espejo), evaluadas al cierre de la vela ``t``:

1. Volumen: RVOL ``>= rvol_min`` frente a la misma franja horaria de días anteriores (con menos de
   3 días de historia, frente a las 20 velas previas) y rango ``>= range_atr_min`` ATR (medido con
   el ATR de la vela anterior, para que la propia vela no lo diluya).
2. Extensión: el máximo de la vela está a ``>= ext_atr`` ATR sobre la EMA (``ext_mode = ema_atr``) o a
   ``>= ext_sigma`` σ sobre el VWAP de sesión (``ext_mode = vwap_sigma``).
3. Sin continuidad: la vela cierra lejos del extremo (a ``>= wick_frac`` del rango, mecha larga) o,
   con ``use_delta``, cierra al alza con delta de agresión negativo (``delta_divergence_bars``).
4. Confirmación (``confirm_next``): la vela siguiente cierra por debajo del cierre del clímax y con
   cuerpo bajista. Sin confirmación se entra al cierre del propio clímax.

Entrada a mercado contra el movimiento. Stop sobre el máximo del clímax (y de la vela de
confirmación) más ``stop_pad_atr`` ATR. T1 = la media (EMA o VWAP); se descarta la señal si queda a
menos de ``min_rr`` R. Sin volumen no hay clímax medible: avisa y no emite señales.
"""
from __future__ import annotations

import math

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
    Overlay,
    PanelItem,
    PaneSpec,
    RefLine,
    Role,
    Side,
    Signal,
    StrategyContext,
    Tone,
)
from volatility import vwap_bands
from volume import delta_divergence_bars, delta_ratio, volume_delta

ATR_PERIOD = 14
RVOL_LOOKBACK = 20  # días (franja horaria) o velas (RVOL simple) de la línea base
RVOL_MIN_DAYS = 3  # días mínimos de historia para usar el RVOL por franja horaria
SIDES: tuple[Side, Side] = ("long", "short")


@register
class VolumeClimaxReversal(Strategy):
    id = "volume_climax_reversal"
    name = "Reversión tras clímax de volumen"
    summary = ("Opera contra el movimiento tras una vela de volumen extremo que no consigue "
               "continuar, apuntando a la media.")
    description = (
        "Tras un movimiento extendido (lejos de la EMA o del VWAP), una vela con volumen relativo "
        "muy alto y rango expandido que cierra lejos de su extremo (mecha larga) o con el delta "
        "en contra indica que el empuje se agota. Se entra en contra del movimiento cuando la "
        "vela siguiente lo confirma; stop tras el extremo del clímax y objetivo en la media. Es "
        "order flow aproximado: el delta es exacto por vela pero no hay datos intra-vela ni "
        "de libro. NO usar en rupturas con noticias (el clímax puede ser el inicio del movimiento, "
        "no su final), en tendencias fuertes que siguen extendiéndose, con liquidaciones forzadas "
        "ni sin volumen fiable (metales con el mercado subyacente cerrado)."
    )
    category = "volume"
    recommended_tfs = ("3m", "5m", "15m")
    session_based = True
    min_bars = 60
    evidence = "folclore"
    evidence_note = (
        "Concepto clásico de agotamiento (selling / buying climax) sin validación empírica "
        "independiente encontrada; el RVOL por franja horaria sí tiene respaldo como filtro de "
        "contexto (estudios de ORB), pero no para esta señal."
    )
    param_specs = (
        kit.anchor_param(),
        ParamSpec(name="rvol_min", label="Volumen relativo mínimo", kind="float", default=2.5,
                  min=1.5, max=10.0, step=0.1, group="Clímax",
                  description="Veces el volumen normal de esa franja horaria (o de las 20 velas "
                              "previas si no hay 3 días de historia)."),
        ParamSpec(name="range_atr_min", label="Rango mínimo (ATR)", kind="float", default=1.5,
                  min=0.5, max=5.0, step=0.1, group="Clímax",
                  description="Rango de la vela en ATR de la vela anterior."),
        ParamSpec(name="wick_frac", label="Cierre lejos del extremo", kind="float", default=0.5,
                  min=0.2, max=0.9, step=0.05, group="Clímax",
                  description="Fracción del rango entre el cierre y el extremo (0.5 = cierra "
                              "en la mitad opuesta de la vela)."),
        ParamSpec(name="use_delta", label="Aceptar delta contrario", kind="bool", default=True,
                  group="Clímax", advanced=True,
                  description="También vale que la vela cierre en un sentido con el delta de "
                              "agresión en el contrario (si no hay taker, solo cuenta la mecha)."),
        ParamSpec(name="ext_mode", label="Extensión medida contra", kind="choice",
                  default="ema_atr", choices=("ema_atr", "vwap_sigma"),
                  choice_labels=("EMA (en ATR)", "VWAP de sesión (en σ)"), group="Extensión",
                  description="La media de referencia es también el objetivo T1."),
        ParamSpec(name="ext_atr", label="Extensión mínima (ATR)", kind="float", default=2.5,
                  min=1.0, max=8.0, step=0.1, group="Extensión",
                  description="Distancia del extremo de la vela a la EMA, en ATR."),
        ParamSpec(name="ext_sigma", label="Extensión mínima (σ)", kind="float", default=2.0,
                  min=0.5, max=4.0, step=0.1, group="Extensión", advanced=True,
                  description="Distancia del extremo de la vela al VWAP, en σ de sesión."),
        ParamSpec(name="ema_period", label="Periodo de la EMA", kind="int", default=20, min=5,
                  max=100, group="Extensión",
                  advanced=True, description="EMA de referencia (modo EMA)."),
        ParamSpec(name="confirm_next", label="Confirmar con la vela siguiente", kind="bool",
                  default=True, group="Señal",
                  description="Entrar cuando la vela siguiente cierra contra el movimiento; "
                              "desactivado, se entra al cierre del propio clímax."),
        ParamSpec(name="stop_pad_atr", label="Margen del stop (ATR)", kind="float",
                  default=0.25, min=0.0, max=2.0, step=0.05, group="Gestión", advanced=True,
                  description="Margen más allá del extremo del clímax."),
        ParamSpec(name="min_stop_atr", label="Stop mínimo (ATR)", kind="float", default=1.0,
                  min=0.0, max=3.0, step=0.1, group="Gestión", advanced=True,
                  description="Un stop más estrecho se amplía hasta aquí."),
        ParamSpec(name="max_stop_atr", label="Stop máximo (ATR)", kind="float", default=3.5,
                  min=0.5, max=10.0, step=0.1, group="Gestión", advanced=True,
                  description="Un stop más ancho descarta la operación (los clímax son velas "
                              "grandes)."),
        ParamSpec(name="min_rr", label="R:R mínimo a T1", kind="float", default=1.0, min=0.0,
                  max=5.0, step=0.1, group="Gestión",
                  description="Descarta la señal si la media queda demasiado cerca."),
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
        return max(ATR_PERIOD + 2, params.get_int("ema_period"), RVOL_LOOKBACK + 1) + 1

    def history_bars(self, params: Params, tf_minutes: int) -> int:
        # la sesión actual desde su ancla (VWAP) o los días de la línea base del RVOL por
        # franja horaria, que son más: con menos días el RVOL es otro
        return max(kit.session_history(tf_minutes, 1, mode=params.get_str("anchor")),
                   kit.session_bars(tf_minutes, RVOL_LOOKBACK)) + max(
            self.min_bars, self.warmup_bars(params), kit.wilder_bars(ATR_PERIOD),
            kit.ema_bars(params.get_int("ema_period")))

    def compute(self, df: pd.DataFrame, params: Params, ctx: StrategyContext) -> Analysis:
        p = params
        o, h, lo, c, v = (df[k] for k in ("open", "high", "low", "close", "volume"))
        anchor_mode = kit.resolve_anchor_mode(p.get_str("anchor"), ctx)
        anchor = kit.session_anchor_for(df.index, ctx, anchor_mode)
        vb = vwap_bands(h, lo, c, v, anchor, ks=[p.get_float("ext_sigma")])
        vwap, sigma = vb.vwap, vb.sigma.where(vb.sigma > 0)
        ema = kit.safe_ema(c, p.get_int("ema_period"))
        atr = kit.safe_atr(df, ATR_PERIOD)
        atr_prev = atr.shift(1)
        has_volume = bool(np.nansum(v.to_numpy(dtype=np.float64)) > 0)
        rv_res = kit.rvol_auto(v, RVOL_LOOKBACK, min_days=RVOL_MIN_DAYS, period=RVOL_LOOKBACK)
        rv = rv_res.rvol
        delta = volume_delta(v, df["taker_buy_volume"])
        ratio = delta_ratio(v, df["taker_buy_volume"])
        has_taker = bool(delta.notna().any()) and has_volume
        div_bar = delta_divergence_bars(c, delta, open_=o)
        vwap_mode = p.get_str("ext_mode") == "vwap_sigma"
        mean = vwap if vwap_mode else ema
        unit = sigma if vwap_mode else atr_prev
        ext_min = p.get_float("ext_sigma") if vwap_mode else p.get_float("ext_atr")
        with np.errstate(invalid="ignore", divide="ignore"):
            rng = h - lo
            range_x = rng / atr_prev
            up_ext = (h - mean) / unit
            dn_ext = (mean - lo) / unit
            up_far = (h - c) / rng  # el cierre queda lejos del máximo
            dn_far = (c - lo) / rng
        wick = p.get_float("wick_frac")
        use_delta = p.get_bool("use_delta")
        common = {"rvol": rv >= p.get_float("rvol_min"),
                  "range": range_x >= p.get_float("range_atr_min")}
        comps: dict[Side, dict[str, pd.Series]] = {
            "short": {**common, "ext": up_ext >= ext_min,
                      "fail": (up_far >= wick) | ((div_bar & (c > o)) if use_delta
                                                  else _false(df))},
            "long": {**common, "ext": dn_ext >= ext_min,
                     "fail": (dn_far >= wick) | ((div_bar & (c < o)) if use_delta
                                                 else _false(df))},
        }
        climax = {s: _all(comps[s]) for s in SIDES}
        conf_bar: dict[Side, pd.Series] = {
            "short": (c < c.shift(1)) & (c < o),
            "long": (c > c.shift(1)) & (c > o),
        }
        signals = self._signals(df, p, ctx, climax, conf_bar, atr, mean)

        last = kit.last_closed_pos(df)
        assert last is not None
        notes: list[str] = []
        if not has_volume:
            notes.append("Sin volumen en los datos: no se puede medir el clímax de volumen; la "
                         "estrategia no emite señales.")
        elif bool(rv_res.fallback.iloc[last]):
            notes.append(f"Menos de {RVOL_MIN_DAYS} días de historia por franja horaria: el "
                         f"volumen relativo se mide frente a las {RVOL_LOOKBACK} velas previas.")
        if has_volume and use_delta and not has_taker:
            notes.append("Sin taker_buy_volume: el criterio de delta contrario no se aplica "
                         "(solo cuenta la mecha larga).")
        return Analysis(
            overlays=self._overlays(df, p, climax, mean, unit, rv, ratio, signals, vwap_mode),
            panes=(
                PaneSpec(id="rvol", title="Volumen relativo (veces lo normal)",
                         ref_lines=(RefLine(value=p.get_float("rvol_min"), label="umbral",
                                            role="warn"),)),
                PaneSpec(id="delta", title="Delta por vela / volumen (−1 a +1)",
                         fixed_range=(-1, 1), ref_lines=(RefLine(value=0.0),)),
            ),
            panel=self._panel(df, p, last, rv, range_x, up_ext, dn_ext, up_far, ratio, mean,
                              atr, climax, vwap_mode),
            checklist=self._checklist(p, last, comps, climax, conf_bar, rv, range_x, up_ext,
                                      dn_ext, vwap_mode, mean, df),
            signals=signals, notes=notes,
        )

    # ------------------------------------------------------------------ pieces
    def _signals(
        self, df: pd.DataFrame, p: Params, ctx: StrategyContext, climax: dict[Side, pd.Series],
        conf_bar: dict[Side, pd.Series], atr: pd.Series, mean: pd.Series,
    ) -> list[Signal]:
        rules = StopRules(min_atr=p.get_float("min_stop_atr"),
                          max_atr=p.get_float("max_stop_atr"),
                          max_cost_r=p.get_float("max_cost_r"))
        pad, confirm = p.get_float("stop_pad_atr"), p.get_bool("confirm_next")
        closed = kit.closed_mask(df)
        highs = df["high"].to_numpy(dtype=np.float64)
        lows = df["low"].to_numpy(dtype=np.float64)
        out: list[Signal] = []
        for side in SIDES:
            cl = climax[side].fillna(False)
            if confirm:
                trigger = cl.shift(1, fill_value=False) & conf_bar[side].fillna(False)
            else:
                trigger = cl
            for pos in np.flatnonzero(trigger.to_numpy(dtype=bool) & closed).tolist():
                a, m = kit.at(atr, pos), kit.at(mean, pos)
                first = pos - 1 if confirm else pos
                if side == "short":
                    stop = float(np.nanmax(highs[first: pos + 1])) + pad * a
                else:
                    stop = float(np.nanmin(lows[first: pos + 1])) - pad * a
                word = "comprador" if side == "short" else "vendedor"
                res = make_signal(
                    df, pos, ctx, side=side, stop=stop, target=m, atr=a, rules=rules,
                    min_rr=p.get_float("min_rr") or None,
                    max_hold_bars=p.get_int("max_hold_bars"),
                    reason=f"Clímax {word} de volumen sin continuidad"
                           + (", confirmado por la vela siguiente" if confirm else "")
                           + ": reversión hacia la media",
                    tags=("volume", "climax", "exhaustion"),
                    invalidation="Se invalida si el precio supera el extremo del clímax "
                                 f"({fnum(stop, 2)} con el margen) o toca la media antes de "
                                 "ejecutar.",
                )
                if isinstance(res, Signal):
                    out.append(res)
        return out

    def _overlays(
        self, df: pd.DataFrame, p: Params, climax: dict[Side, pd.Series], mean: pd.Series,
        unit: pd.Series, rv: pd.Series, ratio: pd.Series, signals: list[Signal],
        vwap_mode: bool,
    ) -> list[Overlay]:
        times = kit.times_of(df)
        k = p.get_float("ext_sigma") if vwap_mode else p.get_float("ext_atr")
        band_unit = "σ" if vwap_mode else " ATR"
        marks = [Marker(time=int(times[i]), position="above", shape="circle", text="C",
                        role="warn") for i in np.flatnonzero(climax["short"].to_numpy(dtype=bool))]
        marks += [Marker(time=int(times[i]), position="below", shape="circle", text="C",
                         role="warn") for i in np.flatnonzero(climax["long"].to_numpy(dtype=bool))]
        marks.sort(key=lambda m: m.time)
        rv_arr = rv.to_numpy(dtype=np.float64)
        thr = p.get_float("rvol_min")
        bar_roles: list[Role | None] = [
            "warn" if np.isfinite(x) and x >= thr else None for x in rv_arr.tolist()]
        label = "VWAP de sesión" if vwap_mode else f"EMA {p.get_int('ema_period')}"
        return [
            kit.band("ext_band", f"{label} ± {fnum(k, 1)}{band_unit}", mean + k * unit,
                     mean - k * unit, role="muted", fill=False, style="dashed"),
            kit.line("mean", label, mean, role="primary", width=2),
            kit.markers("climax", "Clímax de volumen", marks, role="warn"),
            kit.signal_markers(signals),
            kit.histogram("rvol", "Volumen relativo", rv, pane="rvol", role="tertiary",
                          neg_role="tertiary", bar_roles=bar_roles, decimals=2),
            kit.histogram("delta_ratio", "Delta / volumen", ratio, pane="delta", role="bull",
                          neg_role="bear", decimals=3),
        ]

    def _panel(
        self, df: pd.DataFrame, p: Params, i: int, rv: pd.Series, range_x: pd.Series,
        up_ext: pd.Series, dn_ext: pd.Series, up_far: pd.Series, ratio: pd.Series,
        mean: pd.Series, atr: pd.Series, climax: dict[Side, pd.Series], vwap_mode: bool,
    ) -> list[PanelItem]:
        close, a = kit.at(df["close"], i), kit.at(atr, i)
        rvi, rx = kit.at(rv, i), kit.at(range_x, i)
        ue, de = kit.at(up_ext, i), kit.at(dn_ext, i)
        ext = ue if (math.isfinite(ue) and (not math.isfinite(de) or ue >= de)) else -de
        far = kit.at(up_far, i)
        pos_in_range = 1.0 - far if math.isfinite(far) else float("nan")
        r = kit.at(ratio, i) * 100
        thr, ext_min = p.get_float("rvol_min"), (p.get_float("ext_sigma") if vwap_mode
                                                 else p.get_float("ext_atr"))
        unit = "σ" if vwap_mode else "ATR"
        m = kit.at(mean, i)
        last_clx: tuple[int, Side] | None = None
        for side in SIDES:
            idx = np.flatnonzero(climax[side].to_numpy(dtype=bool)[: i + 1])
            if idx.size and (last_clx is None or int(idx[-1]) > last_clx[0]):
                last_clx = (int(idx[-1]), side)
        tone_ext: Tone = "warn" if math.isfinite(ext) and abs(ext) >= ext_min else "neutral"
        ev_tone: Tone = "neutral"
        ev_value, ev_read = "ninguno", "ningún clímax en los datos"
        if last_clx is not None:
            up = last_clx[1] == "short"
            ev_value = "comprador" if up else "vendedor"
            ev_read = f"hace {i - last_clx[0]} velas"
            ev_tone = "bear" if up else "bull"
        return [
            kit.item("Clímax", "Volumen relativo", rvi, "ratio",
                     f"{fnum(rvi, 1)} veces el volumen normal"
                     + (": volumen extremo" if rvi >= thr else "")
                     if math.isfinite(rvi) else "sin referencia de volumen",
                     "warn" if math.isfinite(rvi) and rvi >= thr else "neutral"),
            kit.item("Clímax", "Rango de la vela", rx, "atr",
                     "rango expandido" if rx >= p.get_float("range_atr_min")
                     else "rango normal" if math.isfinite(rx) else "sin ATR",
                     "warn" if math.isfinite(rx) and rx >= p.get_float("range_atr_min")
                     else "neutral"),
            kit.item("Clímax", "Cierre dentro del rango", pos_in_range, "ratio",
                     "cierra cerca del máximo" if pos_in_range >= 0.7 else
                     "cierra cerca del mínimo" if pos_in_range <= 0.3 else "cierra a mitad de "
                     "la vela" if math.isfinite(pos_in_range) else "vela sin rango"),
            kit.item("Clímax", "Delta de la vela", r, "pct",
                     f"agresión {'compradora' if r > 0 else 'vendedora'} neta del "
                     f"{fnum(abs(r), 0)} % del volumen" if math.isfinite(r)
                     else "sin datos de taker o de volumen", kit.tone_of(r)),
            kit.item("Extensión", f"Extensión sobre la media ({unit})", ext,
                     "sigma" if vwap_mode else "atr",
                     f"extremo {fnum(abs(ext), 1)} {unit} "
                     f"{'sobre' if ext >= 0 else 'bajo'} la media" if math.isfinite(ext)
                     else "sin media o sin σ", tone_ext),
            kit.item("Extensión", "Media de referencia (objetivo)", m, "price",
                     f"{fsigned(kit.div(close - m, m) * 100)} % del cierre respecto a la media"
                     if math.isfinite(m) else "sin datos"),
            kit.item("Señal", "Último clímax", ev_value, "text", ev_read, ev_tone),
            kit.item("Volatilidad", f"ATR({ATR_PERIOD})", a, "price",
                     f"{fpct(kit.div(a, close) * 100, 3)} del precio"),
        ]

    def _checklist(
        self, p: Params, i: int, comps: dict[Side, dict[str, pd.Series]],
        climax: dict[Side, pd.Series], conf_bar: dict[Side, pd.Series], rv: pd.Series,
        range_x: pd.Series, up_ext: pd.Series, dn_ext: pd.Series, vwap_mode: bool,
        mean: pd.Series, df: pd.DataFrame,
    ) -> list[CheckItem]:
        confirm = p.get_bool("confirm_next")
        # Con confirmación, si la vela anterior fue un clímax se evalúa ese clímax (y su confirmación).
        ci = i
        side: Side | None = None
        if confirm and i > 0:
            for s in SIDES:
                if bool(climax[s].iat[i - 1]):
                    ci, side = i - 1, s
        if side is None:
            side = "short" if kit.at(df["close"], ci) >= kit.at(mean, ci) else "long"
        cs = {name: bool(series.fillna(False).iat[ci]) for name, series in comps[side].items()}
        up = side == "short"
        unit = "σ" if vwap_mode else "ATR"
        ext_min = p.get_float("ext_sigma") if vwap_mode else p.get_float("ext_atr")
        ext = kit.at(up_ext if up else dn_ext, ci)
        items = [
            kit.check(f"Volumen relativo ≥ {fnum(p.get_float('rvol_min'), 1)}×", cs["rvol"],
                      f"RVOL = {fnum(kit.at(rv, ci), 1)}×"),
            kit.check(f"Rango ≥ {fnum(p.get_float('range_atr_min'), 1)} ATR", cs["range"],
                      f"rango = {fnum(kit.at(range_x, ci), 1)} ATR"),
            kit.check(f"Extremo a ≥ {fnum(ext_min, 1)} {unit} {'sobre' if up else 'bajo'} la "
                      "media", cs["ext"], f"extensión = {fnum(ext, 1)} {unit}"),
            kit.check("Sin continuidad: cierra lejos del extremo" + (
                " o con delta contrario" if p.get_bool("use_delta") else ""), cs["fail"],
                f"evaluado para {'clímax comprador (corto)' if up else 'clímax vendedor (largo)'}"
                f" en la vela {'anterior' if ci != i else 'actual'}"),
        ]
        if confirm:
            confirmed = ci != i and bool(conf_bar[side].iat[i])
            items.append(kit.check("La vela siguiente confirma (cierre contrario)", confirmed,
                                   "esperando la vela siguiente" if ci == i else
                                   "cierre por debajo del clímax con cuerpo bajista" if up else
                                   "cierre por encima del clímax con cuerpo alcista"))
        return items


def _all(conds: dict[str, pd.Series]) -> pd.Series:
    out: pd.Series | None = None
    for s in conds.values():
        s = s.fillna(False).astype(bool)
        out = s if out is None else (out & s)
    assert out is not None
    return out


def _false(df: pd.DataFrame) -> pd.Series:
    return pd.Series(False, index=df.index)
