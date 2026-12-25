"""T01 — Pullback a la cinta de EMAs en tendencia (referencia de estrategia de tendencia).

Reglas (largo; el corto es el espejo), evaluadas al cierre de la vela ``t``:

1. Cinta ordenada ``EMA_fast > EMA_mid > EMA_slow`` y pendiente de ``EMA_mid``
   positiva en ``slope_bars`` velas.
2. Cinta abierta: ``(EMA_fast - EMA_slow) / ATR >= min_width_atr`` (cinta plana = rango).
3. ADX(14) ``>= adx_min`` (0 desactiva) y, opcional, cierre por encima de la EMA
   del TF superior (``tf * htf_mult``, construida desde ``base_1m``).
4. Pullback en las últimas ``pullback_bars`` velas: mínimo ``<= EMA_fast`` sin
   ningún cierre por debajo de ``EMA_mid``.
5. Gatillo: vela alcista que cierra por encima de ``EMA_fast``.

Entrada a mercado en la apertura siguiente. Stop bajo el mínimo del pullback (o
la EMA lenta) menos ``stop_pad_atr`` ATR, forzado a ``[min_stop_atr, max_stop_atr]``
ATR. Objetivo a ``rr`` R o en el último swing máximo confirmado (con R:R >= 1;
si no, ``rr``). Sin repetición del mismo lado durante ``pullback_bars`` velas.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from intraday import minutes_to_tf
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
    RefLine,
    Side,
    Signal,
    StrategyContext,
    Tone,
)
from structure import last_swing_levels
from trend import ma_ribbon

ADX_PERIOD = 14


@register
class EmaRibbonPullback(Strategy):
    id = "ema_ribbon_pullback"
    name = "Pullback a la cinta de EMAs"
    summary = "Compra retrocesos a la zona EMA rápida-media en tendencia ordenada (y vende el espejo)."
    description = (
        "En tendencia, el precio retrocede a la zona entre la EMA rápida y la media y "
        "reanuda. La cinta (rápida > media > lenta, abierta y con pendiente) define la "
        "tendencia; se entra en la vela que reanuda tras tocar la zona. Filtros opcionales: "
        "ADX y la EMA de una temporalidad mayor. NO usar en rangos o compresiones (EMAs "
        "entrelazadas, cinta plana), tras retrocesos profundos que atraviesan la EMA lenta "
        "ni en 1m, donde la señal es mayormente ruido y las comisiones dominan."
    )
    category = "trend"
    recommended_tfs = ("3m", "5m", "15m", "30m")
    min_bars = 60
    evidence = "folclore"
    evidence_note = (
        "Sin fuente primaria para la regla concreta; las reglas de medias tienen literatura "
        "en diario y en cripto (Hudson y Urquhart 2021) pero no en intradía neto de costes."
    )
    param_specs = (
        ParamSpec(name="fast", label="EMA rápida", kind="int", default=9, min=2, max=50,
                  step=1, group="Cinta", description="Periodo de la EMA rápida."),
        ParamSpec(name="mid", label="EMA media", kind="int", default=21, min=3, max=100,
                  step=1, group="Cinta", description="Periodo de la EMA media."),
        ParamSpec(name="slow", label="EMA lenta", kind="int", default=50, min=5, max=300,
                  step=1, group="Cinta", description="Periodo de la EMA lenta."),
        ParamSpec(name="slope_bars", label="Velas de pendiente", kind="int", default=3,
                  min=1, max=20, group="Cinta", advanced=True,
                  description="La pendiente de la EMA media se mide sobre estas velas."),
        ParamSpec(name="min_width_atr", label="Ancho mínimo (ATR)", kind="float",
                  default=0.5, min=0.0, max=5.0, step=0.1, group="Filtros", advanced=True,
                  description="Distancia mínima EMA rápida-lenta en ATR (cinta plana = rango)."),
        ParamSpec(name="adx_min", label="ADX mínimo", kind="float", default=20.0, min=0.0,
                  max=60.0, step=1.0, group="Filtros",
                  description="ADX(14) mínimo para operar; 0 desactiva el filtro."),
        ParamSpec(name="htf_filter", label="Filtro TF superior", kind="bool", default=True,
                  group="Filtros",
                  description="Exigir el cierre a favor de la EMA del TF superior."),
        ParamSpec(name="htf_mult", label="Multiplicador TF superior", kind="int", default=4,
                  min=2, max=24, group="Filtros", advanced=True,
                  description="TF superior = tf × multiplicador (5m × 4 = 20m)."),
        ParamSpec(name="htf_ema", label="EMA del TF superior", kind="int", default=50, min=5,
                  max=200, group="Filtros",
                  advanced=True, description="Periodo de la EMA del TF superior."),
        ParamSpec(name="pullback_bars", label="Ventana de pullback", kind="int", default=3,
                  min=1, max=10, group="Señal",
                  description="Velas en las que debe haberse tocado la zona; también es el "
                              "enfriamiento entre señales del mismo lado."),
        ParamSpec(name="stop_mode", label="Stop", kind="choice", default="pullback",
                  choices=("pullback", "slow_ema"),
                  choice_labels=("Extremo del pullback", "EMA lenta"), group="Gestión",
                  description="Referencia estructural del stop."),
        ParamSpec(name="atr_period", label="Periodo ATR", kind="int", default=14, min=5,
                  max=50, group="Gestión",
                  advanced=True, description="ATR para márgenes y límites del stop."),
        ParamSpec(name="stop_pad_atr", label="Margen del stop (ATR)", kind="float",
                  default=0.2, min=0.0, max=2.0, step=0.05, group="Gestión", advanced=True,
                  description="Margen más allá de la referencia estructural."),
        ParamSpec(name="min_stop_atr", label="Stop mínimo (ATR)", kind="float", default=1.0,
                  min=0.0, max=3.0, step=0.1, group="Gestión", advanced=True,
                  description="Un stop más estrecho se amplía hasta aquí."),
        ParamSpec(name="max_stop_atr", label="Stop máximo (ATR)", kind="float", default=3.0,
                  min=0.5, max=10.0, step=0.1, group="Gestión", advanced=True,
                  description="Un stop más ancho descarta la operación."),
        ParamSpec(name="target_mode", label="Objetivo", kind="choice", default="rr",
                  choices=("rr", "swing"), choice_labels=("R:R fijo", "Último swing"),
                  group="Gestión", description="R:R fijo o último swing confirmado."),
        ParamSpec(name="rr", label="R:R objetivo", kind="float", default=2.0, min=0.5,
                  max=10.0, step=0.1, group="Gestión", description="Múltiplo de R del T1."),
        ParamSpec(name="swing_bars", label="Velas del swing", kind="int", default=3, min=1,
                  max=10, group="Gestión", advanced=True,
                  description="Velas a cada lado para confirmar un swing (objetivo y niveles)."),
        ParamSpec(name="max_hold_bars", label="Duración máxima (velas)", kind="int",
                  default=48, min=1, max=1000, group="Gestión", advanced=True,
                  description="Salida por tiempo si no se alcanza stop ni objetivo."),
        ParamSpec(name="max_cost_r", label="Coste máximo (R)", kind="float", default=0.35,
                  min=0.05, max=2.0, step=0.05, group="Gestión", advanced=True,
                  description="Por encima de este coste ida y vuelta en R el plan no es viable."),
    )

    def check_params(self, params: Params) -> None:
        if not params.get_int("fast") < params.get_int("mid") < params.get_int("slow"):
            raise ValueError("las EMAs deben cumplir rápida < media < lenta")
        if params.get_float("min_stop_atr") > params.get_float("max_stop_atr"):
            raise ValueError("el stop mínimo no puede superar al máximo")

    book_exit_rule = ("la cinta pierde el orden: largo con EMA(fast) < EMA(mid); corto con "
                      "EMA(fast) > EMA(mid)")

    def book_exit(self, df: pd.DataFrame, params: Params,
                  ctx: StrategyContext) -> dict[Side, pd.Series] | None:
        """The ribbon loses its order: a long exits while EMA(``fast``) < EMA(``mid``), a short
        while EMA(``fast``) > EMA(``mid``) (same :func:`ma_ribbon` as :meth:`compute`)."""
        fast, mid, slow = params.get_int("fast"), params.get_int("mid"), params.get_int("slow")
        rib = ma_ribbon(df["close"], (fast, mid, slow), kind="ema")
        ef, em = rib[f"ema_{fast}"], rib[f"ema_{mid}"]
        return kit.book_sides(df, ef < em, ef > em)

    def warmup_bars(self, params: Params) -> int:
        return max(params.get_int("slow") + params.get_int("slope_bars"),
                   2 * ADX_PERIOD + 1, params.get_int("atr_period") + 1) + 1

    def history_bars(self, params: Params, tf_minutes: int) -> int:
        """La cinta, el ADX y el ATR asentados y, con el filtro del TF superior, su EMA:
        ``htf_ema`` velas de ``tf × htf_mult`` (200 del tf por defecto) solo para existir y
        el triple para asentarse (``kit.ema_bars``). ``warmup_bars`` no la incluye."""
        need = max(super().history_bars(params, tf_minutes),
                   kit.cross_bars(params.get_int("slow")) + params.get_int("slope_bars"),
                   kit.wilder_bars(max(ADX_PERIOD, params.get_int("atr_period"))))
        if params.get_bool("htf_filter"):
            need = max(need, kit.ema_bars(params.get_int("htf_ema"), params.get_int("htf_mult")))
        return need

    def compute(self, df: pd.DataFrame, params: Params, ctx: StrategyContext) -> Analysis:
        p = params
        fast, mid, slow = p.get_int("fast"), p.get_int("mid"), p.get_int("slow")
        pb = p.get_int("pullback_bars")
        o, h, lo, c = (df[k] for k in ("open", "high", "low", "close"))

        rib = ma_ribbon(c, (fast, mid, slow), kind="ema")
        ef, em, es = rib[f"ema_{fast}"], rib[f"ema_{mid}"], rib[f"ema_{slow}"]
        atr = kit.safe_atr(df, p.get_int("atr_period"))
        adx = kit.safe_adx(df, ADX_PERIOD)
        k = p.get_int("slope_bars")
        with np.errstate(invalid="ignore", divide="ignore"):
            slope_atr = (em - em.shift(k)) / k / atr
            width_atr = (ef - es) / atr

        htf_line, htf_label = self._htf(df, p, ctx)
        adx_min = p.get_float("adx_min")
        adx_ok = (adx >= adx_min) if adx_min > 0 else pd.Series(True, index=df.index)
        min_width = p.get_float("min_width_atr")

        def rolling_any(mask: pd.Series) -> pd.Series:
            return mask.astype(float).rolling(pb, min_periods=1).max() > 0

        conds: dict[Side, dict[str, pd.Series]] = {
            "long": {
                "order": (ef > em) & (em > es),
                "slope": slope_atr > 0,
                "width": width_atr >= min_width,
                "adx": adx_ok,
                "htf": (c > htf_line) if htf_line is not None else _true(df),
                "pullback": rolling_any((lo <= ef) & (c >= em)) & ~rolling_any(c < em),
                "trigger": (c > o) & (c > ef),
            },
            "short": {
                "order": (ef < em) & (em < es),
                "slope": slope_atr < 0,
                "width": -width_atr >= min_width,
                "adx": adx_ok,
                "htf": (c < htf_line) if htf_line is not None else _true(df),
                "pullback": rolling_any((h >= ef) & (c <= em)) & ~rolling_any(c > em),
                "trigger": (c < o) & (c < ef),
            },
        }
        closed = kit.closed_mask(df)
        signals = self._signals(df, p, ctx, conds, closed, atr, ef, em, es)

        overlays = self._overlays(df, p, ef, em, es, htf_line, htf_label, adx, slope_atr,
                                  width_atr, signals)
        panes = (
            PaneSpec(id="regime", title=f"Régimen: ADX({ADX_PERIOD})",
                     ref_lines=(RefLine(value=adx_min, label="mínimo", role="warn"),)
                     if adx_min > 0 else ()),
            PaneSpec(id="trend", title=f"Pendiente EMA {mid} y ancho de cinta (ATR)",
                     ref_lines=(RefLine(value=0.0), RefLine(value=min_width, label="ancho mín.",
                                                            role="warn"))),
        )
        last = kit.last_closed_pos(df)
        assert last is not None  # analyze guarantees enough closed bars
        notes = []
        if p.get_bool("htf_filter") and ctx.base_1m is None:
            notes.append("TF superior construido con las velas del propio tf (sin base 1m).")
        return Analysis(
            overlays=overlays, panes=panes,
            panel=self._panel(df, p, ctx, last, ef, em, es, atr, adx, slope_atr, width_atr,
                              htf_line, htf_label),
            checklist=self._checklist(p, last, conds, ef, es, htf_label),
            signals=signals, notes=notes,
        )

    # ------------------------------------------------------------------ pieces
    def _htf(self, df: pd.DataFrame, p: Params,
             ctx: StrategyContext) -> tuple[pd.Series | None, str]:
        if not p.get_bool("htf_filter"):
            return None, ""
        minutes = ctx.tf_minutes * p.get_int("htf_mult")
        label = f"EMA {p.get_int('htf_ema')} de {minutes_to_tf(minutes)}"
        bars = kit.htf_frame(df, ctx, minutes)
        if bars is None:
            return pd.Series(np.nan, index=df.index), label
        htf_ema = kit.safe_ema(bars["close"], p.get_int("htf_ema"))
        return kit.to_ltf(htf_ema, df.index, minutes), label

    def _signals(
        self, df: pd.DataFrame, p: Params, ctx: StrategyContext,
        conds: dict[Side, dict[str, pd.Series]], closed: NDArray[np.bool_], atr: pd.Series,
        ef: pd.Series, em: pd.Series, es: pd.Series,
    ) -> list[Signal]:
        pb = p.get_int("pullback_bars")
        swing_n = p.get_int("swing_bars")
        swings = last_swing_levels(df["high"], df["low"], left=swing_n, right=swing_n)
        rules = StopRules(min_atr=p.get_float("min_stop_atr"),
                          max_atr=p.get_float("max_stop_atr"),
                          max_cost_r=p.get_float("max_cost_r"))
        pad = p.get_float("stop_pad_atr")
        lows = df["low"].to_numpy(dtype=np.float64)
        highs = df["high"].to_numpy(dtype=np.float64)
        fast, mid, slow = p.get_int("fast"), p.get_int("mid"), p.get_int("slow")

        candidates: list[tuple[int, Side]] = []
        for side in ("long", "short"):
            mask = np.ones(len(df), dtype=bool) & closed
            for cond in conds[side].values():
                mask &= cond.fillna(False).to_numpy(dtype=bool)
            candidates += [(int(i), side) for i in np.flatnonzero(mask)]
        candidates.sort()

        out: list[Signal] = []
        last_pos: dict[Side, int] = {"long": -10**9, "short": -10**9}
        for pos, side in candidates:
            if pos - last_pos[side] <= pb:
                continue
            a = kit.at(atr, pos)
            lo_win = slice(max(0, pos - pb), pos + 1)
            if side == "long":
                ref = (float(np.nanmin(lows[lo_win])) if p.get_str("stop_mode") == "pullback"
                       else kit.at(es, pos))
                stop = ref - pad * a
                swing_t = kit.at(swings["last_high"], pos)
            else:
                ref = (float(np.nanmax(highs[lo_win])) if p.get_str("stop_mode") == "pullback"
                       else kit.at(es, pos))
                stop = ref + pad * a
                swing_t = kit.at(swings["last_low"], pos)
            word = "alcista" if side == "long" else "bajista"
            reason = (f"Pullback a la zona EMA {fast}/{mid} con cinta {word} y vela de "
                      "reanudación")
            invalidation = ("Se invalida si el precio toca el stop o cierra al otro lado de "
                            f"la EMA {slow} antes de ejecutar.")
            tags = ("pullback", "trend", *(("htf",) if p.get_bool("htf_filter") else ()))
            # Objetivo estructural (último swing, con R:R >= 1) o, si no vale, R:R fijo.
            attempts: list[tuple[float | None, float | None]] = []
            if p.get_str("target_mode") == "swing" and np.isfinite(swing_t):
                attempts.append((swing_t, None))
            attempts.append((None, p.get_float("rr")))
            for target, rr in attempts:
                res = make_signal(
                    df, pos, ctx, side=side, stop=stop, target=target, rr=rr,
                    min_rr=1.0 if target is not None else None, atr=a, rules=rules,
                    max_hold_bars=p.get_int("max_hold_bars"), reason=reason, tags=tags,
                    invalidation=invalidation,
                )
                if isinstance(res, Signal):
                    out.append(res)
                    last_pos[side] = pos
                    break
        return out

    def _overlays(
        self, df: pd.DataFrame, p: Params, ef: pd.Series, em: pd.Series, es: pd.Series,
        htf_line: pd.Series | None, htf_label: str, adx: pd.Series, slope_atr: pd.Series,
        width_atr: pd.Series, signals: list[Signal],
    ) -> list[Overlay]:
        fast, mid, slow = p.get_int("fast"), p.get_int("mid"), p.get_int("slow")
        swing_n = p.get_int("swing_bars")
        swings = last_swing_levels(df["high"], df["low"], left=swing_n, right=swing_n)
        out: list[Overlay] = [
            kit.band("pullback_zone", f"Zona de pullback (EMA {fast}-{mid})", ef, em,
                     role="muted"),
            kit.line("ema_fast", f"EMA {fast}", ef, role="primary"),
            kit.line("ema_mid", f"EMA {mid}", em, role="secondary", width=2),
            kit.line("ema_slow", f"EMA {slow}", es, role="tertiary", width=2),
        ]
        if htf_line is not None:
            out.append(kit.line("htf_ema", htf_label, htf_line, role="muted", style="dashed",
                                width=2))
        out += [
            kit.segments("swing_highs", "Swing máximo confirmado", kit.steps_to_segments(
                swings["last_high"], df.index, label="SH", min_bars=2), role="bear",
                style="dotted", visible=False),
            kit.segments("swing_lows", "Swing mínimo confirmado", kit.steps_to_segments(
                swings["last_low"], df.index, label="SL", min_bars=2), role="bull",
                style="dotted", visible=False),
            kit.signal_markers(signals),
            kit.line("adx", f"ADX({ADX_PERIOD})", adx, pane="regime", role="primary", decimals=2),
            kit.histogram("ema_slope", f"Pendiente EMA {mid} (ATR/vela)", slope_atr,
                          pane="trend"),
            kit.line("ribbon_width", "Ancho de cinta (ATR)", width_atr, pane="trend",
                     role="tertiary"),
        ]
        return out

    def _panel(
        self, df: pd.DataFrame, p: Params, ctx: StrategyContext, i: int, ef: pd.Series,
        em: pd.Series, es: pd.Series, atr: pd.Series, adx: pd.Series, slope_atr: pd.Series,
        width_atr: pd.Series, htf_line: pd.Series | None, htf_label: str,
    ) -> list[PanelItem]:
        fast, mid, slow = p.get_int("fast"), p.get_int("mid"), p.get_int("slow")
        f, m, s = kit.at(ef, i), kit.at(em, i), kit.at(es, i)
        close = kit.at(df["close"], i)
        a = kit.at(atr, i)
        tone: Tone
        if f > m > s:
            order, tone = f"Alcista ({fast} > {mid} > {slow})", "bull"
        elif f < m < s:
            order, tone = f"Bajista ({fast} < {mid} < {slow})", "bear"
        else:
            order, tone = "Mixta: EMAs entrelazadas", "neutral"
        sl, w, ax = kit.at(slope_atr, i), kit.at(width_atr, i), kit.at(adx, i)
        adx_txt = ("tendencia fuerte" if ax > 25 else "sin tendencia" if ax < 20
                   else "zona gris")
        items = [
            kit.item("Tendencia", "Orden de la cinta", order, "text",
                     "las tres EMAs alineadas" if tone != "neutral" else "sin tendencia clara",
                     tone),
            kit.item("Tendencia", f"Pendiente EMA {mid}", sl, "atr",
                     f"{'sube' if sl > 0 else 'baja'} {fnum(abs(sl))} ATR por vela",
                     kit.tone_of(sl)),
            kit.item("Tendencia", "Ancho de la cinta", abs(w), "atr",
                     "cinta abierta" if abs(w) >= p.get_float("min_width_atr")
                     else "cinta plana: posible rango",
                     "neutral" if abs(w) >= p.get_float("min_width_atr") else "warn"),
            kit.item("Régimen", f"ADX({ADX_PERIOD})", ax, "float", adx_txt,
                     "warn" if ax < p.get_float("adx_min") else "neutral"),
            kit.item("Pullback", f"Distancia a EMA {fast}", kit.div(close - f, a), "atr",
                     f"cierre a {fnum(abs(kit.div(close - f, a)))} ATR "
                     f"{'por encima' if close >= f else 'por debajo'} de la EMA {fast}"),
            kit.item("Volatilidad", f"ATR({p.get_int('atr_period')})", a, "price",
                     f"{fpct(kit.div(a, close) * 100, 3)} del precio"),
        ]
        if htf_line is not None:
            dist = (kit.div(close, kit.at(htf_line, i)) - 1) * 100
            items.append(kit.item(
                "Contexto", f"TF superior ({htf_label})", dist, "pct",
                f"precio {fsigned(dist)} % respecto a la {htf_label}" if np.isfinite(dist)
                else "sin datos suficientes del TF superior",
                kit.tone_of(dist)))
        return items

    def _checklist(
        self, p: Params, i: int, conds: dict[Side, dict[str, pd.Series]], ef: pd.Series,
        es: pd.Series, htf_label: str,
    ) -> list[CheckItem]:
        side: Side = "long" if kit.at(ef, i) >= kit.at(es, i) else "short"
        cs = {name: bool(series.fillna(False).iat[i]) for name, series in conds[side].items()}
        fast, mid, slow = p.get_int("fast"), p.get_int("mid"), p.get_int("slow")
        up = side == "long"
        sign = ">" if up else "<"
        items = [
            kit.check(f"Cinta ordenada ({fast} {sign} {mid} {sign} {slow})", cs["order"],
                      f"evaluado para {'largos' if up else 'cortos'}"),
            kit.check(f"EMA {mid} con pendiente a favor y cinta abierta ≥ "
                      f"{fnum(p.get_float('min_width_atr'))} ATR", cs["slope"] and cs["width"],
                      f"pendiente {'sí' if cs['slope'] else 'no'}, "
                      f"apertura {'sí' if cs['width'] else 'no'}"),
        ]
        if p.get_float("adx_min") > 0:
            items.append(kit.check(f"ADX ≥ {fnum(p.get_float('adx_min'), 0)}", cs["adx"]))
        if p.get_bool("htf_filter"):
            items.append(kit.check(f"Precio {'sobre' if up else 'bajo'} la {htf_label}",
                                   cs["htf"]))
        items += [
            kit.check(f"Pullback a la zona en las últimas {p.get_int('pullback_bars')} velas",
                      cs["pullback"], f"sin cierres al otro lado de la EMA {mid}"),
            kit.check("Vela de reanudación", cs["trigger"],
                      f"{'alcista' if up else 'bajista'} y cierre "
                      f"{'sobre' if up else 'bajo'} la EMA {fast}"),
        ]
        return items


def _true(df: pd.DataFrame) -> pd.Series:
    return pd.Series(True, index=df.index)
