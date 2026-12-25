"""T11 — Fade de rango lateral con estocástico (o StochRSI): comprar el suelo, vender el techo.

Reglas (largo; el corto es el espejo), evaluadas al cierre de la vela ``t``:

1. Rango detectado con las ``range_period`` velas ANTERIORES a ``t`` (techo = máximo,
   suelo = mínimo, centro = punto medio): su amplitud está entre ``min_range_atr`` y
   ``max_range_atr`` ATR (``structure.consolidation``) y ADX(14) ``< adx_max``.
2. Posición: el cierre está dentro del rango y en su tercio inferior (``edge_frac``).
3. Gatillo: %K cruza al alza sobre %D y %K de la vela previa estaba en sobreventa
   (``< os_level``). Estocástico lento (k, 3, 3) o StochRSI (14, 14, 3, 3).

Entrada a mercado al cierre. Stop fuera del rango (mínimo entre el suelo y el mínimo de
la vela) menos ``stop_pad_atr`` ATR. T1 = centro del rango; T2 = lado opuesto.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from momentum import stoch_rsi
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
    Side,
    Signal,
    StrategyContext,
    Tone,
)
from structure import consolidation
from trend import stochastic

ADX_PERIOD = 14
ATR_PERIOD = 14
STOCH_SMOOTH = 3
RSI_PERIOD = 14


@register
class StochRangeFade(Strategy):
    id = "stoch_range_fade"
    name = "Fade de rango con estocástico"
    summary = "Compra el suelo y vende el techo de un rango lateral cuando el estocástico gira desde un extremo."
    description = (
        "En un mercado lateral los extremos del oscilador marcan agotamiento hacia los bordes "
        "del rango. Se detecta el rango (Donchian de las velas previas con amplitud acotada "
        "en ATR y ADX bajo) y se compra en el tercio inferior cuando %K cruza al alza sobre "
        "%D desde sobreventa (el espejo arriba), con stop fuera del rango y objetivos en el "
        "centro (T1) y el lado opuesto (T2). NO usar en tendencia (el oscilador se queda "
        "sobrecomprado o sobrevendido durante mucho tiempo), en compresiones previas a "
        "una ruptura ni con periodos cortos de oscilador, que dan muchas señales falsas."
    )
    category = "mean_reversion"
    recommended_tfs = ("3m", "5m", "15m")
    min_bars = 60
    evidence = "folclore"
    evidence_note = (
        "Definición del estocástico documentada (StockCharts); sus propias fuentes admiten "
        "whipsaws y dependencia del régimen, y no hay evidencia empírica abierta del fade "
        "de rangos en perpetuos."
    )
    param_specs = (
        ParamSpec(name="oscillator", label="Oscilador", kind="choice", default="stoch",
                  choices=("stoch", "stochrsi"),
                  choice_labels=("Estocástico lento (k, 3, 3)", "StochRSI (14, 14, 3, 3)"),
                  group="Oscilador",
                  description="El StochRSI es más sensible y da más cruces."),
        ParamSpec(name="k_period", label="Periodo %K", kind="int", default=14, min=5, max=50,
                  group="Oscilador", description="Velas del estocástico lento (no aplica al "
                                                 "StochRSI)."),
        ParamSpec(name="os_level", label="Umbral de extremo", kind="float", default=20.0,
                  min=5.0, max=40.0, step=1.0, group="Oscilador",
                  description="El cruce alcista debe nacer con %K por debajo; el corto "
                              "exige por encima de 100 menos este valor (20 → 20 / 80)."),
        ParamSpec(name="range_period", label="Velas del rango", kind="int", default=20,
                  min=8, max=100, group="Rango",
                  description="Ventana previa que define techo, suelo y centro."),
        ParamSpec(name="min_range_atr", label="Amplitud mínima (ATR)", kind="float",
                  default=2.0, min=0.5, max=10.0, step=0.5, group="Rango",
                  description="Un rango más estrecho deja stops y objetivos demasiado cortos."),
        ParamSpec(name="max_range_atr", label="Amplitud máxima (ATR)", kind="float",
                  default=6.0, min=2.0, max=20.0, step=0.5, group="Rango", advanced=True,
                  description="Un rango más ancho no se considera lateral."),
        ParamSpec(name="adx_max", label="ADX máximo", kind="float", default=25.0, min=0.0,
                  max=60.0, step=1.0, group="Rango",
                  description="Solo con ADX(14) por debajo (sin tendencia); 0 desactiva."),
        ParamSpec(name="edge_frac", label="Zona del borde", kind="float", default=0.33,
                  min=0.1, max=0.5, step=0.01, group="Señal",
                  description="Fracción del rango, desde el suelo (o el techo), donde "
                              "debe cerrar la vela (0.33 = tercio)."),
        ParamSpec(name="stop_pad_atr", label="Margen del stop (ATR)", kind="float",
                  default=0.25, min=0.0, max=2.0, step=0.05, group="Gestión", advanced=True,
                  description="Colchón fuera del rango."),
        ParamSpec(name="min_stop_atr", label="Stop mínimo (ATR)", kind="float", default=0.5,
                  min=0.0, max=3.0, step=0.1, group="Gestión", advanced=True,
                  description="Un stop más estrecho se amplía hasta aquí."),
        ParamSpec(name="max_stop_atr", label="Stop máximo (ATR)", kind="float", default=3.0,
                  min=0.5, max=10.0, step=0.1, group="Gestión", advanced=True,
                  description="Un stop más ancho descarta la operación."),
        ParamSpec(name="min_rr", label="R:R mínimo a T1", kind="float", default=1.0,
                  min=0.0, max=5.0, step=0.1, group="Gestión",
                  description="Descarta la señal si el centro del rango queda demasiado cerca."),
        ParamSpec(name="max_hold_bars", label="Duración máxima (velas)", kind="int",
                  default=24, min=1, max=1000, group="Gestión", advanced=True,
                  description="Salida por tiempo si no se alcanza stop ni objetivo."),
        ParamSpec(name="max_cost_r", label="Coste máximo (R)", kind="float", default=0.35,
                  min=0.05, max=2.0, step=0.05, group="Gestión", advanced=True,
                  description="Por encima de este coste ida y vuelta en R el plan no es viable."),
    )

    def check_params(self, params: Params) -> None:
        if params.get_float("min_range_atr") >= params.get_float("max_range_atr"):
            raise ValueError("la amplitud mínima del rango debe ser menor que la máxima")
        if params.get_float("min_stop_atr") > params.get_float("max_stop_atr"):
            raise ValueError("el stop mínimo no puede superar al máximo")

    def warmup_bars(self, params: Params) -> int:
        return max(2 * ADX_PERIOD + 1, params.get_int("range_period") + 2, ATR_PERIOD + 1,
                   params.get_int("k_period") + 2 * STOCH_SMOOTH, 3 * RSI_PERIOD) + 1

    def history_bars(self, params: Params, tf_minutes: int) -> int:
        """El ADX y el ATR de Wilder asentados: con menos, una señal con el ADX cerca de su
        umbral aparece o no según cuánta historia se cargue."""
        return max(super().history_bars(params, tf_minutes),
                   kit.wilder_bars(max(ADX_PERIOD, ATR_PERIOD)))

    def compute(self, df: pd.DataFrame, params: Params, ctx: StrategyContext) -> Analysis:
        p = params
        h, lo, c = df["high"], df["low"], df["close"]
        n = p.get_int("range_period")
        level, edge = p.get_float("os_level"), p.get_float("edge_frac")
        atr = kit.safe_atr(df, ATR_PERIOD)
        adx = kit.safe_adx(df, ADX_PERIOD)
        k, d = self._oscillator(df, p)

        # Rango definido con las n velas ANTERIORES a t (la vela de señal no lo contamina).
        top = h.rolling(n).max().shift(1)
        bottom = lo.rolling(n).min().shift(1)
        mid = (top + bottom) / 2.0
        with np.errstate(invalid="ignore", divide="ignore"):
            width = top - bottom
            width_atr = width / atr
            pos = (c - bottom) / width.where(width > 0)
        narrow = consolidation(h, lo, c, n, p.get_float("max_range_atr"), ATR_PERIOD
                               ).shift(1, fill_value=False)
        wide_enough = width_atr >= p.get_float("min_range_atr")
        adx_max = p.get_float("adx_max")
        yes = pd.Series(True, index=df.index)
        in_range = narrow & wide_enough & width.gt(0)
        adx_ok = (adx < adx_max) if adx_max > 0 else yes

        cross_up = (k.shift(1) <= d.shift(1)) & (k > d) & (k.shift(1) < level)
        cross_dn = (k.shift(1) >= d.shift(1)) & (k < d) & (k.shift(1) > 100.0 - level)
        conds: dict[Side, dict[str, pd.Series]] = {
            "long": {"range": in_range, "adx": adx_ok,
                     "zone": (pos >= 0) & (pos <= edge), "cross": cross_up},
            "short": {"range": in_range, "adx": adx_ok,
                      "zone": (pos <= 1) & (pos >= 1.0 - edge), "cross": cross_dn},
        }
        signals = self._signals(df, p, ctx, conds, atr, top, bottom, mid)

        last = kit.last_closed_pos(df)
        assert last is not None  # analyze guarantees enough closed bars
        return Analysis(
            overlays=self._overlays(df, p, top, bottom, mid, in_range & adx_ok, width_atr, adx,
                                    k, d, conds, signals),
            panes=self._panes(p),
            panel=self._panel(df, p, last, top, bottom, mid, width_atr, pos, in_range, adx,
                              atr, k, d),
            checklist=self._checklist(df, p, last, conds, width_atr, pos, adx, k, d),
            signals=signals,
        )

    # ------------------------------------------------------------------ pieces
    def _oscillator(self, df: pd.DataFrame, p: Params) -> tuple[pd.Series, pd.Series]:
        nan = pd.Series(np.nan, index=df.index, dtype=np.float64)
        if p.get_str("oscillator") == "stochrsi":
            if len(df) < 3 * RSI_PERIOD:
                return nan, nan
            with np.errstate(invalid="ignore", divide="ignore"):
                res = stoch_rsi(df["close"], RSI_PERIOD, RSI_PERIOD, STOCH_SMOOTH, STOCH_SMOOTH)
            return res.k, res.d
        kp = p.get_int("k_period")
        if len(df) < kp + 2 * STOCH_SMOOTH:
            return nan, nan
        with np.errstate(invalid="ignore", divide="ignore"):
            st = stochastic(df["high"], df["low"], df["close"], kp, STOCH_SMOOTH, STOCH_SMOOTH)
        return st.k, st.d

    def _signals(
        self, df: pd.DataFrame, p: Params, ctx: StrategyContext,
        conds: dict[Side, dict[str, pd.Series]], atr: pd.Series, top: pd.Series,
        bottom: pd.Series, mid: pd.Series,
    ) -> list[Signal]:
        rules = StopRules(min_atr=p.get_float("min_stop_atr"),
                          max_atr=p.get_float("max_stop_atr"),
                          max_cost_r=p.get_float("max_cost_r"))
        pad = p.get_float("stop_pad_atr")
        closed = kit.closed_mask(df)
        lows = df["low"].to_numpy(dtype=np.float64)
        highs = df["high"].to_numpy(dtype=np.float64)
        osc = "StochRSI" if p.get_str("oscillator") == "stochrsi" else "estocástico"
        out: list[Signal] = []
        for side in ("long", "short"):
            mask = closed.copy()
            for cond in conds[side].values():
                mask &= cond.fillna(False).to_numpy(dtype=bool)
            for pos in np.flatnonzero(mask).tolist():
                a, t, b, m = (kit.at(x, pos) for x in (atr, top, bottom, mid))
                if side == "long":
                    stop, target2 = min(b, float(lows[pos])) - pad * a, t
                    where, word = "inferior", "alcista"
                else:
                    stop, target2 = max(t, float(highs[pos])) + pad * a, b
                    where, word = "superior", "bajista"
                res = make_signal(
                    df, pos, ctx, side=side, stop=stop, target=m, target2=target2, atr=a,
                    rules=rules, min_rr=p.get_float("min_rr") or None, promote_t2=True,
                    max_hold_bars=p.get_int("max_hold_bars"),
                    reason=f"Cruce {word} del {osc} desde un extremo en el tercio {where} "
                           "de un rango lateral",
                    tags=("mean_reversion", "range", "stochastic"),
                    invalidation="Se invalida si el precio toca el stop o el centro del "
                                 "rango antes de ejecutar, o si cierra fuera del rango.",
                )
                if isinstance(res, Signal):
                    out.append(res)
        return out

    def _panes(self, p: Params) -> tuple[PaneSpec, ...]:
        level = p.get_float("os_level")
        adx_max = p.get_float("adx_max")
        name = "StochRSI" if p.get_str("oscillator") == "stochrsi" else "Estocástico"
        return (
            PaneSpec(id="stoch", title=f"{name} %K / %D", fixed_range=(0, 100), ref_lines=(
                RefLine(value=100.0 - level, label=fnum(100.0 - level, 0), role="warn"),
                RefLine(value=level, label=fnum(level, 0), role="warn"))),
            PaneSpec(id="width", title="Amplitud del rango (ATR)", ref_lines=(
                RefLine(value=p.get_float("min_range_atr"), label="mín.", role="warn"),
                RefLine(value=p.get_float("max_range_atr"), label="máx.", role="warn"))),
            PaneSpec(id="regime", title=f"Régimen: ADX({ADX_PERIOD})", fixed_range=(0, 100),
                     ref_lines=(RefLine(value=adx_max, label="ADX máx.", role="warn"),)
                     if adx_max > 0 else ()),
        )

    def _overlays(
        self, df: pd.DataFrame, p: Params, top: pd.Series, bottom: pd.Series, mid: pd.Series,
        valid: pd.Series, width_atr: pd.Series, adx: pd.Series, k: pd.Series, d: pd.Series,
        conds: dict[Side, dict[str, pd.Series]], signals: list[Signal],
    ) -> list[Overlay]:
        times = kit.times_of(df)
        ok = valid.fillna(False)
        markers: list[Marker] = []
        sides: tuple[tuple[Side, Role], ...] = (("long", "bull"), ("short", "bear"))
        for side, role in sides:
            cross = conds[side]["cross"].fillna(False).to_numpy(dtype=bool)
            fits = (conds[side]["range"] & conds[side]["adx"] & conds[side]["zone"]
                    ).fillna(False).to_numpy(dtype=bool)
            for i in np.flatnonzero(cross).tolist():
                markers.append(Marker(
                    time=int(times[i]), position="below" if side == "long" else "above",
                    shape="circle", role=role if fits[i] else "muted"))
        markers.sort(key=lambda m: m.time)
        name = "StochRSI" if p.get_str("oscillator") == "stochrsi" else "Estocástico"
        return [
            kit.band("range", "Rango lateral detectado", top.where(ok), bottom.where(ok),
                     role="secondary", fill=True),
            kit.line("range_mid", "Centro del rango (T1)", mid.where(ok), role="primary",
                     style="dashed"),
            kit.markers("crosses", "Cruces desde un extremo (gris: fuera del setup)", markers,
                        role="neutral", visible=False),
            kit.signal_markers(signals),
            kit.line("stoch_k", f"{name} %K", k, pane="stoch", role="primary", decimals=2),
            kit.line("stoch_d", f"{name} %D", d, pane="stoch", role="secondary", decimals=2),
            kit.line("width_atr", "Amplitud del rango", width_atr, pane="width",
                     role="tertiary", decimals=2),
            kit.line("adx", f"ADX({ADX_PERIOD})", adx, pane="regime", role="primary",
                     decimals=2),
        ]

    def _panel(
        self, df: pd.DataFrame, p: Params, i: int, top: pd.Series, bottom: pd.Series,
        mid: pd.Series, width_atr: pd.Series, pos: pd.Series, in_range: pd.Series,
        adx: pd.Series, atr: pd.Series, k: pd.Series, d: pd.Series,
    ) -> list[PanelItem]:
        close, a = kit.at(df["close"], i), kit.at(atr, i)
        t, b, m = kit.at(top, i), kit.at(bottom, i), kit.at(mid, i)
        w, ps, ax = kit.at(width_atr, i), kit.at(pos, i), kit.at(adx, i)
        ki, di = kit.at(k, i), kit.at(d, i)
        level, edge = p.get_float("os_level"), p.get_float("edge_frac")
        detected = bool(in_range.iat[i]) and (not p.get_float("adx_max") > 0
                                              or ax < p.get_float("adx_max"))
        z_tone: Tone
        if not np.isfinite(ps):
            zone, z_tone = "sin datos de rango suficientes", "neutral"
        elif ps < 0:
            zone, z_tone = "cierre bajo el suelo: ruptura, no es fade", "warn"
        elif ps > 1:
            zone, z_tone = "cierre sobre el techo: ruptura, no es fade", "warn"
        elif ps <= edge:
            zone, z_tone = "en la zona del suelo: candidato a largo", "bull"
        elif ps >= 1.0 - edge:
            zone, z_tone = "en la zona del techo: candidato a corto", "bear"
        else:
            zone, z_tone = "en el centro del rango: sin ventaja", "neutral"
        k_read = ("sobreventa" if ki < level else "sobrecompra" if ki > 100.0 - level
                  else "zona neutra")
        k_tone: Tone = "bull" if ki < level else "bear" if ki > 100.0 - level else "neutral"
        rr_long = kit.div(m - close, close - b + p.get_float("stop_pad_atr") * a)
        rr_short = kit.div(close - m, t - close + p.get_float("stop_pad_atr") * a)
        rr = rr_long if np.isfinite(ps) and ps < 0.5 else rr_short
        return [
            kit.item("Rango", "Rango lateral", "sí" if detected else "no", "text",
                     f"amplitud {fnum(w)} ATR, ADX {fnum(ax, 1)}" if detected
                     else "no hay rango acotado y sin tendencia: no se opera",
                     "neutral" if detected else "warn"),
            kit.item("Rango", "Techo", t, "price",
                     f"{fnum(kit.div(t - close, a))} ATR sobre el cierre"),
            kit.item("Rango", "Suelo", b, "price",
                     f"{fnum(kit.div(close - b, a))} ATR bajo el cierre"),
            kit.item("Rango", "Posición del cierre", ps, "ratio", zone, z_tone),
            kit.item("Oscilador", "%K", ki, "float", k_read, k_tone),
            kit.item("Oscilador", "%D", di, "float",
                     "%K por encima de %D (giro al alza)" if ki > di
                     else "%K por debajo de %D (giro a la baja)", kit.tone_of(ki - di)),
            kit.item("Régimen", f"ADX({ADX_PERIOD})", ax, "float",
                     "sin tendencia" if ax < 20 else "tendencia fuerte" if ax > 25
                     else "zona gris",
                     "warn" if p.get_float("adx_max") > 0 and ax >= p.get_float("adx_max")
                     else "neutral"),
            kit.item("Plan", "R:R estimado hasta el centro", rr, "r",
                     "con stop fuera del rango; si es bajo, las comisiones pesan"
                     if np.isfinite(rr) else "sin datos suficientes",
                     "warn" if np.isfinite(rr) and rr < p.get_float("min_rr") else "neutral"),
            kit.item("Volatilidad", f"ATR({ATR_PERIOD})", a, "price",
                     f"{fpct(kit.div(a, close) * 100, 3)} del precio"),
        ]

    def _checklist(
        self, df: pd.DataFrame, p: Params, i: int, conds: dict[Side, dict[str, pd.Series]],
        width_atr: pd.Series, pos: pd.Series, adx: pd.Series, k: pd.Series, d: pd.Series,
    ) -> list[CheckItem]:
        ps = kit.at(pos, i)
        side: Side = "short" if np.isfinite(ps) and ps > 0.5 else "long"
        up = side == "long"
        cs = {name: bool(s.fillna(False).iat[i]) for name, s in conds[side].items()}
        level = p.get_float("os_level")
        items = [
            kit.check(
                f"Rango lateral de {fnum(p.get_float('min_range_atr'), 1)}-"
                f"{fnum(p.get_float('max_range_atr'), 1)} ATR", cs["range"],
                f"amplitud = {fnum(kit.at(width_atr, i))} ATR"),
        ]
        if p.get_float("adx_max") > 0:
            items.append(kit.check(f"ADX < {fnum(p.get_float('adx_max'), 0)}", cs["adx"],
                                   f"ADX = {fnum(kit.at(adx, i), 1)}"))
        items += [
            kit.check(f"Cierre en el tercio {'inferior' if up else 'superior'} del rango "
                      "(sin romperlo)", cs["zone"],
                      f"posición = {fnum(ps)}; evaluado para {'largos' if up else 'cortos'}"),
            kit.check(
                f"%K cruza {'sobre' if up else 'bajo'} %D desde "
                f"{'sobreventa' if up else 'sobrecompra'} ({fnum(level if up else 100.0 - level, 0)})",
                cs["cross"], f"%K = {fnum(kit.at(k, i), 1)}, %D = {fnum(kit.at(d, i), 1)}"),
        ]
        return items

