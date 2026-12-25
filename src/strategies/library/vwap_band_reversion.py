"""T03 — Reversión al VWAP desde las bandas ±kσ (referencia de reversión a la media).

Reglas (largo; el corto es el espejo), evaluadas al cierre de la vela ``t``:

1. VWAP anclado a la sesión (día UTC en cripto, Londres en metales; reinicio
   también tras huecos de datos) con bandas de σ ponderada por volumen.
2. Excursión: la vela ``t-1`` cerró por debajo de ``VWAP - k·σ``.
3. Rechazo: la vela ``t`` cierra de nuevo dentro de la banda (y aún bajo el VWAP).
4. Régimen lateral: ADX(14) ``< adx_max`` y efficiency ratio ``< er_max`` (0 desactiva),
   VWAP plano (``|pendiente| < vwap_slope_max`` ATR por vela) y sesión madura
   (al menos ``warmup_minutes`` desde el ancla; las bandas recién ancladas son inestables).
5. Opcional: delta de la vela de rechazo a favor (``2·taker_buy − volumen > 0``).

Entrada a mercado. Stop bajo el mínimo de las 3 últimas velas menos ``stop_pad_atr``
ATR. T1 = VWAP (cierra la operación en la evaluación); T2 = banda opuesta ``+t2_k·σ``.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from sessions import bars_since_anchor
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

ADX_PERIOD = 14
EXCURSION_BARS = 3


@register
class VwapBandReversion(Strategy):
    id = "vwap_band_reversion"
    name = "Reversión al VWAP desde bandas σ"
    summary = "Opera la vuelta al VWAP de sesión tras cerrar fuera de ±2σ, solo en régimen lateral."
    description = (
        "El VWAP de sesión es el precio medio ponderado por volumen; en días de balance las "
        "desviaciones extremas tienden a volver a él. Se entra cuando una vela cierra fuera "
        "de la banda ±kσ y la siguiente cierra de nuevo dentro, con filtro de régimen (ADX y "
        "efficiency ratio bajos, VWAP plano). Objetivo: el VWAP. NO usar en días de tendencia "
        "(el precio camina por la banda y las pérdidas son grandes), con noticias, ni al "
        "inicio de la sesión, cuando pocas velas hacen las bandas inestables."
    )
    category = "mean_reversion"
    recommended_tfs = ("1m", "3m", "5m", "15m")
    session_based = True
    min_bars = 60
    evidence = "folclore"
    evidence_note = (
        "Definición del VWAP documentada (TradingView); su uso como reversión no tiene "
        "respaldo empírico publicado encontrado en la investigación."
    )
    param_specs = (
        kit.anchor_param(),
        ParamSpec(name="band_k", label="Banda de entrada (σ)", kind="float", default=2.0,
                  min=1.0, max=4.0, step=0.1, group="Señal",
                  description="La excursión debe cerrar fuera de VWAP ± k·σ."),
        ParamSpec(name="t2_k", label="T2 en banda opuesta (σ)", kind="float", default=1.0,
                  min=0.0, max=3.0, step=0.1, group="Gestión",
                  description="Segundo objetivo en VWAP ± k·σ del lado contrario; 0 lo omite."),
        ParamSpec(name="warmup_minutes", label="Minutos tras el ancla", kind="int",
                  default=45, min=0, max=600, step=15, group="Filtros",
                  description="No operar hasta que la sesión tenga estos minutos."),
        ParamSpec(name="adx_max", label="ADX máximo", kind="float", default=20.0, min=0.0,
                  max=60.0, step=1.0, group="Filtros",
                  description="Solo con ADX(14) por debajo (régimen lateral); 0 desactiva."),
        ParamSpec(name="er_max", label="Efficiency ratio máximo", kind="float", default=0.35,
                  min=0.0, max=1.0, step=0.05, group="Filtros",
                  description="Solo con ER por debajo (movimiento poco direccional); 0 "
                              "desactiva."),
        ParamSpec(name="er_period", label="Periodo ER", kind="int", default=20, min=5,
                  max=100, group="Filtros",
                  advanced=True, description="Velas del efficiency ratio."),
        ParamSpec(name="vwap_slope_max", label="Pendiente máx. del VWAP (ATR)", kind="float",
                  default=0.1, min=0.0, max=1.0, step=0.01, group="Filtros",
                  description="VWAP plano: |pendiente media de 5 velas| / ATR por debajo; 0 "
                              "desactiva."),
        ParamSpec(name="confirm_delta", label="Exigir delta a favor", kind="bool",
                  default=False, group="Filtros",
                  description="La vela de rechazo debe tener delta de agresión a favor "
                              "(si no hay datos de taker no se exige)."),
        ParamSpec(name="atr_period", label="Periodo ATR", kind="int", default=14, min=5,
                  max=50, group="Gestión",
                  advanced=True, description="ATR para el margen y los límites."),
        ParamSpec(name="stop_pad_atr", label="Margen del stop (ATR)", kind="float",
                  default=0.25, min=0.0, max=2.0, step=0.05, group="Gestión", advanced=True,
                  description="Margen más allá del extremo de la excursión."),
        ParamSpec(name="min_stop_atr", label="Stop mínimo (ATR)", kind="float", default=0.5,
                  min=0.0, max=3.0, step=0.1, group="Gestión", advanced=True,
                  description="Un stop más estrecho se amplía hasta aquí."),
        ParamSpec(name="max_stop_atr", label="Stop máximo (ATR)", kind="float", default=3.0,
                  min=0.5, max=10.0, step=0.1, group="Gestión", advanced=True,
                  description="Un stop más ancho descarta la operación."),
        ParamSpec(name="min_rr", label="R:R mínimo a T1", kind="float", default=1.0,
                  min=0.0, max=5.0, step=0.1, group="Gestión",
                  description="Descarta la señal si el VWAP queda demasiado cerca."),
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
        return max(2 * ADX_PERIOD + 1, params.get_int("er_period") + 1,
                   params.get_int("atr_period") + 1) + 1

    def history_bars(self, params: Params, tf_minutes: int) -> int:
        # la sesión actual desde su ancla (VWAP y bandas), más el ADX y el ATR asentados
        return kit.session_history(tf_minutes, 1, mode=params.get_str("anchor")) + max(
            self.min_bars, self.warmup_bars(params),
            kit.wilder_bars(max(ADX_PERIOD, params.get_int("atr_period"))))

    def compute(self, df: pd.DataFrame, params: Params, ctx: StrategyContext) -> Analysis:
        p = params
        k = p.get_float("band_k")
        t2_k = p.get_float("t2_k")
        h, lo, c = df["high"], df["low"], df["close"]
        anchor_mode = kit.resolve_anchor_mode(p.get_str("anchor"), ctx)
        anchor = kit.session_anchor_for(df.index, ctx, anchor_mode)
        ks = sorted({1.0, k, 3.0} | ({t2_k} if t2_k > 0 else set()))
        vb = vwap_bands(h, lo, c, df["volume"], anchor, ks=ks)
        vwap, sigma = vb.vwap, vb.sigma.where(vb.sigma > 0)
        upper_k, lower_k = vb.upper[str(k)], vb.lower[str(k)]
        atr = kit.safe_atr(df, p.get_int("atr_period"))
        adx = kit.safe_adx(df, ADX_PERIOD)
        er = kit.safe_er(c, p.get_int("er_period"))
        since = bars_since_anchor(anchor)
        with np.errstate(invalid="ignore", divide="ignore"):
            z = (c - vwap) / sigma
            vwap_slope = (vwap - vwap.shift(5)) / 5 / atr
            delta = 2.0 * df["taker_buy_volume"] - df["volume"]
        warm_bars = math.ceil(p.get_int("warmup_minutes") / ctx.tf_minutes)

        adx_max, er_max = p.get_float("adx_max"), p.get_float("er_max")
        slope_max = p.get_float("vwap_slope_max")
        regime = {
            "adx": (adx < adx_max) if adx_max > 0 else _true(df),
            "er": (er < er_max) if er_max > 0 else _true(df),
            "slope": (vwap_slope.abs() < slope_max) if slope_max > 0 else _true(df),
            "session": since >= max(warm_bars, 1),
        }
        prev_c, prev_lower, prev_upper = c.shift(1), lower_k.shift(1), upper_k.shift(1)
        same_session = ~anchor  # la excursión y el rechazo dentro de la misma sesión
        confirm = p.get_bool("confirm_delta")
        no_delta = delta.isna()
        conds: dict[Side, dict[str, pd.Series]] = {
            "long": {
                **regime,
                "excursion": (prev_c < prev_lower) & same_session,
                "reclaim": (c > lower_k) & (c < vwap),
                "delta": (delta > 0) | no_delta if confirm else _true(df),
            },
            "short": {
                **regime,
                "excursion": (prev_c > prev_upper) & same_session,
                "reclaim": (c < upper_k) & (c > vwap),
                "delta": (delta < 0) | no_delta if confirm else _true(df),
            },
        }
        signals = self._signals(df, p, ctx, conds, atr, vwap, sigma)

        last = kit.last_closed_pos(df)
        assert last is not None
        notes = []
        if confirm and bool(no_delta.all()):
            notes.append("Sin datos de taker_buy_volume: el filtro de delta no se aplica.")
        return Analysis(
            overlays=self._overlays(df, p, vb.upper, vb.lower, vwap, z, adx, er, anchor,
                                    signals),
            panes=(
                PaneSpec(id="zscore", title="Distancia al VWAP (σ)", ref_lines=(
                    RefLine(value=k, label=f"+{fnum(k, 1)}σ", role="warn"),
                    RefLine(value=0.0),
                    RefLine(value=-k, label=f"-{fnum(k, 1)}σ", role="warn"))),
                PaneSpec(id="regime", title="Régimen: ADX(14) y ER×100", fixed_range=(0, 100),
                         ref_lines=tuple(
                             RefLine(value=v, label=lbl, role="warn") for v, lbl in (
                                 (adx_max, "ADX máx."), (er_max * 100, "ER máx."))
                             if v > 0)),
            ),
            panel=self._panel(df, p, ctx, last, vwap, sigma, z, adx, er, vwap_slope, since,
                              delta, anchor_mode),
            checklist=self._checklist(p, last, conds, z, warm_bars, adx, er),
            signals=signals, notes=notes,
        )

    # ------------------------------------------------------------------ pieces
    def _signals(
        self, df: pd.DataFrame, p: Params, ctx: StrategyContext,
        conds: dict[Side, dict[str, pd.Series]], atr: pd.Series, vwap: pd.Series,
        sigma: pd.Series,
    ) -> list[Signal]:
        rules = StopRules(min_atr=p.get_float("min_stop_atr"),
                          max_atr=p.get_float("max_stop_atr"),
                          max_cost_r=p.get_float("max_cost_r"))
        pad, k, t2_k = p.get_float("stop_pad_atr"), p.get_float("band_k"), p.get_float("t2_k")
        closed = kit.closed_mask(df)
        lows = df["low"].to_numpy(dtype=np.float64)
        highs = df["high"].to_numpy(dtype=np.float64)
        out: list[Signal] = []
        for side in ("long", "short"):
            mask = closed.copy()
            for cond in conds[side].values():
                mask &= cond.fillna(False).to_numpy(dtype=bool)
            for pos in np.flatnonzero(mask).tolist():
                a, v, s = kit.at(atr, pos), kit.at(vwap, pos), kit.at(sigma, pos)
                win = slice(max(0, pos - EXCURSION_BARS + 1), pos + 1)
                if side == "long":
                    stop = float(np.nanmin(lows[win])) - pad * a
                    t2 = v + t2_k * s if t2_k > 0 else None
                    where = f"-{fnum(k, 1)}σ"
                else:
                    stop = float(np.nanmax(highs[win])) + pad * a
                    t2 = v - t2_k * s if t2_k > 0 else None
                    where = f"+{fnum(k, 1)}σ"
                res = make_signal(
                    df, pos, ctx, side=side, stop=stop, target=v, target2=t2, atr=a,
                    rules=rules, min_rr=p.get_float("min_rr") or None, promote_t2=True,
                    max_hold_bars=p.get_int("max_hold_bars"),
                    reason=f"Cierre de vuelta dentro de la banda {where} tras una excursión, "
                           "en régimen lateral",
                    tags=("mean_reversion", "vwap"),
                    invalidation="Se invalida si el precio toca el stop o el VWAP antes de "
                                 "ejecutar, o si la sesión se reinicia.",
                )
                if isinstance(res, Signal):
                    out.append(res)
        return out

    def _overlays(
        self, df: pd.DataFrame, p: Params, upper: pd.DataFrame, lower: pd.DataFrame,
        vwap: pd.Series, z: pd.Series, adx: pd.Series, er: pd.Series, anchor: pd.Series,
        signals: list[Signal],
    ) -> list[Overlay]:
        k = p.get_float("band_k")
        times = kit.times_of(df)
        zv = z.to_numpy(dtype=np.float64)
        outside = np.flatnonzero(np.abs(np.nan_to_num(zv)) > k)
        excursions = [
            Marker(time=int(times[i]), position="above" if zv[i] > 0 else "below",
                   shape="circle", role="warn")
            for i in outside.tolist()
        ]
        open_at_anchor = df["open"].where(anchor).ffill()
        bar_roles: list[Role | None] = [
            "warn" if np.isfinite(x) and abs(x) > k else None for x in zv.tolist()
        ]
        return [
            kit.band("band_1", "VWAP ±1σ", upper["1.0"], lower["1.0"], role="muted"),
            kit.band("band_k", f"VWAP ±{fnum(k, 1)}σ", upper[str(k)], lower[str(k)],
                     role="secondary", fill=False, style="dashed"),
            kit.band("band_3", "VWAP ±3σ", upper["3.0"], lower["3.0"], role="muted",
                     fill=False, style="dotted", visible=False),
            kit.line("vwap", "VWAP de sesión", vwap, role="primary", width=2),
            kit.segments("session_open", "Apertura de sesión", kit.steps_to_segments(
                open_at_anchor, df.index, label="Apertura"), role="neutral", style="dotted"),
            kit.markers("excursions", f"Cierres fuera de ±{fnum(k, 1)}σ", excursions,
                        role="warn", visible=False),
            kit.signal_markers(signals),
            kit.histogram("zscore", "Distancia al VWAP (σ)", z, pane="zscore", role="tertiary",
                          neg_role="tertiary", bar_roles=bar_roles, decimals=2),
            kit.line("adx", f"ADX({ADX_PERIOD})", adx, pane="regime", role="primary",
                     decimals=2),
            kit.line("er", "Efficiency ratio ×100", er * 100, pane="regime", role="secondary",
                     decimals=2),
        ]

    def _panel(
        self, df: pd.DataFrame, p: Params, ctx: StrategyContext, i: int, vwap: pd.Series,
        sigma: pd.Series, z: pd.Series, adx: pd.Series, er: pd.Series, slope: pd.Series,
        since: pd.Series, delta: pd.Series, anchor_mode: str,
    ) -> list[PanelItem]:
        k = p.get_float("band_k")
        close = kit.at(df["close"], i)
        v, s, zi = kit.at(vwap, i), kit.at(sigma, i), kit.at(z, i)
        ax, eri, sl = kit.at(adx, i), kit.at(er, i), kit.at(slope, i)
        if np.isfinite(zi):
            z_read = (f"precio {fnum(abs(zi), 1)}σ "
                      f"{'por encima' if zi >= 0 else 'por debajo'} del VWAP")
        else:
            z_read = "sin σ: sesión sin volumen o recién anclada"
        z_tone: Tone = "warn" if np.isfinite(zi) and abs(zi) > k else "neutral"
        ratio = kit.div(kit.at(delta, i), kit.at(df["volume"], i)) * 100
        sigma_pct = kit.div(s, close) * 100
        items = [
            kit.item("VWAP", "VWAP de sesión", v, "price",
                     f"cierre {fsigned((kit.div(close, v) - 1) * 100)} % respecto al VWAP"),
            kit.item("VWAP", "Distancia al VWAP", zi, "sigma", z_read, z_tone),
            kit.item("VWAP", "σ de sesión", sigma_pct, "pct",
                     f"una σ equivale a {fpct(sigma_pct, 3)} del precio"),
            kit.item("Régimen", f"ADX({ADX_PERIOD})", ax, "float",
                     "lateral" if ax < 20 else "tendencia fuerte" if ax > 25 else "zona gris",
                     "warn" if p.get_float("adx_max") > 0 and ax >= p.get_float("adx_max")
                     else "neutral"),
            kit.item("Régimen", "Efficiency ratio", eri, "ratio",
                     "movimiento direccional" if eri >= 0.5 else "movimiento con ruido",
                     "warn" if p.get_float("er_max") > 0 and eri >= p.get_float("er_max")
                     else "neutral"),
            kit.item("Régimen", "Pendiente del VWAP", sl, "atr",
                     f"{fsigned(sl)} ATR por vela (media de 5)",
                     "warn" if p.get_float("vwap_slope_max") > 0
                     and abs(sl) >= p.get_float("vwap_slope_max") else "neutral"),
            kit.item("Sesión", "Ancla", kit.ANCHOR_NAMES.get(anchor_mode, anchor_mode), "text",
                     f"activo de clase {ctx.asset_class}"),
            kit.item("Sesión", "Velas desde el ancla", int(kit.at(since, i))
                     if np.isfinite(kit.at(since, i)) else None, "int",
                     f"{fnum(kit.at(since, i) * ctx.tf_minutes / 60, 1)} h de sesión"),
            kit.item("Flujo", "Delta de la vela", ratio, "pct",
                     f"agresión {'compradora' if ratio > 0 else 'vendedora'} neta del "
                     f"{fnum(abs(ratio), 0)} % del volumen" if np.isfinite(ratio)
                     else "sin datos de taker", kit.tone_of(ratio)),
        ]
        return items

    def _checklist(
        self, p: Params, i: int, conds: dict[Side, dict[str, pd.Series]], z: pd.Series,
        warm_bars: int, adx: pd.Series, er: pd.Series,
    ) -> list[CheckItem]:
        k = p.get_float("band_k")
        prev_z = kit.at(z, i - 1)
        side: Side = "short" if np.isfinite(prev_z) and prev_z > 0 else "long"
        cs = {name: bool(series.fillna(False).iat[i]) for name, series in conds[side].items()}
        band = f"{'+' if side == 'short' else '-'}{fnum(k, 1)}σ"
        items: list[CheckItem] = []
        if p.get_float("adx_max") > 0:
            items.append(kit.check(f"ADX < {fnum(p.get_float('adx_max'), 0)}", cs["adx"],
                                   f"ADX = {fnum(kit.at(adx, i), 1)}"))
        if p.get_float("er_max") > 0:
            items.append(kit.check(f"Efficiency ratio < {fnum(p.get_float('er_max'))}",
                                   cs["er"], f"ER = {fnum(kit.at(er, i))}"))
        if p.get_float("vwap_slope_max") > 0:
            items.append(kit.check("VWAP plano", cs["slope"]))
        items += [
            kit.check(f"Sesión madura (≥ {warm_bars} velas desde el ancla)", cs["session"]),
            kit.check(f"Vela previa cerró fuera de {band}", cs["excursion"],
                      f"z previo = {fnum(prev_z)}σ; evaluado para "
                      f"{'cortos' if side == 'short' else 'largos'}"),
            kit.check("Cierre de vuelta dentro de la banda", cs["reclaim"],
                      f"z actual = {fnum(kit.at(z, i))}σ"),
        ]
        if p.get_bool("confirm_delta"):
            items.append(kit.check("Delta de la vela a favor", cs["delta"]))
        return items


def _true(df: pd.DataFrame) -> pd.Series:
    return pd.Series(True, index=df.index)
