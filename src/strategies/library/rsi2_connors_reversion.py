"""T10 — Reversión corta estilo Connors: RSI(2) en extremo a favor de la tendencia de fondo.

Reglas (largo; el corto es el espejo), evaluadas al cierre de la vela ``t``:

1. Tendencia de fondo a favor: cierre por encima de la SMA/EMA larga del propio TF
   (``trend_len``, 200 por defecto) o de la EMA(50) de un TF superior (``tf × htf_mult``,
   construido desde ``base_1m``). También puede desactivarse (opera ambos lados).
2. Extremo del oscilador: RSI(2) de Wilder ``< os_level`` (10 por defecto; el corto exige
   ``> 100 - os_level``). Opcionalmente el RSI de Connors compuesto (RSI(3), RSI de la
   racha y percent rank del ROC) con los mismos umbrales.
3. Recorrido hasta la salida: el cierre está por debajo de la SMA(``exit_ma``) (5 por
   defecto), que es la salida clásica de Connors.
4. Enfriamiento: no repite el mismo lado durante ``cooldown_bars`` velas.

Entrada a mercado al cierre. El original NO usa stop-loss (Connors comprobó que lo
empeoraba en acciones diarias): aquí se añade uno por ATR porque en perpetuos
apalancados un stop duro es obligatorio. T1 = ``rr`` veces el riesgo por defecto (con el
stop ampliado para cubrir comisiones, la SMA de salida casi nunca paga el R:R neto mínimo
de 1) o la SMA(``exit_ma``) del momento de la señal; salida por tiempo tras
``max_hold_bars`` velas.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from intraday import minutes_to_tf
from momentum import connors_rsi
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
from trend import sma

RSI_PERIOD = 2
ATR_PERIOD = 14
HTF_EMA = 50
CRSI_WARMUP = 102


@register
class Rsi2ConnorsReversion(Strategy):
    id = "rsi2_connors_reversion"
    name = "Reversión RSI(2) estilo Connors"
    summary = "Compra caídas extremas de RSI(2) a favor de la tendencia de fondo y sale en la SMA(5)."
    description = (
        "Un retroceso muy brusco de corto plazo dentro de una tendencia mayor suele rebotar. "
        "Se compra cuando el RSI(2) baja de 10 con el precio por encima de la media larga "
        "(SMA/EMA 200 del TF o tendencia del TF superior) y se vende el espejo. La salida "
        "clásica de Connors es cerrar por encima de la SMA(5); aquí se traduce a un objetivo "
        "en esa media y a una duración máxima corta. El método original NO usa stop-loss; "
        "aquí se añade uno por ATR porque en perpetuos apalancados es obligatorio. Gana "
        "mucho más a menudo de lo que pierde, pero con ganancias pequeñas frente a "
        "pérdidas grandes: las comisiones pesan. NO usar en caídas en cascada o con "
        "liquidaciones (el RSI(2) se queda en extremo y el precio sigue), con noticias, ni "
        "en 1m, donde la señal es sobre todo ruido."
    )
    category = "mean_reversion"
    recommended_tfs = ("5m", "15m", "30m")
    min_bars = 60
    evidence = "mixta"
    evidence_note = (
        "Backtests de Connors y Alvarez en acciones diarias (1995-2007) sin costes ni "
        "corrección de data mining; pruebas independientes divergen y no hay respaldo en "
        "intradía de perpetuos."
    )
    param_specs = (
        ParamSpec(name="oscillator", label="Oscilador", kind="choice", default="rsi2",
                  choices=("rsi2", "connors"),
                  choice_labels=("RSI(2) de Wilder", "RSI de Connors (3, 2, 100)"),
                  group="Señal",
                  description="RSI(2) clásico o el RSI de Connors compuesto (más lento y "
                              "más selectivo; necesita 100 velas de historia)."),
        ParamSpec(name="os_level", label="Umbral de extremo", kind="float", default=10.0,
                  min=1.0, max=30.0, step=1.0, group="Señal",
                  description="Largo si el oscilador baja de este valor; corto si supera "
                              "100 menos este valor (10 → 10 / 90)."),
        ParamSpec(name="cooldown_bars", label="Enfriamiento (velas)", kind="int", default=0,
                  min=0, max=100, group="Señal", advanced=True,
                  description="No repite señal del mismo lado durante estas velas (una "
                              "caída larga mantiene el RSI(2) en extremo muchas velas)."),
        ParamSpec(name="trend_mode", label="Filtro de tendencia", kind="choice",
                  default="sma", choices=("sma", "ema", "htf", "off"),
                  choice_labels=("SMA larga del TF", "EMA larga del TF",
                                 "EMA(50) del TF superior", "Sin filtro"),
                  group="Tendencia",
                  description="Solo largos sobre la media y solo cortos bajo ella. 'Sin "
                              "filtro' opera ambos lados en cualquier régimen."),
        ParamSpec(name="trend_len", label="Periodo de la media larga", kind="int",
                  default=200, min=20, max=500, step=10, group="Tendencia",
                  description="Periodo de la SMA/EMA del filtro (200 en el original). No "
                              "aplica al TF superior (EMA(50) fija)."),
        ParamSpec(name="htf_mult", label="Multiplicador TF superior", kind="int", default=4,
                  min=2, max=24, group="Tendencia", advanced=True,
                  description="TF superior = tf × multiplicador (5m × 4 = 20m); solo con el "
                              "filtro del TF superior."),
        ParamSpec(name="exit_ma", label="Media de salida (SMA)", kind="int", default=5,
                  min=2, max=50, group="Gestión",
                  description="T1 en la SMA de este periodo (5 en el original)."),
        ParamSpec(name="target_mode", label="Objetivo", kind="choice", default="rr",
                  choices=("sma", "rr"), choice_labels=("SMA de salida", "R:R fijo"),
                  group="Gestión",
                  description="T1 a un múltiplo fijo del riesgo o en la media corta (con el suelo "
                              "de stop por coste la SMA rara vez paga 1R neto)."),
        ParamSpec(name="rr", label="R:R objetivo", kind="float", default=2.0, min=0.3,
                  max=5.0, step=0.1, group="Gestión",
                  description="Múltiplo de R del T1 (solo con objetivo R:R fijo)."),
        ParamSpec(name="stop_atr", label="Stop (ATR)", kind="float", default=2.0, min=0.5,
                  max=6.0, step=0.1, group="Gestión",
                  description="Distancia del stop a la entrada en ATR(14). El original no "
                              "lleva stop: este es el añadido obligatorio en perpetuos."),
        ParamSpec(name="min_rr", label="R:R mínimo a T1", kind="float", default=1.0,
                  min=0.0, max=5.0, step=0.05, group="Gestión",
                  description="Descarta la señal si la media de salida queda demasiado "
                              "cerca del cierre; 0 desactiva."),
        ParamSpec(name="max_hold_bars", label="Duración máxima (velas)", kind="int",
                  default=12, min=1, max=1000, group="Gestión", advanced=True,
                  description="Salida por tiempo si no se alcanza stop ni objetivo."),
        ParamSpec(name="max_cost_r", label="Coste máximo (R)", kind="float", default=0.35,
                  min=0.05, max=2.0, step=0.05, group="Gestión", advanced=True,
                  description="Por encima de este coste ida y vuelta en R el plan no es viable."),
    )

    book_exit_rule = ("largo: cierre por encima de la SMA(exit_ma); corto: por debajo "
                      "(salida de Connors)")

    def book_exit(self, df: pd.DataFrame, params: Params,
                  ctx: StrategyContext) -> dict[Side, pd.Series] | None:
        """Connors' original exit: a long exits on a close above the SMA(``exit_ma``), a short
        on a close below it."""
        c = df["close"]
        exit_ma = sma(c, params.get_int("exit_ma"))
        return kit.book_sides(df, c > exit_ma, c < exit_ma)

    def warmup_bars(self, params: Params) -> int:
        # La media larga NO bloquea el análisis: mientras no hay historia se muestra el
        # contexto y se avisa de cuántas velas faltan.
        return ATR_PERIOD + 2

    def history_bars(self, params: Params, tf_minutes: int) -> int:
        """La media del filtro (``warmup_bars`` no la incluye) más un margen.

        SMA: su periodo, exacta desde que existe. EMA y EMA del TF superior: además, sus velas
        de asentamiento (``kit.ema_bars``). El margen son las velas en que ya puede haber señales
        antes de la ventana: el enfriamiento es una cadena (cada señal tapa a las siguientes) y
        hay que haberla empezado antes para que sea la misma.
        """
        mode = params.get_str("trend_mode")
        need = kit.wilder_bars(ATR_PERIOD)
        if mode == "sma":
            need = max(need, params.get_int("trend_len"))
        elif mode == "ema":
            need = max(need, kit.ema_bars(params.get_int("trend_len")))
        elif mode == "htf":
            need = max(need, kit.ema_bars(HTF_EMA, params.get_int("htf_mult")))
        if params.get_str("oscillator") == "connors":
            need = max(need, CRSI_WARMUP)
        return need + max(self.min_bars, kit.cooldown_history(params.get_int("cooldown_bars")))

    def compute(self, df: pd.DataFrame, params: Params, ctx: StrategyContext) -> Analysis:
        p = params
        c = df["close"]
        level = p.get_float("os_level")
        mode = p.get_str("trend_mode")

        osc, crsi_parts = self._oscillator(c, p)
        exit_ma = sma(c, p.get_int("exit_ma"))
        atr = kit.safe_atr(df, ATR_PERIOD)
        trend_line, trend_label = self._trend(df, p, ctx)

        if trend_line is None:  # sin filtro: ambos lados
            up_ok = down_ok = pd.Series(True, index=df.index)
        else:
            up_ok, down_ok = c > trend_line, c < trend_line
        conds: dict[Side, dict[str, pd.Series]] = {
            "long": {"trend": up_ok, "extreme": osc < level, "room": c < exit_ma},
            "short": {"trend": down_ok, "extreme": osc > 100.0 - level, "room": c > exit_ma},
        }
        signals = self._signals(df, p, ctx, conds, atr, exit_ma, osc)

        last = kit.last_closed_pos(df)
        assert last is not None  # analyze guarantees enough closed bars
        notes: list[str] = []
        if mode == "off":
            notes.append("Sin filtro de tendencia: en tendencias fuertes el RSI(2) puede "
                         "permanecer en extremo mientras el precio sigue.")
        if trend_line is not None and not bool(np.isfinite(trend_line.to_numpy()).any()):
            notes.append(f"Faltan velas para calcular el filtro ({trend_label}): "
                         "todavía no hay señales.")
        if mode == "htf" and ctx.base_1m is None:
            notes.append("TF superior construido con las velas del propio tf (sin base 1m).")
        if p.get_str("oscillator") == "connors" and len(df) < CRSI_WARMUP:
            notes.append("El RSI de Connors necesita 100 velas de historia: todavía no "
                         "hay señales.")
        return Analysis(
            overlays=self._overlays(df, p, trend_line, trend_label, exit_ma, osc, conds,
                                    signals),
            panes=(self._pane(p),),
            panel=self._panel(df, p, ctx, last, osc, crsi_parts, trend_line, trend_label,
                              exit_ma, atr),
            checklist=self._checklist(df, p, last, conds, osc, trend_line, trend_label,
                                      exit_ma, atr),
            signals=signals, notes=notes,
        )

    # ------------------------------------------------------------------ pieces
    def _oscillator(self, c: pd.Series, p: Params) -> tuple[pd.Series, pd.DataFrame | None]:
        if p.get_str("oscillator") == "connors":
            if len(c) < CRSI_WARMUP:
                nan = pd.Series(np.nan, index=c.index, dtype=np.float64)
                return nan, None
            res = connors_rsi(c, 3, 2, 100)
            parts = pd.DataFrame({"rsi": res.rsi, "streak_rsi": res.streak_rsi,
                                  "percent_rank": res.percent_rank})
            return res.connors_rsi, parts
        return kit.safe_rsi(c, RSI_PERIOD), None

    def _trend(self, df: pd.DataFrame, p: Params,
               ctx: StrategyContext) -> tuple[pd.Series | None, str]:
        mode, n = p.get_str("trend_mode"), p.get_int("trend_len")
        c = df["close"]
        if mode == "off":
            return None, ""
        if mode == "sma":
            line = sma(c, n) if len(c) >= n else pd.Series(np.nan, index=df.index)
            return line.astype(np.float64), f"SMA {n}"
        if mode == "ema":
            return kit.safe_ema(c, n), f"EMA {n}"
        minutes = ctx.tf_minutes * p.get_int("htf_mult")
        label = f"EMA {HTF_EMA} de {minutes_to_tf(minutes)}"
        bars = kit.htf_frame(df, ctx, minutes)
        if bars is None:
            return pd.Series(np.nan, index=df.index), label
        return kit.to_ltf(kit.safe_ema(bars["close"], HTF_EMA), df.index, minutes), label

    def _signals(
        self, df: pd.DataFrame, p: Params, ctx: StrategyContext,
        conds: dict[Side, dict[str, pd.Series]], atr: pd.Series, exit_ma: pd.Series,
        osc: pd.Series,
    ) -> list[Signal]:
        rules = StopRules(min_atr=0.0, max_atr=p.get_float("stop_atr") + 1.0,
                          max_cost_r=p.get_float("max_cost_r"))
        closed = kit.closed_mask(df)
        close = df["close"].to_numpy(dtype=np.float64)
        stop_atr, cooldown = p.get_float("stop_atr"), p.get_int("cooldown_bars")
        use_sma = p.get_str("target_mode") == "sma"
        candidates: list[tuple[int, Side]] = []
        for side in ("long", "short"):
            mask = closed.copy()
            for cond in conds[side].values():
                mask &= cond.fillna(False).to_numpy(dtype=bool)
            candidates += [(int(i), side) for i in np.flatnonzero(mask)]
        candidates.sort()
        osc_name = "RSI de Connors" if p.get_str("oscillator") == "connors" else "RSI(2)"
        out: list[Signal] = []
        last_pos: dict[Side, int] = {"long": -10**9, "short": -10**9}
        for pos, side in candidates:
            if pos - last_pos[side] <= cooldown:
                continue
            a = kit.at(atr, pos)
            direction = 1.0 if side == "long" else -1.0
            stop = close[pos] - direction * stop_atr * a
            word = "sobreventa" if side == "long" else "sobrecompra"
            res = make_signal(
                df, pos, ctx, side=side, stop=stop,
                target=kit.at(exit_ma, pos) if use_sma else None,
                rr=None if use_sma else p.get_float("rr"),
                atr=a, rules=rules, min_rr=(p.get_float("min_rr") or None) if use_sma else None,
                max_hold_bars=p.get_int("max_hold_bars"),
                reason=f"{osc_name} = {fnum(kit.at(osc, pos), 1)} ({word} extrema) a favor de "
                       f"la tendencia de fondo; rebote hacia la SMA({p.get_int('exit_ma')})",
                tags=("mean_reversion", "rsi2", "connors"),
                invalidation="Se invalida si el precio toca el stop o la media de salida "
                             "antes de ejecutar, o si la tendencia de fondo se rompe.",
            )
            if isinstance(res, Signal):
                out.append(res)
                last_pos[side] = pos
        return out

    def _pane(self, p: Params) -> PaneSpec:
        level = p.get_float("os_level")
        name = "RSI de Connors" if p.get_str("oscillator") == "connors" else "RSI(2)"
        return PaneSpec(
            id="osc", title=f"{name} y umbrales de extremo", fixed_range=(0, 100),
            ref_lines=(RefLine(value=100.0 - level, label=fnum(100.0 - level, 0), role="warn"),
                       RefLine(value=50.0, role="muted"),
                       RefLine(value=level, label=fnum(level, 0), role="warn")))

    def _overlays(
        self, df: pd.DataFrame, p: Params, trend_line: pd.Series | None, trend_label: str,
        exit_ma: pd.Series, osc: pd.Series, conds: dict[Side, dict[str, pd.Series]],
        signals: list[Signal],
    ) -> list[Overlay]:
        times = kit.times_of(df)
        out: list[Overlay] = []
        if trend_line is not None:
            out.append(kit.line("trend_ma", trend_label, trend_line, role="tertiary", width=2))
        out.append(kit.line("exit_ma", f"SMA {p.get_int('exit_ma')} (salida)", exit_ma,
                            role="secondary"))
        extremes: list[Marker] = []
        sides: tuple[tuple[Side, Role], ...] = (("long", "bull"), ("short", "bear"))
        for side, role in sides:
            ext = conds[side]["extreme"].fillna(False).to_numpy(dtype=bool)
            trend = conds[side]["trend"].fillna(False).to_numpy(dtype=bool)
            for i in np.flatnonzero(ext).tolist():
                extremes.append(Marker(
                    time=int(times[i]), position="below" if side == "long" else "above",
                    shape="circle", role=role if trend[i] else "muted"))
        extremes.sort(key=lambda m: m.time)
        out += [
            kit.markers("extremes", "Oscilador en extremo (gris: contra la tendencia)",
                        extremes, role="warn", visible=False),
            kit.signal_markers(signals),
        ]
        name = "RSI de Connors" if p.get_str("oscillator") == "connors" else "RSI(2)"
        out.append(kit.line("osc", name, osc, pane="osc", role="primary", decimals=2))
        return out

    def _panel(
        self, df: pd.DataFrame, p: Params, ctx: StrategyContext, i: int, osc: pd.Series,
        parts: pd.DataFrame | None, trend_line: pd.Series | None, trend_label: str,
        exit_ma: pd.Series, atr: pd.Series,
    ) -> list[PanelItem]:
        level = p.get_float("os_level")
        close = kit.at(df["close"], i)
        r, a, ex = kit.at(osc, i), kit.at(atr, i), kit.at(exit_ma, i)
        name = "RSI de Connors" if p.get_str("oscillator") == "connors" else "RSI(2)"
        r_tone: Tone
        if not np.isfinite(r):
            r_read, r_tone = "sin datos suficientes", "neutral"
        elif r < level:
            r_read, r_tone = "sobreventa extrema: candidato a largo", "bull"
        elif r > 100.0 - level:
            r_read, r_tone = "sobrecompra extrema: candidato a corto", "bear"
        else:
            r_read, r_tone = "sin extremo: nada que hacer", "neutral"
        items = [kit.item("Oscilador", name, r, "float", r_read, r_tone)]
        if parts is not None:
            pr = kit.at(parts["percent_rank"], i)
            items.append(kit.item(
                "Oscilador", "Percent rank del ROC", pr, "float",
                "retorno de la vela entre los más bajos de las últimas 100" if pr < 20
                else "retorno de la vela entre los más altos de las últimas 100" if pr > 80
                else "retorno de la vela normal"))
        if trend_line is not None:
            tl = kit.at(trend_line, i)
            dist = (kit.div(close, tl) - 1) * 100
            items.append(kit.item(
                "Tendencia", trend_label, tl, "price",
                f"cierre {fsigned(dist)} % respecto a la media: "
                f"{'tendencia alcista, solo largos' if dist > 0 else 'tendencia bajista, solo cortos'}"
                if np.isfinite(dist) else "sin datos suficientes de la media",
                kit.tone_of(dist)))
        else:
            items.append(kit.item("Tendencia", "Filtro de tendencia", "desactivado", "text",
                                  "se opera en ambos lados sin contexto", "warn"))
        gap_atr = kit.div(ex - close, a)
        stop_atr = p.get_float("stop_atr")
        rr_est = kit.div(abs(ex - close), stop_atr * a)
        items += [
            kit.item("Salida", f"SMA({p.get_int('exit_ma')})", ex, "price",
                     f"la media queda a {fnum(abs(gap_atr))} ATR "
                     f"{'por encima' if gap_atr > 0 else 'por debajo'} del cierre"
                     if np.isfinite(gap_atr) else "sin datos suficientes"),
            kit.item("Salida", "R:R hasta la media", rr_est, "r",
                     f"con stop a {fnum(stop_atr, 1)} ATR; los objetivos cortos "
                     "necesitan mucho acierto",
                     "warn" if np.isfinite(rr_est) and rr_est < 0.5 else "neutral"),
            kit.item("Volatilidad", f"ATR({ATR_PERIOD})", a, "price",
                     f"{fpct(kit.div(a, close) * 100, 3)} del precio"),
            kit.item("Volatilidad", "Stop por ATR", stop_atr * a, "price",
                     f"{fpct(kit.div(stop_atr * a, close) * 100, 3)} del precio; las "
                     f"comisiones ida y vuelta son {fnum(2 * (ctx.fee_bps_taker + ctx.slippage_bps), 0)} pb"),
        ]
        return items

    def _checklist(
        self, df: pd.DataFrame, p: Params, i: int, conds: dict[Side, dict[str, pd.Series]],
        osc: pd.Series, trend_line: pd.Series | None, trend_label: str, exit_ma: pd.Series,
        atr: pd.Series,
    ) -> list[CheckItem]:
        level = p.get_float("os_level")
        r = kit.at(osc, i)
        side: Side = "short" if np.isfinite(r) and r > 50.0 else "long"
        up = side == "long"
        cs = {k: bool(v.fillna(False).iat[i]) for k, v in conds[side].items()}
        name = "RSI de Connors" if p.get_str("oscillator") == "connors" else "RSI(2)"
        close = kit.at(df["close"], i)
        ex = kit.at(exit_ma, i)
        items: list[CheckItem] = []
        if trend_line is not None:
            items.append(kit.check(
                f"Precio {'sobre' if up else 'bajo'} la {trend_label}", cs["trend"],
                f"evaluado para {'largos' if up else 'cortos'}"))
        items += [
            kit.check(f"{name} {'<' if up else '>'} "
                      f"{fnum(level if up else 100.0 - level, 0)}", cs["extreme"],
                      f"{name} = {fnum(r, 1)}"),
            kit.check(f"Cierre {'bajo' if up else 'sobre'} la SMA({p.get_int('exit_ma')})",
                      cs["room"], "hay recorrido hasta la salida" if cs["room"]
                      else "el precio ya está al otro lado de la media de salida"),
        ]
        if p.get_str("target_mode") == "sma" and p.get_float("min_rr") > 0:
            rr_est = kit.div(abs(ex - close), p.get_float("stop_atr") * kit.at(atr, i))
            items.append(kit.check(
                f"R:R hasta la media ≥ {fnum(p.get_float('min_rr'))}",
                bool(np.isfinite(rr_est) and rr_est >= p.get_float("min_rr") and cs["room"]),
                f"R:R estimado = {fnum(rr_est)}"))
        return items
