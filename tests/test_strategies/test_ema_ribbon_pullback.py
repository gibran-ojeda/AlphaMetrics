"""ema_ribbon_pullback: escenario construido a mano con un pullback evidente."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from strategies import StrategyContext, get_strategy, kit, run
from strategies.base import prepare_frame
from strategies.plan import round_price

T0 = pd.Timestamp("2026-11-03 00:00", tz="UTC")
CTX = StrategyContext(symbol="BTCUSDT", tf="5m", tick_size=0.1)
# Aísla la regla: sin TF superior y con el stop estructural tal cual (sin forzar ATR).
ISOLATED = {"htf_filter": False, "min_stop_atr": 0.0, "max_stop_atr": 10.0}
STRAT = get_strategy("ema_ribbon_pullback")


def uptrend(n_after: int = 8) -> pd.DataFrame:
    """80 velas subiendo 0,5 por vela, pullback en la 80 y reanudación en la 81.

    Tendencia: c = 100 + 0,5·i, o = c − 0,3, h = c + 0,1, l = c − 0,4. La EMA 9 va
    ~2 por debajo del cierre y la EMA 21 ~5: el mínimo nunca toca la EMA 9 hasta
    la vela 80 (l = 137,5 ≤ EMA9 ≈ 137,7 y cierre 138,6 ≥ EMA21 ≈ 134,9). La 81 es
    alcista y cierra 139,8 > EMA9 ⇒ señal larga al cierre de la 81.
    """
    rows = []
    for i in range(80):
        c = 100 + 0.5 * i
        rows.append((c - 0.3, c + 0.1, c - 0.4, c))
    rows.append((139.5, 139.6, 137.5, 138.6))  # 80: pullback
    rows.append((138.6, 139.9, 138.5, 139.8))  # 81: reanudación
    c = 139.8
    for _ in range(n_after):
        c += 0.5
        rows.append((c - 0.3, c + 0.1, c - 0.4, c))
    o, h, lo, cl = (np.round(np.array(x), 1) for x in zip(*rows))
    idx = pd.date_range(T0, periods=len(rows), freq="5min")
    return pd.DataFrame({"open": o, "high": h, "low": lo, "close": cl, "volume": 10.0},
                        index=idx)


def mirror(df: pd.DataFrame, axis: float = 400.0) -> pd.DataFrame:
    return pd.DataFrame({"open": axis - df["open"], "high": axis - df["low"],
                         "low": axis - df["high"], "close": axis - df["close"],
                         "volume": df["volume"]}, index=df.index)


def expected_atr(df: pd.DataFrame, pos: int, period: int = 14) -> float:
    return kit.at(kit.safe_atr(prepare_frame(df), period), pos)


class TestSenalLarga:
    def test_una_senal_en_la_vela_de_reanudacion(self):
        df = uptrend()
        res = STRAT.analyze(df, ISOLATED, CTX)
        assert res.status == "ok"
        assert [s.bar_time for s in res.signals] == [int(df.index[81].timestamp())]
        s = res.signals[0]
        assert s.side == "long" and s.entry_type == "market"
        # stop = mínimo de las velas 78..81 (137,5) − 0,2·ATR(81), redondeado hacia abajo
        a = expected_atr(df, 81)
        stop = round_price(137.5 - 0.2 * a, 0.1, "down")
        assert s.entry == pytest.approx(139.8) and s.stop == pytest.approx(stop)
        assert s.targets == (pytest.approx(round_price(139.8 + 2 * (139.8 - stop), 0.1, "down")),)
        assert s.signal_time == s.bar_time + 300 and s.max_hold_bars == 48
        assert "pullback" in s.tags and "Pullback" in s.reason

    def test_corto_espejo(self):
        df = mirror(uptrend())
        res = STRAT.analyze(df, ISOLATED, CTX)
        assert [(s.side, s.bar_time) for s in res.signals] == [
            ("short", int(df.index[81].timestamp()))]
        a = expected_atr(df, 81)
        s = res.signals[0]
        assert s.entry == pytest.approx(400 - 139.8)
        assert s.stop == pytest.approx(round_price(400 - 137.5 + 0.2 * a, 0.1, "up"))

    def test_objetivo_swing_sin_swing_usa_rr(self):
        df = uptrend()
        a = STRAT.analyze(df, ISOLATED, CTX).signals
        b = STRAT.analyze(df, {**ISOLATED, "target_mode": "swing"}, CTX).signals
        assert a == b

    def test_stop_minimo_en_atr(self):
        # con ATR(5) el pullback dispara el ATR (~1): el stop estructural (~2,5) queda
        # por debajo de 3 ATR y se amplía
        df = uptrend()
        s = STRAT.analyze(df, {"htf_filter": False, "atr_period": 5, "min_stop_atr": 3.0,
                               "max_stop_atr": 10.0}, CTX).signals[0]
        a = expected_atr(df, 81, period=5)
        assert s.entry - s.stop >= 3.0 * a - 0.1
        assert any("ampliado" in w for w in s.warnings)

    def test_stop_maximo_descarta(self):
        res = STRAT.analyze(uptrend(), {"htf_filter": False, "max_stop_atr": 0.5,
                                        "min_stop_atr": 0.0}, CTX)
        assert res.signals == ()


class TestFiltros:
    def test_ancho_minimo_bloquea(self):
        # cinta 9/10/11: la distancia EMA9-EMA11 ronda 1 ATR, por debajo del mínimo de 5
        params = {**ISOLATED, "fast": 9, "mid": 10, "slow": 11, "min_width_atr": 5.0}
        res = STRAT.analyze(uptrend(), params, CTX)
        assert res.signals == ()
        item = next(c for c in res.checklist if "cinta abierta ≥ 5.00 ATR" in c.label)
        assert item.met is False and "apertura no" in item.detail

    def test_tf_superior_sin_datos_no_opera(self):
        # sin base 1m el TF de 20m sale del propio 5m: 22 velas < EMA 50 ⇒ sin filtro válido
        res = STRAT.analyze(uptrend(), {"min_stop_atr": 0.0, "max_stop_atr": 10.0}, CTX)
        assert res.signals == ()
        assert any("sin base 1m" in n for n in res.notes)
        htf = [c for c in res.checklist if "EMA 50 de 20m" in c.label]
        assert htf and not htf[0].met
        panel = {p.label: p for p in res.panel}
        assert "sin datos" in panel["TF superior (EMA 50 de 20m)"].reading

    def test_tf_superior_con_base_1m(self):
        # base 1m sintética coherente: cada vela de 5m = 5 velas de 1m al mismo precio
        df = uptrend()
        base = df.loc[df.index.repeat(5)].copy()
        base.index = pd.date_range(T0, periods=len(base), freq="1min")
        base["volume"] = 2.0
        ctx = CTX.with_base(base)
        res = STRAT.analyze(df, {"min_stop_atr": 0.0, "max_stop_atr": 10.0, "htf_mult": 2,
                                 "htf_ema": 20}, ctx)
        # 10m × EMA 20 ⇒ disponible desde la vela 5m ~42; el precio está sobre ella
        assert [s.bar_time for s in res.signals] == [int(df.index[81].timestamp())]
        assert "htf" in res.signals[0].tags


class TestPresentacion:
    def test_propuesta_vigente_en_la_ultima_cerrada(self):
        df = uptrend(n_after=0)
        res = STRAT.analyze(df, ISOLATED, CTX)
        assert res.proposal is not None and res.proposal.signal == res.signals[-1]
        forming = df.copy()
        forming.loc[forming.index[-1] + pd.Timedelta(minutes=5)] = [139.8, 140.0, 139.7,
                                                                    139.9, 3.0]
        forming["complete"] = [True] * len(df) + [False]
        res2 = STRAT.analyze(forming, ISOLATED, CTX)
        assert res2.proposal is not None and res2.proposal.last_price == pytest.approx(139.9)

    def test_checklist_sin_pullback(self):
        df = uptrend(n_after=8)
        res = STRAT.analyze(df, ISOLATED, CTX)
        check = {c.label: c.met for c in res.checklist}
        assert check["Cinta ordenada (9 > 21 > 50)"] is True
        assert check["Pullback a la zona en las últimas 3 velas"] is False
        assert res.proposal is None

    def test_overlays_y_panel(self):
        payload = run("ema_ribbon_pullback", uptrend(), ISOLATED, CTX)
        json.dumps(payload, allow_nan=False)
        ids = {o["id"]: o for o in payload["overlays"]}
        assert {"pullback_zone", "ema_fast", "ema_mid", "ema_slow", "signals", "adx",
                "ema_slope", "ribbon_width", "swing_highs", "swing_lows"} <= set(ids)
        assert ids["pullback_zone"]["type"] == "band"
        assert ids["ema_slope"]["type"] == "histogram" and ids["ema_slope"]["pane"] == "trend"
        assert {p["id"] for p in payload["panes"]} == {"regime", "trend"}
        panel = {p["label"]: p for p in payload["panel"]}
        assert panel["Orden de la cinta"]["tone"] == "bull"
        assert payload["signals"][0]["outcome"]["status"] in ("closed", "open")
        assert payload["stats"]["resolution"] == "5m"  # sin base 1m
