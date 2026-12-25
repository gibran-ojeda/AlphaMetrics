"""liquidity_sweep_reclaim: barrido de un swing máximo construido a mano y sus variantes."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from strategies import StrategyContext, get_strategy, kit, run
from strategies.base import prepare_frame
from strategies.plan import cost_min_distance, round_price
from structure import liquidity_sweep

from .conftest import build_scenario

T0 = pd.Timestamp("2026-11-03 00:00", tz="UTC")
CTX = StrategyContext(symbol="ETHUSDT", tf="5m", tick_size=0.01)
STRAT = get_strategy("liquidity_sweep_reclaim")
SWING_HIGH = 101.05      # pivote del rally (vela 68), confirmado 5 velas después
FLAT_LOW = 99.87         # mínimos iguales de la fase lateral (liquidez contraria)


def build(sweep_high: float | None = 101.15, sweep_close: float = 100.85,
          sweep_low: float | None = None, taker_ratio: float | None = None,
          n_after: int = 0) -> pd.DataFrame:
    """64 velas laterales (99,87-100,13), rally a 101,05, pullback y barrido final."""
    rows = []
    prev = 100.0
    for i in range(64):
        c = round(100 + 0.1 * np.sin(2 * np.pi * i / 8), 2)
        rows.append((prev, max(prev, c) + 0.03, min(prev, c) - 0.03, c))
        prev = c
    for c in (100.3, 100.5, 100.7, 100.9, 101.0):
        rows.append((prev, c + 0.05 if c == 101.0 else c + 0.02, prev - 0.02, c))
        prev = c
    for i in range(10):
        c = round(100.75 + 0.1 * np.sin(2 * np.pi * i / 6 + np.pi), 2)
        rows.append((prev, max(prev, c) + 0.03, min(prev, c) - 0.03, c))
        prev = c
    if sweep_high is not None:
        low = sweep_low if sweep_low is not None else min(prev, sweep_close) - 0.05
        rows.append((prev, sweep_high, low, sweep_close))
        prev = sweep_close
    for _ in range(n_after):
        rows.append((prev, prev + 0.03, prev - 0.03, prev))
    o, h, lo, c = (np.round(np.array(x), 2) for x in zip(*rows))
    idx = pd.date_range(T0, periods=len(rows), freq="5min")
    df = pd.DataFrame({"open": o, "high": h, "low": lo, "close": c, "volume": 10.0},
                      index=idx)
    if taker_ratio is not None:
        df["taker_buy_volume"] = df["volume"] * taker_ratio
    return df


def mirror(df: pd.DataFrame, axis: float = 200.0) -> pd.DataFrame:
    return pd.DataFrame({"open": axis - df["open"], "high": axis - df["low"],
                         "low": axis - df["high"], "close": axis - df["close"],
                         "volume": df["volume"]}, index=df.index)


def atr_at(df: pd.DataFrame, pos: int) -> float:
    return kit.at(kit.safe_atr(prepare_frame(df), 14), pos)


class TestSenal:
    def test_corto_tras_barrido(self):
        df = build()
        res = STRAT.analyze(df, None, CTX)
        assert res.status == "ok"
        last = len(df) - 1
        assert [(s.side, s.bar_time) for s in res.signals] == [
            ("short", int(df.index[last].timestamp()))]
        s = res.signals[0]
        a = atr_at(df, last)
        assert s.entry == pytest.approx(100.85) and s.entry_type == "market"
        # stop: extremo de la mecha + 0,2 ATR, ampliado a 1 ATR si fuera más estrecho y al
        # mínimo que deja las comisiones en ≤ 0,35R (B1)
        floor = cost_min_distance(100.85, "short", "market", CTX.costs, 0.35) * (1 + 1e-6)
        expected_stop = max(101.15 + 0.2 * a, 100.85 + 1.0 * a, 100.85 + floor)
        assert s.stop == pytest.approx(round_price(expected_stop, 0.01, "up"))
        # objetivo: el primer mínimo vivo que paga ≥ 1,5R (los del pullback quedan cerca)
        assert s.targets == (pytest.approx(FLAT_LOW),)
        assert {"sweep", "swing", "liquidity_target"} <= set(s.tags)
        assert "SH 101.05" in s.reason
        assert res.proposal is not None and res.proposal.signal == s

    def test_largo_espejo(self):
        df = mirror(build())
        res = STRAT.analyze(df, None, CTX)
        assert [s.side for s in res.signals] == ["long"]
        s = res.signals[0]
        assert s.entry == pytest.approx(99.15)
        assert s.stop < 200 - 101.15
        assert s.targets[0] == pytest.approx(200 - FLAT_LOW)

    def test_sin_barrido_no_hay_senal(self):
        res = STRAT.analyze(build(sweep_high=None), None, CTX)
        assert res.signals == ()
        assert res.checklist[1].met is False

    def test_cierre_fuera_no_es_barrido(self):
        # la mecha supera el nivel y la vela cierra por encima: ruptura, no barrido
        res = STRAT.analyze(build(sweep_high=101.2, sweep_close=101.1), None, CTX)
        assert res.signals == ()

    def test_objetivo_rr_fijo(self):
        s = STRAT.analyze(build(), {"target_mode": "rr", "rr": 2.0}, CTX).signals[0]
        risk = s.stop - s.entry
        assert s.targets[0] == pytest.approx(round_price(s.entry - 2.0 * risk, 0.01, "up"))
        assert "rr_target" in s.tags

    def test_vela_ambigua_no_opera(self):
        # la misma vela barre el máximo y los mínimos del pullback (100,63) y cierra dentro
        res = STRAT.analyze(build(sweep_low=100.55), None, CTX)
        assert res.signals == ()


class TestFiltros:
    def test_vela_extrema(self):
        # rango de la vela de barrido ≈ 2,7 ATR
        assert STRAT.analyze(build(), {"max_range_atr": 2.0}, CTX).signals == ()
        assert len(STRAT.analyze(build(), {"max_range_atr": 0.0}, CTX).signals) == 1

    def test_vela_de_rechazo(self):
        # apertura 100,75, cierre 101,00: vela alcista con mecha corta, no es rechazo
        params = {"confirm": "candle", "max_stop_atr": 10.0}
        assert STRAT.analyze(build(sweep_close=101.0), params, CTX).signals == ()
        assert len(STRAT.analyze(build(sweep_close=101.0), {"max_stop_atr": 10.0},
                                 CTX).signals) == 1
        # cierre 100,85: mecha superior 0,30 ≥ 2 × cuerpo 0,10 -> pin bar bajista
        res = STRAT.analyze(build(), params, CTX)
        assert [s.side for s in res.signals] == ["short"]

    def test_delta(self):
        assert len(STRAT.analyze(build(taker_ratio=0.3), {"confirm": "delta"},
                                 CTX).signals) == 1
        assert STRAT.analyze(build(taker_ratio=0.7), {"confirm": "delta"}, CTX).signals == ()
        res = STRAT.analyze(build(), {"confirm": "delta"}, CTX)
        assert len(res.signals) == 1
        assert any("taker_buy_volume" in n for n in res.notes)

    def test_solo_sesion_previa_ignora_swings(self):
        res = STRAT.analyze(build(), {"level_source": "session"}, CTX)
        assert res.signals == ()
        assert any("sesión previa" in n for n in res.notes)


class TestSesionPrevia:
    def test_barrido_del_maximo_del_dia_previo(self):
        # una hora del día 0 (sesión parcial, nunca es referencia); día 1: rango
        # 99,5-100,5; día 2: perfora el PDH (100,53) con mecha y cierra dentro
        idx = pd.date_range("2026-11-01 23:00", periods=12 + 288 + 30, freq="5min", tz="UTC")
        rows = [(100.0, 100.03, 99.97, 100.0)] * 12
        prev = 100.0
        for i in range(288):
            c = round(100 + 0.5 * np.sin(2 * np.pi * i / 96), 2)
            rows.append((prev, max(prev, c) + 0.03, min(prev, c) - 0.03, c))
            prev = c
        for i in range(29):
            c = round(100.2 + 0.05 * np.sin(2 * np.pi * i / 6), 2)
            rows.append((prev, max(prev, c) + 0.03, min(prev, c) - 0.03, c))
            prev = c
        rows.append((prev, 100.62, prev - 0.02, 100.3))
        o, h, lo, c = (np.round(np.array(x), 2) for x in zip(*rows))
        df = pd.DataFrame({"open": o, "high": h, "low": lo, "close": c, "volume": 10.0},
                          index=idx)
        pdh = float(df["high"].iloc[12:300].max())
        # vela de barrido de ~5 ATR en este mercado tan quieto: sin filtro de rango
        res = STRAT.analyze(df, {"level_source": "session", "max_stop_atr": 10.0,
                                 "max_range_atr": 0.0, "target_mode": "rr"}, CTX)
        assert [s.side for s in res.signals] == ["short"]
        s = res.signals[0]
        assert "session" in s.tags and f"PDH {pdh:.2f}" in s.reason


class TestCausalidadYDibujo:
    def test_mismos_eventos_que_liquidity_sweep(self):
        sc = build_scenario("rango")
        payload = run("liquidity_sweep_reclaim", sc.df, {"level_source": "swing"}, sc.ctx,
                      evaluate=False)
        swept = next(o for o in payload["overlays"] if o["id"] == "swept_levels")
        got = sorted((it["t1"], round(it["price"], 1)) for it in swept["items"])
        f = prepare_frame(sc.df)
        ls = liquidity_sweep(f["high"], f["low"], f["close"], 5, 5, 60, 1)
        times = kit.times_of(f)
        expected = []
        for col, lvl in (("sweep_high", "swept_level_high"), ("sweep_low", "swept_level_low")):
            for i in np.flatnonzero(ls[col].to_numpy(dtype=bool)).tolist():
                expected.append((int(times[i]), round(float(ls[lvl].iat[i]), 1)))
        assert got == sorted(expected) and got

    def test_overlays_panel_y_payload(self):
        payload = run("liquidity_sweep_reclaim", build(n_after=20), None, CTX)
        json.dumps(payload, allow_nan=False)
        ov = {o["id"]: o for o in payload["overlays"]}
        assert {"prev_high", "prev_low", "liquidity_high", "liquidity_low", "swept_levels",
                "sweep_wicks", "stop_zones", "signals", "delta"} <= set(ov)
        assert ov["swept_levels"]["items"][-1]["price"] == pytest.approx(SWING_HIGH)
        assert ov["sweep_wicks"]["items"][-1]["price"] == pytest.approx(101.15)
        zone = ov["stop_zones"]["items"][0]
        assert zone["bottom"] == pytest.approx(101.15) and zone["top"] > zone["bottom"]
        assert {p["id"] for p in payload["panes"]} == {"flow"}
        assert {"Liquidez", "Último barrido", "Vela"} <= {p["group"] for p in payload["panel"]}
        assert payload["signals"][0]["outcome"]["status"] in ("closed", "open")
