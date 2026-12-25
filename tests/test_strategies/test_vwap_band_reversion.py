"""vwap_band_reversion: sesión lateral construida a mano con una excursión y un rechazo."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from strategies import StrategyContext, get_strategy, kit, run
from strategies.base import prepare_frame
from strategies.plan import round_price

T0 = pd.Timestamp("2026-11-03 00:00", tz="UTC")  # ancla del día UTC
CTX = StrategyContext(symbol="ETHUSDT", tf="5m", tick_size=0.01)
STRAT = get_strategy("vwap_band_reversion")
# Aísla la regla: stop estructural tal cual y sin mínimo de R:R (el VWAP queda cerca).
ISOLATED = {"min_stop_atr": 0.0, "max_stop_atr": 10.0, "min_rr": 0.0}
EXC, REC = 60, 61  # vela de excursión y vela de rechazo


def lateral(n_after: int = 0, taker_ratio: float | None = None) -> pd.DataFrame:
    """60 velas oscilando ±0,1 alrededor de 100,1, excursión a 99,0 y rechazo a 99,9."""
    closes = [round(100.1 + 0.1 * np.sin(2 * np.pi * i / 6), 2) for i in range(EXC)]
    rows = []
    prev = 100.1
    for c in closes:
        rows.append((prev, max(prev, c) + 0.05, min(prev, c) - 0.05, c))
        prev = c
    rows.append((prev, prev + 0.05, 98.95, 99.0))      # 60: cierra muy por debajo de -2σ
    rows.append((99.0, 99.95, 98.95, 99.9))            # 61: vuelve dentro de la banda
    prev = 99.9
    for _ in range(n_after):
        rows.append((prev, prev + 0.1, prev - 0.1, prev))
    o, h, lo, c = (np.round(np.array(x), 2) for x in zip(*rows))
    idx = pd.date_range(T0, periods=len(rows), freq="5min")
    df = pd.DataFrame({"open": o, "high": h, "low": lo, "close": c, "volume": 10.0},
                      index=idx)
    if taker_ratio is not None:
        df["taker_buy_volume"] = df["volume"] * taker_ratio
    return df


def mirror(df: pd.DataFrame, axis: float = 200.0) -> pd.DataFrame:
    out = pd.DataFrame({"open": axis - df["open"], "high": axis - df["low"],
                        "low": axis - df["high"], "close": axis - df["close"],
                        "volume": df["volume"]}, index=df.index)
    return out


def session_vwap(df: pd.DataFrame, pos: int) -> float:
    tp = ((df["high"] + df["low"] + df["close"]) / 3).to_numpy()[: pos + 1]
    v = df["volume"].to_numpy()[: pos + 1]
    return float((tp * v).sum() / v.sum())


class TestSenal:
    def test_largo_tras_rechazo(self):
        df = lateral()
        res = STRAT.analyze(df, ISOLATED, CTX)
        assert res.status == "ok"
        assert [(s.side, s.bar_time) for s in res.signals] == [
            ("long", int(df.index[REC].timestamp()))]
        s = res.signals[0]
        atr = kit.at(kit.safe_atr(prepare_frame(df), 14), REC)
        assert s.entry == pytest.approx(99.9) and s.entry_type == "market"
        # stop: mínimo de las 3 últimas velas (98,95) − 0,25·ATR, redondeado alejándose
        assert s.stop == pytest.approx(round_price(98.95 - 0.25 * atr, 0.01, "down"))
        # T1 = VWAP de sesión redondeado hacia la entrada; T2 por encima del VWAP
        assert s.targets[0] == pytest.approx(round_price(session_vwap(df, REC), 0.01, "down"))
        assert len(s.targets) == 2 and s.targets[1] > s.targets[0]
        assert s.max_hold_bars == 24 and "vwap" in s.tags

    def test_corto_espejo(self):
        df = mirror(lateral())
        res = STRAT.analyze(df, ISOLATED, CTX)
        assert [(s.side, s.bar_time) for s in res.signals] == [
            ("short", int(df.index[REC].timestamp()))]
        s = res.signals[0]
        assert s.entry == pytest.approx(100.1)
        assert s.targets[0] == pytest.approx(round_price(session_vwap(df, REC), 0.01, "up"))
        assert s.stop > 200 - 98.95

    def test_sin_t2(self):
        s = STRAT.analyze(lateral(), {**ISOLATED, "t2_k": 0.0}, CTX).signals[0]
        assert len(s.targets) == 1

    def test_min_rr_descarta_vwap_cercano(self):
        # recompensa ≈ 0,2 frente a un riesgo ≈ 1: R:R ≈ 0,2 < 0,8 por defecto
        res = STRAT.analyze(lateral(), {"min_stop_atr": 0.0, "max_stop_atr": 10.0}, CTX)
        assert res.signals == ()


class TestFiltros:
    def test_sesion_inmadura(self):
        res = STRAT.analyze(lateral(), {**ISOLATED, "warmup_minutes": 600}, CTX)
        assert res.signals == ()
        check = {c.label: c.met for c in res.checklist}
        assert any(lbl.startswith("Sesión") and met is False for lbl, met in check.items())

    def test_delta_en_contra_bloquea(self):
        # taker_buy = 30 % del volumen ⇒ delta negativo en la vela de rechazo
        res = STRAT.analyze(lateral(taker_ratio=0.3), {**ISOLATED, "confirm_delta": True}, CTX)
        assert res.signals == ()

    def test_delta_a_favor_permite(self):
        res = STRAT.analyze(lateral(taker_ratio=0.7), {**ISOLATED, "confirm_delta": True}, CTX)
        assert len(res.signals) == 1

    def test_sin_taker_no_exige_delta_y_lo_avisa(self):
        res = STRAT.analyze(lateral(), {**ISOLATED, "confirm_delta": True}, CTX)
        assert len(res.signals) == 1
        assert any("taker_buy_volume" in n for n in res.notes)


class TestPresentacion:
    def test_propuesta_en_la_vela_de_rechazo(self):
        res = STRAT.analyze(lateral(), ISOLATED, CTX)
        assert res.proposal is not None and res.proposal.signal == res.signals[0]
        assert res.proposal.last_price == pytest.approx(99.9)

    def test_propuesta_caduca(self):
        res = STRAT.analyze(lateral(n_after=3), ISOLATED, CTX)
        assert len(res.signals) == 1 and res.proposal is None

    def test_overlays_panel_y_payload(self):
        payload = run("vwap_band_reversion", lateral(n_after=30), ISOLATED, CTX)
        json.dumps(payload, allow_nan=False)
        ov = {o["id"]: o for o in payload["overlays"]}
        assert {"vwap", "band_1", "band_k", "band_3", "zscore", "adx", "er",
                "session_open", "excursions", "signals"} <= set(ov)
        assert ov["band_k"]["type"] == "band" and ov["zscore"]["type"] == "histogram"
        assert ov["zscore"]["bar_roles"][EXC] == "warn"
        assert {p["id"] for p in payload["panes"]} == {"zscore", "regime"}
        groups = {p["group"] for p in payload["panel"]}
        assert {"VWAP", "Régimen", "Sesión"} <= groups
        sig = payload["signals"][0]
        assert sig["outcome"]["status"] == "closed"
        assert payload["stats"]["counts"]["closed"] == 1
