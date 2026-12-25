"""pivot_bounce: día 1 sinusoidal (fija los pivotes) y día 2 con una vela de rechazo en un nivel."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from strategies import StrategyContext, get_strategy, kit, run
from strategies.base import prepare_frame
from strategies.library.pivot_bounce import level_label, trade_levels
from strategies.plan import round_price

T0 = pd.Timestamp("2026-11-03 00:00", tz="UTC")  # inicio exacto del día UTC 1
CTX = StrategyContext(symbol="ETHUSDT", tf="5m", tick_size=0.01)
STRAT = get_strategy("pivot_bounce")
# Aísla la regla: sin filtro de ADX y stop estructural sin límite superior.
ISOLATED = {"adx_max": 0.0, "max_stop_atr": 10.0}
DAY = 288  # velas de 5m en un día
Row = tuple[float, float, float, float]


def day1_rows() -> list[Row]:
    closes = [round(105.0 + 5.0 * np.sin(2 * np.pi * i / 96), 2) for i in range(DAY)]
    rows, prev = [], closes[0]
    for c in closes:
        rows.append((prev, max(prev, c) + 0.05, min(prev, c) - 0.05, c))
        prev = c
    return rows


def hlc(rows: list[Row]) -> tuple[float, float, float]:
    return max(r[1] for r in rows), min(r[2] for r in rows), rows[-1][3]


def level(method: str, key: str, rows: list[Row]) -> float:
    """Pivote esperado, calculado a mano con las fórmulas de la investigación (T15)."""
    h, lo, c = hlc(rows)
    rng, pp = h - lo, (h + lo + c) / 3.0
    sign = 1.0 if key.startswith("r") else -1.0
    k = int(key[1]) if key != "pp" else 0
    if key == "pp":
        return pp
    if method == "classic":
        return {"r1": 2 * pp - lo, "s1": 2 * pp - h, "r2": pp + rng, "s2": pp - rng}[key]
    if method == "fibonacci":
        return pp + sign * {1: 0.382, 2: 0.618, 3: 1.0}[k] * rng
    return c + sign * rng * 1.1 / {1: 12, 2: 6, 3: 4, 4: 2}[k]


def scenario(side: str = "long", key: str | None = None, method: str = "classic",
             n_after: int = 0, wick: float = 0.5, low_gap: float = 0.0,
             start: int = 0, path_wick: float = 0.05) -> tuple[pd.DataFrame, float, list[Row]]:
    """Día 1 + aproximación lenta al nivel + una pin bar de rechazo (+ velas planas)."""
    d1 = day1_rows()
    key = key or ("s1" if side == "long" else "r1")
    lvl = level(method, key, d1)
    start_px = d1[-1][3]
    target = lvl + 1.0 if side == "long" else lvl - 1.0
    path = np.round(np.linspace(start_px, target, 41)[1:], 2)
    rows = list(d1)
    prev = start_px
    for c in path.tolist():
        rows.append((prev, max(prev, c) + path_wick, min(prev, c) - path_wick, c))
        prev = c
    if side == "long":
        pin = (round(lvl + 0.12, 2), round(lvl + 0.25 + low_gap, 2),
               round(lvl - wick + low_gap, 2), round(lvl + 0.2 + low_gap, 2))
    else:
        pin = (round(lvl - 0.12, 2), round(lvl + wick - low_gap, 2),
               round(lvl - 0.25 - low_gap, 2), round(lvl - 0.2 - low_gap, 2))
    rows.append(pin)
    rows += [(pin[3], pin[3] + 0.05, pin[3] - 0.05, pin[3])] * n_after
    idx = pd.date_range(T0, periods=len(rows), freq="5min")
    df = pd.DataFrame(rows, columns=["open", "high", "low", "close"], index=idx)
    df["volume"] = 10.0
    return df.iloc[start:], lvl, d1


def pos_pin(df: pd.DataFrame, n_after: int = 0) -> int:
    return len(df) - 1 - n_after


class TestSenal:
    def test_largo_en_s1(self):
        df, lvl, d1 = scenario("long")
        res = STRAT.analyze(df, ISOLATED, CTX)
        assert res.status == "ok"
        assert [(s.side, s.bar_time) for s in res.signals] == [
            ("long", int(df.index[pos_pin(df)].timestamp()))]
        s = res.signals[0]
        frame = prepare_frame(df)
        atr = kit.at(kit.safe_atr(frame, 14), pos_pin(df))
        assert s.entry == pytest.approx(round(lvl + 0.2, 2), abs=0.011)
        # stop: bajo el mínimo de la vela (por debajo del nivel) menos 0,25 ATR
        low = float(df["low"].iat[-1])
        assert s.stop == pytest.approx(round_price(min(low, lvl) - 0.25 * atr, 0.01, "down"))
        # T1 = PP (primer pivote por encima con R:R suficiente); T2 = R1
        assert s.targets[0] == pytest.approx(round_price(level("classic", "pp", d1), 0.01, "down"))
        assert s.targets[1] == pytest.approx(round_price(level("classic", "r1", d1), 0.01, "down"))
        assert "pivots" in s.tags and "S1" in s.reason and s.max_hold_bars == 24

    def test_corto_en_r1(self):
        df, lvl, d1 = scenario("short")
        res = STRAT.analyze(df, ISOLATED, CTX)
        assert [(s.side, s.bar_time) for s in res.signals] == [
            ("short", int(df.index[pos_pin(df)].timestamp()))]
        s = res.signals[0]
        assert s.stop > s.entry > s.targets[0] > s.targets[1]
        assert s.targets[0] == pytest.approx(round_price(level("classic", "pp", d1), 0.01, "up"))
        assert s.targets[1] == pytest.approx(round_price(level("classic", "s1", d1), 0.01, "up"))
        assert "R1" in s.reason

    def test_fibonacci_usa_sus_niveles(self):
        df, lvl, d1 = scenario("long", method="fibonacci")
        res = STRAT.analyze(df, {**ISOLATED, "method": "fibonacci"}, CTX)
        assert len(res.signals) == 1 and "Fibonacci" in res.signals[0].reason
        assert level("fibonacci", "s1", d1) != pytest.approx(level("classic", "s1", d1))

    def test_camarilla_reversion_en_l3_con_stop_exterior(self):
        df, lvl, d1 = scenario("long", key="s3", method="camarilla", path_wick=1.0)
        params = {**ISOLATED, "method": "camarilla"}
        near = STRAT.analyze(df, params, CTX).signals[0]
        assert "L3" in near.reason and "Camarilla" in near.reason
        outer = STRAT.analyze(df, {**params, "stop_mode": "outer"}, CTX).signals[0]
        l4 = level("camarilla", "s4", d1)
        assert outer.stop < near.stop and outer.stop <= l4 + 1e-6

    def test_camarilla_avisa_de_la_ruptura_no_implementada(self):
        df, _, _ = scenario("long", key="s3", method="camarilla")
        res = STRAT.analyze(df, {**ISOLATED, "method": "camarilla"}, CTX)
        assert any("H4 / L4" in n for n in res.notes)

    def test_t1_es_el_primer_pivote_con_el_rr_minimo(self):
        df, _, d1 = scenario("long", wick=3.0)  # riesgo ≈ 3: PP ofrece ≈ 1,5R
        near = STRAT.analyze(df, ISOLATED, CTX).signals[0]
        assert near.targets[0] == pytest.approx(
            round_price(level("classic", "pp", d1), 0.01, "down"))
        far = STRAT.analyze(df, {**ISOLATED, "min_rr": 3.0}, CTX).signals[0]
        assert far.targets[0] > near.targets[0] and far.economics.rr >= 3.0

    def test_sin_s2_solo_opera_s1(self):
        assert trade_levels("classic", "long", False) == ("s1",)
        assert trade_levels("classic", "short", True) == ("r2", "r1")
        assert trade_levels("camarilla", "long", True) == ("s3",)
        assert level_label("camarilla", "r4") == "H4" and level_label("classic", "pp") == "PP"


class TestFiltros:
    def test_exige_patron_de_vela(self):
        df, _, _ = scenario("long")
        assert len(STRAT.analyze(df, {**ISOLATED, "candle": "pin"}, CTX).signals) == 1
        assert STRAT.analyze(df, {**ISOLATED, "candle": "engulfing"}, CTX).signals == ()

    def test_sin_toque_no_hay_senal_y_el_checklist_lo_dice(self):
        df, _, _ = scenario("long", low_gap=0.6)  # el mínimo se queda 0,6 por encima del nivel
        res = STRAT.analyze(df, ISOLATED, CTX)
        assert res.signals == ()
        touch = next(c for c in res.checklist if c.label.startswith("Toque"))
        assert touch.met is False and "S1/S2" in touch.label

    def test_sesgo_de_apertura(self):
        df, _, d1 = scenario("long")
        pp = level("classic", "pp", d1)
        assert df["open"].iat[DAY] < pp  # la sesión abrió bajo PP
        assert STRAT.analyze(df, {**ISOLATED, "bias": "open"}, CTX).signals == ()
        assert len(STRAT.analyze(df, {**ISOLATED, "bias": "none"}, CTX).signals) == 1
        assert len(STRAT.analyze(df, {**ISOLATED, "bias": "side"}, CTX).signals) == 1

    def test_adx_alto_bloquea(self):
        df, _, _ = scenario("long")
        res = STRAT.analyze(df, {**ISOLATED, "adx_max": 1.0}, CTX)
        assert res.signals == ()
        adx = next(c for c in res.checklist if c.label.startswith("ADX"))
        assert adx.met is False

    def test_ventana_que_empieza_a_mitad_de_sesion_invalida_los_pivotes(self):
        # sin la mitad del día 1 sus H/L/C no son los de la sesión: no hay pivotes en el día 2
        df, _, _ = scenario("long", start=DAY // 2)
        res = STRAT.analyze(df, ISOLATED, CTX)
        assert res.signals == ()
        assert any("Sin pivotes" in n for n in res.notes)
        assert res.checklist[0].met is False

    def test_enfriamiento_evita_repetir(self):
        df, lvl, _ = scenario("long")
        bar = df.iloc[-1]
        again = pd.DataFrame([bar.to_numpy()], columns=df.columns,
                             index=[df.index[-1] + pd.Timedelta(minutes=5)])
        both = pd.concat([df, again])
        assert len(STRAT.analyze(both, {**ISOLATED, "cooldown_bars": 0}, CTX).signals) == 2
        assert len(STRAT.analyze(both, {**ISOLATED, "cooldown_bars": 6}, CTX).signals) == 1


class TestPresentacion:
    def test_propuesta_en_la_vela_de_rechazo(self):
        df, _, _ = scenario("long")
        res = STRAT.analyze(df, ISOLATED, CTX)
        assert res.proposal is not None and res.proposal.signal == res.signals[0]

    def test_propuesta_caduca(self):
        df, _, _ = scenario("long", n_after=3)
        res = STRAT.analyze(df, ISOLATED, CTX)
        assert len(res.signals) == 1 and res.proposal is None

    def test_niveles_dibujados_con_etiqueta_y_valor(self):
        df, _, d1 = scenario("long", n_after=5)
        payload = run("pivot_bounce", df, ISOLATED, CTX)
        json.dumps(payload, allow_nan=False)
        ov = {o["id"]: o for o in payload["overlays"]}
        assert {"pivot_res", "pivot_sup", "pivot_pp", "patterns", "signals", "adx"} <= set(ov)
        assert ov["pivot_pp"]["type"] == "segments"
        pp = [i for i in ov["pivot_pp"]["items"] if i["t0"] >= int(df.index[DAY].timestamp())]
        assert len(pp) == 1 and pp[0]["t1"] is None and pp[0]["label"] == "PP"
        assert pp[0]["price"] == pytest.approx(level("classic", "pp", d1), abs=0.01)
        labels = {i["label"] for i in ov["pivot_sup"]["items"]}
        assert {"S1", "S2", "S3"} <= labels
        marks = ov["patterns"]["items"]
        assert marks and marks[-1]["text"] == "P" and marks[-1]["role"] == "bull"
        assert payload["panes"][0]["id"] == "regime"
        assert {p["group"] for p in payload["panel"]} >= {"Niveles", "Vela", "Régimen"}
        assert 6 <= len(payload["panel"]) <= 12 and 3 <= len(payload["checklist"]) <= 6
        assert payload["signals"][0]["outcome"]["status"] in ("closed", "open")

    def test_camarilla_dibuja_h4_l4(self):
        df, _, _ = scenario("long", key="s3", method="camarilla", n_after=3)
        payload = run("pivot_bounce", df, {**ISOLATED, "method": "camarilla"}, CTX)
        outer = next(o for o in payload["overlays"] if o["id"] == "pivot_outer")
        assert {i["label"] for i in outer["items"]} == {"H4", "L4"}

    def test_parametros_invalidos(self):
        with pytest.raises(ValueError):
            STRAT.resolve({"min_stop_atr": 3.0, "max_stop_atr": 1.0})
        with pytest.raises(ValueError):
            STRAT.resolve({"method": "woodie"})
