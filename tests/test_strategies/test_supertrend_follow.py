"""supertrend_follow: serie construida a mano con un giro a la baja, un giro al alza y un retroceso."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from strategies import StrategyContext, get_strategy, kit, run
from strategies.base import prepare_frame
from strategies.plan import round_price
from trend import supertrend

T0 = pd.Timestamp("2026-11-03 00:00", tz="UTC")
CTX = StrategyContext(symbol="ETHUSDT", tf="5m", tick_size=0.01)
STRAT = get_strategy("supertrend_follow")
# Aísla la regla: sin filtros de régimen y con margen para stops de ~3 ATR.
ISO = {"adx_min": 0.0, "max_stop_atr": 8.0}


def candles(closes: list[float], wick: float = 0.15) -> pd.DataFrame:
    rows = []
    prev = closes[0]
    for c in closes:
        rows.append((prev, max(prev, c) + wick, min(prev, c) - wick, c))
        prev = c
    o, h, lo, c = (np.round(np.array(x), 2) for x in zip(*rows, strict=True))
    idx = pd.date_range(T0, periods=len(rows), freq="5min")
    return pd.DataFrame({"open": o, "high": h, "low": lo, "close": c, "volume": 10.0}, index=idx)


def trend_closes(*, dip: bool = True, tail: int = 8) -> list[float]:
    """Lateral, caída (giro bajista), subida fuerte (giro alcista), retroceso y reanudación."""
    closes = [100.0 + 0.3 * (-1) ** i for i in range(40)]
    closes += [100.0 - 0.5 * (i + 1) for i in range(20)]            # 40..59: cae a 90
    closes += [90.0 + 0.6 * (i + 1) for i in range(60)]             # 60..119: sube a 126
    if dip:
        closes += [126.0 - 0.8, 126.0 - 1.6]                        # dos velas bajistas
        closes += [closes[-1] + 0.9]                                # reanudación
    closes += [closes[-1] + 0.6 * (i + 1) for i in range(tail)]
    return closes


def zigzag() -> list[float]:
    return [100 + 3 * float(np.sin(i * 2 * np.pi / 8)) for i in range(300)]


def flips_of(df: pd.DataFrame) -> tuple[list[int], list[int]]:
    st = supertrend(df["high"], df["low"], df["close"], 10, 3.0)
    d = st.direction.to_numpy()
    up = [i for i in range(1, len(d)) if d[i] > 0 > d[i - 1]]
    dn = [i for i in range(1, len(d)) if d[i] < 0 < d[i - 1]]
    return up, dn


def mirror(df: pd.DataFrame, axis: float = 250.0) -> pd.DataFrame:
    return pd.DataFrame({"open": axis - df["open"], "high": axis - df["low"],
                         "low": axis - df["high"], "close": axis - df["close"],
                         "volume": df["volume"]}, index=df.index)


class TestGiro:
    def test_senal_en_cada_giro(self):
        df = candles(trend_closes())
        up, dn = flips_of(df)
        assert up and dn  # el escenario produce un giro de cada tipo
        res = STRAT.analyze(df, {**ISO, "entry_mode": "flip"}, CTX)
        got = [(s.side, int(df.index.get_loc(pd.Timestamp(s.bar_time, unit="s", tz="UTC"))))
               for s in res.signals]
        first = STRAT.first_signal_pos(STRAT.resolve({**ISO, "entry_mode": "flip"}))
        expected = sorted([("long", i) for i in up if i >= first]
                          + [("short", i) for i in dn if i >= first], key=lambda x: x[1])
        assert got == expected

    def test_largo_stop_en_la_linea_y_objetivo_rr(self):
        df = candles(trend_closes())
        up, _ = flips_of(df)
        res = STRAT.analyze(df, {**ISO, "entry_mode": "flip", "rr": 2.0}, CTX)
        s = next(s for s in res.signals if s.side == "long")
        i = up[0]
        st = supertrend(df["high"], df["low"], df["close"], 10, 3.0)
        atr = kit.at(kit.safe_atr(prepare_frame(df), 10), i)
        line = kit.at(st.line, i)
        assert s.entry == pytest.approx(df["close"].iat[i]) and s.entry_type == "market"
        assert s.stop == pytest.approx(round_price(line - 0.1 * atr, 0.01, "down"))
        assert s.stop < line < s.entry
        assert s.economics.rr == pytest.approx(2.0, abs=0.02)
        assert {"supertrend", "flip"} <= set(s.tags) and s.max_hold_bars == 48
        assert s.trigger == "giro"

    def test_corto_espejo(self):
        df = candles(trend_closes())
        m = mirror(df)
        up, dn = flips_of(df)
        up_m, dn_m = flips_of(m)
        assert up_m and dn_m
        res = STRAT.analyze(m, {**ISO, "entry_mode": "flip"}, CTX)
        shorts = [s for s in res.signals if s.side == "short"]
        assert shorts and all(s.stop > s.entry > s.targets[0] for s in shorts)

    def test_stop_demasiado_lejano_se_descarta(self):
        df = candles(trend_closes())
        res = STRAT.analyze(df, {**ISO, "entry_mode": "flip", "max_stop_atr": 1.5}, CTX)
        assert res.signals == ()


class TestRetroceso:
    def test_primer_retroceso_con_reanudacion(self):
        df = candles(trend_closes())
        resume = 120 + 2  # vela de reanudación
        res = STRAT.analyze(df, {**ISO, "entry_mode": "pullback", "touch_atr": 1.5}, CTX)
        pulls = [s for s in res.signals if "pullback" in s.tags]
        assert all(s.trigger == "pullback" for s in pulls)
        assert [s.bar_time for s in pulls] == [int(df.index[resume].timestamp())]
        assert pulls[0].side == "long"
        assert pulls[0].stop < pulls[0].entry < pulls[0].targets[0]

    def test_sin_cercania_no_hay_retroceso(self):
        df = candles(trend_closes())
        res = STRAT.analyze(df, {**ISO, "entry_mode": "pullback", "touch_atr": 1.0}, CTX)
        assert res.signals == ()

    def test_solo_el_primero_del_tramo(self):
        # un segundo retroceso en el mismo tramo alcista no genera otra señal
        closes = trend_closes(tail=6)
        closes += [closes[-1] - 0.8, closes[-1] - 1.6, closes[-1] - 1.6 + 0.9]
        closes += [closes[-1] + 0.6 * (i + 1) for i in range(4)]
        df = candles(closes)
        res = STRAT.analyze(df, {**ISO, "entry_mode": "pullback", "touch_atr": 1.5}, CTX)
        longs = [s for s in res.signals if s.side == "long"]
        assert len(longs) == 1


class TestFiltros:
    def test_adx_filtra_el_lateral(self):
        # zigzag lateral: Supertrend gira muchas veces, pero el ADX nunca llega a 20
        df = candles(zigzag())
        flip = {"max_stop_atr": 8.0, "entry_mode": "flip"}
        assert len(STRAT.analyze(df, {**flip, "adx_min": 0.0}, CTX).signals) > 10
        res = STRAT.analyze(df, {**flip, "adx_min": 20.0}, CTX)
        assert res.signals == ()
        assert any(c.label.startswith("ADX") and not c.met for c in res.checklist)

    def test_er_filtra_el_lateral(self):
        df = candles(zigzag())
        flip = {"max_stop_atr": 8.0, "entry_mode": "flip", "adx_min": 0.0}
        assert STRAT.analyze(df, {**flip, "er_min": 0.6}, CTX).signals == ()

    def test_tf_superior_en_contra_bloquea(self):
        # sin base 1m, el TF superior (4 × 5m) se agrega desde el propio frame
        df = candles(trend_closes())
        res = STRAT.analyze(df, {**ISO, "htf_filter": True, "htf_mult": 4}, CTX)
        assert res.status == "ok"
        assert any("TF superior" in n for n in res.notes)
        free = STRAT.analyze(df, ISO, CTX)
        assert len(res.signals) <= len(free.signals)

    def test_parametros_incoherentes(self):
        with pytest.raises(ValueError):
            STRAT.resolve({"min_stop_atr": 4.0, "max_stop_atr": 2.0})


class TestPresentacion:
    def test_overlays_panel_y_payload(self):
        payload = run("supertrend_follow", candles(trend_closes(tail=20)), {"max_stop_atr": 8.0}, CTX)
        json.dumps(payload, allow_nan=False)
        ov = {o["id"]: o for o in payload["overlays"]}
        assert {"st_bull", "st_bear", "flips", "signals", "adx", "er"} <= set(ov)
        # las dos líneas nunca coexisten en la misma vela
        both = [(a, b) for a, b in zip(ov["st_bull"]["values"], ov["st_bear"]["values"],
                                       strict=True) if a is not None and b is not None]
        assert both == []
        assert {p["id"] for p in payload["panes"]} == {"regime"}
        labels = {p["label"] for p in payload["panel"]}
        assert {"Dirección", "Línea de Supertrend", "Edad del tramo"} <= labels
        assert any("trailing" in n for n in payload["meta"]["notes"])
        assert 3 <= len(payload["checklist"]) <= 6
        assert payload["signals"], "el escenario debe producir señales"

    def test_direccion_del_panel(self):
        res = STRAT.analyze(candles(trend_closes()), ISO, CTX)
        direction = next(p for p in res.panel if p.label == "Dirección")
        assert direction.value == "Alcista" and direction.tone == "bull"
