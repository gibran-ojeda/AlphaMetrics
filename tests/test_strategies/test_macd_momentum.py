"""macd_momentum: serie construida a mano (deriva + oscilación) y comprobación contra la librería."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from strategies import StrategyContext, get_strategy, kit, run
from strategies.base import prepare_frame
from strategies.plan import round_price
from trend import ma_cross, macd

T0 = pd.Timestamp("2026-11-03 00:00", tz="UTC")
CTX = StrategyContext(symbol="ETHUSDT", tf="5m", tick_size=0.01)
STRAT = get_strategy("macd_momentum")
ISO = {"adx_min": 0.0}  # aísla la regla de cruce y tendencia


def candles(closes: np.ndarray, wick: float = 0.15) -> pd.DataFrame:
    prev = np.concatenate([[closes[0]], closes[:-1]])
    high = np.maximum(prev, closes) + wick
    low = np.minimum(prev, closes) - wick
    idx = pd.date_range(T0, periods=len(closes), freq="5min")
    return pd.DataFrame({"open": np.round(prev, 2), "high": np.round(high, 2),
                         "low": np.round(low, 2), "close": np.round(closes, 2),
                         "volume": 10.0}, index=idx)


def drift_wave(n: int = 400, drift: float = 0.06, amp: float = 2.0) -> np.ndarray:
    i = np.arange(n)
    return 100.0 + drift * i + amp * np.sin(2 * np.pi * i / 30)


def mirror(df: pd.DataFrame, axis: float = 300.0) -> pd.DataFrame:
    return pd.DataFrame({"open": axis - df["open"], "high": axis - df["low"],
                         "low": axis - df["high"], "close": axis - df["close"],
                         "volume": df["volume"]}, index=df.index)


def expected_long_bars(df: pd.DataFrame, *, zero: bool = True) -> list[int]:
    """Barras de cruce al alza con MACD > 0 (opcional), sobre la EMA 50 y con pendiente."""
    c = df["close"]
    m = macd(c)
    ema = kit.safe_ema(c, 50)
    cross = ma_cross(m.macd, m.signal)
    ok = (cross > 0) & (c > ema) & (ema > ema.shift(3))
    if zero:
        ok &= m.macd > 0
    first = STRAT.first_signal_pos(STRAT.resolve(ISO))  # calentamiento impuesto por analyze
    return [int(i) for i in np.flatnonzero(ok.to_numpy()) if i >= first]


def bar_positions(df: pd.DataFrame, res) -> list[tuple[str, int]]:
    return [(s.side, int(df.index.get_loc(pd.Timestamp(s.bar_time, unit="s", tz="UTC"))))
            for s in res.signals]


class TestSenal:
    def test_largos_en_los_cruces_esperados(self):
        df = candles(drift_wave())
        exp = expected_long_bars(df)
        assert exp, "el escenario debe producir cruces válidos"
        res = STRAT.analyze(df, ISO, CTX)
        assert res.status == "ok"
        longs = [pos for side, pos in bar_positions(df, res) if side == "long"]
        assert longs == exp

    def test_niveles_del_largo(self):
        df = candles(drift_wave())
        res = STRAT.analyze(df, {**ISO, "rr": 2.5}, CTX)
        s = next(s for s in res.signals if s.side == "long")
        pos = int(df.index.get_loc(pd.Timestamp(s.bar_time, unit="s", tz="UTC")))
        atr = kit.at(kit.safe_atr(prepare_frame(df), 14), pos)
        assert s.entry == pytest.approx(df["close"].iat[pos]) and s.entry_type == "market"
        assert s.stop == pytest.approx(round_price(s.entry - 1.5 * atr, 0.01, "down"),
                                       abs=0.011)
        assert s.economics.rr == pytest.approx(2.5, abs=0.02)
        assert {"macd", "momentum"} <= set(s.tags) and s.max_hold_bars == 36

    def test_corto_espejo(self):
        df = candles(drift_wave())
        m = mirror(df)
        res = STRAT.analyze(m, ISO, CTX)
        shorts = [s for s in res.signals if s.side == "short"]
        assert shorts and all(s.stop > s.entry > s.targets[0] for s in shorts)
        # los cortos del espejo son los largos del original
        got = [pos for side, pos in bar_positions(m, res) if side == "short"]
        assert got == expected_long_bars(df)

    def test_sin_exigir_cero_hay_mas_senales(self):
        df = candles(drift_wave(drift=0.02))
        strict = STRAT.analyze(df, ISO, CTX)
        loose = STRAT.analyze(df, {**ISO, "zero_side": False}, CTX)
        assert len(loose.signals) > len(strict.signals)
        assert [pos for side, pos in bar_positions(df, loose) if side == "long"] == \
            expected_long_bars(df, zero=False)

    def test_giro_del_histograma_es_otro_gatillo(self):
        df = candles(drift_wave(drift=0.15))  # deriva fuerte: MACD casi siempre sobre cero
        cross = STRAT.analyze(df, ISO, CTX)
        turn = STRAT.analyze(df, {**ISO, "entry_mode": "turn"}, CTX)
        assert turn.signals
        assert {s.bar_time for s in turn.signals} != {s.bar_time for s in cross.signals}
        assert all("giro" in s.reason.lower() for s in turn.signals)
        # el giro se anticipa al cruce: la señal llega con el histograma aún negativo
        macd_ = macd(df["close"])
        for s in turn.signals:
            pos = int(df.index.get_loc(pd.Timestamp(s.bar_time, unit="s", tz="UTC")))
            assert s.side == "long" and macd_.histogram.iat[pos] < 0 < macd_.macd.iat[pos]

    def test_stop_en_el_swing(self):
        df = candles(drift_wave())
        res = STRAT.analyze(df, {**ISO, "stop_mode": "swing", "max_stop_atr": 6.0}, CTX)
        long_ = next(s for s in res.signals if s.side == "long")
        by_atr = STRAT.analyze(df, {**ISO, "max_stop_atr": 6.0}, CTX)
        same = next(s for s in by_atr.signals if s.bar_time == long_.bar_time)
        assert long_.stop != same.stop and long_.stop < long_.entry

    def test_stop_demasiado_lejano_se_descarta(self):
        df = candles(drift_wave())
        assert STRAT.analyze(df, {**ISO, "atr_mult": 4.0, "max_stop_atr": 2.0}, CTX).signals == ()

    def test_sin_repeticion_en_la_ventana(self):
        res = STRAT.analyze(candles(drift_wave()), ISO, CTX)
        pos = [p for side, p in bar_positions(candles(drift_wave()), res) if side == "long"]
        assert all(b - a > 3 for a, b in zip(pos, pos[1:], strict=False))


class TestFiltros:
    def test_adx_filtra_el_lateral(self):
        # ruido sin deriva: el MACD cruza a menudo, pero el ADX casi nunca llega a 40
        rng = np.random.default_rng(4)
        x = np.zeros(400)
        for i in range(1, 400):
            x[i] = 0.9 * x[i - 1] + rng.normal(0, 0.4)
        df = candles(100 + x)
        free = STRAT.analyze(df, {**ISO, "zero_side": False}, CTX)
        strict = STRAT.analyze(df, {"adx_min": 40.0, "zero_side": False}, CTX)
        assert len(free.signals) > 0 and len(strict.signals) < len(free.signals)
        assert any(c.label.startswith("ADX") for c in strict.checklist)

    def test_parametros_incoherentes(self):
        with pytest.raises(ValueError):
            STRAT.resolve({"macd_fast": 30, "macd_slow": 20})
        with pytest.raises(ValueError):
            STRAT.resolve({"min_stop_atr": 4.0, "max_stop_atr": 2.0})


class TestPresentacion:
    def test_overlays_panel_y_payload(self):
        payload = run("macd_momentum", candles(drift_wave()), ISO, CTX)
        json.dumps(payload, allow_nan=False)
        ov = {o["id"]: o for o in payload["overlays"]}
        assert {"trend_ema", "crosses", "signals", "macd_hist", "macd_line", "macd_signal",
                "adx"} <= set(ov)
        assert ov["macd_hist"]["type"] == "histogram" and ov["macd_hist"]["pane"] == "macd"
        roles = {r for r in ov["macd_hist"]["bar_roles"] if r is not None}
        assert roles <= {"bull", "bear", "muted"} and {"bull", "bear"} <= roles
        assert {p["id"] for p in payload["panes"]} == {"macd", "regime"}
        assert {"MACD", "Tendencia", "Régimen"} <= {p["group"] for p in payload["panel"]}
        assert 3 <= len(payload["checklist"]) <= 6
        assert payload["signals"][0]["outcome"]["status"] in ("closed", "open")
        assert payload["stats"]["counts"]["signals"] == len(payload["signals"])

    def test_checklist_dice_que_falta(self):
        res = STRAT.analyze(candles(drift_wave()), ISO, CTX)
        met = {c.label: c.met for c in res.checklist}
        trend = next(v for k, v in met.items() if k.startswith("Precio"))
        cross = next(v for k, v in met.items() if "cruza" in k)
        assert trend is True and cross is False  # tendencia a favor, pero hoy no hay cruce
