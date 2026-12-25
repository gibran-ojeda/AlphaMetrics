"""ma_cross_fast: series construidas a mano y comprobación contra la librería."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from strategies import StrategyContext, get_strategy, kit, run
from strategies.base import prepare_frame
from strategies.plan import round_price
from trend import ma_cross

T0 = pd.Timestamp("2026-11-03 00:00", tz="UTC")
CTX = StrategyContext(symbol="ETHUSDT", tf="5m", tick_size=0.01)
STRAT = get_strategy("ma_cross_fast")
# Aísla la regla: sin filtro de rango ni de volatilidad.
ISO = {"range_filter": "er", "er_min": 0.0, "vol_min_pct": 0.0}


def candles(closes: np.ndarray, wick: float = 0.15) -> pd.DataFrame:
    prev = np.concatenate([[closes[0]], closes[:-1]])
    high = np.maximum(prev, closes) + wick
    low = np.minimum(prev, closes) - wick
    idx = pd.date_range(T0, periods=len(closes), freq="5min")
    return pd.DataFrame({"open": np.round(prev, 2), "high": np.round(high, 2),
                         "low": np.round(low, 2), "close": np.round(closes, 2),
                         "volume": 10.0}, index=idx)


def wave(n: int = 400, drift: float = 0.06, amp: float = 2.0) -> np.ndarray:
    i = np.arange(n)
    return 100.0 + drift * i + amp * np.sin(2 * np.pi * i / 30)


def mirror(df: pd.DataFrame, axis: float = 300.0) -> pd.DataFrame:
    return pd.DataFrame({"open": axis - df["open"], "high": axis - df["low"],
                         "low": axis - df["high"], "close": axis - df["close"],
                         "volume": df["volume"]}, index=df.index)


def noise(n: int = 400, seed: int = 4) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = np.zeros(n)
    for i in range(1, n):
        x[i] = 0.9 * x[i - 1] + rng.normal(0, 0.4)
    return 100.0 + x


def positions(df: pd.DataFrame, res) -> list[tuple[str, int]]:
    return [(s.side, int(df.index.get_loc(pd.Timestamp(s.bar_time, unit="s", tz="UTC"))))
            for s in res.signals]


def cross_bars(df: pd.DataFrame, sign: int) -> list[int]:
    c = df["close"]
    cr = ma_cross(kit.safe_ema(c, 9), kit.safe_ema(c, 21))
    return [int(i) for i in np.flatnonzero((cr == sign).to_numpy())]


class TestSenal:
    def test_senales_en_cada_cruce(self):
        df = candles(wave())
        res = STRAT.analyze(df, ISO, CTX)
        assert res.status == "ok"
        longs = [p for side, p in positions(df, res) if side == "long"]
        shorts = [p for side, p in positions(df, res) if side == "short"]
        # con los filtros apagados, cada cruce tras el calentamiento impuesto por analyze
        first = STRAT.first_signal_pos(STRAT.resolve(ISO))
        assert longs == [i for i in cross_bars(df, +1) if i >= first]
        assert shorts == [i for i in cross_bars(df, -1) if i >= first]
        assert len(longs) >= 5 and len(shorts) >= 5

    def test_niveles_del_largo(self):
        df = candles(wave())
        res = STRAT.analyze(df, {**ISO, "rr": 2.5}, CTX)
        s = next(s for s in res.signals if s.side == "long")
        pos = int(df.index.get_loc(pd.Timestamp(s.bar_time, unit="s", tz="UTC")))
        atr = kit.at(kit.safe_atr(prepare_frame(df), 14), pos)
        assert s.entry == pytest.approx(df["close"].iat[pos]) and s.entry_type == "market"
        assert s.stop == pytest.approx(round_price(s.entry - 1.5 * atr, 0.01, "down"),
                                       abs=0.011)
        assert s.economics.rr == pytest.approx(2.5, abs=0.02)
        assert {"ma_cross", "ema"} <= set(s.tags) and "EMA 9 cruza sobre la EMA 21" in s.reason

    def test_corto_espejo(self):
        df = candles(wave())
        res = STRAT.analyze(df, ISO, CTX)
        res_m = STRAT.analyze(mirror(df), ISO, CTX)
        assert [(("short" if s == "long" else "long"), p) for s, p in positions(df, res)] == \
            positions(mirror(df), res_m)
        shorts = [s for s in res_m.signals if s.side == "short"]
        assert shorts and all(s.stop > s.entry > s.targets[0] for s in shorts)

    def test_tipo_de_media_cambia_las_senales(self):
        df = candles(wave())
        by_type = {t: {s.bar_time for s in STRAT.analyze(df, {**ISO, "ma_type": t}, CTX).signals}
                   for t in ("ema", "hma", "kama")}
        assert all(by_type.values())
        assert by_type["ema"] != by_type["hma"] and by_type["ema"] != by_type["kama"]
        hma_sigs = STRAT.analyze(df, {**ISO, "ma_type": "hma"}, CTX).signals
        assert "hma" in hma_sigs[0].tags and "HMA 9" in hma_sigs[0].reason

    def test_stop_cercano_es_el_mas_cercano(self):
        df = candles(wave())
        wide = {**ISO, "max_stop_atr": 6.0}
        by_atr = {s.bar_time: s for s in STRAT.analyze(df, wide, CTX).signals}
        near = {s.bar_time: s for s in STRAT.analyze(df, {**wide, "stop_mode": "nearest"},
                                                      CTX).signals}
        swing = {s.bar_time: s for s in STRAT.analyze(df, {**wide, "stop_mode": "swing"},
                                                       CTX).signals}
        common = set(by_atr) & set(near) & set(swing)
        assert common
        for t in common:
            a, n = by_atr[t], near[t]
            # el stop "cercano" nunca queda más lejos que el de ATR (largos: más alto)
            assert (n.stop >= a.stop) if a.side == "long" else (n.stop <= a.stop)
        assert any(swing[t].stop != by_atr[t].stop for t in common)

    def test_stop_demasiado_lejano_se_descarta(self):
        df = candles(wave())
        assert STRAT.analyze(df, {**ISO, "atr_mult": 4.0, "max_stop_atr": 2.0}, CTX).signals == ()

    def test_sin_repeticion_en_la_ventana(self):
        df = candles(wave())
        pos = [p for side, p in positions(df, STRAT.analyze(df, ISO, CTX)) if side == "long"]
        assert all(b - a > 3 for a, b in zip(pos, pos[1:], strict=False))


class TestFiltros:
    def test_choppiness_descarta_cruces_en_rango(self):
        df = candles(noise())
        free = STRAT.analyze(df, {**ISO, "range_filter": "chop", "chop_max": 100.0}, CTX)
        strict = STRAT.analyze(df, {**ISO, "range_filter": "chop", "chop_max": 40.0}, CTX)
        assert len(free.signals) > len(strict.signals)
        assert any("Choppiness" in c.label for c in strict.checklist)

    def test_efficiency_ratio_descarta_cruces_en_rango(self):
        df = candles(noise())
        free = STRAT.analyze(df, ISO, CTX)
        strict = STRAT.analyze(df, {**ISO, "er_min": 0.6}, CTX)
        assert len(free.signals) > len(strict.signals)

    def test_volatilidad_comprimida_bloquea(self):
        # 250 velas de oscilación amplia y luego amplitud pequeña: el ATR cae al percentil
        # bajo de su ventana de 100 velas (después, relativo a sí mismo, se normaliza)
        i = np.arange(400)
        amp = np.where(i < 250, 3.0, 0.3)
        df = candles(100.0 + 0.0 * i + amp * np.sin(2 * np.pi * i / 20), wick=0.05)
        free = STRAT.analyze(df, ISO, CTX)
        gated = STRAT.analyze(df, {**ISO, "vol_min_pct": 50.0}, CTX)
        late_free = [p for _, p in positions(df, free) if 300 <= p < 340]
        late_gated = [p for _, p in positions(df, gated) if 300 <= p < 340]
        assert late_free and not late_gated

    def test_filtros_apagados_equivalen_a_cruce_puro(self):
        df = candles(noise())
        res = STRAT.analyze(df, ISO, CTX)
        crosses = set(cross_bars(df, +1)) | set(cross_bars(df, -1))
        assert {p for _, p in positions(df, res)} <= crosses

    def test_parametros_incoherentes(self):
        with pytest.raises(ValueError):
            STRAT.resolve({"fast": 30, "slow": 20})
        with pytest.raises(ValueError):
            STRAT.resolve({"min_stop_atr": 4.0, "max_stop_atr": 2.0})


class TestPresentacion:
    def test_overlays_panel_y_payload(self):
        payload = run("ma_cross_fast", candles(wave()),
                      {"range_filter": "er", "vol_min_pct": 30.0}, CTX)
        json.dumps(payload, allow_nan=False)
        ov = {o["id"]: o for o in payload["overlays"]}
        assert {"ma_fast", "ma_slow", "filtered_crosses", "signals", "chop", "er",
                "atr_pct"} <= set(ov)
        assert ov["chop"]["visible"] is False and ov["er"]["visible"] is True
        assert [p["id"] for p in payload["panes"]] == ["regime"]
        assert payload["panes"][0]["fixed_range"] == [0, 100]
        assert {"Medias", "Filtros"} <= {p["group"] for p in payload["panel"]}
        assert 3 <= len(payload["checklist"]) <= 6
        assert any("cruce inverso" in n for n in payload["meta"]["notes"])
        assert payload["stats"]["counts"]["signals"] == len(payload["signals"])

    def test_cruces_descartados_se_marcan(self):
        df = candles(noise())
        payload = run("ma_cross_fast", df, {"range_filter": "chop", "chop_max": 30.0}, CTX)
        ov = {o["id"]: o for o in payload["overlays"]}
        assert len(ov["filtered_crosses"]["items"]) > 0
        assert all(it["role"] == "muted" for it in ov["filtered_crosses"]["items"])

    def test_checklist_dice_que_falta(self):
        res = STRAT.analyze(candles(wave()), ISO, CTX)
        cross = next(c for c in res.checklist if "cruza" in c.label)
        assert cross.met is False  # la última vela no es un cruce
        assert any(c.met for c in res.checklist)
