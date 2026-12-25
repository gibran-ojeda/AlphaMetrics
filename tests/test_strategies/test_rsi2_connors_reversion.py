"""rsi2_connors_reversion: rampa alcista construida a mano con una caída brusca de dos velas."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from strategies import StrategyContext, get_strategy, kit, run
from strategies.base import prepare_frame
from strategies.plan import round_price
from trend import sma

T0 = pd.Timestamp("2026-11-03 00:00", tz="UTC")
# Sin costes: estos escenarios a mano prueban la lógica de niveles, no el suelo de
# stop por comisiones (B1), que tiene sus propios tests en test_plan.py.
CTX = StrategyContext(symbol="ETHUSDT", tf="5m", tick_size=0.01, fee_bps_taker=0.0,
                      fee_bps_maker=0.0, slippage_bps=0.0)
STRAT = get_strategy("rsi2_connors_reversion")
RAMP = 250
DROP = RAMP + 1  # posición de la 2.ª vela de caída: aquí el RSI(2) baja de 10
# salida clásica en la SMA(5) (el defecto es un R:R fijo desde C2)
SMA_EXIT = {"target_mode": "sma", "min_rr": 0.25}


def frame_from(closes: list[float]) -> pd.DataFrame:
    rows = []
    prev = closes[0]
    for c in closes:
        rows.append((prev, max(prev, c) + 0.05, min(prev, c) - 0.05, c))
        prev = c
    o, h, lo, c = (np.round(np.array(x), 2) for x in zip(*rows))
    idx = pd.date_range(T0, periods=len(rows), freq="5min")
    return pd.DataFrame({"open": o, "high": h, "low": lo, "close": c, "volume": 10.0},
                        index=idx)


def ramp_and_drop(n_after: int = 0, drops: int = 2) -> pd.DataFrame:
    """250 velas subiendo 0,1 y luego ``drops`` caídas de 0,6 (más ``n_after`` velas planas)."""
    closes = [100.0 + 0.1 * i for i in range(RAMP)]
    for _ in range(drops):
        closes.append(round(closes[-1] - 0.6, 2))
    closes += [closes[-1]] * n_after
    return frame_from(closes)


def mirror(df: pd.DataFrame, axis: float = 250.0) -> pd.DataFrame:
    return pd.DataFrame({"open": axis - df["open"], "high": axis - df["low"],
                         "low": axis - df["high"], "close": axis - df["close"],
                         "volume": df["volume"]}, index=df.index)


class TestSenal:
    def test_largo_tras_caida_extrema(self):
        df = ramp_and_drop()
        res = STRAT.analyze(df, SMA_EXIT, CTX)
        assert res.status == "ok"
        # solo la primera vela en extremo: la tercera (si la hubiera) caería en enfriamiento
        assert [(s.side, s.bar_time) for s in res.signals] == [
            ("long", int(df.index[DROP].timestamp()))]
        s = res.signals[0]
        frame = prepare_frame(df)
        atr = kit.at(kit.safe_atr(frame, 14), DROP)
        close = float(df["close"].iat[DROP])
        assert s.entry == pytest.approx(close) and s.entry_type == "market"
        assert s.stop == pytest.approx(round_price(close - 2.0 * atr, 0.01, "down"))
        sma5 = float(sma(frame["close"], 5).iat[DROP])
        assert s.targets[0] == pytest.approx(round_price(sma5, 0.01, "down"))
        assert s.targets[0] > s.entry and len(s.targets) == 1
        assert s.max_hold_bars == 12 and "rsi2" in s.tags and s.side == "long"

    def test_corto_espejo(self):
        df = mirror(ramp_and_drop())
        res = STRAT.analyze(df, None, CTX)
        assert [(s.side, s.bar_time) for s in res.signals] == [
            ("short", int(df.index[DROP].timestamp()))]
        s = res.signals[0]
        assert s.stop > s.entry > s.targets[0]

    def test_objetivo_rr_fijo(self):
        s = STRAT.analyze(ramp_and_drop(), {"target_mode": "rr", "rr": 1.5}, CTX).signals[0]
        assert (s.targets[0] - s.entry) == pytest.approx(1.5 * (s.entry - s.stop), abs=0.02)

    def test_umbral_mas_estricto_no_dispara(self):
        # el RSI(2) en la 2.ª vela es ≈ 5,3: con umbral 3 aún no hay señal (sí en la 3.ª, ≈ 2,6)
        res = STRAT.analyze(ramp_and_drop(), {"os_level": 3.0}, CTX)
        assert res.signals == ()
        res3 = STRAT.analyze(ramp_and_drop(drops=3), {"os_level": 3.0}, CTX)
        assert [s.bar_time for s in res3.signals] == [int(res3.frame.index[DROP + 1].timestamp())]

    def test_min_rr_descarta_objetivo_cercano(self):
        res = STRAT.analyze(ramp_and_drop(), {**SMA_EXIT, "min_rr": 5.0}, CTX)
        assert res.signals == ()


class TestFiltros:
    def test_tendencia_bajista_bloquea_largos(self):
        closes = [130.0 - 0.1 * i for i in range(RAMP)]
        df = frame_from([round(x, 2) for x in closes])
        assert STRAT.analyze(df, None, CTX).signals == ()
        # objetivo en la SMA(5), cerca en una caída suave: sin el mínimo de R:R por defecto
        free = STRAT.analyze(df, {"trend_mode": "off", "min_rr": 0.25}, CTX)
        assert free.signals and all(s.side == "long" for s in free.signals)
        assert any("Sin filtro de tendencia" in n for n in free.notes)

    def test_enfriamiento(self):
        df = ramp_and_drop(drops=4)
        base = STRAT.analyze(df, {"os_level": 20.0, "cooldown_bars": 0}, CTX)
        assert len(base.signals) >= 3
        cool = STRAT.analyze(df, {"os_level": 20.0, "cooldown_bars": 10}, CTX)
        assert len(cool.signals) == 1

    def test_sin_historia_para_la_media_avisa(self):
        df = ramp_and_drop().iloc[:100]  # menos de 200 velas: la SMA 200 no existe
        res = STRAT.analyze(df, None, CTX)
        assert res.status == "ok" and res.signals == ()
        assert any("Faltan velas" in n for n in res.notes)
        trend_check = next(c for c in res.checklist if "SMA 200" in c.label)
        assert trend_check.met is False


class TestPresentacion:
    def test_propuesta_en_la_vela_del_extremo(self):
        res = STRAT.analyze(ramp_and_drop(), None, CTX)
        assert res.proposal is not None and res.proposal.signal == res.signals[0]

    def test_propuesta_caduca(self):
        res = STRAT.analyze(ramp_and_drop(n_after=3), {"cooldown_bars": 6}, CTX)
        assert len(res.signals) == 1 and res.proposal is None

    def test_checklist_y_panel_dicen_que_falta(self):
        res = STRAT.analyze(ramp_and_drop(n_after=4), None, CTX)
        met = {c.label: c.met for c in res.checklist}
        assert met["Precio sobre la SMA 200"] is True
        assert any(lbl.startswith("RSI(2) <") for lbl in met)
        groups = {p.group for p in res.panel}
        assert {"Oscilador", "Tendencia", "Salida", "Volatilidad"} <= groups
        assert 6 <= len(res.panel) <= 12 and 3 <= len(res.checklist) <= 6

    def test_connors_y_payload(self):
        payload = run("rsi2_connors_reversion", ramp_and_drop(n_after=30),
                      {"oscillator": "connors", "os_level": 20.0}, CTX)
        json.dumps(payload, allow_nan=False)
        ov = {o["id"]: o for o in payload["overlays"]}
        assert {"trend_ma", "exit_ma", "osc", "extremes", "signals"} <= set(ov)
        assert ov["osc"]["pane"] == "osc" and ov["osc"]["label"] == "RSI de Connors"
        pane = payload["panes"][0]
        assert pane["id"] == "osc" and pane["fixed_range"] == [0, 100]
        assert [r["value"] for r in pane["ref_lines"]] == [80.0, 50.0, 20.0]
        assert any("Percent rank" in p["label"] for p in payload["panel"])

    def test_filtro_htf_con_base_1m(self):
        df = ramp_and_drop(n_after=2)
        base = pd.DataFrame({
            "open": np.repeat(df["open"].to_numpy(), 5), "high": np.repeat(df["high"].to_numpy(), 5),
            "low": np.repeat(df["low"].to_numpy(), 5), "close": np.repeat(df["close"].to_numpy(), 5),
            "volume": 2.0,
        }, index=pd.date_range(df.index[0], periods=5 * len(df), freq="1min"))
        res = STRAT.analyze(df, {"trend_mode": "htf"}, CTX.with_base(base))
        assert res.status == "ok"
        assert any(o.id == "trend_ma" and "20m" in o.label for o in res.overlays)

    @pytest.mark.parametrize("bad", [{"os_level": 0.0}, {"trend_mode": "x"}, {"rr": 0.0}])
    def test_parametros_invalidos(self, bad):
        with pytest.raises(ValueError):
            STRAT.resolve(bad)
