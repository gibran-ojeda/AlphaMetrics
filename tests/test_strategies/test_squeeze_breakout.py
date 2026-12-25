"""squeeze_breakout: compresión larga (velas de mechas anchas y cierres casi planos) y rampa."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from strategies import StrategyContext, get_strategy, kit, run
from strategies.base import prepare_frame
from strategies.plan import round_price
from strategies.serialize import epoch_seconds
from volatility import bollinger_bands, keltner, squeeze

from .conftest import build_scenario

T0 = pd.Timestamp("2026-11-03 00:00", tz="UTC")
CTX = StrategyContext(symbol="ETHUSDT", tf="5m", tick_size=0.01)
STRAT = get_strategy("squeeze_breakout")
RAMP = [100.8, 101.6, 102.4, 103.2, 104.0]
N0 = 60  # velas comprimidas previas a la rampa


def build(ramp: list[float] = RAMP, volume: list[float] | None = None) -> pd.DataFrame:
    """60 velas con mechas de ±0,5 y cierres 100,0 / 100,1; después la rampa y 12 velas planas."""
    closes = [100.0 + 0.1 * (i % 2) for i in range(N0)] + list(ramp) + [ramp[-1]] * 12
    rows = []
    prev = closes[0]
    for c in closes:
        rows.append((prev, max(prev, c) + 0.5, min(prev, c) - 0.5, c))
        prev = c
    o, h, lo, c = (np.round(np.array(x), 2) for x in zip(*rows, strict=True))
    vol = np.full(len(rows), 10.0) if volume is None else np.array(volume, dtype=float)
    idx = pd.date_range(T0, periods=len(rows), freq="5min")
    return pd.DataFrame({"open": o, "high": h, "low": lo, "close": c, "volume": vol}, index=idx)


def mirror(df: pd.DataFrame, axis: float = 200.0) -> pd.DataFrame:
    return pd.DataFrame({"open": axis - df["open"], "high": axis - df["low"],
                         "low": axis - df["high"], "close": axis - df["close"],
                         "volume": df["volume"]}, index=df.index)


def fire_pos(df: pd.DataFrame) -> int:
    sq = squeeze(df["high"], df["low"], df["close"])
    return int(np.flatnonzero(sq.fired.to_numpy())[-1])


class TestSenal:
    def test_largo_en_el_disparo(self):
        df = build()
        f = fire_pos(df)
        res = STRAT.analyze(df, {}, CTX)
        assert [(s.side, s.bar_time) for s in res.signals] == [
            ("long", int(df.index[f].timestamp()))]
        s = res.signals[0]
        frame = prepare_frame(df)
        atr = kit.at(kit.safe_atr(frame, 20), f)
        mid = kit.at(keltner(frame["high"], frame["low"], frame["close"], 20, 1.5).middle, f)
        assert s.entry == pytest.approx(df["close"].iloc[f]) and s.entry_type == "market"
        assert s.stop == pytest.approx(round_price(mid - 0.25 * atr, 0.01, "down"))
        assert s.targets[0] == pytest.approx(s.entry + 2.0 * (s.entry - s.stop), abs=0.011)
        assert s.max_hold_bars == 12 and "squeeze" in s.tags
        assert "Squeeze de" in s.reason

    def test_corto_espejo(self):
        res = STRAT.analyze(mirror(build()), {}, CTX)
        assert [s.side for s in res.signals] == ["short"]
        assert res.signals[0].stop > res.signals[0].entry

    def test_una_senal_por_disparo(self):
        res = STRAT.analyze(build(), {"fire_window": 10}, CTX)
        assert len(res.signals) == 1

    def test_squeeze_minimo_en_el_limite(self):
        df = build()
        f = fire_pos(df)
        sq = squeeze(df["high"], df["low"], df["close"])
        run_len = int(sq.bars_in_squeeze.iloc[f - 1])
        assert run_len > 30
        assert len(STRAT.analyze(df, {"min_squeeze": run_len}, CTX).signals) == 1
        assert STRAT.analyze(df, {"min_squeeze": run_len + 1}, CTX).signals == ()

    def test_sin_squeeze_no_hay_senal(self):
        t = np.arange(120, dtype=float)
        close = 100.0 + 0.5 * t  # tendencia limpia: bandas anchas, Keltner estrecho
        df = pd.DataFrame({"open": close - 0.5, "high": close + 0.1, "low": close - 0.6,
                           "close": close, "volume": 10.0},
                          index=pd.date_range(T0, periods=120, freq="5min"))
        res = STRAT.analyze(df, {}, CTX)
        assert res.signals == () and any("squeeze" in n for n in res.notes)

    def test_sin_exigir_aceleracion(self):
        df = build()
        assert len(STRAT.analyze(df, {"need_accel": False}, CTX).signals) == 1

    def test_confirmacion_bollinger_o_ninguna(self):
        df = build()
        for confirm in ("none", "bollinger", "donchian"):
            assert len(STRAT.analyze(df, {"confirm": confirm}, CTX).signals) == 1


class TestGestion:
    def test_stop_atr_y_banda(self):
        df = build()
        f = fire_pos(df)
        frame = prepare_frame(df)
        atr = kit.at(kit.safe_atr(frame, 20), f)
        s = STRAT.analyze(df, {"stop_mode": "atr", "stop_atr": 1.5}, CTX).signals[0]
        assert s.entry - s.stop == pytest.approx(1.5 * atr, abs=0.011)
        band = keltner(frame["high"], frame["low"], frame["close"], 20, 1.5).lower
        s = STRAT.analyze(df, {"stop_mode": "kc_band", "max_stop_atr": 10.0}, CTX).signals[0]
        assert s.stop == pytest.approx(
            round_price(kit.at(band, f) - 0.25 * atr, 0.01, "down"))

    def test_objetivo_por_altura_de_la_compresion(self):
        df = build()
        f = fire_pos(df)
        bb = bollinger_bands(df["close"], 20, 2.0)
        width = float(bb.upper.iloc[f - 1] - bb.lower.iloc[f - 1])
        s = STRAT.analyze(df, {"target_mode": "width", "rr": 3.0}, CTX).signals[0]
        assert s.targets[0] == pytest.approx(round_price(s.entry + 3 * width, 0.01, "down"))

    def test_stop_demasiado_lejano_se_descarta(self):
        assert STRAT.analyze(build(), {"max_stop_atr": 1.0}, CTX).signals == ()


class TestVolumen:
    def test_rvol_filtra(self):
        vol = [10.0] * (N0 + 17)
        vol[N0:N0 + 5] = [40.0] * 5
        df = build(volume=vol)
        res = STRAT.analyze(df, {"rvol_min": 2.0}, CTX)
        assert len(res.signals) == 1
        rv = next(p for p in res.panel if p.label == "RVOL de la vela")
        assert rv.value is not None
        assert STRAT.analyze(df, {"rvol_min": 5.0}, CTX).signals == ()
        # con volumen constante el RVOL es 1: no pasa 2,0
        assert STRAT.analyze(build(), {"rvol_min": 2.0}, CTX).signals == ()

    def test_volumen_cero_bloquea_con_nota(self):
        df = build().assign(volume=0.0)
        res = STRAT.analyze(df, {"rvol_min": 1.5}, CTX)
        assert res.signals == () and any("volumen" in n for n in res.notes)
        assert len(STRAT.analyze(df, {}, CTX).signals) == 1  # sin filtro opera igual


class TestPresentacion:
    def test_payload_y_overlays(self):
        payload = run("squeeze_breakout", build(), {}, CTX)
        json.dumps(payload, allow_nan=False)
        ov = {o["id"]: o for o in payload["overlays"]}
        assert {"squeeze_zones", "bb", "kc", "kc_mid", "squeeze_events", "signals", "momentum",
                "squeeze_dots"} <= set(ov)
        assert ov["bb"]["type"] == "band" and ov["momentum"]["type"] == "histogram"
        assert ov["momentum"]["pane"] == "momentum"
        assert {p["id"] for p in payload["panes"]} == {"momentum"}
        zone = ov["squeeze_zones"]["items"][0]
        assert zone["role"] == "warn" and "Squeeze" in zone["label"]
        texts = {m["text"] for m in ov["squeeze_events"]["items"]}
        assert {"ON", "OFF"} <= texts
        roles = {r for r in ov["momentum"]["bar_roles"] if r}
        assert roles <= {"bull", "bear", "muted"} and "bull" in roles
        assert {"Squeeze", "Momentum", "Ruptura", "Volatilidad", "Volumen"} <= {
            p["group"] for p in payload["panel"]}
        assert payload["signals"][0]["outcome"]["status"] == "closed"

    def test_checklist_en_squeeze_dice_que_falta(self):
        df = build().iloc[:N0 + 2]  # aún comprimido, sin disparo
        res = STRAT.analyze(df, {}, CTX)
        assert res.signals == ()
        met = {c.label: c.met for c in res.checklist}
        assert any("Squeeze previo" in lbl and v for lbl, v in met.items())
        assert any("liberado" in lbl and not v for lbl, v in met.items())
        assert 3 <= len(res.checklist) <= 7
        state = next(p for p in res.panel if p.label == "Estado")
        assert "en squeeze" in str(state.value)

    def test_propuesta_vigente(self):
        df = build().iloc[:N0 + 4]  # termina justo en la vela del disparo
        res = STRAT.analyze(df, {}, CTX)
        assert res.proposal is not None and res.proposal.signal == res.signals[0]


class TestCausalidad:
    @pytest.mark.parametrize("name", ["tendencia", "rango", "sesiones_3m", "metal_hueco"])
    def test_prefijo_estable(self, name: str):
        sc = build_scenario(name)
        params = {"min_squeeze": 2, "confirm": "none", "need_accel": False}
        full = STRAT.analyze(sc.df, params, sc.ctx).to_dict()["signals"]
        assert full, "el escenario debe producir señales con parámetros relajados"
        n = len(sc.df)
        for frac in (0.4, 0.55, 0.7, 0.9):
            sub, ctx = sc.prefix(int(n * frac))
            cutoff = int(epoch_seconds(sub.index[-1:])[0]) + ctx.tf_seconds
            expected = [s for s in full if s["signal_time"] <= cutoff]
            assert STRAT.analyze(sub, params, ctx).to_dict()["signals"] == expected
