"""stoch_range_fade: oscilación sinusoidal (rango lateral) y rampa (sin rango) construidas a mano."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from strategies import StrategyContext, get_strategy, run
from strategies.plan import round_price
from trend import stochastic

T0 = pd.Timestamp("2026-11-03 00:00", tz="UTC")
CTX = StrategyContext(symbol="ETHUSDT", tf="5m", tick_size=0.01)
STRAT = get_strategy("stoch_range_fade")
# La sinusoide (periodo 40) mide ≈ 13 ATR: el rango abarca un ciclo completo (40 velas), se
# amplía el límite de amplitud y se aísla la regla del resto de filtros.
RP = 40
ISOLATED = {"range_period": RP, "max_range_atr": 20.0, "adx_max": 0.0, "min_stop_atr": 0.0, "max_stop_atr": 10.0,
            "min_rr": 0.0}
N = 300


def frame_from(closes: list[float]) -> pd.DataFrame:
    rows, prev = [], closes[0]
    for c in closes:
        rows.append((prev, max(prev, c) + 0.05, min(prev, c) - 0.05, c))
        prev = c
    o, h, lo, c = (np.round(np.array(x), 2) for x in zip(*rows))
    idx = pd.date_range(T0, periods=len(rows), freq="5min")
    return pd.DataFrame({"open": o, "high": h, "low": lo, "close": c, "volume": 10.0},
                        index=idx)


def sine(n: int = N) -> pd.DataFrame:
    return frame_from([round(103.0 + 3.0 * np.sin(2 * np.pi * i / 40), 2) for i in range(n)])


def ramp(n: int = N) -> pd.DataFrame:
    return frame_from([round(100.0 + 0.4 * i, 2) for i in range(n)])


def prev_range(df: pd.DataFrame, pos: int, n: int = RP) -> tuple[float, float]:
    win = df.iloc[pos - n : pos]
    return float(win["high"].max()), float(win["low"].min())


def bar_pos(df: pd.DataFrame, t: int) -> int:
    return int(np.flatnonzero(np.array([int(x.timestamp()) for x in df.index]) == t)[0])


class TestSenal:
    def test_largos_en_el_suelo_y_cortos_en_el_techo(self):
        df = sine()
        res = STRAT.analyze(df, ISOLATED, CTX)
        assert res.status == "ok"
        assert {s.side for s in res.signals} == {"long", "short"}
        st = stochastic(df["high"], df["low"], df["close"], 14, 3, 3)
        for s in res.signals:
            i = bar_pos(df, s.bar_time)
            top, bottom = prev_range(df, i)
            mid = (top + bottom) / 2
            close = float(df["close"].iat[i])
            frac = (close - bottom) / (top - bottom)
            assert s.entry == pytest.approx(close)
            if s.side == "long":
                assert 0 <= frac <= 0.33
                assert st.k.iat[i - 1] < 20 and st.k.iat[i - 1] <= st.d.iat[i - 1]
                assert st.k.iat[i] > st.d.iat[i]
                assert s.stop < bottom and s.stop < float(df["low"].iat[i])
                assert s.targets[0] == pytest.approx(round_price(mid, 0.01, "down"))
                assert s.targets[1] == pytest.approx(round_price(top, 0.01, "down"))
            else:
                assert 0.67 <= frac <= 1
                assert st.k.iat[i - 1] > 80 and st.k.iat[i - 1] >= st.d.iat[i - 1]
                assert st.k.iat[i] < st.d.iat[i]
                assert s.stop > top and s.stop > float(df["high"].iat[i])
                assert s.targets[0] == pytest.approx(round_price(mid, 0.01, "up"))
                assert s.targets[1] == pytest.approx(round_price(bottom, 0.01, "up"))
            assert "range" in s.tags and s.max_hold_bars == 24

    def test_la_vela_de_senal_no_contamina_el_rango(self):
        # el rango se mide con las 40 velas previas: si la señal rompiera el suelo, el suelo
        # que usa el stop sigue siendo el de antes de la vela
        df = sine()
        res = STRAT.analyze(df, ISOLATED, CTX)
        for s in res.signals:
            i = bar_pos(df, s.bar_time)
            top, bottom = prev_range(df, i)
            assert (s.stop < bottom) if s.side == "long" else (s.stop > top)

    def test_min_rr_pasa_el_objetivo_al_borde_opuesto(self):
        assert STRAT.analyze(sine(), ISOLATED, CTX).signals
        # con 2 ATR de margen el centro del rango paga 3,25R y el borde opuesto 6,6R: con un
        # mínimo de 5R el objetivo pasa al borde (C2, ``promote_t2``) en vez de descartar
        params = {**ISOLATED, "min_rr": 5.0, "stop_pad_atr": 2.0}
        res = STRAT.analyze(sine(), params, CTX).signals
        assert res and all(len(s.targets) == 1 for s in res)
        assert all(any("pasa a T2" in w for w in s.warnings) for s in res)
        assert all(abs(s.targets[0] - s.entry) / abs(s.entry - s.stop) >= 5.0 for s in res)

    def test_umbral_mas_estricto_da_menos_senales(self):
        base = STRAT.analyze(sine(), ISOLATED, CTX)
        strict = STRAT.analyze(sine(), {**ISOLATED, "os_level": 5.0}, CTX)
        assert {s.id for s in strict.signals} <= {s.id for s in base.signals}

    def test_stochrsi(self):
        res = STRAT.analyze(sine(), {**ISOLATED, "oscillator": "stochrsi"}, CTX)
        assert res.status == "ok" and res.signals
        assert any("StochRSI" in o.label for o in res.overlays if o.id == "stoch_k")
        assert any("StochRSI" in s.reason for s in res.signals)


class TestFiltros:
    def test_tendencia_no_es_rango(self):
        df = ramp()
        res = STRAT.analyze(df, {"adx_max": 0.0, "max_range_atr": 6.0}, CTX)
        assert res.signals == ()
        rango = next(c for c in res.checklist if c.label.startswith("Rango lateral"))
        assert rango.met is False

    def test_adx_alto_bloquea(self):
        res = STRAT.analyze(sine(), {**ISOLATED, "adx_max": 1.0}, CTX)
        assert res.signals == ()
        adx = next(c for c in res.checklist if c.label.startswith("ADX"))
        assert adx.met is False

    def test_amplitud_minima_descarta_rangos_estrechos(self):
        res = STRAT.analyze(sine(), {**ISOLATED, "range_period": 8, "min_range_atr": 10.0},
                            CTX)  # 8 velas de la sinusoide miden bastante menos de 10 ATR
        assert res.signals == ()


class TestPresentacion:
    def test_propuesta_en_la_vela_de_cruce(self):
        df = sine()
        full = STRAT.analyze(df, ISOLATED, CTX)
        last = full.signals[-1]
        sub = df.iloc[: bar_pos(df, last.bar_time) + 1]
        res = STRAT.analyze(sub, ISOLATED, CTX)
        assert res.proposal is not None and res.proposal.signal == last

    def test_checklist_dice_que_falta_y_panel_completo(self):
        df = sine()
        res = STRAT.analyze(df.iloc[:172], ISOLATED, CTX)  # a mitad de subida: sin cruce
        labels = [c.label for c in res.checklist]
        assert 3 <= len(labels) <= 6
        assert any(lbl.startswith("%K cruza") for lbl in labels)
        groups = {p.group for p in res.panel}
        assert {"Rango", "Oscilador", "Régimen", "Plan", "Volatilidad"} <= groups
        assert 6 <= len(res.panel) <= 12

    def test_overlays_panes_y_payload(self):
        payload = run("stoch_range_fade", sine(), ISOLATED, CTX)
        json.dumps(payload, allow_nan=False)
        ov = {o["id"]: o for o in payload["overlays"]}
        assert {"range", "range_mid", "crosses", "signals", "stoch_k", "stoch_d", "width_atr",
                "adx"} <= set(ov)
        assert ov["range"]["type"] == "band" and ov["stoch_k"]["pane"] == "stoch"
        # fuera del rango detectado la banda no se dibuja (huecos) y dentro sí
        up = ov["range"]["upper"]
        assert up[0] is None and any(v is not None for v in up)
        panes = {p["id"]: p for p in payload["panes"]}
        assert set(panes) == {"stoch", "width", "regime"}
        assert [r["value"] for r in panes["stoch"]["ref_lines"]] == [80.0, 20.0]
        assert payload["signals"][0]["outcome"]["status"] in ("closed", "open")

    def test_parametros_invalidos(self):
        with pytest.raises(ValueError):
            STRAT.resolve({"min_range_atr": 6.0, "max_range_atr": 4.0})
        with pytest.raises(ValueError):
            STRAT.resolve({"min_stop_atr": 3.0, "max_stop_atr": 1.0})
        with pytest.raises(ValueError):
            STRAT.resolve({"oscillator": "macd"})
