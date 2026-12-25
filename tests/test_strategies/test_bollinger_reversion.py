"""bollinger_reversion: rango oscilante construido a mano con una excursión y un rechazo."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from strategies import StrategyContext, get_strategy, kit, run
from strategies.base import prepare_frame
from strategies.plan import round_price
from volatility import bollinger_bands

T0 = pd.Timestamp("2026-11-03 00:00", tz="UTC")
CTX = StrategyContext(symbol="ETHUSDT", tf="5m", tick_size=0.01)
STRAT = get_strategy("bollinger_reversion")
# Aísla la regla: stop estructural tal cual y sin mínimo de R:R (la media queda cerca).
ISOLATED = {"min_stop_atr": 0.0, "max_stop_atr": 10.0, "min_rr": 0.0}
EXC, REC = 80, 81  # vela de excursión y vela de rechazo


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


def lateral(n_after: int = 0, outside: tuple[float, ...] = (99.0,)) -> pd.DataFrame:
    """80 velas oscilando ±0,2 en torno a 100, cierres fuera de la banda y rechazo a 99,6."""
    closes = [round(100.0 + 0.2 * np.sin(2 * np.pi * i / 8), 2) for i in range(EXC)]
    closes += list(outside) + [99.6]
    closes += [99.6] * n_after
    return frame_from(closes)


def mirror(df: pd.DataFrame, axis: float = 200.0) -> pd.DataFrame:
    return pd.DataFrame({"open": axis - df["open"], "high": axis - df["low"],
                         "low": axis - df["high"], "close": axis - df["close"],
                         "volume": df["volume"]}, index=df.index)


class TestSenal:
    def test_escenario_construido_es_el_que_se_pretende(self):
        df = lateral()
        bb = bollinger_bands(df["close"], 20, 2.0)
        assert bb.pct_b.iat[EXC] < 0                      # cierra fuera de la banda inferior
        assert 0 < bb.pct_b.iat[REC] < 0.5                # y vuelve dentro, bajo la media

    def test_largo_tras_rechazo(self):
        df = lateral()
        res = STRAT.analyze(df, ISOLATED, CTX)
        assert res.status == "ok"
        assert [(s.side, s.bar_time) for s in res.signals] == [
            ("long", int(df.index[REC].timestamp()))]
        s = res.signals[0]
        frame = prepare_frame(df)
        atr = kit.at(kit.safe_atr(frame, 14), REC)
        bb = bollinger_bands(frame["close"], 20, 2.0)
        assert s.entry == pytest.approx(99.6) and s.entry_type == "market"
        low3 = float(frame["low"].iloc[REC - 2 : REC + 1].min())
        assert s.stop == pytest.approx(round_price(low3 - 0.25 * atr, 0.01, "down"))
        assert s.targets[0] == pytest.approx(round_price(float(bb.middle.iat[REC]), 0.01, "down"))
        assert len(s.targets) == 2
        assert s.targets[1] == pytest.approx(round_price(float(bb.upper.iat[REC]), 0.01, "down"))
        assert "bollinger" in s.tags and s.max_hold_bars == 24

    def test_corto_espejo(self):
        df = mirror(lateral())
        res = STRAT.analyze(df, ISOLATED, CTX)
        assert [(s.side, s.bar_time) for s in res.signals] == [
            ("short", int(df.index[REC].timestamp()))]
        s = res.signals[0]
        assert s.stop > s.entry > s.targets[0] > s.targets[1]

    def test_sin_t2(self):
        s = STRAT.analyze(lateral(), {**ISOLATED, "t2_band": False}, CTX).signals[0]
        assert len(s.targets) == 1

    def test_min_rr_descarta_media_cercana(self):
        res = STRAT.analyze(lateral(), {"min_stop_atr": 0.0, "max_stop_atr": 10.0,
                                        "min_rr": 1.5}, CTX)
        assert res.signals == ()

    def test_sin_excursion_no_hay_senal(self):
        df = lateral(outside=(99.9,))  # cierra dentro de la banda: no hubo excursión
        assert STRAT.analyze(df, ISOLATED, CTX).signals == ()


class TestFiltros:
    def test_caminata_por_la_banda_se_descarta(self):
        # con walk_max=1 una sola vela fuera ya cuenta como "caminata"
        assert STRAT.analyze(lateral(), {**ISOLATED, "walk_max": 1}, CTX).signals == ()
        assert len(STRAT.analyze(lateral(), {**ISOLATED, "walk_max": 3}, CTX).signals) == 1

    def test_adx_alto_bloquea_y_el_checklist_lo_dice(self):
        res = STRAT.analyze(lateral(), {**ISOLATED, "adx_max": 1.0}, CTX)
        assert res.signals == ()
        regime = next(c for c in res.checklist if c.label == "Régimen de rango")
        assert regime.met is False and "ADX" in regime.detail

    def test_choppiness_bajo_bloquea(self):
        res = STRAT.analyze(lateral(), {**ISOLATED, "chop_min": 99.0}, CTX)
        assert res.signals == ()

    def test_expansion_de_banda_bloquea(self):
        # el ancho crece en la excursión y en el rechazo: 2 velas seguidas
        res = STRAT.analyze(lateral(), {**ISOLATED, "bw_expand_bars": 2}, CTX)
        assert res.signals == ()
        item = next(c for c in res.checklist if "expansión" in c.label)
        assert item.met is False and "2 velas" in item.detail
        assert len(STRAT.analyze(lateral(), {**ISOLATED, "bw_expand_bars": 3}, CTX).signals) == 1

    def test_confirmacion_rsi(self):
        strict = STRAT.analyze(lateral(), {**ISOLATED, "confirm": "rsi", "rsi_level": 10.0}, CTX)
        assert strict.signals == ()
        loose = STRAT.analyze(lateral(), {**ISOLATED, "confirm": "rsi", "rsi_level": 50.0}, CTX)
        assert len(loose.signals) == 1
        assert any(c.label.startswith("RSI(14)") for c in loose.checklist)

    def test_confirmacion_stochrsi_crea_su_panel(self):
        res = STRAT.analyze(lateral(), {**ISOLATED, "confirm": "stochrsi"}, CTX)
        assert res.status == "ok"
        assert {p.id for p in res.panes} == {"pctb", "regime", "confirm"}
        assert any(o.id == "confirm_osc" for o in res.overlays)

    def test_sin_filtros_avisa(self):
        res = STRAT.analyze(lateral(), {"adx_max": 0.0, "chop_min": 0.0, "bw_expand_bars": 0},
                            CTX)
        assert any("Sin filtros de régimen" in n for n in res.notes)


class TestPresentacion:
    def test_propuesta_en_la_vela_de_rechazo(self):
        res = STRAT.analyze(lateral(), ISOLATED, CTX)
        assert res.proposal is not None and res.proposal.signal == res.signals[0]
        assert res.proposal.last_price == pytest.approx(99.6)

    def test_propuesta_caduca(self):
        res = STRAT.analyze(lateral(n_after=3), ISOLATED, CTX)
        assert len(res.signals) == 1 and res.proposal is None

    def test_zonas_de_bloqueo_en_tendencia(self):
        ramp = frame_from([round(100.0 + 0.3 * i, 2) for i in range(150)])
        payload = run("bollinger_reversion", ramp, None, CTX)
        zones = next(o for o in payload["overlays"] if o["id"] == "regime_block")
        assert zones["type"] == "zones" and zones["items"]
        assert zones["items"][-1]["t1"] is None  # sigue bloqueando en la última vela
        assert 3 <= len(payload["checklist"]) <= 6

    def test_overlays_panel_y_payload(self):
        payload = run("bollinger_reversion", lateral(n_after=30), ISOLATED, CTX)
        json.dumps(payload, allow_nan=False)
        ov = {o["id"]: o for o in payload["overlays"]}
        assert {"bb", "bb_mid", "regime_block", "excursions", "signals", "pctb", "adx",
                "chop"} <= set(ov)
        assert ov["bb"]["type"] == "band" and ov["pctb"]["pane"] == "pctb"
        assert {p["id"] for p in payload["panes"]} == {"pctb", "regime"}
        groups = {p["group"] for p in payload["panel"]}
        assert {"Bandas", "Régimen", "Volatilidad"} <= groups
        assert 6 <= len(payload["panel"]) <= 12
        assert payload["signals"][0]["outcome"]["status"] == "closed"

    def test_parametros_invalidos(self):
        with pytest.raises(ValueError):
            STRAT.resolve({"min_stop_atr": 3.0, "max_stop_atr": 1.0})
        with pytest.raises(ValueError):
            STRAT.resolve({"confirm": "macd"})


class TestAuxiliares:
    def test_run_length(self):
        mask = np.array([False, True, True, False, True, True, True])
        assert kit.run_length(mask).tolist() == [0, 1, 2, 0, 1, 2, 3]

    def test_runs_une_huecos_y_descarta_cortos(self):
        mask = np.zeros(30, dtype=bool)
        mask[2:6] = True      # tramo de 4
        mask[8:11] = True     # a 2 velas del anterior: se une
        mask[20:22] = True    # demasiado corto
        assert kit.true_runs(mask, min_len=3, merge_gap=2) == [(2, 10)]
