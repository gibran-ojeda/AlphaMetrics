"""vwap_trend_pullback: sesión alcista construida a mano con un retroceso al VWAP y reanudación."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from strategies import StrategyContext, get_strategy, run
from strategies.plan import round_price

T0 = pd.Timestamp("2026-11-03 00:00", tz="UTC")  # ancla del día UTC
CTX = StrategyContext(symbol="ETHUSDT", tf="5m", tick_size=0.01)
STRAT = get_strategy("vwap_trend_pullback")
RAMP = 100  # velas de subida sostenida
TRIG = RAMP + 4  # vela de reanudación (tras 3 de retroceso)
# El stop estructural de la rampa sintética queda a ~4 ATR: se ensancha el máximo.
WIDE = {"max_stop_atr": 6.0}


def _session_vwap(rows: list[tuple[float, float, float, float]]) -> float:
    tp = np.array([(h + lo + c) / 3 for _, h, lo, c in rows])
    return float(tp.mean())  # volumen constante


def uptrend(n_after: int = 0, *, dip: bool = True, step: float = 0.0) -> pd.DataFrame:
    """100 velas al alza, retroceso de 3 velas que toca el VWAP y vela alcista de reanudación."""
    rows: list[tuple[float, float, float, float]] = []
    prev = 100.0
    for i in range(RAMP):
        c = round(100.0 + 0.1 * (i + 1), 2)
        rows.append((prev, round(max(prev, c) + 0.1, 2), round(min(prev, c) - 0.1, 2), c))
        prev = c
    if dip:
        for c in (109.0, 108.0, 107.0):  # tres velas bajistas, aún sobre el VWAP
            rows.append((prev, round(prev + 0.05, 2), round(c - 0.05, 2), c))
            prev = c
        # vela que toca el VWAP con la mecha y cierra por encima
        v = _session_vwap(rows)
        rows.append((prev, round(prev + 0.05, 2), round(v - 0.03, 2), 106.0))
        prev = 106.0
        rows.append((prev, 107.3, 105.95, 107.2))  # reanudación alcista
        prev = 107.2
    else:
        for i in range(5):
            c = round(prev + 0.1, 2)
            rows.append((prev, round(c + 0.1, 2), round(prev - 0.1, 2), c))
            prev = c
    for _ in range(n_after):
        c = round(prev + step, 2)
        rows.append((prev, round(max(prev, c) + 0.1, 2), round(min(prev, c) - 0.1, 2), c))
        prev = c
    o, h, lo, c = (np.round(np.array(x), 2) for x in zip(*rows, strict=True))
    idx = pd.date_range(T0, periods=len(rows), freq="5min")
    return pd.DataFrame({"open": o, "high": h, "low": lo, "close": c, "volume": 10.0}, index=idx)


def mirror(df: pd.DataFrame, axis: float = 220.0) -> pd.DataFrame:
    return pd.DataFrame({"open": axis - df["open"], "high": axis - df["low"],
                         "low": axis - df["high"], "close": axis - df["close"],
                         "volume": df["volume"]}, index=df.index)


class TestSenal:
    def test_largo_en_la_reanudacion(self):
        df = uptrend()
        res = STRAT.analyze(df, WIDE, CTX)
        assert res.status == "ok"
        assert [(s.side, s.bar_time) for s in res.signals] == [
            ("long", int(df.index[TRIG].timestamp()))]
        s = res.signals[0]
        assert s.entry == pytest.approx(107.2) and s.entry_type == "market"
        assert s.stop < _session_vwap_at(df, TRIG)  # stop al otro lado del VWAP
        # objetivo: el máximo previo de sesión (110,1), redondeado hacia la entrada
        assert s.targets == (round_price(110.1, 0.01, "down"),)
        assert {"vwap", "pullback", "trend"} <= set(s.tags)
        assert s.max_hold_bars == 36

    def test_corto_espejo(self):
        df = mirror(uptrend())
        res = STRAT.analyze(df, WIDE, CTX)
        assert [(s.side, s.bar_time) for s in res.signals] == [
            ("short", int(df.index[TRIG].timestamp()))]
        s = res.signals[0]
        assert s.entry == pytest.approx(220.0 - 107.2)
        assert s.stop > s.entry > s.targets[0]
        assert s.targets[0] == pytest.approx(round_price(220.0 - 110.1, 0.01, "up"))

    def test_objetivo_rr_fijo(self):
        s = STRAT.analyze(uptrend(), {**WIDE, "target_mode": "rr", "rr": 1.5}, CTX).signals[0]
        assert s.economics.rr == pytest.approx(1.5, abs=0.02)

    def test_stop_demasiado_lejano_se_descarta(self):
        # con el máximo de 3 ATR por defecto, el stop estructural (≈ 4 ATR) no es válido
        assert STRAT.analyze(uptrend(), None, CTX).signals == ()

    def test_sin_retroceso_no_hay_senal(self):
        assert STRAT.analyze(uptrend(dip=False), WIDE, CTX).signals == ()

    def test_sin_repeticion_en_la_ventana_de_pullback(self):
        res = STRAT.analyze(uptrend(n_after=6), WIDE, CTX)
        assert len([s for s in res.signals if s.side == "long"]) == 1


class TestFiltros:
    def test_sesion_inmadura(self):
        res = STRAT.analyze(uptrend(), {**WIDE, "warmup_minutes": 600}, CTX)
        assert res.signals == ()
        checks = {c.label: c.met for c in res.checklist}
        assert any(lbl.startswith("Sesión") and met is False for lbl, met in checks.items())

    def test_sin_extension_previa_exigida_o_no(self):
        assert len(STRAT.analyze(uptrend(), {**WIDE, "ext_sigma": 4.0}, CTX).signals) == 0
        assert len(STRAT.analyze(uptrend(), {**WIDE, "ext_sigma": 0.0}, CTX).signals) == 1

    def test_pendiente_exigida_bloquea(self):
        res = STRAT.analyze(uptrend(), {**WIDE, "slope_min_atr": 0.5}, CTX)
        assert res.signals == ()

    def test_profundidad_banda_es_mas_permisiva(self):
        deep = STRAT.analyze(uptrend(), {**WIDE, "depth": "vwap"}, CTX).signals
        shallow = STRAT.analyze(uptrend(), {**WIDE, "depth": "band"}, CTX).signals
        assert len(shallow) >= len(deep)

    def test_sin_volumen_avisa_y_no_opera(self):
        df = uptrend().assign(volume=0.0)
        res = STRAT.analyze(df, WIDE, CTX)
        assert res.status == "ok" and res.signals == ()
        assert any("volumen" in n for n in res.notes)

    def test_parametros_incoherentes(self):
        with pytest.raises(ValueError):
            STRAT.resolve({"min_stop_atr": 3.0, "max_stop_atr": 1.0})


class TestPresentacion:
    def test_propuesta_en_la_vela_de_reanudacion(self):
        res = STRAT.analyze(uptrend(), WIDE, CTX)
        assert res.proposal is not None and res.proposal.signal == res.signals[0]

    def test_overlays_panel_y_payload(self):
        payload = run("vwap_trend_pullback", uptrend(n_after=30, step=0.2), WIDE, CTX)
        json.dumps(payload, allow_nan=False)
        ov = {o["id"]: o for o in payload["overlays"]}
        assert {"vwap", "band_1", "band_2", "session_high", "session_low", "touches",
                "signals", "vwap_slope", "adx"} <= set(ov)
        assert ov["vwap"]["role"] == "primary" and ov["vwap_slope"]["pane"] == "slope"
        assert {p["id"] for p in payload["panes"]} == {"slope", "regime"}
        assert {"VWAP", "Tendencia", "Pullback", "Sesión"} <= {p["group"] for p in
                                                               payload["panel"]}
        assert 3 <= len(payload["checklist"]) <= 6
        assert payload["signals"][0]["outcome"]["status"] == "closed"

    def test_checklist_dice_que_falta(self):
        res = STRAT.analyze(uptrend(dip=False), WIDE, CTX)
        met = {c.label: c.met for c in res.checklist}
        assert met["Retroceso hasta el VWAP en las últimas 3 velas"] is False
        assert any(c.met for c in res.checklist)


def _session_vwap_at(df: pd.DataFrame, pos: int) -> float:
    tp = ((df["high"] + df["low"] + df["close"]) / 3).to_numpy()[: pos + 1]
    return float(tp.mean())
