"""volume_climax_reversal: escenario a mano con un clímax comprador (y su espejo)."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from strategies import StrategyContext, get_strategy, kit, run
from strategies.base import prepare_frame

T0 = pd.Timestamp("2026-11-03 00:00", tz="UTC")
CTX = StrategyContext(symbol="ETHUSDT", tf="5m", tick_size=0.01)
STRAT = get_strategy("volume_climax_reversal")
# Aísla la regla: stop estructural tal cual y sin filtro de R:R mínimo.
BASE = {"min_rr": 0.0, "min_stop_atr": 0.0, "max_stop_atr": 10.0}
CLX, CONF = 70, 71  # vela del clímax y vela de confirmación


def _frame(
    *, mirror: bool = False, vol_climax: float = 60.0, climax_close: float = 103.1,
    climax_high: float = 104.2, conf_close: float = 102.6, taker_climax: float | None = None,
    n_after: int = 8, volume: float = 10.0,
) -> pd.DataFrame:
    """Rango plano (0-59), subida de 3 puntos (60-69), clímax (70), confirmación (71), caída."""
    closes = [100.0 + 0.05 * (-1) ** i for i in range(60)]
    closes += [round(100.0 + 0.3 * k, 2) for k in range(1, 11)]
    closes += [climax_close, conf_close]
    closes += [round(conf_close - 0.1 * k, 2) for k in range(1, n_after + 1)]
    c = np.array(closes, dtype=np.float64)
    o = np.concatenate(([c[0]], c[:-1]))
    h, lo = np.maximum(o, c) + 0.05, np.minimum(o, c) - 0.05
    o[CLX], h[CLX], lo[CLX] = 103.0, climax_high, min(102.9, climax_close - 0.05)
    o[CONF], h[CONF], lo[CONF] = 103.05, 103.1, 102.5
    vol = np.full(len(c), volume)
    vol[CLX] = vol_climax
    vol[CONF] = 20.0
    taker = vol / 2
    if taker_climax is not None:
        taker[CLX] = taker_climax
    if mirror:
        o, c, h, lo = 200 - o, 200 - c, 200 - lo, 200 - h
        taker = vol - taker
    idx = pd.date_range(T0, periods=len(c), freq="5min")
    return pd.DataFrame({"open": np.round(o, 2), "high": np.round(h, 2),
                         "low": np.round(lo, 2), "close": np.round(c, 2), "volume": vol,
                         "taker_buy_volume": taker}, index=idx)


def bar_time(pos: int) -> int:
    return int((T0 + pd.Timedelta(minutes=5 * pos)).timestamp())


def _ema(df: pd.DataFrame, pos: int) -> float:
    return kit.at(kit.safe_ema(prepare_frame(df)["close"], 20), pos)


class TestClimaxComprador:
    def test_corto_en_la_vela_de_confirmacion(self):
        df = _frame()
        res = STRAT.analyze(df, BASE, CTX)
        assert res.status == "ok"
        assert [(s.side, s.bar_time) for s in res.signals] == [("short", bar_time(CONF))]
        s = res.signals[0]
        assert s.entry == pytest.approx(float(df["close"].iat[CONF])) and s.entry_type == "market"
        assert s.stop > float(df["high"].iat[CLX])  # stop sobre el máximo del clímax
        assert s.targets[0] == pytest.approx(_ema(df, CONF), abs=0.011)  # T1 = EMA
        assert {"volume", "climax", "exhaustion"} <= set(s.tags)

    def test_largo_espejo(self):
        df = _frame(mirror=True)
        res = STRAT.analyze(df, BASE, CTX)
        assert [(s.side, s.bar_time) for s in res.signals] == [("long", bar_time(CONF))]
        s = res.signals[0]
        assert s.stop < float(df["low"].iat[CLX]) and s.targets[0] > s.entry

    def test_sin_confirmacion_entra_al_cierre_del_climax(self):
        df = _frame()
        sigs = STRAT.analyze(df, {**BASE, "confirm_next": False}, CTX).signals
        assert [(s.side, s.bar_time) for s in sigs] == [("short", bar_time(CLX))]

    def test_vela_siguiente_alcista_no_confirma(self):
        df = _frame(conf_close=103.4)
        assert STRAT.analyze(df, BASE, CTX).signals == ()
        # sin pedir confirmación el clímax sí dispara
        assert len(STRAT.analyze(df, {**BASE, "confirm_next": False}, CTX).signals) == 1

    def test_stop_incluye_el_maximo_de_la_vela_de_confirmacion(self):
        df = _frame().copy()
        df.loc[df.index[CONF], "high"] = 104.6  # la confirmación supera el máximo del clímax
        s = STRAT.analyze(df, BASE, CTX).signals[0]
        assert s.stop > 104.6


class TestFiltros:
    def test_volumen_insuficiente(self):
        assert STRAT.analyze(_frame(vol_climax=20.0), BASE, CTX).signals == ()  # RVOL 2,0
        sigs = STRAT.analyze(_frame(vol_climax=20.0), {**BASE, "rvol_min": 1.95}, CTX).signals
        assert [s.bar_time for s in sigs] == [bar_time(CONF)]

    def test_cierre_en_el_extremo_no_es_agotamiento(self):
        df = _frame(climax_close=104.15)
        assert STRAT.analyze(df, BASE, CTX).signals == ()

    def test_delta_contrario_sustituye_a_la_mecha(self):
        # cierra en el máximo, pero con agresión vendedora (taker 15 de 60): vale con use_delta
        df = _frame(climax_close=104.15, taker_climax=15.0)
        assert STRAT.analyze(df, {**BASE, "use_delta": False}, CTX).signals == ()
        sigs = STRAT.analyze(df, {**BASE, "use_delta": True}, CTX).signals
        assert [s.bar_time for s in sigs] == [bar_time(CONF)]

    def test_extension_insuficiente(self):
        assert STRAT.analyze(_frame(), {**BASE, "ema_period": 5, "ext_atr": 8.0}, CTX).signals == ()

    def test_rango_insuficiente(self):
        assert STRAT.analyze(_frame(), {**BASE, "range_atr_min": 5.0}, CTX).signals == ()

    def test_rr_minimo_y_stop_maximo_descartan(self):
        df = _frame()
        assert STRAT.analyze(df, {**BASE, "min_rr": 3.0}, CTX).signals == ()
        assert STRAT.analyze(df, {**BASE, "max_stop_atr": 1.0}, CTX).signals == ()

    def test_modo_vwap_apunta_al_vwap(self):
        df = _frame()
        res = STRAT.analyze(df, {**BASE, "ext_mode": "vwap_sigma", "ext_sigma": 1.0}, CTX)
        assert [s.bar_time for s in res.signals] == [bar_time(CONF)]
        s = res.signals[0]
        tp = ((df["high"] + df["low"] + df["close"]) / 3).to_numpy()
        vwap = float((tp * df["volume"].to_numpy())[: CONF + 1].sum()
                     / df["volume"].to_numpy()[: CONF + 1].sum())
        assert s.targets[0] == pytest.approx(vwap, abs=0.011)


class TestSinDatos:
    def test_sin_volumen_avisa_y_no_senala(self):
        df = _frame().assign(volume=0.0, taker_buy_volume=0.0)
        res = STRAT.analyze(df, BASE, CTX)
        assert res.signals == () and any("volumen" in n.lower() for n in res.notes)

    def test_sin_taker_avisa_y_sigue_con_la_mecha(self):
        df = _frame().drop(columns="taker_buy_volume")
        res = STRAT.analyze(df, BASE, CTX)
        assert len(res.signals) == 1 and any("taker" in n for n in res.notes)


class TestPresentacion:
    def test_overlays_panes_panel_y_checklist(self):
        payload = run("volume_climax_reversal", _frame(n_after=20), BASE, CTX)
        json.dumps(payload, allow_nan=False)
        ov = {o["id"]: o for o in payload["overlays"]}
        assert {"ext_band", "mean", "climax", "signals", "rvol", "delta_ratio"} <= set(ov)
        assert ov["rvol"]["pane"] == "rvol" and ov["delta_ratio"]["pane"] == "delta"
        assert {p["id"] for p in payload["panes"]} == {"rvol", "delta"}
        times = [m["t"] for m in ov["climax"]["items"]]
        assert bar_time(CLX) in times
        assert ov["rvol"]["values"][CLX] > 2.5
        assert 6 <= len(payload["panel"]) <= 12 and 3 <= len(payload["checklist"]) <= 6
        assert payload["signals"][0]["outcome"]["status"] in ("closed", "open", "no_fill",
                                                               "skipped")

    def test_checklist_con_climax_confirmado(self):
        res = STRAT.analyze(_frame(n_after=0), BASE, CTX)  # termina en la vela de confirmación
        assert len(res.checklist) == 5 and all(c.met for c in res.checklist)
        assert res.proposal is not None and res.proposal.signal.bar_time == bar_time(CONF)

    def test_checklist_esperando_confirmacion(self):
        res = STRAT.analyze(_frame().iloc[: CLX + 1], BASE, CTX)  # termina en el clímax
        met = [c.met for c in res.checklist]
        assert met[:-1] == [True] * 4 and met[-1] is False
        assert res.signals == ()

    def test_modo_vwap_cambia_etiquetas(self):
        payload = run("volume_climax_reversal", _frame(),
                      {**BASE, "ext_mode": "vwap_sigma"}, CTX)
        ov = {o["id"]: o for o in payload["overlays"]}
        assert "VWAP" in ov["mean"]["label"]

    def test_parametros_invalidos(self):
        with pytest.raises(ValueError):
            STRAT.resolve({"min_stop_atr": 3.0, "max_stop_atr": 1.0})
