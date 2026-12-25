"""cvd_divergence: sesión construida a mano con una divergencia alcista (y su espejo bajista)."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from strategies import StrategyContext, get_strategy, run

T0 = pd.Timestamp("2026-11-03 00:00", tz="UTC")  # ancla del día UTC
CTX = StrategyContext(symbol="ETHUSDT", tf="5m", tick_size=0.01)
STRAT = get_strategy("cvd_divergence")
# Aísla la regla: sin filtro de nivel y stop estructural tal cual (R:R fijo, para fijar T1).
BASE = {"level_filter": "none", "min_stop_atr": 0.0, "max_stop_atr": 10.0, "target_mode": "rr"}
P0, P1, CONF = 60, 75, 78  # pivotes de precio y vela de confirmación (pivot_right = 3)
VOL = 10.0


def build(
    *, early_dip: bool = False, dip_at_conf: bool = False, second_ratio: float = 0.4,
    mirror: bool = False, start: pd.Timestamp = T0, with_taker: bool = True, n_after: int = 12,
) -> pd.DataFrame:
    """Mínimo más bajo en el pivote 2 (98,75 < 99,0) con CVD más alto que en el pivote 1."""
    closes = [100.0 + 0.05 * (-1) ** i for i in range(56)]
    closes += [99.8, 99.6, 99.4, 99.2, 99.0]  # 56-60: caída fuerte (vendedores agresivos)
    closes += [round(99.0 + 0.1 * k, 2) for k in range(1, 11)]  # 61-70: rebote comprador
    closes += [99.8, 99.5, 99.2, 99.0, 98.8]  # 71-75: segundo mínimo, venta más suave
    after = ([98.9, 99.1, 98.95, 99.3, 99.5, 99.7] if dip_at_conf
             else [98.9, 99.1, 99.3, 99.5, 99.7, 99.9])
    closes += after + [99.9] * (n_after - 6 if n_after > 6 else 0)
    n = len(closes)
    if early_dip:  # mínimo de sesión muy anterior: 97,0, lejos del segundo pivote
        closes[5] = 97.0
    ratio = np.full(n, 0.5)
    ratio[56:61], ratio[61:71], ratio[71:76] = 0.1, 0.7, second_ratio
    o = np.array([closes[0]] + closes[:-1])
    c = np.array(closes)
    h = np.maximum(o, c) + 0.05
    lo = np.minimum(o, c) - 0.05
    if mirror:
        o, c, h, lo = 200 - o, 200 - c, 200 - lo, 200 - h
        ratio = 1.0 - ratio
    idx = pd.date_range(start, periods=n, freq="5min")
    df = pd.DataFrame({"open": np.round(o, 2), "high": np.round(h, 2), "low": np.round(lo, 2),
                       "close": np.round(c, 2), "volume": VOL}, index=idx)
    if with_taker:
        df["taker_buy_volume"] = VOL * ratio
    return df


def bar_time(pos: int, start: pd.Timestamp = T0) -> int:
    return int((start + pd.Timedelta(minutes=5 * pos)).timestamp())


class TestDivergenciaAlcista:
    def test_largo_en_la_vela_de_confirmacion(self):
        df = build()
        res = STRAT.analyze(df, BASE, CTX)
        assert res.status == "ok"
        assert [(s.side, s.bar_time) for s in res.signals] == [("long", bar_time(CONF))]
        s = res.signals[0]
        assert s.entry == pytest.approx(float(df["close"].iat[CONF])) and s.entry_type == "market"
        assert s.stop < float(df["low"].iat[P1])  # por debajo del pivote de precio
        risk = s.entry - s.stop
        assert s.targets[0] == pytest.approx(s.entry + 2.0 * risk, abs=0.011)
        assert "cvd" in s.tags and "regular" in s.tags

    def test_stop_con_margen_atr(self):
        df = build()
        s = STRAT.analyze(df, {**BASE, "stop_pad_atr": 0.0}, CTX).signals[0]
        wide = STRAT.analyze(df, {**BASE, "stop_pad_atr": 1.0}, CTX).signals[0]
        assert s.stop == pytest.approx(float(df["low"].iat[P1]), abs=0.011)
        assert wide.stop < s.stop

    def test_objetivo_vwap(self):
        df = build(n_after=12).copy()
        df.loc[df.index[:56], ["open", "high", "low", "close"]] += 1.5  # VWAP lejos del precio
        s = STRAT.analyze(df, {**BASE, "target_mode": "vwap"}, CTX).signals[0]
        tp = ((df["high"] + df["low"] + df["close"]) / 3).to_numpy()[: CONF + 1]
        vwap = float((tp * VOL).sum() / (VOL * (CONF + 1)))
        assert s.targets[0] == pytest.approx(vwap, abs=0.011)

    def test_objetivo_vwap_cercano_cae_a_rr_fijo(self):
        # el VWAP queda a menos de 1R: se usa el R:R fijo en su lugar
        df = build(n_after=12)
        s = STRAT.analyze(df, {**BASE, "target_mode": "vwap"}, CTX).signals[0]
        assert (s.targets[0] - s.entry) / (s.entry - s.stop) == pytest.approx(2.0, abs=0.02)

    def test_sin_divergencia_si_el_cvd_tambien_cae(self):
        # segunda caída con venta más fuerte: el CVD hace mínimo más bajo → sin divergencia
        df = build(second_ratio=0.0)
        assert STRAT.analyze(df, BASE, CTX).signals == ()

    def test_umbral_de_diferencia_de_cvd(self):
        df = build()
        assert STRAT.analyze(df, {**BASE, "min_div_vol": 10.0}, CTX).signals == ()

    def test_gatillo_espera_la_vela_a_favor(self):
        df = build(dip_at_conf=True)  # la vela de confirmación es bajista
        assert STRAT.analyze(df, {**BASE, "trigger_bars": 0}, CTX).signals == ()
        sigs = STRAT.analyze(df, {**BASE, "trigger_bars": 3}, CTX).signals
        assert [s.bar_time for s in sigs] == [bar_time(CONF + 1)]

    def test_pivote_perdido_anula(self):
        # tras la confirmación el precio vuelve a perder el pivote antes de la vela a favor
        df = build(dip_at_conf=True).copy()
        df.loc[df.index[CONF + 1], ["low", "close"]] = [98.6, 98.7]
        assert STRAT.analyze(df, {**BASE, "trigger_bars": 3}, CTX).signals == ()


class TestEspejoBajista:
    def test_corto_en_la_confirmacion(self):
        df = build(mirror=True)
        res = STRAT.analyze(df, BASE, CTX)
        assert [(s.side, s.bar_time) for s in res.signals] == [("short", bar_time(CONF))]
        s = res.signals[0]
        assert s.stop > float(df["high"].iat[P1]) and s.targets[0] < s.entry


class TestFiltroDeNivel:
    def test_extremo_de_sesion_permite_y_bloquea(self):
        params = {**BASE, "level_filter": "session_extreme"}
        assert len(STRAT.analyze(build(), params, CTX).signals) == 1
        # con un mínimo de sesión mucho más bajo (97,0) el segundo pivote ya no es un extremo
        assert STRAT.analyze(build(early_dip=True), params, CTX).signals == ()

    def test_sin_filtro_no_depende_del_nivel(self):
        assert len(STRAT.analyze(build(early_dip=True), BASE, CTX).signals) == 1


class TestSesiones:
    # La medianoche UTC cae en la vela 68, entre los dos pivotes: el CVD se reinicia y no es comparable.
    START = T0 - pd.Timedelta(minutes=5 * 68)

    def test_pivotes_de_distinta_sesion_no_divergen(self):
        df = build(start=self.START)
        assert STRAT.analyze(df, BASE, CTX).signals == ()

    def test_ancla_semanal_si_compara(self):
        # el lunes 00:00 UTC queda antes del primer dato: una sola sesión semanal
        df = build(start=pd.Timestamp("2026-11-02 18:20", tz="UTC"))
        res = STRAT.analyze(df, {**BASE, "anchor": "week"}, CTX)
        assert [s.side for s in res.signals] == ["long"]


class TestDegradacion:
    def test_sin_taker_avisa_y_no_senala(self):
        df = build(with_taker=False)
        res = STRAT.analyze(df, BASE, CTX)
        assert res.status == "ok" and res.signals == ()
        assert any("taker_buy_volume" in n for n in res.notes)
        assert res.panel and res.checklist
        payload = run("cvd_divergence", df, BASE, CTX)
        json.dumps(payload, allow_nan=False)
        assert {"cvd", "delta"} <= {p["id"] for p in payload["panes"]}

    def test_volumen_cero_no_senala(self):
        df = build().assign(volume=0.0, taker_buy_volume=0.0)
        res = STRAT.analyze(df, BASE, CTX)
        assert res.signals == () and any("Sin taker_buy_volume" in n for n in res.notes)


class TestPresentacion:
    def test_overlays_panes_y_panel(self):
        payload = run("cvd_divergence", build(), BASE, CTX)
        json.dumps(payload, allow_nan=False)
        ov = {o["id"]: o for o in payload["overlays"]}
        assert {"vwap", "vwap_band", "sess_high", "sess_low", "div_bull", "div_bear", "cvd",
                "div_bull_cvd", "div_bear_cvd", "delta", "signals"} <= set(ov)
        assert "div_bull_hidden" not in ov  # ocultas desactivadas por defecto
        assert ov["delta"]["type"] == "histogram" and ov["delta"]["pane"] == "delta"
        assert ov["cvd"]["pane"] == "cvd" and ov["div_bull_cvd"]["pane"] == "cvd"
        # la línea de divergencia une los dos pivotes y es nula fuera de ellos
        line = ov["div_bull"]["values"]
        assert all(v is None for v in line[:P0]) and all(v is None for v in line[P1 + 1:])
        assert all(v is not None for v in line[P0: P1 + 1])
        assert line[P0] > line[P1]  # precio: mínimo más bajo en el segundo pivote
        cv = ov["div_bull_cvd"]["values"]
        assert cv[P1] > cv[P0]  # CVD: mínimo más alto
        assert 6 <= len(payload["panel"]) <= 12 and 3 <= len(payload["checklist"]) <= 6
        assert payload["signals"][0]["outcome"]["status"] in ("closed", "open", "no_fill",
                                                               "skipped")

    def test_ocultas_activas_anaden_overlays(self):
        payload = run("cvd_divergence", build(), {**BASE, "hidden": True}, CTX)
        ids = {o["id"] for o in payload["overlays"]}
        assert {"div_bull_hidden", "div_bear_hidden", "div_bull_hidden_cvd"} <= ids

    def test_checklist_marca_la_divergencia_reciente(self):
        df = build(n_after=6)  # la última vela cerrada es la de confirmación o posterior
        res = STRAT.analyze(df, BASE, CTX)
        met = {c.label: c.met for c in res.checklist}
        assert any(lbl.startswith("Divergencia confirmada") and ok for lbl, ok in met.items())

    def test_propuesta_vigente_en_la_confirmacion(self):
        df = build(n_after=6).iloc[: CONF + 1]
        res = STRAT.analyze(df, BASE, CTX)
        assert res.proposal is not None and res.proposal.signal.bar_time == bar_time(CONF)

    def test_parametros_invalidos(self):
        with pytest.raises(ValueError):
            STRAT.resolve({"min_stop_atr": 3.0, "max_stop_atr": 1.0})
