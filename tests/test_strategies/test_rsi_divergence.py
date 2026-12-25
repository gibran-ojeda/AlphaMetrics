"""rsi_divergence: escenarios a mano con una divergencia regular alcista (y espejo) y una oculta."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from strategies import StrategyContext, get_strategy, kit, run
from strategies.base import prepare_frame
from strategies.plan import round_price

T0 = pd.Timestamp("2026-11-03 00:00", tz="UTC")
CTX = StrategyContext(symbol="ETHUSDT", tf="5m", tick_size=0.01)
STRAT = get_strategy("rsi_divergence")
# Aísla la regla: sin ADX, stop estructural tal cual y R:R fijo.
BASE = {"adx_max": 0.0, "min_stop_atr": 0.0, "max_stop_atr": 10.0, "target_mode": "rr"}
P0, P1, CONF = 45, 65, 68  # pivotes de precio y vela de confirmación (pivot_right = 3)


def _frame(closes: list[float], *, mirror: bool = False) -> pd.DataFrame:
    c = np.array(closes, dtype=np.float64)
    o = np.concatenate(([c[0]], c[:-1]))
    h, lo = np.maximum(o, c) + 0.05, np.minimum(o, c) - 0.05
    if mirror:
        o, c, h, lo = 200 - o, 200 - c, 200 - lo, 200 - h
    idx = pd.date_range(T0, periods=len(c), freq="5min")
    return pd.DataFrame({"open": np.round(o, 2), "high": np.round(h, 2),
                         "low": np.round(lo, 2), "close": np.round(c, 2), "volume": 10.0},
                        index=idx)


def regular(*, mirror: bool = False, n_after: int = 8) -> pd.DataFrame:
    """Mínimo más bajo en el segundo pivote (96,85 < 96,95) con RSI más alto que en el primero."""
    closes = [100.0 + 0.05 * (-1) ** i for i in range(40)]
    closes += [99.5, 99.0, 98.5, 98.0, 97.5, 97.0]  # 40-45: caída fuerte (RSI muy bajo)
    closes += [round(97.0 + 0.2 * k, 2) for k in range(1, 11)]  # 46-55: rebote a 99,0
    closes += [round(99.0 - 0.21 * k, 2) for k in range(1, 11)]  # 56-65: caída lenta a 96,9
    closes += [round(96.9 + 0.15 * k, 2) for k in range(1, 4 + n_after)]  # 66-: giro
    return _frame(closes, mirror=mirror)


def hidden_up() -> pd.DataFrame:
    """Tendencia alcista larga; el segundo mínimo es MÁS ALTO pero el RSI más bajo (oculta)."""
    closes = [round(50.0 + 0.2 * i, 2) for i in range(260)]
    closes += [101.75, 101.7, 101.65, 101.6]  # 260-263: primer mínimo (pivote 263)
    closes += [round(101.6 + 0.2 * k, 2) for k in range(1, 11)]  # 264-273: rebote
    closes += [round(103.6 - 0.35 * k, 2) for k in range(1, 6)]  # 274-278: segundo mínimo 101,85
    closes += [round(101.85 + 0.15 * k, 2) for k in range(1, 9)]  # 279-: giro
    return _frame(closes)


def bar_time(pos: int) -> int:
    return int((T0 + pd.Timedelta(minutes=5 * pos)).timestamp())


class TestRegularAlcista:
    def test_largo_en_la_vela_de_confirmacion(self):
        df = regular()
        res = STRAT.analyze(df, BASE, CTX)
        assert res.status == "ok"
        assert [(s.side, s.bar_time) for s in res.signals] == [("long", bar_time(CONF))]
        s = res.signals[0]
        assert s.entry == pytest.approx(float(df["close"].iat[CONF])) and s.entry_type == "market"
        assert s.stop < float(df["low"].iat[P1])
        assert (s.targets[0] - s.entry) / (s.entry - s.stop) == pytest.approx(2.0, abs=0.02)
        assert {"rsi", "divergence", "regular"} <= set(s.tags)

    def test_corto_espejo(self):
        df = regular(mirror=True)
        res = STRAT.analyze(df, BASE, CTX)
        assert [(s.side, s.bar_time) for s in res.signals] == [("short", bar_time(CONF))]
        s = res.signals[0]
        assert s.stop > float(df["high"].iat[P1]) and s.targets[0] < s.entry

    def test_objetivo_vwap_si_queda_a_mas_de_1r(self):
        df = regular()
        s = STRAT.analyze(df, {**BASE, "target_mode": "vwap"}, CTX).signals[0]
        tp = ((df["high"] + df["low"] + df["close"]) / 3).to_numpy()[: CONF + 1]
        vwap = float(tp.mean())  # volumen constante
        assert (vwap - s.entry) / (s.entry - s.stop) > 1.0
        assert s.targets[0] == pytest.approx(round_price(vwap, 0.01, "down"), abs=0.011)

    def test_objetivo_ema_cercano_cae_a_rr_fijo(self):
        # la EMA 21 queda a menos de 1R de la entrada: se usa el R:R fijo en su lugar
        df = regular()
        s = STRAT.analyze(df, {**BASE, "target_mode": "ema"}, CTX).signals[0]
        ema = kit.at(kit.safe_ema(prepare_frame(df)["close"], 21), CONF)
        assert (ema - s.entry) / (s.entry - s.stop) < 1.0
        assert (s.targets[0] - s.entry) / (s.entry - s.stop) == pytest.approx(2.0, abs=0.02)

    def test_sin_senal_si_el_rsi_tambien_cae(self):
        # primera caída suave y segunda mucho más brusca: el RSI también hace mínimo más bajo
        closes = [100.0 + 0.05 * (-1) ** i for i in range(40)]
        closes += [99.9, 99.8, 99.7, 99.6, 99.5, 99.4]
        closes += [round(99.4 + 0.2 * k, 2) for k in range(1, 11)]
        closes += [round(101.4 - 0.5 * k, 2) for k in range(1, 11)]
        closes += [round(96.4 + 0.15 * k, 2) for k in range(1, 12)]
        res = STRAT.analyze(_frame(closes), BASE, CTX)
        assert res.signals == ()


class TestFiltros:
    def test_zona_extrema_del_primer_pivote(self):
        df = regular()
        rsi0 = kit.at(kit.safe_rsi(prepare_frame(df)["close"], 14), P0)
        assert 0 < rsi0 < 35
        assert STRAT.analyze(df, {**BASE, "rsi_zone": rsi0 - 0.5}, CTX).signals == ()
        assert len(STRAT.analyze(df, {**BASE, "rsi_zone": rsi0 + 0.5}, CTX).signals) == 1
        assert len(STRAT.analyze(df, {**BASE, "rsi_zone": 0.0}, CTX).signals) == 1

    def test_adx_bloquea_regulares(self):
        res = STRAT.analyze(regular(), {**BASE, "adx_max": 0.1}, CTX)
        assert res.signals == ()
        assert any("ADX" in c.label and not c.met for c in res.checklist)

    def test_gatillo_espera_la_vela_a_favor(self):
        df = regular().copy()
        pc = float(df["close"].iat[CONF - 1])  # la vela de confirmación pasa a ser bajista
        df.loc[df.index[CONF], ["open", "high", "low", "close"]] = [pc + 0.05, pc + 0.07,
                                                                    pc - 0.06, pc - 0.05]
        assert STRAT.analyze(df, {**BASE, "trigger_bars": 0}, CTX).signals == ()
        sigs = STRAT.analyze(df, {**BASE, "trigger_bars": 3}, CTX).signals
        assert [s.bar_time for s in sigs] == [bar_time(CONF + 1)]


class TestOcultas:
    def test_oculta_solo_a_favor_del_tf_superior(self):
        df = hidden_up()
        # ocultas desactivadas por defecto (la tendencia larga sí da una regular bajista aparte)
        assert [s for s in STRAT.analyze(df, BASE, CTX).signals if "oculta" in s.tags] == []
        res = STRAT.analyze(df, {**BASE, "hidden": True}, CTX)
        hidden = [s for s in res.signals if "oculta" in s.tags]
        assert [(s.side, s.bar_time) for s in hidden] == [("long", bar_time(281))]
        assert "oculta" in hidden[0].reason

    def test_oculta_sin_datos_del_tf_superior_no_se_opera(self):
        # TF superior = 2 h: con 290 velas de 5m no hay 50 velas de 2 h
        res = STRAT.analyze(hidden_up(), {**BASE, "hidden": True, "htf_mult": 24}, CTX)
        assert [s for s in res.signals if "oculta" in s.tags] == []
        assert any("TF superior" in n for n in res.notes)


class TestPresentacion:
    def test_overlays_panes_y_panel(self):
        payload = run("rsi_divergence", regular(n_after=20), BASE, CTX)
        json.dumps(payload, allow_nan=False)
        ov = {o["id"]: o for o in payload["overlays"]}
        assert {"ema", "vwap", "htf_ema", "div_bull", "div_bear", "div_bull_rsi", "div_bear_rsi",
                "rsi", "adx", "signals"} <= set(ov)
        assert "div_bull_hidden" not in ov
        assert ov["rsi"]["pane"] == "rsi" and ov["div_bull_rsi"]["pane"] == "rsi"
        panes = {p["id"]: p for p in payload["panes"]}
        assert set(panes) == {"rsi", "regime"}
        assert panes["rsi"]["fixed_range"] == [0, 100]
        assert {r["value"] for r in panes["rsi"]["ref_lines"]} >= {30.0, 70.0}
        line = ov["div_bull"]["values"]
        assert all(v is None for v in line[:P0]) and all(v is not None for v in line[P0: P1 + 1])
        assert line[P0] > line[P1]  # precio: mínimo más bajo
        rl = ov["div_bull_rsi"]["values"]
        assert rl[P1] > rl[P0]  # RSI: mínimo más alto
        assert 6 <= len(payload["panel"]) <= 12 and 3 <= len(payload["checklist"]) <= 6
        assert payload["signals"][0]["outcome"]["status"] in ("closed", "open", "no_fill",
                                                               "skipped")

    def test_ocultas_activas_anaden_overlays(self):
        payload = run("rsi_divergence", hidden_up(), {**BASE, "hidden": True}, CTX)
        ids = {o["id"] for o in payload["overlays"]}
        assert {"div_bull_hidden", "div_bear_hidden", "div_bull_hidden_rsi"} <= ids

    def test_checklist_marca_la_divergencia_reciente(self):
        res = STRAT.analyze(regular(n_after=0), BASE, CTX)  # termina en la vela de confirmación
        met = {c.label: c.met for c in res.checklist}
        assert any(lbl.startswith("Divergencia confirmada") and ok for lbl, ok in met.items())
        assert res.proposal is not None and res.proposal.signal.bar_time == bar_time(CONF)

    def test_no_depende_del_volumen(self):
        # el RSI solo usa el precio: con volumen 0 sigue señalando (el VWAP queda sin definir)
        res = STRAT.analyze(regular().assign(volume=0.0), BASE, CTX)
        assert len(res.signals) == 1

    def test_parametros_invalidos(self):
        with pytest.raises(ValueError):
            STRAT.resolve({"min_stop_atr": 3.0, "max_stop_atr": 1.0})
