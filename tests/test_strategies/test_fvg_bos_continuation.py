"""fvg_bos_continuation: tendencia en escalera, impulso con FVG y retroceso, hechos a mano."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from strategies import StrategyContext, get_strategy, kit, run
from strategies.base import prepare_frame
from strategies.plan import round_price

T0 = pd.Timestamp("2026-11-03 00:00", tz="UTC")
# Sin costes: estos escenarios a mano prueban la lógica de niveles, no el suelo de
# stop por comisiones (B1), que tiene sus propios tests en test_plan.py.
CTX = StrategyContext(symbol="ETHUSDT", tf="5m", tick_size=0.01, fee_bps_taker=0.0,
                      fee_bps_maker=0.0, slippage_bps=0.0)
STRAT = get_strategy("fvg_bos_continuation")
N_WAVES = 9
BRK = 8 * N_WAVES        # vela de desplazamiento que rompe el último swing máximo (BOS)
ARM = BRK + 1            # tercera vela del FVG: se crea el hueco y se arma la orden
FVG_BOTTOM, FVG_TOP = 101.91, 102.55   # high de BRK-1 / low de ARM
IMPULSE_HIGH = 102.85

Row = tuple[float, float, float, float]


def waves(n: int = N_WAVES) -> tuple[list[Row], float]:
    """Escalera alcista sin huecos: 4 velas de +0,10 y 4 de −0,05 (HH + HL)."""
    rows: list[Row] = []
    c = 100.0
    for _ in range(n):
        for _ in range(4):
            rows.append((c, c + 0.16, c - 0.06, c + 0.1))
            c += 0.1
        for _ in range(4):
            rows.append((c, c + 0.06, c - 0.11, c - 0.05))
            c -= 0.05
        c = round(c, 2)
    return rows, c


def impulse(c: float, n_after: int, retrace: float | None) -> list[Row]:
    rows = [(c, c + 0.82, c - 0.02, c + 0.8), (c + 0.8, c + 1.05, c + 0.75, c + 1.0)]
    c += 1.0
    rows += [(c, c + 0.04, c - 0.04, c)] * n_after
    if retrace is not None:
        rows.append((c, c + 0.02, retrace, retrace + 0.05))
        rows += [(retrace + 0.05, retrace + 0.09, retrace + 0.01, retrace + 0.05)] * 3
        rows.append((retrace + 0.05, IMPULSE_HIGH + 0.1, retrace + 0.03, IMPULSE_HIGH + 0.05))
    return rows


def frame(rows: list[Row]) -> pd.DataFrame:
    o, h, lo, c = (np.round(np.array(x), 2) for x in zip(*rows))
    idx = pd.date_range(T0, periods=len(rows), freq="5min")
    return pd.DataFrame({"open": o, "high": h, "low": lo, "close": c, "volume": 10.0},
                        index=idx)


def build(n_after: int = 3, retrace: float | None = None) -> pd.DataFrame:
    rows, c = waves()
    return frame(rows + impulse(c, n_after, retrace))


def mirror_rows(rows: list[Row], axis: float = 200.0) -> list[Row]:
    return [(axis - o, axis - lo, axis - h, axis - c) for o, h, lo, c in rows]


def atr_at(df: pd.DataFrame, pos: int) -> float:
    return kit.at(kit.safe_atr(prepare_frame(df), 14), pos)


class TestSenal:
    def test_limit_en_el_50_del_fvg(self):
        df = build()
        res = STRAT.analyze(df, None, CTX)
        assert [(s.side, s.bar_time) for s in res.signals] == [
            ("long", int(df.index[ARM].timestamp()))]
        s = res.signals[0]
        a = atr_at(df, ARM)
        assert s.entry_type == "limit"
        assert s.entry == pytest.approx(round((FVG_BOTTOM + FVG_TOP) / 2, 2))
        expected_stop = min(FVG_BOTTOM - 0.1 * a, s.entry - 1.0 * a)
        assert s.stop == pytest.approx(round_price(expected_stop, 0.01, "down"))
        assert s.targets == (pytest.approx(IMPULSE_HIGH),)
        assert {"fvg", "bos", "extreme_target"} <= set(s.tags)
        assert s.expires_at == s.signal_time + 12 * CTX.tf_seconds
        assert res.proposal is not None and res.proposal.signal == s
        # B6: la limit se cancela si una vela cierra al otro lado del FVG
        assert s.cancel_if_close_beyond == pytest.approx(FVG_BOTTOM)

    def test_borde_cercano(self):
        s = STRAT.analyze(build(), {"entry_level": "edge"}, CTX).signals[0]
        assert s.entry == pytest.approx(FVG_TOP)

    def test_stop_en_el_origen_del_impulso(self):
        df = build()
        s = STRAT.analyze(df, {"stop_ref": "origin", "max_stop_atr": 10.0}, CTX).signals[0]
        origin_low = float(df["low"].iloc[BRK - 1])  # mínimo más bajo entre pivote y ruptura
        assert s.stop <= origin_low - 0.1 * atr_at(df, ARM) + 1e-9

    def test_rr_fijo(self):
        s = STRAT.analyze(build(), {"target_mode": "rr", "rr": 3.0}, CTX).signals[0]
        risk = s.entry - s.stop
        assert s.targets[0] == pytest.approx(round_price(s.entry + 3 * risk, 0.01, "down"))

    def test_corto_espejo(self):
        rows, c = waves()
        df = frame(mirror_rows(rows + impulse(c, 3, None)))
        res = STRAT.analyze(df, None, CTX)
        assert [s.side for s in res.signals] == ["short"]
        s = res.signals[0]
        assert s.entry == pytest.approx(200 - round((FVG_BOTTOM + FVG_TOP) / 2, 2))
        assert s.targets[0] == pytest.approx(200 - IMPULSE_HIGH)


class TestFiltros:
    def test_sin_fvg_suficiente_no_hay_senal(self):
        res = STRAT.analyze(build(), {"fvg_min_atr": 3.0}, CTX)
        assert res.signals == ()
        checks = [c.met for c in res.checklist]
        assert checks[:3] == [True, True, False]

    def test_choch_solo_si_se_permite(self):
        rows, c = waves()
        down = mirror_rows(rows)
        last = round(200 - c, 2)
        df = frame(down + impulse(last, 3, None))
        assert STRAT.analyze(df, None, CTX).signals == ()
        res = STRAT.analyze(df, {"include_choch": True}, CTX)
        assert [s.side for s in res.signals] == ["long"]
        assert "choch" in res.signals[0].tags


class TestEjecucion:
    def test_retroceso_ejecuta_la_orden(self):
        df = build(n_after=2, retrace=102.2)
        payload = run("fvg_bos_continuation", df, None, CTX)
        sig = payload["signals"][0]
        out = sig["outcome"]
        assert (out["status"], out["exit_reason"]) == ("closed", "target")
        assert out["entry_price"] == pytest.approx(sig["entry"])
        assert out["exit_price"] == pytest.approx(IMPULSE_HIGH)
        # antes de la vela final (que rompe un nuevo máximo) el checklist ve la ejecución
        res = STRAT.analyze(df.iloc[:-1], None, CTX)
        assert next(c for c in res.checklist if c.label.startswith("Retroceso")).met

    def test_orden_caduca_sin_retroceso(self):
        payload = run("fvg_bos_continuation", build(n_after=20), None, CTX)
        assert payload["signals"][0]["outcome"]["status"] == "no_fill"
        assert payload["proposal"] is None


class TestDibujo:
    def test_overlays_panel_y_payload(self):
        payload = run("fvg_bos_continuation", build(n_after=20), None, CTX)
        json.dumps(payload, allow_nan=False)
        ov = {o["id"]: o for o in payload["overlays"]}
        assert {"fvg_filled", "fvg_open", "order_blocks", "fvg_setup", "last_swing_high",
                "last_swing_low", "breaks", "swings", "signals", "trend"} <= set(ov)
        zone = ov["fvg_setup"]["items"][0]
        assert (zone["bottom"], zone["top"]) == (pytest.approx(FVG_BOTTOM),
                                                 pytest.approx(FVG_TOP))
        assert ov["order_blocks"]["visible"] is False
        labels = {it["label"] for it in ov["breaks"]["items"]}
        assert labels == {"BOS"}
        # el FVG del setup no se duplica en las capas de abiertos / mitigados
        for oid in ("fvg_open", "fvg_filled"):
            assert all(it["bottom"] != pytest.approx(FVG_BOTTOM) for it in ov[oid]["items"])
        assert {p["id"] for p in payload["panes"]} == {"structure"}
        groups = {p["group"] for p in payload["panel"]}
        assert {"Estructura", "FVG", "Setup", "Referencias"} <= groups
