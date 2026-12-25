"""sr_zone_reaction: rango con seis toques en 100 / 101 y un rechazo hecho a mano."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from strategies import StrategyContext, get_strategy, kit, run
from strategies.base import prepare_frame
from strategies.library.sr_zone_reaction import causal_levels
from strategies.plan import round_price
from structure import sr_levels

from .conftest import build_scenario

T0 = pd.Timestamp("2026-11-03 00:00", tz="UTC")
# Sin costes: estos escenarios a mano prueban la lógica de niveles, no el suelo de
# stop por comisiones (B1), que tiene sus propios tests en test_plan.py.
CTX = StrategyContext(symbol="SOLUSDT", tf="5m", tick_size=0.01, fee_bps_taker=0.0,
                      fee_bps_maker=0.0, slippage_bps=0.0)
STRAT = get_strategy("sr_zone_reaction")
SUPPORT, RESISTANCE = 99.98, 101.02   # mínimos / máximos de las 6 oscilaciones

Row = tuple[float, float, float, float]


def build(signal_bar: Row | None = (100.33, 100.35, 99.95, 100.30),
          extra: list[Row] | None = None) -> pd.DataFrame:
    """6 oscilaciones triangulares 100-101 (12 velas), bajada a 100,33 y vela de toque."""
    rows: list[Row] = []
    prev = 100.0
    path = [100 + k / 6 for k in range(7)] + [101 - k / 6 for k in range(1, 6)]
    for _ in range(6):
        for c in path[1:] + [100.0]:
            rows.append((prev, max(prev, c) + 0.02, min(prev, c) - 0.02, c))
            prev = c
    for c in (100.17, 100.5, 100.83, 101.0, 100.83, 100.67, 100.5, 100.33):
        rows.append((prev, max(prev, c) + 0.02, min(prev, c) - 0.02, c))
        prev = c
    if signal_bar is not None:
        rows.append(signal_bar)
    rows += extra or []
    o, h, lo, c = (np.round(np.array(x), 2) for x in zip(*rows))
    idx = pd.date_range(T0, periods=len(rows), freq="5min")
    return pd.DataFrame({"open": o, "high": h, "low": lo, "close": c, "volume": 10.0},
                        index=idx)


def mirror(df: pd.DataFrame, axis: float = 200.0) -> pd.DataFrame:
    return pd.DataFrame({"open": axis - df["open"], "high": axis - df["low"],
                         "low": axis - df["high"], "close": axis - df["close"],
                         "volume": df["volume"]}, index=df.index)


def snapshot_at(df: pd.DataFrame, pos: int, **kw: object):
    f = prepare_frame(df)
    atr = kit.safe_atr(f, 14).to_numpy()
    params = {"left": 3, "right": 3, "tolerance_atr": 0.25, "min_touches": 3,
              "lookback": 300, "round_mode": "confluence"} | kw
    snaps = causal_levels(f["high"].to_numpy(), f["low"].to_numpy(), f["close"].to_numpy(),
                          atr, **params)  # type: ignore[arg-type]
    return [s for s in snaps if s.pos <= pos][-1], atr[pos]


class TestNivelesCausales:
    def test_coinciden_con_sr_levels_en_cada_confirmacion(self):
        sc = build_scenario("rango")
        f = prepare_frame(sc.df)
        h, lo, c = f["high"], f["low"], f["close"]
        atr = kit.safe_atr(f, 14).to_numpy()
        snaps = causal_levels(h.to_numpy(), lo.to_numpy(), c.to_numpy(), atr, left=3, right=3,
                              tolerance_atr=0.35, min_touches=3, lookback=300)
        assert len(snaps) > 50
        for snap in snaps[::7]:
            k = snap.pos + 1
            ref = sr_levels(h.iloc[:k], lo.iloc[:k], c.iloc[:k], left=3, right=3,
                            tolerance_atr=0.35, min_touches=3, lookback=300)
            assert snap.prices == pytest.approx(ref["price"].to_numpy())
            assert snap.touches.tolist() == ref["n_touches"].tolist()

    def test_redondos_como_niveles(self):
        df = build()
        snap, _ = snapshot_at(df, len(df) - 1, round_mode="level")
        rounds = snap.prices[snap.is_round].tolist()
        assert rounds and all(abs(r - round(r)) < 1e-9 for r in rounds)
        assert 100.0 not in rounds  # ya está dentro de la zona de los swings (99,98)


class TestSenal:
    def test_largo_en_soporte(self):
        df = build()
        res = STRAT.analyze(df, None, CTX)
        last = len(df) - 1
        assert [(s.side, s.bar_time) for s in res.signals] == [
            ("long", int(df.index[last].timestamp()))]
        s = res.signals[0]
        snap, a = snapshot_at(df, last)
        level = snap.prices[np.argmin(np.abs(snap.prices - SUPPORT))]
        assert level == pytest.approx(SUPPORT)
        assert s.entry == pytest.approx(100.30)
        expected = min(99.95, level - snap.tol) - 0.3 * a
        assert s.stop == pytest.approx(round_price(expected, 0.01, "down"))
        # siguiente nivel por encima: la resistencia de los máximos (R:R ≈ 1,6)
        assert s.targets == (pytest.approx(RESISTANCE),)
        assert {"sr", "swing_cluster", "level_target"} <= set(s.tags)
        assert res.proposal is not None and res.proposal.signal == s

    def test_corto_espejo(self):
        res = STRAT.analyze(mirror(build()), None, CTX)
        assert [s.side for s in res.signals] == ["short"]
        assert res.signals[0].targets[0] == pytest.approx(200 - RESISTANCE)

    def test_sin_vela_de_rechazo(self):
        # vela bajista que cierra en su 18 % inferior, aunque por encima del soporte
        df = build(signal_bar=(100.33, 100.35, 99.95, 100.02))
        assert STRAT.analyze(df, None, CTX).signals == ()
        # sin exigir rechazo también operan los primeros toques de las oscilaciones previas
        res = STRAT.analyze(df, {"require_rejection": False}, CTX)
        assert (res.signals[-1].side, res.signals[-1].bar_time) == (
            "long", int(df.index[-1].timestamp()))

    def test_solo_el_primer_toque(self):
        again = [(100.30, 100.32, 99.96, 100.28)] * 3
        res = STRAT.analyze(build(extra=again), None, CTX)
        assert len(res.signals) == 1

    def test_confluencia_con_redondo_suma_un_toque(self):
        # 6 swings en 99,98 y el redondo 100 dentro de la zona: 7 toques
        assert len(STRAT.analyze(build(), {"min_touches": 7}, CTX).signals) == 1
        res = STRAT.analyze(build(), {"min_touches": 7, "round_mode": "off"}, CTX)
        assert res.signals == ()
        # sin soporte de 7 toques: el checklist vigila la resistencia (7 swings en 101,02)
        assert res.checklist[0].label.startswith("Resistencia")
        res = STRAT.analyze(build(), {"min_touches": 10}, CTX)
        assert any("toques" in n for n in res.notes)

    def test_rr_fijo(self):
        s = STRAT.analyze(build(), {"target_mode": "rr", "rr": 1.0}, CTX).signals[0]
        assert s.targets[0] == pytest.approx(round_price(2 * s.entry - s.stop, 0.01, "down"))


class TestDibujo:
    def test_overlays_panel_y_payload(self):
        extra = [(100.30, 100.40, 100.25, 100.35)] * 10
        payload = run("sr_zone_reaction", build(extra=extra), None, CTX)
        json.dumps(payload, allow_nan=False)
        ov = {o["id"]: o for o in payload["overlays"]}
        assert {"sr_zones", "sr_levels", "round_levels", "signals", "support_distance",
                "resistance_distance"} <= set(ov)
        active = [it for it in ov["sr_levels"]["items"] if it["t1"] is None]
        prices = sorted(it["price"] for it in active)
        assert prices == [pytest.approx(SUPPORT), pytest.approx(RESISTANCE)]
        assert {it["role"] for it in active} == {"bull", "bear"}
        assert all("toques" in it["label"] for it in active)
        assert [z["role"] for z in sorted(ov["sr_zones"]["items"], key=lambda z: z["top"])] \
            == ["bull", "bear"]
        rounds = [it["price"] for it in ov["round_levels"]["items"]]
        assert 100.0 in rounds and 101.0 in rounds
        assert {p["id"] for p in payload["panes"]} == {"distance"}
        assert {"Niveles", "Redondos", "Vela"} <= {p["group"] for p in payload["panel"]}
        labels = [c["label"] for c in payload["checklist"]]
        assert labels[0].startswith("Soporte") or labels[0].startswith("Resistencia")
