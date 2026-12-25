"""donchian_break_retest: canal plano de 36 velas, ruptura y retest construidos a mano."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from strategies import StrategyContext, get_strategy, run
from strategies.serialize import epoch_seconds

from .conftest import build_scenario

T0 = pd.Timestamp("2026-11-03 00:00", tz="UTC")
CTX = StrategyContext(symbol="ETHUSDT", tf="5m", tick_size=0.01)
STRAT = get_strategy("donchian_break_retest")
FLAT = [100.0, 100.2] * 18  # 36 velas dentro de 99,8-100,4 (mechas de 0,2)
BRK = len(FLAT)             # posición de la vela de ruptura
LEVEL = 100.4               # techo del canal previo a la ruptura


def build(tail: list[float], volume: list[float] | None = None) -> pd.DataFrame:
    closes = FLAT + tail
    rows = []
    prev = closes[0]
    for c in closes:
        rows.append((prev, max(prev, c) + 0.2, min(prev, c) - 0.2, c))
        prev = c
    o, h, lo, c = (np.round(np.array(x), 2) for x in zip(*rows, strict=True))
    vol = np.full(len(rows), 10.0) if volume is None else np.array(volume, dtype=float)
    idx = pd.date_range(T0, periods=len(rows), freq="5min")
    return pd.DataFrame({"open": o, "high": h, "low": lo, "close": c, "volume": vol}, index=idx)


def mirror(df: pd.DataFrame, axis: float = 200.0) -> pd.DataFrame:
    return pd.DataFrame({"open": axis - df["open"], "high": axis - df["low"],
                         "low": axis - df["high"], "close": axis - df["close"],
                         "volume": df["volume"]}, index=df.index)


def ts(df: pd.DataFrame, pos: int) -> int:
    return int(df.index[pos].timestamp())


# ruptura, tres velas arriba, retroceso al nivel (mínimo 100,4) y cierre a favor
RETEST = [101.0, 101.3, 101.4, 101.2, 100.6, 100.8, 100.9, 101.0]
# ruptura que vuelve a cerrar dentro del canal antes de retroceder
FAILED = [101.0, 101.3, 100.2, 100.6, 100.8, 100.9, 101.0, 101.0]
# ruptura que nunca retrocede
RUNAWAY = [101.0, 101.4, 101.8, 102.2, 102.6, 103.0, 103.4, 103.8, 104.2, 104.6, 105.0, 105.4]


class TestRuptura:
    def test_largo_al_cierre_de_la_ruptura(self):
        df = build(RETEST)
        res = STRAT.analyze(df, {"mode": "ruptura"}, CTX)
        assert [(s.side, s.bar_time) for s in res.signals] == [("long", ts(df, BRK))]
        s = res.signals[0]
        assert s.entry == pytest.approx(101.0) and s.entry_type == "market"
        assert s.stop < LEVEL and s.targets[0] == pytest.approx(
            s.entry + 2.0 * (s.entry - s.stop), abs=0.011)
        assert s.max_hold_bars == 24 and "ruptura" in s.tags and s.trigger == "ruptura"
        assert "Donchian(20)" in s.reason

    def test_corto_espejo(self):
        res = STRAT.analyze(mirror(build(RETEST)), {"mode": "ruptura"}, CTX)
        assert [s.side for s in res.signals] == ["short"]
        s = res.signals[0]
        assert s.stop > s.entry and s.stop > 200.0 - LEVEL

    def test_una_ruptura_una_senal(self):
        # la racha de cierres fuera del canal no repite la entrada
        res = STRAT.analyze(build(RUNAWAY), {"mode": "ruptura", "cooldown_bars": 0}, CTX)
        assert len(res.signals) == 1

    def test_filtro_de_expansion(self):
        df = build(RETEST)
        assert len(STRAT.analyze(df, {"min_range_atr": 1.0}, CTX).signals) == 1
        assert STRAT.analyze(df, {"min_range_atr": 4.0}, CTX).signals == ()
        assert len(STRAT.analyze(df, {"min_range_atr": 0.0}, CTX).signals) == 1

    def test_stop_en_el_swing_y_objetivo_por_altura(self):
        df = build(RETEST)
        base = STRAT.analyze(df, {"mode": "ruptura"}, CTX).signals[0]
        s = STRAT.analyze(df, {"mode": "ruptura", "stop_mode": "swing", "max_stop_atr": 10.0},
                          CTX).signals[0]
        assert s.stop < base.stop  # el mínimo de la vela previa a la ruptura está más abajo
        h = STRAT.analyze(df, {"target_mode": "height", "height_mult": 4.0}, CTX).signals[0]
        assert h.targets[0] == pytest.approx(LEVEL + 4.0 * (LEVEL - 99.8), abs=0.011)

    def test_stop_demasiado_lejano_se_descarta(self):
        assert STRAT.analyze(build(RETEST), {"max_stop_atr": 1.0}, CTX).signals == ()


class TestRetest:
    def test_entra_en_el_retroceso(self):
        df = build(RETEST)
        res = STRAT.analyze(df, {"mode": "retest"}, CTX)
        assert [(s.side, s.bar_time) for s in res.signals] == [("long", ts(df, BRK + 4))]
        s = res.signals[0]
        assert s.entry == pytest.approx(100.6) and s.stop < LEVEL
        assert "Retest" in s.reason and "retest" in s.tags and s.trigger == "retest"

    def test_corto_espejo(self):
        res = STRAT.analyze(mirror(build(RETEST)), {"mode": "retest"}, CTX)
        assert [s.side for s in res.signals] == ["short"]

    def test_sin_retroceso_no_hay_senal(self):
        res = STRAT.analyze(build(RUNAWAY), {"mode": "retest"}, CTX)
        assert res.signals == ()

    def test_cierre_dentro_del_canal_cancela(self):
        df = build(FAILED)
        assert STRAT.analyze(df, {"mode": "retest"}, CTX).signals == ()
        # en modo ruptura la entrada ya se había dado en la vela de la ruptura
        assert len(STRAT.analyze(df, {"mode": "ruptura"}, CTX).signals) == 1

    def test_ventana_del_retest(self):
        df = build(RETEST)
        assert STRAT.analyze(df, {"mode": "retest", "retest_within": 3}, CTX).signals == ()
        assert len(STRAT.analyze(df, {"mode": "retest", "retest_within": 4}, CTX).signals) == 1

    def test_tolerancia_del_retest(self):
        # sin tolerancia el mínimo (100,4) toca justo el nivel: sigue valiendo
        df = build(RETEST)
        assert len(STRAT.analyze(df, {"mode": "retest", "retest_tol_atr": 0.0}, CTX).signals) == 1

    def test_el_nivel_roto_se_congela(self):
        # el techo móvil sube tras la ruptura; el retest se mide contra el nivel original
        df = build(RETEST)
        res = STRAT.analyze(df, {"mode": "retest"}, CTX)
        seg = next(o for o in res.to_dict()["overlays"] if o["id"] == "broken_levels")
        assert {round(i["price"], 2) for i in seg["items"]} == {LEVEL}


class TestVolumen:
    def test_rvol_filtra(self):
        vol = [10.0] * len(FLAT) + [40.0] + [10.0] * (len(RETEST) - 1)
        df = build(RETEST, volume=vol)
        assert len(STRAT.analyze(df, {"rvol_min": 2.0}, CTX).signals) == 1
        assert STRAT.analyze(df, {"rvol_min": 5.0}, CTX).signals == ()

    def test_volumen_cero_bloquea_con_nota(self):
        df = build(RETEST).assign(volume=0.0)
        res = STRAT.analyze(df, {"rvol_min": 1.5}, CTX)
        assert res.signals == () and any("volumen" in n for n in res.notes)
        assert len(STRAT.analyze(df, {}, CTX).signals) == 1


class TestPausa:
    def test_cooldown_evita_repetir(self):
        # dos rupturas alcistas separadas por pocas velas
        tail = [101.0, 101.3, 99.9, 99.9, 99.9, 99.9, 102.5, 102.6, 102.6]
        df = build(tail)
        both = STRAT.analyze(df, {"cooldown_bars": 0, "min_range_atr": 0.0}, CTX).signals
        one = STRAT.analyze(df, {"cooldown_bars": 20, "min_range_atr": 0.0}, CTX).signals
        assert len(both) >= 2 and len(one) == 1


class TestPresentacion:
    def test_payload_y_overlays(self):
        payload = run("donchian_break_retest", build(RETEST), {"mode": "retest"}, CTX)
        json.dumps(payload, allow_nan=False)
        ov = {o["id"]: o for o in payload["overlays"]}
        assert {"channel", "channel_mid", "broken_levels", "breaks", "retests", "signals",
                "expansion"} <= set(ov)
        assert ov["channel"]["type"] == "band" and ov["expansion"]["pane"] == "expansion"
        assert {p["id"] for p in payload["panes"]} == {"expansion"}
        seg = ov["broken_levels"]["items"][0]
        assert seg["label"].startswith("Nivel roto") and "retest" in seg["label"]
        assert {m["text"] for m in ov["breaks"]["items"]} == {"R"}
        assert {m["text"] for m in ov["retests"]["items"]} == {"RT"}
        groups = {p["group"] for p in payload["panel"]}
        assert {"Canal", "Ruptura", "Retest", "Volatilidad"} <= groups
        assert 6 <= len(payload["panel"]) <= 12
        assert payload["signals"][0]["outcome"]["status"] in {"closed", "open"}

    def test_checklist_modo_ruptura(self):
        res = STRAT.analyze(build(RETEST).iloc[:BRK + 1], {"mode": "ruptura", "min_range_atr": 1.0}, CTX)
        assert 3 <= len(res.checklist) <= 6
        assert all(c.met for c in res.checklist)

    def test_checklist_retest_pendiente(self):
        res = STRAT.analyze(build(RETEST).iloc[:BRK + 3], {"mode": "retest"}, CTX)
        met = {c.label: c.met for c in res.checklist}
        assert res.signals == ()
        assert any("Ruptura del canal" in k and v for k, v in met.items())
        assert any("Retroceso" in k and not v for k, v in met.items())
        state = next(p for p in res.panel if p.label == "Estado")
        assert "esperando retest" in str(state.value)

    def test_propuesta_vigente(self):
        df = build(RETEST).iloc[:BRK + 1]
        res = STRAT.analyze(df, {"mode": "ruptura"}, CTX)
        assert res.proposal is not None and res.proposal.signal == res.signals[0]


class TestCausalidad:
    @pytest.mark.parametrize("name", ["tendencia", "rango", "sesiones_3m", "metal_hueco"])
    @pytest.mark.parametrize("mode", ["ruptura", "retest"])
    def test_prefijo_estable(self, name: str, mode: str):
        sc = build_scenario(name)
        params = {"mode": mode, "period": 10, "min_range_atr": 0.0, "cooldown_bars": 0,
                  "max_cost_r": 2.0}
        full = STRAT.analyze(sc.df, params, sc.ctx).to_dict()["signals"]
        assert full, "el escenario debe producir señales"
        n = len(sc.df)
        for frac in (0.4, 0.55, 0.7, 0.9):
            sub, ctx = sc.prefix(int(n * frac))
            cutoff = int(epoch_seconds(sub.index[-1:])[0]) + ctx.tf_seconds
            expected = [s for s in full if s["signal_time"] <= cutoff]
            assert STRAT.analyze(sub, params, ctx).to_dict()["signals"] == expected


def _track_referencia(close, high, low, upper, lower, tol, within):
    """Motor propio que tenía la estrategia antes de A3 (seguimiento por lado)."""
    brk_up, brk_dn = close > upper, close < lower
    events, pending = [], {"long": None, "short": None}
    for t in range(len(close)):
        for side in ("long", "short"):
            ev = pending[side]
            if ev is None:
                continue
            up = side == "long"
            if t - ev["brk"] > within:
                ev.update(end=t, outcome="expired")
                pending[side] = None
            elif (close[t] < ev["level"]) if up else (close[t] > ev["level"]):
                ev.update(end=t, outcome="failed")
                pending[side] = None
            elif (low[t] <= ev["level"] + tol[t] and close[t] > ev["level"]) if up else (
                    high[t] >= ev["level"] - tol[t] and close[t] < ev["level"]):
                ev.update(end=t, outcome="retest")
                pending[side] = None
        for side, flag in (("long", brk_up), ("short", brk_dn)):
            if flag[t] and not (t > 0 and flag[t - 1]):
                if pending[side] is not None:
                    pending[side].update(end=t, outcome="expired")
                ev = {"side": side, "brk": t, "end": None, "outcome": "pending",
                      "level": float(upper[t] if side == "long" else lower[t])}
                events.append(ev)
                pending[side] = ev
    return [(e["side"], e["brk"], e["end"], e["outcome"], e["level"]) for e in events]


class TestEquivalenciaConLaLibreria:
    """A3: la estrategia usa ``structure.retest``; mismo resultado que su antiguo motor."""

    @pytest.mark.parametrize("seed", [1, 2, 3, 4])
    def test_mismos_eventos(self, seed):
        from strategies.library.donchian_break_retest import _events
        from structure import range_breakout, retest
        from volatility import atr

        rng = np.random.default_rng(seed)
        n = 1500
        c = pd.Series(100 + np.cumsum(rng.normal(0, 0.3, n)))
        h = c + rng.uniform(0, 0.4, n)
        lo = c - rng.uniform(0, 0.4, n)
        rb = range_breakout(h, lo, c, period=20)
        up, dn = rb["upper"].to_numpy(), rb["lower"].to_numpy()
        tol = np.nan_to_num(0.25 * atr(h, lo, c, 14).to_numpy(), nan=0.0)
        ref = _track_referencia(c.to_numpy(), h.to_numpy(), lo.to_numpy(), up, dn, tol, 8)
        rt = retest(c, h, lo, rb["upper"], tolerance_atr=0.25, within=8, level_down=rb["lower"])
        got = [(e.side, e.brk, e.end, e.outcome, e.level) for e in _events(rt, up, dn)]
        assert len(ref) > 50
        assert got == ref
