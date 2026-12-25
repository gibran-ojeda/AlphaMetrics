"""range_edge_limit: rango sinusoidal, aproximación a la banda de Bollinger, hecho a mano."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from strategies import (
    StrategyContext,
    get_strategy,
    kit,
    list_strategies,
    run,
)
from strategies.base import prepare_frame
from strategies.evaluate import EvalConfig, evaluate_signals
from strategies.plan import round_price
from volatility import bollinger_bands

T0 = pd.Timestamp("2026-11-02 00:00", tz="UTC")
# Sin costes: estos escenarios a mano prueban la lógica de niveles y episodios, no el suelo
# de stop por comisiones, que tiene sus propios tests en test_plan.py.
CTX = StrategyContext(symbol="ETHUSDT", tf="1h", tick_size=0.01, fee_bps_taker=0.0,
                      fee_bps_maker=0.0, slippage_bps=0.0)
STRAT = get_strategy("range_edge_limit")
N_SINE = 98     # seno de amplitud 2 y periodo 16: ADX(14) ≈ 18, nunca a menos de 1,6 ATR de la banda
ARM = N_SINE    # la vela previa cerró sobre la media; esta cae hasta cerca de la banda
H = 3600

Row = tuple[float, float, float, float]


def sine(n: int = N_SINE) -> list[Row]:
    rows: list[Row] = []
    prev = 100.0
    for k in range(n):
        c = round(100 + 2.0 * np.sin(2 * np.pi * k / 16), 2)
        rows.append((prev, max(prev, c) + 0.05, min(prev, c) - 0.05, c))
        prev = c
    return rows


def frame(rows: list[Row]) -> pd.DataFrame:
    o, h, lo, c = (np.round(np.array(x), 2) for x in zip(*rows))
    idx = pd.date_range(T0, periods=len(rows), freq="1h")
    return pd.DataFrame({"open": o, "high": h, "low": lo, "close": c, "volume": 10.0},
                        index=idx)


def bands(df: pd.DataFrame):
    return bollinger_bands(prepare_frame(df)["close"], 20, 2.0)


def atr_at(df: pd.DataFrame, pos: int) -> float:
    return kit.at(kit.safe_atr(prepare_frame(df), 14), pos)


def toward_band(rows: list[Row], gap: float = 0.4) -> Row:
    """Vela que baja hasta ``banda inferior previa + gap`` (la banda propia queda debajo)."""
    lower = float(bands(frame(rows)).lower.iat[-1])
    o = rows[-1][3]
    low = round(lower + gap, 2)
    return (o, o + 0.05, low, round(low + 0.15, 2))


def setup(gap: float = 0.4, n: int = N_SINE) -> list[Row]:
    rows = sine(n)
    return rows + [toward_band(rows, gap)]


def dist(df: pd.DataFrame, pos: int) -> float:
    lower = round_price(float(bands(df).lower.iat[pos]), 0.01, "down")
    return (float(df["low"].iat[pos]) - lower) / atr_at(df, pos)


def mirror(rows: list[Row], axis: float = 200.0) -> list[Row]:
    return [(axis - o, axis - lo, axis - h, axis - c) for o, h, lo, c in rows]


def ts(pos: int) -> int:
    return int(T0.timestamp()) + pos * H


class TestSenal:
    def test_limit_en_la_banda_inferior(self):
        df = frame(setup())
        res = STRAT.analyze(df, None, CTX)
        assert [(s.side, s.bar_time) for s in res.signals] == [("long", ts(ARM))]
        s = res.signals[0]
        bb, a = bands(df), atr_at(df, ARM)
        assert df["close"].iat[ARM - 1] >= bb.middle.iat[ARM - 1]  # venía de la media
        assert 0 < dist(df, ARM) <= 1.0                            # cerca y sin tocar
        entry = round_price(float(bb.lower.iat[ARM]), 0.01, "down")
        mid = float(bb.middle.iat[ARM])
        assert s.entry_type == "limit"
        assert s.entry == pytest.approx(entry)
        assert s.stop == pytest.approx(round_price(entry - 1.5 * a, 0.01, "down"))
        assert s.targets == (pytest.approx(round_price(mid, 0.01, "down")),)
        assert s.cancel_if_close_beyond == pytest.approx(round_price(mid, 0.01, "nearest"))
        assert s.signal_time == ts(ARM + 1)
        assert s.expires_at == s.signal_time + 3 * H
        assert {"mean_reversion", "bollinger", "limit", "mid_target"} <= set(s.tags)
        assert res.proposal is not None and res.proposal.signal == s
        assert [c.met for c in res.checklist] == [True, True, True, True, True]

    def test_objetivo_rr(self):
        s = STRAT.analyze(frame(setup()), {"target_mode": "rr", "rr": 1.5}, CTX).signals[0]
        assert s.targets[0] == pytest.approx(
            round_price(s.entry + 1.5 * (s.entry - s.stop), 0.01, "down"))
        assert "rr_target" in s.tags

    def test_corto_espejo(self):
        long_ = STRAT.analyze(frame(setup()), None, CTX).signals[0]
        res = STRAT.analyze(frame(mirror(setup())), None, CTX)
        assert [(s.side, s.bar_time) for s in res.signals] == [("short", ts(ARM))]
        s = res.signals[0]
        assert s.entry_type == "limit"
        assert s.entry == pytest.approx(200 - long_.entry)
        assert s.stop == pytest.approx(200 - long_.stop)
        assert s.targets[0] == pytest.approx(200 - long_.targets[0])
        assert s.cancel_if_close_beyond == pytest.approx(200 - long_.cancel_if_close_beyond)


class TestEpisodios:
    def test_banda_ya_tocada_no_arma(self):
        """La vela cae por debajo de la banda: ya se tocó; seguir cerca sin alejarse no arma."""
        rows = setup(gap=-0.6)
        for _ in range(3):
            rows.append(toward_band(rows, 0.3))
        df = frame(rows)
        assert dist(df, ARM) <= 0
        assert all(0 < dist(df, i) <= 1.0 for i in range(ARM + 1, len(rows)))
        assert STRAT.analyze(df, None, CTX).signals == ()

    def test_una_orden_por_episodio(self):
        """La orden caduca sin tocarse; el precio sigue cerca de la banda sin tocarla y no se
        re-arma hasta que vuelve a la media y baja de nuevo (otro episodio)."""
        rows = setup()
        entry = STRAT.analyze(frame(rows), None, CTX).signals[0].entry
        rows += [(entry + 0.3, entry + 0.4, entry + 0.06, entry + 0.3)] * 3   # viva, sin tocar
        for _ in range(4):
            rows.append(toward_band(rows, 0.4))                               # ya caducada
        df = frame(rows)
        assert all(0 < dist(df, i) <= 1.0 for i in range(ARM + 4, len(rows)))
        assert [s.bar_time for s in STRAT.analyze(df, None, CTX).signals] == [ts(ARM)]
        # vuelta a la media (otro seno) y nueva bajada: segundo episodio
        last = rows[-1][3]
        rows += [(last if i == 0 else o, h, lo, c) for i, (o, h, lo, c) in enumerate(sine(20))]
        second = len(rows)
        rows.append(toward_band(rows))
        longs = [s.bar_time for s in STRAT.analyze(frame(rows), None, CTX).signals
                 if s.side == "long"]
        assert longs == [ts(ARM), ts(second)]

    def test_expansion_de_bandas_bloquea(self):
        """Tres velas seguidas ensanchando las bandas: aviso de ruptura, no se arma."""
        df = frame(setup(n=101))
        assert STRAT.analyze(df, None, CTX).signals == ()
        assert [s.bar_time for s in STRAT.analyze(df, {"bw_expand_bars": 0}, CTX).signals] == [
            ts(101)]

    def test_filtro_adx(self):
        assert STRAT.analyze(frame(setup()), {"adx_max": 10.0}, CTX).signals == ()

    def test_visible_en_el_catalogo_como_no_validada(self):
        assert not STRAT.experimental and not STRAT.session_based
        assert "range_edge_limit" in list_strategies()
        assert STRAT.meta()["validation"] == "not_validated"


class TestEjecucion:
    def _eval(self, rows: list[Row], config: EvalConfig = EvalConfig()):
        df = frame(rows)
        sigs = STRAT.analyze(df, None, CTX).signals
        assert sigs[0].bar_time == ts(ARM)
        # solo la orden del escenario (la subida posterior puede abrir un episodio corto)
        first = sigs[:1]
        return first[0], evaluate_signals(first, None, CTX, bars=df,
                                          config=config).outcomes[0]

    def test_llena_y_sale_en_la_media(self):
        rows = setup()
        s0 = STRAT.analyze(frame(rows), None, CTX).signals[0]
        c = rows[-1][3]
        rows.append((c, c + 0.05, s0.entry - 0.05, s0.entry + 0.2))        # cruza la entrada
        rows += [(s0.entry + 0.2 + 0.6 * k, s0.entry + 0.85 + 0.6 * k, s0.entry + 0.15 + 0.6 * k,
                  s0.entry + 0.8 + 0.6 * k) for k in range(6)]               # sube a la media
        s, out = self._eval(rows)
        assert (out.status, out.exit_reason) == ("closed", "target")
        assert out.entry_time == ts(ARM + 1)
        assert out.entry_price == pytest.approx(s.entry)
        assert out.exit_price == pytest.approx(s.targets[0])

    def test_caduca_sin_llenar(self):
        rows = setup()
        entry = STRAT.analyze(frame(rows), None, CTX).signals[0].entry
        rows += [(entry + 0.3, entry + 0.4, entry + 0.06, entry + 0.3)] * 5
        _, out = self._eval(rows)
        assert out.status == "no_fill" and "caducó" in out.note

    def test_cancelada_al_cerrar_sobre_la_media(self):
        rows = setup()
        s0 = STRAT.analyze(frame(rows), None, CTX).signals[0]
        c, mid = rows[-1][3], s0.cancel_if_close_beyond
        rows.append((c, mid + 0.4, c - 0.05, mid + 0.3))                    # rotación completa
        rows.append((mid + 0.3, mid + 0.35, s0.entry - 0.5, s0.entry - 0.3))  # habría llenado
        rows += [(s0.entry - 0.3, s0.entry - 0.2, s0.entry - 0.6, s0.entry - 0.3)] * 3
        _, out = self._eval(rows)
        assert out.status == "no_fill" and "cancelada" in out.note


class TestDibujo:
    def test_overlays_panel_y_payload(self):
        payload = run("range_edge_limit", frame(setup()), None, CTX)
        json.dumps(payload, allow_nan=False)
        ov = {o["id"]: o for o in payload["overlays"]}
        assert {"bb", "bb_mid", "orders", "cancel_levels", "signals", "adx"} <= set(ov)
        item = ov["orders"]["items"][0]
        assert item["t0"] == ts(ARM) and item["t1"] is None
        groups = {p["group"] for p in payload["panel"]}
        assert {"Bandas", "Régimen", "Setup", "Volatilidad"} <= groups
        assert payload["proposal"] is not None
