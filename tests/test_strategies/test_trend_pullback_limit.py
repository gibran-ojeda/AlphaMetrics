"""trend_pullback_limit: tendencia en rampa, retroceso a la EMA rápida, hechos a mano."""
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

T0 = pd.Timestamp("2026-11-02 00:00", tz="UTC")
# Sin costes: estos escenarios a mano prueban la lógica de niveles y episodios, no el suelo
# de stop por comisiones, que tiene sus propios tests en test_plan.py.
CTX = StrategyContext(symbol="ETHUSDT", tf="1h", tick_size=0.01, fee_bps_taker=0.0,
                      fee_bps_maker=0.0, slippage_bps=0.0)
STRAT = get_strategy("trend_pullback_limit")
N_RAMP = 100              # rampa alcista: +0,5 por vela, rango 0,7 (ATR ≈ 0,7)
ARM = N_RAMP              # vela que cae hasta cerca de la EMA 20 sin tocarla
IMPULSE_HIGH = 150.1      # máximo de la rampa (vela 99): nivel de cancelación
H = 3600

Row = tuple[float, float, float, float]


def ramp(n: int = N_RAMP, c: float = 100.0) -> list[Row]:
    rows: list[Row] = []
    for _ in range(n):
        rows.append((c, c + 0.6, c - 0.1, c + 0.5))
        c += 0.5
    return rows


def frame(rows: list[Row]) -> pd.DataFrame:
    o, h, lo, c = (np.round(np.array(x), 2) for x in zip(*rows))
    idx = pd.date_range(T0, periods=len(rows), freq="1h")
    return pd.DataFrame({"open": o, "high": h, "low": lo, "close": c, "volume": 10.0},
                        index=idx)


def ema_last(rows: list[Row], period: int = 20) -> float:
    return float(kit.safe_ema(frame(rows)["close"], period).iat[-1])


def drop(rows: list[Row], low_gap: float, close_gap: float = 0.8) -> Row:
    """Vela que cae desde el último cierre hasta ``EMA20 previa + low_gap``."""
    e, o = ema_last(rows), rows[-1][3]
    return (o, o + 0.05, round(e + low_gap, 2), round(e + close_gap, 2))


def flat(c: float, low: float, n: int) -> list[Row]:
    return [(c, c + 0.1, low, c)] * n


def setup(low_gap: float = 0.5) -> list[Row]:
    rows = ramp()
    return rows + [drop(rows, low_gap)]


def mirror(rows: list[Row], axis: float = 400.0) -> list[Row]:
    return [(axis - o, axis - lo, axis - h, axis - c) for o, h, lo, c in rows]


def at(df: pd.DataFrame, name: str, pos: int) -> float:
    f = prepare_frame(df)
    if name == "atr":
        return kit.at(kit.safe_atr(f, 14), pos)
    return kit.at(kit.safe_ema(f["close"], int(name)), pos)


def at_adx(df: pd.DataFrame, pos: int) -> float:
    return kit.at(kit.safe_adx(prepare_frame(df), 14), pos)


def ts(pos: int) -> int:
    return int(T0.timestamp()) + pos * H


class TestSenal:
    def test_limit_en_la_ema_rapida(self):
        df = frame(setup())
        res = STRAT.analyze(df, None, CTX)
        assert [(s.side, s.bar_time) for s in res.signals] == [("long", ts(ARM))]
        s = res.signals[0]
        a = at(df, "atr", ARM)
        entry = round_price(at(df, "20", ARM), 0.01, "down")
        # la vela de armado no ha tocado el nivel y está a ≤ 1 ATR de él
        assert 0 < (df["low"].iat[ARM] - entry) / a <= 1.0
        stop = round_price(entry - 1.5 * a, 0.01, "down")
        assert s.entry_type == "limit"
        assert s.entry == pytest.approx(entry)
        assert s.stop == pytest.approx(stop)
        assert s.targets == (pytest.approx(round_price(entry + 2 * (entry - stop), 0.01,
                                                       "down")),)
        assert s.signal_time == ts(ARM + 1)
        assert s.expires_at == s.signal_time + 6 * H
        assert s.cancel_if_close_beyond == pytest.approx(IMPULSE_HIGH)
        assert {"pullback", "trend", "limit", "rr_target"} <= set(s.tags)
        assert res.proposal is not None and res.proposal.signal == s
        assert [c.met for c in res.checklist] == [True, True, True, True, True]

    def test_margen_en_atr(self):
        df = frame(setup(low_gap=0.2))
        s = STRAT.analyze(df, {"offset_atr": 0.5}, CTX).signals[0]
        assert s.bar_time == ts(ARM)
        expected = at(df, "20", ARM) - 0.5 * at(df, "atr", ARM)
        assert s.entry == pytest.approx(round_price(expected, 0.01, "down"))

    def test_objetivo_en_el_impulso(self):
        s = STRAT.analyze(frame(setup()), {"target_mode": "impulse"}, CTX).signals[0]
        assert s.targets == (pytest.approx(IMPULSE_HIGH),)
        assert "impulse_target" in s.tags

    def test_corto_espejo(self):
        df_l, df_s = frame(setup()), frame(mirror(setup()))
        long_ = STRAT.analyze(df_l, None, CTX).signals[0]
        res = STRAT.analyze(df_s, None, CTX)
        assert [(s.side, s.bar_time) for s in res.signals] == [("short", ts(ARM))]
        s = res.signals[0]
        assert s.entry_type == "limit"
        assert s.entry == pytest.approx(400 - long_.entry)
        assert s.stop == pytest.approx(400 - long_.stop)
        assert s.targets[0] == pytest.approx(400 - long_.targets[0])
        assert s.cancel_if_close_beyond == pytest.approx(400 - IMPULSE_HIGH)
        assert s.expires_at == long_.expires_at


class TestEpisodios:
    def test_nivel_ya_tocado_no_arma(self):
        """La vela que llega cae por debajo de la EMA: el nivel ya se tocó, no hay orden; y
        seguir cerca sin un impulso nuevo tampoco arma."""
        rows = setup(low_gap=-0.3)
        df = frame(rows + flat(rows[-1][3] + 0.2, rows[-1][3], 4))
        res = STRAT.analyze(df, None, CTX)
        assert res.signals == ()
        assert not next(c for c in res.checklist if c.label.startswith("Impulso")).met

    def test_una_orden_por_episodio(self):
        """La orden caduca sin tocarse; el precio sigue cerca de la EMA sin tocarla y NO se
        re-arma hasta un impulso nuevo, que abre otro episodio."""
        rows = setup()
        c = rows[-1][3]
        rows += flat(c, c - 0.3, 12)          # cerca del nivel, sin tocarlo
        res = STRAT.analyze(frame(rows), None, CTX)
        assert [s.bar_time for s in res.signals] == [ts(ARM)]
        # nuevo impulso (se aleja > 1 ATR) y nueva aproximación: segunda orden
        rows += ramp(12, c)
        second = len(rows)
        rows.append(drop(rows, 0.5))
        res = STRAT.analyze(frame(rows), None, CTX)
        assert [s.bar_time for s in res.signals] == [ts(ARM), ts(second)]

    def test_filtro_adx(self):
        """Tendencia en zigzag (3 velas arriba, 2 abajo): ADX(14) ≈ 54 en la vela de armado."""
        rows: list[Row] = []
        c = 100.0
        for _ in range(24):
            for _ in range(3):
                rows.append((c, c + 0.7, c - 0.1, c + 0.6))
                c += 0.6
            for _ in range(2):
                rows.append((c, c + 0.1, c - 0.5, c - 0.4))
                c -= 0.4
        rows.append(drop(rows, 0.5))
        df = frame(rows)
        assert 40 < at_adx(df, len(rows) - 1) < 60
        assert [s.bar_time for s in STRAT.analyze(df, None, CTX).signals] == [ts(len(rows) - 1)]
        assert STRAT.analyze(df, {"adx_min": 60.0}, CTX).signals == ()

    def test_visible_en_el_catalogo_como_no_validada(self):
        assert not STRAT.experimental and not STRAT.session_based
        assert "trend_pullback_limit" in list_strategies()
        assert STRAT.meta()["validation"] == "not_validated"


class TestEjecucion:
    def _eval(self, rows: list[Row], config: EvalConfig = EvalConfig()):
        df = frame(rows)
        sigs = STRAT.analyze(df, None, CTX).signals
        assert len(sigs) == 1
        return sigs[0], evaluate_signals(sigs, None, CTX, bars=df, config=config).outcomes[0]

    def test_llena_y_sale_en_objetivo(self):
        rows = setup()
        df0 = frame(rows)
        s0 = STRAT.analyze(df0, None, CTX).signals[0]
        c = rows[-1][3]
        rows.append((c, c + 0.1, s0.entry - 0.05, s0.entry + 0.3))   # cruza la entrada
        rows += ramp(8, s0.entry + 0.3)                              # sube hasta el objetivo
        s, out = self._eval(rows)
        assert (out.status, out.exit_reason) == ("closed", "target")
        assert out.entry_time == ts(ARM + 1)
        assert out.entry_price == pytest.approx(s.entry)
        assert out.exit_price == pytest.approx(s.targets[0])
        assert out.r_net == pytest.approx(2.0, abs=0.01)

    def test_caduca_sin_llenar(self):
        rows = setup()
        c = rows[-1][3]
        rows += flat(c, c - 0.3, 8)
        _, out = self._eval(rows)
        assert out.status == "no_fill" and "caducó" in out.note

    def test_cancelada_al_cerrar_sobre_el_impulso(self):
        rows = setup()
        df0 = frame(rows)
        s0 = STRAT.analyze(df0, None, CTX).signals[0]
        c = rows[-1][3]
        rows.append((c, IMPULSE_HIGH + 0.6, c - 0.1, IMPULSE_HIGH + 0.5))  # nueva pierna
        rows.append((IMPULSE_HIGH + 0.5, IMPULSE_HIGH + 0.6, s0.entry - 1.0, s0.entry - 0.5))
        rows += flat(s0.entry - 0.5, s0.entry - 0.8, 5)
        _, out = self._eval(rows)
        assert out.status == "no_fill" and "cancelada" in out.note

    def test_toque_sin_penetracion_no_llena_en_el_modelo_conservador(self):
        rows = setup()
        s0 = STRAT.analyze(frame(rows), None, CTX).signals[0]
        c = rows[-1][3]
        rows.append((c, c + 0.1, s0.entry - 0.01, s0.entry + 0.3))  # cruza por 1 tick
        rows += ramp(8, s0.entry + 0.3)
        _, optimistic = self._eval(rows)
        _, conservative = self._eval(rows, EvalConfig(limit_penetration_bps=1.0))
        assert optimistic.status == "closed"
        assert conservative.status == "no_fill"


class TestDibujo:
    def test_overlays_panel_y_payload(self):
        rows = setup()
        payload = run("trend_pullback_limit", frame(rows), None, CTX)
        json.dumps(payload, allow_nan=False)
        ov = {o["id"]: o for o in payload["overlays"]}
        assert {"ema_fast", "ema_slow", "order_level", "orders", "cancel_levels", "signals",
                "adx"} <= set(ov)
        assert ov["order_level"]["visible"] is False      # sin margen = la propia EMA
        item = ov["orders"]["items"][0]
        assert item["t0"] == ts(ARM) and item["t1"] is None  # orden aún viva
        assert ov["cancel_levels"]["items"][0]["price"] == pytest.approx(IMPULSE_HIGH)
        groups = {p["group"] for p in payload["panel"]}
        assert {"Tendencia", "Régimen", "Setup", "Volatilidad"} <= groups
        assert payload["proposal"] is not None


MARKET = {"entry_mode": "market"}


def two_episodes() -> list[Row]:
    """Primer episodio, 12 velas cerca del nivel sin tocarlo y un impulso nuevo con retroceso."""
    rows = setup()
    c = rows[-1][3]
    rows += flat(c, c - 0.3, 12)
    rows += ramp(12, c)
    rows.append(drop(rows, 0.5))
    return rows


def zigzag() -> list[Row]:
    rows: list[Row] = []
    c = 100.0
    for _ in range(24):
        for _ in range(3):
            rows.append((c, c + 0.7, c - 0.1, c + 0.6))
            c += 0.6
        for _ in range(2):
            rows.append((c, c + 0.1, c - 0.5, c - 0.4))
            c -= 0.4
    rows.append(drop(rows, 0.5))
    return rows


class TestEntryModeLimit:
    def test_parametro_declarado(self):
        spec = next(s for s in STRAT.param_specs if s.name == "entry_mode")
        assert spec.kind == "choice" and spec.default == "limit"
        assert spec.choices == ("limit", "market")
        assert STRAT.resolve(None).get_str("entry_mode") == "limit"
        with pytest.raises(ValueError):
            STRAT.resolve({"entry_mode": "stop"})

    @pytest.mark.parametrize("rows_fn", [setup, lambda: mirror(setup()), two_episodes, zigzag])
    @pytest.mark.parametrize("extra", [{}, {"target_mode": "impulse"}, {"offset_atr": 0.5}])
    def test_limit_explicito_igual_al_por_defecto(self, rows_fn, extra):
        """Regresión: ``entry_mode="limit"`` reproduce exactamente las señales por defecto."""
        df = frame(rows_fn())
        base = STRAT.analyze(df, dict(extra) or None, CTX)
        explicit = STRAT.analyze(df, {**extra, "entry_mode": "limit"}, CTX)
        assert base.signals == explicit.signals
        assert all(s.entry_type == "limit" for s in base.signals)
        assert base.proposal == explicit.proposal
        assert base.checklist == explicit.checklist


class TestEntradaAMercado:
    def test_emite_en_la_vela_de_armado_de_la_variante_limite(self):
        for rows in (setup(), mirror(setup()), two_episodes(), zigzag()):
            df = frame(rows)
            lim = STRAT.analyze(df, None, CTX).signals
            mkt = STRAT.analyze(df, MARKET, CTX).signals
            assert [(s.side, s.bar_time) for s in mkt] == [(s.side, s.bar_time) for s in lim]
            assert all(s.entry_type == "market" for s in mkt)

    def test_entrada_al_cierre_y_stop_estructural(self):
        df = frame(setup())
        s = STRAT.analyze(df, MARKET, CTX).signals[0]
        level = round_price(at(df, "20", ARM), 0.01, "down")
        a = at(df, "atr", ARM)
        assert s.side == "long" and s.bar_time == ts(ARM)
        assert s.entry == pytest.approx(df["close"].iat[ARM])
        # mismo stop estructural que el plan límite: L - 1,5 ATR (no desde el cierre)
        assert s.stop == pytest.approx(round_price(level - 1.5 * a, 0.01, "down"))
        assert s.stop < level < s.entry
        assert (s.signal_time, s.expires_at) == (ts(ARM + 1), ts(ARM + 2))
        assert s.cancel_if_close_beyond is None
        assert {"pullback", "trend", "market", "rr_target"} <= set(s.tags)
        assert "limit" not in s.tags

    def test_objetivo_a_rr_desde_la_entrada_a_mercado(self):
        df = frame(setup())
        s = STRAT.analyze(df, MARKET, CTX).signals[0]
        risk = s.entry - s.stop
        assert s.targets == (pytest.approx(round_price(s.entry + 2 * risk, 0.01, "down")),)
        s3 = STRAT.analyze(df, {**MARKET, "rr": 3.0}, CTX).signals[0]
        assert s3.targets == (pytest.approx(round_price(s.entry + 3 * risk, 0.01, "down")),)

    def test_objetivo_impulso_si_paga_y_si_no_cae_a_rr(self):
        df = frame(setup())
        # R:R mínimo muy alto: el extremo del impulso no lo paga y se usa el R:R fijo
        s = STRAT.analyze(df, {**MARKET, "target_mode": "impulse", "min_rr": 5.0}, CTX).signals[0]
        assert "rr_target" in s.tags
        assert s.targets[0] == pytest.approx(
            round_price(s.entry + 2 * (s.entry - s.stop), 0.01, "down"))
        # con un mínimo bajo, el objetivo es el máximo del impulso
        low = STRAT.analyze(df, {**MARKET, "target_mode": "impulse", "min_rr": 0.5,
                                 "rr": 1.0}, CTX).signals
        assert low and low[0].targets == (pytest.approx(IMPULSE_HIGH),)
        assert "impulse_target" in low[0].tags

    def test_corto_espejo(self):
        long_ = STRAT.analyze(frame(setup()), MARKET, CTX).signals[0]
        res = STRAT.analyze(frame(mirror(setup())), MARKET, CTX)
        assert [(s.side, s.bar_time) for s in res.signals] == [("short", ts(ARM))]
        s = res.signals[0]
        assert s.entry_type == "market" and s.cancel_if_close_beyond is None
        assert s.entry == pytest.approx(400 - long_.entry)
        assert s.stop == pytest.approx(400 - long_.stop)
        assert s.targets[0] == pytest.approx(400 - long_.targets[0])

    def test_una_senal_por_episodio_y_otra_con_impulso_nuevo(self):
        rows = setup()
        c = rows[-1][3]
        rows += flat(c, c - 0.3, 12)          # cerca del nivel, sin tocarlo, sin orden viva
        res = STRAT.analyze(frame(rows), MARKET, CTX)
        assert [s.bar_time for s in res.signals] == [ts(ARM)]
        rows += ramp(12, c)
        second = len(rows)
        rows.append(drop(rows, 0.5))
        res = STRAT.analyze(frame(rows), MARKET, CTX)
        assert [s.bar_time for s in res.signals] == [ts(ARM), ts(second)]

    def test_nivel_ya_tocado_no_arma(self):
        rows = setup(low_gap=-0.3)
        df = frame(rows + flat(rows[-1][3] + 0.2, rows[-1][3], 4))
        res = STRAT.analyze(df, MARKET, CTX)
        assert res.signals == ()
        assert not next(c for c in res.checklist if c.label.startswith("Impulso")).met

    def test_sin_orden_viva_ni_dibujo_de_ordenes(self):
        payload = run("trend_pullback_limit", frame(setup()), MARKET, CTX)
        json.dumps(payload, allow_nan=False)
        ov = {o["id"]: o for o in payload["overlays"]}
        assert ov["orders"]["items"] == [] and ov["cancel_levels"]["items"] == []
        assert len(ov["signals"]["items"]) == 1
        assert payload["proposal"] is not None

    def test_checklist_final_marca_la_entrada(self):
        res = STRAT.analyze(frame(setup()), MARKET, CTX)
        last = res.checklist[-1]
        assert last.label.startswith("Entrada a mercado") and last.met

    def test_ejecucion_entra_en_la_vela_siguiente_y_sale_en_objetivo(self):
        rows = setup()
        s0 = STRAT.analyze(frame(rows), MARKET, CTX).signals[0]
        rows += ramp(30, rows[-1][3])                 # sube hasta el objetivo
        df = frame(rows)
        sigs = STRAT.analyze(df, MARKET, CTX).signals
        assert sigs[0] == s0
        out = evaluate_signals(sigs[:1], None, CTX, bars=df).outcomes[0]
        assert out.status == "closed" and out.exit_reason == "target"
        assert out.entry_time == ts(ARM + 1)
        assert out.r_net == pytest.approx(2.0, abs=0.01)
