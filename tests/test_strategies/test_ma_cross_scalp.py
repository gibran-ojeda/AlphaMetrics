"""ma_cross_scalp: series construidas a mano, comprobación contra la librería y vida de la orden."""
from __future__ import annotations

import hashlib
import json
from functools import lru_cache

import numpy as np
import pandas as pd
import pytest

from strategies import StrategyContext, get_strategy, kit, list_strategies, run
from strategies.base import prepare_frame
from strategies.evaluate import evaluate_signals
from strategies.plan import cost_min_distance, round_price
from strategies.serialize import epoch_seconds
from trend import ma_cross

from .conftest import SCENARIOS, Scenario, build_scenario

T0 = pd.Timestamp("2026-11-03 00:00", tz="UTC")
M = 60
# Costes estándar de Binance (taker 5 pb, maker 2 pb, slippage 1 pb): la oscilación de estas
# series (ATR ≈ 50 pb) deja sitio de sobra al suelo de stop por coste, salvo donde se busca.
CTX = StrategyContext(symbol="XAUUSDT", tf="1m", tick_size=0.01)
FREE = StrategyContext(symbol="XAUUSDT", tf="1m", tick_size=0.01, fee_bps_taker=0.0,
                       fee_bps_maker=0.0, slippage_bps=0.0)
STRAT = get_strategy("ma_cross_scalp")
# Aísla la regla: sin filtro de tendencia, de rango ni de volatilidad.
ISO = {"trend_ema": 0, "chop_max": 100.0, "min_atr_bps": 0.0}
MARKET = {**ISO, "entry_mode": "market"}
STOP = {**ISO, "entry_mode": "stop"}


def candles(closes: np.ndarray, wick: float = 0.15) -> pd.DataFrame:
    prev = np.concatenate([[closes[0]], closes[:-1]])
    high = np.maximum(prev, closes) + wick
    low = np.minimum(prev, closes) - wick
    idx = pd.date_range(T0, periods=len(closes), freq="1min")
    return pd.DataFrame({"open": np.round(prev, 2), "high": np.round(high, 2),
                         "low": np.round(low, 2), "close": np.round(closes, 2),
                         "volume": 10.0}, index=idx)


def wave(n: int = 400, drift: float = 0.06, amp: float = 2.0, base: float = 100.0) -> np.ndarray:
    i = np.arange(n)
    return base + drift * i + amp * np.sin(2 * np.pi * i / 30)


def mirror(df: pd.DataFrame, axis: float = 300.0) -> pd.DataFrame:
    return pd.DataFrame({"open": axis - df["open"], "high": axis - df["low"],
                         "low": axis - df["high"], "close": axis - df["close"],
                         "volume": df["volume"]}, index=df.index)


def pos_of(df: pd.DataFrame, s) -> int:
    return int(df.index.get_loc(pd.Timestamp(s.bar_time, unit="s", tz="UTC")))


def positions(df: pd.DataFrame, res) -> list[tuple[str, int]]:
    return [(s.side, pos_of(df, s)) for s in res.signals]


def cross_bars(df: pd.DataFrame, sign: int) -> list[int]:
    c = df["close"]
    cr = ma_cross(kit.safe_ema(c, 9), kit.safe_ema(c, 21))
    return [int(i) for i in np.flatnonzero((cr == sign).to_numpy())]


def series(df: pd.DataFrame, name: str) -> np.ndarray:
    f = prepare_frame(df)
    if name == "atr":
        return kit.safe_atr(f, 14).to_numpy(dtype=np.float64)
    return kit.safe_ema(f["close"], int(name)).to_numpy(dtype=np.float64)


def key(s) -> tuple:
    return (s.bar_time, s.side, s.entry_type, s.entry, s.stop, s.targets, s.expires_at,
            s.cancel_if_close_beyond)


FIRST = STRAT.first_signal_pos(STRAT.resolve(ISO))


class TestMercado:
    def test_senal_en_cada_cruce(self):
        df = candles(wave())
        res = STRAT.analyze(df, MARKET, CTX)
        assert res.status == "ok"
        longs = [p for side, p in positions(df, res) if side == "long"]
        shorts = [p for side, p in positions(df, res) if side == "short"]
        assert longs == [i for i in cross_bars(df, +1) if i >= FIRST]
        assert shorts == [i for i in cross_bars(df, -1) if i >= FIRST]
        assert len(longs) >= 5 and len(shorts) >= 5

    def test_niveles_a_mercado(self):
        df = candles(wave())
        res = STRAT.analyze(df, MARKET, CTX)
        atr = series(df, "atr")
        for s in res.signals:
            p = pos_of(df, s)
            assert s.entry_type == "market" and s.cancel_if_close_beyond is None
            assert s.entry == pytest.approx(df["close"].iat[p])
            down = "down" if s.side == "long" else "up"
            sign = -1 if s.side == "long" else 1
            assert s.stop == pytest.approx(round_price(s.entry + sign * 1.5 * atr[p], 0.01, down),
                                           abs=0.011)
            assert s.economics.rr == pytest.approx(1.0, abs=0.02)
            assert s.max_hold_bars == 15 and {"ma_cross", "scalp", "market"} <= set(s.tags)

    def test_corto_espejo(self):
        df = candles(wave())
        res = STRAT.analyze(df, MARKET, CTX)
        res_m = STRAT.analyze(mirror(df), MARKET, CTX)
        assert [(("short" if s == "long" else "long"), p) for s, p in positions(df, res)] == \
            positions(mirror(df), res_m)


class TestLimite:
    def test_orden_en_la_ema_rapida_redondeada_hacia_fuera(self):
        df = candles(wave())
        res = STRAT.analyze(df, ISO, CTX)
        ema9, atr = series(df, "9"), series(df, "atr")
        closes = df["close"].to_numpy()
        assert res.signals
        for s in res.signals:
            p = pos_of(df, s)
            long_ = s.side == "long"
            assert s.entry_type == "limit"
            # nivel teórico = EMA rápida de la vela del cruce, redondeada alejándose del precio
            assert s.entry == pytest.approx(round_price(ema9[p], 0.01, "down" if long_ else "up"))
            assert (s.entry <= ema9[p] < closes[p]) if long_ else (s.entry >= ema9[p] > closes[p])
            # cancelación del lado del precio: cierre del cruce ± 1 ATR, más allá de la entrada
            cancel = closes[p] + (atr[p] if long_ else -atr[p])
            assert s.cancel_if_close_beyond == pytest.approx(cancel, abs=0.006)
            assert (s.cancel_if_close_beyond > closes[p] > s.entry) if long_ else \
                (s.cancel_if_close_beyond < closes[p] < s.entry)
            assert s.expires_at == s.signal_time + 3 * M
            stop = round_price(s.entry - 1.5 * atr[p], 0.01, "down") if long_ else \
                round_price(s.entry + 1.5 * atr[p], 0.01, "up")
            assert s.stop == pytest.approx(stop, abs=0.011)
            assert {"ma_cross", "scalp", "limit"} <= set(s.tags)

    def test_solo_cruces_con_la_ema_del_lado_del_retroceso(self):
        df = candles(wave())
        res = STRAT.analyze(df, ISO, CTX)
        ema9, closes = series(df, "9"), df["close"].to_numpy()
        expected = sorted(
            [("long", i) for i in cross_bars(df, +1)
             if i >= FIRST and round_price(ema9[i], 0.01, "down") < closes[i]]
            + [("short", i) for i in cross_bars(df, -1)
               if i >= FIRST and round_price(ema9[i], 0.01, "up") > closes[i]],
            key=lambda x: x[1])
        assert positions(df, res) == expected and len(expected) >= 8

    def test_corto_espejo(self):
        df = candles(wave())
        res = STRAT.analyze(df, ISO, CTX)
        res_m = STRAT.analyze(mirror(df), ISO, CTX)
        assert [(("short" if s == "long" else "long"), p) for s, p in positions(df, res)] == \
            positions(mirror(df), res_m)
        for a, b in zip(res.signals, res_m.signals, strict=True):
            assert b.entry == pytest.approx(300 - a.entry, abs=1e-6)
            assert b.stop == pytest.approx(300 - a.stop, abs=0.011)
            assert b.cancel_if_close_beyond == pytest.approx(300 - a.cancel_if_close_beyond,
                                                             abs=0.011)

    def test_causal_al_truncar(self):
        df = candles(wave())
        for mode in (ISO, MARKET, STOP):
            full = STRAT.analyze(df, mode, CTX).signals
            for k in (150, 233, 301, 377):
                part = STRAT.analyze(df.iloc[:k], mode, CTX).signals
                cutoff = int(df.index[k - 1].timestamp())
                assert [key(s) for s in part] == [key(s) for s in full if s.bar_time <= cutoff]


class TestOrdenViva:
    """Máquina de la orden límite, aislada: cruces puestos a mano en un mercado plano."""

    N = 160

    def _run(self, crosses: list[int], *, expiry: int, fill_at: int | None = None,
             cancel_at: int | None = None):
        closes = np.full(self.N, 100.0)
        if cancel_at is not None:
            closes[cancel_at] = 102.0            # cierra más allá de 100 + 1 ATR
        df = candles(closes)
        if fill_at is not None:
            df.iloc[fill_at, df.columns.get_loc("low")] = 98.9   # cruza la entrada en 99
        frame = prepare_frame(df)
        p = STRAT.resolve({**ISO, "expiry_bars": expiry})
        mask = np.zeros(self.N, dtype=bool)
        mask[crosses] = True
        true = pd.Series(True, index=frame.index)
        conds = {"cross": pd.Series(mask, index=frame.index), "trend": true,
                 "regime": true, "vol": true}
        atr = pd.Series(1.0, index=frame.index)
        entry = np.full(self.N, 99.0)
        r = STRAT._side(frame, p, FREE, "long", conds, atr, entry)
        return [pos_of(df, s) for s in r.signals], r

    def test_no_se_emite_otra_mientras_la_orden_vive(self):
        got, r = self._run([100, 105, 145], expiry=20)
        assert got == [100, 145]                  # la de 105 cae dentro de la vida de la 1.ª
        assert r.ends[int(T0.timestamp()) + 100 * M] == 120   # caduca al cierre de la vela 120
        assert r.pending is not None              # la de 145 sigue viva al final (vela 159)

    def test_la_vela_en_que_termina_tampoco_emite(self):
        assert self._run([100, 120, 121], expiry=20)[0] == [100, 121]

    def test_con_validez_corta_solo_manda_el_enfriamiento(self):
        assert self._run([100, 102, 105], expiry=3)[0] == [100, 105]

    def test_ejecutada_libera_el_lado(self):
        got, r = self._run([100, 105], expiry=20, fill_at=102)
        assert got == [100, 105] and r.ends[int(T0.timestamp()) + 100 * M] == 102

    def test_cancelada_libera_el_lado(self):
        got, r = self._run([100, 105], expiry=20, cancel_at=103)
        assert got == [100, 105] and r.ends[int(T0.timestamp()) + 100 * M] == 103

    def test_en_el_analisis_completo(self):
        """Propiedad sobre una serie real: entre dos órdenes del mismo lado la primera ya
        terminó (cruce del precio, cierre más allá de la cancelación o caducidad) ANTES de
        la vela de la segunda."""
        df = candles(wave(amp=1.2) + np.random.default_rng(3).normal(0, 0.3, 400))
        res = STRAT.analyze(df, {**ISO, "expiry_bars": 20, "cancel_atr": 5.0}, CTX)
        lo, hi, c = (df[k].to_numpy() for k in ("low", "high", "close"))
        pairs = 0
        for side in ("long", "short"):
            sigs = [s for s in res.signals if s.side == side]
            for a, b in zip(sigs, sigs[1:]):
                pa, pb = pos_of(df, a), pos_of(df, b)
                end = next(j for j in range(pa + 1, len(df))
                           if (lo[j] < a.entry if side == "long" else hi[j] > a.entry)
                           or a.closes_beyond(c[j:j + 1])[0] or j >= pa + 20)
                assert end < pb
                pairs += 1
        assert pairs >= 4


class TestFiltros:
    def test_suelo_de_atr_en_pb(self):
        df = candles(wave(n=600))   # el precio sube con ATR casi constante: los pb bajan
        free = STRAT.analyze(df, MARKET, CTX)
        atr, closes = series(df, "atr"), df["close"].to_numpy()
        bps = {pos_of(df, s): atr[pos_of(df, s)] / closes[pos_of(df, s)] * 1e4
               for s in free.signals}
        thr = float(np.median(list(bps.values())))
        gated = STRAT.analyze(df, {**MARKET, "min_atr_bps": thr}, CTX)
        assert positions(df, gated) == [(s.side, p) for s, p in
                                         ((s, pos_of(df, s)) for s in free.signals)
                                         if bps[p] >= thr]
        assert 0 < len(gated.signals) < len(free.signals)
        too_high = STRAT.analyze(df, {**MARKET, "min_atr_bps": max(bps.values()) + 1}, CTX)
        assert too_high.signals == ()
        check = next(c for c in too_high.checklist if c.label.startswith("ATR ≥"))
        assert "pb" in check.detail

    def test_filtro_de_tendencia(self):
        df = candles(wave(n=700))
        ema200, closes = series(df, "200"), df["close"].to_numpy()
        free = STRAT.analyze(df, MARKET, CTX)
        trend = STRAT.analyze(df, {**MARKET, "trend_ema": 200}, CTX)
        expected = [(s.side, p) for s, p in ((s, pos_of(df, s)) for s in free.signals)
                    if np.isfinite(ema200[p])
                    and (closes[p] > ema200[p] if s.side == "long" else closes[p] < ema200[p])]
        assert positions(df, trend) == expected
        assert len(trend.signals) < len(free.signals)
        # sin EMA 200 todavía (primeras 199 velas) no hay señales
        assert all(p >= 199 for _, p in positions(df, trend))

    def test_tendencia_cero_desactiva(self):
        """Con 0 opera los dos lados aunque vayan contra la EMA 200 (que sí los filtraría)."""
        df = candles(wave(n=500))
        ema200, closes = series(df, "200"), df["close"].to_numpy()
        res = STRAT.analyze(df, MARKET, CTX)
        crosses = sorted([("long", i) for i in cross_bars(df, +1) if i >= FIRST]
                         + [("short", i) for i in cross_bars(df, -1) if i >= FIRST],
                         key=lambda x: x[1])
        assert positions(df, res) == crosses
        against = [(side, p) for side, p in crosses if p >= 199
                   and (closes[p] <= ema200[p] if side == "long" else closes[p] >= ema200[p])]
        assert against  # sin el filtro hay señales contra la tendencia larga
        assert any(c.label == "Filtro de tendencia desactivado" and c.met
                   for c in res.checklist)

    def test_choppiness_descarta_cruces_en_rango(self):
        rng = np.random.default_rng(4)
        x = np.zeros(500)
        for i in range(1, 500):
            x[i] = 0.9 * x[i - 1] + rng.normal(0, 0.4)
        df = candles(100.0 + x)
        free = STRAT.analyze(df, MARKET, CTX)
        strict = STRAT.analyze(df, {**MARKET, "chop_max": 40.0}, CTX)
        assert len(free.signals) > len(strict.signals)


class TestCoste:
    def _gold(self) -> pd.DataFrame:
        # oro a 2650 con ATR ≈ 2-3 pb: por debajo del suelo de stop por coste en 3 ATR
        return candles(wave(n=400, drift=0.0, amp=1.0, base=2650.0), wick=0.2)

    def test_rechazo_por_coste_si_no_cabe_en_el_stop_maximo(self):
        df = self._gold()
        res = STRAT.analyze(df, ISO, CTX)
        assert res.signals == () and res.rejected_by_cost > 0
        assert any("comisiones" in n for n in res.notes)
        check = next(c for c in res.checklist if c.label.startswith("El stop mínimo"))
        assert check.met is False

    def test_con_stop_maximo_amplio_el_stop_se_ensancha_por_coste(self):
        df = self._gold()
        res = STRAT.analyze(df, {**ISO, "max_stop_atr": 10.0}, CTX)
        assert res.signals
        need = cost_min_distance(1.0, "long", "limit", CTX.costs, 0.6) * 1e4  # ≈ 13,3 pb
        assert need == pytest.approx(13.32, abs=0.01)
        for s in res.signals:
            assert abs(s.entry - s.stop) / s.entry * 1e4 >= need - 0.05
            assert s.economics.cost_r <= 0.6 + 1e-6
            assert any("comisiones" in w for w in s.warnings)

    def test_mercado_exige_mas_stop_que_limite(self):
        limit = cost_min_distance(1.0, "long", "limit", CTX.costs, 0.6)
        market = cost_min_distance(1.0, "long", "market", CTX.costs, 0.6)
        assert market * 1e4 == pytest.approx(19.98, abs=0.01) and market > limit

    def test_stop_demasiado_lejano_se_descarta(self):
        df = candles(wave())
        assert STRAT.analyze(df, {**MARKET, "atr_mult": 4.0, "max_stop_atr": 2.0},
                             CTX).signals == ()


class TestParametros:
    @pytest.mark.parametrize("bad", [
        {"fast": 30, "slow": 20}, {"fast": 21, "slow": 21},
        {"min_stop_atr": 3.0, "max_stop_atr": 2.0},
        {"trend_ema": 21}, {"trend_ema": 10},
    ])
    def test_incoherentes(self, bad):
        with pytest.raises(ValueError):
            STRAT.resolve(bad)

    def test_defaults_y_catalogo(self):
        p = STRAT.resolve(None)
        assert (p.get_int("fast"), p.get_int("slow"), p.get_int("trend_ema")) == (9, 21, 200)
        assert p.get_str("entry_mode") == "limit" and p.get_float("rr") == 1.0
        assert p.get_float("min_atr_bps") == 5.0 and p.get_float("max_cost_r") == 0.6
        assert STRAT.recommended_tfs == ("1m", "2m", "3m") and STRAT.category == "trend"
        assert not STRAT.experimental and "ma_cross_scalp" in list_strategies()
        meta = STRAT.meta()
        assert meta["evidence"] == "folclore" and meta["validation"] == "not_validated"

    def test_history_bars_cubre_la_ema_larga(self):
        p = STRAT.resolve(None)
        assert STRAT.history_bars(p, 1) >= 3 * 200
        # sin ella manda el ATR asentado, y una EMA lenta larga cuenta también
        assert 140 <= STRAT.history_bars(STRAT.resolve({"trend_ema": 0}), 1) < 200
        assert STRAT.history_bars(STRAT.resolve({"trend_ema": 0, "slow": 120}), 1) >= 6 * 120


class TestPresentacion:
    def test_overlays_panel_y_payload(self):
        df = candles(wave())
        payload = run("ma_cross_scalp", df, ISO, CTX)
        json.dumps(payload, allow_nan=False)
        ov = {o["id"]: o for o in payload["overlays"]}
        assert {"ma_fast", "ma_slow", "trend_ema", "filtered_crosses", "orders",
                "cancel_levels", "signals", "chop", "atr_bps"} <= set(ov)
        assert ov["trend_ema"]["visible"] is False      # trend_ema = 0
        assert ov["orders"]["items"] and ov["cancel_levels"]["items"]
        assert [p["id"] for p in payload["panes"]] == ["regime"]
        assert {"Medias", "Filtros", "Costes", "Setup"} <= {p["group"] for p in payload["panel"]}
        assert any("comisiones" in n for n in payload["meta"]["notes"])
        assert payload["stats"]["counts"]["signals"] == len(payload["signals"])

    def test_modo_mercado_sin_segmentos_de_orden(self):
        payload = run("ma_cross_scalp", candles(wave()), MARKET, CTX)
        ov = {o["id"]: o for o in payload["overlays"]}
        assert ov["orders"]["items"] == [] and ov["cancel_levels"]["items"] == []
        assert payload["signals"] and all(s["entry_type"] == "market"
                                          for s in payload["signals"])

    def test_cruces_descartados_se_marcan(self):
        df = candles(wave())
        payload = run("ma_cross_scalp", df, {**ISO, "min_atr_bps": 99.0}, CTX)
        ov = {o["id"]: o for o in payload["overlays"]}
        assert payload["signals"] == []
        assert len(ov["filtered_crosses"]["items"]) > 0
        assert all(it["role"] == "muted" for it in ov["filtered_crosses"]["items"])

    def test_modo_stop_segmentos_panel_y_checklist(self):
        df = candles(wave())
        sig = STRAT.analyze(df, STOP, CTX).signals[3]
        payload = run("ma_cross_scalp", df.iloc[: pos_of(df, sig) + 1], STOP, CTX)
        json.dumps(payload, allow_nan=False)
        ov = {o["id"]: o for o in payload["overlays"]}
        assert ov["orders"]["label"] == "Órdenes stop (ruptura)"
        assert ov["orders"]["items"] and ov["cancel_levels"]["items"]
        assert {it["label"] for it in ov["orders"]["items"]} <= {"Stop compra", "Stop venta"}
        assert ov["orders"]["items"][-1]["t1"] is None          # la última sigue viva
        word = "compra" if sig.side == "long" else "venta"
        setup = [p for p in payload["panel"] if p["group"] == "Setup"]
        assert len(setup) == 1 and setup[0]["label"] == f"Orden {word} stop"
        assert setup[0]["value"] == pytest.approx(sig.entry)
        check = payload["checklist"][-1]
        assert check["label"].startswith("Sin orden stop viva") and check["met"] is False
        assert any("entrada stop, taker" in n for n in payload["meta"]["notes"])


class TestStop:
    """Entrada por ruptura: orden stop un tick más allá del extremo de la vela del cruce."""

    def test_disparo_un_tick_mas_alla_del_extremo(self):
        df = candles(wave())
        res = STRAT.analyze(df, STOP, CTX)
        ema21, atr = series(df, "21"), series(df, "atr")
        hi, lo, c = (df[k].to_numpy() for k in ("high", "low", "close"))
        expected = sorted([("long", i) for i in cross_bars(df, +1) if i >= FIRST]
                          + [("short", i) for i in cross_bars(df, -1) if i >= FIRST],
                          key=lambda x: x[1])
        assert positions(df, res) == expected and len(expected) >= 8
        for s in res.signals:
            p = pos_of(df, s)
            long_ = s.side == "long"
            assert s.entry_type == "stop" and {"ma_cross", "scalp", "stop"} <= set(s.tags)
            if long_:
                assert s.entry == pytest.approx(round_price(hi[p] + 0.01, 0.01, "up"))
                assert s.entry > hi[p]
            else:
                assert s.entry == pytest.approx(round_price(lo[p] - 0.01, 0.01, "down"))
                assert s.entry < lo[p]
            assert s.expires_at == s.signal_time + 3 * M and s.max_hold_bars == 15
            # stop y objetivo medidos desde el precio de disparo, no desde el cierre
            stop = round_price(s.entry - 1.5 * atr[p], 0.01, "down") if long_ else \
                round_price(s.entry + 1.5 * atr[p], 0.01, "up")
            assert s.stop == pytest.approx(stop, abs=0.011)
            assert s.economics.rr == pytest.approx(1.0, abs=0.02)
            # cancelación: EMA lenta de la vela del cruce, detrás del cierre y de la entrada
            assert s.cancel_if_close_beyond == pytest.approx(round_price(ema21[p], 0.01,
                                                                         "nearest"))
            assert (s.cancel_if_close_beyond < c[p] < s.entry) if long_ else \
                (s.cancel_if_close_beyond > c[p] > s.entry)

    def test_redondeo_al_tick_alejandose_del_precio(self):
        tick = 0.05
        ctx = StrategyContext(symbol="XAUUSDT", tf="1m", tick_size=tick)
        df = candles(wave())
        res = STRAT.analyze(df, STOP, ctx)
        hi, lo = df["high"].to_numpy(), df["low"].to_numpy()
        off_grid = 0
        assert res.signals
        for s in res.signals:
            p = pos_of(df, s)
            long_ = s.side == "long"
            raw = hi[p] + tick if long_ else lo[p] - tick
            assert s.entry == pytest.approx(round_price(raw, tick, "up" if long_ else "down"))
            assert abs(s.entry / tick - round(s.entry / tick)) < 1e-6
            assert (s.entry >= raw - 1e-9) if long_ else (s.entry <= raw + 1e-9)
            off_grid += abs(raw / tick - round(raw / tick)) > 1e-6
        assert off_grid > 0  # hay disparos que de verdad se redondean

    def test_corto_espejo(self):
        df = candles(wave())
        res = STRAT.analyze(df, STOP, CTX)
        res_m = STRAT.analyze(mirror(df), STOP, CTX)
        assert [(("short" if s == "long" else "long"), p) for s, p in positions(df, res)] == \
            positions(mirror(df), res_m)
        for a, b in zip(res.signals, res_m.signals, strict=True):
            assert b.entry == pytest.approx(300 - a.entry, abs=1e-6)
            assert b.stop == pytest.approx(300 - a.stop, abs=0.011)
            assert b.cancel_if_close_beyond == pytest.approx(300 - a.cancel_if_close_beyond,
                                                             abs=0.011)

    def test_en_el_analisis_completo(self):
        """Entre dos órdenes stop del mismo lado la primera ya terminó (toque del disparo,
        cierre al otro lado de la EMA lenta o caducidad) ANTES de la vela de la segunda."""
        df = candles(wave(amp=1.2) + np.random.default_rng(3).normal(0, 0.3, 400))
        res = STRAT.analyze(df, {**STOP, "expiry_bars": 20}, CTX)
        lo, hi, c = (df[k].to_numpy() for k in ("low", "high", "close"))
        pairs = 0
        for side in ("long", "short"):
            sigs = [s for s in res.signals if s.side == side]
            for a, b in zip(sigs, sigs[1:]):
                pa, pb = pos_of(df, a), pos_of(df, b)
                end = next(j for j in range(pa + 1, len(df))
                           if (hi[j] >= a.entry if side == "long" else lo[j] <= a.entry)
                           or a.closes_beyond(c[j:j + 1])[0] or j >= pa + 20)
                assert end < pb
                pairs += 1
        assert pairs >= 4

    def test_la_simulacion_entra_en_el_disparo_o_peor(self):
        df = candles(wave())
        res = STRAT.analyze(df, STOP, CTX)
        ev = evaluate_signals(res.signals, None, CTX, bars=df)
        closed = 0
        for s, o in zip(res.signals, ev.outcomes, strict=True):
            if o.status != "closed":
                continue
            closed += 1
            assert o.entry_price is not None
            # toque del disparo -> precio de disparo; hueco -> apertura (peor)
            assert (o.entry_price >= s.entry) if s.side == "long" else (o.entry_price <= s.entry)
        assert closed > 0


class TestOrdenStopViva:
    """Máquina de la orden stop, aislada: cruces puestos a mano en un mercado plano en 100
    (máximos 100.15, mínimos 99.85), disparo en 100.5 (largos) / 99.5 (cortos)."""

    N = 160

    def _run(self, crosses: list[int], *, expiry: int = 20, side: str = "long",
             touch: float | None = None, touch_at: int | None = None,
             cancel_at: int | None = None, slow: float | None = None):
        long_ = side == "long"
        closes = np.full(self.N, 100.0)
        if cancel_at is not None:
            closes[cancel_at] = 99.0 if long_ else 101.0  # al otro lado de la EMA lenta
        df = candles(closes)
        if touch_at is not None:
            df.iloc[touch_at, df.columns.get_loc("high" if long_ else "low")] = touch
        frame = prepare_frame(df)
        p = STRAT.resolve({**STOP, "expiry_bars": expiry})
        mask = np.zeros(self.N, dtype=bool)
        mask[crosses] = True
        true = pd.Series(True, index=frame.index)
        conds = {"cross": pd.Series(mask, index=frame.index), "trend": true,
                 "regime": true, "vol": true}
        atr = pd.Series(1.0, index=frame.index)
        entry = np.full(self.N, 100.5 if long_ else 99.5)
        if slow is None:
            slow = 99.5 if long_ else 100.5
        slow_a = None if np.isnan(slow) else np.full(self.N, slow)
        r = STRAT._side(frame, p, FREE, side, conds, atr, entry, slow=slow_a)
        return [pos_of(df, s) for s in r.signals], r

    T100 = int(T0.timestamp()) + 100 * M

    def test_no_se_emite_otra_mientras_la_orden_vive(self):
        got, r = self._run([100, 105, 145])
        assert got == [100, 145]
        assert r.ends[self.T100] == 120             # caduca al cierre de la vela 120
        assert r.pending is not None and r.pending.entry_type == "stop"

    def test_caducidad(self):
        got, r = self._run([100, 104, 106], expiry=5)
        assert got == [100, 106] and r.ends[self.T100] == 105
        assert r.signals[0].expires_at == r.signals[0].signal_time + 5 * M

    @pytest.mark.parametrize("side", ["long", "short"])
    def test_se_dispara_al_tocar(self, side):
        level = 100.5 if side == "long" else 99.5
        got, r = self._run([100, 105], side=side, touch=level, touch_at=102)
        assert got == [100, 105] and r.ends[self.T100] == 102

    @pytest.mark.parametrize("side", ["long", "short"])
    def test_sin_tocar_no_se_dispara(self, side):
        near = 100.49 if side == "long" else 99.51
        got, r = self._run([100, 105], side=side, touch=near, touch_at=102)
        assert got == [100] and r.ends[self.T100] == 120

    @pytest.mark.parametrize("side", ["long", "short"])
    def test_cancelada_al_cerrar_al_otro_lado_de_la_ema_lenta(self, side):
        got, r = self._run([100, 105], side=side, cancel_at=103)
        assert got == [100, 105] and r.ends[self.T100] == 103
        assert r.signals[0].cancel_if_close_beyond == (99.5 if side == "long" else 100.5)

    def test_sin_ema_lenta_solo_caduca(self):
        got, r = self._run([100, 105], cancel_at=103, slow=float("nan"))
        assert got == [100] and r.ends[self.T100] == 120
        assert r.signals[0].cancel_if_close_beyond is None

    def test_ema_lenta_del_lado_del_precio_no_cancela(self):
        # un nivel por encima de la compra stop se leería como cancelación del lado del precio
        got, r = self._run([100, 105], slow=101.0)
        assert r.signals[0].cancel_if_close_beyond is None and got == [100]


class TestCosteStop:
    def _gold(self) -> pd.DataFrame:
        return candles(wave(n=400, drift=0.0, amp=1.0, base=2650.0), wick=0.2)

    def test_la_entrada_stop_paga_taker(self):
        assert CTX.costs.entry_bps("stop") == CTX.costs.entry_bps("market") == 6.0
        stop = cost_min_distance(1.0, "long", "stop", CTX.costs, 0.6)
        assert stop == cost_min_distance(1.0, "long", "market", CTX.costs, 0.6)
        assert stop * 1e4 == pytest.approx(19.98, abs=0.01)

    def test_rechazo_por_coste_si_no_cabe_en_el_stop_maximo(self):
        res = STRAT.analyze(self._gold(), STOP, CTX)
        assert res.signals == () and res.rejected_by_cost > 0
        assert any("entrada stop, taker" in n and "20.0 pb" in n for n in res.notes)
        check = next(c for c in res.checklist if c.label.startswith("El stop mínimo"))
        assert check.met is False

    def test_con_stop_maximo_amplio_el_stop_se_ensancha_por_coste(self):
        res = STRAT.analyze(self._gold(), {**STOP, "max_stop_atr": 10.0}, CTX)
        assert res.signals
        need = cost_min_distance(1.0, "long", "stop", CTX.costs, 0.6) * 1e4
        for s in res.signals:
            assert s.entry_type == "stop"
            assert abs(s.entry - s.stop) / s.entry * 1e4 >= need - 0.05
            assert s.economics.cost_r <= 0.6 + 1e-6
            assert any("comisiones" in w for w in s.warnings)


class TestContratoStop:
    """Las propiedades de la batería de contrato (que corre con los parámetros por defecto)
    también con ``entry_mode = stop``."""

    PARAMS = {"entry_mode": "stop"}

    def test_prefijos_niveles_json_y_evaluacion(self, scenario: Scenario):
        full = STRAT.analyze(scenario.df, self.PARAMS, scenario.ctx)
        assert full.status == "ok" and full.problems() == []
        assert full.signals and all(s.entry_type == "stop" for s in full.signals)
        sigs = full.to_dict()["signals"]
        n = len(scenario.df)
        for frac in (0.45, 0.6, 0.8, 0.95):
            sub, ctx = scenario.prefix(int(n * frac))
            part = STRAT.analyze(sub, self.PARAMS, ctx)
            cutoff = int(epoch_seconds(sub.index[-1:])[0]) + ctx.tf_seconds
            assert part.to_dict()["signals"] == [s for s in sigs if s["signal_time"] <= cutoff]
        json.dumps(run("ma_cross_scalp", scenario.df, self.PARAMS, scenario.ctx),
                   allow_nan=False)
        ev = evaluate_signals(full.signals, scenario.base_1m, scenario.ctx, bars=scenario.df)
        assert ev.counts["signals"] == len(full.signals)


class TestParametrosStop:
    def test_opcion_en_el_formulario(self):
        spec = next(s for s in STRAT.param_specs if s.name == "entry_mode")
        assert spec.default == "limit" and spec.choices == ("limit", "market", "stop")
        assert len(spec.choice_labels) == 3 and "Stop" in spec.choice_labels[2]
        meta = next(p for p in STRAT.meta()["params"] if p["name"] == "entry_mode")
        assert meta["choices"] == ["limit", "market", "stop"]
        assert STRAT.resolve({"entry_mode": "stop"}).get_str("entry_mode") == "stop"
        with pytest.raises(ValueError):
            STRAT.resolve({"entry_mode": "trailing"})


# --------------------------------------------------------------------------- regresión
# Huella de limit / market calculada con el código ANTERIOR a la entrada stop (2c99c36):
# nº de señales y sha256 (16 hex) de las señales en crudo (id, precios, stops, objetivos,
# caducidad, cancelación, textos) y del payload completo de ``analyze`` (overlays, panel,
# checklist, notas). Añadir ``stop`` no puede cambiar ni un bit de esos modos.
REGRESSION: dict[str, tuple[int, str]] = {
    "onda/limite": (22, "1eea86b97917792f"),
    "onda/mercado": (22, "82f84418e44e69f4"),
    "onda_ruido/limite_larga": (23, "f96097cfd59f4277"),
    "onda_700/mercado_tendencia": (17, "916d17e4eb0a0ba7"),
    "oro/limite_coste": (0, "5f0f68290cf14f70"),
    "oro/limite_stop_amplio": (21, "ccf46bc778c27a8e"),
    "oro/mercado_stop_amplio": (21, "663cf3c31b85d3b1"),
    "tendencia/defecto": (6, "206e0d6ef79b858f"),
    "tendencia/mercado": (6, "70517baeab4baf33"),
    "tendencia/limite_iso": (24, "f0cf75566b76df1d"),
    "rango/defecto": (17, "961543ba81b61b73"),
    "rango/mercado": (17, "a0fc139969942c9b"),
    "rango/limite_iso": (53, "87b27cf3e42e975e"),
    "sesiones_3m/defecto": (20, "c7de50a98de3d5b0"),
    "sesiones_3m/mercado": (20, "332a1089c260c586"),
    "sesiones_3m/limite_iso": (63, "5b94c757597e4782"),
    "metal_hueco/defecto": (49, "cb570093c4ac3042"),
    "metal_hueco/mercado": (49, "b799a18f2431eec1"),
    "metal_hueco/limite_iso": (165, "97a7df39fdf1d1f8"),
}
# ``Strategy.version`` (parámetros efectivos + code_rev) de esos modos, también de antes.
VERSIONS = {"defecto": (None, "4d9da30f8afa"), "mercado_iso": (MARKET, "3c95489f256e"),
            "limite_iso": (ISO, "f7282d796ac5"),
            "mercado": ({"entry_mode": "market"}, "6bfb319156a0")}


def fingerprint(res) -> tuple[int, str]:
    raw = [[s.id, s.side, s.entry_type, s.entry, s.stop, list(s.targets), s.expires_at,
            s.max_hold_bars, s.cancel_if_close_beyond, s.viable, s.reason, s.invalidation,
            list(s.tags), list(s.warnings)] for s in res.signals]
    blob = json.dumps({"raw": raw, "payload": res.to_dict()}, sort_keys=True, allow_nan=False)
    return len(res.signals), hashlib.sha256(blob.encode()).hexdigest()[:16]


@lru_cache(maxsize=1)
def regression_cases() -> dict:
    noisy = candles(wave(amp=1.2) + np.random.default_rng(3).normal(0, 0.3, 400))
    gold = candles(wave(n=400, drift=0.0, amp=1.0, base=2650.0), wick=0.2)
    cases = {
        "onda/limite": (candles(wave()), ISO, CTX),
        "onda/mercado": (candles(wave()), MARKET, CTX),
        "onda_ruido/limite_larga": (noisy, {**ISO, "expiry_bars": 20, "cancel_atr": 5.0}, CTX),
        "onda_700/mercado_tendencia": (candles(wave(n=700)), {**MARKET, "trend_ema": 200}, CTX),
        "oro/limite_coste": (gold, ISO, CTX),
        "oro/limite_stop_amplio": (gold, {**ISO, "max_stop_atr": 10.0}, CTX),
        "oro/mercado_stop_amplio": (gold, {**MARKET, "max_stop_atr": 10.0}, CTX),
    }
    for name in SCENARIOS:
        sc = build_scenario(name)
        cases[f"{name}/defecto"] = (sc.df, None, sc.ctx)
        cases[f"{name}/mercado"] = (sc.df, {"entry_mode": "market"}, sc.ctx)
        cases[f"{name}/limite_iso"] = (sc.df, ISO, sc.ctx)
    return cases


class TestRegresionLimiteYMercado:
    @pytest.mark.parametrize("case", sorted(REGRESSION))
    def test_senales_y_payload_identicos(self, case):
        df, params, ctx = regression_cases()[case]
        assert fingerprint(STRAT.analyze(df, params, ctx)) == REGRESSION[case]

    def test_casos_cubiertos(self):
        assert set(regression_cases()) == set(REGRESSION)
        assert sum(n for n, _ in REGRESSION.values()) > 500

    @pytest.mark.parametrize("name", sorted(VERSIONS))
    def test_version_sin_cambios(self, name):
        params, version = VERSIONS[name]
        assert STRAT.version(params) == version
