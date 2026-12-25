"""ma_cross_trend: ma_cross_fast con filtro de tendencia (EMA 200) y ADX como filtro de rango."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from strategies import (
    StrategyContext,
    catalog,
    get_strategy,
    list_strategies,
    run,
)
from strategies.library.ma_cross_trend import ADX_PERIOD
from trend import ema
from volatility import adx as adx_fn

T0 = pd.Timestamp("2026-11-03 00:00", tz="UTC")
CTX = StrategyContext(symbol="ETHUSDT", tf="1h", tick_size=0.01)
PARENT = get_strategy("ma_cross_fast")
TREND = get_strategy("ma_cross_trend")
# Aísla la regla: sin filtro de rango ni de volatilidad (como test_ma_cross_fast_ny).
ISO = {"range_filter": "er", "er_min": 0.0, "vol_min_pct": 0.0}
#: params_version por defecto (el mismo valor fijado en test_book_exit.PINNED)
PARENT_VERSION = "64c6b1384610"
NY_VERSION = "1a90d6d721a5"
#: params_version por defecto de ma_cross_trend (cambia solo si cambian params o code_rev)
TREND_VERSION = "41f04561fec6"
NEW_PARAMS = {"trend_ma", "adx_min"}


def candles(closes: np.ndarray, freq: str = "1h", wick: float = 0.3) -> pd.DataFrame:
    prev = np.concatenate([[closes[0]], closes[:-1]])
    high = np.maximum(prev, closes) + wick
    low = np.minimum(prev, closes) - wick
    idx = pd.date_range(T0, periods=len(closes), freq=freq)
    return pd.DataFrame({"open": np.round(prev, 2), "high": np.round(high, 2),
                         "low": np.round(low, 2), "close": np.round(closes, 2),
                         "volume": 10.0}, index=idx)


def wave(n: int = 800, drift: float = 0.0, amp: float = 2.0, period: int = 30,
         base: float = 300.0) -> np.ndarray:
    i = np.arange(n)
    return base + drift * i + amp * np.sin(2 * np.pi * i / period)


def walk(n: int = 1500, seed: int = 0) -> pd.DataFrame:
    """Paseo aleatorio con tramos de tendencia (como test_book_exit.walk)."""
    rng = np.random.default_rng(seed)
    drift = np.repeat(rng.choice([-0.15, 0.0, 0.15], size=n // 40 + 1), 40)[:n]
    return candles(100.0 + np.cumsum(drift + rng.normal(0.0, 0.4, n)))


def full_keys(res) -> list[tuple]:
    return [(s.bar_time, s.signal_time, s.side, s.entry, s.stop, tuple(s.targets),
             s.max_hold_bars) for s in res.signals]


def pos_of(df: pd.DataFrame, bar_time: int) -> int:
    return int(df.index.get_loc(pd.Timestamp(bar_time, unit="s", tz="UTC")))


class TestRegistro:
    def test_visible_en_el_catalogo(self) -> None:
        assert TREND.experimental is False
        assert "ma_cross_trend" in list_strategies()
        assert "ma_cross_trend" in {i["id"] for i in catalog()}
        assert type(TREND).__name__ == "MaCrossTrend"

    def test_metadatos(self) -> None:
        meta = TREND.meta()
        assert meta["id"] == "ma_cross_trend"
        assert meta["name"] == "Cruce de medias con filtro de tendencia"
        assert meta["category"] == "trend"
        assert meta["recommended_tfs"] == ["1h", "2h"]
        assert meta["evidence"] == "folclore"
        assert "EMA 200" in meta["evidence_note"] and "ADX" in meta["evidence_note"]
        assert meta["validation"] == "not_validated"
        json.dumps(meta, allow_nan=False)

    def test_el_padre_no_cambia(self) -> None:
        assert PARENT.recommended_tfs == ("5m", "15m", "30m")
        assert not PARENT.experimental
        assert not NEW_PARAMS & {s.name for s in PARENT.param_specs}
        rf = next(s for s in PARENT.param_specs if s.name == "range_filter")
        assert rf.choices == ("chop", "er")


class TestParametros:
    def test_hereda_los_del_padre_sin_cambiar_defaults(self) -> None:
        padre, hijo = PARENT.resolve(None), TREND.resolve(None)
        assert set(hijo) == set(padre) | NEW_PARAMS
        for spec in PARENT.param_specs:
            assert hijo[spec.name] == padre[spec.name], spec.name
        specs = {s.name: s for s in TREND.param_specs}
        for spec in PARENT.param_specs:
            if spec.name != "range_filter":
                assert specs[spec.name] == spec, spec.name

    def test_parametros_nuevos(self) -> None:
        specs = {s.name: s for s in TREND.param_specs}
        tm, am, rf = specs["trend_ma"], specs["adx_min"], specs["range_filter"]
        assert (tm.kind, tm.default, tm.min, tm.max, tm.group, tm.advanced) == (
            "int", 200, 0, 400, "Filtros", False)
        assert (am.kind, am.default, am.min, am.max, am.step, am.group, am.advanced) == (
            "float", 25.0, 0.0, 60.0, 1.0, "Filtros", True)
        assert rf.default == "chop" and rf.choices == ("chop", "er", "adx")
        assert "ADX (fuerza de tendencia)" in rf.choice_labels

    @pytest.mark.parametrize("raw", [{"trend_ma": -1}, {"trend_ma": 401}, {"adx_min": 61},
                                     {"adx_min": -1}, {"range_filter": "rsi"}])
    def test_valores_invalidos(self, raw) -> None:
        with pytest.raises(ValueError):
            TREND.resolve(raw)

    def test_validaciones_del_padre_siguen_vigentes(self) -> None:
        with pytest.raises(ValueError, match="rápida debe ser menor"):
            TREND.resolve({"fast": 30, "slow": 20})
        with pytest.raises(ValueError, match="stop mínimo"):
            TREND.resolve({"min_stop_atr": 2.0, "max_stop_atr": 1.0})

    def test_el_padre_rechaza_los_nuevos(self) -> None:
        with pytest.raises(ValueError):
            PARENT.resolve({"trend_ma": 200})
        with pytest.raises(ValueError):
            PARENT.resolve({"range_filter": "adx"})

    def test_calentamiento(self) -> None:
        p = TREND.resolve
        assert TREND.warmup_bars(p(None)) == 202  # EMA 200 (semilla SMA) + 2
        assert TREND.warmup_bars(p({"trend_ma": 0})) == PARENT.warmup_bars(PARENT.resolve(None))
        assert TREND.warmup_bars(p({"trend_ma": 0, "range_filter": "adx"})) == \
            PARENT.warmup_bars(PARENT.resolve(None))
        assert TREND.warmup_bars(p({"trend_ma": 0, "slow": 60})) == \
            PARENT.warmup_bars(PARENT.resolve({"slow": 60}))
        assert TREND.warmup_bars(p({"trend_ma": 400})) == 402


class TestEquivalencia:
    """trend_ma = 0 y filtro chop / er: exactamente las señales de ma_cross_fast."""

    @pytest.mark.parametrize("seed", [0, 1, 2, 3])
    def test_defaults_sin_tendencia(self, seed) -> None:
        df = walk(seed=seed)
        padre = PARENT.analyze(df, None, CTX)
        hijo = TREND.analyze(df, {"trend_ma": 0}, CTX)
        assert padre.status == hijo.status == "ok"
        assert padre.signals  # el escenario produce señales
        assert full_keys(hijo) == full_keys(padre)

    @pytest.mark.parametrize("extra", [
        ISO,
        {"range_filter": "er", "er_min": 0.4},
        {"ma_type": "hma", "stop_mode": "nearest", "rr": 2.5},
        {"ma_type": "kama", "vol_min_pct": 50.0, "chop_max": 60.0},
    ])
    def test_otros_parametros_sin_tendencia(self, extra) -> None:
        df = walk(seed=7)
        padre = PARENT.analyze(df, extra, CTX)
        hijo = TREND.analyze(df, {**extra, "trend_ma": 0}, CTX)
        assert full_keys(hijo) == full_keys(padre)

    def test_onda(self) -> None:
        df = candles(wave(drift=0.01))
        padre = PARENT.analyze(df, ISO, CTX)
        hijo = TREND.analyze(df, {**ISO, "trend_ma": 0}, CTX)
        assert padre.signals and full_keys(hijo) == full_keys(padre)


class TestFiltroDeTendencia:
    def test_en_bajada_no_hay_largos(self) -> None:
        # bajada sostenida: el precio vive bajo la EMA 200; los cruces al alza son rebotes
        df = candles(wave(drift=-0.05))
        sin = TREND.analyze(df, {**ISO, "trend_ma": 0}, CTX)
        con = TREND.analyze(df, ISO, CTX)
        assert {s.side for s in sin.signals} == {"long", "short"}
        assert con.signals and {s.side for s in con.signals} == {"short"}

    def test_en_subida_no_hay_cortos(self) -> None:
        df = candles(wave(drift=0.05, base=100.0))
        sin = TREND.analyze(df, {**ISO, "trend_ma": 0}, CTX)
        con = TREND.analyze(df, ISO, CTX)
        assert {s.side for s in sin.signals} == {"long", "short"}
        assert con.signals and {s.side for s in con.signals} == {"long"}

    def test_cruce_alcista_bajo_y_sobre_la_ema(self) -> None:
        # 400 velas de bajada y un rebote en V: el primer cruce al alza llega con el precio
        # aún bajo la EMA 200 (sin largo); tras 200 velas de subida, un retroceso y otro
        # cruce al alza ya sobre la EMA (largo).
        down = 300.0 - 0.3 * np.arange(400)
        up = down[-1] + 0.3 * np.arange(1, 241)
        dip = up[-1] - 0.6 * np.arange(1, 16)
        rec = dip[-1] + 0.6 * np.arange(1, 41)
        df = candles(np.concatenate([down, up, dip, rec]))
        e = ema(df["close"], 200)
        sin = [s for s in TREND.analyze(df, {**ISO, "trend_ma": 0}, CTX).signals
               if s.side == "long"]
        con = [s for s in TREND.analyze(df, ISO, CTX).signals if s.side == "long"]
        below = [s for s in sin if df["close"].iat[pos_of(df, s.bar_time)]
                 < e.iat[pos_of(df, s.bar_time)]]
        above = [s for s in sin if df["close"].iat[pos_of(df, s.bar_time)]
                 > e.iat[pos_of(df, s.bar_time)]]
        assert below and above  # el escenario cubre los dos casos
        assert [s.bar_time for s in con] == [s.bar_time for s in above]

    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_cada_senal_a_favor_de_la_ema(self, seed) -> None:
        df = walk(seed=seed)
        for trend_ma in (50, 200):
            res = TREND.analyze(df, {"trend_ma": trend_ma}, CTX)
            e = ema(df["close"], trend_ma)
            for s in res.signals:
                i = pos_of(df, s.bar_time)
                c = df["close"].iat[i]
                assert (c > e.iat[i]) if s.side == "long" else (c < e.iat[i])

    def test_no_hay_senales_antes_de_la_ema(self) -> None:
        df = walk(seed=1)
        res = TREND.analyze(df, None, CTX)
        assert all(pos_of(df, s.bar_time) >= 201 for s in res.signals)

    def test_niveles_iguales_a_los_del_padre(self) -> None:
        df = walk(seed=2)
        params = {**ISO, "rr": 2.5, "stop_mode": "nearest", "max_stop_atr": 6.0}
        padre = {(s.bar_time, s.side): s for s in PARENT.analyze(df, params, CTX).signals}
        hijo = TREND.analyze(df, {**params, "trend_ma": 100}, CTX).signals
        assert hijo
        for s in hijo:
            ref = padre.get((s.bar_time, s.side))
            if ref is not None:  # el enfriamiento puede desplazar alguna
                assert (s.entry, s.stop, s.targets) == (ref.entry, ref.stop, ref.targets)


class TestFiltroAdx:
    def test_adx_alto_no_deja_senales(self) -> None:
        df = walk(seed=0)
        res = TREND.analyze(df, {"range_filter": "adx", "adx_min": 60.0, "trend_ma": 0}, CTX)
        assert res.status == "ok" and res.signals == ()

    def test_adx_cero_equivale_a_sin_filtro_de_rango(self) -> None:
        df = walk(seed=3)
        sin = TREND.analyze(df, {**ISO, "trend_ma": 0}, CTX)
        adx0 = TREND.analyze(df, {"range_filter": "adx", "adx_min": 0.0, "vol_min_pct": 0.0,
                                  "trend_ma": 0}, CTX)
        assert sin.signals and full_keys(adx0) == full_keys(sin)

    @pytest.mark.parametrize("seed", [0, 4])
    def test_cada_senal_con_adx_sobre_el_minimo(self, seed) -> None:
        df = walk(seed=seed)
        a = adx_fn(df["high"], df["low"], df["close"], ADX_PERIOD).adx
        counts = []
        for adx_min in (0.0, 20.0, 25.0, 35.0):
            res = TREND.analyze(df, {"range_filter": "adx", "adx_min": adx_min,
                                     "trend_ma": 0}, CTX)
            counts.append(len(res.signals))
            for s in res.signals:
                assert a.iat[pos_of(df, s.bar_time)] >= adx_min
        assert counts[0] > 0 and counts[-1] < counts[0]

    def test_presentacion_con_adx(self) -> None:
        df = walk(seed=0)
        res = TREND.analyze(df, {"range_filter": "adx"}, CTX)
        ov = {o.id: o for o in res.overlays}
        assert ov["adx"].pane == "regime" and ov["adx"].role == "primary"
        assert ov["er"].visible is False and ov["chop"].visible is False
        pane = res.panes[0]
        assert pane.title.startswith("Régimen") and pane.fixed_range == (0, 100)
        assert any(r.label == "ADX mín." and r.value == 25.0 for r in pane.ref_lines)
        assert any(c.label == "ADX(14) ≥ 25" for c in res.checklist)
        assert any(it.label == "ADX(14)" and it.group == "Régimen" for it in res.panel)


class TestPresentacion:
    def test_con_tendencia(self) -> None:
        df = walk(seed=0)
        res = TREND.analyze(df, None, CTX)
        ov = {o.id: o for o in res.overlays}
        assert ov["trend_ma"].label == "EMA 200 (tendencia)" and ov["trend_ma"].pane == "price"
        assert "adx" not in ov
        labels = [c.label for c in res.checklist]
        assert any(lbl.startswith("Cierre") and "EMA 200" in lbl for lbl in labels)
        item = next(it for it in res.panel if it.label == "EMA 200 (tendencia)")
        assert item.tone in ("bull", "bear") and "ATR" in item.reading
        assert any("EMA 200" in n for n in res.notes)

    def test_sin_tendencia_como_el_padre(self) -> None:
        df = walk(seed=0)
        padre = PARENT.analyze(df, None, CTX)
        hijo = TREND.analyze(df, {"trend_ma": 0}, CTX)
        assert [o.id for o in hijo.overlays] == [o.id for o in padre.overlays]
        assert hijo.checklist == padre.checklist
        assert hijo.panel == padre.panel
        assert hijo.panes == padre.panes
        assert hijo.notes == padre.notes

    def test_determinista_y_json(self) -> None:
        df = walk(seed=5)
        a = json.dumps(run("ma_cross_trend", df, None, CTX), sort_keys=True, allow_nan=False)
        b = json.dumps(run("ma_cross_trend", df.copy(), None, CTX), sort_keys=True,
                       allow_nan=False)
        assert a == b


class TestVersiones:
    def test_params_version_fijada(self) -> None:
        assert TREND.version() == TREND_VERSION
        assert TREND.version({"trend_ma": 200}) == TREND_VERSION
        assert TREND.version({"trend_ma": 0}) != TREND_VERSION

    def test_padres_intactos(self) -> None:
        assert PARENT.version() == PARENT_VERSION
        assert get_strategy("ma_cross_fast_ny").version() == NY_VERSION
        assert TREND.version() != PARENT.version()

    def test_book_exit_heredado(self) -> None:
        assert TREND.book_exit_rule == PARENT.book_exit_rule != ""
        df = walk(n=300)
        a = TREND.book_exit(df, TREND.resolve(None), CTX)
        b = PARENT.book_exit(df, PARENT.resolve(None), CTX)
        assert a is not None and b is not None
        for side in ("long", "short"):
            pd.testing.assert_series_equal(a[side], b[side])
