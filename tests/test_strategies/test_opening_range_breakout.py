"""opening_range_breakout: tres días UTC construidos a mano (RVOL del OR de 3x en el último)."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from strategies import StrategyContext, get_strategy, run
from strategies.plan import round_price
from strategies.serialize import epoch_seconds

from .conftest import build_scenario

T0 = pd.Timestamp("2026-11-02 00:00", tz="UTC")  # lunes, ancla del día UTC
DAY = 288  # velas de 5m por día
CTX = StrategyContext(symbol="ETHUSDT", tf="5m", tick_size=0.01)
STRAT = get_strategy("opening_range_breakout")
ISOLATED = {"rvol_min": 0.0, "stop_cap_atr": 10.0}  # stop estructural tal cual
OR_CLOSES = [100.0, 100.3, 100.1, 100.4, 100.2, 100.3]


def _rows(closes: list[float], prev: float) -> list[tuple[float, float, float, float]]:
    rows = []
    for c in closes:
        rows.append((prev, max(prev, c) + 0.05, min(prev, c) - 0.05, c))
        prev = c
    return rows


def scenario(
    or_closes: list[float] = OR_CLOSES, after: list[float] | None = None,
    or_volume: float = 30.0, start: pd.Timestamp = T0, days_before: int = 2,
) -> pd.DataFrame:
    """``days_before`` días planos (100,0 / 100,1; volumen 10) y un día con OR, ruptura y ``after``."""
    quiet = [100.0 + 0.1 * (i % 2) for i in range(DAY)]
    closes = quiet * days_before
    rows = _rows(closes, closes[0]) if closes else []
    prev = closes[-1] if closes else or_closes[0]
    day_closes = list(or_closes) + (
        after if after is not None else [101.0, 101.4, 101.5] + [101.5] * 20)
    rows += _rows(day_closes, prev)
    vol = [10.0] * len(closes) + [or_volume] * len(or_closes)
    vol += [10.0] * (len(day_closes) - len(or_closes))
    o, h, lo, c = (np.round(np.array(x), 2) for x in zip(*rows, strict=True))
    idx = pd.date_range(start, periods=len(rows), freq="5min")
    return pd.DataFrame({"open": o, "high": h, "low": lo, "close": c, "volume": vol}, index=idx)


def mirror(df: pd.DataFrame, axis: float = 200.0) -> pd.DataFrame:
    return pd.DataFrame({"open": axis - df["open"], "high": axis - df["low"],
                         "low": axis - df["high"], "close": axis - df["close"],
                         "volume": df["volume"]}, index=df.index)


def or_bounds(df: pd.DataFrame, day: int = 2, bars: int = 6) -> tuple[float, float, int]:
    s = day * DAY
    return (float(df["high"].iloc[s:s + bars].max()), float(df["low"].iloc[s:s + bars].min()),
            s)


class TestSenalCierre:
    def test_largo_en_la_primera_ruptura(self):
        df = scenario()
        hi, lo, s = or_bounds(df)
        res = STRAT.analyze(df, ISOLATED, CTX)
        assert res.status == "ok"
        assert [(x.side, x.bar_time) for x in res.signals] == [
            ("long", int(df.index[s + 6].timestamp()))]
        sig = res.signals[0]
        assert sig.entry == pytest.approx(101.0) and sig.entry_type == "market"
        assert sig.stop == pytest.approx(round_price(lo, 0.01, "down"))
        risk = sig.entry - sig.stop
        assert sig.targets[0] == pytest.approx(sig.entry + 2.0 * risk, abs=0.011)
        assert len(sig.targets) == 1  # la extensión 2x del rango queda antes que T1 (2R)
        # cierre por tiempo al final del día UTC
        end = int((T0 + pd.Timedelta(days=3)).timestamp())
        assert sig.deadline == end
        left = (end - sig.signal_time) // 300
        assert sig.max_hold_bars == left
        assert "opening_range" in sig.tags

    def test_una_senal_por_lado_y_sesion(self):
        # vuelve dentro del rango y rompe de nuevo: sigue habiendo una sola señal larga
        after = [101.0, 100.2, 100.3, 101.2, 101.4] + [101.4] * 10
        res = STRAT.analyze(scenario(after=after), ISOLATED, CTX)
        assert [s.side for s in res.signals] == ["long"]

    def test_corto_espejo(self):
        df = mirror(scenario())
        res = STRAT.analyze(df, ISOLATED, CTX)
        assert [s.side for s in res.signals] == ["short"]
        s = res.signals[0]
        assert s.entry == pytest.approx(99.0) and s.stop > s.entry

    def test_t2_en_la_extension_de_dos_veces_el_rango(self):
        df = scenario(after=[100.6] + [100.6] * 10)
        hi, lo, _ = or_bounds(df)
        s = STRAT.analyze(df, {**ISOLATED, "rr": 0.5}, CTX).signals[0]
        assert len(s.targets) == 2 and s.targets[1] == pytest.approx(hi + 2 * (hi - lo))

    def test_tope_del_stop_por_atr(self):
        res = STRAT.analyze(scenario(), {"rvol_min": 0.0, "stop_cap_atr": 1.0}, CTX)
        s = res.signals[0]
        assert s.stop > 100.0  # recortado: el estructural estaba en ~99,95

    def test_stop_en_el_punto_medio(self):
        df = scenario()
        hi, lo, _ = or_bounds(df)
        s = STRAT.analyze(df, {**ISOLATED, "stop_mode": "mid"}, CTX).signals[0]
        assert s.stop == pytest.approx(round_price((hi + lo) / 2, 0.01, "down"))

    def test_objetivo_por_rango(self):
        df = scenario()
        hi, lo, _ = or_bounds(df)
        s = STRAT.analyze(df, {**ISOLATED, "target_mode": "range", "rr": 3.0}, CTX).signals[0]
        assert s.targets[0] == pytest.approx(round_price(hi + 3 * (hi - lo), 0.01, "down"))

    def test_sesgo_del_or_bloquea_ruptura_en_contra(self):
        # el OR sube (cierra por encima de su apertura) pero la ruptura es a la baja
        after = [99.0, 98.5] + [98.5] * 10
        sin = STRAT.analyze(scenario(after=after), ISOLATED, CTX)
        con = STRAT.analyze(scenario(after=after), {**ISOLATED, "bias_or": True}, CTX)
        assert [s.side for s in sin.signals] == ["short"] and con.signals == ()


class TestFiltros:
    def test_rvol_se_calcula_y_filtra(self):
        df = scenario()
        res = STRAT.analyze(df, {**ISOLATED, "rvol_min": 1.0}, CTX)
        assert len(res.signals) == 1
        rv = next(p for p in res.panel if p.label == "RVOL de la apertura")
        assert rv.value == pytest.approx(3.0)
        res = STRAT.analyze(df, {**ISOLATED, "rvol_min": 3.5}, CTX)
        assert res.signals == ()
        assert any(c.label.startswith("RVOL") and not c.met for c in res.checklist)

    def test_sin_sesiones_previas_no_hay_rvol(self):
        df = scenario(days_before=1)  # solo una sesión previa: base insuficiente
        res = STRAT.analyze(df, {**ISOLATED, "rvol_min": 1.0}, CTX)
        assert res.signals == ()
        assert any("RVOL" in n for n in res.notes)
        assert len(STRAT.analyze(df, ISOLATED, CTX).signals) == 1

    def test_or_demasiado_ancho(self):
        wide = [100.0, 103.0, 98.0, 101.0, 100.5, 101.0]
        df = scenario(or_closes=wide, after=[106.0] + [106.0] * 10)
        assert STRAT.analyze(df, {**ISOLATED, "max_or_atr": 2.0}, CTX).signals == ()
        assert len(STRAT.analyze(df, {**ISOLATED, "max_or_atr": 0.0}, CTX).signals) == 1

    def test_sesion_a_medias_no_se_opera(self):
        # los datos empiezan 15 min dentro del OR del último día: esa apertura no está completa
        df = scenario(after=[101.0, 101.4] + [101.5] * 80).iloc[2 * DAY + 3:]
        assert len(STRAT.analyze(df, ISOLATED, CTX).signals) == 0
        full = scenario(after=[101.0, 101.4] + [101.5] * 80)
        assert len(STRAT.analyze(full, ISOLATED, CTX).signals) == 1

    def test_volumen_cero_bloquea_con_nota(self):
        df = scenario().assign(volume=0.0)
        res = STRAT.analyze(df, {"stop_cap_atr": 10.0}, CTX)
        assert res.signals == () and any("volumen" in n for n in res.notes)


class TestEntradaStop:
    def test_orden_stop_a_favor_de_la_vela_de_apertura(self):
        df = scenario()
        hi, _, s0 = or_bounds(df)
        res = STRAT.analyze(df, {**ISOLATED, "entry_mode": "stop"}, CTX)
        assert [x.side for x in res.signals] == ["long"]
        sig = res.signals[0]
        assert sig.entry_type == "stop" and sig.entry == pytest.approx(hi)
        assert sig.bar_time == int(df.index[s0 + 5].timestamp())  # última vela del OR
        out = run("opening_range_breakout", df, {**ISOLATED, "entry_mode": "stop"}, CTX)
        assert out["signals"][0]["outcome"]["status"] == "closed"

    def test_doji_no_coloca_orden(self):
        closes = [100.2, 100.4, 100.0, 100.3, 100.2, 100.1]  # cierra donde abrió
        df = scenario(or_closes=closes)
        assert df["open"].iloc[2 * DAY] == pytest.approx(closes[-1])
        res = STRAT.analyze(df, {**ISOLATED, "entry_mode": "stop"}, CTX)
        assert res.signals == ()


class TestSesiones:
    def test_londres_deadline_invierno(self):
        # tres días desde las 08:00 UTC (en noviembre Londres = UTC): la sesión acaba a las 16:30
        df = scenario()
        df.index = df.index + pd.Timedelta(hours=8)
        res = STRAT.analyze(df, {**ISOLATED, "anchor": "london"}, CTX)
        assert len(res.signals) == 1
        assert res.signals[0].deadline == int(pd.Timestamp("2026-11-04 16:30",
                                                           tz="UTC").timestamp())

    def test_nueva_york_verano(self):
        # 13:30 UTC = 09:30 ET en verano; cierra 16:00 ET = 20:00 UTC
        df = scenario(start=pd.Timestamp("2026-07-06 13:30", tz="UTC"))
        res = STRAT.analyze(df, {**ISOLATED, "anchor": "new_york"}, CTX)
        assert len(res.signals) == 1
        assert res.signals[0].deadline == int(pd.Timestamp("2026-07-08 20:00",
                                                           tz="UTC").timestamp())

    def test_automatico_segun_el_activo(self):
        metal = StrategyContext(symbol="XAUUSDT", tf="5m", tick_size=0.01,
                                asset_class="commodity")
        df = scenario()
        df.index = df.index + pd.Timedelta(hours=8)
        res = STRAT.analyze(df, ISOLATED, metal)
        assert res.signals and res.signals[0].deadline % 1800 == 0
        assert any(p.label == "Ancla" and p.value == "Sesión de Londres" for p in res.panel)

    def test_ruptura_fuera_del_horario_de_la_sesion(self):
        # el día de Londres acaba a las 16:30: una ruptura a las 05:20 del día siguiente no cuenta
        df = scenario(after=[100.3] * 250 + [101.2] + [101.2] * 10)
        df.index = df.index + pd.Timedelta(hours=8)
        res = STRAT.analyze(df, {**ISOLATED, "anchor": "london"}, CTX)
        assert res.signals == ()


class TestPresentacion:
    def test_propuesta_y_payload(self):
        df = scenario(after=[101.0])
        res = STRAT.analyze(df, ISOLATED, CTX)
        assert res.proposal is not None and res.proposal.signal == res.signals[0]
        payload = run("opening_range_breakout", scenario(after=[101.0, 99.0]), ISOLATED, CTX)
        json.dumps(payload, allow_nan=False)
        ov = {o["id"]: o for o in payload["overlays"]}
        assert {"or_zone", "or_high", "or_low", "or_mid", "or_ext", "or_breaks", "signals",
                "rvol_or"} <= set(ov)
        hi, lo, _ = or_bounds(scenario())
        zone = ov["or_zone"]["items"][-1]
        assert zone["top"] == pytest.approx(hi) and zone["bottom"] == pytest.approx(lo)
        assert ov["or_zone"]["type"] == "zones" and ov["rvol_or"]["pane"] == "rvol"
        assert {p["id"] for p in payload["panes"]} == {"rvol"}
        assert {"Rango de apertura", "Filtros", "Sesión"} <= {p["group"] for p in payload["panel"]}
        assert 3 <= len(payload["checklist"]) <= 7
        assert payload["signals"][0]["outcome"]["status"] == "closed"

    def test_checklist_dice_que_falta(self):
        df = scenario(after=[100.3, 100.2])  # aún dentro del rango
        res = STRAT.analyze(df, ISOLATED, CTX)
        assert res.signals == ()
        met = {c.label: c.met for c in res.checklist}
        assert any(lbl.startswith("Cierre") and not v for lbl, v in met.items())
        assert any(lbl.startswith("Rango de apertura completo") and v for lbl, v in met.items())

    def test_zona_del_dia_en_curso_queda_abierta(self):
        payload = run("opening_range_breakout", scenario(), ISOLATED, CTX)
        zones = next(o for o in payload["overlays"] if o["id"] == "or_zone")["items"]
        assert zones[-1]["t1"] is None and zones[0]["t1"] is not None


class TestCausalidad:
    """El contrato solo ejerce el prefijo si hay señales; aquí sin filtro de RVOL sí las hay."""

    @pytest.mark.parametrize("name", ["tendencia", "rango", "sesiones_3m", "metal_hueco"])
    @pytest.mark.parametrize("entry", ["close", "stop"])
    def test_prefijo_estable(self, name: str, entry: str):
        sc = build_scenario(name)
        params = {"rvol_min": 0.0, "entry_mode": entry}
        full = STRAT.analyze(sc.df, params, sc.ctx).to_dict()["signals"]
        assert full, "el escenario debe producir señales con el RVOL desactivado"
        n = len(sc.df)
        for frac in (0.4, 0.55, 0.7, 0.9):
            sub, ctx = sc.prefix(int(n * frac))
            cutoff = int(epoch_seconds(sub.index[-1:])[0]) + ctx.tf_seconds
            expected = [s for s in full if s["signal_time"] <= cutoff]
            assert STRAT.analyze(sub, params, ctx).to_dict()["signals"] == expected
