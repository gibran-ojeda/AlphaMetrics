"""session_levels_break: dos días UTC sintéticos (el primero fija PDH / PDL / PDC)."""
from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest

from strategies import StrategyContext, get_strategy, run
from strategies.serialize import epoch_seconds

from .conftest import build_scenario

D1 = pd.Timestamp("2026-11-03 00:00", tz="UTC")  # martes
D2 = D1 + pd.Timedelta(days=1)
CTX = StrategyContext(symbol="ETHUSDT", tf="5m", tick_size=0.01)
STRAT = get_strategy("session_levels_break")
DAY = 288  # velas de 5 m por día
WICK = 0.15


def _day1_closes() -> list[float]:
    return [round(100.0 + 1.5 * math.sin(2 * math.pi * i / 48), 2) for i in range(DAY)]


def _frame(closes: list[float], start: pd.Timestamp, prev: float,
           high_over: dict[int, float] | None = None) -> pd.DataFrame:
    rows = []
    for k, c in enumerate(closes):
        o = prev
        hi = max(o, c) + WICK
        if high_over and k in high_over:
            hi = high_over[k]
        rows.append((o, hi, min(o, c) - WICK, c))
        prev = c
    o, h, lo, c = (np.round(np.array(x), 2) for x in zip(*rows, strict=True))
    idx = pd.date_range(start, periods=len(rows), freq="5min")
    return pd.DataFrame({"open": o, "high": h, "low": lo, "close": c,
                         "volume": np.full(len(rows), 10.0)}, index=idx)


class Levels:
    """PDH / PDL / PDC del día 1 y construcción del día 2 relativa a ellos."""

    def __init__(self) -> None:
        self.c1 = _day1_closes()
        self.d1 = _frame(self.c1, D1, self.c1[0])
        self.pdh = float(self.d1["high"].max())
        self.pdl = float(self.d1["low"].min())
        self.pdc = self.c1[-1]

    def build(self, tail_rel: list[float], inside: int = 100,
              over_rel: dict[int, float] | None = None, base: str = "pdh") -> pd.DataFrame:
        """Día 2: ``inside`` velas dentro del rango y la cola, en distancias al nivel."""
        ref = self.pdh if base == "pdh" else self.pdl
        quiet = [round(self.pdc + 0.5 * math.sin(2 * math.pi * i / 40), 2) for i in range(inside)]
        tail = [round(ref + x, 2) for x in tail_rel]
        over = {inside + k: round(ref + v, 2) for k, v in (over_rel or {}).items()}
        closes = quiet + tail
        d2 = _frame(closes, D2, self.pdc, over)
        return pd.concat([self.d1, d2])


L = Levels()
# cierre por encima del PDH y luego sigue arriba
BREAK_UP = [-0.5, -0.2, 0.25, 0.35, 0.4, 0.4, 0.4]
# pinchazo en la misma vela: mecha 0,5 sobre el PDH y cierre dentro
FAIL_SAME = [-0.5, -0.2, -0.2, -0.4, -0.5, -0.5, -0.5]
FAIL_SAME_OVER = {2: 0.5}


def mirror(df: pd.DataFrame, axis: float = 200.0) -> pd.DataFrame:
    return pd.DataFrame({"open": axis - df["open"], "high": axis - df["low"],
                         "low": axis - df["high"], "close": axis - df["close"],
                         "volume": df["volume"]}, index=df.index)


def ts(df: pd.DataFrame, pos: int) -> int:
    return int(df.index[pos].timestamp())


POS = DAY + 100 + 2  # vela del evento en BREAK_UP / FAIL_SAME


class TestContinuacion:
    def test_largo_sobre_el_pdh(self):
        df = L.build(BREAK_UP)
        res = STRAT.analyze(df, {}, CTX)
        assert [(s.side, s.bar_time) for s in res.signals] == [("long", ts(df, POS))]
        s = res.signals[0]
        assert s.entry == pytest.approx(L.pdh + 0.25) and s.entry_type == "market"
        assert s.stop < L.pdh and s.stop > L.pdh - 0.5
        assert s.targets[0] == pytest.approx(s.entry + 2.0 * (s.entry - s.stop), abs=0.011)
        assert "PDH" in s.reason and "pdh" in s.tags and "continuacion" in s.tags
        assert s.trigger == "continuación"
        end = int((D2 + pd.Timedelta(days=1)).timestamp())
        assert s.max_hold_bars == (end - s.signal_time) // 300  # cierre por tiempo a fin de día

    def test_corto_espejo_bajo_el_pdl(self):
        df = mirror(L.build(BREAK_UP))
        res = STRAT.analyze(df, {}, CTX)
        assert [(s.side, s.bar_time) for s in res.signals] == [("short", ts(df, POS))]
        s = res.signals[0]
        assert "PDL" in s.reason and s.stop > s.entry

    def test_una_senal_por_nivel_y_sesion(self):
        # rompe, vuelve dentro y rompe de nuevo: solo cuenta el primer cierre fuera
        tail = BREAK_UP + [-0.5, -0.5, 0.3, 0.4, 0.4]
        assert len(STRAT.analyze(L.build(tail), {}, CTX).signals) == 1

    def test_el_hueco_de_apertura_no_es_ruptura(self):
        # el día entero cotiza por encima del PDH: nunca hubo un cierre dentro que armase el nivel
        df = L.build([0.5, 0.6, 0.7, 0.6, 0.7, 0.7], inside=0)
        assert STRAT.analyze(df, {}, CTX).signals == ()

    def test_margen_sobre_el_nivel(self):
        df = L.build(BREAK_UP)
        assert STRAT.analyze(df, {"buffer_atr": 1.0}, CTX).signals == ()
        assert len(STRAT.analyze(df, {"buffer_atr": 0.0}, CTX).signals) == 1

    def test_el_pinchazo_no_es_continuacion(self):
        df = L.build(FAIL_SAME, over_rel=FAIL_SAME_OVER)
        assert STRAT.analyze(df, {"modo": "continuacion"}, CTX).signals == ()

    def test_colchon_del_stop(self):
        df = L.build(BREAK_UP)
        tight = STRAT.analyze(df, {"stop_pad_atr": 0.2}, CTX).signals[0]
        wide = STRAT.analyze(df, {"stop_pad_atr": 1.0}, CTX).signals[0]
        assert wide.stop < tight.stop < L.pdh

    def test_objetivo_siguiente_nivel_sin_nivel_cae_a_rr(self):
        df = L.build(BREAK_UP)
        s = STRAT.analyze(df, {"target_mode": "next_level"}, CTX).signals[0]
        assert s.targets[0] == pytest.approx(s.entry + 2.0 * (s.entry - s.stop), abs=0.011)


class TestFallo:
    P = {"modo": "fallo"}

    def test_pinchazo_y_cierre_dentro_en_la_misma_vela(self):
        df = L.build(FAIL_SAME, over_rel=FAIL_SAME_OVER)
        res = STRAT.analyze(df, self.P, CTX)
        assert [(s.side, s.bar_time) for s in res.signals] == [("short", ts(df, POS))]
        s = res.signals[0]
        assert s.entry == pytest.approx(L.pdh - 0.2)
        assert s.stop > L.pdh + 0.5  # más allá del extremo de la perforación
        assert "Fallo" in s.reason and "fallo" in s.tags and s.trigger == "fallo"

    def test_largo_espejo_en_el_pdl(self):
        df = mirror(L.build(FAIL_SAME, over_rel=FAIL_SAME_OVER))
        res = STRAT.analyze(df, self.P, CTX)
        assert [s.side for s in res.signals] == ["long"] and "PDL" in res.signals[0].reason

    def test_cierre_de_vuelta_en_la_vela_siguiente(self):
        tail = [-0.5, -0.2, 0.2, -0.1, -0.4, -0.5, -0.5]
        df = L.build(tail, over_rel={2: 0.4})
        res = STRAT.analyze(df, self.P, CTX)
        assert [s.bar_time for s in res.signals] == [ts(df, POS + 1)]
        assert res.signals[0].stop > L.pdh + 0.4

    def test_ventana_de_fallo(self):
        # cuatro cierres fuera antes de volver: con 3 velas de plazo no es fallo, con 4 sí
        tail = [-0.5, -0.2, 0.2, 0.3, 0.3, 0.3, -0.2, -0.5, -0.5]
        df = L.build(tail, over_rel={2: 0.4})
        assert STRAT.analyze(df, {**self.P, "fail_bars": 3}, CTX).signals == ()
        assert len(STRAT.analyze(df, {**self.P, "fail_bars": 4}, CTX).signals) == 1

    def test_la_ruptura_sostenida_no_es_fallo(self):
        assert STRAT.analyze(L.build(BREAK_UP), self.P, CTX).signals == ()

    def test_objetivo_siguiente_nivel(self):
        df = L.build(FAIL_SAME, over_rel=FAIL_SAME_OVER)
        s = STRAT.analyze(df, {**self.P, "target_mode": "next_level"}, CTX).signals[0]
        assert s.targets[0] == pytest.approx(L.pdc, abs=0.011)


class TestAsia:
    def test_maximo_asiatico_como_nivel(self):
        # tras las 09:00 UTC del día 2 (vela 108) el máximo de Tokio ya es conocido
        df = L.build([-1.0] * 6, inside=130)
        asia_hi = float(df.loc[D2:D2 + pd.Timedelta(hours=9) - pd.Timedelta(minutes=5),
                               "high"].max())
        assert asia_hi < L.pdh
        # sin Asia no hay señal; con Asia, la rampa por encima del máximo asiático dispara
        up = [round(asia_hi - L.pdh + x, 2) for x in (-0.3, -0.2, 0.25, 0.3, 0.3, 0.3)]
        df = L.build(up, inside=130)
        assert STRAT.analyze(df, {"use_asia": False}, CTX).signals == ()
        res = STRAT.analyze(df, {"use_asia": True}, CTX)
        assert [s.side for s in res.signals] == ["long"]
        assert "ah" in res.signals[0].tags and "Máx. Asia" in res.signals[0].reason

    def test_fin_de_semana_sin_ventana_asiatica_avisa(self):
        df = L.build(BREAK_UP)
        df.index = df.index + pd.Timedelta(days=4)  # sábado y domingo: Tokio no abre
        res = STRAT.analyze(df, {"use_asia": True}, CTX)
        assert any("asiática" in n for n in res.notes)
        assert len(res.signals) == 1  # PDH sigue operándose


class TestSesiones:
    def test_sesion_previa_incompleta_no_opera(self):
        df = L.build(BREAK_UP).iloc[100:]  # el día 1 empieza a medias
        res = STRAT.analyze(df, {}, CTX)
        assert res.signals == () and any("sesión completa" in n for n in res.notes)

    def test_sin_dia_previo_no_hay_niveles(self):
        res = STRAT.analyze(L.d1, {}, CTX)
        assert res.signals == () and any("sesión completa" in n for n in res.notes)


class TestPresentacion:
    def test_payload_y_overlays(self):
        df = L.build(BREAK_UP)
        payload = run("session_levels_break", df, {"use_asia": True}, CTX)
        json.dumps(payload, allow_nan=False)
        ov = {o["id"]: o for o in payload["overlays"]}
        assert {"lvl_pdh", "lvl_pdl", "lvl_pdc", "lvl_open", "lvl_ah", "lvl_al",
                "level_events", "signals"} <= set(ov)
        assert payload["panes"] == []
        pdh = ov["lvl_pdh"]["items"][0]
        assert pdh["label"] == "PDH" and pdh["price"] == pytest.approx(L.pdh)
        assert ov["lvl_pdc"]["items"][0]["price"] == pytest.approx(L.pdc)
        assert ov["lvl_pdh"]["visible"] and ov["lvl_ah"]["visible"]
        marks = {m["text"] for m in ov["level_events"]["items"]}
        assert "PDH" in marks
        assert 6 <= len(payload["panel"]) <= 12
        assert {"Niveles previos", "Estado", "Sesión", "Volatilidad"} <= {
            p["group"] for p in payload["panel"]}
        assert payload["signals"][0]["outcome"]["status"] in {"closed", "open"}

    def test_asia_oculta_por_defecto(self):
        payload = run("session_levels_break", L.build(BREAK_UP), {}, CTX)
        ov = {o["id"]: o for o in payload["overlays"]}
        assert not ov["lvl_ah"]["visible"] and not ov["lvl_al"]["visible"]

    def test_checklist_continuacion(self):
        res = STRAT.analyze(L.build(BREAK_UP).iloc[:POS + 1], {}, CTX)
        assert 3 <= len(res.checklist) <= 6 and all(c.met for c in res.checklist)

    def test_checklist_fallo_sin_perforacion(self):
        res = STRAT.analyze(L.build(BREAK_UP).iloc[:POS - 1], {"modo": "fallo"}, CTX)
        met = {c.label: c.met for c in res.checklist}
        assert any("Perforación" in k and not v for k, v in met.items())
        assert any("Sesión válida" in k and v for k, v in met.items())

    def test_propuesta_vigente(self):
        res = STRAT.analyze(L.build(BREAK_UP).iloc[:POS + 1], {}, CTX)
        assert res.proposal is not None and res.proposal.signal == res.signals[0]


class TestCausalidad:
    @pytest.mark.parametrize("name", ["tendencia", "rango", "sesiones_3m", "metal_hueco"])
    @pytest.mark.parametrize("modo", ["continuacion", "fallo"])
    def test_prefijo_estable(self, name: str, modo: str):
        sc = build_scenario(name)
        params = {"modo": modo, "buffer_atr": 0.0, "max_cost_r": 2.0, "use_asia": True,
                  "fail_bars": 6}
        full = STRAT.analyze(sc.df, params, sc.ctx).to_dict()["signals"]
        assert full, "el escenario debe producir señales"
        n = len(sc.df)
        for frac in (0.4, 0.55, 0.7, 0.85, 0.95):
            sub, ctx = sc.prefix(int(n * frac))
            cutoff = int(epoch_seconds(sub.index[-1:])[0]) + ctx.tf_seconds
            expected = [s for s in full if s["signal_time"] <= cutoff]
            assert STRAT.analyze(sub, params, ctx).to_dict()["signals"] == expected
