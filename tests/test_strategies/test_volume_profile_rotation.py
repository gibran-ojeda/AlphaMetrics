"""volume_profile_rotation: dos sesiones construidas a mano (perfil previo + re-entrada / rechazo)."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from sessions import day_anchor
from strategies import StrategyContext, get_strategy, kit, run
from strategies.base import prepare_frame
from strategies.plan import round_price
from volume import prev_session_profile

T0 = pd.Timestamp("2026-11-03 00:00", tz="UTC")  # ancla del día UTC
CTX = StrategyContext(symbol="ETHUSDT", tf="5m", tick_size=0.01)
STRAT = get_strategy("volume_profile_rotation")
# Aísla la regla: sin régimen, stop estructural tal cual y sin mínimo de R:R.
ISOLATED = {"adx_max": 0.0, "min_stop_atr": 0.0, "max_stop_atr": 10.0, "min_rr": 0.0}
N_DAY = 288  # velas de 5m por día
OUT_AT, IN_AT = 22, 24  # 3 cierres fuera (20-22 -> el 22 es el último) y re-entrada en 23-24
Z = 20  # primera vela fuera del área


def _frame(rows: list[tuple[float, float, float, float]], start: pd.Timestamp, vol: float = 10.0,
           taker: float | None = None) -> pd.DataFrame:
    o, h, lo, c = (np.round(np.array(x), 2) for x in zip(*rows, strict=True))
    df = pd.DataFrame({"open": o, "high": h, "low": lo, "close": c, "volume": vol},
                      index=pd.date_range(start, periods=len(rows), freq="5min"))
    if taker is not None:
        df["taker_buy_volume"] = df["volume"] * taker
    return df


def day_one(seed: int = 4) -> pd.DataFrame:
    """Un día de cierres normales alrededor de 100: POC ≈ 100 y área de valor ≈ ±0,3."""
    closes = np.round(np.random.default_rng(seed).normal(100.0, 0.3, N_DAY), 2)
    rows = []
    prev = 100.0
    for cl in closes.tolist():
        rows.append((prev, max(prev, cl) + 0.05, min(prev, cl) - 0.05, cl))
        prev = cl
    return _frame(rows, T0)


def levels(d1: pd.DataFrame) -> tuple[float, float, float]:
    """(POC, VAH, VAL) de la librería para el día 1, con la rejilla por defecto de la estrategia."""
    nxt = pd.DataFrame({"open": 100.0, "high": 100.0, "low": 100.0, "close": 100.0,
                        "volume": 10.0}, index=[d1.index[-1] + pd.Timedelta(minutes=5)])
    ext = pd.concat([d1[["open", "high", "low", "close", "volume"]], nxt])
    pr = prev_session_profile(ext["high"], ext["low"], ext["close"], ext["volume"],
                              day_anchor(ext.index), bin_pct=0.001)
    poc, vah, val = (float(pr[c].iat[-1]) for c in ("poc", "vah", "val"))
    return poc, vah, val


def day_two(d1: pd.DataFrame, side: str, *, taker: float | None = None, n_after: int = 6,
            reject: bool = False) -> pd.DataFrame:
    """Día 2: deambula en el centro, sale del área (3 cierres) y re-entra (2 cierres dentro).

    Con ``reject=True`` no hay salida: la vela 25 toca el borde con la mecha y cierra de vuelta
    dentro con cuerpo en contra.
    """
    poc, vah, val = levels(d1)
    up = side == "short"  # el corto parte de una excursión por encima del VAH
    edge = vah if up else val
    sign = 1.0 if up else -1.0
    rows = []
    prev = poc
    for i in range((26 if reject else IN_AT + 1) + n_after):
        if reject and i == 25:
            op, cl = round(edge - sign * 0.05, 2), round(edge - sign * 0.25, 2)
            wick = edge + sign * 0.02
            hi = max(op, cl, wick) + (0.0 if up else 0.05)
            lw = min(op, cl, wick) - (0.05 if up else 0.0)
            rows.append((op, hi, lw, cl))
            prev = cl
            continue
        if not reject and Z <= i <= OUT_AT:
            cl = round(edge + sign * 0.6, 2)
        elif not reject and i <= IN_AT and i > OUT_AT:
            cl = round(edge - sign * 0.1, 2)
        elif i < Z or reject:
            cl = round(poc + 0.05 * (-1) ** i, 2)
        else:  # tras la re-entrada deriva despacio hacia el POC
            cl = round(edge - sign * (0.1 + 0.03 * min(i - IN_AT, 8)), 2)
        rows.append((prev, max(prev, cl) + 0.05, min(prev, cl) - 0.05, cl))
        prev = cl
    return _frame(rows, T0 + pd.Timedelta(days=1), taker=taker)


def scenario(side: str, **kw: object) -> pd.DataFrame:
    d1 = day_one()
    d2 = day_two(d1, side, **kw)  # type: ignore[arg-type]
    if "taker" in kw:
        d1 = d1.assign(taker_buy_volume=d1["volume"] * 0.5)
    return pd.concat([d1, d2])


def bar_time(pos: int) -> int:
    return int((T0 + pd.Timedelta(days=1) + pd.Timedelta(minutes=5 * pos)).timestamp())


class TestPerfilPrevio:
    def test_niveles_coherentes(self):
        poc, vah, val = levels(day_one())
        assert val < poc < vah
        assert vah - val > 0.3  # área de valor ≈ ±0,3 alrededor de 100
        assert poc == pytest.approx(100.0, abs=0.2)


class TestReentrada:
    def test_corto_tras_salir_por_arriba(self):
        df = scenario("short")
        res = STRAT.analyze(df, ISOLATED, CTX)
        assert res.status == "ok"
        shorts = [s for s in res.signals if s.side == "short"]
        assert [s.bar_time for s in shorts] == [bar_time(IN_AT)]
        s = shorts[0]
        poc, vah, val = levels(df.iloc[:N_DAY])
        assert s.entry_type == "market" and "reentry" in s.tags and s.trigger == "reentrada"
        assert s.targets[0] == pytest.approx(round_price(poc, 0.01, "up"))
        assert len(s.targets) == 2 and s.targets[1] < s.targets[0]  # T2 = VAL
        assert s.targets[1] == pytest.approx(round_price(val, 0.01, "up"))
        assert s.stop > vah  # más allá del borde

    def test_largo_espejo(self):
        df = scenario("long")
        res = STRAT.analyze(df, ISOLATED, CTX)
        longs = [s for s in res.signals if s.side == "long"]
        assert [s.bar_time for s in longs] == [bar_time(IN_AT)]
        poc, vah, val = levels(df.iloc[:N_DAY])
        assert longs[0].targets[0] == pytest.approx(round_price(poc, 0.01, "down"))
        assert longs[0].stop < val

    def test_t1_borde_opuesto(self):
        df = scenario("short")
        s = STRAT.analyze(df, {**ISOLATED, "t1_mode": "opposite"}, CTX).signals[0]
        _, _, val = levels(df.iloc[:N_DAY])
        assert len(s.targets) == 1
        assert s.targets[0] == pytest.approx(round_price(val, 0.01, "up"))

    def test_pide_mas_cierres_dentro(self):
        df = scenario("short")
        # con 3 cierres dentro hace falta una vela más; con uno solo, una vela menos
        three = STRAT.analyze(df, {**ISOLATED, "reentry_closes": 3}, CTX).signals
        assert [s.bar_time for s in three] == [bar_time(IN_AT + 1)]
        one = STRAT.analyze(df, {**ISOLATED, "reentry_closes": 1}, CTX).signals
        assert [s.bar_time for s in one] == [bar_time(IN_AT - 1)]

    def test_sesion_previa_necesaria(self):
        # solo el día 2: no hay sesión anterior completa → sin perfil, sin señales y con aviso
        df = scenario("short", n_after=60).iloc[N_DAY:]
        res = STRAT.analyze(df, ISOLATED, CTX)
        assert res.signals == ()
        assert any("sesión anterior" in n for n in res.notes)


class TestRechazo:
    def test_rechazo_en_vah_desde_dentro(self):
        df = scenario("short", reject=True)
        res = STRAT.analyze(df, ISOLATED, CTX)
        assert [(s.side, s.bar_time, s.tags[-1]) for s in res.signals] == [
            ("short", bar_time(25), "rejection")]

    def test_rechazo_desactivable(self):
        df = scenario("short", reject=True)
        assert STRAT.analyze(df, {**ISOLATED, "edge_rejection": False}, CTX).signals == ()


class TestFiltros:
    def test_adx_bloquea(self):
        df = scenario("short")
        res = STRAT.analyze(df, {**ISOLATED, "adx_max": 0.1}, CTX)
        assert res.signals == ()
        assert any("ADX" in c.label and not c.met for c in res.checklist)

    def test_delta_en_contra_bloquea_y_a_favor_permite(self):
        against = scenario("short", taker=0.7)  # delta positivo: en contra de un corto
        assert STRAT.analyze(against, {**ISOLATED, "confirm_delta": True}, CTX).signals == ()
        favor = scenario("short", taker=0.3)
        assert len(STRAT.analyze(favor, {**ISOLATED, "confirm_delta": True}, CTX).signals) == 1

    def test_sin_taker_no_exige_delta_y_lo_avisa(self):
        res = STRAT.analyze(scenario("short"), {**ISOLATED, "confirm_delta": True}, CTX)
        assert len(res.signals) == 1
        assert any("taker_buy_volume" in n for n in res.notes)


class TestDegradacion:
    def test_sin_volumen_avisa_y_no_senala(self):
        df = scenario("short").assign(volume=0.0)
        res = STRAT.analyze(df, ISOLATED, CTX)
        assert res.status == "ok" and res.signals == ()
        assert any("Sin volumen" in n for n in res.notes)
        assert res.panel and res.checklist
        payload = run("volume_profile_rotation", df, ISOLATED, CTX)
        json.dumps(payload, allow_nan=False)
        assert {o["id"] for o in payload["overlays"]} >= {"prev_poc", "signals"}

    def test_primera_sesion_parcial_no_forma_perfil(self):
        # los datos empiezan a las 12:00: el primer día es parcial y no puede ser «sesión previa»
        df = scenario("short")
        start = df.index[0] + pd.Timedelta(hours=12)
        cut = df[df.index >= start]
        frame = prepare_frame(cut)
        assert bool(kit.session_anchor_for(frame.index, CTX, "auto").iloc[0])  # la ancla genérica sí marcaría la primera vela
        res = STRAT.analyze(cut, ISOLATED, CTX)
        assert res.signals == ()  # el día 2 no tiene sesión previa completa
        assert any("sesión anterior" in n for n in res.notes)

    @pytest.mark.parametrize("case", ["dia_utc", "metal_fin_de_semana"])
    def test_marco_sin_ninguna_sesion_anclada(self, case):
        """Regresión (EXP-038, XPT/XPD en 5m/15m/30m): todo el marco es UNA sesión parcial.

        ``drop_partial`` quita su ancla y el marco se queda sin ninguna; ``_overlays`` emparejaba
        0 inicios con ``[n]`` (``zip(..., strict=True)`` → ``ValueError``). ``metal_fin_de_semana``
        es el primer tramo real de XPTUSDT: cotiza desde el viernes 30-01-2026 a las 10:00 UTC
        (sesión de Londres ya abierta) y el sábado no hay sesión de Londres.
        """
        if case == "dia_utc":
            ctx = CTX
            df = day_one().iloc[N_DAY // 2:]  # de 12:00 a 23:55 del mismo día UTC
        else:
            ctx = StrategyContext(symbol="XPTUSDT", tf="15m", tick_size=0.01,
                                  asset_class="commodity")
            closes = np.round(2250.0 + np.random.default_rng(7).normal(0.0, 5.0, 152), 2)
            opens = np.concatenate(([2250.0], closes[:-1]))
            df = pd.DataFrame({"open": opens, "high": np.maximum(opens, closes) + 1.0,
                               "low": np.minimum(opens, closes) - 1.0, "close": closes,
                               "volume": 100.0},
                              index=pd.date_range("2026-01-30 10:00", periods=152, freq="15min",
                                                  tz="UTC"))
        frame = prepare_frame(df)
        anchor = kit.session_anchor_for(frame.index, ctx, "auto", drop_partial=True)
        assert len(frame) >= STRAT.min_bars and not bool(anchor.any())  # el caso que fallaba
        res = STRAT.analyze(df, {}, ctx)
        assert res.status == "ok" and res.signals == ()
        assert any("sesión anterior" in n for n in res.notes)
        payload = run("volume_profile_rotation", df, {}, ctx)
        json.dumps(payload, allow_nan=False)
        ov = {o["id"]: o for o in payload["overlays"]}
        assert ov["prev_va"]["items"] == [] and ov["profile"]["items"] == []


class TestPresentacion:
    def test_overlays_panel_y_payload(self):
        df = scenario("short", n_after=20)
        payload = run("volume_profile_rotation", df, ISOLATED, CTX)
        json.dumps(payload, allow_nan=False)
        ov = {o["id"]: o for o in payload["overlays"]}
        assert {"prev_va", "prev_poc", "prev_vah", "prev_val", "dev_poc", "dev_va", "profile",
                "signals", "va_pos", "adx"} <= set(ov)
        assert ov["profile"]["type"] == "profile" and ov["prev_va"]["type"] == "zones"
        zone = ov["prev_va"]["items"][0]
        assert zone["bottom"] < zone["top"] and zone["t1"] is None  # sesión actual: abierta
        block = ov["profile"]["items"][0]
        assert len(block["prices"]) == len(block["volumes"]) and block["poc"] is not None
        assert {p["id"] for p in payload["panes"]} == {"va_pos", "regime"}
        assert {"Perfil previo", "Posición", "Sesión", "Régimen"} <= {
            p["group"] for p in payload["panel"]}
        assert 3 <= len(payload["checklist"]) <= 7
        sig = payload["signals"][0]
        assert sig["outcome"]["status"] in ("closed", "open", "no_fill", "skipped")

    def test_propuesta_en_la_vela_de_re_entrada(self):
        df = scenario("short", n_after=0)
        res = STRAT.analyze(df, ISOLATED, CTX)
        assert res.proposal is not None and res.proposal.signal == res.signals[-1]
        assert res.proposal.signal.bar_time == bar_time(IN_AT)

    def test_params_invalidos(self):
        with pytest.raises(ValueError):
            STRAT.resolve({"min_stop_atr": 3.0, "max_stop_atr": 1.0})
