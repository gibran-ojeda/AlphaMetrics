"""Batería de propiedades del contrato, parametrizada sobre TODO el registro.

Cada estrategia nueva que se añada a ``strategies/library/`` hereda
estas pruebas sin escribir nada: prefijo estable (sin look-ahead), JSON puro,
niveles coherentes y en tick, robustez con datos degenerados, ninguna señal
sobre la vela en formación, overlays alineados, validación de parámetros y
determinismo.
"""
from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest

from strategies import (
    ROLES,
    get_strategy,
    history_bars,
    list_strategies,
    run,
)
from strategies.params import MAX_VISIBLE_PARAMS
from strategies.serialize import epoch_seconds

from .conftest import Scenario, make_ctx, synth_1m, to_tf

#: la batería cubre también las ``experimental`` (existen para el laboratorio)
STRATEGIES = list_strategies(include_experimental=True)


def _signal_dicts(result) -> list[dict]:
    return list(result.to_dict()["signals"])


@pytest.fixture(params=STRATEGIES)
def sid(request: pytest.FixtureRequest) -> str:
    return str(request.param)


class TestRegistroBasico:
    def test_registro_no_vacio(self):
        assert STRATEGIES

    def test_metadatos_completos(self, sid):
        meta = get_strategy(sid).meta()
        for key in ("id", "name", "summary", "description", "category", "recommended_tfs",
                    "evidence", "evidence_note", "validation", "validation_note", "params"):
            assert meta[key], key
        json.dumps(meta, allow_nan=False)


class TestPrefijoEstable:
    """(a) señales con signal_time ≤ cierre de la vela k: idénticas con df[:k] y con df."""

    def test_prefijos(self, sid, scenario: Scenario):
        strat = get_strategy(sid)
        full = strat.analyze(scenario.df, None, scenario.ctx)
        assert full.status == "ok"
        full_sigs = _signal_dicts(full)
        n = len(scenario.df)
        for frac in (0.45, 0.6, 0.8, 0.95):
            k = int(n * frac)
            sub, ctx = scenario.prefix(k)
            part = strat.analyze(sub, None, ctx)
            cutoff = int(epoch_seconds(sub.index[-1:])[0]) + ctx.tf_seconds
            expected = [s for s in full_sigs if s["signal_time"] <= cutoff]
            got = _signal_dicts(part)
            assert got == expected, f"k={k}"


class TestJson:
    """(b) to_dict() y run() son JSON puro (allow_nan=False)."""

    def test_to_dict_y_run(self, sid, scenario: Scenario):
        res = get_strategy(sid).analyze(scenario.df, None, scenario.ctx)
        json.dumps(res.to_dict(), allow_nan=False)
        payload = run(sid, scenario.df, None, scenario.ctx)
        text = json.dumps(payload, allow_nan=False)
        back = json.loads(text)
        assert back["meta"]["strategy"] == sid
        assert len(back["candles"]["c"]) == len(back["t"])
        if back["stats"] is not None:
            assert back["stats"]["counts"]["signals"] == len(back["signals"])

    def test_sin_tipos_numpy(self, sid, scenario: Scenario):
        payload = run(sid, scenario.df, None, scenario.ctx)

        def walk(x):
            if isinstance(x, dict):
                for v in x.values():
                    walk(v)
            elif isinstance(x, list):
                for v in x:
                    walk(v)
            else:
                assert x is None or type(x) in (int, float, str, bool), type(x)
                if isinstance(x, float):
                    assert math.isfinite(x)

        walk(payload)


class TestNiveles:
    """(c) long ⇒ stop < entry < target (short al revés), múltiplos de tick, positivos."""

    def test_coherencia(self, sid, scenario: Scenario):
        res = get_strategy(sid).analyze(scenario.df, None, scenario.ctx)
        assert res.problems() == []
        tick = scenario.ctx.tick_size
        for s in res.signals:
            levels = (s.entry, s.stop, *s.targets)
            assert all(x > 0 for x in levels)
            if s.side == "long":
                assert s.stop < s.entry < s.targets[0]
                assert all(b > a for a, b in zip(s.targets, s.targets[1:]))
            else:
                assert s.stop > s.entry > s.targets[0]
                assert all(b < a for a, b in zip(s.targets, s.targets[1:]))
            for x in levels:
                assert abs(x / tick - round(x / tick)) < 1e-6
            assert s.signal_time == s.bar_time + scenario.ctx.tf_seconds
            assert s.expires_at > s.signal_time
            assert s.economics.risk > 0 and math.isfinite(s.economics.rr_net)


def _degenerate_frames() -> dict[str, tuple[pd.DataFrame, object]]:
    # 400 velas de 5m: con los huecos quedan 280, más que el calentamiento más largo del
    # registro (la media de 200 de rsi2_connors_reversion)
    base = synth_1m(5 * 400, kind="range", seed=21)
    df = to_tf(base, "5m")
    ctx = make_ctx(base, "5m")
    flat_idx = pd.date_range("2026-11-02", periods=300, freq="5min", tz="UTC")
    flat = pd.DataFrame({"open": 100.0, "high": 100.0, "low": 100.0, "close": 100.0,
                         "volume": 0.0}, index=flat_idx)
    flat_base = pd.DataFrame({"open": 100.0, "high": 100.0, "low": 100.0, "close": 100.0,
                              "volume": 0.0},
                             index=pd.date_range("2026-11-02", periods=1500, freq="1min",
                                                 tz="UTC"))
    no_taker = df.drop(columns=["taker_buy_volume"])
    nan_taker = df.assign(taker_buy_volume=np.nan)
    rng = np.random.default_rng(0)
    holes = df.drop(index=df.index[rng.choice(len(df), size=60, replace=False)])
    holes = holes.drop(index=holes.index[100:160])
    naive = df.copy()
    naive.index = naive.index.tz_localize(None)
    upper = df.rename(columns=str.upper)
    forming = df.copy()
    forming.loc[forming.index[-1], "complete"] = False
    return {
        "vacío": (pd.DataFrame(), ctx),
        "vacío_con_columnas": (df.iloc[:0], ctx),
        "5_velas": (df.iloc[:5], ctx),
        "plano_volumen_0": (flat, make_ctx(flat_base, "5m")),
        "sin_taker": (no_taker, ctx),
        "taker_nan": (nan_taker, ctx),
        "con_huecos": (holes, ctx),
        "sin_base_1m": (df, make_ctx(None, "5m")),
        "índice_naive": (naive, ctx),
        "columnas_mayúsculas": (upper, ctx),
        "última_en_formación": (forming, ctx),
    }


DEGENERATE = _degenerate_frames()


class TestRobustez:
    """(d) nunca lanza por datos; status claro cuando faltan velas."""

    @pytest.mark.parametrize("case", sorted(DEGENERATE))
    def test_no_lanza(self, sid, case):
        df, ctx = DEGENERATE[case]
        res = get_strategy(sid).analyze(df, None, ctx)
        assert res.problems() == []
        payload = run(sid, df, None, ctx)
        json.dumps(payload, allow_nan=False)
        if case in ("vacío", "vacío_con_columnas", "5_velas"):
            assert res.status == "insufficient_data"
            assert "Datos insuficientes" in res.message
            assert payload["signals"] == [] and payload["proposal"] is None
            assert payload["stats"] is None
        else:
            assert res.status == "ok"
            assert res.checklist and res.panel

    def test_plano_sin_senales(self, sid):
        df, ctx = DEGENERATE["plano_volumen_0"]
        res = get_strategy(sid).analyze(df, None, ctx)
        assert res.signals == () and res.proposal is None


class TestVelaEnFormacion:
    """(e) ninguna señal sobre una vela con complete=False."""

    def test_ultima_vela_incompleta(self, sid, scenario: Scenario):
        strat = get_strategy(sid)
        full = strat.analyze(scenario.df, None, scenario.ctx)
        if not full.signals:
            pytest.skip("el escenario no produce señales para esta estrategia")
        last = full.signals[-1]
        pos = int(np.flatnonzero(epoch_seconds(scenario.df.index) == last.bar_time)[0])
        sub, ctx = scenario.prefix(pos + 1)
        sub = sub.copy()
        sub.loc[sub.index[-1], "complete"] = False
        res = strat.analyze(sub, None, ctx)
        assert all(s.bar_time != last.bar_time for s in res.signals)
        complete = sub["complete"].to_numpy(dtype=bool)
        times = epoch_seconds(sub.index)
        incomplete_t = set(times[~complete].tolist())
        assert not any(s.bar_time in incomplete_t for s in res.signals)

    def test_propuesta_sobre_ultima_cerrada(self, sid, scenario: Scenario):
        strat = get_strategy(sid)
        full = strat.analyze(scenario.df, None, scenario.ctx)
        if not full.signals:
            pytest.skip("el escenario no produce señales para esta estrategia")
        last = full.signals[-1]
        pos = int(np.flatnonzero(epoch_seconds(scenario.df.index) == last.bar_time)[0])
        sub, ctx = scenario.prefix(pos + 1)
        res = strat.analyze(sub, None, ctx)
        assert res.proposal is not None
        assert res.proposal.signal == last
        assert res.proposal.bars_left >= 1
        d = res.to_dict()["proposal"]
        for key in ("entry", "stop", "targets", "rr", "rr_net", "cost_r", "breakeven_winrate",
                    "risk", "risk_pct", "viable", "warnings", "valid_until", "bars_left",
                    "invalidation", "reason"):
            assert key in d


class TestOverlays:
    """(f) series alineadas a t, ids únicos, paneles referenciados existentes, roles válidos."""

    def test_alineacion(self, sid, scenario: Scenario):
        res = get_strategy(sid).analyze(scenario.df, None, scenario.ctx)
        d = res.to_dict()
        n = len(d["t"])
        assert n == len(scenario.df)
        panes = {"price"} | {p["id"] for p in d["panes"]}
        ids = [o["id"] for o in d["overlays"]]
        assert len(ids) == len(set(ids))
        types = set()
        for o in d["overlays"]:
            types.add(o["type"])
            assert o["pane"] in panes
            assert o["role"] in ROLES
            for key in ("values", "upper", "lower", "bar_roles"):
                if o.get(key) is not None:
                    assert len(o[key]) == n, (o["id"], key)
            for it in o.get("items", []):
                assert it.get("role") is None or it["role"] in ROLES
        assert "line" in types and "markers" in types
        assert d["t"] == sorted(d["t"])

    def test_tamano_de_checklist_y_panel(self, sid, scenario: Scenario):
        """C4: 2-6 condiciones en la checklist (los filtros apagados no salen) y 6-12
        tarjetas en el panel."""
        res = get_strategy(sid).analyze(scenario.df, None, scenario.ctx)
        assert 2 <= len(res.checklist) <= 6, [c.label for c in res.checklist]
        assert 6 <= len(res.panel) <= 12, [it.label for it in res.panel]

    def test_convenciones_de_nombres_y_roles(self, sid, scenario: Scenario):
        """C3: VWAP, ADX, ATR y señales se llaman y colorean igual en todas (SCHEMA.md)."""
        d = get_strategy(sid).analyze(scenario.df, None, scenario.ctx).to_dict()
        ov = {o["id"]: o for o in d["overlays"]}
        assert ov["signals"]["type"] == "markers" and ov["signals"]["label"] == "Señales"
        if "vwap" in ov:
            assert (ov["vwap"]["role"], ov["vwap"]["label"]) == ("primary", "VWAP de sesión")
        if "adx" in ov:
            assert ov["adx"]["role"] == "primary" and ov["adx"]["pane"] == "regime"
            title = next(p["title"] for p in d["panes"] if p["id"] == "regime")
            assert title.startswith("Régimen")
        for it in d["panel"]:
            if it["label"].startswith("ATR("):
                assert it["group"] in ("Volatilidad", "Filtros"), it
            if it["label"].startswith("ADX("):
                assert it["group"] == "Régimen", it
        groups = {it["group"] for it in d["panel"]}
        assert not groups & {"Filtro", "Sesión actual"}


class TestParams:
    """(g) los defaults son válidos; límites, claves desconocidas y tipos dan ValueError."""

    def test_defaults(self, sid):
        strat = get_strategy(sid)
        p = strat.resolve(None)
        assert set(p) == {s.name for s in strat.param_specs}
        assert strat.resolve(p.to_dict()).to_dict() == p.to_dict()

    def test_limites(self, sid):
        strat = get_strategy(sid)
        for spec in strat.param_specs:
            if spec.min is not None:
                with pytest.raises(ValueError):
                    strat.resolve({spec.name: spec.min - 1})
            if spec.max is not None:
                with pytest.raises(ValueError):
                    strat.resolve({spec.name: spec.max + 1})
            if spec.kind == "choice":
                with pytest.raises(ValueError):
                    strat.resolve({spec.name: "__no_existe__"})
            if spec.kind == "bool":
                with pytest.raises(ValueError):
                    strat.resolve({spec.name: "quizás"})

    def test_como_mucho_nueve_visibles(self, sid):
        specs = get_strategy(sid).param_specs
        visible = [s.name for s in specs if not s.advanced]
        assert 1 <= len(visible) <= MAX_VISIBLE_PARAMS, visible
        meta = get_strategy(sid).meta()
        assert [p["name"] for p in meta["params"] if not p["advanced"]] == visible

    def test_clave_desconocida(self, sid, scenario: Scenario):
        with pytest.raises(ValueError):
            get_strategy(sid).analyze(scenario.df, {"no_existe": 1}, scenario.ctx)


class TestDeterminismo:
    """(h) dos ejecuciones idénticas producen exactamente el mismo JSON."""

    def test_mismo_json(self, sid, scenario: Scenario):
        a = json.dumps(run(sid, scenario.df, None, scenario.ctx), sort_keys=True)
        b = json.dumps(run(sid, scenario.df.copy(), None, scenario.ctx), sort_keys=True)
        assert a == b


class TestEvaluacionGenerica:
    def test_outcomes_y_conteos(self, sid, scenario: Scenario):
        payload = run(sid, scenario.df, None, scenario.ctx)
        stats = payload["stats"]
        assert stats is not None and stats["resolution"] == "1m"
        counts = stats["counts"]
        assert counts["signals"] == sum(
            counts[k] for k in ("closed", "open", "no_fill", "skipped"))
        assert stats["all"]["n"] == counts["closed"]
        for s in payload["signals"]:
            assert s["outcome"] is not None
            if s["outcome"]["status"] == "closed":
                assert s["outcome"]["entry_time"] >= s["signal_time"]

    def test_sin_base_usa_el_tf(self, sid, scenario: Scenario):
        payload = run(sid, scenario.df, None, scenario.ctx.with_base(None))
        if payload["stats"] is not None:
            assert payload["stats"]["resolution"] == scenario.ctx.tf


class TestVentanaVisible:
    """B3: run(tail=N) calcula sobre todo el df y recorta el payload a las N últimas velas."""

    def test_tail_es_un_recorte_del_completo(self, sid, scenario: Scenario):
        full = run(sid, scenario.df, None, scenario.ctx)
        tail = 150
        part = run(sid, scenario.df, None, scenario.ctx, tail=tail)
        json.dumps(part, allow_nan=False)
        t0 = full["t"][-tail]
        assert part["t"] == full["t"][-tail:]
        assert part["meta"]["n_bars"] == tail
        assert part["meta"]["n_bars_total"] == len(full["t"])
        assert part["candles"] == {k: v[-tail:] for k, v in full["candles"].items()}
        assert part["stats"] == full["stats"]  # estadísticas sobre TODAS las señales
        assert part["proposal"] == full["proposal"]
        assert part["signals"] == [s for s in full["signals"] if s["t"] >= t0]
        for a, b in zip(full["overlays"], part["overlays"], strict=True):
            assert a["id"] == b["id"]
            for key in ("values", "upper", "lower", "bar_roles"):
                if a.get(key) is not None:
                    assert b[key] == a[key][-tail:]
            for it in b.get("items", []):
                if "t" in it:
                    assert it["t"] >= t0
                if "t0" in it:
                    assert it["t0"] >= t0 and (it["t1"] is None or it["t1"] >= t0)

    def test_stats_informan_su_ventana(self, sid, scenario: Scenario):
        payload = run(sid, scenario.df, None, scenario.ctx, tail=100)
        stats = payload["stats"]
        times = epoch_seconds(scenario.df.index)
        assert stats["from"] == int(times[0])
        assert stats["to"] == int(times[-1]) + scenario.ctx.tf_seconds
        assert stats["bars"] == len(scenario.df)
        assert stats["days"] == pytest.approx((stats["to"] - stats["from"]) / 86400, abs=1e-3)

    def test_history_bars(self, sid):
        strat = get_strategy(sid)
        p = strat.resolve(None)
        meta = strat.meta()
        for tf, minutes in (("1m", 1), ("5m", 5), ("1h", 60)):
            n = strat.history_bars(p, minutes)
            assert n >= max(strat.min_bars, strat.warmup_bars(p))
            assert meta["history_bars"][tf] == n == history_bars(sid, None, tf)
        # 2h / 4h: publicadas solo si la estrategia se calcula ahí (las de sesión, no)
        assert list(meta["history_bars"]) == meta["tfs"] == list(strat.supported_tfs())
        for tf, minutes in (("2h", 120), ("4h", 240)):
            assert (tf in meta["history_bars"]) is (not strat.session_based)
            if tf in meta["history_bars"]:
                assert meta["history_bars"][tf] == strat.history_bars(p, minutes)
        assert strat.history_bars(p, 240) >= max(strat.min_bars, strat.warmup_bars(p))

    def test_tail_invalido(self, sid, scenario: Scenario):
        with pytest.raises(ValueError):
            run(sid, scenario.df, None, scenario.ctx, tail=0)
