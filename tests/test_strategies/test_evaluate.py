"""evaluate_signals: costes maker/taker, anti-solape, señales abiertas, no_fill, sin base 1m."""
from __future__ import annotations

import json

import pandas as pd
import pytest

from strategies import EvalConfig, StrategyContext, evaluate_signals
from strategies.base import prepare_frame
from strategies.exits import ExitPolicy
from strategies.plan import StopRules, make_signal
from strategies.types import Signal, _Fmt

T0 = pd.Timestamp("2026-11-02 10:00", tz="UTC")
CTX = StrategyContext(symbol="X", tf="5m", tick_size=0.01)
NO_ATR = StopRules(min_atr=0.0, max_atr=float("inf"), min_stop_from_cost=False)
TF = prepare_frame(pd.DataFrame(
    {"open": 100.0, "high": 100.5, "low": 99.5, "close": 100.0, "volume": 1.0},
    index=pd.date_range(T0, periods=12, freq="5min"),
))


def sig(pos: int, side: str = "long", **kw: object) -> Signal:
    base: dict[str, object] = dict(stop=99.0 if side == "long" else 101.0, rr=2.0)
    base.update(kw)
    s = make_signal(TF, pos, CTX, side=side, reason="test", rules=NO_ATR,  # type: ignore[arg-type]
                    **base)  # type: ignore[arg-type]
    assert isinstance(s, Signal), s
    return s


def bars_1m(rows: list[tuple[int, float, float, float, float]]) -> pd.DataFrame:
    """Velas 1m desde filas (minuto desde T0, o, h, l, c)."""
    idx = pd.DatetimeIndex([T0 + pd.Timedelta(minutes=m) for m, *_ in rows])
    return pd.DataFrame([r[1:] for r in rows], columns=["open", "high", "low", "close"],
                        index=idx).assign(volume=1.0)


def flat(m0: int, m1: int, price: float = 100.0) -> list[tuple[int, float, float, float, float]]:
    return [(m, price, price + 0.2, price - 0.2, price) for m in range(m0, m1)]


class TestCostes:
    def test_target_neto_de_comisiones(self):
        # largo a mercado: llena al open de la vela 1m de las 10:05 (100.0); en 10:12 el
        # high 102.5 atraviesa T1 = 102 → bruto +2R; costes 6 pb·100 + 2 pb·102 = 0.0804
        rows = flat(0, 12) + [(12, 100.0, 102.5, 99.9, 102.3)] + flat(13, 30, 102.3)
        ev = evaluate_signals([sig(0)], bars_1m(rows), CTX)
        o = ev.outcomes[0]
        assert o.status == "closed" and o.exit_reason == "target"
        assert o.entry_time == int((T0 + pd.Timedelta(minutes=5)).timestamp())
        assert o.entry_price == pytest.approx(100.0) and o.exit_price == pytest.approx(102.0)
        assert o.r_gross == pytest.approx(2.0)
        assert o.r_net == pytest.approx(2.0 - 0.0804)
        assert o.holding_minutes == 8 and o.bars_held == 2
        assert ev.all.n == 1 and ev.total_r == pytest.approx(1.9196)
        assert ev.resolution == "1m"

    def test_stop_neto_de_comisiones(self):
        rows = flat(0, 8) + [(8, 100.0, 100.1, 98.9, 99.0)] + flat(9, 20, 99.0)
        o = evaluate_signals([sig(0)], bars_1m(rows), CTX).outcomes[0]
        # bruto −1R; costes 6 pb·100 + 6 pb·99 = 0.1194
        assert o.exit_reason == "stop" and o.r_net == pytest.approx(-1.1194)

    def test_salida_por_tiempo(self):
        rows = flat(0, 40, 100.3)
        o = evaluate_signals([sig(0, max_hold_bars=2)], bars_1m(rows), CTX).outcomes[0]
        # entra 10:05 a 100.3; sale al cierre de la vela que alcanza 10:15 (2 velas de 5m)
        assert o.exit_reason == "time" and o.holding_minutes == 10
        assert o.exit_time == int((T0 + pd.Timedelta(minutes=15)).timestamp())


class TestCancelarPorCierre:
    """B6: una limit pendiente se cancela si una vela del TF cierra más allá del nivel."""

    def lim(self, **kw: object) -> Signal:
        base: dict[str, object] = dict(entry=99.5, entry_type="limit", expiry_bars=4,
                                       stop=98.0, cancel_if_close_beyond=99.0)
        base.update(kw)
        return sig(0, **base)

    # limit de compra en 98,5; la vela 5m [5, 10) cierra en 100,6 y en el minuto 15 el precio
    # cae a 98,0 (cruzaría la limit)
    ESCAPA = (flat(0, 5) + [(m, 100.4, 100.7, 100.3, 100.6) for m in range(5, 10)]
              + flat(10, 15, 100.6) + [(15, 100.0, 100.0, 98.0, 98.4)] + flat(16, 60, 98.4))

    def test_sin_nivel_se_ejecuta(self):
        s = self.lim(entry=98.5, stop=97.0, cancel_if_close_beyond=None)
        o = evaluate_signals([s], bars_1m(self.ESCAPA), CTX).outcomes[0]
        assert o.entry_time == int((T0 + pd.Timedelta(minutes=15)).timestamp())

    def test_nivel_por_encima_cancela_al_escaparse(self):
        # nivel por encima de la entrada: «más allá» es un cierre por ENCIMA (el precio se
        # escapa sin retroceder): 100,6 > 100,5 cancela la orden al cierre (minuto 10)
        s = self.lim(entry=98.5, stop=97.0, cancel_if_close_beyond=100.5)
        o = evaluate_signals([s], bars_1m(self.ESCAPA), CTX).outcomes[0]
        assert o.status == "no_fill" and "cancelada" in o.note
        assert o.exit_time == int((T0 + pd.Timedelta(minutes=10)).timestamp())

    def test_nivel_por_debajo_tras_ejecutar_no_cancela(self):
        # nivel bajo la entrada (el otro lado de la zona): para cerrar por debajo el precio
        # cruza antes la limit, que queda ejecutada; la cancelación solo afecta a órdenes
        # pendientes
        s = self.lim(entry=98.5, stop=97.0, cancel_if_close_beyond=98.2)
        rows = (flat(0, 5) + [(5, 99.0, 99.1, 98.8, 98.9), (6, 98.9, 98.9, 98.0, 98.1)]
                + [(m, 98.1, 98.2, 98.0, 98.1) for m in range(7, 10)] + flat(10, 60, 98.1))
        o = evaluate_signals([s], bars_1m(rows), CTX).outcomes[0]
        assert o.entry_price == pytest.approx(98.5) and o.status != "no_fill"

    def test_mercado_lo_ignora_y_se_serializa(self):
        m = sig(0, cancel_if_close_beyond=99.0)
        assert m.cancel_if_close_beyond is None
        lim = self.lim()
        assert lim.cancel_if_close_beyond == 99.0
        assert lim.to_dict(_Fmt(2))["cancel_if_close_beyond"] == 99.0
        assert m.to_dict(_Fmt(2))["cancel_if_close_beyond"] is None


class TestSolape:
    ROWS = flat(0, 12) + [(12, 100.0, 100.4, 99.6, 100.0)] + flat(13, 20) + \
        [(20, 100.0, 102.5, 99.9, 100.0)] + flat(21, 45) + \
        [(45, 100.0, 102.5, 99.9, 100.0)] + flat(46, 60)

    def test_skip_por_defecto(self):
        # la 1.ª entra a las 10:05 y sale a las 10:21; la 2.ª (10:10) llega con la 1.ª abierta
        a, b, c = sig(0), sig(1), sig(5)
        ev = evaluate_signals([a, b, c], bars_1m(self.ROWS), CTX)
        assert [o.status for o in ev.outcomes] == ["closed", "skipped", "closed"]
        assert ev.counts == {"closed": 2, "open": 0, "no_fill": 0, "skipped": 1, "signals": 3}
        assert ev.all.n == 2

    def test_allow(self):
        a, b = sig(0), sig(1)
        ev = evaluate_signals([a, b], bars_1m(self.ROWS), CTX, config=EvalConfig(overlap="allow"))
        assert [o.status for o in ev.outcomes] == ["closed", "closed"]

    def test_orden_de_entrada_se_conserva(self):
        a, b = sig(0), sig(1)
        ev = evaluate_signals([b, a], bars_1m(self.ROWS), CTX)
        assert [o.signal_id for o in ev.outcomes] == [b.id, a.id]
        assert [o.status for o in ev.outcomes] == ["skipped", "closed"]

    def test_solo_viables(self):
        bad = sig(0, stop=99.9)  # riesgo 0,1 % → coste > 0,35R → no viable
        assert not bad.viable
        ev = evaluate_signals([bad], bars_1m(self.ROWS), CTX,
                              config=EvalConfig(only_viable=True))
        assert ev.outcomes[0].status == "skipped"


class TestAbiertasYSinLlenar:
    def test_abierta_bloquea_las_siguientes(self):
        rows = flat(0, 30)  # nunca toca stop (99) ni target (102); max_hold 48 velas
        ev = evaluate_signals([sig(0), sig(3)], bars_1m(rows), CTX)
        assert [o.status for o in ev.outcomes] == ["open", "skipped"]
        assert ev.all.n == 0 and ev.total_r == 0.0

    def test_abierta_ejecutada_trae_la_entrada(self):
        # B5: señal en la vela 0 (5m) -> mercado al open del minuto 5 = 100,0
        ev = evaluate_signals([sig(0)], bars_1m(flat(0, 30)), CTX)
        o = ev.outcomes[0]
        assert o.status == "open" and "posición abierta" in o.note
        assert o.entry_time == int((T0 + pd.Timedelta(minutes=5)).timestamp())
        assert o.entry_price == pytest.approx(100.0)
        assert o.exit_time is None and o.r_net is None

    def test_limit_pendiente_sin_entrada(self):
        # limit en 99,5 vigente 2 velas (10 min) y velas planas en 100 ± 0,2: aún no cruza
        lim = sig(0, entry=99.5, entry_type="limit", expiry_bars=2)
        o = evaluate_signals([lim], bars_1m(flat(0, 9)), CTX).outcomes[0]
        assert o.status == "open" and o.entry_time is None and o.entry_price is None
        assert "pendiente" in o.note

    def test_limit_ejecutada_y_abierta(self):
        # cruza 99,5 en el minuto 7 (mínimo 99,3): entra a 99,5 y sigue abierta
        lim = sig(0, entry=99.5, entry_type="limit", expiry_bars=2, stop=98.0)
        rows = flat(0, 7) + [(7, 99.8, 99.9, 99.3, 99.6)] + flat(8, 20, 99.6)
        o = evaluate_signals([lim], bars_1m(rows), CTX).outcomes[0]
        assert o.status == "open"
        assert o.entry_time == int((T0 + pd.Timedelta(minutes=7)).timestamp())
        assert o.entry_price == pytest.approx(99.5)

    def test_sin_velas_desde_la_senal(self):
        ev = evaluate_signals([sig(10)], bars_1m(flat(0, 20)), CTX)
        assert ev.outcomes[0].status == "open"

    def test_base_empieza_despues_de_la_senal(self):
        ev = evaluate_signals([sig(0)], bars_1m(flat(30, 60)), CTX)
        assert ev.outcomes[0].status == "open" and "sin velas" in ev.outcomes[0].note

    def test_limit_que_no_llena(self):
        lim = sig(0, entry=99.5, entry_type="limit", expiry_bars=2)
        ev = evaluate_signals([lim, sig(4)], bars_1m(flat(0, 60, 100.0)), CTX)
        assert ev.outcomes[0].status == "no_fill"
        assert ev.outcomes[1].status != "skipped"  # un no_fill no bloquea

    def test_mercado_tras_hueco_no_llena(self):
        # sin velas 1m entre 10:05 y 10:30: la orden a mercado (expira 10:10) no se ejecuta
        rows = flat(0, 5) + flat(30, 60)
        ev = evaluate_signals([sig(0)], bars_1m(rows), CTX)
        assert ev.outcomes[0].status == "no_fill" and "hueco" in ev.outcomes[0].note

    def test_apertura_mas_alla_del_stop_no_entra(self):
        # la vela 1m de ejecución abre a 98.5, ya por debajo del stop 99 del largo
        rows = flat(0, 5) + [(5, 98.5, 98.7, 98.3, 98.6)] + flat(6, 30, 98.6)
        o = evaluate_signals([sig(0)], bars_1m(rows), CTX).outcomes[0]
        assert o.status == "no_fill" and "stop" in o.note

    def test_velas_incompletas_se_ignoran(self):
        rows = flat(0, 12) + [(12, 100.0, 102.5, 99.9, 102.3)]
        base = bars_1m(rows).assign(complete=True)
        base.loc[base.index[-1], "complete"] = False
        ev = evaluate_signals([sig(0)], base, CTX)
        assert ev.outcomes[0].status == "open"


class TestSinBase:
    def test_resuelve_sobre_el_tf(self):
        tf = TF.copy()
        tf.loc[tf.index[3], ["high", "close"]] = [102.5, 102.2]
        ev = evaluate_signals([sig(0)], None, CTX, bars=tf)
        o = ev.outcomes[0]
        assert ev.resolution == "5m"
        assert o.status == "closed" and o.exit_reason == "target"
        assert o.exit_time == int((T0 + pd.Timedelta(minutes=20)).timestamp())

    def test_sin_datos(self):
        ev = evaluate_signals([sig(0)], None, CTX)
        assert ev.outcomes[0].status == "open"


class TestAgregados:
    def test_largos_cortos_y_equity(self):
        rows = flat(0, 12) + [(12, 100.0, 102.5, 99.9, 100.0)] + flat(13, 40, 100.0) + \
            [(40, 100.0, 101.5, 99.9, 101.2)] + flat(41, 60, 101.2)
        long_ = sig(0)  # T1 102 en 10:12 → +2R bruto
        short = sig(7, side="short", stop=101.0, rr=1.0)  # entra 10:40 a 100; stop 101
        ev = evaluate_signals([long_, short], bars_1m(rows), CTX)
        assert ev.outcomes[0].status == "closed"
        o = ev.outcomes[1]
        assert o.status == "closed" and o.exit_reason == "stop"
        assert o.r_gross == pytest.approx(-1.0)
        assert ev.long.n == 1 and ev.short.n == 1 and ev.all.n == 2
        assert [t for t, _ in ev.equity] == sorted(t for t, _ in ev.equity)
        assert ev.equity[-1][1] == pytest.approx(ev.total_r)
        d = ev.to_dict(2)
        json.dumps(d, allow_nan=False)
        assert set(d["outcomes"]) == {long_.id, short.id}
        assert d["long"]["n"] == 1 and d["counts"]["closed"] == 2


def _escenarios_existentes() -> list[tuple[str, list[Signal], pd.DataFrame | None, dict[str, object]]]:
    """Los escenarios sintéticos de las clases de arriba (mismas señales y velas)."""
    lim = TestCancelarPorCierre().lim
    rows_target = flat(0, 12) + [(12, 100.0, 102.5, 99.9, 102.3)] + flat(13, 30, 102.3)
    rows_stop = flat(0, 8) + [(8, 100.0, 100.1, 98.9, 99.0)] + flat(9, 20, 99.0)
    rows_lim = flat(0, 7) + [(7, 99.8, 99.9, 99.3, 99.6)] + flat(8, 20, 99.6)
    rows_bajo = (flat(0, 5) + [(5, 99.0, 99.1, 98.8, 98.9), (6, 98.9, 98.9, 98.0, 98.1)]
                 + [(m, 98.1, 98.2, 98.0, 98.1) for m in range(7, 10)] + flat(10, 60, 98.1))
    rows_ag = flat(0, 12) + [(12, 100.0, 102.5, 99.9, 100.0)] + flat(13, 40, 100.0) + \
        [(40, 100.0, 101.5, 99.9, 101.2)] + flat(41, 60, 101.2)
    tf = TF.copy()
    tf.loc[tf.index[3], ["high", "close"]] = [102.5, 102.2]
    return [
        ("target", [sig(0)], bars_1m(rows_target), {}),
        ("stop", [sig(0)], bars_1m(rows_stop), {}),
        ("tiempo", [sig(0, max_hold_bars=2)], bars_1m(flat(0, 40, 100.3)), {}),
        ("lim_sin_nivel", [lim(entry=98.5, stop=97.0, cancel_if_close_beyond=None)],
         bars_1m(TestCancelarPorCierre.ESCAPA), {}),
        ("lim_cancela", [lim(entry=98.5, stop=97.0, cancel_if_close_beyond=100.5)],
         bars_1m(TestCancelarPorCierre.ESCAPA), {}),
        ("lim_bajo", [lim(entry=98.5, stop=97.0, cancel_if_close_beyond=98.2)],
         bars_1m(rows_bajo), {}),
        ("solape", [sig(0), sig(1), sig(5)], bars_1m(TestSolape.ROWS), {}),
        ("abierta", [sig(0), sig(3)], bars_1m(flat(0, 30)), {}),
        ("lim_pendiente", [sig(0, entry=99.5, entry_type="limit", expiry_bars=2)],
         bars_1m(flat(0, 9)), {}),
        ("lim_abierta", [sig(0, entry=99.5, entry_type="limit", expiry_bars=2, stop=98.0)],
         bars_1m(rows_lim), {}),
        ("lim_no_fill", [sig(0, entry=99.5, entry_type="limit", expiry_bars=2), sig(4)],
         bars_1m(flat(0, 60, 100.0)), {}),
        ("hueco", [sig(0)], bars_1m(flat(0, 5) + flat(30, 60)), {}),
        ("sin_base", [sig(0)], None, {"bars": tf}),
        ("agregados", [sig(0), sig(7, side="short", stop=101.0, rr=1.0)], bars_1m(rows_ag), {}),
    ]


class TestPenetracion:
    """``EvalConfig.limit_penetration_bps``: 0 = comportamiento de siempre, bit a bit."""

    @pytest.mark.parametrize("case", _escenarios_existentes(), ids=lambda c: c[0])
    def test_equivalencia_con_cero(self, case):
        _, signals, base, kw = case
        a = evaluate_signals(signals, base, CTX, **kw)  # type: ignore[arg-type]
        b = evaluate_signals(signals, base, CTX, config=EvalConfig(limit_penetration_bps=0.0),
                             **kw)  # type: ignore[arg-type]
        assert a.outcomes == b.outcomes
        assert json.dumps(a.to_dict(2), sort_keys=True) == json.dumps(b.to_dict(2),
                                                                       sort_keys=True)

    def test_equivalencia_conserva_los_valores_fijados(self):
        # mismos números que TestCostes / TestAbiertasYSinLlenar con el config explícito
        cfg = EvalConfig(limit_penetration_bps=0.0)
        rows = flat(0, 12) + [(12, 100.0, 102.5, 99.9, 102.3)] + flat(13, 30, 102.3)
        o = evaluate_signals([sig(0)], bars_1m(rows), CTX, config=cfg).outcomes[0]
        assert o.r_net == pytest.approx(2.0 - 0.0804) and o.exit_reason == "target"
        lim = sig(0, entry=99.5, entry_type="limit", expiry_bars=2, stop=98.0)
        rows = flat(0, 7) + [(7, 99.8, 99.9, 99.3, 99.6)] + flat(8, 20, 99.6)
        o = evaluate_signals([lim], bars_1m(rows), CTX, config=cfg).outcomes[0]
        assert o.status == "open" and o.entry_price == pytest.approx(99.5)
        assert o.entry_time == int((T0 + pd.Timedelta(minutes=7)).timestamp())

    def test_limite_que_cruza_menos_de_un_pb(self):
        # 1 pb de 99,5 = 0,00995: el low 99,495 (0,5 pb) llena con 0 y no con 1 pb
        lim = sig(0, entry=99.5, entry_type="limit", expiry_bars=2, stop=98.0)
        rows = flat(0, 7) + [(7, 99.8, 99.9, 99.495, 99.6)] + flat(8, 60, 99.7)
        base = bars_1m(rows)
        assert evaluate_signals([lim], base, CTX).outcomes[0].entry_price == pytest.approx(99.5)
        o = evaluate_signals([lim], base, CTX,
                             config=EvalConfig(limit_penetration_bps=1.0)).outcomes[0]
        assert o.status == "no_fill"

    def test_pendiente_con_penetracion_no_trae_entrada(self):
        lim = sig(0, entry=99.5, entry_type="limit", expiry_bars=2, stop=98.0)
        rows = flat(0, 7) + [(7, 99.8, 99.9, 99.495, 99.6)]
        o = evaluate_signals([lim], bars_1m(rows), CTX,
                             config=EvalConfig(limit_penetration_bps=1.0)).outcomes[0]
        assert o.status == "open" and o.entry_price is None and "pendiente" in o.note

    def test_target_cruzado_por_menos_de_un_pb(self):
        # mercado a 100; T1 = 102 y el high 102,01 lo pasa por < 1 pb (102,0102)
        rows = flat(0, 12) + [(12, 100.0, 102.01, 99.9, 101.5)] + flat(13, 60, 101.5)
        a = evaluate_signals([sig(0, max_hold_bars=3)], bars_1m(rows), CTX).outcomes[0]
        assert a.exit_reason == "target"
        b = evaluate_signals([sig(0, max_hold_bars=3)], bars_1m(rows), CTX,
                             config=EvalConfig(limit_penetration_bps=1.0)).outcomes[0]
        assert b.exit_reason == "time" and b.exit_price == pytest.approx(101.5)

    @pytest.mark.parametrize("bad", [-1.0, float("nan")])
    def test_invalida(self, bad):
        with pytest.raises(ValueError):
            EvalConfig(limit_penetration_bps=bad)


# --------------------------------------------------------------------------- política de salida
def _paseo(n: int = 900, seed: int = 3) -> tuple[pd.DataFrame, list[Signal]]:
    """1m aleatorio desde T0 y señales largas / cortas, a mercado y límite, sobre su 5m."""
    import numpy as np

    from intraday import resample_ohlcv

    rng = np.random.default_rng(seed)
    close = 100.0 + np.cumsum(rng.normal(0.0, 0.08, n))
    open_ = np.r_[100.0, close[:-1]]
    wick = np.abs(rng.normal(0.0, 0.05, (2, n)))
    base = pd.DataFrame({"open": open_, "high": np.maximum(open_, close) + wick[0],
                         "low": np.minimum(open_, close) - wick[1], "close": close,
                         "volume": 1.0}, index=pd.date_range(T0, periods=n, freq="1min"))
    tf = prepare_frame(resample_ohlcv(base, 5, base_minutes=1))
    out: list[Signal] = []
    for k, pos in enumerate(range(0, len(tf) - 1, 3)):
        c = float(tf["close"].iloc[pos])
        side = "long" if k % 2 == 0 else "short"
        d = 1.0 if side == "long" else -1.0
        kw: dict[str, object] = dict(stop=round(c - d * 0.6, 2), rr=2.0, max_hold_bars=6)
        if k % 3 == 2:
            kw.update(entry=round(c - d * 0.1, 2), entry_type="limit", expiry_bars=2)
        s = make_signal(tf, pos, CTX, side=side, reason="t", rules=NO_ATR,  # type: ignore[arg-type]
                        **kw)  # type: ignore[arg-type]
        if isinstance(s, Signal):
            out.append(s)
    return base, out


class TestPoliticaDeSalida:
    """``EvalConfig.exit``: neutra = el bracket de siempre; trailing, objetivo, tiempo, opuesta."""

    @pytest.mark.parametrize("case", _escenarios_existentes(), ids=lambda c: c[0])
    @pytest.mark.parametrize("policy", [ExitPolicy(), ExitPolicy(max_hold_mult=1.0),
                                        ExitPolicy(update="1m")],
                             ids=["neutra", "mult1", "gestionada_sin_cambios"])
    def test_neutra_igual_que_sin_politica(self, case, policy):
        # ExitPolicy(update="1m") no es neutra (va por simulate_managed) pero no gestiona
        # nada: debe dar lo mismo que el bracket (mismas convenciones)
        _, signals, base, kw = case
        a = evaluate_signals(signals, base, CTX, **kw)  # type: ignore[arg-type]
        b = evaluate_signals(signals, base, CTX, config=EvalConfig(exit=policy),
                             **kw)  # type: ignore[arg-type]
        assert a == b

    @pytest.mark.parametrize("pen", [0.0, 2.0])
    @pytest.mark.parametrize("overlap", ["skip", "allow"])
    def test_gestionada_sin_cambios_en_un_paseo(self, pen, overlap):
        base, signals = _paseo()
        assert len(signals) > 40
        a = evaluate_signals(signals, base, CTX,
                             config=EvalConfig(overlap=overlap, limit_penetration_bps=pen))
        b = evaluate_signals(signals, base, CTX, config=EvalConfig(
            overlap=overlap, limit_penetration_bps=pen, exit=ExitPolicy(update="1m")))
        assert a == b
        assert a.counts["closed"] > 20

    # largo a mercado en 100 (10:05), stop 99 (R = 1), T1 = 102
    TRAIL_ROWS = flat(0, 5) + [(5, 100.0, 100.5, 99.8, 100.4),
                               (6, 100.4, 103.0, 100.3, 102.8),   # T1 cruzado
                               (7, 102.8, 102.9, 101.9, 102.0)] + flat(8, 60, 102.0)

    def test_trailing_sin_objetivo_y_costes_de_stop(self):
        pol = ExitPolicy(trail_r=1.0, target="none", update="1m")
        o = evaluate_signals([sig(0)], bars_1m(self.TRAIL_ROWS), CTX,
                             config=EvalConfig(exit=pol)).outcomes[0]
        assert o.status == "closed" and o.exit_reason == "trail"
        assert o.exit_price == pytest.approx(102.0) and o.r_gross == pytest.approx(2.0)
        # se cobra como un stop: 6 pb en cada pata (no el maker del objetivo)
        assert o.r_net == pytest.approx(2.0 - 0.0006 * (100.0 + 102.0))

    def test_objetivo_keep_y_multiplo_de_r(self):
        rows = bars_1m(self.TRAIL_ROWS)
        keep = evaluate_signals([sig(0)], rows, CTX, config=EvalConfig(
            exit=ExitPolicy(trail_r=1.0, update="1m"))).outcomes[0]
        assert keep.exit_reason == "target" and keep.exit_price == pytest.approx(102.0)
        assert keep.r_net == pytest.approx(2.0 - 0.0804)
        r15 = evaluate_signals([sig(0)], rows, CTX, config=EvalConfig(
            exit=ExitPolicy(target=1.5))).outcomes[0]
        assert r15.exit_reason == "target" and r15.exit_price == pytest.approx(101.5)

    def test_mercado_invalidado_con_el_objetivo_de_la_politica(self):
        # abre en 101,7: por encima del objetivo 1,5R (101,5) pero no del T1 (102)
        rows = bars_1m(flat(0, 5) + flat(5, 40, 101.7))
        plain = evaluate_signals([sig(0)], rows, CTX).outcomes[0]
        assert plain.status != "no_fill"
        r15 = evaluate_signals([sig(0)], rows, CTX,
                               config=EvalConfig(exit=ExitPolicy(target=1.5))).outcomes[0]
        assert r15.status == "no_fill" and "objetivo" in r15.note
        # sin objetivo solo cuenta el stop
        none = evaluate_signals([sig(0)], bars_1m(flat(0, 5) + flat(5, 40, 103.0)), CTX,
                                config=EvalConfig(exit=ExitPolicy(target="none"))).outcomes[0]
        assert none.status == "open" and none.entry_price == pytest.approx(103.0)

    def test_max_hold_mult(self):
        rows = bars_1m(flat(0, 60, 100.3))
        o = evaluate_signals([sig(0, max_hold_bars=2)], rows, CTX, config=EvalConfig(
            exit=ExitPolicy(max_hold_mult=2.0))).outcomes[0]
        assert o.exit_reason == "time" and o.holding_minutes == 20
        assert o.exit_time == int((T0 + pd.Timedelta(minutes=25)).timestamp())

    def test_salida_opuesta_y_giro_con_anti_solape(self):
        signals = [sig(0), sig(2, side="short", max_hold_bars=4)]
        rows = bars_1m(flat(0, 120))
        plain = evaluate_signals(signals, rows, CTX)
        assert plain.outcomes[1].status == "skipped"
        ev = evaluate_signals(signals, rows, CTX, config=EvalConfig(
            exit=ExitPolicy(opposite_exit=True, target="none")))
        a, b = ev.outcomes
        t15 = int((T0 + pd.Timedelta(minutes=15)).timestamp())
        assert a.exit_reason == "opposite" and a.exit_time == t15
        assert a.r_gross == pytest.approx(0.0)
        assert a.r_net == pytest.approx(-0.0006 * 200.0)  # salida a mercado (taker)
        assert b.status == "closed" and b.entry_time == t15  # entra en la misma apertura
        assert b.exit_reason == "time"


class TestSalidaClasica:
    """``book_times``: salida clásica de la estrategia (``ExitPolicy.book_exit``)."""

    POL = ExitPolicy(book_exit=True, target="none")
    T15 = int((T0 + pd.Timedelta(minutes=15)).timestamp())

    def rows(self) -> pd.DataFrame:
        return bars_1m(flat(0, 15) + flat(15, 80, 100.5))

    def test_motivo_book_y_costes_de_salida_por_tiempo(self):
        o = evaluate_signals([sig(0)], self.rows(), CTX, config=EvalConfig(exit=self.POL),
                             book_times={"long": [self.T15], "short": []}).outcomes[0]
        assert o.status == "closed" and o.exit_reason == "book"
        assert o.exit_time == self.T15 and o.exit_price == pytest.approx(100.5)
        assert o.r_gross == pytest.approx(0.5)
        # a mercado: taker + deslizamiento (6 pb) en cada pata, como una salida por tiempo
        assert o.r_net == pytest.approx(0.5 - 0.0006 * (100.0 + 100.5))

    def test_solo_el_lado_de_la_posicion(self):
        # un momento del lado corto no cierra el largo: sale por tiempo
        o = evaluate_signals([sig(0, max_hold_bars=4)], self.rows(), CTX,
                             config=EvalConfig(exit=self.POL),
                             book_times={"short": [self.T15]}).outcomes[0]
        assert o.exit_reason == "time"

    @pytest.mark.parametrize("config,times", [
        (EvalConfig(), {"long": [1]}),
        (EvalConfig(exit=ExitPolicy()), {"long": [1]}),
        (EvalConfig(exit=ExitPolicy(trail_r=1.0)), {"long": [1]}),
        (EvalConfig(exit=ExitPolicy(book_exit=True)), None),
        (EvalConfig(exit=ExitPolicy(book_exit=True)), {"largo": [1]}),
    ], ids=["sin_politica", "neutra", "sin_book_exit", "sin_tiempos", "lado_invalido"])
    def test_mal_uso(self, config, times):
        with pytest.raises(ValueError, match="book"):
            evaluate_signals([sig(0)], self.rows(), CTX, config=config, book_times=times)
