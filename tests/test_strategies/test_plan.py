"""make_signal (stop híbrido, redondeo a tick, viabilidad por costes) y select_proposal."""
from __future__ import annotations

import pandas as pd
import pytest

from strategies import StrategyContext
from strategies.base import prepare_frame
from strategies.plan import (
    Rejected,
    StopRules,
    collect_rejections,
    cost_min_distance,
    make_signal,
    round_price,
    select_proposal,
)
from strategies.types import Signal

T0 = pd.Timestamp("2026-11-02 10:00", tz="UTC")
CTX = StrategyContext(symbol="BTCUSDT", tf="5m", tick_size=0.1)


def frame(closes: list[float], *, last_complete: bool = True,
          highs: list[float] | None = None, lows: list[float] | None = None) -> pd.DataFrame:
    n = len(closes)
    idx = pd.date_range(T0, periods=n, freq="5min")
    df = pd.DataFrame({
        "open": closes, "close": closes,
        "high": highs if highs is not None else [c + 1 for c in closes],
        "low": lows if lows is not None else [c - 1 for c in closes],
        "volume": 1.0,
    }, index=idx)
    df["complete"] = [True] * (n - 1) + [last_complete]
    return prepare_frame(df)


DF = frame([1000.0] * 10)
NO_ATR = StopRules(min_atr=0.0, max_atr=float("inf"), min_stop_from_cost=False)


class TestRoundPrice:
    @pytest.mark.parametrize("price, mode, expected", [
        (100.04, "nearest", 100.0), (100.05, "up", 100.1), (100.05, "down", 100.0),
        (100.1, "down", 100.1), (100.1, "up", 100.1),  # ya en la rejilla: no se mueve
        (99.99, "up", 100.0),
    ])
    def test_modos(self, price, mode, expected):
        assert round_price(price, 0.1, mode) == pytest.approx(expected)

    def test_tick_no_decimal(self):
        assert round_price(2651.237, 0.25, "down") == pytest.approx(2651.0)
        assert round_price(2651.237, 0.25, "up") == pytest.approx(2651.25)


class TestMakeSignal:
    def test_largo_con_rr(self):
        # entrada = cierre 1000; stop 990.04 → redondea ALEJÁNDOSE: 990.0; riesgo 10; T1 = 1020
        s = make_signal(DF, 5, CTX, side="long", stop=990.04, rr=2.0, reason="r",
                        rules=NO_ATR)
        assert isinstance(s, Signal)
        assert (s.entry, s.stop, s.targets) == (1000.0, 990.0, (1020.0,))
        assert s.economics.rr == pytest.approx(2.0)
        bar = int(DF.index[5].timestamp())
        assert s.bar_time == bar and s.signal_time == bar + 300
        assert s.expires_at == bar + 600 and s.id == f"{bar}-long"

    def test_corto_con_objetivo_estructural(self):
        # stop 1010.01 → arriba 1010.1; T1 975.06 → hacia la entrada (arriba) 975.1
        s = make_signal(DF, 5, CTX, side="short", stop=1010.01, target=975.06, reason="r",
                        rules=NO_ATR)
        assert isinstance(s, Signal)
        assert s.stop == pytest.approx(1010.1) and s.targets == (pytest.approx(975.1),)

    def test_amplia_a_minimo_atr(self):
        # ATR 10, stop estructural a 3 → se amplía a 1 ATR = 10 y lo avisa
        s = make_signal(DF, 5, CTX, side="long", stop=997.0, rr=2.0, atr=10.0, reason="r",
                        rules=StopRules(min_stop_from_cost=False))
        assert isinstance(s, Signal)
        assert s.stop == pytest.approx(990.0)
        assert any("ampliado" in w for w in s.warnings)

    def test_rechaza_stop_mayor_que_max_atr(self):
        res = make_signal(DF, 5, CTX, side="long", stop=960.0, rr=2.0, atr=10.0, reason="r")
        assert isinstance(res, Rejected) and "máximo" in res.reason

    def test_rechaza_atr_no_disponible(self):
        res = make_signal(DF, 5, CTX, side="long", stop=990.0, rr=2.0, atr=float("nan"),
                          reason="r")
        assert isinstance(res, Rejected)

    def test_rechaza_vela_en_formacion(self):
        df = frame([1000.0] * 10, last_complete=False)
        res = make_signal(df, 9, CTX, side="long", stop=990.0, rr=2.0, reason="r",
                          rules=NO_ATR)
        assert isinstance(res, Rejected) and "formación" in res.reason

    @pytest.mark.parametrize("kw", [
        dict(side="long", stop=1001.0, rr=2.0),           # stop por encima en un largo
        dict(side="short", stop=999.0, rr=2.0),           # stop por debajo en un corto
        dict(side="long", stop=990.0, target=999.0),      # objetivo por debajo de la entrada
        dict(side="long", stop=990.0),                    # sin objetivo
        dict(side="long", stop=990.0, rr=2.0, entry_type="limit"),  # limit sin precio
    ])
    def test_rechazos(self, kw):
        res = make_signal(DF, 5, CTX, reason="r", rules=NO_ATR, **kw)
        assert isinstance(res, Rejected)

    def test_corto_con_objetivo_bajo_cero(self):
        # riesgo 600 × 2R: el objetivo saldría en −200; se descarta la señal, no revienta
        res = make_signal(DF, 5, CTX, side="short", stop=1600.0, rr=2.0, reason="r",
                          rules=NO_ATR)
        assert isinstance(res, Rejected) and "por debajo de cero" in res.reason
        assert isinstance(make_signal(DF, 5, CTX, side="short", stop=1600.0, target=-5.0,
                                      reason="r", rules=NO_ATR), Rejected)
        t2 = make_signal(DF, 5, CTX, side="short", stop=1010.0, target=980.0, target2=-5.0,
                         reason="r", rules=NO_ATR)
        assert isinstance(t2, Signal) and t2.targets == (980.0,)

    def test_min_rr(self):
        res = make_signal(DF, 5, CTX, side="long", stop=990.0, target=1005.0, min_rr=1.0,
                          reason="r", rules=NO_ATR)
        assert isinstance(res, Rejected) and "R:R" in res.reason

    def test_t2_mas_alla_de_t1(self):
        ok = make_signal(DF, 5, CTX, side="long", stop=990.0, rr=1.0, target2=1030.0,
                         reason="r", rules=NO_ATR)
        assert isinstance(ok, Signal) and ok.targets == (1010.0, 1030.0)
        bad = make_signal(DF, 5, CTX, side="long", stop=990.0, rr=2.0, target2=1015.0,
                          reason="r", rules=NO_ATR)
        assert isinstance(bad, Signal) and bad.targets == (1020.0,)
        assert any("T2" in w for w in bad.warnings)

    def test_inviable_por_costes_con_numeros(self):
        # riesgo 1 sobre 1000 (0,1 %): coste = (6 pb·1000 + 6 pb·999)/1 = 1.1994 R
        s = make_signal(DF, 5, CTX, side="long", stop=999.0, rr=3.0, reason="r",
                        rules=NO_ATR)
        assert isinstance(s, Signal)
        assert not s.viable
        assert s.economics.cost_r == pytest.approx(1.1994)
        assert any("1.20R" in w and "5m" in w for w in s.warnings)

    def test_viable_con_stop_amplio(self):
        s = make_signal(DF, 5, CTX, side="long", stop=980.0, rr=2.0, reason="r",
                        rules=NO_ATR)
        assert isinstance(s, Signal) and s.viable
        assert s.economics.cost_r == pytest.approx((0.6 + 0.588) / 20)

    def test_min_stop_bps(self):
        s = make_signal(DF, 5, CTX, side="long", stop=999.9, rr=1.0, reason="r",
                        rules=StopRules(min_atr=0.0, max_atr=float("inf"), min_stop_bps=50.0,
                                        min_stop_from_cost=False))
        assert isinstance(s, Signal) and s.stop == pytest.approx(995.0)

    def test_min_rr_es_neto(self):
        # riesgo 20 (2 %), T1 a 1R bruto: costes 6 pb·1000 + 2 pb·1020 → 0,0804/20... neto < 1
        res = make_signal(DF, 5, CTX, side="long", stop=980.0, rr=1.0, min_rr=1.0,
                          reason="r", rules=NO_ATR)
        assert isinstance(res, Rejected) and res.kind == "rr" and "neto" in res.reason
        ok = make_signal(DF, 5, CTX, side="long", stop=980.0, rr=1.2, min_rr=1.0,
                         reason="r", rules=NO_ATR)
        assert isinstance(ok, Signal) and ok.economics.rr_net >= 1.0

    def test_promote_t2(self):
        # entrada 1000, stop 980 (riesgo 20): T1 1010 (0,5R bruto) no paga 1R neto; T2 1040
        # (2R bruto) sí -> con promote_t2 T2 pasa a ser el único objetivo
        kw = dict(side="long", stop=980.0, target=1010.0, target2=1040.0, min_rr=1.0,
                  reason="r", rules=NO_ATR)
        res = make_signal(DF, 5, CTX, **kw)
        assert isinstance(res, Rejected) and res.kind == "rr"
        ok = make_signal(DF, 5, CTX, promote_t2=True, **kw)
        assert isinstance(ok, Signal) and ok.targets == (1040.0,)
        assert ok.economics.rr_net >= 1.0 and any("pasa a T2" in w for w in ok.warnings)
        # si T2 tampoco paga, se descarta igual
        no = make_signal(DF, 5, CTX, promote_t2=True, **{**kw, "target2": 1015.0})
        assert isinstance(no, Rejected)


class TestStopMinimoPorCoste:
    """B1: el stop se amplía hasta que cost_r ≤ max_cost_r (o la señal se rechaza)."""

    RULES = StopRules(min_atr=0.0, max_atr=float("inf"))  # min_stop_from_cost=True por defecto

    def test_distancia_minima_a_mano(self):
        # largo a mercado: (6 + 6) pb · 1000 / (1e4·0,35 + 6) = 12000 / 3506 = 3,4227
        assert cost_min_distance(1000.0, "long", "market", CTX.costs, 0.35) == pytest.approx(
            12000 / 3506)
        # corto: 12000 / (3500 - 6) = 3,4345; limit: (2 + 6) pb → 8000 / 3506
        assert cost_min_distance(1000.0, "short", "market", CTX.costs, 0.35) == pytest.approx(
            12000 / 3494)
        assert cost_min_distance(1000.0, "long", "limit", CTX.costs, 0.35) == pytest.approx(
            8000 / 3506)

    def test_amplia_y_conserva_rr(self):
        # stop a 1 (10 pb) → se amplía a 3,4227 → 996,577 → redondeo hacia fuera 996,5
        s = make_signal(DF, 5, CTX, side="long", stop=999.0, rr=2.0, reason="r",
                        rules=self.RULES)
        assert isinstance(s, Signal)
        assert s.stop == pytest.approx(996.5) and s.targets == (pytest.approx(1007.0),)
        assert s.economics.rr == pytest.approx(2.0)
        assert s.viable and s.economics.cost_r <= 0.35
        assert any("comisiones" in w and "pb" in w for w in s.warnings)

    def test_corto_amplia(self):
        s = make_signal(DF, 5, CTX, side="short", stop=1001.0, rr=2.0, reason="r",
                        rules=self.RULES)
        assert isinstance(s, Signal) and s.stop == pytest.approx(1003.5)
        assert s.economics.cost_r <= 0.35

    def test_no_cabe_en_la_estructura(self):
        # ATR 1, máximo 3 ATR: el stop viable (3,42) no cabe → rechazo por coste
        res = make_signal(DF, 5, CTX, side="long", stop=999.0, rr=2.0, atr=1.0,
                          reason="r", rules=StopRules(min_atr=0.5, max_atr=3.0))
        assert isinstance(res, Rejected) and res.kind == "cost"

    def test_objetivo_estructural_insuficiente(self):
        # stop ampliado a 3,5: un T1 estructural a +4 da R:R neto < 1 → rechazo por coste
        res = make_signal(DF, 5, CTX, side="long", stop=999.0, target=1004.0, min_rr=1.0,
                          reason="r", rules=self.RULES)
        assert isinstance(res, Rejected) and res.kind == "cost"
        ok = make_signal(DF, 5, CTX, side="long", stop=999.0, target=1010.0, min_rr=1.0,
                         reason="r", rules=self.RULES)
        assert isinstance(ok, Signal) and ok.viable

    def test_stop_amplio_no_cambia(self):
        s = make_signal(DF, 5, CTX, side="long", stop=980.0, rr=2.0, reason="r",
                        rules=self.RULES)
        assert isinstance(s, Signal) and s.stop == 980.0 and not s.warnings

    def test_registro_de_rechazos(self):
        with collect_rejections() as log:
            make_signal(DF, 5, CTX, side="long", stop=999.0, rr=2.0, atr=1.0, reason="r")
            make_signal(DF, 5, CTX, side="long", stop=999.0, rr=3.0, atr=1.0, reason="r")
            make_signal(DF, 6, CTX, side="long", stop=990.0, reason="r")  # sin objetivo
        assert log.count("cost") == 1  # misma vela y lado: un solo setup
        assert log.count("cost", accepted={(5, "long")}) == 0


class TestRechazosEnAnalyze:
    def test_cuenta_y_nota(self):
        from strategies import Analysis, Strategy

        class Tight(Strategy):
            id = "tight_test"
            name = summary = description = evidence_note = "t"
            category = "trend"
            recommended_tfs = ("5m",)
            evidence = "folclore"
            min_bars = 3

            def compute(self, df, params, ctx):  # type: ignore[no-untyped-def]
                sigs = []
                for pos in range(len(df)):
                    res = make_signal(df, pos, ctx, side="long", stop=999.0, rr=2.0,
                                      atr=1.0, reason="r")
                    if isinstance(res, Signal):
                        sigs.append(res)
                return Analysis(signals=sigs)

        res = Tight().analyze(DF, None, CTX)
        # min_bars = 3 → primera vela operable = 2: se cuentan las velas 2..9
        assert res.signals == () and res.rejected_by_cost == 8
        assert any("8 setups descartados" in n for n in res.notes)
        assert res.to_dict()["meta"]["rejected_by_cost"] == 8


class TestCalentamientoImpuesto:
    """B2: analyze descarta las señales anteriores a max(min_bars, warmup_bars) − 1."""

    def _strategy(self, warm: int):  # type: ignore[no-untyped-def]
        from strategies import Analysis, Strategy

        class Every(Strategy):
            id = "every_test"
            name = summary = description = evidence_note = "e"
            category = "trend"
            recommended_tfs = ("5m",)
            evidence = "folclore"
            min_bars = 3

            def warmup_bars(self, params):  # type: ignore[no-untyped-def]
                return warm

            def compute(self, df, params, ctx):  # type: ignore[no-untyped-def]
                sigs = [make_signal(df, pos, ctx, side="long", stop=980.0, rr=2.0,
                                    reason="r", rules=NO_ATR) for pos in range(len(df))]
                return Analysis(signals=[s for s in sigs if isinstance(s, Signal)])

        return Every()

    @pytest.mark.parametrize("warm, first", [(2, 2), (6, 5)])
    def test_primera_senal(self, warm, first):
        res = self._strategy(warm).analyze(DF, None, CTX)
        times = [int(t.timestamp()) for t in DF.index]
        assert [s.bar_time for s in res.signals] == times[first:]

    def test_make_signal_rechaza_dentro_del_calentamiento(self):
        with collect_rejections(first_pos=5) as log:
            early = make_signal(DF, 4, CTX, side="long", stop=980.0, rr=2.0, reason="r")
            late = make_signal(DF, 5, CTX, side="long", stop=980.0, rr=2.0, reason="r")
        assert isinstance(early, Rejected) and "calentamiento" in early.reason
        assert isinstance(late, Signal) and log.items == []


class TestSelectProposal:
    def _signal(self, df: pd.DataFrame, pos: int, **kw: object) -> Signal:
        s = make_signal(df, pos, CTX, side="long", stop=990.0, rr=2.0, reason="r",
                        rules=NO_ATR, **kw)  # type: ignore[arg-type]
        assert isinstance(s, Signal)
        return s

    def test_senal_de_la_ultima_cerrada(self):
        sig = self._signal(DF, 9)
        plan = select_proposal((sig,), DF, CTX)
        assert plan is not None and plan.signal == sig and plan.bars_left == 1
        assert plan.valid_until == sig.expires_at and plan.last_price == 1000.0

    def test_con_vela_en_formacion_sigue_valida(self):
        df = frame([1000.0] * 10 + [1002.0], last_complete=False)
        sig = self._signal(df, 9)
        plan = select_proposal((sig,), df, CTX)
        assert plan is not None and plan.last_price == 1002.0

    def test_expirada(self):
        sig = self._signal(DF, 8)  # expira al cierre de la vela 9 = as_of
        assert select_proposal((sig,), DF, CTX) is None

    def test_validez_de_varias_velas(self):
        sig = self._signal(DF, 7, expiry_bars=3)
        plan = select_proposal((sig,), DF, CTX)
        assert plan is not None and plan.bars_left == 1

    def test_invalidada_por_tocar_el_stop(self):
        lows = [999.0] * 10 + [989.0]
        df = frame([1000.0] * 10 + [995.0], last_complete=False, lows=lows)
        sig = self._signal(df, 9)
        assert select_proposal((sig,), df, CTX) is None

    def test_invalidada_por_tocar_el_objetivo(self):
        highs = [1001.0] * 10 + [1021.0]
        df = frame([1000.0] * 10 + [1015.0], last_complete=False, highs=highs)
        sig = self._signal(df, 9)
        assert select_proposal((sig,), df, CTX) is None

    def test_sin_senales(self):
        assert select_proposal((), DF, CTX) is None

    def test_cancelada_por_cierre_mas_alla(self):
        # B6: limit 995 válida 3 velas, cancelable si una vela cierra por debajo de 993
        def lim(df: pd.DataFrame, pos: int = 7) -> Signal:
            return self._signal(df, pos, entry=995.0, entry_type="limit", expiry_bars=3,
                                cancel_if_close_beyond=993.0)

        df_ok = frame([1000.0] * 8 + [994.0, 1000.0, 1000.0], last_complete=False)
        assert select_proposal((lim(df_ok),), df_ok, CTX) is not None
        df_out = frame([1000.0] * 8 + [992.5, 1000.0, 1000.0], last_complete=False)
        assert select_proposal((lim(df_out),), df_out, CTX) is None
        # la vela en formación no cuenta: su cierre aún puede cambiar
        df_live = frame([1000.0] * 10 + [992.5], last_complete=False)
        assert select_proposal((lim(df_live, 9),), df_live, CTX) is not None
