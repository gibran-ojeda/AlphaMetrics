"""Signal.from_dict: ida y vuelta por el JSON del contrato con evaluación idéntica."""
from __future__ import annotations

import json
from typing import Any

import pandas as pd
import pytest

from strategies import (
    Signal,
    StrategyContext,
    StrategyResult,
    evaluate_signals,
    get_strategy,
)
from strategies.base import prepare_frame
from strategies.plan import StopRules, make_signal
from strategies.types import _Fmt
from systems.trade_costs import CostModel

from .conftest import SCENARIOS, Scenario, build_scenario

#: Las tres pedidas (mercado) + las que cubren limit con cancelación, deadline/trigger y T2.
PEDIDAS = ("rsi_divergence", "opening_range_breakout", "pivot_bounce")
EXTRA = ("fvg_bos_continuation", "session_levels_break", "volume_profile_rotation")


#: Con la zona estándar del RSI (30 / 70) los escenarios no dan divergencias.
PARAMS = {"rsi_divergence": {"rsi_zone": 35.0, "adx_max": 0.0}}


def _analyze(sid: str, sc: Scenario) -> StrategyResult:
    return get_strategy(sid).analyze(sc.df, PARAMS.get(sid), sc.ctx)


def _json_signals(res: StrategyResult) -> list[dict[str, Any]]:
    """Las señales tal como viajan a la SPA (tras serializar a JSON)."""
    payload = json.loads(json.dumps(res.to_dict(), allow_nan=False))
    return list(payload["signals"])


def _roundtrip(res: StrategyResult) -> list[Signal]:
    return [Signal.from_dict(d, res.ctx.costs) for d in _json_signals(res)]


class TestIdaYVueltaEscenarios:
    @pytest.mark.parametrize("sid", PEDIDAS + EXTRA)
    @pytest.mark.parametrize("name", SCENARIOS)
    def test_senal_identica_y_misma_evaluacion(self, sid: str, name: str):
        sc = build_scenario(name)
        res = _analyze(sid, sc)
        back = _roundtrip(res)
        assert back == list(res.signals)  # incluida economics, recalculada exacta
        original = evaluate_signals(res.signals, sc.base_1m, sc.ctx, bars=sc.df)
        rebuilt = evaluate_signals(back, sc.base_1m, sc.ctx, bars=sc.df)
        assert rebuilt.outcomes == original.outcomes
        assert rebuilt.to_dict() == original.to_dict()

    @pytest.mark.parametrize("sid", PEDIDAS + EXTRA)
    def test_hay_senales_que_comprobar(self, sid: str):
        # el test anterior no es trivial: cada estrategia da señales en algún escenario
        assert sum(len(_analyze(sid, build_scenario(n)).signals) for n in SCENARIOS) > 0

    def test_cubre_limit_cancelacion_deadline_trigger_y_t2(self):
        signals = [s for sid in EXTRA for n in SCENARIOS
                   for s in _analyze(sid, build_scenario(n)).signals]
        assert any(s.entry_type == "limit" and s.cancel_if_close_beyond is not None
                   for s in signals)
        assert any(s.deadline is not None for s in signals)
        assert any(s.trigger is not None for s in signals)
        assert any(len(s.targets) > 1 for s in signals)

    def test_sin_base_1m_misma_evaluacion(self):
        sc = build_scenario("rango")
        res = _analyze("pivot_bounce", sc)
        back = _roundtrip(res)
        assert back
        a = evaluate_signals(res.signals, None, sc.ctx, bars=sc.df)
        b = evaluate_signals(back, None, sc.ctx, bars=sc.df)
        assert a.outcomes == b.outcomes and a.resolution == b.resolution == sc.ctx.tf


T0 = pd.Timestamp("2026-11-02 10:00", tz="UTC")
CTX = StrategyContext(symbol="X", tf="5m", tick_size=0.01)
FRAME = prepare_frame(pd.DataFrame(
    {"open": 100.0, "high": 100.5, "low": 99.5, "close": 100.0, "volume": 1.0},
    index=pd.date_range(T0, periods=12, freq="5min"),
))
NO_ATR = StopRules(min_atr=0.0, max_atr=float("inf"), min_stop_from_cost=False)


def _sig(**kw: Any) -> Signal:
    s = make_signal(FRAME, 3, CTX, reason="prueba", rules=NO_ATR, **kw)
    assert isinstance(s, Signal), s
    return s


class TestIdaYVueltaManual:
    def test_stop_con_cancelacion_deadline_t2_y_avisos(self):
        s = _sig(side="short", entry=99.37, entry_type="stop", stop=100.21, rr=1.5,
                 target2=97.0, cancel_if_close_beyond=100.4, deadline=T0 + pd.Timedelta("2h"),
                 tags=("ruptura", "htf_ok"), invalidation="cierre sobre 100,40",
                 trigger="ruptura", expiry_bars=3, max_hold_bars=7)
        d = json.loads(json.dumps(s.to_dict(_Fmt(CTX.price_decimals))))
        assert Signal.from_dict(d, CTX.costs) == s

    def test_acepta_el_dict_de_la_propuesta(self):
        # TradePlan.to_dict añade valid_until / bars_left / last_price: se ignoran
        s = _sig(side="long", stop=99.0, rr=2.0)
        d = s.to_dict(_Fmt(CTX.price_decimals))
        d.update(valid_until=s.expires_at, bars_left=1, last_price=100.0)
        assert Signal.from_dict(d, CTX.costs) == s

    def test_economics_depende_de_los_costes_pasados(self):
        s = _sig(side="long", stop=99.0, rr=2.0)
        d = s.to_dict(_Fmt(CTX.price_decimals))
        cara = Signal.from_dict(d, CostModel(fee_bps_taker=10.0, fee_bps_maker=4.0))
        assert cara.economics.cost_r > s.economics.cost_r
        assert cara.economics.rr == pytest.approx(s.economics.rr)

    def test_falta_una_clave(self):
        d = _sig(side="long", stop=99.0, rr=2.0).to_dict(_Fmt(CTX.price_decimals))
        del d["stop"]
        with pytest.raises(ValueError, match="stop"):
            Signal.from_dict(d, CTX.costs)

    @pytest.mark.parametrize(("key", "value"), [("side", "flat"), ("entry_type", "iceberg"),
                                                ("targets", [])])
    def test_valores_no_validos(self, key: str, value: object):
        d = _sig(side="long", stop=99.0, rr=2.0).to_dict(_Fmt(CTX.price_decimals))
        d[key] = value
        with pytest.raises(ValueError):
            Signal.from_dict(d, CTX.costs)

    def test_niveles_incoherentes(self):
        d = _sig(side="long", stop=99.0, rr=2.0).to_dict(_Fmt(CTX.price_decimals))
        d["stop"] = 101.0  # stop por encima de la entrada en un largo
        with pytest.raises(ValueError):
            Signal.from_dict(d, CTX.costs)
