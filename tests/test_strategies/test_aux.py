"""Canal de datos auxiliares: ``StrategyContext.aux`` + ``kit.align_aux`` (contrato causal)."""
from __future__ import annotations

import pickle

import numpy as np
import pandas as pd
import pytest

from strategies import StrategyContext, get_strategy, kit, list_strategies

from .conftest import Scenario, build_scenario, make_ctx


def _aux_frame(n: int = 600, *, start: str = "2026-11-02 00:00", seed: int = 1) -> pd.DataFrame:
    idx = pd.date_range(start, periods=n, freq="5min", tz="UTC", name="create_time")
    rng = np.random.default_rng(seed)
    out = pd.DataFrame({"oi": 1e5 + np.cumsum(rng.normal(0, 50, n)),
                        "ratio": rng.normal(1.0, 0.2, n)}, index=idx)
    out.attrs["publication_lag"] = pd.Timedelta(minutes=5)
    return out


class TestContexto:
    def test_por_defecto_sin_aux(self):
        ctx = StrategyContext(symbol="X", tf="5m", tick_size=0.1)
        assert ctx.aux is None

    def test_with_aux_copia_sin_tocar_el_resto(self):
        base = pd.DataFrame({"close": [1.0]})
        ctx = make_ctx(base, "5m")
        aux = {"metrics": _aux_frame(3)}
        ctx2 = ctx.with_aux(aux)
        assert ctx2 is not ctx and ctx.aux is None
        assert ctx2.aux is aux and ctx2.base_1m is base
        assert (ctx2.symbol, ctx2.tf, ctx2.tick_size, ctx2.costs) == (
            ctx.symbol, ctx.tf, ctx.tick_size, ctx.costs)
        assert ctx2.with_aux(None).aux is None
        assert ctx2.with_base(None).aux is aux  # with_base conserva el aux

    def test_congelado(self):
        ctx = make_ctx(None, "5m")
        with pytest.raises(AttributeError):
            ctx.aux = {}  # type: ignore[misc]

    def test_identidad_y_hash_como_antes(self):
        ctx = make_ctx(None, "5m")
        assert ctx == ctx and hash(ctx) == hash(ctx)
        assert ctx != ctx.with_aux({"m": _aux_frame(2)})  # eq=False: por identidad


class TestEstrategiasActualesNoCambian:
    """Tener ``ctx.aux`` presente no altera a las estrategias que no lo piden."""

    @pytest.mark.parametrize("sid", list_strategies()[:6])
    def test_resultado_identico_con_aux(self, sid: str):
        sc: Scenario = build_scenario("tendencia")
        strat = get_strategy(sid)
        sin = strat.analyze(sc.df, None, sc.ctx)
        con = strat.analyze(sc.df, None, sc.ctx.with_aux({"metrics": _aux_frame()}))
        assert [s.id for s in sin.signals] == [s.id for s in con.signals]
        assert sin.to_dict()["signals"] == con.to_dict()["signals"]


class TestPrefijoEstable:
    """Una feature auxiliar de una estrategia (toy) no mira el futuro del aux ni de las velas."""

    @staticmethod
    def feature(df: pd.DataFrame, ctx: StrategyContext) -> pd.Series:
        aux = kit.ctx_aux(ctx, "metrics")
        assert aux is not None
        al = kit.align_aux(df.index, aux, tf_minutes=ctx.tf_minutes)
        return (al["oi"].pct_change(3) * al["ratio"]).rename("f")

    def test_anadir_aux_y_velas_futuras_no_cambia_el_pasado(self):
        sc = build_scenario("tendencia")
        aux = {"metrics": _aux_frame(5 * 700 // 5 + 50, start="2026-11-02 00:00")}
        full = self.feature(sc.df, sc.ctx.with_aux(aux))
        for k in (50, 200, 431, 600):
            sub = sc.df.iloc[:k]
            close = sub.index[-1] + pd.Timedelta(minutes=sc.ctx.tf_minutes)
            # solo el aux con marca anterior al cierre del último bar del prefijo
            cut = aux["metrics"][aux["metrics"].index + pd.Timedelta(minutes=5) <= close]
            cut.attrs.update(aux["metrics"].attrs)
            part = self.feature(sub, sc.ctx.with_aux({"metrics": cut}))
            pd.testing.assert_series_equal(part, full.iloc[:k])

    def test_aux_futuro_extra_no_cambia(self):
        sc = build_scenario("tendencia")
        base = _aux_frame(800)
        ctx = sc.ctx.with_aux({"metrics": base})
        ref = self.feature(sc.df, ctx)
        extra = _aux_frame(200, start=str(base.index[-1] + pd.Timedelta(days=30)))
        extra.attrs.update(base.attrs)
        # añade datos muy posteriores a todas las velas
        longer = pd.concat([base, extra])
        longer.attrs.update(base.attrs)
        pd.testing.assert_series_equal(self.feature(sc.df, ctx.with_aux({"metrics": longer})), ref)

    def test_desplazar_el_lag_cambia_lo_esperado(self):
        sc = build_scenario("tendencia")
        aux = _aux_frame(800)
        a = kit.align_aux(sc.df.index, aux, tf_minutes=5, lag=pd.Timedelta(0))
        b = kit.align_aux(sc.df.index, aux, tf_minutes=5, lag=pd.Timedelta(minutes=5))
        # con lag 5 min cada vela ve la fila anterior a la que ve sin lag
        assert not a.equals(b)
        np.testing.assert_array_equal(b["oi"].to_numpy()[1:], a["oi"].to_numpy()[:-1])
        shifted = kit.align_aux(sc.df.index, aux.shift(1, freq="5min"), tf_minutes=5,
                                lag=pd.Timedelta(0))
        pd.testing.assert_frame_equal(shifted, b)

    def test_attrs_sobreviven_a_pickle(self):
        aux = _aux_frame(10)
        back = pickle.loads(pickle.dumps(aux))
        assert back.attrs["publication_lag"] == pd.Timedelta(minutes=5)
