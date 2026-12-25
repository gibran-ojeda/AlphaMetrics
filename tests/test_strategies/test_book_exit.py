"""Strategy.book_exit: salida clásica por lado (forma, causalidad, regla y params_version)."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

from strategies import StrategyContext, get_strategy, list_strategies
from strategies.base import prepare_frame
from strategies.library.ma_cross_fast import _ma
from trend import ema, macd, supertrend

T0 = pd.Timestamp("2026-11-03 00:00", tz="UTC")
CTX = StrategyContext(symbol="ETHUSDT", tf="5m", tick_size=0.01)

#: params_version por defecto ANTES de añadir book_exit (no debe cambiar)
PINNED = {
    "supertrend_follow": "5ec901d49704",
    "rsi2_connors_reversion": "0cc8c5399fdc",
    "bollinger_reversion": "b5d9b5d79b6e",
    "donchian_break_retest": "1f0fe631bc4e",
    "ema_ribbon_pullback": "7272d046046a",
    "macd_momentum": "1435cb823562",
    "ma_cross_fast": "64c6b1384610",
}
SUPPORTED = sorted(PINNED)


def candles(closes: list[float], *, highs: list[float] | None = None,
            lows: list[float] | None = None, wick: float = 0.1) -> pd.DataFrame:
    """Velas de 5m: apertura = cierre anterior; máximos / mínimos explícitos u holgura."""
    c = np.asarray(closes, dtype=np.float64)
    o = np.concatenate(([c[0]], c[:-1]))
    h = np.asarray(highs, dtype=np.float64) if highs is not None else np.maximum(o, c) + wick
    lo = np.asarray(lows, dtype=np.float64) if lows is not None else np.minimum(o, c) - wick
    idx = pd.date_range(T0, periods=len(c), freq="5min")
    return prepare_frame(pd.DataFrame({"open": o, "high": h, "low": lo, "close": c,
                                       "volume": 10.0}, index=idx))


def walk(n: int = 400, seed: int = 5) -> pd.DataFrame:
    """Paseo aleatorio con tramos de tendencia (para forma y causalidad)."""
    rng = np.random.default_rng(seed)
    drift = np.repeat(rng.choice([-0.15, 0.0, 0.15], size=n // 40 + 1), 40)[:n]
    closes = 100.0 + np.cumsum(drift + rng.normal(0.0, 0.4, n))
    return candles(closes.tolist(), wick=0.3)


def book(sid: str, df: pd.DataFrame, params: dict[str, Any] | None = None
         ) -> dict[str, pd.Series]:
    st = get_strategy(sid)
    out = st.book_exit(df, st.resolve(params), CTX)
    assert out is not None
    return dict(out)


# --------------------------------------------------------------------------- contrato
class TestContrato:
    def test_solo_las_ocho_estrategias_la_tienen(self) -> None:
        df = walk(120)
        with_rule = []
        for sid in list_strategies(include_experimental=True):
            st = get_strategy(sid)
            out = st.book_exit(df, st.resolve(None), CTX)
            if st.book_exit_rule:
                with_rule.append(sid)
                assert out is not None, sid
            else:
                assert out is None, sid
        # ma_cross_fast_ny y ma_cross_trend heredan el book_exit de
        # ma_cross_fast: las variantes solo añaden filtros de entrada
        assert sorted(with_rule) == sorted([*SUPPORTED, "ma_cross_fast_ny", "ma_cross_trend"])

    @pytest.mark.parametrize("sid", SUPPORTED)
    def test_bool_por_lado_alineada(self, sid: str) -> None:
        df = walk()
        out = book(sid, df)
        assert set(out) == {"long", "short"}
        for side, s in out.items():
            assert isinstance(s, pd.Series) and s.dtype == bool, side
            assert s.index.equals(df.index)
            assert s.any() and not s.all(), side  # la regla se cumple a veces
        assert not (out["long"] & out["short"]).all()
        assert len(get_strategy(sid).book_exit_rule) > 20  # descripción en español

    @pytest.mark.parametrize("sid", SUPPORTED)
    def test_causal_invarianza_de_prefijo(self, sid: str) -> None:
        df = walk()
        full = book(sid, df)
        for k in (3, 25, 60, 151, 299, 399):
            part = book(sid, df.iloc[:k])
            for side in ("long", "short"):
                assert part[side].index.equals(df.index[:k])
                np.testing.assert_array_equal(part[side].to_numpy(),
                                              full[side].to_numpy()[:k], err_msg=f"{side} {k}")

    @pytest.mark.parametrize("sid", SUPPORTED)
    def test_calentamiento_es_false(self, sid: str) -> None:
        out = book(sid, walk().iloc[:2])
        assert not out["long"].any() and not out["short"].any()

    @pytest.mark.parametrize("sid", SUPPORTED)
    def test_params_version_por_defecto_intacta(self, sid: str) -> None:
        assert get_strategy(sid).version() == PINNED[sid]


# --------------------------------------------------------------------------- reglas
class TestReglas:
    def test_rsi2_connors_cierre_contra_la_sma(self) -> None:
        df = candles([10.0, 10.0, 10.0, 13.0, 7.0, 10.0])
        out = book("rsi2_connors_reversion", df, {"exit_ma": 3})
        # SMA(3): nan nan 10 11 10 10 → largo sale con cierre > SMA, corto con cierre < SMA
        assert out["long"].tolist() == [False, False, False, True, False, False]
        assert out["short"].tolist() == [False, False, False, False, True, False]

    def test_bollinger_vuelta_a_la_media_incluye_el_toque(self) -> None:
        df = candles([10.0, 10.0, 10.0, 10.0, 10.0, 15.0, 5.0])
        out = book("bollinger_reversion", df, {"bb_period": 5})
        # media (SMA 5): ... 10 (pos 4), 11 (pos 5), 10 (pos 6)
        assert out["long"].tolist() == [False] * 4 + [True, True, False]
        assert out["short"].tolist() == [False] * 4 + [True, False, True]

    def test_donchian_tortugas_medio_canal_sin_la_vela_actual(self) -> None:
        closes = [10.0, 10.0, 10.0, 9.5, 8.9, 10.5, 11.2, 11.0]
        highs = [10.5, 10.6, 10.4, 10.0, 10.6, 10.8, 11.5, 11.4]
        lows = [9.5, 9.4, 9.6, 9.0, 8.8, 9.8, 10.6, 10.9]
        df = candles(closes, highs=highs, lows=lows)
        out = book("donchian_break_retest", df, {"period": 5})  # medio canal: 2 velas
        # pos 3: mín(9.4, 9.6) = 9.4 → 9.5 no rompe; pos 4: mín(9.6, 9.0) = 9.0 → 8.9 rompe
        # pos 5: máx(10.0, 10.6) → 10.5 no; pos 6: máx(10.6, 10.8) → 11.2 rompe; pos 7: no
        assert out["long"].tolist() == [False, False, False, False, True, False, False, False]
        assert out["short"].tolist() == [False, False, False, False, False, False, True, False]
        wide = book("donchian_break_retest", df, {"period": 9})  # 4 velas: mín 9.0 en pos 4
        assert wide["long"].tolist()[4] is True and not wide["long"].iloc[:4].any()

    def test_supertrend_sale_con_la_direccion_contraria(self) -> None:
        closes = [100.0 + 0.8 * i for i in range(40)] + [131.2 - 2.5 * i for i in range(1, 15)]
        df = candles(closes, wick=0.3)
        params = {"st_period": 5, "st_mult": 2.0}
        out = book("supertrend_follow", df, params)
        d = supertrend(df["high"], df["low"], df["close"], 5, 2.0).direction
        np.testing.assert_array_equal(out["long"].to_numpy(), (d < 0).to_numpy())
        np.testing.assert_array_equal(out["short"].to_numpy(), (d > 0).to_numpy())
        assert not out["long"].iloc[:40].any() and out["short"].iloc[10:40].all()
        assert out["long"].iloc[-1] and not out["short"].iloc[-1]
        assert not out["long"].iloc[:5].any() and not out["short"].iloc[:5].any()  # ATR

    def test_cinta_de_emas_pierde_el_orden(self) -> None:
        closes = [100.0 + i for i in range(20)] + [119.0 - 1.5 * i for i in range(1, 12)]
        df = candles(closes)
        params = {"fast": 2, "mid": 3, "slow": 5}
        out = book("ema_ribbon_pullback", df, params)
        ef, em = ema(df["close"], 2), ema(df["close"], 3)
        np.testing.assert_array_equal(out["long"].to_numpy(), (ef < em).to_numpy())
        np.testing.assert_array_equal(out["short"].to_numpy(), (ef > em).to_numpy())
        assert out["short"].iloc[3:20].all() and not out["long"].iloc[:21].any()
        assert out["long"].iloc[-5:].all() and not out["short"].iloc[-5:].any()
        assert not out["short"].iloc[:2].any()  # EMA(3) sin datos todavía

    def test_macd_bajo_y_sobre_su_senal(self) -> None:
        closes = [100.0 + 0.5 * i + 0.05 * i * i for i in range(40)] \
            + [178.0 - 3.0 * i for i in range(1, 15)]
        df = candles(closes)
        params = {"macd_fast": 3, "macd_slow": 6, "macd_signal": 3}
        out = book("macd_momentum", df, params)
        m = macd(df["close"], 3, 6, 3)
        np.testing.assert_array_equal(out["long"].to_numpy(), (m.macd < m.signal).to_numpy())
        np.testing.assert_array_equal(out["short"].to_numpy(), (m.macd > m.signal).to_numpy())
        assert out["short"].iloc[10:40].all() and not out["long"].iloc[:40].any()
        assert out["long"].iloc[-1] and not out["short"].iloc[-1]
        assert not out["long"].iloc[:7].any() and not out["short"].iloc[:7].any()

    def test_cruce_inverso_de_medias(self) -> None:
        closes = [100.0 + i for i in range(20)] + [119.0 - 1.5 * i for i in range(1, 12)]
        df = candles(closes)
        params = {"fast": 2, "slow": 5, "range_filter": "er", "er_min": 1.0,
                  "vol_min_pct": 100.0, "chop_max": 20.0}  # filtros imposibles: no cuentan
        out = book("ma_cross_fast", df, params)
        ef, es = ema(df["close"], 2), ema(df["close"], 5)
        np.testing.assert_array_equal(out["long"].to_numpy(), (ef < es).to_numpy())
        np.testing.assert_array_equal(out["short"].to_numpy(), (ef > es).to_numpy())
        assert out["short"].iloc[6:20].all() and not out["long"].iloc[:21].any()
        assert out["long"].iloc[-5:].all() and not out["short"].iloc[-5:].any()
        assert not out["long"].iloc[:4].any() and not out["short"].iloc[:4].any()  # EMA(5)

    @pytest.mark.parametrize("kind", ["ema", "hma", "kama"])
    def test_cruce_inverso_con_cada_tipo_de_media(self, kind: str) -> None:
        df = walk()
        params = {"ma_type": kind, "fast": 5, "slow": 13}
        out = book("ma_cross_fast", df, params)
        fast, slow = _ma(df["close"], kind, 5), _ma(df["close"], kind, 13)
        np.testing.assert_array_equal(out["long"].to_numpy(),
                                      (fast < slow).fillna(False).to_numpy(dtype=bool))
        np.testing.assert_array_equal(out["short"].to_numpy(),
                                      (fast > slow).fillna(False).to_numpy(dtype=bool))
        assert out["long"].any() and out["short"].any()
        assert not (out["long"] & out["short"]).any()
        warm = int(np.isnan(slow.to_numpy(dtype=np.float64)).sum())
        assert not out["long"].iloc[:warm].any() and not out["short"].iloc[:warm].any()
