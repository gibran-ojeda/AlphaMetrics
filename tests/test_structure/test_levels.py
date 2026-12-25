"""Fibonacci, soporte/resistencia por clustering y números redondos — a mano."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from structure import (
    NearestLevels,
    RoundStep,
    auto_round_step,
    fib_extensions,
    fib_levels_last_swing,
    fib_retracement,
    nearest_levels,
    nearest_round,
    round_levels,
    sr_levels,
    sr_levels_causal,
)


class TestFibRetracement:
    def test_impulso_alcista(self) -> None:
        # 100 -> 110 (R = 10): nivel r = 110 - 10 r
        lv = fib_retracement(110.0, 100.0, "up")
        assert lv[0.5] == pytest.approx(105.0)
        assert lv[0.618] == pytest.approx(103.82)
        assert lv[0.236] == pytest.approx(107.64)

    def test_impulso_bajista_y_signo_entero(self) -> None:
        # 110 -> 100: nivel r = 100 + 10 r
        lv = fib_retracement(110.0, 100.0, -1, levels=(0.618,))
        assert lv == {0.618: pytest.approx(106.18)}

    def test_extensiones(self) -> None:
        up = fib_extensions(110.0, 100.0, "up")
        assert up[1.618] == pytest.approx(116.18)
        down = fib_extensions(110.0, 100.0, "down")
        assert down[1.618] == pytest.approx(93.82)
        assert down[2.0] == pytest.approx(90.0)

    def test_invalidos(self) -> None:
        with pytest.raises(ValueError):
            fib_retracement(100.0, 110.0, "up")
        with pytest.raises(ValueError):
            fib_retracement(110.0, 100.0, "sideways")
        with pytest.raises(ValueError):
            fib_extensions(float("nan"), 100.0, "up")


class TestFibLevelsLastSwing:
    def test_valores_a_mano(self) -> None:
        # Serie de test_swings (left = right = 2): swing high 5 (pivote 3, conf. 5),
        # swing low 0.5 (pivote 6, conf. 8), swing high 6 (pivote 8, conf. 10).
        #   t8..9: último impulso BAJISTA 5 -> 0.5: fib_0.5 = 0.5 + 0.5*4.5 = 2.75
        #   t10+:  último impulso ALCISTA 0.5 -> 6: fib_0.5 = 6 - 0.5*5.5 = 3.25
        h = pd.Series([1.0, 2, 3, 5, 3, 2, 1, 2, 6, 2, 1, 1])
        lo = h - 0.5
        fl = fib_levels_last_swing(h, lo, h, 2, 2)
        assert (fl["direction"].iloc[:8] == 0).all()
        assert fl["fib_0.5"].iloc[:8].isna().all()
        assert fl["direction"].iloc[8] == -1
        assert fl["fib_0.5"].iloc[8] == pytest.approx(2.75)
        assert fl["direction"].iloc[10] == 1
        assert fl["fib_0.5"].iloc[10] == pytest.approx(3.25)
        assert fl["ext_1.618"].iloc[10] == pytest.approx(0.5 + 1.618 * 5.5)
        assert fl["swing_low_idx"].iloc[10] == 6
        assert fl["swing_high_idx"].iloc[10] == 8

    def test_corta_y_plana(self) -> None:
        flat = pd.Series([1.0] * 8)
        fl = fib_levels_last_swing(flat, flat, flat)
        assert (fl["direction"] == 0).all()
        assert len(fib_levels_last_swing(flat[:0], flat[:0], flat[:0])) == 0


# close = [7, 10, 7, 5, 7, 10.05, 7, 5.02, 7, 9.98, 7, 8]; high = c+0.1, low = c-0.1
# left = right = 1. Swing highs: 10.1 (1), 10.15 (5), 10.08 (9).
# Swing lows: 4.9 (3), 4.92 (7), 6.9 (10, confirmado en 11).
# atr_period = 1 -> ATR última barra = TR11 = max(0.2, |8.1-7|, |7.9-7|) = 1.1
# tol = 0.5 * 1.1 = 0.55 -> clusters {4.9, 4.92}, {6.9}, {10.08, 10.1, 10.15}
SR_CLOSE = [7.0, 10, 7, 5, 7, 10.05, 7, 5.02, 7, 9.98, 7, 8]


def _sr_series() -> tuple[pd.Series, pd.Series, pd.Series]:
    c = pd.Series(SR_CLOSE)
    return c + 0.1, c - 0.1, c


class TestSrLevels:
    def test_clusters_a_mano(self) -> None:
        h, lo, c = _sr_series()
        t = sr_levels(h, lo, c, 1, 1, tolerance_atr=0.5, min_touches=2, atr_period=1)
        assert t["price"].tolist() == pytest.approx([4.91, (10.08 + 10.1 + 10.15) / 3])
        assert t["n_touches"].tolist() == [2, 3]
        assert t["n_lows"].tolist() == [2, 0]
        assert t["n_highs"].tolist() == [0, 3]
        assert t["first_touch"].tolist() == [3, 1]
        assert t["last_touch"].tolist() == [7, 9]
        assert t["type"].tolist() == ["support", "resistance"]
        assert t["distance_atr"].iloc[0] == pytest.approx((4.91 - 8.0) / 1.1)
        assert t.attrs["atr"] == pytest.approx(1.1)

    def test_min_touches_uno_incluye_el_nivel_aislado(self) -> None:
        h, lo, c = _sr_series()
        t = sr_levels(h, lo, c, 1, 1, tolerance_atr=0.5, min_touches=1, atr_period=1)
        assert t["price"].tolist() == pytest.approx([4.91, 6.9, 10.11])

    def test_lookback(self) -> None:
        # lookback = 6: solo pivotes >= 12 - 6 = 6 -> lows 4.92 (7), 6.9 (10); high 10.08 (9)
        h, lo, c = _sr_series()
        t = sr_levels(h, lo, c, 1, 1, min_touches=1, lookback=6, atr_period=1)
        assert t["price"].tolist() == pytest.approx([4.92, 6.9, 10.08])

    def test_serie_corta_tabla_vacia(self) -> None:
        h, lo, c = _sr_series()
        t = sr_levels(h[:3], lo[:3], c[:3])
        assert t.empty
        assert "price" in t.columns

    def test_invalidos(self) -> None:
        h, lo, c = _sr_series()
        with pytest.raises(ValueError):
            sr_levels(h, lo, c, min_touches=0)
        with pytest.raises(ValueError):
            sr_levels(h, lo, c, tolerance_atr=-1.0)


class TestSrLevelsCausal:
    """A5: una foto de ``sr_levels`` por cada vela de confirmación de un swing."""

    def test_cada_foto_coincide_con_sr_levels_truncado(self, sample_ohlcv: pd.DataFrame) -> None:
        h, lo, c = (sample_ohlcv[k] for k in ("high", "low", "close"))
        kw = {"left": 2, "right": 2, "tolerance_atr": 0.5, "min_touches": 2, "lookback": 60}
        t = sr_levels_causal(h, lo, c, **kw)  # type: ignore[arg-type]
        assert t["asof"].is_monotonic_increasing and t["asof"].nunique() > 10
        cols = ["price", "n_touches", "n_highs", "n_lows", "first_touch", "last_touch"]
        for k in t["asof"].unique().tolist():
            ref = sr_levels(h.iloc[: k + 1], lo.iloc[: k + 1], c.iloc[: k + 1],
                            **kw)  # type: ignore[arg-type]
            got = t[t["asof"] == k]
            assert got["price"].tolist() == pytest.approx(ref["price"].tolist())
            assert got[cols[1:]].to_numpy().tolist() == ref[cols[1:]].to_numpy().tolist()
            assert got["tolerance"].iloc[0] == pytest.approx(0.5 * ref.attrs["atr"])
            assert got["asof_time"].iloc[0] == h.index[k]

    def test_a_mano_y_sin_futuro(self) -> None:
        h, lo, c = _sr_series()
        t = sr_levels_causal(h, lo, c, 1, 1, tolerance_atr=0.5, min_touches=2, atr_period=1)
        last = t[t["asof"] == t["asof"].max()]
        ref = sr_levels(h, lo, c, 1, 1, tolerance_atr=0.5, min_touches=2, atr_period=1)
        assert last["price"].tolist() == pytest.approx(ref["price"].tolist())
        # causal: truncar la serie no cambia las fotos anteriores
        k = int(t["asof"].iloc[0])
        t_cut = sr_levels_causal(h[: k + 2], lo[: k + 2], c[: k + 2], 1, 1, tolerance_atr=0.5,
                                 min_touches=2, atr_period=1)
        early = t[t["asof"] <= k + 1].reset_index(drop=True)
        pd.testing.assert_frame_equal(t_cut, early)

    def test_corta_vacia_e_invalidos(self) -> None:
        h, lo, c = _sr_series()
        t = sr_levels_causal(h[:3], lo[:3], c[:3])
        assert t.empty and {"asof", "price", "tolerance"} <= set(t.columns)
        with pytest.raises(ValueError):
            sr_levels_causal(h, lo, c, min_touches=0)


class TestNearestLevels:
    def test_desde_tabla(self) -> None:
        h, lo, c = _sr_series()
        t = sr_levels(h, lo, c, 1, 1, tolerance_atr=0.5, min_touches=2, atr_period=1)
        nl = nearest_levels(8.0, t)
        assert isinstance(nl, NearestLevels)
        assert nl.support == pytest.approx(4.91)
        assert nl.resistance == pytest.approx(10.11)
        assert nl.support_distance_atr == pytest.approx(3.09 / 1.1)
        assert nl.resistance_distance_atr == pytest.approx(2.11 / 1.1)

    def test_desde_lista_y_bordes(self) -> None:
        nl = nearest_levels(100.0, [90.0, 100.0, 110.0, float("nan")], atr=5.0)
        assert nl.support == pytest.approx(100.0)  # nivel == precio cuenta como soporte
        assert nl.resistance == pytest.approx(110.0)
        assert nl.resistance_distance_atr == pytest.approx(2.0)
        nl2 = nearest_levels(50.0, [90.0])
        assert np.isnan(nl2.support) and np.isnan(nl2.resistance_distance_atr)


class TestRoundLevels:
    @pytest.mark.parametrize(
        "price,major,minor",
        [
            (100_000.0, 1000.0, 500.0),
            (60_000.0, 1000.0, 500.0),
            (4000.0, 50.0, 10.0),
            (2600.0, 50.0, 10.0),
            (150.0, 5.0, 1.0),
            (0.5, 0.01, 0.005),
        ],
    )
    def test_auto_round_step(self, price: float, major: float, minor: float) -> None:
        step = auto_round_step(price)
        assert isinstance(step, RoundStep)
        assert step.major == pytest.approx(major)
        assert step.minor == pytest.approx(minor)

    def test_round_levels(self) -> None:
        assert round_levels(4023.0, 50.0, n=2) == pytest.approx([3950.0, 4000.0, 4050.0, 4100.0])
        # sin ruido binario con pasos decimales
        assert round_levels(0.3, 0.1, n=1) == [0.3, 0.4]

    def test_nearest_round(self) -> None:
        assert nearest_round(4023.0, 50.0) == pytest.approx(4000.0)
        assert nearest_round(4025.0, 50.0) == pytest.approx(4050.0)
        s = pd.Series([0.512, 0.497, np.nan])
        out = nearest_round(s, 0.01)
        assert isinstance(out, pd.Series)
        assert out.iloc[:2].tolist() == pytest.approx([0.51, 0.50])
        assert np.isnan(out.iloc[2])

    def test_invalidos(self) -> None:
        with pytest.raises(ValueError):
            auto_round_step(0.0)
        with pytest.raises(ValueError):
            round_levels(100.0, 0.0)
        with pytest.raises(ValueError):
            nearest_round(100.0, -1.0)
