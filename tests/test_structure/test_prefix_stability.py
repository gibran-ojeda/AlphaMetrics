"""Prefijo estable (sin look-ahead) para TODAS las funciones alineadas al índice.

Para cada función f y varios k: f(df[:k]) == f(df).iloc[:k], exacto. Si alguna
salida en t dependiera de barras > t, el prefijo divergiría.
"""
from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
import pytest

from structure import (
    consolidation,
    equal_highs,
    equal_lows,
    fair_value_gaps,
    fib_levels_last_swing,
    fractals,
    fvg_zones,
    initial_balance,
    inside_range,
    last_swing_levels,
    liquidity_sweep,
    market_structure,
    nearest_round,
    order_blocks,
    pivot_points,
    prev_session_levels,
    range_breakout,
    retest,
    session_levels,
    sr_levels,
    swing_points,
    zigzag,
)

KS = [1, 3, 17, 64, 151, 203, 280, 399]

Fn = Callable[[pd.DataFrame, pd.Series], pd.DataFrame | pd.Series]

ALIGNED: dict[str, Fn] = {
    "swing_points": lambda d, a: swing_points(d.high, d.low, 3, 2),
    "fractals": lambda d, a: fractals(d.high, d.low),
    "last_swing_levels": lambda d, a: last_swing_levels(d.high, d.low, 2, 4),
    "zigzag_pct": lambda d, a: zigzag(d.high, d.low, threshold_pct=1.5),
    "zigzag_atr": lambda d, a: zigzag(d.high, d.low, atr_mult=2.0, close=d.close),
    "market_structure_close": lambda d, a: market_structure(d.high, d.low, d.close, 2, 2),
    "market_structure_wick": lambda d, a: market_structure(
        d.high, d.low, d.close, 3, 3, break_on="wick"
    ),
    "liquidity_sweep": lambda d, a: liquidity_sweep(d.high, d.low, d.close, 2, 2, 40, 2),
    "liquidity_sweep_0": lambda d, a: liquidity_sweep(
        d.high, d.low, d.close, 2, 2, reclaim_within=0
    ),
    "equal_highs": lambda d, a: equal_highs(d.high, d.low, d.close, 2, 2, tolerance_atr=0.5),
    "equal_lows": lambda d, a: equal_lows(d.high, d.low, d.close, 2, 2, tolerance_atr=0.5),
    "fair_value_gaps": lambda d, a: fair_value_gaps(d.high, d.low, d.close, 0.3, 10),
    "pivot_classic": lambda d, a: pivot_points(d.high, d.low, d.close, a),
    "pivot_camarilla": lambda d, a: pivot_points(d.high, d.low, d.close, a, "camarilla"),
    "pivot_woodie": lambda d, a: pivot_points(d.high, d.low, d.close, a, "woodie"),
    "pivot_fibonacci": lambda d, a: pivot_points(d.high, d.low, d.close, a, "fibonacci"),
    "prev_session_levels": lambda d, a: prev_session_levels(d.high, d.low, d.close, a),
    "session_levels": lambda d, a: session_levels(d.open, d.high, d.low, a),
    "initial_balance": lambda d, a: initial_balance(d.high, d.low, a, 10),
    "fib_levels_last_swing": lambda d, a: fib_levels_last_swing(d.high, d.low, d.close, 3, 3),
    "range_breakout": lambda d, a: range_breakout(d.high, d.low, d.close, 20),
    "range_breakout_wick": lambda d, a: range_breakout(d.high, d.low, d.close, 5, "wick"),
    "retest": lambda d, a: retest(
        d.close, d.high, d.low, d.high.rolling(20).max().shift(1), 0.5, 15
    ),
    "consolidation": lambda d, a: consolidation(d.high, d.low, d.close, 10, 3.0),
    "inside_range": lambda d, a: inside_range(d.high, d.low, 2),
    "nearest_round": lambda d, a: nearest_round(d.close, 5.0),
}


def _assert_same(full: pd.DataFrame | pd.Series, part: pd.DataFrame | pd.Series) -> None:
    if isinstance(full, pd.DataFrame):
        assert isinstance(part, pd.DataFrame)
        pd.testing.assert_frame_equal(part, full, check_exact=True)
    else:
        assert isinstance(part, pd.Series)
        pd.testing.assert_series_equal(part, full, check_exact=True)


class TestPrefijoEstable:
    @pytest.mark.parametrize("name", sorted(ALIGNED))
    def test_prefijo_igual_al_calculo_completo(
        self, name: str, ohlc: pd.DataFrame, anchor: pd.Series
    ) -> None:
        fn = ALIGNED[name]
        full = fn(ohlc, anchor)
        assert len(full) == len(ohlc)
        for k in KS:
            part = fn(ohlc.iloc[:k], anchor.iloc[:k])
            _assert_same(full.iloc[:k], part)

    @pytest.mark.parametrize("name", sorted(ALIGNED))
    def test_hay_eventos_en_datos_sinteticos(
        self, name: str, ohlc: pd.DataFrame, anchor: pd.Series
    ) -> None:
        # Evita que el test de prefijo pase "en vacío" (todo NaN / False).
        out = ALIGNED[name](ohlc, anchor)
        frame = out.to_frame() if isinstance(out, pd.Series) else out
        informative = False
        for col in frame.columns:
            s = frame[col]
            if s.dtype == bool:
                informative |= bool(s.any())
            elif pd.api.types.is_float_dtype(s.dtype):
                informative |= bool(s.notna().any())
        assert informative


ZONES: dict[str, Fn] = {
    "fvg_touch": lambda d, a: fvg_zones(d.high, d.low, d.close),
    "fvg_full": lambda d, a: fvg_zones(d.high, d.low, d.close, 0.2, 14, fill="full"),
    "ob_touch": lambda d, a: order_blocks(d.open, d.high, d.low, d.close, 2, 2),
    "ob_mid_wick": lambda d, a: order_blocks(
        d.open, d.high, d.low, d.close, 3, 3, break_on="wick", fill="mid"
    ),
}


class TestZonasPrefijoEstable:
    @pytest.mark.parametrize("name", sorted(ZONES))
    def test_filas_estables_salvo_filled_at(
        self, name: str, ohlc: pd.DataFrame, anchor: pd.Series
    ) -> None:
        fn = ZONES[name]
        full = fn(ohlc, anchor)
        assert isinstance(full, pd.DataFrame)
        assert len(full) > 0
        for k in KS:
            part = fn(ohlc.iloc[:k], anchor.iloc[:k])
            assert isinstance(part, pd.DataFrame)
            expected = full[full["created_at"] < k].reset_index(drop=True)
            stable = ["created_at", "created_time", "origin_idx", "top", "bottom", "side"]
            pd.testing.assert_frame_equal(
                part[stable].reset_index(drop=True), expected[stable], check_exact=True
            )
            # filled_at: la misma barra si ya ocurrió dentro del prefijo, -1 si no
            exp_filled = np.where(expected["filled_at"] < k, expected["filled_at"], -1)
            np.testing.assert_array_equal(part["filled_at"].to_numpy(), exp_filled)


class TestSrLevelsCausal:
    def test_solo_usa_swings_confirmados_hasta_la_ultima_barra(
        self, ohlc: pd.DataFrame
    ) -> None:
        # Recalcular sobre df[:k] no debe ver pivotes cuya confirmación cae en >= k.
        k = 250
        right = 3
        table = sr_levels(ohlc.high.iloc[:k], ohlc.low.iloc[:k], ohlc.close.iloc[:k],
                          3, right, tolerance_atr=0.5, min_touches=1)
        assert len(table) > 0
        assert (table["last_touch"] + right <= k - 1).all()
