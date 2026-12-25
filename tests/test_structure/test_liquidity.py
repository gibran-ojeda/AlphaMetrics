"""Liquidity sweeps y equal highs / lows — barras construidas a mano."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from structure import equal_highs, equal_lows, liquidity_sweep, sweep_levels

# left = right = 1
#  t | high  low   close | comentario
#  0 | 10    9     9.5   |
#  1 | 12    10    11    | pivote swing high 12 (confirmado en 2)
#  2 | 11    9.5   10    | pivote swing low 9.5 (confirmado en 3)
#  3 | 11.5  10    11    |
#  4 | 12.5  11    11.8  | mecha > 12, cierra < 12 -> SWEEP HIGH (12, pivote 1, extremo 12.5)
#  5 | 11.9  10.6  11    | confirma swing high 12.5 (pivote 4); pivote swing low 10.6
#  6 | 12.8  11    12.7  | perfora 12.5 y cierra encima -> pendiente (reclaim_within = 1)
#  7 | 12.6  12.0  12.4  | cierra < 12.5 -> SWEEP HIGH (12.5, pivote 4, extremo 12.8)
#  8 | 12.5  10.4  10.9  | mecha < 10.6, cierra > 10.6 -> SWEEP LOW (10.6, pivote 5, ext. 10.4)
BARS = [
    (10.0, 9.0, 9.5),
    (12.0, 10.0, 11.0),
    (11.0, 9.5, 10.0),
    (11.5, 10.0, 11.0),
    (12.5, 11.0, 11.8),
    (11.9, 10.6, 11.0),
    (12.8, 11.0, 12.7),
    (12.6, 12.0, 12.4),
    (12.5, 10.4, 10.9),
]


def _series(bars: list[tuple[float, float, float]]) -> tuple[pd.Series, pd.Series, pd.Series]:
    arr = np.array(bars, dtype=float)
    return pd.Series(arr[:, 0]), pd.Series(arr[:, 1]), pd.Series(arr[:, 2])


class TestLiquiditySweep:
    def test_valores_a_mano(self) -> None:
        h, lo, c = _series(BARS)
        sw = liquidity_sweep(h, lo, c, left=1, right=1, lookback=50, reclaim_within=1)
        assert list(np.flatnonzero(sw["sweep_high"])) == [4, 7]
        assert sw["swept_level_high"].iloc[[4, 7]].tolist() == pytest.approx([12.0, 12.5])
        assert sw["swept_idx_high"].iloc[[4, 7]].tolist() == [1, 4]
        assert sw["sweep_extreme_high"].iloc[[4, 7]].tolist() == pytest.approx([12.5, 12.8])
        assert list(np.flatnonzero(sw["sweep_low"])) == [8]
        assert sw["swept_level_low"].iloc[8] == pytest.approx(10.6)
        assert sw["swept_idx_low"].iloc[8] == 5
        assert sw["sweep_extreme_low"].iloc[8] == pytest.approx(10.4)
        assert sw["swept_level_high"].drop(index=[4, 7]).isna().all()

    def test_sin_reclaim_la_ruptura_aceptada_no_es_sweep(self) -> None:
        # reclaim_within = 0: en t6 cierra por encima de 12.5 -> nivel roto, t7 no cuenta
        h, lo, c = _series(BARS)
        sw = liquidity_sweep(h, lo, c, 1, 1, reclaim_within=0)
        assert list(np.flatnonzero(sw["sweep_high"])) == [4]

    def test_lookback_descarta_niveles_viejos(self) -> None:
        # lookback = 2: en t4 el pivote 1 tiene 3 barras -> no se barre
        h, lo, c = _series(BARS)
        sw = liquidity_sweep(h, lo, c, 1, 1, lookback=2)
        assert 4 not in list(np.flatnonzero(sw["sweep_high"]))

    def test_plana_corta_e_invalidos(self) -> None:
        flat = pd.Series([2.0] * 20)
        sw = liquidity_sweep(flat, flat, flat)
        assert not sw["sweep_high"].any() and not sw["sweep_low"].any()
        assert len(liquidity_sweep(flat[:1], flat[:1], flat[:1])) == 1
        with pytest.raises(ValueError):
            liquidity_sweep(flat, flat, flat, reclaim_within=-1)
        with pytest.raises(ValueError):
            liquidity_sweep(flat, flat, flat, lookback=0)


# Equal highs (left = right = 1, atr_period = 1 -> ATR_t = TR_t):
#  t | high   low   close
#  1 | 12     10    11     pivote 12
#  4 | 12.05  11    11.5   pivote 12.05, confirmado en 5
#  5 | 11     10.5  10.8   TR5 = max(0.5, |11-11.5|, |10.5-11.5|) = 1.0
# |12.05 - 12| = 0.05 <= 0.1 * 1.0 y entre ambos (t2, t3) nada supera 12.05.
EQ_BARS = [
    (10.0, 9.0, 9.5),
    (12.0, 10.0, 11.0),
    (11.0, 9.8, 10.0),
    (11.5, 10.0, 11.0),
    (12.05, 11.0, 11.5),
    (11.0, 10.5, 10.8),
]


class TestSweepLevels:
    """A4: barrido de niveles arbitrarios con nacimiento y caducidad."""

    @staticmethod
    def _ohlc(rows: list[tuple[float, float, float]]) -> tuple[pd.Series, pd.Series, pd.Series]:
        h, lo, c = zip(*rows, strict=True)
        return pd.Series(h), pd.Series(lo), pd.Series(c)

    def test_a_mano(self) -> None:
        # nivel 10 arriba (nace en 1, caduca en 5) y 5 abajo (nace en 0, caduca en 1)
        h, lo, c = self._ohlc([(9, 8, 8.5), (9, 8, 8.5), (10.5, 8, 9.5), (9, 4, 8), (9, 8, 8)])
        lv = pd.DataFrame({"price": [10.0, 5.0], "side": [1, -1], "birth": [1, 0],
                           "expiry": [5, 1], "kind": ["a", "b"]})
        res = sweep_levels(h, lo, c, lv, reclaim_within=1)
        assert res.events[["pos", "side", "level"]].to_numpy().tolist() == [[2, 1, 0]]
        assert res.events["extreme"].iloc[0] == 10.5
        assert res.levels["status"].tolist() == ["swept", "expired"]
        assert res.levels["end"].tolist() == [2, 1]  # el de abajo caduca antes del 4 en la vela 3
        assert res.levels["pierce_pos"].tolist() == [2, -1]
        assert res.pierced["pierce_high"].tolist() == [False, False, True, False, False]
        assert not res.pierced["pierce_low"].any()

    def test_recuperacion_tardia_y_rotura(self) -> None:
        # perfora en 1 cerrando fuera, recupera en 2 (dentro de 1 vela) -> barrido en 2,
        # extremo = máximo de 1 y 2; el segundo nivel no recupera -> roto
        h, lo, c = self._ohlc([(9, 8, 8.5), (10.4, 9, 10.2), (10.6, 9, 9.5), (9, 8, 8.5)])
        lv = pd.DataFrame({"price": [10.0, 9.2], "side": [1, 1], "birth": [0, 0],
                           "expiry": [9, 9]})
        res = sweep_levels(h, lo, c, lv, reclaim_within=1)
        assert res.events["pos"].tolist() == [2] and res.events["level"].tolist() == [0]
        assert res.events["extreme"].tolist() == [10.6]
        assert res.events["extreme_pos"].tolist() == [2]
        assert res.levels["status"].tolist() == ["swept", "broken"]
        assert res.levels["end"].tolist() == [2, 2]

    def test_fusion(self) -> None:
        h, lo, c = self._ohlc([(9, 8, 8.5)] * 4)
        lv = pd.DataFrame({"price": [10.0, 10.0, 10.0], "side": [1, 1, 1], "birth": [0, 2, 3],
                           "expiry": [3, 8, 9], "kind": ["swing", "equal", "equal"],
                           "merge_into": [None, "swing", "swing"]})
        res = sweep_levels(h, lo, c, lv)
        # el segundo se funde en el primero (que pasa a "equal" y vive hasta 8); el tercero
        # ya no encuentra un "swing" y nace como nivel propio
        assert res.levels["merged_into"].tolist() == [-1, 0, -1]
        assert res.levels["kind_final"].tolist() == ["equal", "equal", "equal"]
        assert res.levels["expiry_final"].tolist() == [8, 8, 9]
        assert res.levels["status"].tolist() == ["active", "merged", "active"]

    def test_liquidity_sweep_es_un_envoltorio(self) -> None:
        rng = np.random.default_rng(7)
        close = pd.Series(100 + np.cumsum(rng.normal(0, 1, 400)))
        h = close + rng.uniform(0, 1.5, 400)
        lo = close - rng.uniform(0, 1.5, 400)
        ls = liquidity_sweep(h, lo, close, 3, 3, 40, 2)
        assert ls["sweep_high"].sum() > 5 and ls["sweep_low"].sum() > 5

    def test_invalidos(self) -> None:
        h, lo, c = self._ohlc([(9, 8, 8.5)] * 3)
        with pytest.raises(ValueError):
            sweep_levels(h, lo, c, pd.DataFrame({"price": [1.0], "side": [1]}))
        with pytest.raises(ValueError):
            sweep_levels(h, lo, c, pd.DataFrame({"price": [1.0], "side": [0], "birth": [0],
                                                 "expiry": [1]}))
        empty = pd.DataFrame({"price": [], "side": [], "birth": [], "expiry": []})
        res = sweep_levels(h, lo, c, empty)
        assert res.events.empty and res.levels.empty


class TestEqualHighsLows:
    def test_equal_highs_a_mano(self) -> None:
        h, lo, c = _series(EQ_BARS)
        eq = equal_highs(h, lo, c, 1, 1, tolerance_atr=0.1, atr_period=1)
        assert list(np.flatnonzero(eq["equal_high"])) == [5]
        assert eq["level"].iloc[5] == pytest.approx(12.05)
        assert eq["first_idx"].iloc[5] == 1
        assert eq["second_idx"].iloc[5] == 4

    def test_tolerancia_estrecha_no_empareja(self) -> None:
        h, lo, c = _series(EQ_BARS)
        eq = equal_highs(h, lo, c, 1, 1, tolerance_atr=0.01, atr_period=1)
        assert not eq["equal_high"].any()

    def test_equal_lows_es_el_espejo(self) -> None:
        # Reflejar precios (h' = -low, low' = -high, c' = -c) conserva el TR
        h, lo, c = _series(EQ_BARS)
        eq = equal_lows(-lo, -h, -c, 1, 1, tolerance_atr=0.1, atr_period=1)
        assert list(np.flatnonzero(eq["equal_low"])) == [5]
        assert eq["level"].iloc[5] == pytest.approx(-12.05)

    def test_maximo_intermedio_rompe_el_doble_techo(self) -> None:
        # Picos 12 (t1) y 12.05 (t6, confirmado en t7) casi iguales, pero entre ellos
        # hay un pico 12.6 (t4): no es un doble techo. El par (12.6, 12.05) difiere
        # 0.55 > 0.1 * TR7 (= 1.0), así que solo el filtro intermedio lo rechaza.
        bars = [
            (10.0, 9.0, 9.5),
            (12.0, 10.0, 11.0),
            (11.0, 9.8, 10.0),
            (12.3, 10.0, 11.0),
            (12.6, 11.0, 12.0),
            (11.0, 10.5, 10.8),
            (12.05, 11.0, 11.5),
            (11.0, 10.5, 10.8),
        ]
        h, lo, c = _series(bars)
        eq = equal_highs(h, lo, c, 1, 1, tolerance_atr=0.1, atr_period=1)
        assert not eq["equal_high"].any()

    def test_warmup_atr_y_parametros(self) -> None:
        h, lo, c = _series(EQ_BARS)
        # atr_period = 14 > longitud: ATR NaN -> sin eventos, sin excepción
        assert not equal_highs(h, lo, c, 1, 1)["equal_high"].any()
        with pytest.raises(ValueError):
            equal_highs(h, lo, c, tolerance_atr=-0.1)
