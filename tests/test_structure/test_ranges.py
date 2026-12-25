"""Rupturas de rango, retests, consolidación e inside bars — a mano."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from structure import consolidation, inside_range, range_breakout, retest
from structure.ranges import RETEST_OUTCOMES


class TestRangeBreakout:
    def test_valores_a_mano(self) -> None:
        # period = 3; high = [10, 11, 12, 11, 13, 12, 9], low = high - 1, close = high - 0.5
        # t3: upper = max(10,11,12) = 12; t4: upper = max(11,12,11) = 12, close 12.5 > 12
        # t6: lower = min(10, 12, 11) = 10, close 8.5 < 10 -> ruptura bajista
        h = pd.Series([10.0, 11, 12, 11, 13, 12, 9])
        lo, c = h - 1.0, h - 0.5
        rb = range_breakout(h, lo, c, period=3)
        assert rb["upper"].iloc[:3].isna().all()
        assert rb["upper"].iloc[4] == pytest.approx(12.0)
        assert list(np.flatnonzero(rb["break_up"])) == [4]
        assert rb["lower"].iloc[6] == pytest.approx(10.0)
        assert list(np.flatnonzero(rb["break_down"])) == [6]

    def test_wick_vs_close(self) -> None:
        # t3: high 12.4 > upper 12 pero close 11.6 < 12
        h = pd.Series([10.0, 11, 12, 12.4])
        lo = h - 1.0
        c = pd.Series([9.5, 10.5, 11.5, 11.6])
        assert not range_breakout(h, lo, c, 3)["break_up"].any()
        assert range_breakout(h, lo, c, 3, confirm="wick")["break_up"].iloc[3]

    def test_corta_e_invalidos(self) -> None:
        s = pd.Series([1.0, 2.0])
        rb = range_breakout(s, s, s, period=20)
        assert not rb["break_up"].any()
        with pytest.raises(ValueError):
            range_breakout(s, s, s, period=0)
        with pytest.raises(ValueError, match="confirm"):
            range_breakout(s, s, s, confirm="open")


def _retest_data(close: list[float]) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    c = pd.Series(close)
    return c, c + 0.3, c - 0.3, pd.Series(10.0, index=c.index)


class TestRetest:
    def test_retest_alcista_a_mano(self) -> None:
        # nivel 10; close = [9, 9.5, 10.5, 11, 10.2, 11]; low = c - 0.3
        # ruptura en t2 (10.5 > 10 y 9.5 <= 10); ATR(14) NaN -> tolerancia 0
        # t3: low 10.7 > 10 (no toca); t4: low 9.9 <= 10 y close 10.2 > 10 -> RETEST
        c, h, lo, lvl = _retest_data([9.0, 9.5, 10.5, 11, 10.2, 11])
        rt = retest(c, h, lo, lvl)
        assert list(np.flatnonzero(rt["retest_up"])) == [4]
        assert rt["retest_level"].iloc[4] == pytest.approx(10.0)
        assert rt["break_idx"].iloc[4] == 2
        assert not rt["retest_down"].any()

    def test_retest_bajista(self) -> None:
        # ruptura bajista en t2 (9.5 < 10, 10.5 >= 10); t4 high 10.1 >= 10 y close 9.8 < 10
        c, h, lo, lvl = _retest_data([11.0, 10.5, 9.5, 9.0, 9.8, 9.0])
        rt = retest(c, h, lo, lvl)
        assert list(np.flatnonzero(rt["retest_down"])) == [4]

    def test_fallo_de_ruptura_cancela(self) -> None:
        # t3 cierra bajo 10: la ruptura alcista falla (y es ruptura bajista);
        # t4 cierra sobre 10: cancela la bajista -> sin retests
        c, h, lo, lvl = _retest_data([9.0, 9.5, 10.5, 9.8, 10.2])
        rt = retest(c, h, lo, lvl)
        assert not rt["retest_up"].any() and not rt["retest_down"].any()

    def test_ventana_within(self) -> None:
        c, h, lo, lvl = _retest_data([9.0, 9.5, 10.5, 11, 10.2, 11])
        assert not retest(c, h, lo, lvl, within=1)["retest_up"].any()

    def test_tolerancia_en_atr(self) -> None:
        # atr_period = 1 -> ATR3 = TR3 = max(0.6, |11.3-10.5|, |10.7-10.5|) = 0.8.
        # low3 = 10.7 <= 10 + 1.0 * 0.8 -> retest en t3 con tolerancia 1 ATR
        c, h, lo, lvl = _retest_data([9.0, 9.5, 10.5, 11, 10.2, 11])
        rt = retest(c, h, lo, lvl, tolerance_atr=1.0, atr_period=1)
        assert list(np.flatnonzero(rt["retest_up"])) == [3]

    def test_nivel_movil_no_crea_espera_contraria(self) -> None:
        # regresión A3: techo de Donchian(3) previo. Ruptura en t3 (close 11 > techo 10,3);
        # en t4 el techo sube a 11,3 (máximo de t3) y queda por encima del cierre 11,1: antes
        # eso era una «ruptura bajista» que sustituía la espera alcista y el retest de t5
        # (mínimo 10,2 <= 10,3, cierre 10,6 > 10,3) se perdía.
        c = pd.Series([10.0, 10.0, 10.0, 11.0, 11.1, 10.6, 11.0])
        h, lo = c + 0.3, c - 0.4
        upper = h.rolling(3).max().shift(1)
        rt = retest(c, h, lo, upper, tolerance_atr=0.0)
        assert list(np.flatnonzero(rt["retest_up"])) == [5]
        assert rt["retest_level"].iloc[5] == pytest.approx(10.3)
        assert rt["break_idx"].iloc[5] == 3
        assert rt["end_up"].iloc[5] == "retest" and rt["end_up_idx"].iloc[5] == 3
        # el salto del nivel sobre el cierre en t4 no es una ruptura bajista
        assert not rt["break_down"].any() and not rt["retest_down"].any()

    def test_canal_con_nivel_inferior(self) -> None:
        c = pd.Series([10.0, 10.0, 10.0, 11.0, 11.1, 10.6, 11.0, 9.0, 9.5, 9.2])
        h, lo = c + 0.3, c - 0.4
        upper = h.rolling(3).max().shift(1)
        lower = lo.rolling(3).min().shift(1)
        rt = retest(c, h, lo, upper, tolerance_atr=0.0, level_down=lower)
        assert list(np.flatnonzero(rt["break_up"])) == [3]
        assert list(np.flatnonzero(rt["break_down"])) == [7]
        assert list(np.flatnonzero(rt["retest_up"])) == [5]
        # t7 rompe el suelo 10,2; t8 cierra 9,5 < 10,2 con máximo 9,8 < 10,2: no toca;
        # t9 tampoco -> la espera bajista sigue pendiente
        assert (rt["end_down_idx"] == -1).all() and (rt["end_down"] == "").all()

    def test_desenlaces(self) -> None:
        # fallo: ruptura en t2, cierre bajo el nivel en t3
        c, h, lo, lvl = _retest_data([9.0, 9.5, 10.5, 9.8, 9.0])
        rt = retest(c, h, lo, lvl)
        assert rt["end_up"].iloc[3] == "failed" and rt["end_up_idx"].iloc[3] == 2
        # caducidad: within=1 y el retest llegaría en t4 (se sabe en t4, no antes)
        c, h, lo, lvl = _retest_data([9.0, 9.5, 10.5, 11, 10.2, 11])
        rt = retest(c, h, lo, lvl, within=1)
        assert rt["end_up"].iloc[4] == "expired" and rt["end_up_idx"].iloc[4] == 2
        assert (rt["end_up"].iloc[:4] == "").all()
        assert set(rt["end_up"]) | set(rt["end_down"]) <= {"", *RETEST_OUTCOMES}

    def test_invalidos(self) -> None:
        c, h, lo, lvl = _retest_data([9.0, 10.5])
        with pytest.raises(ValueError):
            retest(c, h, lo, lvl, within=0)
        with pytest.raises(ValueError, match="level_series"):
            retest(c, h, lo, lvl.reset_index(drop=True).set_axis([5, 6]))


class TestConsolidation:
    def test_a_mano(self) -> None:
        # period = 2, atr_period = 1 (ATR = TR):
        # h = [10, 10.2, 10.1, 13], l = [9.8, 9.9, 9.9, 10], c = [10, 10, 10, 12.5]
        # t1: rango = 10.2-9.8 = 0.4; TR1 = max(0.3, 0.2, 0.1) = 0.3 -> 0.4 <= 2*0.3 OK
        # t2: rango = 10.2-9.9 = 0.3; TR2 = 0.2 -> 0.3 <= 0.4 OK
        # t3: rango = 13-9.9 = 3.1;   TR3 = 3.0 -> 3.1 <= 6 OK con mult 2; falla con 1
        h = pd.Series([10.0, 10.2, 10.1, 13.0])
        lo = pd.Series([9.8, 9.9, 9.9, 10.0])
        c = pd.Series([10.0, 10.0, 10.0, 12.5])
        assert consolidation(h, lo, c, 2, 2.0, 1).tolist() == [False, True, True, True]
        assert consolidation(h, lo, c, 2, 1.0, 1).tolist() == [False, False, False, False]

    def test_plana_y_corta(self) -> None:
        flat = pd.Series([5.0] * 30)
        out = consolidation(flat, flat, flat)
        assert out.dtype == bool
        assert out.iloc[-1]  # rango 0 <= mult * ATR 0
        assert not consolidation(flat[:3], flat[:3], flat[:3]).any()


class TestInsideRange:
    def test_inside_bar(self) -> None:
        h = pd.Series([10.0, 9.5, 11.0, 10.5])
        lo = pd.Series([8.0, 8.5, 7.0, 9.0])
        assert inside_range(h, lo).tolist() == [False, True, False, True]
        # period = 2: t2 -> rango previo [8, 10]; 11 > 10 -> False
        assert inside_range(h, lo, 2).tolist() == [False, False, False, True]
