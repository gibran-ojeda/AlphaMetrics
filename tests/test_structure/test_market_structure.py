"""Estructura de mercado (trend, BOS, CHoCH) — secuencia construida a mano."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from structure import market_structure

# close: idx 0..10 = [10, 12, 11, 13, 12, 14, 11, 10, 12, 9, 15]; high = c+0.5, low = c-0.5
# left = right = 1.
# Swing highs (pivote -> confirmación): 1 (12.5) -> 2, 3 (13.5) -> 4, 5 (14.5) -> 6, 8 (12.5) -> 9
# Swing lows:                           2 (10.5) -> 3, 4 (11.5) -> 5, 7 (9.5) -> 8, 9 (8.5) -> 10
# Recorrido:
#   t3: close 13 > 12.5 (ref high, pivote 1), trend 0  -> BOS up,   trend +1
#   t5: close 14 > 13.5 (pivote 3), trend +1           -> BOS up
#   t6: close 11 < 11.5 (ref low, pivote 4), trend +1  -> CHoCH down, trend -1
#   t9: close 9 < 9.5 (pivote 7), trend -1             -> BOS down
#   t10: close 15 > 12.5 (pivote 8), trend -1          -> CHoCH up, trend +1
CLOSE = [10.0, 12, 11, 13, 12, 14, 11, 10, 12, 9, 15]


def _ohlc(close: list[float]) -> tuple[pd.Series, pd.Series, pd.Series]:
    c = pd.Series(close, dtype=float)
    return c + 0.5, c - 0.5, c


class TestMarketStructure:
    def test_bos_choch_y_trend_a_mano(self) -> None:
        h, lo, c = _ohlc(CLOSE)
        ms = market_structure(h, lo, c, left=1, right=1)
        assert list(np.flatnonzero(ms["bos_up"])) == [3, 5]
        assert list(np.flatnonzero(ms["choch_down"])) == [6]
        assert list(np.flatnonzero(ms["bos_down"])) == [9]
        assert list(np.flatnonzero(ms["choch_up"])) == [10]
        assert ms["trend"].tolist() == [0, 0, 0, 1, 1, 1, -1, -1, -1, -1, 1]
        brk = ms["broken_level"]
        assert brk.iloc[[3, 5, 6, 9, 10]].tolist() == pytest.approx([12.5, 13.5, 11.5, 9.5, 12.5])
        assert ms["broken_idx"].iloc[[3, 5, 6, 9, 10]].tolist() == [1, 3, 4, 7, 8]
        assert brk.drop(index=[3, 5, 6, 9, 10]).isna().all()

    def test_swing_trend_por_secuencia(self) -> None:
        # t5: HH (13.5>12.5) + HL (11.5>10.5) -> +1; t8: LL (9.5<11.5) con HH -> 0;
        # t9: LH (12.5<14.5) + LL -> -1
        h, lo, c = _ohlc(CLOSE)
        ms = market_structure(h, lo, c, left=1, right=1)
        assert ms["swing_trend"].tolist() == [0, 0, 0, 0, 0, 1, 1, 1, 0, -1, -1]

    def test_cada_nivel_se_rompe_una_sola_vez(self) -> None:
        # Tras el BOS de t3, otro cierre por encima de 12.5 en t4 no repite evento
        h, lo, c = _ohlc([10.0, 12, 11, 13, 13.2, 13.4])
        ms = market_structure(h, lo, c, 1, 1)
        assert list(np.flatnonzero(ms["bos_up"])) == [3]

    def test_break_on_wick_vs_close(self) -> None:
        # Swing high 12.5 (pivote 1, confirmado en 2). En t3 high = 12.7 > 12.5 pero
        # close = 12.2 < 12.5: rompe por mecha, no por cierre.
        h, lo, c = _ohlc([10.0, 12, 11, 12.2, 11.8])
        by_close = market_structure(h, lo, c, 1, 1, break_on="close")
        by_wick = market_structure(h, lo, c, 1, 1, break_on="wick")
        assert not by_close["bos_up"].any()
        assert list(np.flatnonzero(by_wick["bos_up"])) == [3]
        assert by_wick["broken_level"].iloc[3] == pytest.approx(12.5)

    def test_doble_ruptura_ambigua_no_emite_eventos(self) -> None:
        # Barra exterior en t4 (high 20, low 0) rompe por mecha el swing high 12.5
        # y el swing low 10.5 a la vez -> ambos se consumen, sin evento, trend igual.
        h, lo, c = _ohlc([10.0, 12, 11, 11.5, 11.5, 13.0])
        h.iloc[4], lo.iloc[4] = 20.0, 0.0
        ms = market_structure(h, lo, c, 1, 1, break_on="wick")
        events = ms[["bos_up", "bos_down", "choch_up", "choch_down"]]
        assert not events.to_numpy().any()
        assert (ms["trend"] == 0).all()

    def test_trend_sembrado_por_secuencia_hh_hl(self) -> None:
        # Sin ninguna ruptura: highs 12.5 -> 13.5 (HH) y lows 10.5 -> 11.5 (HL)
        # siembran trend +1 al confirmarse el segundo low (t5), aunque no haya BOS.
        h, lo, c = _ohlc([10.0, 12, 11, 13, 12, 13.2, 12.8])
        h.iloc[3], lo.iloc[3] = 13.5, 12.0
        c.iloc[3] = 12.4  # cierre bajo 12.5: no rompe el swing high del pivote 1
        ms = market_structure(h, lo, c, 1, 1)
        assert not ms["bos_up"].any()
        assert ms["trend"].iloc[5] == 1

    def test_plana_corta_e_invalidos(self) -> None:
        flat = pd.Series([1.0] * 30)
        ms = market_structure(flat, flat, flat)
        assert (ms["trend"] == 0).all() and not ms["bos_up"].any()
        assert len(market_structure(flat[:2], flat[:2], flat[:2])) == 2
        with pytest.raises(ValueError, match="break_on"):
            market_structure(flat, flat, flat, break_on="body")
        with pytest.raises(ValueError):
            market_structure(flat, flat, flat, left=0)
