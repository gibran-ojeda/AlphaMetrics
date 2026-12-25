"""Fair value gaps (eventos y zonas), order blocks y active_zones_at — a mano."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from structure import (
    active_zones_at,
    fair_value_gaps,
    fvg_zones,
    order_blocks,
)

#  t | high  low  | comentario
#  0 | 10    9    |
#  1 | 12    10   | vela de origen del FVG alcista
#  2 | 13    11   | low 11 > high[0] 10 -> FVG ALCISTA [10, 11] publicado en t2
#  3 | 12    10.5 | mitiga: touch (10.5 <= 11) y mid (10.5 <= 10.5)
#  4 | 11    8    | mitiga full (8 <= 10)
#  5 | 9     7    | high 9 < low[3] 10.5 -> FVG BAJISTA [9, 10.5] publicado en t5
#  6 | 9.5   8    | bajista: touch (9.5 >= 9)
#  7 | 11    9    | bajista: mid (11 >= 9.75) y full (11 >= 10.5)
HL = [(10, 9), (12, 10), (13, 11), (12, 10.5), (11, 8), (9, 7), (9.5, 8), (11, 9)]


def _fvg_series(index: pd.Index | None = None) -> tuple[pd.Series, pd.Series, pd.Series]:
    arr = np.array(HL, dtype=float)
    idx = index if index is not None else pd.RangeIndex(len(arr))
    h = pd.Series(arr[:, 0], index=idx)
    lo = pd.Series(arr[:, 1], index=idx)
    return h, lo, (h + lo) / 2.0


class TestFairValueGaps:
    def test_eventos_a_mano(self) -> None:
        h, lo, c = _fvg_series()
        fv = fair_value_gaps(h, lo, c)
        assert list(np.flatnonzero(fv["fvg_bull"])) == [2]
        assert list(np.flatnonzero(fv["fvg_bear"])) == [5]
        assert (fv["gap_top"].iloc[2], fv["gap_bottom"].iloc[2]) == pytest.approx((11.0, 10.0))
        assert (fv["gap_top"].iloc[5], fv["gap_bottom"].iloc[5]) == pytest.approx((10.5, 9.0))
        assert fv["gap_top"].drop(index=[2, 5]).isna().all()

    def test_filtro_de_tamano_en_atr(self) -> None:
        # atr_period = 1 -> ATR = TR. TR2 = max(2, |13-11|, |11-11|) = 2 -> gap 1 < 0.6*2
        # TR5 = max(2, |9-9.5|, |7-9.5|) = 2.5 -> gap 1.5 >= 0.6*2.5 = 1.5 (se queda)
        h, lo, c = _fvg_series()
        fv = fair_value_gaps(h, lo, c, min_size_atr=0.6, atr_period=1)
        assert not fv["fvg_bull"].any()
        assert list(np.flatnonzero(fv["fvg_bear"])) == [5]
        fv2 = fair_value_gaps(h, lo, c, min_size_atr=0.5, atr_period=1)
        assert fv2["fvg_bull"].iloc[2]

    def test_corta_plana_e_invalidos(self) -> None:
        flat = pd.Series([1.0] * 10)
        fv = fair_value_gaps(flat, flat, flat)
        assert not fv["fvg_bull"].any() and not fv["fvg_bear"].any()
        assert len(fair_value_gaps(flat[:2], flat[:2], flat[:2])) == 2
        with pytest.raises(ValueError):
            fair_value_gaps(flat, flat, flat, min_size_atr=-1.0)


class TestFvgZones:
    @pytest.mark.parametrize(
        "fill,expected", [("touch", [3, 6]), ("mid", [3, 7]), ("full", [4, 7])]
    )
    def test_zonas_y_mitigacion(self, fill: str, expected: list[int]) -> None:
        h, lo, c = _fvg_series()
        z = fvg_zones(h, lo, c, fill=fill)
        assert z["created_at"].tolist() == [2, 5]
        assert z["origin_idx"].tolist() == [1, 4]
        assert z["side"].tolist() == ["bull", "bear"]
        assert z["top"].tolist() == pytest.approx([11.0, 10.5])
        assert z["bottom"].tolist() == pytest.approx([10.0, 9.0])
        assert z["filled_at"].tolist() == expected

    def test_zona_abierta_es_menos_uno(self) -> None:
        h, lo, c = _fvg_series()
        z = fvg_zones(h.iloc[:6], lo.iloc[:6], c.iloc[:6], fill="mid")
        # el FVG bajista (t5) aún no se ha mitigado en los datos disponibles
        assert z["filled_at"].tolist() == [3, -1]
        assert pd.isna(z["filled_time"].iloc[1])

    def test_tiempos_con_indice_datetime(self) -> None:
        idx = pd.date_range("2026-03-02 10:00", periods=len(HL), freq="5min")
        h, lo, c = _fvg_series(idx)
        z = fvg_zones(h, lo, c)
        assert z["created_time"].iloc[0] == idx[2]
        assert z["origin_time"].iloc[1] == idx[4]
        assert z["filled_time"].iloc[1] == idx[6]

    def test_fill_invalido(self) -> None:
        h, lo, c = _fvg_series()
        with pytest.raises(ValueError, match="fill"):
            fvg_zones(h, lo, c, fill="half")


class TestActiveZonesAt:
    def test_por_posicion(self) -> None:
        h, lo, c = _fvg_series()
        z = fvg_zones(h, lo, c)  # touch: bull [2, 3), bear [5, 6)
        assert active_zones_at(z, 1).empty
        assert active_zones_at(z, 2)["side"].tolist() == ["bull"]
        assert active_zones_at(z, 3).empty  # mitigada al cierre de la barra 3
        assert active_zones_at(z, 5)["side"].tolist() == ["bear"]
        assert active_zones_at(z, 6).empty
        zm = fvg_zones(h, lo, c, fill="mid")
        assert active_zones_at(zm, 6)["side"].tolist() == ["bear"]

    def test_por_etiqueta_de_tiempo(self) -> None:
        idx = pd.date_range("2026-03-02 10:00", periods=len(HL), freq="5min")
        h, lo, c = _fvg_series(idx)
        z = fvg_zones(h, lo, c, fill="mid")
        assert active_zones_at(z, idx[2])["side"].tolist() == ["bull"]
        assert active_zones_at(z, idx[6])["side"].tolist() == ["bear"]
        assert active_zones_at(z, idx[7]).empty

    def test_tabla_sin_columnas(self) -> None:
        with pytest.raises(ValueError, match="missing"):
            active_zones_at(pd.DataFrame({"top": [1.0]}), 0)


# Order blocks: misma secuencia que el test de market_structure (left = right = 1),
# close = [10,12,11,13,12,14,11,10,12,9,15], high = c+0.5, low = c-0.5 y opens que
# definen el color: bajistas (o = c+0.3) en 2, 4, 6, 7, 9; alcistas (o = c-0.3) en 1, 3,
# 5, 8, 10; doji en 0.
#   BOS up t3 (pivote 1):    mínimo de (1,3] en 2; última bajista en (1,2] -> 2
#   BOS up t5 (pivote 3):    mínimo de (3,5] en 4; última bajista -> 4
#   CHoCH down t6 (piv. 4):  máximo de (4,6] en 5; última alcista en (4,5] -> 5
#   BOS down t9 (piv. 7):    máximo de (7,9] en 8; última alcista -> 8
#   CHoCH up t10 (piv. 8):   mínimo de (8,10] en 9; última bajista -> 9
CLOSE = np.array([10.0, 12, 11, 13, 12, 14, 11, 10, 12, 9, 15])
COLOR = np.array([0, -1, 1, -1, 1, -1, 1, 1, -1, 1, -1])  # +1 = bajista (o > c)


class TestOrderBlocks:
    def test_order_blocks_a_mano(self) -> None:
        c = pd.Series(CLOSE)
        o = c + 0.3 * COLOR
        h, lo = c + 0.5, c - 0.5
        ob = order_blocks(o, h, lo, c, left=1, right=1)
        assert ob["created_at"].tolist() == [3, 5, 6, 9, 10]
        assert ob["origin_idx"].tolist() == [2, 4, 5, 8, 9]
        assert ob["side"].tolist() == ["bull", "bull", "bear", "bear", "bull"]
        assert ob["top"].tolist() == pytest.approx([11.5, 12.5, 14.5, 12.5, 9.5])
        assert ob["bottom"].tolist() == pytest.approx([10.5, 11.5, 13.5, 11.5, 8.5])
        # touch: bull 11.5 -> low4 = 11.5 (t4); bull 12.5 -> low6 = 10.5 (t6);
        # bear 13.5 -> high10 = 15.5 (t10); bear 11.5 -> t10; el último sigue abierto
        assert ob["filled_at"].tolist() == [4, 6, 10, 10, -1]

    def test_sin_vela_contraria_no_hay_ob(self) -> None:
        # Todas las velas doji (open == close): ninguna es bajista ni alcista
        c = pd.Series(CLOSE)
        ob = order_blocks(c, c + 0.5, c - 0.5, c, 1, 1)
        assert ob.empty
        assert list(ob.columns)[:3] == ["created_at", "created_time", "origin_idx"]

    def test_invalidos(self) -> None:
        c = pd.Series(CLOSE)
        with pytest.raises(ValueError):
            order_blocks(c, c, c, c, fill="x")
        with pytest.raises(ValueError):
            order_blocks(c, c, c, c, break_on="x")
