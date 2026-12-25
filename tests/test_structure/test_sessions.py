"""Pivots, niveles de sesión previa / en desarrollo e initial balance — a mano."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from structure import (
    ib_ext,
    initial_balance,
    pivot_points,
    prev_session_levels,
    session_levels,
)

# 11 barras; ancla en 2, 5 y 8 -> barras 0-1 = sesión parcial (id 0), sesiones 1, 2, 3.
#   sesión 1 (barras 2-4): high [10, 12, 11]  low [9, 10, 9.5]  close [..., 11]
#       H = 12, L = 9, C = 11
#   sesión 2 (barras 5-7): high [13, 14, 12]  low [11, 12, 10]  close [..., 12]
#       H = 14, L = 10, C = 12
HIGH = [20.0, 21, 10, 12, 11, 13, 14, 12, 15, 16, 15]
LOW = [19.0, 20, 9, 10, 9.5, 11, 12, 10, 13, 14, 13]
CLOSE = [19.5, 20.5, 9.5, 11.5, 11, 12, 13, 12, 14, 15, 14]
OPEN = [19.2, 20.2, 9.8, 10.5, 11.2, 11.5, 12.8, 12.5, 13.5, 14.5, 14.8]
ANCHOR = [False, False, True, False, False, True, False, False, True, False, False]


def _data() -> tuple[pd.Series, pd.Series, pd.Series, pd.Series, pd.Series]:
    idx = pd.date_range("2026-02-02 09:00", periods=len(HIGH), freq="15min")
    return (
        pd.Series(OPEN, index=idx),
        pd.Series(HIGH, index=idx),
        pd.Series(LOW, index=idx),
        pd.Series(CLOSE, index=idx),
        pd.Series(ANCHOR, index=idx),
    )


class TestPrevSessionLevels:
    def test_valores_a_mano(self) -> None:
        _, h, lo, c, a = _data()
        prev = prev_session_levels(h, lo, c, a)
        # sesión parcial y primera sesión anclada: NaN (no hay sesión previa completa)
        assert prev.iloc[:5].isna().all().all()
        assert prev["prev_high"].iloc[5:8].tolist() == pytest.approx([12.0] * 3)
        assert prev["prev_low"].iloc[5:8].tolist() == pytest.approx([9.0] * 3)
        assert prev["prev_close"].iloc[5:8].tolist() == pytest.approx([11.0] * 3)
        assert prev.iloc[8].tolist() == pytest.approx([14.0, 10.0, 12.0])

    def test_close_nan_al_final_usa_el_ultimo_valido(self) -> None:
        _, h, lo, c, a = _data()
        c = c.copy()
        c.iloc[4] = np.nan
        prev = prev_session_levels(h, lo, c, a)
        assert prev["prev_close"].iloc[5] == pytest.approx(11.5)

    def test_ancla_desalineada(self) -> None:
        _, h, lo, c, a = _data()
        with pytest.raises(ValueError, match="anchor"):
            prev_session_levels(h, lo, c, a.reset_index(drop=True))

    def test_min_bars_descarta_sesiones_cortas(self) -> None:
        # sesiones 1 y 2 tienen 3 barras: con min_bars=3 son referencia, con 4 no
        _, h, lo, c, a = _data()
        ok = prev_session_levels(h, lo, c, a, min_bars=3)
        assert ok.equals(prev_session_levels(h, lo, c, a))
        short = prev_session_levels(h, lo, c, a, min_bars=4)
        assert short.isna().all().all()
        assert pivot_points(h, lo, c, a, min_bars=4)["pp"].isna().all()
        assert pivot_points(h, lo, c, a, min_bars=3)["pp"].iloc[5] == pytest.approx(32 / 3)
        with pytest.raises(ValueError):
            prev_session_levels(h, lo, c, a, min_bars=0)

    def test_min_bars_solo_afecta_a_la_sesion_corta(self) -> None:
        # sesión 2 recortada a 1 barra (ancla extra en 6): la sesión 3 no tiene referencia
        # pero la 2 sí (la 1 tiene 3 barras)
        _, h, lo, c, a = _data()
        a = a.copy()
        a.iloc[6] = True
        prev = prev_session_levels(h, lo, c, a, min_bars=2)
        assert prev["prev_high"].iloc[5] == pytest.approx(12.0)
        assert np.isnan(prev["prev_high"].iloc[6])  # sesión 2 (barra 5) tiene 1 barra
        assert prev["prev_high"].iloc[8] == pytest.approx(14.0)  # sesión 3 (6-7): 2 barras


class TestPivotPoints:
    def test_classic(self) -> None:
        # Sesión 2 usa H=12, L=9, C=11: PP = 32/3; R1 = 2PP-9; S1 = 2PP-12;
        # R2 = PP+3; S2 = PP-3; R3 = 12 + 2(PP-9); S3 = 9 - 2(12-PP)
        _, h, lo, c, a = _data()
        pv = pivot_points(h, lo, c, a, "classic")
        pp = 32.0 / 3.0
        row = pv.iloc[6]
        assert row["pp"] == pytest.approx(pp)
        assert row["r1"] == pytest.approx(2 * pp - 9)
        assert row["s1"] == pytest.approx(2 * pp - 12)
        assert row["r2"] == pytest.approx(pp + 3)
        assert row["s2"] == pytest.approx(pp - 3)
        assert row["r3"] == pytest.approx(12 + 2 * (pp - 9))
        assert row["s3"] == pytest.approx(9 - 2 * (12 - pp))
        assert pv.iloc[:5].isna().all().all()
        # constante dentro de la sesión
        assert pv["pp"].iloc[5:8].nunique() == 1

    def test_fibonacci(self) -> None:
        _, h, lo, c, a = _data()
        pv = pivot_points(h, lo, c, a, "fibonacci")
        pp = 32.0 / 3.0
        assert pv["r1"].iloc[5] == pytest.approx(pp + 0.382 * 3)
        assert pv["s2"].iloc[5] == pytest.approx(pp - 0.618 * 3)
        assert pv["r3"].iloc[5] == pytest.approx(pp + 3)

    def test_camarilla(self) -> None:
        # R_k = C + R*1.1/d, d = 12, 6, 4, 2 ; C = 11, R = 3
        _, h, lo, c, a = _data()
        pv = pivot_points(h, lo, c, a, "camarilla")
        assert list(pv.columns) == ["pp", "r1", "r2", "r3", "r4", "s1", "s2", "s3", "s4"]
        assert pv["r1"].iloc[5] == pytest.approx(11 + 3.3 / 12)
        assert pv["r4"].iloc[5] == pytest.approx(11 + 3.3 / 2)
        assert pv["s3"].iloc[5] == pytest.approx(11 - 3.3 / 4)

    def test_woodie(self) -> None:
        # PP = (12 + 9 + 2*11) / 4 = 10.75 ; R1 = 2PP - L = 12.5
        _, h, lo, c, a = _data()
        pv = pivot_points(h, lo, c, a, "woodie")
        assert pv["pp"].iloc[5] == pytest.approx(10.75)
        assert pv["r1"].iloc[5] == pytest.approx(12.5)
        assert pv["s1"].iloc[5] == pytest.approx(9.5)

    def test_metodo_invalido_y_serie_vacia(self) -> None:
        _, h, lo, c, a = _data()
        with pytest.raises(ValueError, match="method"):
            pivot_points(h, lo, c, a, "demark")
        assert pivot_points(h[:0], lo[:0], c[:0], a[:0]).empty


class TestSessionLevels:
    def test_running_a_mano(self) -> None:
        o, h, lo, _, a = _data()
        sl = session_levels(o, h, lo, a)
        assert sl.iloc[:2].isna().all().all()  # antes de la primera ancla
        assert sl["session_open"].iloc[2:5].tolist() == pytest.approx([9.8] * 3)
        assert sl["session_high"].iloc[2:5].tolist() == pytest.approx([10, 12, 12])
        assert sl["session_low"].iloc[2:5].tolist() == pytest.approx([9, 9, 9])
        assert sl["session_open"].iloc[5] == pytest.approx(11.5)
        assert sl["session_high"].iloc[5:8].tolist() == pytest.approx([13, 14, 14])
        assert sl["session_low"].iloc[5:8].tolist() == pytest.approx([11, 11, 10])

    def test_open_nan_en_la_primera_barra_no_mira_al_futuro(self) -> None:
        o, h, lo, _, a = _data()
        o = o.copy()
        o.iloc[5] = np.nan
        sl = session_levels(o, h, lo, a)
        assert np.isnan(sl["session_open"].iloc[5])
        assert sl["session_open"].iloc[6] == pytest.approx(12.8)


class TestInitialBalance:
    def test_ib_de_dos_barras(self) -> None:
        # IB = 2 barras: sesión 1 -> barras 2-3 -> high 12, low 9, completo desde la 3
        _, h, lo, _, a = _data()
        ib = initial_balance(h, lo, a, bars=2)
        assert ib["ib_complete"].tolist() == [
            False, False, False, True, True, False, True, True, False, True, True,
        ]
        assert ib["ib_high"].iloc[3:5].tolist() == pytest.approx([12.0, 12.0])
        assert ib["ib_low"].iloc[3:5].tolist() == pytest.approx([9.0, 9.0])
        assert ib["ib_high"].iloc[6] == pytest.approx(14.0)
        assert ib["ib_low"].iloc[7] == pytest.approx(11.0)
        assert np.isnan(ib["ib_high"].iloc[2])

    def test_sesion_mas_corta_que_el_ib(self) -> None:
        _, h, lo, _, a = _data()
        ib = initial_balance(h, lo, a, bars=5)
        assert not ib["ib_complete"].any()
        with pytest.raises(ValueError):
            initial_balance(h, lo, a, bars=0)

    def test_extensiones(self) -> None:
        # IB 12 / 9 (R = 3): k = 1.5 -> up = 9 + 4.5 = 13.5, down = 12 - 4.5 = 7.5
        _, h, lo, _, a = _data()
        ib = initial_balance(h, lo, a, bars=2)
        ext = ib_ext(ib["ib_high"], ib["ib_low"], mult=(1.5, 2.0))
        assert ext["ext_up_1.5"].iloc[3] == pytest.approx(13.5)
        assert ext["ext_down_1.5"].iloc[3] == pytest.approx(7.5)
        assert ext["ext_up_2.0"].iloc[3] == pytest.approx(15.0)
        assert ext["ext_up_1.5"].iloc[2] != ext["ext_up_1.5"].iloc[2]  # NaN
        with pytest.raises(ValueError):
            ib_ext(ib["ib_high"], ib["ib_low"], mult=(0.0,))
