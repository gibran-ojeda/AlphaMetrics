"""Connors RSI y sus componentes (streak, RSI del streak, percent rank)."""
import math

import numpy as np
import pandas as pd
import pytest

from momentum import (
    ConnorsRsiResult,
    connors_rsi,
    percent_rank,
    rsi_streak,
    updown_streak,
)
from trend.rsi import rsi


def _s(values: list[float]) -> pd.Series:
    return pd.Series(values, dtype=float)


class TestUpdownStreak:
    def test_a_mano(self):
        # close=[1,2,3,2,1,1,2] -> sube,sube,baja,baja,igual(reset),sube
        out = updown_streak(_s([1, 2, 3, 2, 1, 1, 2]))
        assert out.tolist() == [0.0, 1.0, 2.0, -1.0, -2.0, 0.0, 1.0]

    def test_nan_resetea(self):
        out = updown_streak(_s([1, 2, np.nan, 3, 4]))
        assert out.iloc[:2].tolist() == [0.0, 1.0]
        assert math.isnan(out.iloc[2]) and math.isnan(out.iloc[3])
        assert out.iloc[4] == 1.0  # la cuenta empezó de nuevo

    def test_vacia(self):
        assert len(updown_streak(_s([]))) == 0


class TestPercentRank:
    def test_a_mano(self):
        # period=3, x=[1,2,3,2,5,2]
        # idx3: previos [1,2,3], x=2 -> 1 menor -> 33.33
        # idx4: previos [2,3,2], x=5 -> 3 menores -> 100
        # idx5: previos [3,2,5], x=2 -> 0 menores (empate no cuenta) -> 0
        out = percent_rank(_s([1, 2, 3, 2, 5, 2]), period=3)
        assert out.iloc[:3].isna().all()
        assert out.iloc[3:].tolist() == pytest.approx([100.0 / 3.0, 100.0, 0.0])

    def test_nan_en_ventana_da_nan(self):
        out = percent_rank(_s([1, np.nan, 3, 2, 5]), period=2)
        assert math.isnan(out.iloc[2]) and math.isnan(out.iloc[3])
        assert out.iloc[4] == pytest.approx(100.0)


class TestRsiStreak:
    def test_es_rsi_del_streak(self):
        rng = np.random.default_rng(1)
        c = pd.Series(100 + np.cumsum(rng.standard_normal(80)))
        expected = rsi(updown_streak(c), 2)
        np.testing.assert_allclose(
            rsi_streak(c).to_numpy(), expected.to_numpy(), equal_nan=True
        )

    def test_serie_corta_da_nan_sin_lanzar(self):
        assert rsi_streak(_s([1, 2]), period=5).isna().all()

    def test_periodo_invalido(self):
        with pytest.raises(ValueError):
            rsi_streak(_s([1, 2, 3]), period=0)


class TestConnorsRsi:
    def test_media_de_componentes(self):
        rng = np.random.default_rng(2)
        c = pd.Series(100 + np.cumsum(rng.standard_normal(300)))
        res = connors_rsi(c)
        assert isinstance(res, ConnorsRsiResult)
        expected = (res.rsi + res.streak_rsi + res.percent_rank) / 3.0
        np.testing.assert_allclose(
            res.connors_rsi.to_numpy(), expected.to_numpy(), equal_nan=True
        )
        np.testing.assert_allclose(
            res.rsi.to_numpy(), rsi(c, 3).to_numpy(), equal_nan=True
        )
        np.testing.assert_allclose(res.streak.to_numpy(), updown_streak(c).to_numpy())
        valid = res.connors_rsi.dropna()
        assert valid.between(0, 100).all()
        assert res.connors_rsi.first_valid_index() == 101  # rank_period + 1

    def test_primer_valor_valido(self):
        rng = np.random.default_rng(2)
        c = pd.Series(100 + np.cumsum(rng.standard_normal(150)))
        res = connors_rsi(c, rsi_period=3, streak_period=2, rank_period=20)
        assert res.connors_rsi.first_valid_index() == 21

    def test_valores_a_mano(self):
        # close=[1,2,3,2,1,2] rsi_period=1 (100/0), streak_period=1, rank_period=2
        # RSI1 = [-,100,100,0,0,100]
        # streak=[0,1,2,-1,-2,1] -> RSI1(streak)=[-,100,100,0,0,100]
        # ROC1=[-,100,50,-33.33,-50,100] ; PR(2) idx3: prev(100,50),x=-33 -> 0
        #   idx4: prev(50,-33.3), x=-50 -> 0 ; idx5: prev(-33.3,-50), x=100 -> 100
        # CRSI idx3=(0+0+0)/3=0 ; idx4=0 ; idx5=(100+100+100)/3=100
        c = _s([1, 2, 3, 2, 1, 2])
        res = connors_rsi(c, rsi_period=1, streak_period=1, rank_period=2)
        assert res.percent_rank.iloc[3:].tolist() == pytest.approx([0.0, 0.0, 100.0])
        assert res.connors_rsi.iloc[3:].tolist() == pytest.approx([0.0, 0.0, 100.0])

    def test_serie_corta_da_nan(self):
        res = connors_rsi(_s([1, 2, 3]))
        assert res.connors_rsi.isna().all()

    def test_plano_no_lanza_ni_inf(self):
        res = connors_rsi(_s([5.0] * 150))
        assert not np.isinf(res.connors_rsi.to_numpy()).any()
