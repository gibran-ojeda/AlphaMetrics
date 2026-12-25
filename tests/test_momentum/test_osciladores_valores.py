"""Osciladores de momentum — valores calculados a mano en series pequeñas."""
import math

import numpy as np
import pandas as pd
import pytest

from momentum import (
    PpoResult,
    StochRsiResult,
    TrixResult,
    TsiResult,
    accelerator_oscillator,
    awesome_oscillator,
    cci,
    cmo,
    fisher_transform,
    mfi,
    momentum,
    ppo,
    roc,
    stoch_rsi,
    trix,
    tsi,
    ultimate_oscillator,
    williams_r,
)
from trend.ema import ema


def _s(values: list[float]) -> pd.Series:
    return pd.Series(values, dtype=float)


class TestRocMomentum:
    def test_roc_a_mano(self):
        # period=2: roc[2]=(12-10)/10*100=20 ; roc[3]=(9-11)/11*100=-18.1818...
        r = roc(_s([10, 11, 12, 9]), period=2)
        assert r.iloc[:2].isna().all()
        assert r.iloc[2] == pytest.approx(20.0)
        assert r.iloc[3] == pytest.approx(-200.0 / 11.0)

    def test_roc_referencia_cero_da_nan(self):
        r = roc(_s([0, 5, 6]), period=1)
        assert math.isnan(r.iloc[1])  # (5-0)/0 -> NaN, nunca inf
        assert r.iloc[2] == pytest.approx(20.0)

    def test_momentum_a_mano(self):
        # period=2: [nan, nan, 12-10, 9-11]
        m = momentum(_s([10, 11, 12, 9]), period=2)
        assert m.iloc[:2].isna().all()
        assert m.iloc[2:].tolist() == pytest.approx([2.0, -2.0])

    @pytest.mark.parametrize("fn", [roc, momentum])
    def test_periodo_invalido(self, fn):
        with pytest.raises(ValueError):
            fn(_s([1, 2, 3]), period=0)


class TestCci:
    def test_valores_a_mano(self):
        # H=L=C => TP=[1,2,6,3], period=3
        # idx2: media=3, MAD=(2+1+3)/3=2 -> (6-3)/(0.015*2)=100
        # idx3: ventana [2,6,3] media=11/3, MAD=(5/3+7/3+2/3)/3=14/9
        #       -> (3-11/3)/(0.015*14/9) = -6/0.21 = -28.5714...
        tp = _s([1, 2, 6, 3])
        out = cci(tp, tp, tp, period=3)
        assert out.iloc[:2].isna().all()
        assert out.iloc[2] == pytest.approx(100.0)
        assert out.iloc[3] == pytest.approx(-6.0 / 0.21)

    def test_ventana_plana_da_nan(self):
        tp = _s([5, 5, 5, 5])
        assert cci(tp, tp, tp, period=3).isna().all()

    def test_constante_invalida(self):
        tp = _s([1, 2, 3])
        with pytest.raises(ValueError, match="constant"):
            cci(tp, tp, tp, period=2, constant=0.0)


class TestWilliamsR:
    def test_valores_a_mano(self):
        # period=2, idx1: HH=12, LL=8, C=11 -> -100*(12-11)/(12-8) = -25
        # period=2, idx2: HH=12, LL=7, C=8  -> -100*(12-8)/(12-7)  = -80
        h = _s([10, 12, 11])
        lo = _s([8, 9, 7])
        c = _s([9, 11, 8])
        out = williams_r(h, lo, c, period=2)
        assert math.isnan(out.iloc[0])
        assert out.iloc[1] == pytest.approx(-25.0)
        assert out.iloc[2] == pytest.approx(-80.0)

    def test_extremos(self):
        h = _s([10, 12, 15])
        lo = _s([8, 9, 9])
        assert williams_r(h, lo, _s([9, 11, 15]), period=3).iloc[2] == pytest.approx(0.0)
        assert williams_r(h, lo, _s([9, 11, 8]), period=3).iloc[2] == pytest.approx(-100.0)

    def test_rango_cero_da_nan(self):
        flat = _s([7, 7, 7])
        assert williams_r(flat, flat, flat, period=2).isna().all()


class TestMfi:
    def test_valores_a_mano(self):
        # TP=[10,11,10,12], vol=[1,2,3,4] -> RMF=[10,22,30,48]
        # dTP: [-, +1, -1, +2] -> PMF=[-,22,0,48], NMF=[-,0,30,0]
        # period=3, idx3 (barras 1..3): PMF=70, NMF=30 -> 100*70/100 = 70
        tp = _s([10, 11, 10, 12])
        out = mfi(tp, tp, tp, _s([1, 2, 3, 4]), period=3)
        assert out.iloc[:3].isna().all()
        assert out.iloc[3] == pytest.approx(70.0)

    def test_todo_al_alza_da_100(self):
        tp = _s([1, 2, 3, 4])
        assert mfi(tp, tp, tp, _s([1, 1, 1, 1]), period=3).iloc[3] == pytest.approx(100.0)

    def test_volumen_cero_en_ventana_da_nan(self):
        tp = _s([10, 11, 10, 12, 13])
        vol = _s([5, 5, 0, 0, 0])
        # RMF=[50,55,0,0,0] ; PMF=[-,55,0,0,0] ; NMF=[-,0,0,0,0] ; period=2
        # idx2: PMF=55, NMF=0 -> 100 ; idx3/idx4: ventana con volumen 0 -> NaN
        out = mfi(tp, tp, tp, vol, period=2)
        assert out.iloc[2] == pytest.approx(100.0)
        assert math.isnan(out.iloc[3])
        assert math.isnan(out.iloc[4])
        assert not np.isinf(out.to_numpy()).any()

    def test_tp_plano_da_nan(self):
        tp = _s([10, 10, 10, 10])
        assert mfi(tp, tp, tp, _s([1, 2, 3, 4]), period=2).isna().all()


class TestCmo:
    def test_a_mano(self):
        # dC=[-,+2,-1,+3], period=3 -> SU=5, SD=1 -> 100*4/6
        out = cmo(_s([10, 12, 11, 14]), period=3)
        assert out.iloc[:3].isna().all()
        assert out.iloc[3] == pytest.approx(400.0 / 6.0)

    def test_extremos_y_plano(self):
        assert cmo(_s([1, 2, 3, 4]), period=3).iloc[3] == pytest.approx(100.0)
        assert cmo(_s([4, 3, 2, 1]), period=3).iloc[3] == pytest.approx(-100.0)
        assert cmo(_s([4, 4, 4, 4]), period=3).isna().all()


class TestUltimateOscillator:
    def test_a_mano(self):
        # H=[10,12,11,13] L=[8,9,9,10] C=[9,11,10,12]; p=(1,2,3)
        # TL=min(L,Cprev)=[-,9,9,10] ; TH=max(H,Cprev)=[-,12,11,13]
        # BP=C-TL=[-,2,1,2] ; TR=TH-TL=[-,3,2,3]
        # idx3: A1=2/3, A2=(1+2)/(2+3)=0.6, A3=(2+1+2)/(3+2+3)=0.625
        # UO=100*(4*2/3+2*0.6+0.625)/7 = 64.1666...
        h = _s([10, 12, 11, 13])
        lo = _s([8, 9, 9, 10])
        c = _s([9, 11, 10, 12])
        out = ultimate_oscillator(h, lo, c, p1=1, p2=2, p3=3)
        assert out.iloc[:3].isna().all()
        expected = 100.0 * (4 * 2 / 3 + 2 * 0.6 + 0.625) / 7.0
        assert out.iloc[3] == pytest.approx(expected)
        assert expected == pytest.approx(64.1667, abs=1e-3)

    def test_rango_cero_da_nan(self):
        flat = _s([3, 3, 3, 3, 3])
        assert ultimate_oscillator(flat, flat, flat, 1, 2, 3).isna().all()


class TestAwesomeAccelerator:
    def test_ao_a_mano(self):
        # MP=[1,2,4,7,11], fast=2 slow=3
        # idx2: 3 - 7/3 = 2/3 ; idx3: 5.5 - 13/3 = 7/6 ; idx4: 9 - 22/3 = 5/3
        p = _s([1, 2, 4, 7, 11])
        out = awesome_oscillator(p, p, fast=2, slow=3)
        assert out.iloc[:2].isna().all()
        assert out.iloc[2:].tolist() == pytest.approx([2 / 3, 7 / 6, 5 / 3])

    def test_acelerador_a_mano(self):
        # AO=[-,-,2/3,7/6,5/3], smooth=2
        # idx3: 7/6 - (2/3+7/6)/2 = 7/6 - 11/12 = 0.25 ; idx4: 5/3 - (7/6+5/3)/2 = 0.25
        p = _s([1, 2, 4, 7, 11])
        out = accelerator_oscillator(p, p, fast=2, slow=3, smooth=2)
        assert out.iloc[:3].isna().all()
        assert out.iloc[3:].tolist() == pytest.approx([0.25, 0.25])


class TestStochRsi:
    def test_a_mano(self):
        # rsi_period=1 => RSI = 100 si sube, 0 si baja.
        # close=[10,11,10,11,12,11] -> RSI=[-,100,0,100,100,0]
        # stoch_period=2: idx2 ventana(100,0)->0 ; idx3 (0,100)->100 ;
        #                 idx4 (100,100) rango 0 -> NaN ; idx5 (100,0)->0
        # k_smooth=1 => K=raw ; d_smooth=2 => D[3]=(0+100)/2=50, D[4]=NaN
        c = _s([10, 11, 10, 11, 12, 11])
        res = stoch_rsi(c, rsi_period=1, stoch_period=2, k_smooth=1, d_smooth=2)
        assert isinstance(res, StochRsiResult)
        assert res.k.iloc[2] == pytest.approx(0.0)
        assert res.k.iloc[3] == pytest.approx(100.0)
        assert math.isnan(res.k.iloc[4])
        assert res.k.iloc[5] == pytest.approx(0.0)
        assert res.d.iloc[3] == pytest.approx(50.0)
        assert math.isnan(res.d.iloc[4])

    def test_contra_implementacion_pandas_independiente(self):
        from trend.rsi import rsi

        rng = np.random.default_rng(3)
        c = pd.Series(100 + np.cumsum(rng.standard_normal(200)))
        r = rsi(c, 14)
        lo = r.rolling(14).min()
        hi = r.rolling(14).max()
        k = ((r - lo) / (hi - lo) * 100).rolling(3).mean()
        d = k.rolling(3).mean()
        res = stoch_rsi(c)
        np.testing.assert_allclose(res.k.to_numpy(), k.to_numpy(), equal_nan=True, atol=1e-9)
        np.testing.assert_allclose(res.d.to_numpy(), d.to_numpy(), equal_nan=True, atol=1e-9)
        assert res.k.dropna().between(0, 100).all()

    def test_serie_siempre_alcista_da_nan(self):
        c = _s(list(range(1, 60)))
        assert stoch_rsi(c).k.isna().all()  # RSI=100 constante -> rango 0


class TestTsi:
    def test_a_mano(self):
        # close=[10,12,11,14,13] -> dC=[-,2,-1,3,-1]; long=2, short=2 (alpha=2/3)
        # EMA1(dC): idx2 seed=0.5 ; idx3=2/3*3+1/3*0.5=13/6 ; idx4=2/3*(-1)+1/3*13/6=1/18
        # EMA2: idx3 seed=(0.5+13/6)/2=4/3 ; idx4=2/3*(1/18)+1/3*4/3=13/27
        # |dC|=[-,2,1,3,1]: EMA1: 1.5, 2.5, 1.5 ; EMA2: idx3=2, idx4=2/3*1.5+1/3*2=5/3
        # TSI[3]=100*(4/3)/2=66.666... ; TSI[4]=100*(13/27)/(5/3)=28.888...
        res = tsi(_s([10, 12, 11, 14, 13]), long=2, short=2, signal=2)
        assert isinstance(res, TsiResult)
        assert res.tsi.iloc[:3].isna().all()
        assert res.tsi.iloc[3] == pytest.approx(200.0 / 3.0)
        assert res.tsi.iloc[4] == pytest.approx(100.0 * 13.0 / 45.0)
        # signal(2) con semilla SMA: idx4 = media(TSI3, TSI4)
        assert res.signal.iloc[4] == pytest.approx((200.0 / 3.0 + 1300.0 / 45.0) / 2.0)
        assert res.signal.iloc[:4].isna().all()

    def test_plano_da_nan_y_rango(self):
        assert tsi(_s([5.0] * 20), 3, 2, 2).tsi.isna().all()
        c = _s(list(range(1, 40)))
        assert tsi(c, 5, 3, 3).tsi.dropna().iloc[-1] == pytest.approx(100.0)

class TestPpo:
    def test_coincide_con_ema_del_repo(self):
        # El EMA privado debe coincidir con trend.ema (semilla SMA)
        rng = np.random.default_rng(5)
        c = pd.Series(50 + np.cumsum(rng.standard_normal(120)))
        res = ppo(c, 12, 26, 9)
        manual = 100 * (ema(c, 12) - ema(c, 26)) / ema(c, 26)
        np.testing.assert_allclose(res.ppo.to_numpy(), manual.to_numpy(), equal_nan=True)

    def test_a_mano(self):
        # close=[10,11,13,12]; fast=2 (alpha 2/3), slow=3 (alpha 1/2), signal=2
        # EMA2: idx1=10.5, idx2=2/3*13+1/3*10.5=73/6, idx3=2/3*12+1/3*73/6=217/18
        # EMA3: idx2=34/3, idx3=0.5*12+0.5*34/3=35/3
        # PPO2=100*(73/6-34/3)/(34/3)=100*(5/6)/(34/3)=7.35294 ; PPO3=100*(217/18-35/3)/(35/3)=3.3333
        # signal(2) idx3 = media = 5.34314 ; hist = 3.3333-5.34314
        res = ppo(_s([10, 11, 13, 12]), fast=2, slow=3, signal=2)
        assert isinstance(res, PpoResult)
        p2 = 100.0 * (5.0 / 6.0) / (34.0 / 3.0)
        p3 = 100.0 * (7.0 / 18.0) / (35.0 / 3.0)
        assert res.ppo.iloc[:2].isna().all()
        assert res.ppo.iloc[2] == pytest.approx(p2)
        assert res.ppo.iloc[3] == pytest.approx(p3)
        assert res.signal.iloc[3] == pytest.approx((p2 + p3) / 2)
        assert res.histogram.iloc[3] == pytest.approx(p3 - (p2 + p3) / 2)
        assert res.signal.iloc[:3].isna().all()

    def test_ema_lenta_cero_da_nan(self):
        res = ppo(_s([0, 0, 0, 0, 0]), fast=2, slow=3, signal=2)
        assert res.ppo.isna().all()


class TestTrix:
    def test_periodo_1_es_roc_porcentual(self):
        # EMA de periodo 1 = identidad -> TRIX = 100*(c_t/c_{t-1}-1)
        res = trix(_s([10, 11, 9.9]), period=1, signal=1)
        assert isinstance(res, TrixResult)
        assert math.isnan(res.trix.iloc[0])
        assert res.trix.iloc[1:].tolist() == pytest.approx([10.0, -10.0])

    def test_a_mano_periodo_2(self):
        # close=[10,12,11,14,12], alpha=2/3
        # E1: idx1=11, idx2=11, idx3=13, idx4=37/3
        # E2: idx2=11, idx3=37/3, idx4=37/3
        # E3: idx3 semilla=(11+37/3)/2=35/3 ; idx4=2/3*37/3+1/3*35/3=109/9
        # TRIX[4]=100*((109/9)/(35/3)-1)=100*(109/105-1)=3.80952
        res = trix(_s([10, 12, 11, 14, 12]), period=2, signal=1)
        assert res.trix.iloc[:4].isna().all()
        assert res.trix.iloc[4] == pytest.approx(100.0 * 4.0 / 105.0)


class TestFisher:
    def test_a_mano(self):
        # H=L=MP=[10,12,10], period=2
        # idx1: HH=12 LL=10 x=1 -> v=0.66*(0.5)=0.33 ; F=0.5*ln(1.33/0.67)
        # idx2: HH=12 LL=10 x=0 -> v=0.66*(-0.5)+0.67*0.33=-0.1089 ;
        #       F=0.5*ln(0.8911/1.1089)+0.5*F1
        p = _s([10, 12, 10])
        res = fisher_transform(p, p, period=2)
        f1 = 0.5 * math.log(1.33 / 0.67)
        v2 = -0.33 + 0.67 * 0.33
        f2 = 0.5 * math.log((1 + v2) / (1 - v2)) + 0.5 * f1
        assert math.isnan(res.fisher.iloc[0])
        assert res.fisher.iloc[1] == pytest.approx(f1)
        assert res.fisher.iloc[2] == pytest.approx(f2)
        assert math.isnan(res.trigger.iloc[1])
        assert res.trigger.iloc[2] == pytest.approx(f1)

    def test_rango_cero_es_neutro(self):
        p = _s([5.0] * 10)
        res = fisher_transform(p, p, period=3)
        assert res.fisher.dropna().tolist() == pytest.approx([0.0] * 8)

    def test_acotado_con_tendencia_fuerte(self):
        p = _s(list(range(1, 80)))
        res = fisher_transform(p, p, period=9)
        assert np.isfinite(res.fisher.dropna()).all()
        assert res.fisher.dropna().iloc[-1] > 1.0
