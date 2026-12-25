"""Patrones de vela — casos a mano, causalidad, robustez y convención de salida."""

import warnings
from collections.abc import Callable

import numpy as np
import pandas as pd
import pytest

from candles import (
    consecutive_candles,
    doji,
    engulfing,
    evening_star,
    hammer,
    inside_bar,
    marubozu,
    momentum_candle,
    morning_star,
    outside_bar,
    pin_bar,
    shooting_star,
    three_crows,
    three_soldiers,
    tweezer,
)


def _s(values: list[float]) -> pd.Series:
    return pd.Series(values, dtype=float)


def _ohlc(rows: list[tuple[float, float, float, float]]) -> tuple[pd.Series, ...]:
    o, h, lo, c = (_s([r[i] for r in rows]) for i in range(4))
    return o, h, lo, c


class TestEngulfing:
    def test_valores_a_mano(self):
        # 0: bajista O=10 C=9 (cuerpo 1)
        # 1: alcista O=8.5 C=10.5 → O<=9, C>=10, cuerpo 2>1 ⇒ +1
        # 2: alcista tras alcista ⇒ 0
        # 3: bajista O=12.5 C=10 tras alcista O=11 C=12 → O>=12, C<=11, cuerpo 2.5>1 ⇒ -1
        o = _s([10, 8.5, 11, 12.5])
        c = _s([9, 10.5, 12, 10])
        out = engulfing(o, c)
        assert out.dtype == "int8"
        assert out.tolist() == [0, 1, 0, -1]

    def test_cuerpo_igual_no_envuelve(self):
        assert engulfing(_s([10, 9]), _s([9, 10])).tolist() == [0, 0]

    def test_doji_previo_no_cuenta(self):
        assert engulfing(_s([10, 9]), _s([10, 11])).tolist() == [0, 0]


class TestPinBarHammerStar:
    def test_pin_bar_a_mano(self):
        # (O,H,L,C):
        # 0: (10,10.5,8,10.2): cuerpo .2, mecha inf 2 ≥ 2·.2 y sup .3 ≤ .5·2 ⇒ +1
        # 1: (10,12,9.5,9.8): cuerpo .2, mecha sup 2, inf .3 ⇒ -1
        # 2: (10,11,9.5,10.8): cuerpo .8, mechas .2/.5 ⇒ 0
        # 3: dragonfly (10,10,8,10): cuerpo 0, inf 2 ⇒ +1
        # 4: plana ⇒ 0
        o, h, lo, c = _ohlc(
            [
                (10, 10.5, 8, 10.2),
                (10, 12, 9.5, 9.8),
                (10, 11, 9.5, 10.8),
                (10, 10, 8, 10),
                (5, 5, 5, 5),
            ]
        )
        out = pin_bar(o, h, lo, c)
        assert out.dtype == "int8"
        assert out.tolist() == [1, -1, 0, 1, 0]

    def test_parametros_de_ratio(self):
        o, h, lo, c = _ohlc([(10, 10.5, 8, 10.2)])
        assert pin_bar(o, h, lo, c, wick_ratio=20.0).tolist() == [0]
        assert pin_bar(o, h, lo, c, max_opposite=0.05).tolist() == [0]

    def test_hammer_y_shooting_star_a_mano(self):
        # martillo: O=10 H=10.1 L=8 C=10.05 → cuerpo .05, inf 2 ≥ 2·.05, sup .05 ≤ .1·2.1
        o, h, lo, c = _ohlc([(10, 10.1, 8, 10.05), (10, 10.8, 8, 10.2)])
        # 2.ª: sup .6 > .1·2.8 ⇒ no es martillo (aunque sí pin bar)
        assert hammer(o, h, lo, c).tolist() == [True, False]
        assert pin_bar(o, h, lo, c).tolist() == [1, 1]
        # estrella fugaz: O=10 H=12 L=9.9 C=9.95 → cuerpo .05, sup 2, inf .05 ≤ .1·2.1
        o, h, lo, c = _ohlc([(10, 12, 9.9, 9.95), (10, 12, 9.0, 9.8)])
        assert shooting_star(o, h, lo, c).tolist() == [True, False]
        assert hammer(o, h, lo, c).dtype == bool

    def test_ratio_invalido(self):
        o, h, lo, c = _ohlc([(10, 11, 9, 10)])
        with pytest.raises(ValueError):
            pin_bar(o, h, lo, c, wick_ratio=-1.0)
        with pytest.raises(ValueError):
            hammer(o, h, lo, c, max_upper_ratio=1.5)
        with pytest.raises(ValueError):
            shooting_star(o, h, lo, c, wick_ratio=float("nan"))


class TestDojiMarubozu:
    def test_doji_a_mano(self):
        # 0: O=10 C=10.05 H=11 L=9: cuerpo .05 ≤ .1·2 ⇒ True ; 1: cuerpo .5 > .2 ⇒ False ; 2: plana ⇒ False
        o, h, lo, c = _ohlc([(10, 11, 9, 10.05), (10, 11, 9, 10.5), (7, 7, 7, 7)])
        assert doji(o, h, lo, c).tolist() == [True, False, False]
        assert doji(o, h, lo, c, max_body_ratio=0.3).tolist() == [True, True, False]

    def test_marubozu_a_mano(self):
        # 0: (10,12,10,12) alcista pleno ⇒ +1 ; 1: (12,12,10,10) bajista ⇒ -1 ;
        # 2: (10,12,9.5,11) cuerpo 1/2.5 ⇒ 0 ; 3: plana ⇒ 0
        o, h, lo, c = _ohlc([(10, 12, 10, 12), (12, 12, 10, 10), (10, 12, 9.5, 11), (3, 3, 3, 3)])
        out = marubozu(o, h, lo, c)
        assert out.dtype == "int8"
        assert out.tolist() == [1, -1, 0, 0]


class TestInsideOutside:
    def test_inside_bar(self):
        # H=[10,9,9.5,9.5] L=[5,6,6,6.5]
        # t1: 9<10 y 6>5 ⇒ True ; t2: 9.5<9 no ; t3 estricto: 9.5<9.5 no, no estricto sí
        h, lo = _s([10, 9, 9.5, 9.5]), _s([5, 6, 6, 6.5])
        assert inside_bar(h, lo).tolist() == [False, True, False, False]
        assert inside_bar(h, lo, strict=False).tolist() == [False, True, False, True]

    def test_outside_bar(self):
        h, lo = _s([10, 11, 10.5]), _s([5, 4, 4.5])
        assert outside_bar(h, lo).tolist() == [False, True, False]
        # no estricto: H igual y L menor también envuelve
        assert outside_bar(_s([10, 10]), _s([5, 4]), strict=False).tolist() == [False, True]


class TestEstrellasYTresVelas:
    def test_morning_star(self):
        # 0: bajista (20→15) rango 6, cuerpo 5 (.83 ≥ .6)
        # 1: cuerpo .2 ≤ .3·5
        # 2: alcista que cierra en 19 > (20+15)/2 = 17.5 ⇒ True en la barra 2
        o, h, lo, c = _ohlc([(20, 20.5, 14.5, 15), (14.8, 15.2, 14.2, 15.0), (15.1, 19.5, 15, 19)])
        assert morning_star(o, h, lo, c).tolist() == [False, False, True]
        # si cierra en 16 (< 17.5) no es estrella de la mañana
        o2, h2, l2, c2 = _ohlc(
            [(20, 20.5, 14.5, 15), (14.8, 15.2, 14.2, 15.0), (15.1, 16.2, 15, 16)]
        )
        assert morning_star(o2, h2, l2, c2).tolist() == [False, False, False]
        assert evening_star(o, h, lo, c).tolist() == [False, False, False]

    def test_evening_star(self):
        # espejo: 0 alcista 10→15 (rango 6), 1 cuerpo .2, 2 bajista que cierra en 11 < 12.5
        o, h, lo, c = _ohlc([(10, 15.5, 9.5, 15), (15.2, 15.6, 14.8, 15.0), (14.9, 15, 10.5, 11)])
        assert evening_star(o, h, lo, c).tolist() == [False, False, True]
        assert morning_star(o, h, lo, c).tolist() == [False, False, False]

    def test_three_soldiers(self):
        # cada vela: cuerpo 1.5 / rango 1.7 ≈ .88 ; cierres 11.5 < 12.5 < 13.8 ;
        # aperturas dentro del cuerpo previo: 11∈[10,11.5], 12.2∈[11,12.5]
        o, h, lo, c = _ohlc(
            [(10, 11.6, 9.9, 11.5), (11, 12.6, 10.9, 12.5), (12.2, 13.9, 12.1, 13.8)]
        )
        assert three_soldiers(o, h, lo, c).tolist() == [False, False, True]
        assert three_crows(o, h, lo, c).tolist() == [False, False, False]

    def test_three_crows(self):
        # espejo bajista: cierres 18.5 > 17.5 > 16.2 ; aperturas 19∈[18.5,20], 17.8∈[17.5,19]
        o, h, lo, c = _ohlc(
            [(20, 20.1, 18.4, 18.5), (19, 19.1, 17.4, 17.5), (17.8, 17.9, 16.1, 16.2)]
        )
        assert three_crows(o, h, lo, c).tolist() == [False, False, True]
        assert three_soldiers(o, h, lo, c).tolist() == [False, False, False]

    def test_three_soldiers_cuerpo_pequeno_falla(self):
        o, h, lo, c = _ohlc(
            [(10, 11.6, 9.9, 11.5), (11, 12.6, 10.9, 12.5), (12.2, 15.9, 12.1, 12.6)]
        )
        assert three_soldiers(o, h, lo, c).tolist() == [False, False, False]


class TestTweezer:
    def test_suelo(self):
        # 0 bajista (10→8.2, rango 2.2) ; 1 alcista (8.3→9.9, rango 1.95)
        # mínimos 8 vs 8.05: dif .05 ≤ .05·2.2 = .11 ⇒ +1
        o, h, lo, c = _ohlc([(10, 10.2, 8, 8.2), (8.3, 10.0, 8.05, 9.9)])
        out = tweezer(o, h, lo, c)
        assert out.dtype == "int8"
        assert out.tolist() == [0, 1]

    def test_techo(self):
        # 0 alcista (8→9.8) máx 10 ; 1 bajista (9.7→8.1) máx 10.04 ⇒ dif .04 ≤ .05·2.1 ⇒ -1
        o, h, lo, c = _ohlc([(8, 10, 7.9, 9.8), (9.7, 10.04, 8, 8.1)])
        assert tweezer(o, h, lo, c).tolist() == [0, -1]

    def test_tolerancia_estricta_lo_descarta(self):
        o, h, lo, c = _ohlc([(10, 10.2, 8, 8.2), (8.3, 10.0, 8.05, 9.9)])
        assert tweezer(o, h, lo, c, tolerance=0.001).tolist() == [0, 0]


class TestMomentumCandle:
    def test_a_mano(self):
        # ATR=2, mult 1.5 ⇒ umbral de rango 3
        # 0: (10,14,10,14) rango 4>3, cierra en el tercio superior ⇒ +1
        # 1: (14,14.1,10,10.1) rango 4.1, cierra en el tercio inferior ⇒ -1
        # 2: rango 2.5 ⇒ 0 ; 3: rango 4 pero cierra a mitad ⇒ 0 ; 4: ATR NaN ⇒ 0
        o, h, lo, c = _ohlc(
            [
                (10, 14, 10, 14),
                (14, 14.1, 10, 10.1),
                (10, 12.5, 10, 12.4),
                (10, 14, 10, 12),
                (10, 14, 10, 14),
            ]
        )
        atr = _s([2, 2, 2, 2, np.nan])
        out = momentum_candle(o, h, lo, c, atr)
        assert out.dtype == "int8"
        assert out.tolist() == [1, -1, 0, 0, 0]
        assert momentum_candle(o, h, lo, c, atr, mult=3.0).tolist() == [0, 0, 0, 0, 0]

    def test_mult_invalido(self):
        o, h, lo, c = _ohlc([(10, 14, 10, 14)])
        with pytest.raises(ValueError):
            momentum_candle(o, h, lo, c, _s([2.0]), mult=0.0)


class TestConsecutiveCandles:
    def test_rachas_con_signo(self):
        # color: + + - - (doji) - +  ⇒ [1, 2, -1, -2, 0, -1, 1]
        o = _s([1, 1, 1, 1, 1, 1, 1])
        c = _s([2, 3, 0.5, 0.4, 1, 0.9, 1.5])
        out = consecutive_candles(o, c)
        assert out.dtype == "int64"
        assert out.tolist() == [1, 2, -1, -2, 0, -1, 1]

    def test_nan_rompe_la_racha_y_vacio(self):
        o = _s([1, 1, 1, 1])
        c = _s([2, np.nan, 3, 4])
        assert consecutive_candles(o, c).tolist() == [1, 0, 1, 2]
        assert len(consecutive_candles(_s([]), _s([]))) == 0


# --------------------------------------------------------------------------
# Propiedades transversales: causalidad, robustez a rango 0, índice y dtype
# --------------------------------------------------------------------------
def _random_ohlc(n: int = 240, seed: int = 7) -> tuple[pd.Series, ...]:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-01-01", periods=n, freq="1min", tz="UTC")
    c = 100 + np.cumsum(rng.normal(scale=0.5, size=n))
    o = np.r_[c[0], c[:-1]] + rng.normal(scale=0.05, size=n)
    h = np.maximum(o, c) + np.abs(rng.normal(scale=0.3, size=n))
    lo = np.minimum(o, c) - np.abs(rng.normal(scale=0.3, size=n))
    atr = pd.Series(np.full(n, 0.6), index=idx)
    return (
        pd.Series(o, index=idx),
        pd.Series(h, index=idx),
        pd.Series(lo, index=idx),
        pd.Series(c, index=idx),
        atr,
    )


Pattern = Callable[..., pd.Series]
_OHLC_PATTERNS: dict[str, Pattern] = {
    "pin_bar": pin_bar,
    "hammer": hammer,
    "shooting_star": shooting_star,
    "doji": doji,
    "marubozu": marubozu,
    "morning_star": morning_star,
    "evening_star": evening_star,
    "three_soldiers": three_soldiers,
    "three_crows": three_crows,
    "tweezer": tweezer,
}


def _all_calls(o: pd.Series, h: pd.Series, lo: pd.Series, c: pd.Series, atr: pd.Series):
    calls = {name: (lambda f=f: f(o, h, lo, c)) for name, f in _OHLC_PATTERNS.items()}
    calls["engulfing"] = lambda: engulfing(o, c)
    calls["inside_bar"] = lambda: inside_bar(h, lo)
    calls["outside_bar"] = lambda: outside_bar(h, lo)
    calls["consecutive"] = lambda: consecutive_candles(o, c)
    calls["momentum"] = lambda: momentum_candle(o, h, lo, c, atr)
    return calls


class TestPropiedades:
    def test_sin_lookahead_todos_los_patrones(self):
        o, h, lo, c, atr = _random_ohlc()
        full = _all_calls(o, h, lo, c, atr)
        cut = 150
        part = _all_calls(o[:cut], h[:cut], lo[:cut], c[:cut], atr[:cut])
        for name in full:
            pd.testing.assert_series_equal(full[name]().iloc[:cut], part[name](), obj=name)

    def test_patrones_se_activan_en_datos_aleatorios(self):
        # cordura: con 2000 barras aleatorias los patrones frecuentes disparan alguna vez
        o, h, lo, c, atr = _random_ohlc(n=2000, seed=3)
        assert engulfing(o, c).ne(0).any()
        assert pin_bar(o, h, lo, c).ne(0).any()
        assert inside_bar(h, lo).any()

    def test_rango_cero_no_lanza_ni_avisa(self):
        flat = pd.Series([100.0] * 6)
        atr = pd.Series([0.0] * 6)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            results = _all_calls(flat, flat, flat, flat, atr)
            for name, call in results.items():
                out = call()
                assert len(out) == 6, name
                assert not np.asarray(out).astype(bool).any(), (
                    name
                )  # una vela plana nunca es patrón

    def test_series_vacias_y_cortas(self):
        empty = pd.Series([], dtype=float)
        for call in _all_calls(empty, empty, empty, empty, empty).values():
            assert len(call()) == 0
        one = pd.Series([1.0])
        for call in _all_calls(one, one, one, one, one).values():
            assert len(call()) == 1

    def test_dtypes_de_la_convencion(self):
        o, h, lo, c, atr = _random_ohlc(60)
        for name in ("pin_bar", "marubozu", "tweezer"):
            assert _OHLC_PATTERNS[name](o, h, lo, c).dtype == "int8", name
        assert engulfing(o, c).dtype == "int8"
        assert momentum_candle(o, h, lo, c, atr).dtype == "int8"
        for name in (
            "hammer",
            "shooting_star",
            "doji",
            "morning_star",
            "evening_star",
            "three_soldiers",
            "three_crows",
        ):
            assert _OHLC_PATTERNS[name](o, h, lo, c).dtype == bool, name
        assert inside_bar(h, lo).dtype == bool
        assert outside_bar(h, lo).dtype == bool

    def test_conserva_el_indice(self):
        o, h, lo, c, atr = _random_ohlc(30)
        assert engulfing(o, c).index.equals(o.index)
        assert three_soldiers(o, h, lo, c).index.equals(o.index)
        assert consecutive_candles(o, c).index.equals(o.index)

    def test_indices_desalineados_revientan(self):
        o, h, lo, c, _ = _random_ohlc(5)
        with pytest.raises(ValueError, match="index"):
            engulfing(o, c.reset_index(drop=True))
