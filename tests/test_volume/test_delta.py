"""Delta, delta ratio, CVD y barras de divergencia — valores a mano."""
import numpy as np
import pandas as pd
import pytest

from volume import cvd, delta_divergence_bars, delta_ratio, volume_delta

NAN = float("nan")
# delta = 2·tb − v → [2·7−10, 2·5−20, 0, NaN, 2·8−10] = [4, −10, 0, NaN, 6]
V = pd.Series([10.0, 20.0, 0.0, 5.0, 10.0])
TB = pd.Series([7.0, 5.0, 0.0, NAN, 8.0])


def _eq(a: pd.Series, b: list[float]) -> None:
    assert a.tolist() == pytest.approx(b, nan_ok=True)


class TestVolumeDelta:
    def test_valores_a_mano(self):
        _eq(volume_delta(V, TB), [4.0, -10.0, 0.0, NAN, 6.0])

    def test_indices_desalineados_revientan(self):
        with pytest.raises(ValueError, match="index"):
            volume_delta(V, pd.Series(TB.to_numpy(), index=range(10, 15)))

    def test_tipo_invalido(self):
        with pytest.raises(TypeError):
            volume_delta([1.0], TB)  # type: ignore[arg-type]


class TestDeltaRatio:
    def test_valores_a_mano(self):
        # 4/10, −10/20, volumen 0 → NaN, tb NaN → NaN, 6/10
        _eq(delta_ratio(V, TB), [0.4, -0.5, NAN, NAN, 0.6])

    def test_acotado_a_menos_uno_uno(self):
        # tb > volumen (dato incoherente) → ratio recortado a 1
        r = delta_ratio(pd.Series([10.0]), pd.Series([12.0]))
        assert r.iloc[0] == pytest.approx(1.0)


class TestCvd:
    def test_sin_ancla_carry(self):
        # acumulado [4, −6, −6, (NaN), −6+6=0]: el NaN no aporta y se reanuda
        _eq(cvd(V, TB), [4.0, -6.0, -6.0, NAN, 0.0])

    def test_reset_tras_hueco(self):
        # la primera barra válida tras el NaN arranca desde 0 → 6
        _eq(cvd(V, TB, on_gap="reset"), [4.0, -6.0, -6.0, NAN, 6.0])

    def test_reinicio_en_ancla(self):
        # sesión 2 empieza en la barra 2: [0, NaN, 0+6]
        anchor = pd.Series([True, False, True, False, False])
        _eq(cvd(V, TB, anchor), [4.0, -6.0, 0.0, NAN, 6.0])

    def test_sin_lookahead(self):
        rng = np.random.default_rng(3)
        v = pd.Series(rng.uniform(0, 10, 50))
        tb = v * rng.uniform(0, 1, 50)
        tb.iloc[[5, 6, 20]] = np.nan
        anchor = pd.Series(np.arange(50) % 10 == 0)
        for gap in ("carry", "reset"):
            full = cvd(v, tb, anchor, on_gap=gap)
            cut = cvd(v[:33], tb[:33], anchor[:33], on_gap=gap)
            assert full.iloc[:33].tolist() == pytest.approx(cut.tolist(), nan_ok=True)

    def test_on_gap_invalido(self):
        with pytest.raises(ValueError, match="on_gap"):
            cvd(V, TB, on_gap="zero")  # type: ignore[arg-type]

    def test_ancla_desalineada(self):
        with pytest.raises(ValueError, match="anchor index"):
            cvd(V, TB, pd.Series([True] * 5, index=range(1, 6)))

    def test_serie_vacia(self):
        assert cvd(pd.Series([], dtype=float), pd.Series([], dtype=float)).empty


class TestDeltaDivergenceBars:
    CLOSE = pd.Series([10.0, 11.0, 10.5, 10.5, 12.0])
    DELTA = pd.Series([5.0, -3.0, 2.0, -1.0, 4.0])

    def test_contra_cierre_previo(self):
        # b1 sube con delta<0 → T; b2 baja con delta>0 → T; b3 plana → F;
        # b4 sube con delta>0 → F; b0 sin cierre previo → F
        res = delta_divergence_bars(self.CLOSE, self.DELTA)
        assert res.dtype == bool
        assert res.tolist() == [False, True, True, False, False]

    def test_contra_apertura(self):
        # color de vela: b0 9→10 alcista con delta 5 → F; b1 12→11 bajista con
        # delta −3 → F; b2 10→10.5 alcista con delta 2 → F; b3 11→10.5 bajista
        # con delta −1 → F; b4 13→12 bajista con delta 4 → T
        open_ = pd.Series([9.0, 12.0, 10.0, 11.0, 13.0])
        res = delta_divergence_bars(self.CLOSE, self.DELTA, open_=open_)
        assert res.tolist() == [False, False, False, False, True]

    def test_delta_nan_es_false(self):
        delta = pd.Series([NAN, NAN, NAN, NAN, NAN])
        assert not delta_divergence_bars(self.CLOSE, delta).any()

    def test_sin_lookahead(self):
        full = delta_divergence_bars(self.CLOSE, self.DELTA)
        cut = delta_divergence_bars(self.CLOSE[:3], self.DELTA[:3])
        assert full.iloc[:3].tolist() == cut.tolist()
