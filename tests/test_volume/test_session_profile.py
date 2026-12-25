"""Perfil de sesión en desarrollo (causal) y niveles de la sesión anterior."""
import time

import numpy as np
import pandas as pd
import pytest

from volume import prev_session_profile, session_volume_profile, volume_profile

NAN = float("nan")
IDX = pd.date_range("2026-01-01 00:00", periods=8, freq="1min", tz="UTC")
# b0: antes de la primera ancla. Sesión 1 = b1..b4, sesión 2 = b5..b7.
CLOSE = pd.Series([50.0, 100.0, 101.0, 101.0, 102.0, 200.0, 201.0, 200.0], index=IDX)
VOL = pd.Series([9.0, 10.0, 5.0, 10.0, 1.0, 1.0, 3.0, 0.0], index=IDX)
ANCHOR = pd.Series([False, True, False, False, False, True, False, False], index=IDX)


def _svp(**kw: object) -> pd.DataFrame:
    return session_volume_profile(CLOSE, CLOSE, CLOSE, VOL, ANCHOR, **kw)  # type: ignore[arg-type]


def _random_sessions(seed: int, n: int = 240, every: int = 60) -> tuple[pd.Series, ...]:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2026-02-01", periods=n, freq="5min", tz="UTC")
    c = pd.Series(100 + np.cumsum(rng.normal(0, 0.2, n)), index=idx)
    h = c + rng.uniform(0, 0.3, n)
    lo = c - rng.uniform(0, 0.3, n)
    v = pd.Series(rng.uniform(0, 20, n), index=idx)
    v.iloc[rng.integers(0, n, 15)] = 0.0
    h.iloc[5:8] = lo.iloc[5:8] = c.iloc[5:8]  # velas planas (metales)
    anchor = pd.Series(np.arange(n) % every == 0, index=idx)
    return h, lo, c, v, anchor


def _rows(df: pd.DataFrame) -> list[float]:
    """Filas (poc, vah, val) aplanadas para comparar con pytest.approx."""
    return df[["poc", "vah", "val"]].to_numpy().ravel().tolist()


def _flat(rows: list[list[float]]) -> list[float]:
    return [x for row in rows for x in row]


class TestSessionVolumeProfileAMano:
    def test_valores_a_mano(self):
        # filas de 1 centradas en enteros, todo el volumen en el cierre:
        # b1 {100:10} → 100/100/100
        # b2 {100:10, 101:5}: meta 10.5; 10 → +101 = 15 → VA [100, 101], POC 100
        # b3 {100:10, 101:15}: POC 101; meta 17.5 → arriba agotado → +100 → [100, 101]
        # b4 {.., 102:1}: meta 18.2; 1 < 10 → +100 = 25 → [100, 101]
        # b5 {200:1} ; b6 {200:1, 201:3}: meta 2.8 ≤ 3 → solo el POC 201 ; b7 sin volumen
        res = _svp(tick_size=1.0, method="close")
        assert list(res.columns) == ["poc", "vah", "val"]
        assert res.index.equals(IDX)
        expected = [
            [NAN, NAN, NAN],
            [100.0, 100.0, 100.0],
            [100.0, 101.0, 100.0],
            [101.0, 101.0, 100.0],
            [101.0, 101.0, 100.0],
            [200.0, 200.0, 200.0],
            [201.0, 201.0, 201.0],
            [201.0, 201.0, 201.0],
        ]
        assert _rows(res) == pytest.approx(_flat(expected), nan_ok=True)

    def test_bin_pct_relativo_al_primer_cierre(self):
        # bin_pct 1 %: sesión 1 (ref 100) → filas de 1; sesión 2 (ref 200) →
        # filas de 2 centradas en múltiplos de 2: 201 cae en la fila 202
        res = _svp(bin_pct=0.01, method="close")
        assert _rows(res)[3:15] == pytest.approx(_rows(_svp(tick_size=1.0, method="close"))[3:15])
        assert _rows(res)[18:21] == pytest.approx([202.0, 202.0, 202.0])

    def test_prev_session_a_mano(self):
        # sesión 2 hereda los niveles finales de la sesión 1: POC 101, VA [100, 101]
        res = prev_session_profile(CLOSE, CLOSE, CLOSE, VOL, ANCHOR, tick_size=1.0, method="close")
        expected = [[NAN, NAN, NAN]] * 5 + [[101.0, 101.0, 100.0]] * 3
        assert _rows(res) == pytest.approx(_flat(expected), nan_ok=True)

    def test_prev_session_min_bars(self):
        # la sesión 1 tiene 4 barras: con min_bars=4 sigue siendo referencia, con 5 no
        kw = dict(tick_size=1.0, method="close")
        ok = prev_session_profile(CLOSE, CLOSE, CLOSE, VOL, ANCHOR, min_bars=4, **kw)
        assert _rows(ok) == pytest.approx(
            _rows(prev_session_profile(CLOSE, CLOSE, CLOSE, VOL, ANCHOR, **kw)), nan_ok=True)
        short = prev_session_profile(CLOSE, CLOSE, CLOSE, VOL, ANCHOR, min_bars=5, **kw)
        assert short.isna().all().all()
        with pytest.raises(ValueError):
            prev_session_profile(CLOSE, CLOSE, CLOSE, VOL, ANCHOR, min_bars=0, **kw)


class TestSessionVolumeProfileCausalidad:
    @pytest.mark.parametrize("method", ["uniform", "close"])
    def test_sin_lookahead(self, method):
        h, lo, c, v, anchor = _random_sessions(1)
        for fn in (session_volume_profile, prev_session_profile):
            full = fn(h, lo, c, v, anchor, method=method)
            for cut in (75, 130, 181):  # cortes a mitad de sesión
                part = fn(h[:cut], lo[:cut], c[:cut], v[:cut], anchor[:cut], method=method)
                assert _rows(full.iloc[:cut]) == pytest.approx(_rows(part), nan_ok=True)

    @pytest.mark.parametrize("seed", range(3))
    def test_en_desarrollo_igual_al_perfil_estatico_del_prefijo(self, seed):
        # el valor en t == volume_profile de las barras de la sesión ≤ t (mismo grid)
        h, lo, c, v, anchor = _random_sessions(seed, n=60, every=60)
        dev = session_volume_profile(h, lo, c, v, anchor, tick_size=0.05)
        for t in range(60):
            st = volume_profile(h[: t + 1], lo[: t + 1], c[: t + 1], v[: t + 1], tick_size=0.05)
            assert dev.iloc[t].tolist() == pytest.approx([st.poc, st.vah, st.val], nan_ok=True)

    def test_prev_igual_al_ultimo_valor_en_desarrollo(self):
        h, lo, c, v, anchor = _random_sessions(4)
        dev = session_volume_profile(h, lo, c, v, anchor)
        prev = prev_session_profile(h, lo, c, v, anchor)
        starts = np.flatnonzero(anchor.to_numpy())
        for s_prev, s in zip(starts[:-1], starts[1:]):
            assert prev.iloc[s].tolist() == pytest.approx(dev.iloc[s - 1].tolist())
            assert (prev.iloc[s : s + 60].nunique() <= 1).all()  # constante en la sesión
        assert prev.iloc[: starts[1]].isna().all().all()


class TestSessionVolumeProfileBordes:
    def test_sesion_sin_volumen_es_nan(self):
        res = session_volume_profile(CLOSE, CLOSE, CLOSE, VOL * 0.0, ANCHOR, tick_size=1.0)
        assert res.isna().all().all()

    def test_sin_anclas_todo_nan(self):
        none = pd.Series(False, index=IDX)
        assert _svp_anchor(none).isna().all().all()

    def test_propiedades_por_fila(self):
        h, lo, c, v, anchor = _random_sessions(7)
        res = session_volume_profile(h, lo, c, v, anchor).dropna()
        assert len(res) > 200
        assert (res["val"] <= res["poc"]).all() and (res["poc"] <= res["vah"]).all()

    def test_parametros_invalidos(self):
        with pytest.raises(ValueError):
            _svp(bin_pct=0.0)
        with pytest.raises(ValueError):
            _svp(tick_size=-1.0)
        with pytest.raises(ValueError):
            _svp(value_area=1.5)
        with pytest.raises(ValueError):
            _svp(method="tpo")
        with pytest.raises(ValueError, match="max_bins"):
            _svp(tick_size=1e-4, max_bins=50)
        with pytest.raises(ValueError, match="anchor index"):
            session_volume_profile(CLOSE, CLOSE, CLOSE, VOL, pd.Series([True] * 8))

    def test_rendimiento_100k_barras(self):
        # 100k velas de 1m con sesiones diarias: histograma acumulado por sesión,
        # nada de recalcular desde cero (eso tardaría minutos)
        n = 100_000
        rng = np.random.default_rng(0)
        idx = pd.date_range("2026-01-01", periods=n, freq="1min", tz="UTC")
        c = pd.Series(100 + np.cumsum(rng.normal(0, 0.05, n)), index=idx)
        h, lo = c + 0.05, c - 0.05
        v = pd.Series(rng.uniform(0, 10, n), index=idx)
        anchor = pd.Series((idx.hour == 0) & (idx.minute == 0), index=idx)
        t0 = time.perf_counter()
        res = session_volume_profile(h, lo, c, v, anchor)
        prev = prev_session_profile(h, lo, c, v, anchor)
        assert time.perf_counter() - t0 < 15.0
        assert res.notna().all().all()
        assert prev.iloc[1440:].notna().all().all()


def _svp_anchor(anchor: pd.Series) -> pd.DataFrame:
    return session_volume_profile(CLOSE, CLOSE, CLOSE, VOL, anchor, tick_size=1.0)
