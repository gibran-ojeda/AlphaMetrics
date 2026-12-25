"""Volume profile de un tramo, área de valor y nodos HVN/LVN — perfiles a mano."""
import numpy as np
import pandas as pd
import pytest

from volume import (
    VolumeProfileResult,
    high_volume_nodes,
    low_volume_nodes,
    volume_profile,
)
from volume.profile import bar_contributions, histogram, poc_value_area_rows


def _closes(prices: list[float], vols: list[float]) -> tuple[pd.Series, ...]:
    """Barras planas (H = L = C) para colocar volumen exacto en cada precio."""
    p = pd.Series(prices)
    return p, p, p, pd.Series(vols)


def _random_bars(seed: int, n: int = 300) -> tuple[pd.Series, ...]:
    rng = np.random.default_rng(seed)
    c = pd.Series(100 + np.cumsum(rng.normal(0, 0.3, n)))
    h = c + rng.uniform(0, 0.5, n)
    lo = c - rng.uniform(0, 0.5, n)
    v = pd.Series(rng.uniform(0, 50, n))
    v.iloc[rng.integers(0, n, 10)] = 0.0  # volumen 0 (metales)
    return h, lo, c, v


def _reference_va(hist: np.ndarray, value_area: float) -> tuple[int, int, int]:
    """Bucle de referencia: POC (desempate al centro del rango, luego abajo) y
    expansión de una fila comparando arriba/abajo (empate → arriba)."""
    nz = np.flatnonzero(hist > 0)
    first, last = nz[0], nz[-1]
    mid = (first + last) / 2
    cands = np.flatnonzero(hist == hist.max())
    poc = int(cands[np.argmin(np.abs(cands - mid))])
    lo = hi = poc
    cov = hist[poc]
    target = value_area * hist.sum()
    while cov < target * (1 - 1e-12):
        up = hist[hi + 1] if hi + 1 < len(hist) else None
        dn = hist[lo - 1] if lo - 1 >= 0 else None
        if dn is None or (up is not None and up >= dn):
            hi += 1
            cov += up
        else:
            lo -= 1
            cov += dn
    return poc, min(hi, last), max(lo, first)


class TestVolumeProfileAMano:
    def test_metodo_close_con_tick(self):
        # volumen por precio: 99:5 100:15 101:30 102:20 103:10 104:20 (total 100)
        # POC 101 (30). Meta 70: 30 → +102(20 > 15) = 50 → +100(15 > 10) = 65
        # → +103(10 > 5) = 75 ≥ 70. VA = [100, 103]; 104 queda fuera aunque
        # tenga 20 porque la expansión es contigua.
        h, lo, c, v = _closes(
            [99.0, 100.0, 101.0, 102.0, 103.0, 104.0], [5.0, 15.0, 30.0, 20.0, 10.0, 20.0]
        )
        res = volume_profile(h, lo, c, v, tick_size=1.0, method="close")
        assert isinstance(res, VolumeProfileResult)
        assert res.prices.tolist() == pytest.approx([99.0, 100.0, 101.0, 102.0, 103.0, 104.0])
        assert res.volumes.tolist() == pytest.approx([5.0, 15.0, 30.0, 20.0, 10.0, 20.0])
        assert (res.poc, res.val, res.vah) == pytest.approx((101.0, 100.0, 103.0))
        assert res.value_area_volume == pytest.approx(75.0)
        assert res.value_area_pct == pytest.approx(0.75)
        assert res.bin_edges[0] == pytest.approx(98.5)
        assert res.bin_edges[-1] == pytest.approx(104.5)

    def test_metodo_uniforme_reparte_entre_low_y_high(self):
        # barra [100, 102] V=20 sobre filas de 1 centradas en enteros:
        #   fila 100 ← solape 0.5/2 → 5 ; 101 ← 1/2 → 10 ; 102 ← 0.5/2 → 5
        # barra plana en 101 con V=6 → todo a la fila 101 → {100:5, 101:16, 102:5}
        # meta 0.7·26 = 18.2: 16 → empate 5 vs 5 → arriba (102) → 21. VA [101, 102]
        h = pd.Series([102.0, 101.0])
        lo = pd.Series([100.0, 101.0])
        c = pd.Series([101.0, 101.0])
        v = pd.Series([20.0, 6.0])
        res = volume_profile(h, lo, c, v, tick_size=1.0)
        assert res.volumes.tolist() == pytest.approx([5.0, 16.0, 5.0])
        assert (res.poc, res.val, res.vah) == pytest.approx((101.0, 101.0, 102.0))

    def test_bins_sobre_el_rango(self):
        # rango [0, 10] en 5 bins de 2: barra [0,10] V=10 → 2 por bin; barra
        # plana en 5 V=3 → bin [4,6]. hist = [2, 2, 5, 2, 2]; POC 5.
        # meta 9.1: 5 → +7(2, empate→arriba) = 7 → +9(2) = 9 → arriba agotado
        # → +3(2) = 11. VA = [3, 9]
        h = pd.Series([10.0, 5.0])
        lo = pd.Series([0.0, 5.0])
        c = pd.Series([5.0, 5.0])
        v = pd.Series([10.0, 3.0])
        res = volume_profile(h, lo, c, v, bins=5)
        assert res.prices.tolist() == pytest.approx([1.0, 3.0, 5.0, 7.0, 9.0])
        assert res.volumes.tolist() == pytest.approx([2.0, 2.0, 5.0, 2.0, 2.0])
        assert (res.poc, res.val, res.vah) == pytest.approx((5.0, 3.0, 9.0))
        assert res.value_area_volume == pytest.approx(11.0)

    def test_desempate_del_poc_al_centro_del_rango(self):
        # 10:5 11:5 12:1 13:1 → centro del rango = 11.5 → POC 11 (no 10)
        h, lo, c, v = _closes([10.0, 11.0, 12.0, 13.0], [5.0, 5.0, 1.0, 1.0])
        res = volume_profile(h, lo, c, v, tick_size=1.0, method="close")
        assert res.poc == pytest.approx(11.0)

    def test_split_comprador_vendedor(self):
        # barra plana en 100: V=10, tb=7 → buy 7 / sell 3; barra en 101 con tb
        # NaN → cuenta en volumes pero no en el split
        h, lo, c, v = _closes([100.0, 101.0], [10.0, 4.0])
        tb = pd.Series([7.0, np.nan])
        res = volume_profile(h, lo, c, v, tick_size=1.0, taker_buy_volume=tb)
        assert res.buy_volumes is not None and res.sell_volumes is not None
        assert res.buy_volumes.tolist() == pytest.approx([7.0, 0.0])
        assert res.sell_volumes.tolist() == pytest.approx([3.0, 0.0])
        frame = res.to_frame()
        assert list(frame.columns) == ["volume", "buy_volume", "sell_volume", "in_value_area"]

    def test_value_area_completa(self):
        h, lo, c, v = _closes([1.0, 2.0, 3.0], [1.0, 1.0, 1.0])
        res = volume_profile(h, lo, c, v, tick_size=1.0, value_area=1.0)
        assert (res.val, res.vah) == pytest.approx((1.0, 3.0))


class TestVolumeProfileBordes:
    def test_volumen_cero_da_niveles_nan(self):
        h, lo, c, v = _random_bars(1, 20)
        res = volume_profile(h, lo, c, v * 0.0)
        assert res.total_volume == 0.0
        assert np.isnan([res.poc, res.vah, res.val]).all()
        assert np.isnan(res.value_area_pct)

    def test_todo_plano_un_bin(self):
        p = pd.Series([50.0, 50.0])
        res = volume_profile(p, p, p, pd.Series([1.0, 2.0]))
        assert res.prices.tolist() == [50.0]
        assert res.poc == res.vah == res.val == 50.0

    def test_tramo_vacio_o_sin_precios(self):
        e = pd.Series([], dtype=float)
        res = volume_profile(e, e, e, e)
        assert len(res.prices) == 0 and np.isnan(res.poc)

    def test_nan_se_ignoran(self):
        h, lo, c, v = _closes([100.0, 101.0, 102.0], [1.0, 2.0, 3.0])
        h.iloc[1] = np.nan
        res = volume_profile(h, lo, c, v, tick_size=1.0)
        assert res.total_volume == pytest.approx(4.0)

    def test_parametros_invalidos(self):
        h, lo, c, v = _random_bars(2, 10)
        with pytest.raises(ValueError):
            volume_profile(h, lo, c, v, bins=0)
        with pytest.raises(ValueError):
            volume_profile(h, lo, c, v, value_area=0.0)
        with pytest.raises(ValueError):
            volume_profile(h, lo, c, v, method="tpo")  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            volume_profile(h, lo, c, v, tick_size=-1.0)
        with pytest.raises(ValueError, match="max_bins"):
            volume_profile(h, lo, c, v, tick_size=1e-6, max_bins=100)
        with pytest.raises(ValueError, match="index"):
            volume_profile(h, lo, c, pd.Series(v.to_numpy(), index=range(5, 15)))


class TestVolumeProfilePropiedades:
    @pytest.mark.parametrize("seed", range(8))
    @pytest.mark.parametrize("method", ["uniform", "close"])
    def test_conservacion_orden_y_cobertura(self, seed, method):
        h, lo, c, v = _random_bars(seed)
        tb = v * np.random.default_rng(seed).uniform(0, 1, len(v))
        for kwargs in ({"bins": 37}, {"tick_size": 0.25}):
            res = volume_profile(
                h, lo, c, v, method=method, taker_buy_volume=tb, **kwargs  # type: ignore[arg-type]
            )
            assert res.volumes.sum() == pytest.approx(v.sum())
            assert res.val <= res.poc <= res.vah
            assert res.value_area_pct >= 0.70 - 1e-9
            in_va = (res.prices >= res.val) & (res.prices <= res.vah)
            assert res.volumes[in_va].sum() == pytest.approx(res.value_area_volume)
            assert res.volumes[res.prices == res.poc][0] == pytest.approx(res.volumes.max())
            assert res.buy_volumes is not None and res.sell_volumes is not None
            assert (res.buy_volumes + res.sell_volumes).tolist() == pytest.approx(
                res.volumes.tolist()
            )
            assert (res.volumes >= -1e-9).all()

    @pytest.mark.parametrize("seed", range(30))
    def test_area_de_valor_igual_al_bucle_de_referencia(self, seed):
        rng = np.random.default_rng(seed)
        hist = rng.integers(0, 6, rng.integers(1, 25)).astype(float)
        hist[rng.integers(0, len(hist))] += 1.0  # al menos un bin con volumen
        va = float(rng.choice([0.5, 0.7, 0.9, 1.0]))
        poc, vah, val, _ = poc_value_area_rows(hist[None, :], va)
        assert (int(poc[0]), int(vah[0]), int(val[0])) == _reference_va(hist, va)

    def test_histograma_disperso_igual_a_la_matriz(self):
        h, lo, c, v = (s.to_numpy() for s in _random_bars(9))
        args = (90.0, 0.1, 400, "uniform")
        dense = bar_contributions(lo, h, c, v, *args).sum(axis=0)
        assert histogram(lo, h, c, v, *args).tolist() == pytest.approx(dense.tolist())


class TestNodos:
    # vol por precio 100..106: [1, 10, 2, 1, 2, 8, 1] → picos en 101 y 105,
    # valle en 103. Prominencias (sin suavizar, máx 10): 101 → (10−1)/10 = 0.9,
    # 105 → (8−1)/10 = 0.7 ; valle 103 → (8−1)/10 = 0.7
    PROFILE = volume_profile(
        *_closes([100.0, 101.0, 102.0, 103.0, 104.0, 105.0, 106.0], [1, 10, 2, 1, 2, 8, 1]),
        tick_size=1.0,
        method="close",
    )

    def test_hvn_a_mano(self):
        res = high_volume_nodes(self.PROFILE, smooth=1)
        assert res["price"].tolist() == pytest.approx([101.0, 105.0])
        assert res["prominence"].tolist() == pytest.approx([0.9, 0.7])
        assert res["volume"].tolist() == pytest.approx([10.0, 8.0])

    def test_lvn_a_mano(self):
        res = low_volume_nodes(self.PROFILE, smooth=1)
        assert res["price"].tolist() == pytest.approx([103.0])
        assert res["prominence"].tolist() == pytest.approx([0.7])

    def test_max_nodes_y_prominencia(self):
        assert high_volume_nodes(self.PROFILE, smooth=1, max_nodes=1)["price"].tolist() == [101.0]
        assert high_volume_nodes(self.PROFILE, smooth=1, min_prominence=0.8)["price"].tolist() == [
            101.0
        ]

    def test_suavizado_a_mano(self):
        # vol 100..110 = [1,2,6,10,6,2,1,3,8,3,1]; media móvil de 3 (los bordes
        # promedian lo disponible) = [1.5, 3, 6, 7.33, 6, 3, 2, 4, 4.67, 4, 2]
        # → HVN en 103 y 108, LVN en 106 (suavizado 2)
        prof = volume_profile(
            *_closes([100.0 + i for i in range(11)], [1, 2, 6, 10, 6, 2, 1, 3, 8, 3, 1]),
            tick_size=1.0,
            method="close",
        )
        hvn = high_volume_nodes(prof, smooth=3)
        assert hvn["price"].tolist() == [103.0, 108.0]
        assert hvn["smoothed"].tolist() == pytest.approx([22.0 / 3.0, 14.0 / 3.0])
        assert low_volume_nodes(prof, smooth=3)["price"].tolist() == [106.0]

    def test_bordes(self):
        flat = volume_profile(*_closes([1.0, 2.0, 3.0], [0.0, 0.0, 0.0]), tick_size=1.0)
        assert high_volume_nodes(flat).empty and low_volume_nodes(flat).empty
        with pytest.raises(ValueError):
            high_volume_nodes(self.PROFILE, smooth=2)
        with pytest.raises(ValueError):
            low_volume_nodes(self.PROFILE, min_prominence=1.5)
