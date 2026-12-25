"""Resample OHLCV, alineación HTF sin look-ahead, huecos y velas planas."""

import numpy as np
import pandas as pd
import pytest

from intraday import (
    Gap,
    align_htf,
    find_gaps,
    infer_base_minutes,
    is_flat_bar,
    resample_ohlcv,
)


def _bars(start: str, n: int, tz: str | None = "UTC") -> pd.DataFrame:
    """n velas de 1m: open=1..n, high=open+0.5, low=open-0.5, close=open+0.25, vol=1..n."""
    idx = pd.date_range(start, periods=n, freq="1min", tz=tz)
    o = np.arange(1, n + 1, dtype=float)
    return pd.DataFrame(
        {"open": o, "high": o + 0.5, "low": o - 0.5, "close": o + 0.25, "volume": o}, index=idx
    )


class TestInferBase:
    def test_infiere_1m_y_5m(self):
        assert infer_base_minutes(_bars("2024-01-01", 10).index) == 1
        assert infer_base_minutes(pd.date_range("2024-01-01", periods=5, freq="5min")) == 5

    def test_robusto_a_huecos(self):
        idx = _bars("2024-01-01", 10).index.delete([4, 5, 6])
        assert infer_base_minutes(idx) == 1

    def test_una_barra_revienta(self):
        with pytest.raises(ValueError, match="fewer than 2"):
            infer_base_minutes(_bars("2024-01-01", 1).index)


class TestResampleOhlcv:
    def test_valores_a_mano_5m(self):
        # Bucket 00:00 = barras 1..5: open=1, high=max(1.5..5.5)=5.5, low=0.5,
        #   close=5.25 (cierre de la barra 5), volumen=1+2+3+4+5=15.
        # Bucket 00:05 = barras 6..10: open=6, high=10.5, low=5.5, close=10.25, vol=40.
        out = resample_ohlcv(_bars("2024-01-01 00:00", 10), 5)
        assert list(out.index) == list(
            pd.date_range("2024-01-01", periods=2, freq="5min", tz="UTC")
        )
        assert out["open"].tolist() == pytest.approx([1.0, 6.0])
        assert out["high"].tolist() == pytest.approx([5.5, 10.5])
        assert out["low"].tolist() == pytest.approx([0.5, 5.5])
        assert out["close"].tolist() == pytest.approx([5.25, 10.25])
        assert out["volume"].tolist() == pytest.approx([15.0, 40.0])
        assert out["n_bars"].tolist() == [5, 5]
        assert out["complete"].tolist() == [True, True]

    def test_alineado_a_la_epoca_no_al_primer_dato(self):
        # Datos desde 00:03: el primer bucket es 00:00 con solo 2 barras (00:03, 00:04)
        out = resample_ohlcv(_bars("2024-01-01 00:03", 7), 5)
        assert out.index[0] == pd.Timestamp("2024-01-01 00:00", tz="UTC")
        assert out["n_bars"].tolist() == [2, 5]
        assert out["complete"].tolist() == [False, True]

    def test_origin_start(self):
        out = resample_ohlcv(_bars("2024-01-01 00:03", 10), 5, origin="start")
        assert out.index[0] == pd.Timestamp("2024-01-01 00:03", tz="UTC")
        assert out["n_bars"].tolist() == [5, 5]

    def test_2m_3m_y_1h_alineados_a_epoca(self):
        base = _bars("2024-01-01 00:01", 60)
        # 2m: buckets en minutos pares → primer bucket 00:00 con 1 sola barra
        out2 = resample_ohlcv(base, 2)
        assert out2.index[0] == pd.Timestamp("2024-01-01 00:00", tz="UTC")
        assert out2["n_bars"].iloc[0] == 1
        # 3m: 86400 s/día es múltiplo de 180 s → buckets en :00, :03, :06 ...
        out3 = resample_ohlcv(base, 3)
        assert out3.index[1] == pd.Timestamp("2024-01-01 00:03", tz="UTC")
        # 1h: 00:01–01:00 → dos buckets (00:00 con 59 barras y 01:00 con 1)
        out60 = resample_ohlcv(base, 60)
        assert out60["n_bars"].tolist() == [59, 1]
        assert out60.index[1] == pd.Timestamp("2024-01-01 01:00", tz="UTC")

    def test_no_inventa_velas_en_huecos(self):
        base = _bars("2024-01-01 00:00", 15).drop(
            index=pd.date_range("2024-01-01 00:05", periods=5, freq="1min", tz="UTC")
        )
        out = resample_ohlcv(base, 5)
        # el bucket 00:05 no tiene datos → no aparece
        assert list(out.index) == [
            pd.Timestamp("2024-01-01 00:00", tz="UTC"),
            pd.Timestamp("2024-01-01 00:10", tz="UTC"),
        ]
        assert out["n_bars"].tolist() == [5, 5]

    def test_bucket_con_hueco_interno_incompleto(self):
        base = _bars("2024-01-01 00:00", 10).drop(
            index=[pd.Timestamp("2024-01-01 00:02", tz="UTC")]
        )
        out = resample_ohlcv(base, 5)
        assert out["n_bars"].tolist() == [4, 5]
        assert out["complete"].tolist() == [False, True]
        # open=1 (00:00), close=5.25 (00:04), volumen 1+2+4+5=12 (sin la barra 3)
        assert out["volume"].iloc[0] == pytest.approx(12.0)

    def test_columnas_opcionales_y_taker_nan(self):
        base = _bars("2024-01-01 00:00", 10)
        base["quote_volume"] = 2.0
        base["trades"] = 3.0
        base["taker_buy_volume"] = [np.nan] * 5 + [1.0] * 5
        out = resample_ohlcv(base, 5)
        assert out["quote_volume"].tolist() == pytest.approx([10.0, 10.0])
        assert out["trades"].tolist() == pytest.approx([15.0, 15.0])
        assert np.isnan(out["taker_buy_volume"].iloc[0])  # todo-NaN → NaN
        assert out["taker_buy_volume"].iloc[1] == pytest.approx(5.0)

    def test_sin_lookahead_prefijo_estable(self):
        base = _bars("2024-01-01 00:00", 47)
        full = resample_ohlcv(base, 5)
        for cut in (13, 20, 31, 46):
            part = resample_ohlcv(base.iloc[:cut], 5)
            # todos los buckets salvo el último del prefijo coinciden exactamente
            common = part.iloc[:-1]
            pd.testing.assert_frame_equal(common, full.loc[common.index])

    def test_mismo_tf_devuelve_copia_con_columnas_extra(self):
        base = _bars("2024-01-01 00:00", 5)
        out = resample_ohlcv(base, 1)
        assert out["n_bars"].tolist() == [1] * 5
        assert out["complete"].all()
        assert out["close"].tolist() == base["close"].tolist()
        out.loc[out.index[0], "close"] = 999.0
        assert base["close"].iloc[0] == pytest.approx(1.25)  # no muta la entrada

    def test_parametro_now(self):
        base = _bars("2024-01-01 00:00", 10)
        now = pd.Timestamp("2024-01-01 00:08", tz="UTC")
        out = resample_ohlcv(base, 5, now=now)
        # El bucket 00:05 tiene sus 5 barras pero termina a las 00:10 > now → en formación
        assert out["complete"].tolist() == [True, False]
        out2 = resample_ohlcv(base, 5, now=pd.Timestamp("2024-01-01 00:10"))  # naive = UTC
        assert out2["complete"].tolist() == [True, True]

    def test_indice_naive_devuelve_naive(self):
        base = _bars("2024-01-01 00:00", 10, tz=None)
        out = resample_ohlcv(base, 5)
        assert out.index.tz is None
        assert out.index[0] == pd.Timestamp("2024-01-01 00:00")

    def test_indice_con_otra_zona_se_normaliza_a_utc(self):
        base = _bars("2024-01-01 00:00", 10).tz_convert("America/New_York")
        out = resample_ohlcv(base, 5)
        assert str(out.index.tz) == "UTC"
        assert out.index[0] == pd.Timestamp("2024-01-01 00:00", tz="UTC")

    def test_volumen_cero_y_velas_planas(self):
        base = _bars("2024-01-01 00:00", 5)
        base[["open", "high", "low", "close"]] = 100.0
        base["volume"] = 0.0
        out = resample_ohlcv(base, 5)
        assert out["volume"].iloc[0] == pytest.approx(0.0)
        assert out["high"].iloc[0] == pytest.approx(100.0)

    def test_entrada_desordenada_se_ordena(self):
        base = _bars("2024-01-01 00:00", 10).iloc[::-1]
        out = resample_ohlcv(base, 5, base_minutes=1)
        assert out["open"].tolist() == pytest.approx([1.0, 6.0])

    def test_vacio(self):
        out = resample_ohlcv(_bars("2024-01-01", 5).iloc[:0], 5)
        assert len(out) == 0
        assert {"n_bars", "complete", "close"} <= set(out.columns)

    def test_minutos_no_multiplo_del_base_revienta(self):
        base = pd.DataFrame(
            {"open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0},
            index=pd.date_range("2024-01-01", periods=6, freq="5min", tz="UTC"),
        )
        with pytest.raises(ValueError, match="multiple"):
            resample_ohlcv(base, 7)
        with pytest.raises(ValueError, match="multiple"):
            resample_ohlcv(base, 3)
        assert len(resample_ohlcv(base, 15)) == 2

    def test_parametros_invalidos(self):
        base = _bars("2024-01-01", 5)
        with pytest.raises(ValueError):
            resample_ohlcv(base, 0)
        with pytest.raises(ValueError):
            resample_ohlcv(base, 5, origin="otra")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="Missing"):
            resample_ohlcv(base.drop(columns=["close"]), 5)
        with pytest.raises(TypeError):
            resample_ohlcv(base.reset_index(drop=True), 5)


class TestAlignHtf:
    def test_ve_el_valor_de_la_ultima_barra_mayor_cerrada(self):
        ltf = pd.date_range("2024-01-01 00:00", periods=180, freq="1min", tz="UTC")
        htf = pd.Series(
            [10.0, 20.0, 30.0],
            index=pd.date_range("2024-01-01 00:00", periods=3, freq="1h", tz="UTC"),
        )
        out = align_htf(htf, ltf)
        assert out.index.equals(ltf)
        # 00:00–00:59: la barra de 00:00 sigue en formación → NaN
        assert out.iloc[:60].isna().all()
        # 01:00–01:59: ya cerró la de 00:00 → 10
        assert (out.iloc[60:120] == 10.0).all()
        # 02:00–02:59: ya cerró la de 01:00 → 20
        assert (out.iloc[120:] == 20.0).all()

    def test_no_filtra_el_valor_de_la_vela_mayor_en_formacion(self):
        ltf = pd.date_range("2024-01-01 00:00", periods=180, freq="1min", tz="UTC")
        htf = pd.Series(
            [10.0, 20.0, 30.0],
            index=pd.date_range("2024-01-01 00:00", periods=3, freq="1h", tz="UTC"),
        )
        out = align_htf(htf, ltf)
        # 30 es el valor de la vela de las 02:00 (aún abierta al final del índice): jamás visible
        assert 30.0 not in out.to_numpy()
        # y en el último minuto de cada hora se ve el valor de la hora ANTERIOR
        assert out[pd.Timestamp("2024-01-01 01:59", tz="UTC")] == 10.0
        assert out[pd.Timestamp("2024-01-01 02:00", tz="UTC")] == 20.0

    def test_coincide_con_shift_uno_mas_ffill(self):
        ltf = pd.date_range("2024-01-01 00:00", periods=300, freq="1min", tz="UTC")
        htf = pd.Series(
            np.arange(5, dtype=float),
            index=pd.date_range("2024-01-01 00:00", periods=5, freq="1h", tz="UTC"),
        )
        expected = htf.shift(1).reindex(ltf, method="ffill")
        pd.testing.assert_series_equal(align_htf(htf, ltf), expected, check_freq=False)

    def test_con_resample_el_cierre_visible_es_el_de_la_hora_previa(self):
        base = _bars("2024-01-01 00:00", 180)
        h1 = resample_ohlcv(base, 60)
        out = align_htf(h1["close"], base.index)
        # a las 01:30 se ve el cierre de la vela 00:00 = close de la barra n.º 60 = 60.25
        assert out[pd.Timestamp("2024-01-01 01:30", tz="UTC")] == pytest.approx(60.25)
        # a las 02:00 se ve el cierre de la vela 01:00 = 120.25
        assert out[pd.Timestamp("2024-01-01 02:00", tz="UTC")] == pytest.approx(120.25)

    def test_prefijo_no_cambia_el_tramo_comun(self):
        base = _bars("2024-01-01 00:00", 240)
        h1 = resample_ohlcv(base, 60)["close"]
        full = align_htf(h1, base.index)
        part = align_htf(h1.iloc[:2], base.index[:130], htf_minutes=60)
        common = part.dropna()
        assert common.tolist() == pytest.approx(full.loc[common.index].tolist())

    def test_hueco_en_la_serie_mayor_no_adelanta_valores(self):
        htf = pd.Series(
            [1.0, 3.0],
            index=pd.DatetimeIndex(["2024-01-01 00:00", "2024-01-01 02:00"], tz="UTC"),
        )
        ltf = pd.date_range("2024-01-01 00:00", periods=240, freq="1min", tz="UTC")
        out = align_htf(htf, ltf, htf_minutes=60)
        assert (out.iloc[60:180] == 1.0).all()  # 01:00–02:59 sigue la barra 00:00
        assert (out.iloc[180:] == 3.0).all()  # 03:00 ve la barra de 02:00

    def test_nan_de_la_serie_mayor_no_se_rellena(self):
        htf = pd.Series(
            [np.nan, 5.0],
            index=pd.date_range("2024-01-01", periods=2, freq="1h", tz="UTC"),
        )
        ltf = pd.date_range("2024-01-01 00:00", periods=180, freq="1min", tz="UTC")
        out = align_htf(htf, ltf)
        assert out.iloc[60:120].isna().all()
        assert (out.iloc[120:] == 5.0).all()

    def test_una_sola_barra_mayor_exige_htf_minutes(self):
        htf = pd.Series([1.0], index=pd.DatetimeIndex(["2024-01-01 00:00"], tz="UTC"))
        ltf = pd.date_range("2024-01-01 00:00", periods=90, freq="1min", tz="UTC")
        with pytest.raises(ValueError):
            align_htf(htf, ltf)
        out = align_htf(htf, ltf, htf_minutes=60)
        assert out.iloc[:60].isna().all()
        assert (out.iloc[60:] == 1.0).all()

    def test_serie_vacia(self):
        htf = pd.Series([], index=pd.DatetimeIndex([], tz="UTC"), dtype=float)
        ltf = pd.date_range("2024-01-01", periods=3, freq="1min", tz="UTC")
        assert align_htf(htf, ltf, htf_minutes=60).isna().all()


class TestFindGaps:
    def test_huecos_a_mano(self):
        stamps = ["00:00", "00:01", "00:02", "00:05", "00:06", "00:10"]
        idx = pd.DatetimeIndex([f"2024-01-01 {s}" for s in stamps], tz="UTC")
        gaps = find_gaps(idx, 1)
        # faltan 00:03–00:04 (2 barras) y 00:07–00:09 (3 barras)
        assert gaps == [
            Gap(
                pd.Timestamp("2024-01-01 00:03", tz="UTC"),
                pd.Timestamp("2024-01-01 00:04", tz="UTC"),
                2,
            ),
            Gap(
                pd.Timestamp("2024-01-01 00:07", tz="UTC"),
                pd.Timestamp("2024-01-01 00:09", tz="UTC"),
                3,
            ),
        ]

    def test_otro_tf(self):
        idx = pd.DatetimeIndex(["2024-01-01 00:00", "2024-01-01 00:20"], tz="UTC")
        gaps = find_gaps(idx, 5)
        assert [g.missing for g in gaps] == [3]  # 00:05, 00:10, 00:15
        assert gaps[0].start == pd.Timestamp("2024-01-01 00:05", tz="UTC")
        assert gaps[0].end == pd.Timestamp("2024-01-01 00:15", tz="UTC")

    def test_continuo_vacio_y_corto(self):
        assert find_gaps(_bars("2024-01-01", 10).index, 1) == []
        assert find_gaps(_bars("2024-01-01", 1).index, 1) == []
        assert find_gaps(_bars("2024-01-01", 0).index, 1) == []

    def test_naive_y_parametro_invalido(self):
        idx = pd.DatetimeIndex(["2024-01-01 00:00", "2024-01-01 00:03"])
        assert find_gaps(idx, 1)[0].missing == 2
        with pytest.raises(ValueError):
            find_gaps(idx, 0)


class TestIsFlatBar:
    def test_vela_plana_sin_volumen(self):
        o = pd.Series([100.0, 100.0, 100.0, np.nan])
        h = pd.Series([100.0, 100.0, 101.0, np.nan])
        lo = pd.Series([100.0, 100.0, 100.0, np.nan])
        c = pd.Series([100.0, 100.0, 100.0, np.nan])
        v = pd.Series([0.0, 5.0, 0.0, 0.0])
        assert is_flat_bar(o, h, lo, c, v).tolist() == [True, False, False, False]
        # sin volumen solo cuenta la condición de precios
        assert is_flat_bar(o, h, lo, c).tolist() == [True, True, False, False]
        assert is_flat_bar(o, h, lo, c, v).dtype == bool
