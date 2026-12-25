"""Opening range — rango de sesión sin look-ahead, valores a mano."""
import pandas as pd
import pytest

from systems.opening_range import opening_range


def _df(index: pd.DatetimeIndex, highs: list[float], lows: list[float]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "open": lows,
            "high": highs,
            "low": lows,
            "close": [(h + lo) / 2 for h, lo in zip(highs, lows)],
        },
        index=index,
    )


IDX = pd.date_range("2026-09-01 13:30", periods=8, freq="1min", tz="UTC")
DF = _df(IDX, [10.0, 12.0, 11.0, 9.0, 9.0, 9.0, 9.0, 9.0], [9.0, 10.0, 10.0, 8.0, 8.0, 8.0, 8.0, 8.0])


class TestOpeningRange:
    def test_valores_a_mano(self):
        # OR de 3 min = barras 13:30–13:32 → high=12, low=9, mid=10.5,
        # range_pct = 3/10.5
        anchor = pd.Series([True] + [False] * 7, index=IDX)
        res = opening_range(DF, anchor, minutes=3)
        assert res["or_high"].iloc[3] == pytest.approx(12.0)
        assert res["or_low"].iloc[3] == pytest.approx(9.0)
        assert res["or_mid"].iloc[3] == pytest.approx(10.5)
        assert res["or_range_pct"].iloc[3] == pytest.approx(3.0 / 10.5)
        assert bool(res["or_complete"].iloc[3]) is True

    def test_sin_lookahead_dentro_de_la_ventana(self):
        # Las barras DENTRO del OR no ven el rango final (aún no cerró)
        anchor = pd.Series([True] + [False] * 7, index=IDX)
        res = opening_range(DF, anchor, minutes=3)
        assert res["or_high"].iloc[:3].isna().all()
        assert not res["or_complete"].iloc[:3].any()

    def test_reset_por_segunda_sesion(self):
        # Segundo ancla en 13:35: su OR de 3 min no alcanza a cerrar en los
        # datos → NaN/False; la barra 13:34 sigue viendo el OR de la sesión 1
        anchor = pd.Series([False] * 8, index=IDX)
        anchor.iloc[0] = True
        anchor.iloc[5] = True
        res = opening_range(DF, anchor, minutes=3)
        assert res["or_high"].iloc[4] == pytest.approx(12.0)
        assert res["or_high"].iloc[5:].isna().all()
        assert not res["or_complete"].iloc[5:].any()

    def test_barras_antes_del_primer_ancla(self):
        anchor = pd.Series([False, True] + [False] * 6, index=IDX)
        res = opening_range(DF, anchor, minutes=2)
        assert res["or_high"].iloc[0] != res["or_high"].iloc[0]  # NaN
        assert bool(res["or_complete"].iloc[0]) is False
        # El OR de la sesión que arranca en 13:31 usa las barras 13:31–13:32
        assert res["or_high"].iloc[3] == pytest.approx(12.0)
        assert res["or_low"].iloc[3] == pytest.approx(10.0)
