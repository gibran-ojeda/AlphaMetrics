"""dual_thrust: canal del día UTC, una señal por lado y día, stop recortado y calentamiento."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from strategies import StrategyContext, catalog, get_strategy, list_strategies
from strategies.library.dual_thrust import ATR_SETTLE, day_channel
from strategies.types import StrategyResult

DUAL = get_strategy("dual_thrust")
#: params_version por defecto (cambia solo si cambian parámetros o code_rev)
VERSION = "10eaba25e880"
T0 = pd.Timestamp("2026-11-02", tz="UTC")
CTX = StrategyContext(symbol="ETHUSDT", tf="1h", tick_size=0.01, fee_bps_taker=0.5,
                      fee_bps_maker=0.5, slippage_bps=0.0)
#: 7 días previos planos en 100 ± 1: rango de Dual Thrust = max(101 - 100, 100 - 99) = 1
FLAT_DAYS = 7


def frame(last_day: list[float], *, wick: float = 1.0) -> pd.DataFrame:
    """Días planos en 100 (mechas ± 1) y un último día con esos cierres (apertura 100)."""
    closes = np.array([100.0] * (24 * FLAT_DAYS) + last_day)
    opens = np.concatenate([[100.0], closes[:-1]])
    opens[24 * FLAT_DAYS] = 100.0
    idx = pd.date_range(T0, periods=len(closes), freq="1h")
    return pd.DataFrame({"open": opens, "high": np.maximum(opens, closes) + wick,
                         "low": np.minimum(opens, closes) - wick, "close": closes,
                         "volume": 10.0}, index=idx)


def day_hours(res: StrategyResult, side: str) -> list[int]:
    """Horas (desde el inicio del último día) de las señales de un lado."""
    start = int((T0 + pd.Timedelta(days=FLAT_DAYS)).timestamp())
    return [(s.bar_time - start) // 3600 for s in res.signals if s.side == side]


class TestRegistro:
    def test_visible_en_el_catalogo(self) -> None:
        assert not DUAL.experimental and not DUAL.session_based
        assert "dual_thrust" in list_strategies()
        assert "dual_thrust" in {i["id"] for i in catalog()}

    def test_metadatos_y_version(self) -> None:
        meta = DUAL.meta()
        assert (meta["category"], meta["validation"]) == ("breakout", "not_validated")
        assert "2h" in meta["tfs"]
        json.dumps(meta, allow_nan=False)
        assert DUAL.version() == VERSION == DUAL.version({"k": 0.5, "n_days": 4})
        assert DUAL.version({"k": 0.7}) != VERSION


class TestCanal:
    def test_formula(self) -> None:
        """Días distintos: el rango usa HH, LC, HC y LL, no solo máximo menos mínimo."""
        df = frame([100.0] * 3)
        d5, d6 = 24 * 5, 24 * 6
        df.iloc[d5 + 3, df.columns.get_loc("high")] = 110.0   # HH
        df.iloc[d5 + 23, df.columns.get_loc("close")] = 96.0  # LC (cierre del día)
        df.iloc[d6 + 23, df.columns.get_loc("close")] = 103.0  # HC
        df.iloc[d6 + 5, df.columns.get_loc("low")] = 95.0     # LL
        ch = day_channel(df, 3600, 2, 0.5)
        assert ch.range[-1] == pytest.approx(max(110 - 96, 103 - 95))
        assert ch.upper[-1] == pytest.approx(100 + 0.5 * 14)
        assert ch.lower[-1] == pytest.approx(100 - 0.5 * 14)
        # un cierre intradía extremo no es el cierre del día
        df.iloc[d6 + 10, df.columns.get_loc("close")] = 96.5
        assert day_channel(df, 3600, 2, 0.5).range[-1] == pytest.approx(14)

    def test_fijo_durante_el_dia_y_sin_mirar_el_dia_en_curso(self) -> None:
        a = day_channel(frame([100.0, 120.0, 80.0, 100.0]), 3600, 4, 0.5)
        assert np.unique(a.upper[-4:]).tolist() == [100.5]
        assert np.unique(a.lower[-4:]).tolist() == [99.5]

    def test_dias_sin_historia(self) -> None:
        ch = day_channel(frame([100.0]), 3600, 4, 0.5)
        assert np.isnan(ch.range[: 24 * 4]).all() and np.isfinite(ch.range[24 * 4:]).all()

    @pytest.mark.parametrize("drop", [24 * 5 + 7, 24 * 3])
    def test_un_dia_incompleto_apaga_el_canal(self, drop: int) -> None:
        df = frame([100.0, 105.0])
        assert day_hours(DUAL.analyze(df, None, CTX), "long") == [1]
        cut = df.drop(df.index[drop])
        assert np.isnan(day_channel(cut, 3600, 4, 0.5).range[-1])
        assert DUAL.analyze(cut, None, CTX).signals == ()

    def test_un_dia_entero_ausente_apaga_el_canal(self) -> None:
        df = frame([100.0, 105.0])
        cut = df.drop(df.index[24 * 5:24 * 6])
        assert np.isnan(day_channel(cut, 3600, 4, 0.5).range[-1])

    def test_sin_la_vela_de_las_00_no_hay_apertura(self) -> None:
        df = frame([100.0, 100.0, 105.0])
        cut = df.drop(df.index[24 * FLAT_DAYS])
        ch = day_channel(cut, 3600, 4, 0.5)
        assert np.isfinite(ch.range[-1]) and np.isnan(ch.open[-1]) and np.isnan(ch.upper[-1])
        assert DUAL.analyze(cut, None, CTX).signals == ()


class TestSenales:
    def test_ruptura_por_lado_una_vez_al_dia(self) -> None:
        # canal 99,5 - 100,5: tocar la línea no basta; la segunda ruptura no repite
        res = DUAL.analyze(frame([100.0, 100.5, 101.0, 100.0, 101.0, 99.0, 100.0, 98.0]), None, CTX)
        assert day_hours(res, "long") == [2]
        assert day_hours(res, "short") == [5]
        assert all(s.entry_type == "market" and s.max_hold_bars == 24 for s in res.signals)

    def test_puede_romper_en_la_primera_vela(self) -> None:
        assert day_hours(DUAL.analyze(frame([101.0]), None, CTX), "long") == [0]

    def test_k_mayor_exige_mas(self) -> None:
        df = frame([100.0, 100.6, 101.0])
        assert day_hours(DUAL.analyze(df, None, CTX), "long") == [1]
        assert day_hours(DUAL.analyze(df, {"k": 0.7}, CTX), "long") == [2]

    def test_stop_en_la_linea_opuesta_o_recortado(self) -> None:
        # ATR ≈ 2; k = 1: canal 99 - 101; largo en 102 → 3 de distancia = 1,5 ATR: cabe
        s = DUAL.analyze(frame([100.0, 102.0]), {"k": 1.0}, CTX).signals[-1]
        assert s.stop == pytest.approx(99.0, abs=0.011)
        assert s.targets[0] == pytest.approx(s.entry + 2 * (s.entry - s.stop), abs=0.011)
        # con tope de 1 ATR se recorta
        res = DUAL.analyze(frame([100.0, 102.0]), {"k": 1.0, "stop_cap_atr": 1.0}, CTX)
        s = res.signals[-1]
        atr = next(i.value for i in res.panel if i.label == "ATR(14)")
        assert s.entry - s.stop == pytest.approx(float(atr), abs=0.011)

    def test_vela_en_formacion_no_decide(self) -> None:
        df = frame([100.0, 105.0])
        df["complete"] = True
        df.iloc[-1, df.columns.get_loc("complete")] = False
        assert DUAL.analyze(df, None, CTX).signals == ()

    def test_sin_fuga(self) -> None:
        """Cortar los datos en cualquier vela del día no cambia las señales anteriores."""
        df = frame([100.0, 101.0, 99.0, 97.0, 103.0, 100.0])
        full = DUAL.analyze(df, None, CTX).signals
        assert len(full) == 2
        for n in range(24 * FLAT_DAYS, len(df) + 1):
            cut = DUAL.analyze(df.iloc[:n], None, CTX).signals
            assert cut == tuple(s for s in full if s.bar_time <= df.index[n - 1].timestamp())


class TestCalentamiento:
    def test_cubre_los_dias_y_el_atr(self) -> None:
        for n_days in (1, 4, 20):
            p = DUAL.resolve({"n_days": n_days})
            assert DUAL.warmup_bars(p) > ATR_SETTLE
            for tf in (5, 60, 120, 240):
                assert DUAL.history_bars(p, tf) >= max((n_days + 1) * 1440 // tf, ATR_SETTLE + 1)

    @pytest.mark.parametrize("bad", [{"n_days": 0}, {"k": 0.0}, {"stop_cap_atr": 0.5}])
    def test_parametros_no_validos(self, bad: dict[str, float]) -> None:
        with pytest.raises(ValueError):
            DUAL.resolve(bad)
