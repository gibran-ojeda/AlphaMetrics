"""ibs_reversion: posición del cierre en la vela, filtro de rango y primera vela de la racha."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from strategies import StrategyContext, catalog, get_strategy, list_strategies
from strategies.library.ibs_reversion import ATR_SETTLE, internal_bar_strength
from strategies.types import StrategyResult

IBS = get_strategy("ibs_reversion")
#: params_version por defecto (cambia solo si cambian parámetros o code_rev)
VERSION = "5cc9c254d97e"
T0 = pd.Timestamp("2026-10-01", tz="UTC")
CTX = StrategyContext(symbol="ETHUSDT", tf="4h", tick_size=0.01, fee_bps_taker=0.5,
                      fee_bps_maker=0.5, slippage_bps=0.0)
WARM = 160


def frame(bars: list[tuple[float, float, float]]) -> pd.DataFrame:
    """Velas neutras (99-101, cierre 100: IBS 0,5, ATR 2) y las dadas (máximo, mínimo, cierre)."""
    data = np.array([(101.0, 99.0, 100.0)] * WARM + bars)
    idx = pd.date_range(T0, periods=len(data), freq="4h")
    return pd.DataFrame({"open": 100.0, "high": data[:, 0], "low": data[:, 1],
                         "close": data[:, 2], "volume": 10.0}, index=idx)


LOW = (101.0, 99.0, 99.2)    # IBS 0,1
HIGH = (101.0, 99.0, 100.8)  # IBS 0,9
MID = (101.0, 99.0, 100.0)


def fired(res: StrategyResult) -> list[tuple[int, str]]:
    t0 = int(T0.timestamp())
    return [((s.bar_time - t0) // (4 * 3600) - WARM, s.side) for s in res.signals]


def test_registro_metadatos_y_version() -> None:
    assert not IBS.experimental and not IBS.session_based
    assert "ibs_reversion" in list_strategies()
    assert "ibs_reversion" in {i["id"] for i in catalog()}
    meta = IBS.meta()
    assert (meta["category"], meta["validation"]) == ("mean_reversion", "not_validated")
    json.dumps(meta, allow_nan=False)
    assert IBS.version({"threshold": 0.1}) != VERSION
    assert IBS.version() == VERSION == IBS.version({"threshold": 0.2})


def test_ibs() -> None:
    v = internal_bar_strength(frame([LOW, HIGH, (100.0, 100.0, 100.0)]))
    assert v.iloc[-3] == pytest.approx(0.1) and v.iloc[-2] == pytest.approx(0.9)
    assert np.isnan(v.iloc[-1])  # vela sin rango


def test_un_lado_por_extremo() -> None:
    assert fired(IBS.analyze(frame([LOW, MID, HIGH, LOW]), None, CTX)) == [
        (0, "long"), (2, "short"), (3, "long")]


def test_el_umbral_es_estricto() -> None:
    at = frame([(101.0, 99.0, 99.5)])  # IBS 0,25 exacto
    assert fired(IBS.analyze(at, {"threshold": 0.25}, CTX)) == []
    assert fired(IBS.analyze(at, {"threshold": 0.3}, CTX)) == [(0, "long")]


def test_el_umbral_es_simetrico() -> None:
    df = frame([(101.0, 99.0, 99.3), MID, (101.0, 99.0, 100.7)])  # IBS 0,15 y 0,85
    assert fired(IBS.analyze(df, None, CTX)) == [(0, "long"), (2, "short")]
    assert fired(IBS.analyze(df, {"threshold": 0.1}, CTX)) == []


def test_solo_la_primera_vela_de_la_racha() -> None:
    assert fired(IBS.analyze(frame([LOW, LOW, LOW, MID, LOW]), None, CTX)) == [
        (0, "long"), (4, "long")]


def test_velas_planas_no_cuentan() -> None:
    flat = (100.2, 99.8, 99.82)  # IBS 0,05 con rango 0,2 ATR
    assert fired(IBS.analyze(frame([flat]), {"min_range_atr": 0.5}, CTX)) == []
    assert fired(IBS.analyze(frame([flat]), None, CTX)) == [(0, "long")]
    # y no gastan la racha: la siguiente vela con recorrido sí es la primera
    assert fired(IBS.analyze(frame([flat, LOW]), {"min_range_atr": 0.5}, CTX)) == [(1, "long")]


def test_stop_objetivo_y_plazo() -> None:
    long, short = IBS.analyze(frame([LOW, HIGH]), None, CTX).signals
    # ATR = 2 constante: stop a 4, objetivo a 8
    assert (long.entry, long.stop, long.targets[0]) == pytest.approx((99.2, 95.2, 107.2), abs=0.02)
    assert (short.entry, short.stop, short.targets[0]) == pytest.approx((100.8, 104.8, 92.8),
                                                                        abs=0.02)
    assert long.max_hold_bars == 12 and long.entry_type == "market"


def test_vela_en_formacion_no_decide() -> None:
    df = frame([LOW])
    df["complete"] = [True] * WARM + [False]
    assert IBS.analyze(df, None, CTX).signals == ()


def test_sin_fuga() -> None:
    df = frame([LOW, MID, HIGH, HIGH, LOW, MID, LOW])
    full = IBS.analyze(df, None, CTX).signals
    assert len(full) == 4
    for n in range(WARM, len(df) + 1):
        cut = IBS.analyze(df.iloc[:n], None, CTX).signals
        assert cut == tuple(s for s in full if s.bar_time <= df.index[n - 1].timestamp())


def test_calentamiento_y_parametros() -> None:
    p = IBS.resolve(None)
    assert IBS.warmup_bars(p) > ATR_SETTLE
    assert all(IBS.history_bars(p, tf) > ATR_SETTLE for tf in (5, 120, 240))
    for bad in ({"threshold": 0.04}, {"threshold": 0.45}, {"low": 0.2}):
        with pytest.raises(ValueError):
            IBS.resolve(bad)
