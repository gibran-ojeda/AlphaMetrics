"""API publica de primer nivel: ``__all__`` coherente y test de humo de todos los indicadores.

El test de humo recorre por introspeccion cada funcion de ``alphametrics.__all__`` cuyos
parametros obligatorios sepa construir ``PROVIDERS`` (por nombre: ``high``, ``low``,
``close``, ``volume``, ``anchor``...) y la ejecuta con sus valores por defecto sobre un frame
sintetico de 1m de 3000 barras (con velas planas y volumen 0, como un metal con el
subyacente cerrado) y sobre otro de 5 barras: ninguna debe lanzar. Las funciones que no
reciben series de mercado (escalares, retornos, arrays de ejecucion) estan en ``EXCLUDED``
con su motivo; un test obliga a que toda funcion publica este en un conjunto u otro.
"""
from __future__ import annotations

import importlib
import inspect
from collections import Counter
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
import pytest

import alphametrics as am

SUBPACKAGES = [
    "core", "stats", "trend", "momentum", "volatility", "volume", "structure", "candles",
    "sessions", "intraday", "systems", "risk", "quant",
]

#: Nombres deliberadamente NO re-exportados en el nivel superior (solo por subpaquete).
NOT_TOP_LEVEL = {"momentum", "Side"}


# ---------------------------------------------------------------------------
# __all__
# ---------------------------------------------------------------------------
class TestAllCoherente:
    def test_todo_nombre_de_all_es_importable(self) -> None:
        for name in am.__all__:
            assert hasattr(am, name), name
            ns: dict[str, Any] = {}
            exec(f"from alphametrics import {name}", ns)  # noqa: S102
            assert ns[name] is getattr(am, name)

    def test_sin_duplicados(self) -> None:
        dup = [n for n, c in Counter(am.__all__).items() if c > 1]
        assert dup == []

    def test_import_estrella_exporta_exactamente_all(self) -> None:
        ns: dict[str, Any] = {}
        exec("from alphametrics import *", ns)  # noqa: S102
        assert {k for k in ns if k != "__builtins__"} == set(am.__all__)

    def test_version(self) -> None:
        assert am.__version__ == "0.2.0"

    @pytest.mark.parametrize("pkg", SUBPACKAGES)
    def test_subpaquete_tiene_all_y_todo_es_importable(self, pkg: str) -> None:
        mod = importlib.import_module(pkg)
        names = getattr(mod, "__all__", None)
        assert names, f"{pkg} no define __all__"
        assert len(names) == len(set(names))
        for n in names:
            assert hasattr(mod, n), f"{pkg}.{n}"

    def test_sin_colisiones_entre_subpaquetes(self) -> None:
        owners: dict[str, list[str]] = {}
        for pkg in SUBPACKAGES:
            for n in importlib.import_module(pkg).__all__:
                owners.setdefault(n, []).append(pkg)
        assert {n: p for n, p in owners.items() if len(p) > 1} == {}

    def test_all_es_la_union_de_los_subpaquetes_menos_los_excluidos(self) -> None:
        expected: set[str] = set()
        for pkg in SUBPACKAGES:
            expected |= set(importlib.import_module(pkg).__all__)
        assert set(am.__all__) == expected - NOT_TOP_LEVEL

    def test_momentum_no_pisa_al_subpaquete(self) -> None:
        import momentum as mom_pkg

        assert inspect.ismodule(am.momentum)
        assert am.momentum is mom_pkg
        assert callable(mom_pkg.momentum)
        assert "momentum" not in am.__all__

    def test_systems_reexporta_la_api_pedida(self) -> None:
        import systems

        for name in (
            "simulate_bracket", "make_levels", "compute_metrics", "position_size_for_risk",
            "opening_range", "chandelier_stop",
        ):
            assert name in systems.__all__ and callable(getattr(systems, name))


# ---------------------------------------------------------------------------
# Frames sinteticos
# ---------------------------------------------------------------------------
class Frame:
    """OHLCV sintetico de 1m (UTC) con velas planas / volumen 0 intercalados."""

    def __init__(self, n: int, seed: int = 7) -> None:
        rng = np.random.default_rng(seed)
        idx = pd.date_range("2026-01-05 00:00", periods=n, freq="1min", tz="UTC")
        close = 60_000.0 + np.cumsum(rng.normal(0.0, 15.0, n))
        open_ = np.concatenate([[close[0]], close[:-1]])
        high = np.maximum(open_, close) + rng.uniform(0.0, 10.0, n)
        low = np.minimum(open_, close) - rng.uniform(0.0, 10.0, n)
        volume = rng.uniform(1.0, 50.0, n)
        taker = volume * rng.uniform(0.2, 0.8, n)
        if n >= 3000:  # un tramo plano con volumen 0 (subyacente cerrado)
            sl = slice(1000, 1090)
            open_[sl] = high[sl] = low[sl] = close[sl] = close[1000]
            volume[sl] = 0.0
            taker[sl] = 0.0
        self.df = pd.DataFrame(
            {"open": open_, "high": high, "low": low, "close": close, "volume": volume},
            index=idx,
        )
        self.taker = pd.Series(taker, index=idx)

    @property
    def index(self) -> pd.DatetimeIndex:
        idx = self.df.index
        assert isinstance(idx, pd.DatetimeIndex)
        return idx

    def col(self, name: str) -> pd.Series:
        return self.df[name]


def _anchor(f: Frame) -> pd.Series:
    return am.day_anchor(f.index)


#: ``nombre de parametro -> constructor del argumento`` (todo lo que sea introspeccionable).
PROVIDERS: dict[str, Callable[[Frame], Any]] = {
    "open": lambda f: f.col("open"),
    "open_": lambda f: f.col("open"),
    "high": lambda f: f.col("high"),
    "low": lambda f: f.col("low"),
    "close": lambda f: f.col("close"),
    "volume": lambda f: f.col("volume"),
    "taker_buy_volume": lambda f: f.taker,
    "series": lambda f: f.col("close"),
    "prices": lambda f: f.col("close"),
    "price": lambda f: f.col("close"),
    "df": lambda f: f.df,
    "anchor": _anchor,
    "index": lambda f: f.index,
    "start": lambda f: f.index[len(f.index) // 2],
    "t": lambda f: f.index[-1],
    "times": lambda f: [f.index[0], f.index[len(f.index) // 2]],
    "window": lambda f: 20,
    "period": lambda f: 20,
    "bars": lambda f: 3,
    "minutes": lambda f: 5,
    "tf": lambda f: "5m",
    "tf_minutes": lambda f: 1.0,
    "periods_per_year": lambda f: 525_600.0,
    "oscillator": lambda f: am.rsi(f.col("close"), 14),
    "delta": lambda f: am.volume_delta(f.col("volume"), f.taker),
    "atr": lambda f: am.atr(f.col("high"), f.col("low"), f.col("close"), 14),
    "atr_series": lambda f: am.atr(f.col("high"), f.col("low"), f.col("close"), 14),
    "fast": lambda f: am.ema(f.col("close"), 5),
    "slow": lambda f: am.ema(f.col("close"), 20),
    "a": lambda f: f.col("close"),
    "b": lambda f: am.sma(f.col("close"), 20),
    "level": lambda f: float(f.col("close").median()),
    "level_series": lambda f: am.sma(f.col("close"), 20),
    "ribbon": lambda f: am.ma_ribbon(f.col("close")),
    "zones": lambda f: am.fvg_zones(f.col("high"), f.col("low"), f.col("close")),
    "profile": lambda f: am.volume_profile(
        f.col("high"), f.col("low"), f.col("close"), f.col("volume")
    ),
    "ib_high": lambda f: f.col("high"),
    "ib_low": lambda f: f.col("low"),
    "entries": lambda f: (f.col("close") > f.col("close").shift(1)).fillna(False),
    "exits": lambda f: (f.col("close") < f.col("close").shift(1)).fillna(False),
    "series_htf": lambda f: f.col("close").resample("2min").last(),
    "index_ltf": lambda f: f.index,
    "session": lambda f: "london",
    "session_a": lambda f: "london",
    "session_b": lambda f: "new_york",
}

#: Argumentos opcionales que hay que dar para que la llamada sea valida (no son series).
EXTRA_KWARGS: dict[str, dict[str, Any]] = {
    "zigzag": {"threshold_pct": 0.05},  # exactamente uno de threshold_pct / atr_mult
}

#: Funciones publicas que NO reciben series de mercado: no entran en el humo (motivo).
_SCALAR = "argumentos escalares (sin serie OHLCV); cubierto por sus tests propios"
_RETURNS = "recibe retornos / arrays (no velas); cubierto por test_risk / test_quant"
EXCLUDED: dict[str, str] = {
    "fib_retracement": _SCALAR,
    "fib_extensions": _SCALAR,
    "nearest_levels": _SCALAR,
    "round_levels": _SCALAR,
    "auto_round_step": _SCALAR,  # `price` aqui es un float, no la serie close
    "nearest_round": _SCALAR,
    "sweep_levels": "necesita una tabla de niveles con nacimiento y caducidad; test_liquidity.py",
    "simulate_bracket": "necesita arrays de barras + una senal concreta; test_bracket.py",
    "simulate_brackets": "necesita arrays de barras + senales; test_bracket.py",
    "market_impact_sqroot": _SCALAR,
    "slippage_percentage": _SCALAR,
    "cap_stop": _SCALAR,
    "clamp01": _SCALAR,
    "make_levels": _SCALAR,
    "round_to_tick": _SCALAR,
    "target_from_rr": _SCALAR,
    "kelly_continuous": _RETURNS,
    "kelly_discrete": _SCALAR,
    "position_size": _SCALAR,
    "breakeven_price": _SCALAR,
    "breakeven_winrate": _SCALAR,
    "fees_in_r": _SCALAR,
    "min_rr_for_winrate": _SCALAR,
    "partial_targets": _SCALAR,
    "position_size_for_risk": _SCALAR,
    "r_multiple": _SCALAR,
    "rr_ratio": _SCALAR,
    "atr_stop": "devuelve un stop a partir de un precio de entrada escalar; test_systems.py",
    "fixed_stop": "idem (precio de entrada escalar); test_systems.py",
    "compute_metrics": "recibe una lista de TradeR; test_trade_metrics.py",
    "wilson_lower_bound": _SCALAR,
    "expanding_walk_forward": "generador de ventanas sobre un frame; test_systems.py",
    "rolling_walk_forward": "generador de ventanas sobre un frame; test_systems.py",
    "sharpe_ratio": _RETURNS,
    "sortino_ratio": _RETURNS,
    "max_drawdown": _RETURNS,
    "var_historical": _RETURNS,
    "var_parametric": _RETURNS,
    "var_monte_carlo": _RETURNS,
    "cvar_historical": _RETURNS,
    "cvar_parametric": _RETURNS,
    "bs_greeks": _SCALAR,
    "bs_price": _SCALAR,
    "implied_vol": _SCALAR,
    "capm_beta": _RETURNS,
    "rolling_beta": _RETURNS,
    "bootstrap_paths": _RETURNS,
    "gbm_paths": _SCALAR,
    "max_sharpe_portfolio": "recibe vector de medias y matriz de covarianzas",
    "min_variance_portfolio": "recibe una matriz de covarianzas",
}

#: Solo en el frame de 5 barras: funciones que por diseno exigen una ventana mayor y lanzan.
#: (vacio: ninguna lo necesita; se deja el mecanismo para que un caso nuevo sea explicito)
SHORT_FRAME_EXCLUDED: dict[str, str] = {}


def _public_functions() -> dict[str, Callable[..., Any]]:
    return {
        n: getattr(am, n)
        for n in am.__all__
        if inspect.isfunction(getattr(am, n))
    }


def _required_params(fn: Callable[..., Any]) -> list[str]:
    return [
        p.name
        for p in inspect.signature(fn).parameters.values()
        if p.default is inspect.Parameter.empty
        and p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)
    ]


def _smoke_targets() -> list[str]:
    return sorted(
        n
        for n, fn in _public_functions().items()
        if n not in EXCLUDED and all(p in PROVIDERS for p in _required_params(fn))
    )


def _call(name: str, f: Frame) -> Any:
    fn = _public_functions()[name]
    kwargs = {p: PROVIDERS[p](f) for p in _required_params(fn)}
    return fn(**kwargs, **EXTRA_KWARGS.get(name, {}))


class TestCoberturaDelHumo:
    def test_toda_funcion_publica_esta_en_el_humo_o_excluida(self) -> None:
        funcs = set(_public_functions())
        smoked = set(_smoke_targets())
        assert funcs == smoked | set(EXCLUDED), sorted(funcs - smoked - set(EXCLUDED))

    def test_excluidas_son_funciones_publicas(self) -> None:
        assert set(EXCLUDED) <= set(_public_functions()), (
            sorted(set(EXCLUDED) - set(_public_functions()))
        )

    def test_el_humo_cubre_la_mayoria_de_indicadores(self) -> None:
        assert len(_smoke_targets()) >= 150


@pytest.fixture(scope="module")
def frame_3000() -> Frame:
    return Frame(3000)


@pytest.fixture(scope="module")
def frame_5() -> Frame:
    return Frame(5)


class TestHumoIndicadores:
    @pytest.mark.parametrize("name", _smoke_targets())
    def test_3000_barras_no_lanza(self, name: str, frame_3000: Frame) -> None:
        _call(name, frame_3000)

    @pytest.mark.parametrize("name", [n for n in _smoke_targets() if n not in SHORT_FRAME_EXCLUDED])
    def test_5_barras_no_lanza(self, name: str, frame_5: Frame) -> None:
        _call(name, frame_5)

    def test_las_series_devueltas_conservan_el_indice(self, frame_3000: Frame) -> None:
        # comprobacion de contrato sobre las salidas Series "una por barra"
        for name in ("sma", "ema", "rsi", "atr", "natr", "cci", "williams_r", "force_index"):
            out = _call(name, frame_3000)
            assert isinstance(out, pd.Series) and out.index.equals(frame_3000.index), name
