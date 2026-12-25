"""Per-strategy trade metrics from closed trades expressed in R-multiples.

Pure functions computed over FILLED trades (non-fills are excluded upstream).
``r`` is ``pnl_net / (|entry - initial_stop| * qty)``. The rolling window and
the full sample use the same function. ``profit_factor`` with no losing trade
is ``None`` (undefined). Trades may carry a ``weight`` (e.g. a per-source
weight when merging samples from different runs): means are weighted and
the effective sample size ``sum(w)`` is used for the Wilson bound.

Edge cases: an empty trade list returns an all-``None`` ``Metrics`` with
``n == 0``; the sample standard deviation needs ``n > 1``; Sharpe and t-stat
are ``None`` when the dispersion is zero.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class TradeR:
    """Minimal input describing one closed trade.

    Attributes
    ----------
    r : float
        Result in R-multiples (``pnl_net / initial risk``).
    pnl_net : float
        Net P&L in currency units (after costs).
    pnl_gross : float
        Gross P&L in currency units (before costs).
    costs : float
        Fees + slippage + funding (positive subtracts; funding may be negative).
    holding_minutes : int
        Minutes the position was held.
    exit_time : datetime or float
        Exit timestamp used to order the equity curve. A ``datetime`` (naive
        values are taken as UTC) or a number such as epoch seconds; do not mix
        both kinds within one call.
    mae_r : float, optional
        Maximum adverse excursion in R.
    mfe_r : float, optional
        Maximum favourable excursion in R.
    slippage_bps : float, optional
        Realised slippage in bps (only available for real fills).
    weight : float, default 1.0
        Sample weight (e.g. per-source weight when combining sources).
    """

    r: float
    pnl_net: float
    pnl_gross: float
    costs: float
    holding_minutes: int
    exit_time: datetime | float
    mae_r: float | None = None
    mfe_r: float | None = None
    slippage_bps: float | None = None
    weight: float = 1.0


@dataclass(frozen=True)
class Metrics:
    """Aggregate performance metrics of a set of trades.

    ``None`` means "not computable" for that metric (e.g. no trades, no losing
    trade for ``profit_factor``, zero dispersion for ``sharpe_trade``).
    ``max_losing_streak`` is the longest run of consecutive losers in exit-time
    order (see :func:`max_losing_streak`).
    """

    n: int
    win_rate: float | None
    wilson_lb: float | None
    expectancy_r: float | None
    profit_factor: float | None
    sharpe_trade: float | None
    max_dd_r: float | None
    avg_hold_min: float | None
    mae_r: float | None
    mfe_r: float | None
    slippage_bps: float | None
    cost_share: float | None
    t_stat: float | None
    max_losing_streak: int | None

    def as_dict(self) -> dict[str, Any]:
        """Return the metrics as a plain ``dict`` keyed by field name."""
        return {
            "n": self.n,
            "win_rate": self.win_rate,
            "wilson_lb": self.wilson_lb,
            "expectancy_r": self.expectancy_r,
            "profit_factor": self.profit_factor,
            "sharpe_trade": self.sharpe_trade,
            "max_dd_r": self.max_dd_r,
            "avg_hold_min": self.avg_hold_min,
            "mae_r": self.mae_r,
            "mfe_r": self.mfe_r,
            "slippage_bps": self.slippage_bps,
            "cost_share": self.cost_share,
            "t_stat": self.t_stat,
            "max_losing_streak": self.max_losing_streak,
        }


_EMPTY = Metrics(
    n=0, win_rate=None, wilson_lb=None, expectancy_r=None, profit_factor=None,
    sharpe_trade=None, max_dd_r=None, avg_hold_min=None, mae_r=None, mfe_r=None,
    slippage_bps=None, cost_share=None, t_stat=None, max_losing_streak=None,
)


def wilson_lower_bound(hits: float, samples: float, z: float = 1.96) -> float:
    """Wilson score lower bound of a hit-rate proportion.

    Penalises small samples, so it is suited as a gate on win rate. Accepts a
    fractional effective sample size (weighted sources).

    Parameters
    ----------
    hits : float
        Number (or weight) of successes.
    samples : float
        Number (or effective weight) of observations.
    z : float, default 1.96
        Normal quantile (1.96 is a two-sided 95% interval).

    Returns
    -------
    float
        Lower bound in ``[0, 1]``; ``0.0`` if ``samples <= 0``.
    """
    if samples <= 0:
        return 0.0
    p = hits / samples
    denom = 1.0 + z * z / samples
    centre = p + z * z / (2.0 * samples)
    margin = z * math.sqrt(p * (1.0 - p) / samples + z * z / (4.0 * samples * samples))
    return max(0.0, (centre - margin) / denom)


def _wavg(pairs: list[tuple[float, float]]) -> float | None:
    """Weighted mean of ``(value, weight)`` pairs; ``None`` without weight."""
    total_w = sum(w for _, w in pairs)
    if total_w <= 0:
        return None
    return sum(v * w for v, w in pairs) / total_w


def _time_key(t: datetime | float) -> float:
    """Sortable numeric key of an exit time (naive datetimes are UTC)."""
    if isinstance(t, datetime):
        if t.tzinfo is None:
            t = t.replace(tzinfo=timezone.utc)
        return t.timestamp()
    return float(t)


def _chronological(trades: Sequence[TradeR]) -> list[TradeR]:
    return sorted(trades, key=lambda x: _time_key(x.exit_time))


def max_losing_streak(trades: Sequence[TradeR]) -> int:
    """Longest run of consecutive losing trades in chronological (exit-time) order.

    A trade loses when ``pnl_net <= 0`` (the same split as ``win_rate``);
    weights are ignored (a streak counts trades). ``0`` for an empty input or
    one without losers.
    """
    best = run = 0
    for t in _chronological(trades):
        run = run + 1 if t.pnl_net <= 0 else 0
        best = max(best, run)
    return best


@dataclass(frozen=True)
class DrawdownMC:
    """Monte Carlo distribution of the max drawdown (R) and of the longest losing streak.

    Percentiles over ``n_sims`` resampled sequences of the closed trades'
    net R (see :func:`monte_carlo_drawdown`). ``None`` without trades. The
    drawdown percentiles interpolate linearly; the streak ones are the
    ``higher`` order statistic, so they stay whole trades.
    """

    n_trades: int
    n_sims: int
    method: Literal["bootstrap", "permutation"]
    seed: int
    dd_p50: float | None
    dd_p95: float | None
    dd_p99: float | None
    streak_p50: int | None
    streak_p95: int | None
    streak_p99: int | None

    def as_dict(self) -> dict[str, Any]:
        """Plain ``dict`` keyed by field name."""
        return {
            "n_trades": self.n_trades,
            "n_sims": self.n_sims,
            "method": self.method,
            "seed": self.seed,
            "dd_p50": self.dd_p50,
            "dd_p95": self.dd_p95,
            "dd_p99": self.dd_p99,
            "streak_p50": self.streak_p50,
            "streak_p95": self.streak_p95,
            "streak_p99": self.streak_p99,
        }


_MC_CELLS = 2_000_000  # celdas (simulaciones x trades) por bloque: acota la memoria


def _paths_dd_streak(
    r: NDArray[np.float64], loss: NDArray[np.bool_]
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    """Max drawdown (peak starts at 0, as ``compute_metrics``) and longest losing run per row."""
    cum = np.cumsum(r, axis=1)
    peak = np.maximum(np.maximum.accumulate(cum, axis=1), 0.0)
    dd: NDArray[np.float64] = (peak - cum).max(axis=1)
    # racha: pérdidas acumuladas menos las acumuladas en la última ganancia
    count: NDArray[np.int64] = np.cumsum(loss, axis=1, dtype=np.int64)
    last_reset: NDArray[np.int64] = np.maximum.accumulate(np.where(loss, 0, count), axis=1)
    streak: NDArray[np.int64] = (count - last_reset).max(axis=1)
    return dd, streak


def monte_carlo_drawdown(
    trades: Sequence[TradeR],
    n: int = 2000,
    seed: int = 0,
    *,
    method: Literal["bootstrap", "permutation"] = "bootstrap",
) -> DrawdownMC:
    """Percentiles p50 / p95 / p99 of the max drawdown (R) and the longest losing streak.

    Each simulation reorders the closed trades' net R: ``bootstrap`` draws
    ``len(trades)`` trades WITH replacement (also varies the mix of
    winners / losers), ``permutation`` shuffles them (same trades, other
    order: only the path changes). The drawdown is measured on the cumulative
    R curve from a peak of 0, as in :func:`compute_metrics`; a loss is
    ``pnl_net <= 0``. Weights are ignored. Deterministic for a given ``seed``
    (``numpy.random.default_rng``); the input order does not matter (trades
    are sorted by exit time first).

    Parameters
    ----------
    trades : sequence of TradeR
        Closed trades.
    n : int, default 2000
        Number of simulated sequences (>= 1).
    seed : int, default 0
        Seed of the generator.
    method : {"bootstrap", "permutation"}, default "bootstrap"

    Returns
    -------
    DrawdownMC
        All percentiles ``None`` when ``trades`` is empty.

    Raises
    ------
    ValueError
        On ``n < 1``, an unknown ``method`` or a non-finite ``r``.
    """
    if n < 1:
        raise ValueError(f"n debe ser >= 1, llegó {n}")
    if method not in ("bootstrap", "permutation"):
        raise ValueError(f"method debe ser 'bootstrap' o 'permutation', llegó {method!r}")
    ordered = _chronological(trades)
    m = len(ordered)
    if m == 0:
        return DrawdownMC(n_trades=0, n_sims=n, method=method, seed=seed, dd_p50=None,
                          dd_p95=None, dd_p99=None, streak_p50=None, streak_p95=None,
                          streak_p99=None)
    r = np.array([t.r for t in ordered], dtype=np.float64)
    if not np.isfinite(r).all():
        raise ValueError("todos los r deben ser finitos")
    loss = np.array([t.pnl_net <= 0 for t in ordered], dtype=bool)
    rng = np.random.default_rng(seed)
    rows = max(1, _MC_CELLS // m)
    dds: list[NDArray[np.float64]] = []
    streaks: list[NDArray[np.int64]] = []
    for start in range(0, n, rows):
        k = min(rows, n - start)
        if method == "bootstrap":
            idx = rng.integers(0, m, size=(k, m))
        else:
            idx = rng.permuted(np.tile(np.arange(m), (k, 1)), axis=1)
        dd, streak = _paths_dd_streak(r[idx], loss[idx])
        dds.append(dd)
        streaks.append(streak)
    dd_all = np.concatenate(dds)
    st_all = np.concatenate(streaks)
    q = [50.0, 95.0, 99.0]
    dd_q = np.percentile(dd_all, q)
    st_q = np.percentile(st_all, q, method="higher")
    return DrawdownMC(
        n_trades=m, n_sims=n, method=method, seed=seed,
        dd_p50=float(dd_q[0]), dd_p95=float(dd_q[1]), dd_p99=float(dd_q[2]),
        streak_p50=int(st_q[0]), streak_p95=int(st_q[1]), streak_p99=int(st_q[2]),
    )


def compute_metrics(trades: Sequence[TradeR], window_days: float) -> Metrics:
    """Compute the metrics of a set of closed trades.

    Parameters
    ----------
    trades : sequence of TradeR
        Filled, closed trades (one source or several combined by weight).
    window_days : float
        Length of the sample window in days; used to annualise the per-trade
        Sharpe with ``sqrt(trades_per_day)``.

    Returns
    -------
    Metrics
        Win rate, Wilson bound, expectancy (R), profit factor, per-trade
        Sharpe, max drawdown of the cumulative R curve, average holding time,
        MAE / MFE, slippage, cost share and t-stat. An empty input returns an
        all-``None`` ``Metrics`` with ``n == 0``.
    """
    if not trades:
        return _EMPTY

    n = len(trades)
    w_total = sum(t.weight for t in trades)
    wins = [t for t in trades if t.pnl_net > 0]
    losses = [t for t in trades if t.pnl_net <= 0]
    w_wins = sum(t.weight for t in wins)

    win_rate = w_wins / w_total if w_total > 0 else None
    wilson = wilson_lower_bound(w_wins, w_total)

    avg_win_r = _wavg([(t.r, t.weight) for t in wins])
    avg_loss_r = _wavg([(abs(t.r), t.weight) for t in losses])
    if win_rate is None:
        expectancy = None
    else:
        expectancy = win_rate * (avg_win_r or 0.0) - (1.0 - win_rate) * (avg_loss_r or 0.0)

    gross_pos = sum(t.pnl_net * t.weight for t in wins)
    gross_neg = sum(abs(t.pnl_net) * t.weight for t in losses)
    profit_factor = (gross_pos / gross_neg) if gross_neg > 0 else None

    mean_r = _wavg([(t.r, t.weight) for t in trades]) or 0.0
    var = _wavg([((t.r - mean_r) ** 2, t.weight) for t in trades])
    std_r = math.sqrt(var * n / (n - 1)) if var is not None and n > 1 else None

    trades_per_day = n / window_days if window_days > 0 else 0.0
    sharpe = (
        mean_r / std_r * math.sqrt(trades_per_day)
        if std_r is not None and std_r > 0.0 and trades_per_day > 0
        else None
    )
    t_stat = (
        mean_r / (std_r / math.sqrt(n)) if std_r is not None and std_r > 0.0 else None
    )

    # Max drawdown of the cumulative R curve (chronological order)
    cum = 0.0
    peak = 0.0
    max_dd = 0.0
    for t in sorted(trades, key=lambda x: _time_key(x.exit_time)):
        cum += t.r
        peak = max(peak, cum)
        max_dd = max(max_dd, peak - cum)

    total_costs = sum(t.costs * t.weight for t in trades)
    total_gross = sum(abs(t.pnl_gross) * t.weight for t in trades)
    cost_share = (total_costs / total_gross) if total_gross > 0 else None

    return Metrics(
        n=n,
        win_rate=win_rate,
        wilson_lb=wilson,
        expectancy_r=expectancy,
        profit_factor=profit_factor,
        sharpe_trade=sharpe,
        max_dd_r=max_dd,
        avg_hold_min=_wavg([(float(t.holding_minutes), t.weight) for t in trades]),
        mae_r=_wavg([(t.mae_r, t.weight) for t in trades if t.mae_r is not None]),
        mfe_r=_wavg([(t.mfe_r, t.weight) for t in trades if t.mfe_r is not None]),
        slippage_bps=_wavg(
            [(t.slippage_bps, t.weight) for t in trades if t.slippage_bps is not None]
        ),
        cost_share=cost_share,
        t_stat=t_stat,
        max_losing_streak=max_losing_streak(trades),
    )
