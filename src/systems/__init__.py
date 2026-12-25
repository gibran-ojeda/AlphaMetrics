"""Trading system design: levels, bracket simulation, sizing, metrics and backtesting.

* ``levels`` - ``Levels`` / ``make_levels`` / ``cap_stop`` / ``target_from_rr``.
* ``bracket`` - ``simulate_bracket`` / ``simulate_brackets`` on 1-minute bars.
* ``risk_sizing`` - position size for a fixed risk, R-multiples, break-even maths.
* ``trade_metrics`` - ``TradeR`` / ``Metrics`` / ``compute_metrics``.
* ``opening_range`` / ``chandelier`` - intraday range and trailing stop.
* ``costs`` / ``order_types`` / ``position_sizing`` / ``stop_loss`` / ``backtest`` /
  ``walk_forward`` - the original (non intraday) system utilities.
"""
from __future__ import annotations

from systems.backtest import BacktestResult, backtest_signals
from systems.bracket import (
    BracketResult,
    BracketSignal,
    simulate_bracket,
    simulate_brackets,
)
from systems.chandelier import chandelier_stop
from systems.costs import (
    TransactionCostModel,
    market_impact_sqroot,
    slippage_percentage,
)
from systems.levels import (
    Levels,
    Side,
    cap_stop,
    clamp01,
    make_levels,
    round_to_tick,
    target_from_rr,
)
from systems.opening_range import opening_range
from systems.order_types import FillResult, OrderSimulator
from systems.position_sizing import kelly_continuous, kelly_discrete, position_size
from systems.risk_sizing import (
    PositionSizeResult,
    breakeven_price,
    breakeven_winrate,
    fees_in_r,
    min_rr_for_winrate,
    partial_targets,
    position_size_for_risk,
    r_multiple,
    rr_ratio,
)
from systems.stop_loss import StopResult, atr_stop, fixed_stop, trailing_stop
from systems.trade_metrics import (
    Metrics,
    TradeR,
    compute_metrics,
    wilson_lower_bound,
)
from systems.walk_forward import expanding_walk_forward, rolling_walk_forward

__all__ = [
    "BacktestResult", "backtest_signals",
    "BracketResult", "BracketSignal", "simulate_bracket", "simulate_brackets",
    "chandelier_stop",
    "TransactionCostModel", "market_impact_sqroot", "slippage_percentage",
    "Levels", "Side", "cap_stop", "clamp01", "make_levels", "round_to_tick", "target_from_rr",
    "opening_range",
    "FillResult", "OrderSimulator",
    "kelly_continuous", "kelly_discrete", "position_size",
    "PositionSizeResult", "breakeven_price", "breakeven_winrate", "fees_in_r",
    "min_rr_for_winrate", "partial_targets", "position_size_for_risk", "r_multiple", "rr_ratio",
    "StopResult", "atr_stop", "fixed_stop", "trailing_stop",
    "Metrics", "TradeR", "compute_metrics", "wilson_lower_bound",
    "expanding_walk_forward", "rolling_walk_forward",
]
