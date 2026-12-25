"""Market structure and price levels (swings, BOS/CHoCH, sweeps, FVG, pivots...).

Causality contract: every index-aligned output at bar ``t`` depends only on
bars ``<= t``. Concepts that need later bars to be confirmed (swings,
fractals, zigzag pivots, FVGs, sweeps...) are published at the CONFIRMATION
bar, and the position (``*_idx``, integer, -1 = none) of the original event
is exposed separately so it can be drawn where it happened. Hence
``f(df[:k])`` equals the first ``k`` rows of ``f(df)`` for every aligned
function. Zone tables (FVG, order blocks) are prefix-stable except for
``filled_at``, which is evaluated up to the last available bar.
"""
from __future__ import annotations

from structure.fibonacci import (
    fib_extensions,
    fib_levels_last_swing,
    fib_retracement,
)
from structure.fvg import fair_value_gaps, fvg_zones
from structure.liquidity import (
    equal_highs,
    equal_lows,
    liquidity_sweep,
    sweep_levels,
)
from structure.market_structure import market_structure
from structure.order_blocks import order_blocks
from structure.pivots import pivot_points
from structure.ranges import consolidation, inside_range, range_breakout, retest
from structure.round_levels import auto_round_step, nearest_round, round_levels
from structure.sessions import (
    ib_ext,
    initial_balance,
    prev_session_levels,
    session_levels,
)
from structure.sr_levels import nearest_levels, sr_levels, sr_levels_causal
from structure.swings import fractals, last_swing_levels, swing_points
from structure.types import NearestLevels, RoundStep
from structure.zigzag import zigzag
from structure.zones import active_zones_at

__all__ = [
    "swing_points",
    "last_swing_levels",
    "fractals",
    "zigzag",
    "market_structure",
    "liquidity_sweep",
    "sweep_levels",
    "equal_highs",
    "equal_lows",
    "fair_value_gaps",
    "fvg_zones",
    "active_zones_at",
    "order_blocks",
    "pivot_points",
    "prev_session_levels",
    "session_levels",
    "initial_balance",
    "ib_ext",
    "fib_retracement",
    "fib_extensions",
    "fib_levels_last_swing",
    "sr_levels",
    "sr_levels_causal",
    "nearest_levels",
    "round_levels",
    "auto_round_step",
    "nearest_round",
    "range_breakout",
    "retest",
    "consolidation",
    "inside_range",
    "NearestLevels",
    "RoundStep",
]
