"""Maker / taker cost model and the economics of a trade plan, all in R.

A plan (side, entry, stop, target, entry order kind) is judged on what it nets
AFTER costs, because with tight intraday stops the fees can be of the same
order as the risk itself. Each leg pays:

- ``market`` or ``stop`` order (crosses the spread, taker): ``fee_bps_taker +
  slippage_bps`` of the leg price;
- ``limit`` order (rests in the book, maker): ``fee_bps_maker`` (no slippage:
  a limit fills at its price or better).

The entry leg pays according to the entry order. The exit leg pays taker +
slippage when the stop (a stop-market order) or a time exit fires, and maker
when the target (a resting limit) fills.

Definitions (``risk = |entry - stop|``, ``reward = |target - entry|``)::

    rr                 = reward / risk                            (gross)
    cost_loss_r        = (entry_leg_bps * entry + exit_taker_bps * stop) / 1e4 / risk
    cost_win_r         = (entry_leg_bps * entry + exit_maker_bps * target) / 1e4 / risk
    win_r_net          = rr - cost_win_r
    loss_r_net         = -(1 + cost_loss_r)
    rr_net             = win_r_net / (1 + cost_loss_r)
    breakeven_winrate  = (1 + cost_loss_r) / (win_r_net + 1 + cost_loss_r)

With equal costs on both outcomes ``breakeven_winrate`` reduces to the classic
``p* = (1 + c) / (rr + 1)``. ``cost_r`` (reported) is ``cost_loss_r``: the
conservative round trip, entry plus a stop-out at market.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

OrderKind = Literal["market", "limit", "stop"]
ExitKind = Literal["stop", "target", "time", "session"]
Side = Literal["long", "short"]

_BPS = 1e-4


@dataclass(frozen=True)
class CostModel:
    """Per-leg costs in basis points of the leg price.

    Attributes
    ----------
    fee_bps_taker : float, default 5.0
        Taker fee (Binance USDT-M VIP 0: 0.05 %).
    fee_bps_maker : float, default 2.0
        Maker fee (Binance USDT-M VIP 0: 0.02 %). May be negative (rebate).
    slippage_bps : float, default 1.0
        Assumed slippage on every taker leg (market / stop orders).
    """

    fee_bps_taker: float = 5.0
    fee_bps_maker: float = 2.0
    slippage_bps: float = 1.0

    def __post_init__(self) -> None:
        for name in ("fee_bps_taker", "fee_bps_maker", "slippage_bps"):
            value = getattr(self, name)
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite, got {value}")
        if self.fee_bps_taker < 0 or self.slippage_bps < 0:
            raise ValueError("fee_bps_taker and slippage_bps must be non-negative")

    def entry_bps(self, order: OrderKind) -> float:
        """Cost of the entry leg in bps for the given order kind.

        Raises
        ------
        ValueError
            On an unknown order kind.
        """
        if order in ("market", "stop"):
            return self.fee_bps_taker + self.slippage_bps
        if order == "limit":
            return self.fee_bps_maker
        raise ValueError(f"order must be 'market', 'limit' or 'stop', got {order!r}")

    def exit_bps(self, reason: ExitKind) -> float:
        """Cost of the exit leg in bps: maker at the target, taker otherwise.

        Raises
        ------
        ValueError
            On an unknown exit kind.
        """
        if reason == "target":
            return self.fee_bps_maker
        if reason in ("stop", "time", "session"):
            return self.fee_bps_taker + self.slippage_bps
        raise ValueError(f"unknown exit reason {reason!r}")


@dataclass(frozen=True)
class TradeEconomics:
    """Economics of a plan before it is taken (see module docstring).

    Attributes
    ----------
    risk : float
        ``|entry - stop|`` in price units (1R).
    risk_pct : float
        ``risk / entry`` in PERCENT (``0.25`` = 0.25 %).
    reward : float
        ``|target - entry|`` in price units.
    rr : float
        Gross reward-to-risk.
    cost_r : float
        Round-trip cost of a stopped-out trade, in R (``cost_loss_r``).
    cost_win_r : float
        Round-trip cost of a trade that reaches the target, in R.
    win_r_net : float
        Net result at the target, in R.
    loss_r_net : float
        Net result at the stop, in R (``<= -1``).
    rr_net : float
        ``win_r_net / |loss_r_net|``: net reward-to-risk.
    breakeven_winrate : float
        Win rate (fraction) that makes the expectancy zero; ``1.0`` when the
        target does not even cover its costs.
    """

    risk: float
    risk_pct: float
    reward: float
    rr: float
    cost_r: float
    cost_win_r: float
    win_r_net: float
    loss_r_net: float
    rr_net: float
    breakeven_winrate: float


def trade_economics(
    side: Side,
    entry: float,
    stop: float,
    target: float,
    entry_order: OrderKind,
    costs: CostModel,
) -> TradeEconomics:
    """Gross and net reward-to-risk, cost in R and breakeven win rate of a plan.

    Parameters
    ----------
    side : {"long", "short"}
        Trade direction.
    entry, stop, target : float
        Plan prices; long needs ``stop < entry < target``, short the reverse.
    entry_order : {"market", "limit", "stop"}
        Order kind of the entry leg (decides taker or maker cost).
    costs : CostModel
        Fees and slippage.

    Returns
    -------
    TradeEconomics

    Raises
    ------
    ValueError
        If a price is not finite / positive or the levels are not on the
        correct side of the entry for ``side``.
    """
    for value, name in ((entry, "entry"), (stop, "stop"), (target, "target")):
        if not (math.isfinite(value) and value > 0):
            raise ValueError(f"{name} must be a positive finite price, got {value}")
    if side == "long":
        ok = stop < entry < target
    elif side == "short":
        ok = target < entry < stop
    else:
        raise ValueError(f"side must be 'long' or 'short', got {side!r}")
    if not ok:
        raise ValueError(f"levels not coherent for a {side}: stop={stop} entry={entry} "
                         f"target={target}")
    risk = abs(entry - stop)
    reward = abs(target - entry)
    entry_cost = costs.entry_bps(entry_order) * _BPS * entry
    cost_loss_r = (entry_cost + costs.exit_bps("stop") * _BPS * stop) / risk
    cost_win_r = (entry_cost + costs.exit_bps("target") * _BPS * target) / risk
    rr = reward / risk
    win_r_net = rr - cost_win_r
    loss_abs = 1.0 + cost_loss_r
    breakeven = loss_abs / (win_r_net + loss_abs) if win_r_net > 0 else 1.0
    return TradeEconomics(
        risk=risk,
        risk_pct=risk / entry * 100.0,
        reward=reward,
        rr=rr,
        cost_r=cost_loss_r,
        cost_win_r=cost_win_r,
        win_r_net=win_r_net,
        loss_r_net=-loss_abs,
        rr_net=win_r_net / loss_abs,
        breakeven_winrate=breakeven,
    )


def realized_r(
    side: Side,
    entry_fill: float,
    exit_fill: float,
    stop: float,
    entry_order: OrderKind,
    exit_reason: ExitKind,
    costs: CostModel,
) -> tuple[float, float]:
    """Gross and net R of a filled trade under the maker / taker model.

    Parameters
    ----------
    side : {"long", "short"}
        Trade direction.
    entry_fill, exit_fill : float
        Actual fill prices.
    stop : float
        Initial stop; ``1R = |entry_fill - stop|``.
    entry_order : {"market", "limit", "stop"}
        Order kind of the entry.
    exit_reason : {"stop", "target", "time", "session"}
        How the trade was closed (decides the exit leg cost).
    costs : CostModel
        Fees and slippage.

    Returns
    -------
    tuple of float
        ``(r_gross, r_net)``; both NaN when ``entry_fill == stop``.

    Raises
    ------
    ValueError
        On an invalid side, order kind or exit reason.
    """
    if side not in ("long", "short"):
        raise ValueError(f"side must be 'long' or 'short', got {side!r}")
    direction = 1.0 if side == "long" else -1.0
    risk = abs(entry_fill - stop)
    cost = (costs.entry_bps(entry_order) * entry_fill
            + costs.exit_bps(exit_reason) * exit_fill) * _BPS
    if not (risk > 0):
        return float("nan"), float("nan")
    move = (exit_fill - entry_fill) * direction
    return move / risk, (move - cost) / risk


__all__ = [
    "CostModel",
    "ExitKind",
    "OrderKind",
    "TradeEconomics",
    "realized_r",
    "trade_economics",
]
