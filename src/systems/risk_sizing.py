"""Per-trade risk: position size from a stop, R-multiples, fees in R, breakeven.

Everything is expressed in "R", the initial risk of a trade
(``|entry - stop|`` per unit). Complements :mod:`systems.position_sizing`
(Kelly, portfolio-level fraction): this module answers "how many units do I
buy so that being stopped out costs ``risk_pct`` of equity?".

Conventions: ``risk_pct`` and win rates are FRACTIONS (``0.01`` = 1 %); fees are
in basis points (``1 bp = 0.01 %``) of traded notional; ``side`` is ``"long"``
or ``"short"`` (``"buy"``/``"sell"``/``+1``/``-1`` also accepted).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

_BPS = 1e-4
_STEP_EPS = 1e-9


@dataclass(frozen=True)
class PositionSizeResult:
    """Outcome of :func:`position_size_for_risk`.

    Attributes
    ----------
    qty : float
        Order quantity in base units (contracts if ``contract_size`` is 1). 0 when
        the trade cannot be taken; see ``reason``.
    notional : float
        ``qty * entry * contract_size`` in quote currency.
    risk_amount : float
        Loss if the stop is hit, ``qty * |entry - stop| * contract_size`` (fees
        and slippage excluded). Never above ``equity * risk_pct``.
    leverage_used : float
        ``notional / equity``.
    risk_target : float
        The requested risk, ``equity * risk_pct``.
    capped_by_leverage : bool
        True if ``max_leverage`` reduced the size.
    reason : str or None
        ``None`` when ``qty > 0``; else ``"below_step"``, ``"below_min_qty"`` or
        ``"below_min_notional"``.
    """

    qty: float
    notional: float
    risk_amount: float
    leverage_used: float
    risk_target: float
    capped_by_leverage: bool
    reason: str | None


def position_size_for_risk(
    equity: float,
    risk_pct: float,
    entry: float,
    stop: float,
    *,
    contract_size: float = 1.0,
    step_size: float | None = None,
    min_qty: float | None = None,
    max_leverage: float | None = None,
    min_notional: float | None = None,
) -> PositionSizeResult:
    """Size a position so that hitting the stop loses ``risk_pct`` of equity.

    Parameters
    ----------
    equity : float
        Account equity in quote currency (> 0).
    risk_pct : float
        Fraction of equity risked, in ``(0, 1]`` (``0.01`` = 1 %).
    entry, stop : float
        Entry and stop prices (> 0, different). Works for longs (stop below)
        and shorts (stop above).
    contract_size : float, default 1.0
        Base units per contract (quantity multiplier of the PnL).
    step_size : float, optional
        Quantity increment; the size is rounded DOWN to a multiple of it.
    min_qty : float, optional
        Minimum order quantity; below it the result has ``qty == 0``.
    max_leverage : float, optional
        Cap on ``notional / equity``.
    min_notional : float, optional
        Minimum order notional (exchange filter); below it ``qty == 0``.

    Returns
    -------
    PositionSizeResult

    Raises
    ------
    ValueError
        On non-finite or out-of-range inputs, or ``stop == entry``.

    Notes
    -----
    ``qty_raw = equity * risk_pct / (|entry - stop| * contract_size)``, then
    capped by ``equity * max_leverage / (entry * contract_size)`` and floored to
    ``step_size``. Flooring guarantees ``risk_amount <= equity * risk_pct``.
    """
    _positive(equity, "equity")
    _positive(entry, "entry")
    _positive(stop, "stop")
    _positive(contract_size, "contract_size")
    if not (math.isfinite(risk_pct) and 0 < risk_pct <= 1):
        raise ValueError(f"risk_pct must be in (0, 1], got {risk_pct}")
    if entry == stop:
        raise ValueError("stop must differ from entry")
    for value, name in (
        (step_size, "step_size"),
        (max_leverage, "max_leverage"),
    ):
        if value is not None:
            _positive(value, name)
    for value, name in ((min_qty, "min_qty"), (min_notional, "min_notional")):
        if value is not None and not (math.isfinite(value) and value >= 0):
            raise ValueError(f"{name} must be a non-negative finite number, got {value}")

    risk_target = equity * risk_pct
    unit_risk = abs(entry - stop) * contract_size
    qty = risk_target / unit_risk
    capped = False
    if max_leverage is not None:
        cap = equity * max_leverage / (entry * contract_size)
        if qty > cap:
            qty, capped = cap, True
    if step_size is not None:
        qty = round(math.floor(qty / step_size + _STEP_EPS) * step_size, 12)

    reason: str | None = None
    if qty <= 0:
        reason = "below_step"
    elif min_qty is not None and qty < min_qty - 1e-12:
        reason = "below_min_qty"
    elif min_notional is not None and qty * entry * contract_size < min_notional:
        reason = "below_min_notional"
    if reason is not None:
        return PositionSizeResult(0.0, 0.0, 0.0, 0.0, risk_target, capped, reason)

    notional = qty * entry * contract_size
    return PositionSizeResult(
        qty=qty,
        notional=notional,
        risk_amount=qty * unit_risk,
        leverage_used=notional / equity,
        risk_target=risk_target,
        capped_by_leverage=capped,
        reason=None,
    )


def r_multiple(entry: float, stop: float, price: float, side: str | int) -> float:
    """Result of a trade at ``price`` in units of initial risk.

    ``R = (price - entry) / (entry - stop)`` for longs and
    ``R = (entry - price) / (stop - entry)`` for shorts: ``-1`` at the stop,
    ``+2`` at twice the risk in profit.

    Raises
    ------
    ValueError
        If the stop is not on the losing side of ``entry`` for ``side``.
    """
    direction = _direction(side)
    risk = (entry - stop) * direction
    if not (math.isfinite(risk) and risk > 0):
        raise ValueError("stop must be below entry for longs and above entry for shorts")
    return (price - entry) * direction / risk


def rr_ratio(entry: float, stop: float, target: float) -> float:
    """Reward-to-risk ratio ``(target - entry) / |entry - stop|`` along the trade direction.

    The direction is implied by the stop (stop below entry = long). A target on
    the wrong side of entry gives a negative ratio.

    Raises
    ------
    ValueError
        If ``stop == entry`` or a price is not finite.
    """
    risk = entry - stop
    if not (math.isfinite(risk) and math.isfinite(target) and risk != 0):
        raise ValueError("entry and stop must be finite and different")
    return (target - entry) * math.copysign(1.0, risk) / abs(risk)


def breakeven_price(
    entry: float, side: str | int, fee_bps_entry: float, fee_bps_exit: float
) -> float:
    """Exit price at which the trade nets exactly zero after fees.

    Fees are charged on each fill's own notional. Long: pay ``entry*(1+fe)``,
    receive ``P*(1-fx)`` so ``P = entry*(1+fe)/(1-fx)``. Short: receive
    ``entry*(1-fe)``, pay ``P*(1+fx)`` so ``P = entry*(1-fe)/(1+fx)``.

    Parameters
    ----------
    entry : float
        Fill price of the entry.
    side : {"long", "short"}
    fee_bps_entry, fee_bps_exit : float
        Fees in basis points of notional (negative = maker rebate).
    """
    direction = _direction(side)
    fe, fx = fee_bps_entry * _BPS, fee_bps_exit * _BPS
    if direction > 0:
        return entry * (1.0 + fe) / (1.0 - fx)
    return entry * (1.0 - fe) / (1.0 + fx)


def fees_in_r(entry: float, stop: float, fee_bps_roundtrip: float) -> float:
    """Round-trip fees expressed in R (key in scalping, where the stop is tight).

    ``cost_R = entry * fee_bps_roundtrip / 1e4 / |entry - stop|``, approximating
    the exit notional by the entry notional (exact to first order). Slippage can
    be folded in by adding it to ``fee_bps_roundtrip``.

    Raises
    ------
    ValueError
        If ``stop == entry`` or ``entry <= 0``.
    """
    _positive(entry, "entry")
    risk = abs(entry - stop)
    if not (math.isfinite(risk) and risk > 0):
        raise ValueError("stop must differ from entry")
    return entry * fee_bps_roundtrip * _BPS / risk


def breakeven_winrate(rr: float, cost_r: float = 0.0) -> float:
    """Win rate at which expectancy is zero for a given reward:risk.

    ``E[R] = p * rr - (1 - p) - cost_r = 0  =>  p = (1 + cost_r) / (1 + rr)``.
    ``cost_r`` is the per-trade cost in R paid on winners and losers alike. A
    value above 1 means the setup cannot break even.

    Raises
    ------
    ValueError
        If ``rr <= 0`` or ``cost_r < 0``.
    """
    if not (math.isfinite(rr) and rr > 0):
        raise ValueError(f"rr must be positive, got {rr}")
    _cost(cost_r)
    return (1.0 + cost_r) / (1.0 + rr)


def min_rr_for_winrate(win_rate: float, cost_r: float = 0.0) -> float:
    """Minimum reward:risk needed to break even at a given win rate.

    ``rr = (1 + cost_r) / p - 1`` (inverse of :func:`breakeven_winrate`).

    Raises
    ------
    ValueError
        If ``win_rate`` is not in ``(0, 1]`` or ``cost_r < 0``.
    """
    if not (math.isfinite(win_rate) and 0 < win_rate <= 1):
        raise ValueError(f"win_rate must be in (0, 1], got {win_rate}")
    _cost(cost_r)
    return (1.0 + cost_r) / win_rate - 1.0


def partial_targets(
    entry: float,
    stop: float,
    side: str | int,
    r_levels: Sequence[float] = (1.0, 2.0, 3.0),
) -> tuple[float, ...]:
    """Target prices at the given R multiples.

    ``price = entry + direction * r * |entry - stop|``.

    Raises
    ------
    ValueError
        If the stop is not on the losing side of ``entry`` for ``side``.
    """
    direction = _direction(side)
    risk = (entry - stop) * direction
    if not (math.isfinite(risk) and risk > 0):
        raise ValueError("stop must be below entry for longs and above entry for shorts")
    return tuple(entry + direction * r * risk for r in r_levels)


def _direction(side: str | int) -> int:
    if isinstance(side, str):
        key = side.strip().lower()
        if key in ("long", "buy"):
            return 1
        if key in ("short", "sell"):
            return -1
    elif side in (1, -1):
        return int(side)
    raise ValueError(f"side must be 'long' or 'short', got {side!r}")


def _positive(value: float, name: str) -> None:
    if not (math.isfinite(value) and value > 0):
        raise ValueError(f"{name} must be a positive finite number, got {value}")


def _cost(cost_r: float) -> None:
    if not (math.isfinite(cost_r) and cost_r >= 0):
        raise ValueError(f"cost_r must be a non-negative finite number, got {cost_r}")
