"""Top-level convenience namespace of AlphaMetrics.

The library uses a flat layout: every subpackage (``core``, ``trend``, ``volatility``, ...)
is a top-level importable package, e.g. ``from trend.sma import sma``. This package
re-exports every public function of every subpackage, so
``from alphametrics import atr, swing_points, simulate_bracket`` works too. The
subpackages themselves are reachable as attributes (``alphametrics.momentum`` is the
top-level ``momentum`` package).

Subpackages
-----------
``core``        validation, smoothing and shared result dataclasses
``stats``       returns, rolling z-score, half-life
``trend``       SMA/EMA/WMA/HMA/DEMA/TEMA/VWMA/ZLEMA/KAMA, MACD, RSI, stochastic, Ichimoku,
                Donchian, MA ribbon, SuperTrend, PSAR, linear regression, Aroon, Vortex
``momentum``    PPO, TRIX, TSI, ROC, CMO, CCI, MFI, Williams %R, Awesome / Accelerator,
                Stoch RSI, Connors RSI, Fisher, Ultimate, crosses, divergence
``volatility``  Bollinger, ATR / NATR / ATR bands & percentile, ADX, Keltner, VWAP and VWAP
                bands, OBV, ADL, range estimators, squeeze, choppiness, regime, ...
``volume``      delta / CVD, RVOL, volume spike, CMF, Force Index, EOM, anchored VWAP,
                volume profile (session / previous session / nodes)
``structure``   swings, fractals, zigzag, market structure (BOS/CHoCH), liquidity sweeps,
                equal highs / lows, FVG, order blocks, pivots, session levels, initial
                balance, Fibonacci, S/R levels, round numbers, ranges, retests
``candles``     candle anatomy and patterns (engulfing, doji, hammer, stars, ...)
``sessions``    session anchors (day / week / month / named sessions) and killzones
``intraday``    OHLCV resampling, HTF alignment, gap detection, timeframe maths
``systems``     levels, bracket simulation, risk sizing, trade metrics, opening range,
                chandelier stop, costs, backtest, walk-forward
``risk``        Sharpe, Sortino, drawdown, VaR, CVaR
``quant``       Black-Scholes, CAPM beta, Monte Carlo paths, portfolio optimisation
``strategies``  strategy contract, registry, runner and a library of intraday strategies
                (not re-exported here: use ``from strategies import ...``)

Name policy
-----------
No two subpackages export the same name. Two names are deliberately NOT re-exported at
the top level and must be used through their subpackage: ``momentum.momentum`` (the
top-level attribute ``alphametrics.momentum`` is the subpackage) and ``systems.Side``
(a generic ``Literal["long", "short"]`` alias).
"""
from __future__ import annotations

__version__ = "0.2.0"

import candles, core, intraday, momentum, quant, risk, sessions, stats  # noqa: E401,F401
import structure, systems, trend, volatility, volume  # noqa: E401,F401

from core import (
    validate_ohlcv,
    validate_period,
    validate_series,
    wilder_smooth,
    ema_smooth,
    ADXResult,
    BollingerResult,
    DonchianResult,
    DrawdownResult,
    IchimokuResult,
    KeltnerResult,
    MACDResult,
    StochasticResult,
    VwapBandsResult,
)
from stats import (
    log_returns,
    simple_returns,
    rolling_zscore,
    half_life,
)
from trend import (
    sma,
    ema,
    rsi,
    macd,
    stochastic,
    stochastic_fast,
    ichimoku,
    donchian,
    wma,
    hma,
    dema,
    tema,
    vwma,
    zlema,
    kama,
    ma_ribbon,
    ribbon_state,
    ribbon_width,
    ma_cross,
    supertrend,
    psar,
    linreg,
    linreg_channel,
    aroon,
    vortex,
    trend_slope_normalized,
    SuperTrendResult,
    PsarResult,
    LinRegResult,
    LinRegChannelResult,
    AroonResult,
    VortexResult,
)
from momentum import (
    ConnorsRsiResult,
    FisherResult,
    PpoResult,
    StochRsiResult,
    TrixResult,
    TsiResult,
    accelerator_oscillator,
    awesome_oscillator,
    cci,
    cmo,
    connors_rsi,
    crossover,
    crossunder,
    divergence,
    fisher_transform,
    mfi,
    percent_rank,
    ppo,
    roc,
    rsi_streak,
    stoch_rsi,
    threshold_cross,
    trix,
    tsi,
    ultimate_oscillator,
    updown_streak,
    williams_r,
)
from volatility import (
    bollinger_bands,
    true_range,
    atr,
    adx,
    keltner,
    vwap,
    vwap_bands,
    obv,
    adl,
    atr_bands,
    atr_percentile,
    bollinger_bandwidth_percentile,
    choppiness_index,
    efficiency_ratio,
    garman_klass,
    narrow_range,
    natr,
    parkinson,
    periods_per_year_for,
    range_expansion,
    realized_volatility,
    rogers_satchell,
    squeeze,
    ulcer_index,
    volatility_regime,
    yang_zhang,
    AtrBandsResult,
    SqueezeResult,
)
from volume import (
    volume_delta,
    delta_ratio,
    cvd,
    delta_divergence_bars,
    rvol,
    rvol_simple,
    volume_spike,
    cmf,
    force_index,
    ease_of_movement,
    anchored_vwap,
    anchored_vwap_from,
    volume_profile,
    session_volume_profile,
    prev_session_profile,
    high_volume_nodes,
    low_volume_nodes,
    VolumeProfileResult,
)
from structure import (
    swing_points,
    last_swing_levels,
    fractals,
    zigzag,
    market_structure,
    liquidity_sweep,
    sweep_levels,
    equal_highs,
    equal_lows,
    fair_value_gaps,
    fvg_zones,
    active_zones_at,
    order_blocks,
    pivot_points,
    prev_session_levels,
    session_levels,
    initial_balance,
    ib_ext,
    fib_retracement,
    fib_extensions,
    fib_levels_last_swing,
    sr_levels,
    sr_levels_causal,
    nearest_levels,
    round_levels,
    auto_round_step,
    nearest_round,
    range_breakout,
    retest,
    consolidation,
    inside_range,
    NearestLevels,
    RoundStep,
)
from candles import (
    body,
    body_ratio,
    candle_range,
    consecutive_candles,
    doji,
    engulfing,
    evening_star,
    hammer,
    heikin_ashi,
    inside_bar,
    lower_wick,
    marubozu,
    momentum_candle,
    morning_star,
    outside_bar,
    pin_bar,
    shooting_star,
    three_crows,
    three_soldiers,
    tweezer,
    upper_wick,
)
from sessions import (
    KILLZONES,
    SESSIONS,
    SessionSpec,
    anchor_from_times,
    bars_since_anchor,
    day_anchor,
    get_session,
    in_session_minutes,
    is_weekend,
    month_anchor,
    session_anchor,
    session_id,
    session_mask,
    session_overlap,
    week_anchor,
)
from intraday import (
    EXTENDED_TF_MINUTES,
    TF_MINUTES,
    Gap,
    align_htf,
    bars_per_day,
    find_gaps,
    infer_base_minutes,
    is_flat_bar,
    minutes_to_tf,
    periods_per_year,
    resample_ohlcv,
    tf_to_minutes,
)
from systems import (
    BacktestResult,
    backtest_signals,
    BracketResult,
    BracketSignal,
    simulate_bracket,
    simulate_brackets,
    chandelier_stop,
    TransactionCostModel,
    market_impact_sqroot,
    slippage_percentage,
    Levels,
    cap_stop,
    clamp01,
    make_levels,
    round_to_tick,
    target_from_rr,
    opening_range,
    FillResult,
    OrderSimulator,
    kelly_continuous,
    kelly_discrete,
    position_size,
    PositionSizeResult,
    breakeven_price,
    breakeven_winrate,
    fees_in_r,
    min_rr_for_winrate,
    partial_targets,
    position_size_for_risk,
    r_multiple,
    rr_ratio,
    StopResult,
    atr_stop,
    fixed_stop,
    trailing_stop,
    Metrics,
    TradeR,
    compute_metrics,
    wilson_lower_bound,
    expanding_walk_forward,
    rolling_walk_forward,
)
from risk import (
    sharpe_ratio,
    sortino_ratio,
    max_drawdown,
    var_historical,
    var_parametric,
    var_monte_carlo,
    cvar_historical,
    cvar_parametric,
)
from quant import (
    BSResult,
    bs_greeks,
    bs_price,
    implied_vol,
    BetaResult,
    capm_beta,
    rolling_beta,
    bootstrap_paths,
    gbm_paths,
    PortfolioResult,
    max_sharpe_portfolio,
    min_variance_portfolio,
)

__all__ = [
    # core: validation, smoothing and shared result types
    "validate_ohlcv", "validate_period", "validate_series", "wilder_smooth", "ema_smooth",
    "ADXResult", "BollingerResult", "DonchianResult", "DrawdownResult", "IchimokuResult",
    "KeltnerResult", "MACDResult", "StochasticResult", "VwapBandsResult",
    # stats: returns, z-score, half-life
    "log_returns", "simple_returns", "rolling_zscore", "half_life",
    # trend: moving averages, MACD, stochastic, Ichimoku, Donchian, SuperTrend, PSAR, ...
    "sma", "ema", "rsi", "macd", "stochastic", "stochastic_fast", "ichimoku", "donchian",
    "wma", "hma", "dema", "tema", "vwma", "zlema", "kama", "ma_ribbon", "ribbon_state",
    "ribbon_width", "ma_cross", "supertrend", "psar", "linreg", "linreg_channel", "aroon",
    "vortex", "trend_slope_normalized", "SuperTrendResult", "PsarResult", "LinRegResult",
    "LinRegChannelResult", "AroonResult", "VortexResult",
    # momentum: oscillators, crosses, divergences
    "ConnorsRsiResult", "FisherResult", "PpoResult", "StochRsiResult", "TrixResult",
    "TsiResult", "accelerator_oscillator", "awesome_oscillator", "cci", "cmo", "connors_rsi",
    "crossover", "crossunder", "divergence", "fisher_transform", "mfi", "percent_rank",
    "ppo", "roc", "rsi_streak", "stoch_rsi", "threshold_cross", "trix", "tsi",
    "ultimate_oscillator", "updown_streak", "williams_r",
    # volatility: Bollinger, ATR, ADX, Keltner, VWAP bands, range estimators, squeeze, ...
    "bollinger_bands", "true_range", "atr", "adx", "keltner", "vwap", "vwap_bands", "obv",
    "adl", "atr_bands", "atr_percentile", "bollinger_bandwidth_percentile",
    "choppiness_index", "efficiency_ratio", "garman_klass", "narrow_range", "natr",
    "parkinson", "periods_per_year_for", "range_expansion", "realized_volatility",
    "rogers_satchell", "squeeze", "ulcer_index", "volatility_regime", "yang_zhang",
    "AtrBandsResult", "SqueezeResult",
    # volume: delta / CVD, RVOL, flow, anchored VWAP, volume profile
    "volume_delta", "delta_ratio", "cvd", "delta_divergence_bars", "rvol", "rvol_simple",
    "volume_spike", "cmf", "force_index", "ease_of_movement", "anchored_vwap",
    "anchored_vwap_from", "volume_profile", "session_volume_profile", "prev_session_profile",
    "high_volume_nodes", "low_volume_nodes", "VolumeProfileResult",
    # structure: swings, market structure, liquidity, FVG, levels, Fibonacci, ranges
    "swing_points", "last_swing_levels", "fractals", "zigzag", "market_structure",
    "liquidity_sweep", "sweep_levels", "equal_highs", "equal_lows", "fair_value_gaps", "fvg_zones",
    "active_zones_at", "order_blocks", "pivot_points", "prev_session_levels",
    "session_levels", "initial_balance", "ib_ext", "fib_retracement", "fib_extensions",
    "fib_levels_last_swing", "sr_levels", "sr_levels_causal", "nearest_levels", "round_levels",
    "auto_round_step", "nearest_round", "range_breakout", "retest", "consolidation",
    "inside_range", "NearestLevels", "RoundStep",
    # candles: candle anatomy and patterns
    "body", "body_ratio", "candle_range", "consecutive_candles", "doji", "engulfing",
    "evening_star", "hammer", "heikin_ashi", "inside_bar", "lower_wick", "marubozu",
    "momentum_candle", "morning_star", "outside_bar", "pin_bar", "shooting_star",
    "three_crows", "three_soldiers", "tweezer", "upper_wick",
    # sessions: session anchors and windows
    "KILLZONES", "SESSIONS", "SessionSpec", "anchor_from_times", "bars_since_anchor",
    "day_anchor", "get_session", "in_session_minutes", "is_weekend", "month_anchor",
    "session_anchor", "session_id", "session_mask", "session_overlap", "week_anchor",
    # intraday: resampling, HTF alignment, gaps, timeframe maths
    "EXTENDED_TF_MINUTES", "TF_MINUTES", "Gap", "align_htf", "bars_per_day", "find_gaps",
    "infer_base_minutes", "is_flat_bar", "minutes_to_tf", "periods_per_year", "resample_ohlcv",
    "tf_to_minutes",
    # systems: levels, bracket simulation, sizing, trade metrics, backtest
    "BacktestResult", "backtest_signals", "BracketResult", "BracketSignal",
    "simulate_bracket", "simulate_brackets", "chandelier_stop", "TransactionCostModel",
    "market_impact_sqroot", "slippage_percentage", "Levels", "cap_stop", "clamp01",
    "make_levels", "round_to_tick", "target_from_rr", "opening_range", "FillResult",
    "OrderSimulator", "kelly_continuous", "kelly_discrete", "position_size",
    "PositionSizeResult", "breakeven_price", "breakeven_winrate", "fees_in_r",
    "min_rr_for_winrate", "partial_targets", "position_size_for_risk", "r_multiple",
    "rr_ratio", "StopResult", "atr_stop", "fixed_stop", "trailing_stop", "Metrics", "TradeR",
    "compute_metrics", "wilson_lower_bound", "expanding_walk_forward",
    "rolling_walk_forward",
    # risk: Sharpe, Sortino, drawdown, VaR, CVaR
    "sharpe_ratio", "sortino_ratio", "max_drawdown", "var_historical", "var_parametric",
    "var_monte_carlo", "cvar_historical", "cvar_parametric",
    # quant: Black-Scholes, CAPM, Monte Carlo, portfolios
    "BSResult", "bs_greeks", "bs_price", "implied_vol", "BetaResult", "capm_beta",
    "rolling_beta", "bootstrap_paths", "gbm_paths", "PortfolioResult",
    "max_sharpe_portfolio", "min_variance_portfolio",
]
