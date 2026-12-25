"""Trend and momentum indicators."""
from trend.sma import sma
from trend.ema import ema
from trend.rsi import rsi
from trend.macd import macd
from trend.stochastic import stochastic, stochastic_fast
from trend.ichimoku import ichimoku
from trend.donchian import donchian
from trend.moving_averages import dema, hma, tema, vwma, wma, zlema
from trend.kama import kama
from trend.ribbon import ma_cross, ma_ribbon, ribbon_state, ribbon_width
from trend.supertrend import supertrend
from trend.psar import psar
from trend.linreg import linreg, linreg_channel
from trend.aroon import aroon
from trend.vortex import vortex
from trend.slope import trend_slope_normalized
from trend.types import (
    AroonResult,
    LinRegChannelResult,
    LinRegResult,
    PsarResult,
    SuperTrendResult,
    VortexResult,
)

__all__ = [
    "sma", "ema", "rsi", "macd", "stochastic", "stochastic_fast", "ichimoku", "donchian",
    "wma", "hma", "dema", "tema", "vwma", "zlema", "kama",
    "ma_ribbon", "ribbon_state", "ribbon_width", "ma_cross",
    "supertrend", "psar", "linreg", "linreg_channel", "aroon", "vortex",
    "trend_slope_normalized",
    "SuperTrendResult", "PsarResult", "LinRegResult", "LinRegChannelResult",
    "AroonResult", "VortexResult",
]
