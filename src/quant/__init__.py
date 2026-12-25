"""Advanced quantitative finance modules: Black-Scholes, CAPM, Monte Carlo, portfolios."""
from __future__ import annotations

from quant.black_scholes import BSResult, bs_greeks, bs_price, implied_vol
from quant.capm import BetaResult, capm_beta, rolling_beta
from quant.monte_carlo import bootstrap_paths, gbm_paths
from quant.portfolio import (
    PortfolioResult,
    max_sharpe_portfolio,
    min_variance_portfolio,
)

__all__ = [
    "BSResult", "bs_greeks", "bs_price", "implied_vol",
    "BetaResult", "capm_beta", "rolling_beta",
    "bootstrap_paths", "gbm_paths",
    "PortfolioResult", "max_sharpe_portfolio", "min_variance_portfolio",
]
