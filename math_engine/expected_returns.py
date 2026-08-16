"""Expected return estimation: historical mean, CAPM, implied equilibrium, BL prior."""
from __future__ import annotations

import numpy as np
import pandas as pd


def historical_mean_return(returns: pd.DataFrame, annualize: bool = True) -> pd.Series:
    """Sample mean of returns, annualized by x252."""
    if returns is None or returns.empty:
        return pd.Series(dtype=float)
    mu = returns.mean()
    return mu * 252 if annualize else mu


def capm_return(
    returns: pd.DataFrame,
    benchmark_returns: pd.Series,
    risk_free_annual: float = 0.0,
) -> pd.Series:
    """Estimate expected returns via CAPM: E[R_i] = Rf + beta_i * (E[R_m] - Rf)."""
    if returns is None or returns.empty or benchmark_returns is None:
        return historical_mean_return(returns)
    aligned = returns.dropna().join(benchmark_returns.rename("mkt").dropna(), how="inner")
    if aligned.empty:
        return historical_mean_return(returns)
    rf_p = risk_free_annual / 252
    excess = aligned.drop(columns=["mkt"]).sub(rf_p, axis=0)
    mkt_excess = aligned["mkt"] - rf_p
    # beta = cov(R_i, R_m) / var(R_m)
    var_m = mkt_excess.var()
    betas = excess.apply(lambda c: c.cov(mkt_excess) / var_m if var_m > 0 else 0.0)
    mkt_premium_annual = mkt_excess.mean() * 252
    expected = risk_free_annual + betas * mkt_premium_annual
    return expected


def implied_equilibrium_return(
    weights: pd.Series | np.ndarray,
    cov: pd.DataFrame,
    risk_aversion: float = 2.5,
) -> pd.Series:
    """Black-Litterman implied equilibrium returns: pi = delta * Sigma * w_mkt.

    `weights` is the market-cap (or prior) portfolio. `cov` is annualized.
    `risk_aversion` delta is typically 2-3 for equities.
    """
    if isinstance(weights, np.ndarray):
        weights = pd.Series(weights, index=cov.index)
    weights = weights.reindex(cov.index).fillna(0.0)
    pi = risk_aversion * (cov.values @ weights.values)
    return pd.Series(pi, index=cov.index)


def black_litterman_prior(
    weights: pd.Series,
    cov: pd.DataFrame,
    risk_aversion: float = 2.5,
) -> pd.Series:
    """Convenience alias for `implied_equilibrium_return`."""
    return implied_equilibrium_return(weights, cov, risk_aversion)
