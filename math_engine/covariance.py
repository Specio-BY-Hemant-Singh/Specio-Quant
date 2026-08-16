"""Covariance matrix estimation: sample, Ledoit-Wolf shrinkage, EWMA."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf


def sample_cov(returns: pd.DataFrame) -> pd.DataFrame:
    """Standard sample covariance (annualized)."""
    if returns is None or returns.empty:
        return pd.DataFrame()
    return returns.cov() * 252


def ledoit_wolf_cov(returns: pd.DataFrame) -> pd.DataFrame:
    """Ledoit-Wolf shrinkage covariance (annualized).

    Best for small N or noisy samples. This is the default for the
    MVP because it almost always improves out-of-sample performance.
    """
    if returns is None or returns.empty or returns.shape[0] < 2:
        return sample_cov(returns)
    lw = LedoitWolf().fit(returns.dropna().values)
    cov = pd.DataFrame(lw.covariance_, index=returns.columns, columns=returns.columns)
    return cov * 252


def ewma_cov(
    returns: pd.DataFrame,
    halflife: int = 60,
    min_periods: int = 30,
) -> pd.DataFrame:
    """Exponentially-weighted moving-average covariance (annualized).

    halflife: number of periods for the weight to halve.
    Use shorter halflife (~30) for risk management, longer (~120) for
    long-term allocation.
    """
    if returns is None or returns.empty or returns.shape[0] < 2:
        return sample_cov(returns)
    ewm = returns.ewm(halflife=halflife, min_periods=min_periods).cov()
    # ewm.cov returns a MultiIndex DataFrame; grab the last row
    last_date = ewm.index.get_level_values(0).max()
    cov = ewm.loc[last_date]
    cov = cov.reindex(index=returns.columns, columns=returns.columns)
    return cov * 252


def annualized_cov(
    returns: pd.DataFrame,
    method: str = "ledoit_wolf",
    **kwargs,
) -> pd.DataFrame:
    """Convenience selector."""
    if method == "sample":
        return sample_cov(returns)
    if method == "ledoit_wolf":
        return ledoit_wolf_cov(returns)
    if method == "ewma":
        return ewma_cov(returns, **kwargs)
    raise ValueError(f"Unknown covariance method: {method}")
