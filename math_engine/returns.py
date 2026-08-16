"""Return calculations: simple, log, excess."""
from __future__ import annotations

import numpy as np
import pandas as pd


def simple_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Period-over-period simple returns: r_t = P_t / P_{t-1} - 1."""
    if prices is None or prices.empty:
        return pd.DataFrame()
    out = prices.pct_change()
    return out.dropna(how="all")


def log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Log returns: r_t = ln(P_t / P_{t-1})."""
    if prices is None or prices.empty:
        return pd.DataFrame()
    out = np.log(prices / prices.shift(1))
    return out.dropna(how="all")


def excess_returns(
    returns: pd.DataFrame,
    risk_free_annual: float,
    periods_per_year: int = 252,
) -> pd.DataFrame:
    """Subtract the per-period risk-free rate from returns."""
    rf_per_period = risk_free_annual / periods_per_year
    return returns.sub(rf_per_period, axis=0)
