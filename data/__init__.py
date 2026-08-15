"""Data layer for the Portfolio Optimizer.

Real-time and historical data ONLY. No synthetic or hypothetical data sources.
If data is missing, the function raises a clear error.
"""

from .adapters import (
    INDIA_RISK_FREE_FALLBACK,
    classify_asset,
    fetch_fx_rate,
    fetch_fred_series,
    fetch_fundamentals_alpha_vantage,
    fetch_prices,
    fetch_prices_alpha_vantage,
    fetch_risk_free_rate,
    normalize_ticker,
)
from .cache import cache_path, read_cache, write_cache

__all__ = [
    "fetch_prices",
    "fetch_prices_alpha_vantage",
    "fetch_fundamentals_alpha_vantage",
    "fetch_fred_series",
    "fetch_risk_free_rate",
    "fetch_fx_rate",
    "normalize_ticker",
    "classify_asset",
    "INDIA_RISK_FREE_FALLBACK",
    "cache_path",
    "read_cache",
    "write_cache",
]
