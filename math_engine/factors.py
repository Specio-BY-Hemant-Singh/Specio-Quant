"""Factor analysis: style exposures, sector exposures, factor return regression.

For the MVP we use a simple Barra-lite approach:
- 10 style factors, computed from price/fundamental heuristics
- Sector mapping based on Nifty sector indices
- For MVP, factor exposures are derived from rolling betas vs. proxy ETFs
  rather than full cross-sectional regression (which needs the universe).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


# A pragmatic style → proxy ETF mapping for the Indian market.
# We use yfinance-compatible tickers; the proxies are liquid and tradable.
STYLE_PROXIES: dict[str, str] = {
    "Market": "^NSEI",          # Nifty 50
    "Size": "^NSEI",            # small-cap premium captured via Nifty Smallcap 250 if needed
    "Value": "^CNXIT",          # proxy: IT vs Bank (low P/E vs high P/E)
    "Momentum": "^NSEI",        # we'll compute a momentum signal
    "Quality": "^CNXFMCG",      # FMCG ≈ stable quality
    "Volatility": "^NSEI",      # low-vol = inverse-vol
    "Growth": "^CNXIT",         # IT = growth
    "Leverage": "^CNXBANK",     # Banks ≈ financial leverage
    "Liquidity": "^NSEI",       # proxy
    "Dividend Yield": "^CNXFMCG",  # FMCG pays dividends
}

# NSE sector index mapping for the Nifty 500 universe (top sectors)
SECTOR_PROXIES: dict[str, str] = {
    "IT": "^CNXIT",
    "Banks": "^NSEBANK",
    "Auto": "^CNXAUTO",
    "Pharma": "^CNXPHARMA",
    "FMCG": "^CNXFMCG",
    "Metal": "^CNXMETAL",
    "Energy": "^CNXENERGY",
    "Realty": "^CNXREALTY",
    "Infrastructure": "^CNXINFRA",
    "Financial Services": "^CNXFINANCE",
    "Consumer": "^CNXCONS",
    "Services": "^CNXSERVICE",
}


def barra_style_exposures(
    asset_returns: pd.DataFrame,
    style_returns: dict[str, pd.Series],
) -> pd.DataFrame:
    """Compute style exposures = beta(asset, style) for each (asset, style).

    Args:
        asset_returns: T x N, returns of the portfolio assets
        style_returns: {style_name: pd.Series} of returns for each style proxy

    Returns:
        DataFrame indexed by asset, columns by style.
    """
    out = pd.DataFrame(index=asset_returns.columns, columns=list(style_returns.keys()), dtype=float)
    for style, sret in style_returns.items():
        sret = sret.dropna()
        for asset in asset_returns.columns:
            r = asset_returns[asset].dropna()
            common = r.index.intersection(sret.index)
            if len(common) < 30:
                out.loc[asset, style] = np.nan
                continue
            cov = np.cov(r.loc[common], sret.loc[common])[0, 1]
            var = float(sret.loc[common].var(ddof=1))
            out.loc[asset, style] = cov / var if var > 0 else 0.0
    return out


def sector_exposures(
    weights: pd.Series,
    sector_map: dict[str, str],
) -> pd.DataFrame:
    """Aggregate portfolio weights by sector.

    Args:
        weights: {ticker: weight}
        sector_map: {ticker: sector_name}

    Returns:
        DataFrame with columns [sector, weight, n_holdings]
    """
    df = pd.DataFrame(
        {
            "ticker": list(weights.index),
            "weight": weights.values,
            "sector": [sector_map.get(t, "Other") for t in weights.index],
        }
    )
    agg = df.groupby("sector", as_index=False).agg(weight=("weight", "sum"), n_holdings=("weight", "size"))
    agg = agg.sort_values("weight", ascending=False).reset_index(drop=True)
    return agg


def factor_returns_regression(
    asset_returns: pd.Series,
    factor_returns: pd.DataFrame,
) -> dict[str, float]:
    """Run a simple OLS: r_asset = alpha + sum(beta_i * factor_i) + epsilon.

    Returns a dict with alpha, betas, and R^2.
    """
    from sklearn.linear_model import LinearRegression

    common = asset_returns.dropna().index.intersection(factor_returns.dropna().index)
    if len(common) < 30:
        return {"alpha": np.nan, "r2": np.nan, "betas": {}}

    y = asset_returns.loc[common].values
    X = factor_returns.loc[common].values
    model = LinearRegression().fit(X, y)
    return {
        "alpha": float(model.intercept_),
        "betas": {f: float(b) for f, b in zip(factor_returns.columns, model.coef_)},
        "r2": float(model.score(X, y)),
    }
