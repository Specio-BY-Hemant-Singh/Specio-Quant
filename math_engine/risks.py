"""Risk engine: metrics, VaR/ES, stress tests, risk contribution."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


# ---------------------------------------------------------------------------
# Performance metrics
# ---------------------------------------------------------------------------


def portfolio_metrics(
    returns: pd.Series,
    rf_annual: float = 0.0,
    periods_per_year: int = 252,
) -> dict[str, float]:
    """Standard portfolio metrics: return, vol, Sharpe, Sortino, drawdown."""
    if returns is None or returns.empty:
        return {}

    r = returns.dropna()
    if r.empty:
        return {}

    rf_p = rf_annual / periods_per_year
    excess = r - rf_p

    ann_return = float(r.mean() * periods_per_year)
    ann_vol = float(r.std(ddof=1) * np.sqrt(periods_per_year))
    sharpe = (excess.mean() / r.std(ddof=1)) * np.sqrt(periods_per_year) if r.std() > 0 else 0.0
    downside = r[r < 0]
    sortino = (
        (excess.mean() * periods_per_year) / (downside.std(ddof=1) * np.sqrt(periods_per_year))
        if len(downside) > 1 and downside.std() > 0
        else 0.0
    )
    cum = (1 + r).cumprod()
    peak = cum.cummax()
    dd = (cum / peak - 1)
    max_dd = float(dd.min())
    calmar = ann_return / abs(max_dd) if abs(max_dd) > 1e-9 else 0.0
    hit_rate = float((r > 0).sum() / len(r))

    return {
        "annualized_return": ann_return,
        "annualized_volatility": ann_vol,
        "sharpe": float(sharpe),
        "sortino": float(sortino),
        "calmar": float(calmar),
        "max_drawdown": max_dd,
        "hit_rate": hit_rate,
        "n_periods": int(len(r)),
    }


# ---------------------------------------------------------------------------
# VaR / Expected Shortfall
# ---------------------------------------------------------------------------


def historical_var(
    returns: pd.Series,
    alpha: float = 0.05,
) -> float:
    """Historical (non-parametric) VaR. Positive number = loss."""
    if returns is None or returns.empty:
        return 0.0
    return float(-np.quantile(returns.dropna(), alpha))


def parametric_var(
    returns: pd.Series,
    alpha: float = 0.05,
) -> float:
    """Variance-covariance VaR assuming normality. Positive = loss."""
    if returns is None or returns.empty:
        return 0.0
    r = returns.dropna()
    mu = r.mean()
    sigma = r.std(ddof=1)
    return float(-(mu + sigma * stats.norm.ppf(alpha)))


def cornish_fisher_var(
    returns: pd.Series,
    alpha: float = 0.05,
) -> float:
    """Cornish-Fisher VaR — adjusts for skew and kurtosis. Positive = loss."""
    if returns is None or returns.empty:
        return 0.0
    r = returns.dropna()
    mu = r.mean()
    sigma = r.std(ddof=1)
    skew = r.skew()
    kurt = r.kurtosis()  # excess kurtosis
    z = stats.norm.ppf(alpha)
    z_cf = (
        z
        + (z**2 - 1) * skew / 6
        + (z**3 - 3 * z) * kurt / 24
        - (2 * z**3 - 5 * z) * (skew**2) / 36
    )
    return float(-(mu + sigma * z_cf))


def expected_shortfall(
    returns: pd.Series,
    alpha: float = 0.05,
    method: str = "historical",
) -> float:
    """Expected Shortfall (CVaR). Average loss beyond VaR. Positive = loss."""
    if returns is None or returns.empty:
        return 0.0
    r = returns.dropna()
    var_thr = -historical_var(returns, alpha)  # back to negative quantile
    tail = r[r <= var_thr]
    if len(tail) == 0:
        return float(-r.min())
    return float(-tail.mean())


def monte_carlo_var(
    returns: pd.Series,
    alpha: float = 0.05,
    n_sims: int = 10_000,
    horizon: int = 1,
    seed: int | None = 42,
    method: str = "normal",
) -> float:
    """Monte Carlo VaR over a `horizon`-day horizon. Positive = loss.

    Uses REAL historical returns to fit a distribution (normal, t, or empirical
    bootstrap), then simulates hypothetical future paths. This is standard
    Monte Carlo risk methodology — the input data is real, the model output
    is a simulation of plausible futures.
    """
    if returns is None or returns.empty:
        return 0.0
    r = returns.dropna()
    mu = r.mean()
    sigma = r.std(ddof=1)
    rng = np.random.default_rng(seed)
    if method == "normal":
        sim = rng.normal(mu, sigma, size=(n_sims, horizon)).sum(axis=1)
    elif method == "t":
        # Use fitted Student-t
        df, loc, scale = stats.t.fit(r)
        sim = stats.t.rvs(df, loc=loc, scale=scale, size=(n_sims, horizon), random_state=rng).sum(axis=1)
    else:
        # Bootstrap
        idx = rng.integers(0, len(r), size=(n_sims, horizon))
        sim = r.values[idx].sum(axis=1)
    return float(-np.quantile(sim, alpha))


# ---------------------------------------------------------------------------
# Drawdown
# ---------------------------------------------------------------------------


def max_drawdown(returns: pd.Series) -> dict[str, float | pd.Series]:
    """Returns max drawdown + the drawdown series."""
    if returns is None or returns.empty:
        return {"max_dd": 0.0, "dd_series": pd.Series(dtype=float)}
    cum = (1 + returns).cumprod()
    peak = cum.cummax()
    dd = cum / peak - 1
    return {
        "max_dd": float(dd.min()),
        "dd_series": dd,
        "peak": peak,
    }


# ---------------------------------------------------------------------------
# Stress testing
# ---------------------------------------------------------------------------


# A small library of pre-built historical stress scenarios (NSE/India-relevant).
HISTORICAL_SCENARIOS: dict[str, dict[str, float]] = {
    "2008 GFC": {"equity": -0.50, "crypto": -0.70, "bonds": 0.05, "gold": 0.20},
    "COVID Mar-2020": {"equity": -0.38, "crypto": -0.50, "bonds": 0.02, "gold": 0.05},
    "2022 Rate Hike Shock": {"equity": -0.10, "crypto": -0.65, "bonds": -0.15, "gold": 0.00},
    "Russia-Ukraine Feb-2022": {"equity": -0.08, "crypto": -0.15, "bonds": -0.03, "gold": 0.10},
    "Nifty 2008 (worst day)": {"equity": -0.12, "crypto": -0.20, "bonds": 0.01, "gold": 0.05},
}


def stress_test(
    weights: dict[str, float],
    asset_classes: dict[str, str],
    shock: dict[str, float],
) -> dict[str, float]:
    """Apply a uniform shock per asset class to the portfolio.

    Args:
        weights: {ticker: weight} — must sum to 1
        asset_classes: {ticker: "equity"|"crypto"|"bonds"|"gold"|"other"}
        shock: {asset_class: pct_shock_as_decimal}, e.g. {"equity": -0.30}

    Returns:
        dict with portfolio_pnl, per_position_pnl, pnl_by_class
    """
    pnl = 0.0
    per_pos = {}
    pnl_by_class: dict[str, float] = {}
    for tkr, w in weights.items():
        cls = asset_classes.get(tkr, "other")
        s = shock.get(cls, 0.0)
        pos_pnl = w * s
        per_pos[tkr] = pos_pnl
        pnl_by_class[cls] = pnl_by_class.get(cls, 0.0) + pos_pnl
        pnl += pos_pnl
    return {
        "portfolio_pnl": pnl,
        "per_position": per_pos,
        "pnl_by_class": pnl_by_class,
    }


# ---------------------------------------------------------------------------
# Risk contribution (component / marginal)
# ---------------------------------------------------------------------------


def risk_contribution(
    weights: pd.Series | np.ndarray,
    cov: pd.DataFrame | np.ndarray,
) -> pd.DataFrame:
    """Component contribution to risk: CCR_i = w_i * (Sigma*w)_i / sqrt(w' Sigma w).

    Returns a DataFrame with index=ticker, columns=[weight, marginal_risk,
    component_risk, percent_contribution].
    """
    if isinstance(weights, np.ndarray):
        w = weights
        tickers = list(cov.index) if isinstance(cov, pd.DataFrame) else [f"a{i}" for i in range(len(w))]
    else:
        w = weights.values
        tickers = list(weights.index)
    if isinstance(cov, pd.DataFrame):
        cov = cov.values

    port_vol = np.sqrt(max(w @ cov @ w, 1e-12))
    marginal = cov @ w
    component = w * marginal / port_vol
    pct = component / port_vol
    return pd.DataFrame(
        {
            "weight": w,
            "marginal_risk": marginal,
            "component_risk": component,
            "pct_contribution": pct,
        },
        index=tickers,
    )
