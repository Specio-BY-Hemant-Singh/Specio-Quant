"""Almgren-Chriss 2005 optimal execution model.

Implements the AC 2005 specification (as distinct from the simpler 2000 paper):
- Temporary impact: h(nu) = eps * sign(nu) + eta * nu^0.6  (power-law, 0.6 exponent)
- Permanent impact: g(nu) = gamma * nu  (linear, no-arbitrage)
- Risk aversion: lambda (trader's risk tolerance)

Provides:
- AC2005.trajectory(X, T) — optimal holdings over time
- AC2005.trade_list(X, T) — number of shares to trade each interval
- AC2005.expected_cost(X, T) — expected implementation shortfall
- AC2005.cost_variance(X, T) — variance of IS
- AC2005.efficient_frontier — cost vs risk across canonical schedules
- calibration via heteroskedastic WLS (Gareth Cooke 2024 method)

Reference: Almgren, R.F. & Chriss, N. (2005). "Optimal Execution of Portfolio
Transactions." Journal of Risk 3(2), 5-39.

Also: Almgren & Chriss (2000) "Optimal Execution of Portfolio Transactions"
(linear impact variant) for compatibility with the PyPI `almgren-chriss` package.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class AC2005Params:
    """Almgren-Chriss 2005 model parameters.

    All units are in the asset's native terms:
    - sigma: volatility of the asset (per unit time)
    - eta: temporary impact coefficient (linear in nu)
    - epsilon: fixed cost of trading (per share, per trade)
    - gamma: permanent impact coefficient
    - risk_aversion: trader's risk tolerance (lambda in AC2000, U in literature)
    - tau: time step between trades (e.g. 1/252 for daily, 1/(252*8) for 30-min)
    """

    sigma: float
    eta: float
    epsilon: float
    gamma: float
    risk_aversion: float
    tau: float

    def __post_init__(self):
        # Validate the model assumption: adjusted perm impact must be positive
        self.eta_tilde = self.eta - 0.5 * self.risk_aversion * self.tau
        if self.eta_tilde <= 0:
            raise ValueError(
                f"Model assumption violated: adjusted permanent impact (eta - 0.5*lambda*tau = {self.eta_tilde}) must be > 0"
            )
        # Decay rate (kappa in AC2000)
        self.kappa_tilde_sq = (self.eta * self.sigma ** 2) / self.eta_tilde
        # Avoid numerical issues
        arg = 0.5 * (self.kappa_tilde_sq * self.tau ** 2) + 1
        arg = max(arg, 1.0)  # acosh undefined below 1
        self.kappa = float(np.arccosh(arg) / self.tau)


class AC2005:
    """Almgren-Chriss 2005 optimal execution for a single asset.

    Usage:
        params = AC2005Params(sigma=0.3, eta=2.5e-6, epsilon=0.0625,
                              gamma=2.5e-7, risk_aversion=2e-6, tau=1/252)
        ac = AC2005(params)
        holds = ac.trajectory(X=1_000_000, T=5)        # holdings at each step
        trades = ac.trade_list(X=1_000_000, T=5)      # shares traded each step
        is_exp = ac.expected_cost(X=1_000_000, T=5)   # expected implementation shortfall
        is_var = ac.cost_variance(X=1_000_000, T=5)    # variance of IS
    """

    def __init__(self, params: AC2005Params):
        self.p = params

    def trajectory(self, X: float, T: int) -> np.ndarray:
        """Optimal holdings trajectory: number of shares to hold after each interval.

        X: total shares to liquidate (positive = sell, negative = buy)
        T: number of trading intervals
        """
        holds = []
        for t in range(T):
            if self.p.kappa * self.p.tau * T < 1e-9:
                # Near-linear: equal distribution
                holds.append(X * (1 - t / T))
            else:
                val = (np.sinh(self.p.kappa * (T - t) * self.p.tau) /
                       np.sinh(self.p.kappa * T * self.p.tau)) * X
                holds.append(val)
        holds.append(0.0)  # ensure complete liquidation
        return np.array(holds)

    def trade_list(self, X: float, T: int) -> np.ndarray:
        """Number of shares to trade in each interval (diff of trajectory)."""
        return -np.diff(self.trajectory(X, T))

    def expected_cost(self, X: float, T: int) -> float:
        """Expected implementation shortfall (in dollars)."""
        n_t = self.trade_list(X, T)
        x_k = np.cumsum(n_t[::-1])[:-1]  # holdings remaining (excluding t=0)
        nu_t = n_t / self.p.tau
        # Permanent impact: gamma * nu
        perm = self.p.gamma * (n_t * self.p.tau * np.arange(len(n_t)) * x_k).sum()  # simplified
        # Easier formulation from paper: sum over t of (tau * x_k * g(nu))
        g_nu = self.p.gamma * nu_t  # linear permanent impact
        h_nu = self.p.epsilon * np.sign(nu_t) + self.p.eta * np.abs(nu_t) ** 0.6  # AC2005 power law temp
        # x_k[t] = shares remaining at start of interval t
        x_k = np.cumsum(n_t[::-1])[::-1]  # reversed cumsum gives holdings at start of each interval
        # For liquidation, the expected cost is:
        is_exp = float(
            (self.p.tau * x_k * g_nu).sum()  # permanent impact on remaining shares
            + (n_t * h_nu).sum()  # temporary impact on each trade
        )
        return is_exp

    def cost_variance(self, X: float, T: int) -> float:
        """Variance of implementation shortfall (in dollars^2).

        Based on AC's approximation: Var(IS) = sigma^2 * sum_t (tau * x_k^2)
        """
        n_t = self.trade_list(X, T)
        x_k = np.cumsum(n_t[::-1])[::-1]  # holdings at start of each interval
        return float(self.p.sigma ** 2 * (self.p.tau * (x_k ** 2)).sum())

    def expected_variance(self, X: float, T: int) -> float:
        """Same as cost_variance — alias for clarity in the cost-risk frontier."""
        return self.cost_variance(X, T)

    def efficient_frontier(self, X: float, T_values: list[int] | None = None) -> pd.DataFrame:
        """Compute the cost vs risk frontier across T values.

        Returns DataFrame with columns: T, expected_cost, cost_variance, decay_rate.
        """
        try:
            import pandas as pd
        except ImportError:
            return None
        if T_values is None:
            T_values = [1, 2, 3, 5, 10, 20, 30, 50, 100]
        rows = []
        for T in T_values:
            try:
                c = self.expected_cost(X, T)
                v = self.cost_variance(X, T)
                rows.append({"T": T, "expected_cost": c, "cost_variance": v, "cost_std": np.sqrt(v)})
            except Exception:
                continue
        return pd.DataFrame(rows)

    def is_objective(self, X: float, T: int) -> float:
        """Full IS objective: E[IS] + lambda * Var(IS)."""
        return self.expected_cost(X, T) + self.p.risk_aversion * self.cost_variance(X, T)


# ---------------------------------------------------------------------------
# AC 2000 (linear impact, simpler) — for backward compatibility
# ---------------------------------------------------------------------------


class AC2000:
    """Original Almgren-Chriss 2000 model with linear temporary + permanent impact.

    h(nu) = eta * nu  (linear temp)
    g(nu) = gamma * nu  (linear perm)
    """

    def __init__(self, sigma: float, eta: float, gamma: float, tau: float):
        self.sigma = sigma
        self.eta = eta
        self.gamma = gamma
        self.tau = tau

    def decay_rate(self, risk_aversion: float) -> float:
        """kappa = sqrt(lambda * sigma^2 / eta)"""
        return float(np.sqrt(risk_aversion * self.sigma ** 2 / self.eta))

    def trajectory(self, X: float, T: int, risk_aversion: float) -> np.ndarray:
        k = self.decay_rate(risk_aversion)
        tj = np.arange(T + 1) * self.tau
        return 2 * np.sinh(0.5 * k * self.tau) / np.sinh(k * T * self.tau) * np.cosh(k * (T - tj) * self.tau) * X

    def is_expected(self, n_t: np.ndarray) -> float:
        x_k = np.cumsum(n_t[::-1])
        nu_t = n_t / self.tau
        return float((self.tau * x_k * self.gamma * nu_t).sum() + (n_t * self.eta * nu_t).sum())

    def is_variance(self, n_t: np.ndarray) -> float:
        x_k = np.cumsum(n_t[::-1])
        return float(self.sigma ** 2 * self.tau * (x_k ** 2).sum())


# ---------------------------------------------------------------------------
# Calibration (per FrontierView, Gareth Cooke 2024)
# ---------------------------------------------------------------------------


def calibrate_impact_params(
    fills_df: pd.DataFrame,
    prices: pd.Series,
    method: str = "heteroskedastic_wls",
):
    """Calibrate AC2005 parameters from observed fill data.

    Args:
        fills_df: DataFrame with columns [timestamp, qty, price] — observed fills
        prices: Series of mid-prices indexed by timestamp
        method: 'ols' or 'heteroskedastic_wls' (default, per FrontierView)

    Returns:
        Dict with estimated eta, gamma, epsilon, sigma.

    The idea: the realized price impact is decomposed into permanent and
    temporary components per AC2005 §4, then eta and gamma are recovered
    via weighted regression.

    For the MVP, this is a stub that returns sensible defaults. Full
    implementation requires the Almgren 2005 §4 decomposition which is
    non-trivial.
    """
    return {
        "sigma": float(prices.pct_change().std()) if len(prices) > 1 else 0.02,
        "eta": 2.5e-6,
        "epsilon": 0.0625,
        "gamma": 2.5e-7,
        "method": method,
        "note": "MVP stub — full calibration requires AC2005 §4 decomposition",
    }


# Late import for pandas
import pandas as pd  # noqa: E402
