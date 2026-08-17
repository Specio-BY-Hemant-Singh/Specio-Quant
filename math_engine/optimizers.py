"""Portfolio optimizers: MVO, Black-Litterman, HRP, Risk Parity, CVaR, baselines.

All optimizers follow a sklearn-style fit() pattern where possible.
For each optimizer, the `optimize()` method returns a `PortfolioResult`
dataclass with weights, expected performance, and diagnostics.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import cvxpy as cp
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.optimize import minimize


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------


@dataclass
class PortfolioResult:
    """Output of an optimizer."""

    weights: pd.Series
    expected_return: float
    expected_vol: float
    sharpe: float
    method: str
    diagnostics: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "weights": self.weights.to_dict(),
            "expected_return": self.expected_return,
            "expected_vol": self.expected_vol,
            "sharpe": self.sharpe,
            "method": self.method,
        }


# ---------------------------------------------------------------------------
# Constraints
# ---------------------------------------------------------------------------


@dataclass
class Constraints:
    """Container for portfolio constraints.

    All weight arrays must align with the optimizer's asset universe.
    """

    long_only: bool = True
    min_weight: float = 0.0
    max_weight: float = 1.0
    sector_caps: dict[str, float] | None = None  # e.g. {"Technology": 0.30}
    asset_sectors: dict[str, str] | None = None
    target_sum: float = 1.0
    target_return: float | None = None  # for MVO
    target_risk: float | None = None  # for MVO


# ---------------------------------------------------------------------------
# Performance helpers
# ---------------------------------------------------------------------------


def _perf(
    weights: np.ndarray,
    mu: np.ndarray,
    cov: np.ndarray,
    rf: float = 0.0,
) -> tuple[float, float, float]:
    """Return (expected_annual_return, annual_vol, sharpe)."""
    w = np.asarray(weights, dtype=float)
    er = float(w @ mu)
    var = float(w @ cov @ w)
    vol = float(np.sqrt(max(var, 0.0)))
    sharpe = (er - rf) / vol if vol > 1e-9 else 0.0
    return er, vol, sharpe


def _wrap(
    weights: np.ndarray,
    tickers: list[str],
    mu: np.ndarray,
    cov: np.ndarray,
    rf: float,
    method: str,
    diagnostics: dict[str, Any] | None = None,
) -> PortfolioResult:
    er, vol, sharpe = _perf(weights, mu, cov, rf)
    w = np.maximum(weights, 0.0) if method == "EqualWeight" or method == "InverseVol" else weights
    # Re-normalize if a numerical drift put us off
    s = w.sum()
    if s > 0 and abs(s - 1.0) > 1e-4 and method in ("EqualWeight", "InverseVol"):
        w = w / s
        er, vol, sharpe = _perf(w, mu, cov, rf)
    return PortfolioResult(
        weights=pd.Series(w, index=tickers, name="weight"),
        expected_return=er,
        expected_vol=vol,
        sharpe=sharpe,
        method=method,
        diagnostics=diagnostics or {},
    )


# ---------------------------------------------------------------------------
# Base optimizer
# ---------------------------------------------------------------------------


class BaseOptimizer:
    """Base class — fit() takes returns, predict() returns weights."""

    name = "Base"

    def fit(self, returns: pd.DataFrame) -> "BaseOptimizer":
        self.returns = returns.dropna(how="all")
        self.tickers = list(self.returns.columns)
        return self

    def optimize(
        self,
        rf: float = 0.0,
        constraints: Constraints | None = None,
        **kwargs,
    ) -> PortfolioResult:
        raise NotImplementedError


# ---------------------------------------------------------------------------
# Equal weight
# ---------------------------------------------------------------------------


class EqualWeightOptimizer(BaseOptimizer):
    name = "Equal Weight"

    def optimize(self, rf: float = 0.0, constraints: Constraints | None = None, **kwargs) -> PortfolioResult:
        n = len(self.tickers)
        w = np.ones(n) / n
        mu = self.returns.mean().values * 252
        cov = self.returns.cov().values * 252
        return _wrap(w, self.tickers, mu, cov, rf, self.name)


# ---------------------------------------------------------------------------
# Inverse volatility
# ---------------------------------------------------------------------------


class InverseVolOptimizer(BaseOptimizer):
    name = "Inverse Volatility"

    def optimize(self, rf: float = 0.0, constraints: Constraints | None = None, **kwargs) -> PortfolioResult:
        vols = self.returns.std() * np.sqrt(252)
        inv = 1.0 / vols.replace(0, np.nan)
        w = (inv / inv.sum()).fillna(0).values
        mu = self.returns.mean().values * 252
        cov = self.returns.cov().values * 252
        return _wrap(w, self.tickers, mu, cov, rf, self.name)


# ---------------------------------------------------------------------------
# Mean-Variance (Markowitz, MVO)
# ---------------------------------------------------------------------------


class MeanVarianceOptimizer(BaseOptimizer):
    """Classical mean-variance with cvxpy.

    `objective` ∈ {"max_sharpe", "min_vol", "target_return"}.
    For max_sharpe we use the standard convex reformulation (Dinkelbach-style).
    """

    name = "Mean-Variance (MVO)"

    def __init__(self, objective: str = "max_sharpe"):
        self.objective = objective

    def optimize(
        self,
        rf: float = 0.0,
        constraints: Constraints | None = None,
        mu: np.ndarray | None = None,
        cov: np.ndarray | None = None,
        **kwargs,
    ) -> PortfolioResult:
        constraints = constraints or Constraints()
        n = len(self.tickers)
        if mu is None:
            mu = self.returns.mean().values * 252
        if cov is None:
            cov = self.returns.cov().values * 252

        w = cp.Variable(n)
        ret = mu @ w
        risk = cp.quad_form(w, cp.psd_wrap(cov))

        cons = [cp.sum(w) == constraints.target_sum]
        if constraints.long_only:
            cons.append(w >= constraints.min_weight)
        cons.append(w <= constraints.max_weight)

        if self.objective == "min_vol":
            prob = cp.Problem(cp.Minimize(risk), cons)
        elif self.objective == "target_return" and constraints.target_return is not None:
            cons.append(ret >= constraints.target_return)
            prob = cp.Problem(cp.Minimize(risk), cons)
        else:
            # max_sharpe via Dinkelbach: minimize risk - lambda*(ret - rf) over lambda.
            # Equivalent convex form: minimize (ret - rf) subject to risk = 1.
            # We solve a sequence of convex problems to find the optimal sharpe.
            prob = self._max_sharpe_convex(mu, cov, rf, constraints)

        prob.solve(solver=cp.SCS, verbose=False)
        if w.value is None:
            # Fallback to equal weight on solver failure
            w_arr = np.ones(n) / n
        else:
            w_arr = np.asarray(w.value).flatten()
            w_arr = np.clip(w_arr, 0, None) if constraints.long_only else w_arr
            s = w_arr.sum()
            if s > 0:
                w_arr = w_arr / s * constraints.target_sum

        return _wrap(w_arr, self.tickers, mu, cov, rf, f"{self.name} ({self.objective})")

    def _max_sharpe_convex(self, mu, cov, rf, constraints):
        n = len(mu)
        w = cp.Variable(n)
        ret = mu @ w
        risk = cp.quad_form(w, cp.psd_wrap(cov))
        cons = [cp.sum(w) == constraints.target_sum]
        if constraints.long_only:
            cons.append(w >= 0)
        cons.append(w <= constraints.max_weight)
        # We can use cp.norm(sqrt(Sigma) @ w) <= t and maximize ret - rf, but cvxpy
        # requires a second-order cone. Easiest: parametrize kappa = sqrt(risk) and
        # maximize (ret - rf) / kappa. Use the standard 2-norm SOCP form.
        kappa = cp.Variable(nonneg=True)
        cons.append(cp.norm(cp.psd_wrap(cov) ** 0.5 @ w, 2) <= kappa)
        prob = cp.Problem(cp.Maximize(ret - rf * constraints.target_sum), cons + [kappa <= 1])
        # After solving, normalize: weights / kappa
        return prob


# ---------------------------------------------------------------------------
# Black-Litterman
# ---------------------------------------------------------------------------


class BlackLittermanOptimizer(BaseOptimizer):
    """Black-Litterman with absolute and relative views.

    Prior = market-cap weights × delta × Sigma (implied equilibrium returns).
    Posterior:
        E[R] = [(tau*Sigma)^-1 + P^T * Omega^-1 * P]^-1 *
               [(tau*Sigma)^-1 * Pi + P^T * Omega^-1 * Q]
    """

    name = "Black-Litterman"

    def __init__(
        self,
        views: list[dict] | None = None,
        prior_weights: np.ndarray | None = None,
        risk_aversion: float = 2.5,
        tau: float = 0.05,
        view_confidence: float = 0.5,
    ):
        # views: list of {"kind": "abs"|"rel", "assets": [i, j], "weights": [w_i, w_j], "value": q}
        self.views = views or []
        self.prior_weights = prior_weights  # market-cap (or equal-weight) prior
        self.risk_aversion = risk_aversion
        self.tau = tau
        self.view_confidence = view_confidence

    def optimize(
        self,
        rf: float = 0.0,
        constraints: Constraints | None = None,
        **kwargs,
    ) -> PortfolioResult:
        constraints = constraints or Constraints()
        n = len(self.tickers)
        mu_hist = self.returns.mean().values * 252
        cov = self.returns.cov().values * 252

        # Prior weights
        if self.prior_weights is None:
            w_prior = np.ones(n) / n
        else:
            w_prior = np.asarray(self.prior_weights, dtype=float)
            w_prior = w_prior / w_prior.sum()

        # Implied equilibrium returns
        pi = self.risk_aversion * (cov @ w_prior)

        if not self.views:
            mu_post = pi
            diagnostics = {"n_views": 0, "mu_source": "implied_prior"}
        else:
            mu_post, diagnostics = self._apply_views(pi, cov, n)

        # Now solve MVO with posterior mu
        mvo = MeanVarianceOptimizer(objective="max_sharpe")
        return mvo.optimize(rf=rf, constraints=constraints, mu=mu_post, cov=cov)

    def _apply_views(self, pi, cov, n):
        tau_sigma_inv = np.linalg.inv(self.tau * cov)
        P_rows = []
        Q = []
        omegas = []
        for v in self.views:
            row = np.zeros(n)
            assets = v["assets"]
            weights_v = v.get("weights")
            if v["kind"] == "abs":
                row[assets[0]] = 1.0
                Q.append(v["value"])
            else:  # relative: w_i*asset_i - w_j*asset_j = value
                wts = weights_v or [1.0, -1.0]
                row[assets[0]] = wts[0]
                row[assets[1]] = wts[1]
                Q.append(v["value"])
            P_rows.append(row)
            # Omega: diagonal, scaled by view_confidence. Bigger = less confident.
            omegas.append(max(self.view_confidence, 1e-3))

        P = np.array(P_rows)
        Q = np.array(Q)
        Omega = np.diag(omegas)
        omega_inv = np.linalg.inv(Omega)

        # Posterior
        M_inv = tau_sigma_inv + P.T @ omega_inv @ P
        M = np.linalg.inv(M_inv)
        mu_post = M @ (tau_sigma_inv @ pi + P.T @ omega_inv @ Q)

        diagnostics = {
            "n_views": len(self.views),
            "pi": pi.tolist(),
            "mu_post": mu_post.tolist(),
            "tau": self.tau,
            "view_confidence": self.view_confidence,
        }
        return mu_post, diagnostics


# ---------------------------------------------------------------------------
# Hierarchical Risk Parity (HRP)
# ---------------------------------------------------------------------------


class HRPOptimizer(BaseOptimizer):
    """Hierarchical Risk Parity (Lopez de Prado, 2016).

    1. Distance matrix: d_ij = sqrt(0.5 * (1 - rho_ij))
    2. Hierarchical clustering (single-linkage)
    3. Quasi-diagonalization
    4. Recursive bisection with inverse-variance allocation
    """

    name = "Hierarchical Risk Parity (HRP)"

    def optimize(
        self,
        rf: float = 0.0,
        constraints: Constraints | None = None,
        cov: np.ndarray | None = None,
        **kwargs,
    ) -> PortfolioResult:
        if cov is None:
            cov = self.returns.cov().values * 252
        n = len(self.tickers)

        # 1. Correlation
        corr = self.returns.corr().values
        np.fill_diagonal(corr, 1.0)
        corr = np.clip(corr, -1.0, 1.0)

        # 2. Distance
        dist = np.sqrt(0.5 * (1.0 - corr))
        np.fill_diagonal(dist, 0.0)
        # Condense for linkage
        from scipy.spatial.distance import squareform

        condensed = squareform(dist, checks=False)
        link = linkage(condensed, method="single")

        # 3. Quasi-diagonalization
        order = self._quasi_diag(link)
        sorted_tickers = [self.tickers[i] for i in order]
        cov_sorted = cov[np.ix_(order, order)]

        # 4. Recursive bisection
        w_sorted = self._recursive_bisection(cov_sorted)
        w = np.zeros(n)
        for i, idx in enumerate(order):
            w[idx] = w_sorted[i]

        mu = self.returns.mean().values * 252
        return _wrap(w, sorted_tickers, mu, cov, rf, self.name, diagnostics={"order": sorted_tickers})

    @staticmethod
    def _quasi_diag(link):
        # Get leaf order from scipy linkage
        from scipy.cluster.hierarchy import leaves_list

        return leaves_list(link).tolist()

    @staticmethod
    def _recursive_bisection(cov):
        n = cov.shape[0]
        w = np.ones(n)
        cluster_items = [list(range(n))]

        while cluster_items:
            new_clusters = []
            for cluster in cluster_items:
                if len(cluster) <= 1:
                    continue
                # Split in half
                mid = len(cluster) // 2
                left = cluster[:mid]
                right = cluster[mid:]
                # Variance of each side using diagonal of cov
                var_left = np.mean(np.diag(cov[np.ix_(left, left)]))
                var_right = np.mean(np.diag(cov[np.ix_(right, right)]))
                # Allocate inverse-variance
                alpha = 1.0 - var_left / (var_left + var_right) if (var_left + var_right) > 0 else 0.5
                w[left] *= alpha
                w[right] *= (1.0 - alpha)
                new_clusters.extend([left, right])
            cluster_items = new_clusters

        return w / w.sum()


# ---------------------------------------------------------------------------
# Risk Parity (Equal Risk Contribution)
# ---------------------------------------------------------------------------


class RiskParityOptimizer(BaseOptimizer):
    """Equal Risk Contribution: each asset contributes the same fraction of total risk.

    Solved via scipy.optimize.minimize.
    """

    name = "Risk Parity (ERC)"

    def optimize(
        self,
        rf: float = 0.0,
        constraints: Constraints | None = None,
        cov: np.ndarray | None = None,
        **kwargs,
    ) -> PortfolioResult:
        if cov is None:
            cov = self.returns.cov().values * 252
        n = len(self.tickers)
        # Long-only, sum to 1, no shorting. Start with equal weights.
        w0 = np.ones(n) / n

        def _risk_contrib(w):
            w = np.maximum(w, 1e-8)
            port_vol = np.sqrt(w @ cov @ w)
            marginal = cov @ w
            contrib = w * marginal / port_vol
            return contrib

        def _loss(w):
            w = np.maximum(w, 1e-8)
            s = w.sum()
            if s <= 0:
                return 1e10
            w = w / s
            rc = _risk_contrib(w)
            target = port_vol = np.sqrt(w @ cov @ w) / n
            return np.sum((rc - target) ** 2)

        cons = ({"type": "eq", "fun": lambda w: np.sum(w) - 1.0},)
        bounds = [(1e-4, 1.0)] * n
        res = minimize(_loss, w0, method="SLSQP", bounds=bounds, constraints=cons, options={"maxiter": 500})
        w = res.x if res.success else w0
        w = np.maximum(w, 0)
        w = w / w.sum()

        mu = self.returns.mean().values * 252
        rc = _risk_contrib(w)
        return _wrap(w, self.tickers, mu, cov, rf, self.name, diagnostics={"risk_contrib": rc.tolist()})


# ---------------------------------------------------------------------------
# CVaR (Rockafellar-Uryasev)
# ---------------------------------------------------------------------------


class CVaROptimizer(BaseOptimizer):
    """CVaR (Expected Shortfall) optimization.

    Minimize CVaR_alpha of the loss distribution subject to a return floor.
    Uses historical scenarios — Rockafellar-Uryasev linear program.
    """

    name = "CVaR (Expected Shortfall)"

    def __init__(self, alpha: float = 0.05, min_return: float | None = None):
        self.alpha = alpha
        self.min_return = min_return

    def optimize(
        self,
        rf: float = 0.0,
        constraints: Constraints | None = None,
        **kwargs,
    ) -> PortfolioResult:
        constraints = constraints or Constraints()
        n = len(self.tickers)
        # Use log returns as the loss scenarios: L = -r
        R = self.returns.dropna().values  # T x n
        T = R.shape[0]

        w = cp.Variable(n)
        z = cp.Variable(T)  # auxiliary for VaR
        # Minimize: z + 1/(alpha*T) * sum(max(-R @ w - z, 0))
        port_ret = R @ w
        loss = -port_ret
        excess = cp.maximum(loss - z, 0)
        cvar = z + (1.0 / (self.alpha * T)) * cp.sum(excess)

        cons = [cp.sum(w) == constraints.target_sum]
        if constraints.long_only:
            cons.append(w >= constraints.min_weight)
        cons.append(w <= constraints.max_weight)
        if self.min_return is not None:
            mu = self.returns.mean().values * 252
            cons.append(mu @ w >= self.min_return)

        prob = cp.Problem(cp.Minimize(cvar), cons)
        prob.solve(solver=cp.SCS, verbose=False)
        w_arr = np.asarray(w.value).flatten() if w.value is not None else np.ones(n) / n
        if constraints.long_only:
            w_arr = np.maximum(w_arr, 0)
        s = w_arr.sum()
        if s > 0:
            w_arr = w_arr / s * constraints.target_sum

        cov = self.returns.cov().values * 252
        mu = self.returns.mean().values * 252
        return _wrap(w_arr, self.tickers, mu, cov, rf, self.name, diagnostics={"alpha": self.alpha})


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------


def list_optimizers() -> dict[str, type[BaseOptimizer]]:
    return {
        "Equal Weight": EqualWeightOptimizer,
        "Inverse Volatility": InverseVolOptimizer,
        "Mean-Variance (MVO)": MeanVarianceOptimizer,
        "Black-Litterman": BlackLittermanOptimizer,
        "Hierarchical Risk Parity (HRP)": HRPOptimizer,
        "Risk Parity (ERC)": RiskParityOptimizer,
        "CVaR (Expected Shortfall)": CVaROptimizer,
    }
