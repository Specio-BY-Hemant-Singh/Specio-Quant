"""Walk-forward backtest engine with transaction costs.

Usage:
    engine = BacktestEngine(prices, rebalance_freq="M", tcost_bps=10)
    result = engine.run(optimizer_factory=lambda: MeanVarianceOptimizer())
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
import pandas as pd

from .optimizers import BaseOptimizer
from .returns import simple_returns
from .risks import portfolio_metrics


@dataclass
class BacktestResult:
    weights_history: pd.DataFrame
    returns: pd.Series
    turnover: pd.Series
    metrics: dict[str, float]
    metadata: dict[str, Any] = field(default_factory=dict)


def _rebalance_dates(index: pd.DatetimeIndex, freq: str) -> list[pd.Timestamp]:
    """Get the first available trading date in each period."""
    if freq == "D":
        return list(index)
    if freq == "W":
        return [d for d in index if d.weekday() == 0]
    if freq == "M":
        return list(index.to_series().resample("BMS").first().dropna().index)
    if freq == "Q":
        return list(index.to_series().resample("QS").first().dropna().index)
    raise ValueError(f"Unknown rebalance freq: {freq}")


class BacktestEngine:
    """Walk-forward backtester.

    Args:
        prices: asset prices (T x N), adjusted close
        rebalance_freq: "D" | "W" | "M" | "Q"
        tcost_bps: per-side transaction cost in basis points
        lookback_days: window of history used by the optimizer at each rebalance
        min_history: minimum days of data before the first rebalance
    """

    def __init__(
        self,
        prices: pd.DataFrame,
        rebalance_freq: str = "M",
        tcost_bps: float = 5.0,
        lookback_days: int = 252,
        min_history: int = 252,
    ):
        self.prices = prices.dropna(how="all")
        self.returns = simple_returns(self.prices)
        self.rebalance_freq = rebalance_freq
        self.tcost_bps = tcost_bps / 10_000.0  # to decimal
        self.lookback_days = lookback_days
        self.min_history = min_history

    def run(
        self,
        optimizer_factory: Callable[[], BaseOptimizer],
        rf_annual: float = 0.0,
        verbose: bool = False,
    ) -> BacktestResult:
        """Run the backtest. `optimizer_factory` is called fresh at each rebalance.

        Returns BacktestResult with weights_history, returns series, turnover, and metrics.
        """
        idx = self.returns.index
        rebal_dates = [d for d in _rebalance_dates(idx, self.rebalance_freq) if d in idx]
        rebal_set = set(rebal_dates)
        # Start after we have enough history
        rebal_dates = [d for d in rebal_dates if self.returns.index.get_loc(d) >= self.min_history - 1]
        if not rebal_dates:
            raise ValueError("Not enough history to backtest — need at least min_history periods.")

        weights_history = []
        current_weights: pd.Series | None = None
        prev_weights: pd.Series | None = None
        port_returns = []
        turnover = []

        current_pos = idx.get_loc(rebal_dates[0])
        # Carry weights from start (equal weight) up to first rebalance
        n = self.prices.shape[1]
        current_weights = pd.Series(np.ones(n) / n, index=self.prices.columns)

        for t in range(len(idx)):
            date = idx[t]
            if date in rebal_set and t >= self.min_history - 1:
                # Use history up to (but not including) this date
                start = max(0, t - self.lookback_days)
                hist = self.returns.iloc[start:t]
                if hist.shape[0] < 30:
                    continue
                opt = optimizer_factory()
                opt.fit(hist)
                try:
                    res = opt.optimize(rf=rf_annual)
                    new_weights = res.weights.reindex(self.prices.columns).fillna(0.0)
                except Exception:
                    new_weights = current_weights
                # Transaction cost on the turnover
                turnover_amt = float((new_weights - current_weights).abs().sum())
                if prev_weights is not None and t > 0:
                    daily_ret = float((current_weights * self.returns.iloc[t - 1]).sum())
                    port_returns.append(daily_ret)
                # Apply turnover cost
                port_returns.append(-turnover_amt * self.tcost_bps)
                turnover.append(turnover_amt)
                current_weights = new_weights
                prev_weights = current_weights.copy()
                weights_history.append({"date": date, **{c: current_weights[c] for c in current_weights.index}})
            else:
                # Same-day return (no rebalance)
                if t > 0:
                    daily_ret = float((current_weights * self.returns.iloc[t - 1]).sum())
                    port_returns.append(daily_ret)
                    turnover.append(0.0)

        # Drop the first rebalance-only entry (which was a tcost-only row)
        if len(port_returns) > len(idx) - 1:
            port_returns = port_returns[: len(idx) - 1]
            turnover = turnover[: len(idx) - 1]

        ret_series = pd.Series(port_returns, index=idx[1 : len(port_returns) + 1])
        tur_series = pd.Series(turnover, index=ret_series.index)
        weights_df = pd.DataFrame(weights_history).set_index("date") if weights_history else pd.DataFrame()
        metrics = portfolio_metrics(ret_series, rf_annual=rf_annual)
        metrics["avg_turnover"] = float(tur_series.mean()) if not tur_series.empty else 0.0
        metrics["total_turnover"] = float(tur_series.sum()) if not tur_series.empty else 0.0
        return BacktestResult(
            weights_history=weights_df,
            returns=ret_series,
            turnover=tur_series,
            metrics=metrics,
            metadata={
                "rebalance_freq": self.rebalance_freq,
                "tcost_bps": self.tcost_bps * 10_000,
                "lookback_days": self.lookback_days,
                "n_rebalances": len(rebal_dates),
            },
        )


def compare_strategies(
    prices: pd.DataFrame,
    strategies: dict[str, Callable[[], BaseOptimizer]],
    rf_annual: float = 0.0,
    rebalance_freq: str = "M",
    tcost_bps: float = 5.0,
) -> pd.DataFrame:
    """Run several strategies side-by-side and return a metrics table."""
    rows = []
    eq_curves = {}
    for name, factory in strategies.items():
        try:
            eng = BacktestEngine(prices, rebalance_freq=rebalance_freq, tcost_bps=tcost_bps)
            res = eng.run(factory, rf_annual=rf_annual)
            m = res.metrics.copy()
            m["strategy"] = name
            rows.append(m)
            eq_curves[name] = (1 + res.returns).cumprod()
        except Exception as e:
            rows.append({"strategy": name, "error": str(e)})
    metrics_df = pd.DataFrame(rows).set_index("strategy")
    # Attach equity curves as a separate attribute via a side dict
    metrics_df.attrs["equity_curves"] = pd.DataFrame(eq_curves)
    return metrics_df
