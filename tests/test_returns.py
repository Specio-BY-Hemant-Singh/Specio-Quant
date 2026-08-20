"""Basic unit tests. Run with: pytest tests/"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# These imports will only work if the dependencies are installed.
# We mark them as optional and skip if missing.
try:
    from math_engine.returns import simple_returns, log_returns, excess_returns
    from math_engine.expected_returns import historical_mean_return
    from math_engine.risks import portfolio_metrics, historical_var, expected_shortfall, max_drawdown
except ImportError as e:
    pytest.skip(f"Missing dependency: {e}", allow_module_level=True)


def test_simple_returns_shape():
    prices = pd.DataFrame(
        {"A": [100, 102, 101, 105], "B": [50, 51, 49, 52]},
        index=pd.date_range("2024-01-01", periods=4),
    )
    r = simple_returns(prices)
    assert r.shape == (3, 2)
    assert abs(r["A"].iloc[0] - 0.02) < 1e-9


def test_log_returns_negative_for_down_day():
    prices = pd.DataFrame({"A": [100, 90]}, index=pd.date_range("2024-01-01", periods=2))
    r = log_returns(prices)
    assert r["A"].iloc[0] < 0


def test_excess_returns_subtracts_rf():
    r = pd.DataFrame({"A": [0.01, -0.02, 0.03]}, index=pd.date_range("2024-01-01", periods=3))
    rf_annual = 0.05
    ex = excess_returns(r, rf_annual, periods_per_year=252)
    expected_rf = rf_annual / 252
    assert abs((r - ex).iloc[0, 0] - expected_rf) < 1e-12


def test_historical_mean_return_annualizes():
    r = pd.DataFrame({"A": np.full(252, 0.001)})  # 0.1% per day
    mu = historical_mean_return(r, annualize=True)
    assert abs(mu["A"] - 0.252) < 1e-3


def test_historical_var_positive_for_loss():
    r = pd.Series(np.random.default_rng(0).normal(0, 0.02, 1000))
    v = historical_var(r, 0.05)
    assert v > 0


def test_portfolio_metrics_keys():
    r = pd.Series(np.random.default_rng(1).normal(0.0005, 0.02, 500))
    m = portfolio_metrics(r, rf_annual=0.05)
    assert "sharpe" in m
    assert "sortino" in m
    assert "max_drawdown" in m
    assert m["max_drawdown"] <= 0  # drawdown is always negative


def test_max_drawdown_returns_series():
    r = pd.Series([0.01, -0.05, 0.02, -0.03], index=pd.date_range("2024-01-01", periods=4))
    info = max_drawdown(r)
    assert "dd_series" in info
    assert info["max_dd"] <= 0
