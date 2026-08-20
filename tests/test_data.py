"""Optimizer tests (require scipy + cvxpy)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

try:
    from math_engine.optimizers import (
        EqualWeightOptimizer,
        InverseVolOptimizer,
        HRPOptimizer,
        MeanVarianceOptimizer,
    )
    from math_engine.returns import simple_returns
except ImportError as e:
    pytest.skip(f"Missing dependency: {e}", allow_module_level=True)


def make_returns(n_assets: int = 4, n_days: int = 500, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2022-01-01", periods=n_days)
    data = rng.normal(0.0005, 0.02, size=(n_days, n_assets))
    return pd.DataFrame(data, index=dates, columns=[f"A{i}" for i in range(n_assets)])


def test_equal_weight_sums_to_one():
    r = make_returns()
    opt = EqualWeightOptimizer().fit(r)
    res = opt.optimize()
    assert abs(res.weights.sum() - 1.0) < 1e-6
    assert all(res.weights > 0)


def test_inverse_vol_long_only():
    r = make_returns()
    opt = InverseVolOptimizer().fit(r)
    res = opt.optimize()
    assert abs(res.weights.sum() - 1.0) < 1e-6
    assert all(res.weights >= 0)


def test_mvo_long_only():
    r = make_returns()
    opt = MeanVarianceOptimizer(objective="min_vol").fit(r)
    res = opt.optimize()
    assert abs(res.weights.sum() - 1.0) < 1e-4
    assert all(res.weights >= 0)


def test_hrp_recursive_bisection_sums_to_one():
    r = make_returns()
    opt = HRPOptimizer().fit(r)
    res = opt.optimize()
    assert abs(res.weights.sum() - 1.0) < 1e-4
    assert all(res.weights >= 0)
