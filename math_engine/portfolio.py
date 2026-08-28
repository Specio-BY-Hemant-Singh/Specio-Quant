"""Multi-portfolio management: house views, sleeves, aggregation.

Institutional platforms manage thousands of portfolios simultaneously. We
can't compete on scale, but we can provide the abstractions:
- Parent/child portfolios (model portfolio + sleeves)
- House views (centralized analyst views feed Black-Litterman)
- Sleeve aggregation
- Cross-portfolio consistency checks
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from .optimizers import Constraints


# ---------------------------------------------------------------------------
# Sleeves and views
# ---------------------------------------------------------------------------


@dataclass
class Sleeve:
    """A named sub-portfolio (e.g. "Equity Quality", "Crypto Momentum")."""

    name: str
    target_weight: float  # within the parent portfolio (sum to 1.0)
    optimizer: str = "Mean-Variance (MVO)"  # which optimizer to use
    constraints: Constraints = field(default_factory=Constraints)
    tickers: list[str] = field(default_factory=list)
    rebalance_freq: str = "M"  # 'D', 'W', 'M', 'Q'

    def __post_init__(self):
        self.id = str(uuid.uuid4())


@dataclass
class HouseView:
    """A centralized analyst view (used in Black-Litterman across portfolios).

    Example: "We expect RELIANCE.NS to return 18% over the next year"
    """

    ticker: str
    expected_return: float  # annualized
    confidence: float = 0.5  # 0 = low, 1 = high
    horizon: str = "1Y"
    source: str = "analyst"  # 'analyst', 'macro', 'ml_model', 'risk'
    author: str = "system"

    def __post_init__(self):
        self.id = str(uuid.uuid4())


# ---------------------------------------------------------------------------
# Multi-portfolio container
# ---------------------------------------------------------------------------


@dataclass
class PortfolioGroup:
    """Container for multiple related portfolios (the firm's book of business)."""

    name: str
    portfolios: dict[str, Any] = field(default_factory=dict)  # name -> Portfolio-like
    house_views: list[HouseView] = field(default_factory=list)
    sleeves: dict[str, Sleeve] = field(default_factory=dict)

    def add_view(self, view: HouseView):
        self.house_views.append(view)

    def add_sleeve(self, sleeve: Sleeve):
        self.sleeves[sleeve.name] = sleeve

    def aggregate_house_views(self) -> pd.DataFrame:
        """Return a DataFrame of all house views (one row per view)."""
        if not self.house_views:
            return pd.DataFrame()
        return pd.DataFrame(
            [
                {
                    "ticker": v.ticker,
                    "expected_return": v.expected_return,
                    "confidence": v.confidence,
                    "horizon": v.horizon,
                    "source": v.source,
                    "author": v.author,
                }
                for v in self.house_views
            ]
        )

    def get_views_for_ticker(self, ticker: str) -> list[HouseView]:
        return [v for v in self.house_views if v.ticker == ticker]

    def total_aum(self) -> float:
        """Sum of all portfolio market values across the group."""
        total = 0.0
        for p in self.portfolios.values():
            if hasattr(p, "total_value"):
                total += p.total_value
            elif isinstance(p, dict) and "total_value" in p:
                total += p["total_value"]
        return total

    def aum_summary(self) -> pd.DataFrame:
        """Per-portfolio AUM and position count."""
        rows = []
        for name, p in self.portfolios.items():
            tv = p.total_value if hasattr(p, "total_value") else p.get("total_value", 0.0)
            n = len(p.positions) if hasattr(p, "positions") else p.get("n_positions", 0)
            rows.append({"portfolio": name, "aum": tv, "n_positions": n})
        return pd.DataFrame(rows).sort_values("aum", ascending=False)

    def cross_portfolio_exposure(self, attribute: str = "asset_class") -> pd.DataFrame:
        """Aggregate exposure to a given attribute (asset_class, sector, country, currency)
        across all portfolios."""
        agg = {}
        for name, p in self.portfolios.items():
            positions = p.positions if hasattr(p, "positions") else p.get("positions", {})
            tv = p.total_value if hasattr(p, "total_value") else p.get("total_value", 0.0)
            if tv == 0:
                continue
            for pos in positions.values():
                key = getattr(pos, attribute, "Unknown") if hasattr(pos, attribute) else pos.get(attribute, "Unknown")
                w = (pos.market_value if hasattr(pos, "market_value") else pos.get("market_value", 0)) / tv
                agg[key] = agg.get(key, 0.0) + w
        return pd.DataFrame(
            [(k, v) for k, v in sorted(agg.items(), key=lambda x: -x[1])],
            columns=[attribute, "weight"],
        )
