"""Multi-currency and FX hedging for the v1.0 build.

Handles:
- Native multi-currency positions (INR base, but positions can be in any currency)
- FX rate fetching and caching
- Optimal FX hedge ratio (minimize unhedged exposure subject to hedge cost)
- Carry trade considerations
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from data.adapters import fetch_fx_rate, fetch_prices


# ---------------------------------------------------------------------------
# FX rate access
# ---------------------------------------------------------------------------


def get_fx_rates(base: str = "INR", quote_currencies: list[str] | None = None) -> pd.Series:
    """Fetch current FX rates to convert each quote currency to base.

    Returns Series indexed by currency code, values = rate (1 unit of currency = X units of base).
    """
    if quote_currencies is None:
        quote_currencies = ["USD", "EUR", "GBP", "JPY", "CNY", "HKD", "SGD"]
    rates = {}
    for q in quote_currencies:
        if q == base:
            rates[q] = 1.0
        else:
            rates[q] = fetch_fx_rate(q, base)
    return pd.Series(rates, name=f"to_{base}")


def convert_to_base(amounts: dict[str, float], base: str = "INR", rates: pd.Series | None = None) -> pd.Series:
    """Convert a dict of {currency: amount} to the base currency."""
    if rates is None:
        rates = get_fx_rates(base, list(amounts.keys()))
    converted = {}
    for ccy, amt in amounts.items():
        r = rates.get(ccy, 1.0) if ccy != base else 1.0
        converted[ccy] = amt * r
    return pd.Series(converted, name=base)


# ---------------------------------------------------------------------------
# FX hedge optimization
# ---------------------------------------------------------------------------


@dataclass
class FXHedgeResult:
    """Result of the FX hedge optimization."""

    hedge_ratios: pd.Series  # per currency: fraction hedged (0 to 1)
    unhedged_exposure: float  # in base currency
    hedge_cost_annual: float  # estimated annual cost of hedging
    expected_benefit: float  # expected reduction in vol


def optimal_fx_hedge(
    portfolio: pd.Series,  # {ticker: weight} — for identifying currency exposures
    currency_exposures: pd.Series,  # {currency: weight in base} e.g. {"USD": 0.30, "INR": 0.70}
    carry_costs: pd.Series | None = None,  # {currency: annual carry cost of hedging} (e.g. India RBI rate diff)
    vol_targets: pd.Series | None = None,  # {currency: target vol contribution to portfolio}
    base: str = "INR",
) -> FXHedgeResult:
    """Compute optimal FX hedge ratios to minimize unhedged FX exposure subject to hedge cost.

    Heuristic: hedge enough of each currency so that the residual unhedged exposure
    contributes no more than `vol_target` of the portfolio vol (default 5% per currency).

    A more sophisticated version would minimize expected shortfall subject to cost.
    For the MVP, we use a simple cap-based heuristic.
    """
    if vol_targets is None:
        vol_targets = pd.Series(0.05, index=currency_exposures.index)  # 5% per currency

    if carry_costs is None:
        carry_costs = pd.Series(0.02, index=currency_exposures.index)  # 2% default

    hedge_ratios = pd.Series(0.0, index=currency_exposures.index)
    for ccy, exposure in currency_exposures.items():
        if ccy == base:
            continue
        # Heuristic: hedge enough to bring exposure to vol_target
        target = float(vol_targets.get(ccy, 0.05))
        if exposure <= target:
            hedge_ratios[ccy] = 0.0
        else:
            # Hedge (exposure - target) / exposure
            hedge_ratios[ccy] = float(min(1.0, (exposure - target) / exposure))

    unhedged = 0.0
    for ccy, h in hedge_ratios.items():
        unhedged += currency_exposures.get(ccy, 0) * (1 - h)
    # Base currency is by definition unhedged (it's the base)
    unhedged += currency_exposures.get(base, 0)

    # Estimate hedge cost
    hedge_cost = sum(
        hedge_ratios[ccy] * currency_exposures[ccy] * carry_costs.get(ccy, 0.02)
        for ccy in hedge_ratios.index
    )

    return FXHedgeResult(
        hedge_ratios=hedge_ratios,
        unhedged_exposure=float(unhedged),
        hedge_cost_annual=float(hedge_cost),
        expected_benefit=float(1 - unhedged),  # crude proxy
    )


# ---------------------------------------------------------------------------
# Multi-currency portfolio container
# ---------------------------------------------------------------------------


@dataclass
class MultiCurrencyPortfolio:
    """A portfolio with positions in multiple currencies."""

    name: str
    base_currency: str
    positions: dict[str, dict]  # ticker -> {qty, price, currency, asset_class, ...}

    def total_value_base(self) -> float:
        rates = get_fx_rates(self.base_currency)
        return sum(
            p["qty"] * p["price"] * rates.get(p.get("currency", self.base_currency), 1.0)
            for p in self.positions.values()
        )

    def currency_exposures(self) -> pd.Series:
        rates = get_fx_rates(self.base_currency)
        tv = self.total_value_base()
        if tv == 0:
            return pd.Series(dtype=float)
        agg = {}
        for p in self.positions.values():
            ccy = p.get("currency", self.base_currency)
            mv_base = p["qty"] * p["price"] * rates.get(ccy, 1.0)
            agg[ccy] = agg.get(ccy, 0) + mv_base / tv
        return pd.Series(agg, name=f"currency_weights_in_{self.base_currency}").sort_values(ascending=False)

    def to_dataframe(self) -> pd.DataFrame:
        rows = []
        for ticker, p in self.positions.items():
            rows.append({"ticker": ticker, **p})
        return pd.DataFrame(rows)
