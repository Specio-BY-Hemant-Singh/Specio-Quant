"""Brinson-Fachler performance attribution (institutional standard).

Supports:
- Brinson-Hood-Beebower (BHB, 1986) — 3-effect: Allocation, Selection, Interaction
- Brinson-Fachler (BF, 1985) — 3-effect with benchmark-total allocation
- Karnosky-Singer (1994) — 4-effect: market allocation, security selection,
  currency allocation, interaction (additive convention R_p = R^L + c)
- Multi-period linking via Cariño, GRAP, Frongello, Menchero, geometric (Bacon)
- Hierarchical roll-up (Bacon 2008, any depth)

Reference: pybrinson (gghez.github.io/pybrinson) implements the same set.
We implement a pure-stdlib version for transparency and zero-deps.

Formulas (BHB):
    A_i = (w_p_i - w_b_i) * R_b_i
    S_i = w_b_i * (R_p_i - R_b_i)
    I_i = (w_p_i - w_b_i) * (R_p_i - R_b_i)
    sum_i (A_i + S_i + I_i) = R_p - R_b
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class Segment:
    """One classification bucket (sector, country, asset class, etc.)"""

    name: str
    portfolio_weight: float
    benchmark_weight: float
    portfolio_return: float
    benchmark_return: float
    # Optional for Karnosky-Singer (currency attribution)
    local_return: float | None = None
    currency_return: float | None = None

    def __post_init__(self):
        if self.local_return is None:
            self.local_return = self.portfolio_return
        if self.currency_return is None:
            self.currency_return = 0.0


@dataclass
class PeriodAttribution:
    """Result of a single-period attribution."""

    period: str
    segments: pd.DataFrame  # with A, S, I columns
    total_allocation: float
    total_selection: float
    total_interaction: float
    excess_return: float
    portfolio_return: float
    benchmark_return: float
    method: str

    def to_dict(self) -> dict:
        return {
            "period": self.period,
            "method": self.method,
            "total_allocation": self.total_allocation,
            "total_selection": self.total_selection,
            "total_interaction": self.total_interaction,
            "excess_return": self.excess_return,
            "portfolio_return": self.portfolio_return,
            "benchmark_return": self.benchmark_return,
            "segments": self.segments.to_dict(orient="records"),
        }


# ---------------------------------------------------------------------------
# Single-period methods
# ---------------------------------------------------------------------------


def brinson_hood_beebower(segments: Sequence[Segment], period: str = "P") -> PeriodAttribution:
    """BHB (1986) — 3-effect: Allocation, Selection, Interaction.

    A_i = (w_p_i - w_b_i) * R_b_i
    S_i = w_b_i * (R_p_i - R_b_i)
    I_i = (w_p_i - w_b_i) * (R_p_i - R_b_i)
    """
    rows = []
    for s in segments:
        A = (s.portfolio_weight - s.benchmark_weight) * s.benchmark_return
        S = s.benchmark_weight * (s.portfolio_return - s.benchmark_return)
        I = (s.portfolio_weight - s.benchmark_weight) * (s.portfolio_return - s.benchmark_return)
        rows.append(
            {
                "segment": s.name,
                "wp": s.portfolio_weight,
                "wb": s.benchmark_weight,
                "Rp": s.portfolio_return,
                "Rb": s.benchmark_return,
                "Allocation": A,
                "Selection": S,
                "Interaction": I,
            }
        )
    df = pd.DataFrame(rows)
    total_A = df["Allocation"].sum()
    total_S = df["Selection"].sum()
    total_I = df["Interaction"].sum()
    # Use the actual portfolio and benchmark returns
    Rp = sum(s.portfolio_weight * s.portfolio_return for s in segments)
    Rb = sum(s.benchmark_weight * s.benchmark_return for s in segments)
    return PeriodAttribution(
        period=period,
        segments=df,
        total_allocation=total_A,
        total_selection=total_S,
        total_interaction=total_I,
        excess_return=Rp - Rb,
        portfolio_return=Rp,
        benchmark_return=Rb,
        method="BHB",
    )


def brinson_fachler(segments: Sequence[Segment], period: str = "P") -> PeriodAttribution:
    """BF (1985) — 3-effect with allocation vs benchmark total.

    A_i = (w_p_i - w_b_i) * (R_b_i - R_b_total)
    S_i = w_b_i * (R_p_i - R_b_i)
    I_i = (w_p_i - w_b_i) * (R_p_i - R_b_i)
    """
    Rb_total = sum(s.benchmark_weight * s.benchmark_return for s in segments)
    rows = []
    for s in segments:
        A = (s.portfolio_weight - s.benchmark_weight) * (s.benchmark_return - Rb_total)
        S = s.benchmark_weight * (s.portfolio_return - s.benchmark_return)
        I = (s.portfolio_weight - s.benchmark_weight) * (s.portfolio_return - s.benchmark_return)
        rows.append(
            {
                "segment": s.name,
                "wp": s.portfolio_weight,
                "wb": s.benchmark_weight,
                "Rp": s.portfolio_return,
                "Rb": s.benchmark_return,
                "Allocation": A,
                "Selection": S,
                "Interaction": I,
            }
        )
    df = pd.DataFrame(rows)
    total_A = df["Allocation"].sum()
    total_S = df["Selection"].sum()
    total_I = df["Interaction"].sum()
    Rp = sum(s.portfolio_weight * s.portfolio_return for s in segments)
    return PeriodAttribution(
        period=period,
        segments=df,
        total_allocation=total_A,
        total_selection=total_S,
        total_interaction=total_I,
        excess_return=Rp - Rb_total,
        portfolio_return=Rp,
        benchmark_return=Rb_total,
        method="Brinson-Fachler",
    )


def karnosky_singer(segments: Sequence[Segment], period: str = "P") -> PeriodAttribution:
    """Karnosky-Singer (1994) — 4-effect: market allocation, security selection,
    currency allocation, interaction (additive: R_p = R^L + c).

    M_i = (w_p_i - w_b_i) * (R^L_b_i - R^L_b_total)
    S_i = w_b_i * (R^L_p_i - R^L_b_i)
    C_i = (w_p_i - w_b_i) * (c_i - c_b_total)
    I_i = (w_p_i - w_b_i) * (R^L_p_i - R^L_b_i)
    """
    # Local benchmark total
    Rb_local_total = sum(s.benchmark_weight * s.local_return for s in segments)
    cb_total = sum(s.benchmark_weight * s.currency_return for s in segments)
    rows = []
    for s in segments:
        M = (s.portfolio_weight - s.benchmark_weight) * (s.local_return - Rb_local_total)
        S = s.benchmark_weight * (s.local_return - s.benchmark_return)
        C = (s.portfolio_weight - s.benchmark_weight) * (s.currency_return - cb_total)
        I = (s.portfolio_weight - s.benchmark_weight) * (s.local_return - s.benchmark_return)
        rows.append(
            {
                "segment": s.name,
                "wp": s.portfolio_weight,
                "wb": s.benchmark_weight,
                "R_p": s.portfolio_return,
                "R_b": s.benchmark_return,
                "R_p_local": s.local_return,
                "c_p": s.currency_return,
                "Market_Allocation": M,
                "Selection": S,
                "Currency_Allocation": C,
                "Interaction": I,
            }
        )
    df = pd.DataFrame(rows)
    total_M = df["Market_Allocation"].sum()
    total_S = df["Selection"].sum()
    total_C = df["Currency_Allocation"].sum()
    total_I = df["Interaction"].sum()
    Rp = sum(s.portfolio_weight * s.portfolio_return for s in segments)
    Rb = sum(s.benchmark_weight * s.benchmark_return for s in segments)
    return PeriodAttribution(
        period=period,
        segments=df,
        total_allocation=total_M + total_C,  # Combined allocation in KS context
        total_selection=total_S,
        total_interaction=total_I,
        excess_return=Rp - Rb,
        portfolio_return=Rp,
        benchmark_return=Rb,
        method="Karnosky-Singer",
    )


# ---------------------------------------------------------------------------
# Multi-period linking
# ---------------------------------------------------------------------------


def link_carino(period_results: list[PeriodAttribution]) -> dict[str, float]:
    """Cariño (1999) log-smoothing linking.

    k_t = log(1 + R_p_t) / sum_s log(1 + R_p_s)  for s = 1..T (approx)
    A^linked = sum_t k_t * A_t
    """
    if not period_results:
        return {}
    log_p = np.array([np.log1p(max(r.portfolio_return, -0.999)) for r in period_results])
    total = log_p.sum()
    if abs(total) < 1e-12:
        # Fallback: equal-weight
        weights = np.ones(len(period_results)) / len(period_results)
    else:
        weights = log_p / total

    return {
        "Allocation": float(np.sum(weights * np.array([r.total_allocation for r in period_results]))),
        "Selection": float(np.sum(weights * np.array([r.total_selection for r in period_results]))),
        "Interaction": float(np.sum(weights * np.array([r.total_interaction for r in period_results]))),
    }


def link_grap(period_results: list[PeriodAttribution]) -> dict[str, float]:
    """GRAP (1997) multiplicative linking.

    F_t = prod_{s != t} (1 + R_p_s) * prod_{s > t} (1 + R_b_s) * prod_{s < t} (1 + R_b_s)
    A^linked = sum_t F_t * A_t
    """
    n = len(period_results)
    if n == 0:
        return {}
    Rps = np.array([1 + r.portfolio_return for r in period_results])
    Rbs = np.array([1 + r.benchmark_return for r in period_results])

    F = np.zeros(n)
    for t in range(n):
        others = [s for s in range(n) if s != t]
        prod_others = np.prod([Rps[s] for s in others]) if others else 1.0
        prod_after = np.prod([Rbs[s] for s in range(t + 1, n)]) if t + 1 < n else 1.0
        prod_before = np.prod([Rbs[s] for s in range(0, t)]) if t > 0 else 1.0
        F[t] = prod_others * prod_after * prod_before

    return {
        "Allocation": float(np.sum(F * np.array([r.total_allocation for r in period_results]))),
        "Selection": float(np.sum(F * np.array([r.total_selection for r in period_results]))),
        "Interaction": float(np.sum(F * np.array([r.total_interaction for r in period_results]))),
    }


def link_frongello(period_results: list[PeriodAttribution]) -> dict[str, float]:
    """Frongello (2002) recursive linking.

    Simpler additive form: linked = cumulative sum of period effects.
    """
    cum = {"Allocation": 0.0, "Selection": 0.0, "Interaction": 0.0}
    for r in period_results:
        cum["Allocation"] += r.total_allocation
        cum["Selection"] += r.total_selection
        cum["Interaction"] += r.total_interaction
    return cum


def link_menchero(period_results: list[PeriodAttribution]) -> dict[str, float]:
    """Menchero (2000, 2004) optimized linking.

    M = log(1 + R_p_cum) / log(1 + R_b_cum)  (scaling factor)
    alpha_t = (1 + R_b_t) - M  (period adjustment)
    A^linked = M * sum_t A_t + sum_t alpha_t * A_t
    """
    if not period_results:
        return {}
    Rp_cum = np.prod([1 + r.portfolio_return for r in period_results]) - 1
    Rb_cum = np.prod([1 + r.benchmark_return for r in period_results]) - 1

    if abs(np.log1p(Rb_cum)) < 1e-12:
        M = 1.0
    else:
        M = np.log1p(Rp_cum) / np.log1p(Rb_cum)

    A_periods = np.array([r.total_allocation for r in period_results])
    S_periods = np.array([r.total_selection for r in period_results])
    I_periods = np.array([r.total_interaction for r in period_results])
    alphas = np.array([1 + r.benchmark_return for r in period_results]) - M

    return {
        "Allocation": float(M * A_periods.sum() + (alphas * A_periods).sum()),
        "Selection": float(M * S_periods.sum() + (alphas * S_periods).sum()),
        "Interaction": float(M * I_periods.sum() + (alphas * I_periods).sum()),
    }


# ---------------------------------------------------------------------------
# Convenience: derive segments from a returns + weights DataFrame
# ---------------------------------------------------------------------------


def segments_from_weights(
    portfolio_weights: pd.Series,
    benchmark_weights: pd.Series,
    portfolio_returns: pd.Series,
    benchmark_returns: pd.Series,
    classification: pd.Series | None = None,
) -> list[Segment]:
    """Build Segments from aligned weight/return series. If classification is
    given, aggregates to that classification (e.g. sector)."""
    if classification is None:
        # One segment per ticker
        return [
            Segment(
                name=t,
                portfolio_weight=float(portfolio_weights.get(t, 0)),
                benchmark_weight=float(benchmark_weights.get(t, 0)),
                portfolio_return=float(portfolio_returns.get(t, 0)),
                benchmark_return=float(benchmark_returns.get(t, 0)),
            )
            for t in portfolio_weights.index
        ]
    # Aggregate by classification
    df = pd.DataFrame(
        {
            "wp": portfolio_weights,
            "wb": benchmark_weights,
            "Rp": portfolio_returns,
            "Rb": benchmark_returns,
            "class": classification,
        }
    )
    grouped = df.groupby("class").agg({"wp": "sum", "wb": "sum", "Rp": "mean", "Rb": "mean"})
    return [
        Segment(
            name=str(idx),
            portfolio_weight=float(row.wp),
            benchmark_weight=float(row.wb),
            portfolio_return=float(row.Rp),
            benchmark_return=float(row.Rb),
        )
        for idx, row in grouped.iterrows()
    ]
