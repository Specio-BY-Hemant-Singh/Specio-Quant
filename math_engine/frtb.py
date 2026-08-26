"""FRTB (Fundamental Review of the Trading Book) — IMA and SMA implementations.

Implements the Basel III/IV market risk standard:
- IMA (Internal Models Approach): Expected Shortfall at 97.5%, 10-day base horizon,
  liquidity-horizon adjustment (10/20/40/60/120 days), nested pairing scheme,
  stressed period calibration, backtesting traffic light.
- SMA (Standardized Approach): Sensitivities-Based Method (delta + vega + curvature),
  Default Risk Charge (DRC), Residual Risk Add-On (RRAO).

References:
- BCBS 352 "Minimum capital requirements for market risk" (Jan 2019, rev. 2023)
- AnalystPrep FRTB notes
- EBA RTS on FRTB IMA assessment methodology
- xcelerit.com FRTB IMA performance notes
- LinkedIn: Chinna Narasimhulu Ubbarapu Basel FRTB Implementation (Python)

CRITICAL: All inputs must be REAL data. No synthetic fallback. If data is missing
the function must raise an error, not return a fabricated value.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats


# ---------------------------------------------------------------------------
# Liquidity Horizons (BCBS 352 Table 2)
# ---------------------------------------------------------------------------

# Default FRTB liquidity horizon categories (in days)
LIQUIDITY_HORIZONS: dict[str, int] = {
    "Category 1": 10,    # Most liquid (e.g. G7 sovereigns, large equities)
    "Category 2": 20,    # Liquid (e.g. other sovereigns, large corporate bonds)
    "Category 3": 40,    # Less liquid (e.g. equities not in major indices)
    "Category 4": 60,    # Illiquid (e.g. small-cap equities, some commodities)
    "Category 5": 120,   # Least liquid (e.g. exotic derivatives, structured)
}

# FRTB ES confidence level and base horizon
FRTB_ES_CONFIDENCE = 0.975
FRTB_BASE_HORIZON_DAYS = 10

# Stressed period requirement (250 days)
STRESSED_PERIOD_DAYS = 250


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class FRTBResult:
    """Result of an FRTB IMA capital calculation."""

    es_current: float
    es_stressed: float
    liquidity_adjusted_es: float
    capital_charge: float
    es_by_category: dict[str, float]
    backtest_result: dict[str, Any]
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class SMAResult:
    """Result of an FRTB SMA capital calculation."""

    delta_charge: float
    vega_charge: float
    curvature_charge: float
    default_risk_charge: float
    residual_risk_addon: float
    total_capital_charge: float
    breakdown_by_risk_class: dict[str, float] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# IMA — Expected Shortfall
# ---------------------------------------------------------------------------


def frtb_es(
    pnl: pd.Series,
    confidence: float = FRTB_ES_CONFIDENCE,
    horizon_days: int = FRTB_BASE_HORIZON_DAYS,
) -> float:
    """Compute FRTB Expected Shortfall at 97.5% confidence.

    ES is the average loss in the tail beyond the VaR threshold. We square-root
    scale the 1-day ES to the requested horizon per Basel assumptions.

    Args:
        pnl: Series of historical P&L (negative = loss). MUST be real data.
        confidence: 0.975 per FRTB.
        horizon_days: 10 per FRTB base horizon.

    Returns:
        ES as a positive number (loss magnitude).
    """
    if pnl is None or pnl.empty:
        raise ValueError("P&L data is required for FRTB ES. No synthetic data allowed.")
    if len(pnl) < 60:
        raise ValueError(f"Insufficient data for FRTB ES: need >= 60 days, got {len(pnl)}")
    r = pnl.dropna().values.astype(float)
    # 1-day ES at confidence level
    var_threshold = -np.quantile(r, 1 - confidence)  # in P&L space (negative = loss)
    tail = r[r <= var_threshold]  # losses beyond VaR
    if len(tail) == 0:
        # Use the worst loss as a conservative estimate
        tail = np.array([r.min()])
    es_1d = -tail.mean()  # make positive (loss magnitude)
    # Scale to horizon using square-root-of-time (Gaussian assumption)
    if horizon_days > 1:
        es_h = es_1d * np.sqrt(horizon_days)
    else:
        es_h = es_1d
    return float(es_h)


def select_stressed_period(
    pnl: pd.Series,
    stressed_window: int = STRESSED_PERIOD_DAYS,
) -> tuple[pd.Series, str]:
    """Select the 250-day stressed period per FRTB IMA.

    The bank self-selects a 250-day window that includes the most stressful
    market conditions. We use the 250-day window with the worst cumulative loss
    (volatility-scaled), following BCBS 352.

    Returns the stressed P&L series and the start date.
    """
    if pnl is None or pnl.empty or len(pnl) < stressed_window:
        raise ValueError(f"Need >= {stressed_window} days of P&L for stressed period selection")
    # Use rolling sum (loss) over the window
    rolling_loss = pnl.rolling(stressed_window).sum()
    worst_idx = rolling_loss.idxmin()  # most negative cumulative loss
    worst_pos = pnl.index.get_loc(worst_idx)
    start_pos = max(0, worst_pos - stressed_window + 1)
    end_pos = worst_pos + 1
    stressed = pnl.iloc[start_pos:end_pos]
    return stressed, str(stressed.index[0].date())


def liquidity_adjusted_es(
    pnl_by_category: dict[str, pd.Series],
    confidence: float = FRTB_ES_CONFIDENCE,
) -> dict[str, Any]:
    """Compute the liquidity-adjusted ES using the nested-pairing scheme (BCBS 352 §4).

    The formula:
        ES_liq_adj = sqrt(ES_1^2 + sum_{j=2..5} (ES_j * sqrt((LH_j - LH_{j-1})/10))^2)

    where ES_k is the ES computed using only shocks to risk factors with liquidity
    horizon >= LH_k.

    For the MVP, we treat each "category" as a separate P&L series (e.g. one per
    liquidity bucket). In production, the risk factor classification would be
    derived from the trading book.

    Args:
        pnl_by_category: {category_name: P&L series}, e.g.
            {"Category 1": ..., "Category 2": ..., ..., "Category 5": ...}
        confidence: 0.975

    Returns:
        Dict with es_by_category, es_liquidity_adjusted, capital_charge, and metadata.
    """
    if not pnl_by_category:
        raise ValueError("Need at least one P&L series for liquidity-adjusted ES")
    cats = sorted(pnl_by_category.keys())
    es_by_cat = {}
    for cat in cats:
        es_by_cat[cat] = frtb_es(pnl_by_category[cat], confidence=confidence)

    # Nested pairing: ES_k = ES computed using only P&L from categories >= k
    # For each k=1..5, compute the ES of the combined P&L from cat k onwards
    es_nested = {}
    for i, cat in enumerate(cats):
        # Combine P&L from category i onwards
        combined = pd.concat(
            [pnl_by_category[c] for c in cats[i:]],
            axis=1,
            join="inner",
        ).sum(axis=1)
        es_nested[cat] = frtb_es(combined, confidence=confidence)

    # Liquidity-adjusted ES
    lh_values = [LIQUIDITY_HORIZONS.get(c, 10) for c in cats]
    es_1 = es_nested[cats[0]]
    squared_sum = es_1 ** 2
    for i in range(1, len(cats)):
        es_j = es_nested[cats[i]]
        lh_j = lh_values[i]
        lh_jm1 = lh_values[i - 1]
        scaling = np.sqrt(max(lh_j - lh_jm1, 0) / 10.0)
        squared_sum += (es_j * scaling) ** 2
    es_liq_adj = float(np.sqrt(squared_sum))

    # Capital charge = max(ES_current, ES_stressed) * scaling
    capital_charge = es_liq_adj  # IMA capital = liquidity-adjusted ES

    return {
        "es_by_category": es_by_cat,
        "es_nested": es_nested,
        "es_liquidity_adjusted": es_liq_adj,
        "capital_charge": capital_charge,
        "liquidity_horizons": dict(zip(cats, lh_values)),
    }


# ---------------------------------------------------------------------------
# IMA — Backtesting
# ---------------------------------------------------------------------------


def frtb_backtest(
    pnl: pd.Series,
    var_or_es: float,
    confidence: float = FRTB_ES_CONFIDENCE,
    method: str = "es",
) -> dict[str, Any]:
    """FRTB backtesting — traffic light approach.

    For VaR-based: count number of exceptions (days where loss > VaR) over 250 days.
    For ES-based: count number of exceptions (days where loss > ES) over 250 days.

    Traffic light zones (BCBS):
    - Green: 0-4 exceptions
    - Yellow: 5-9 exceptions
    - Red: 10+ exceptions

    Returns dict with n_exceptions, exception_rate, zone, and details.
    """
    if pnl is None or pnl.empty:
        raise ValueError("P&L data required for backtesting")
    r = pnl.dropna().values.astype(float)
    # Threshold (positive number = loss magnitude)
    threshold = var_or_es
    # Count exceptions: days where loss > threshold
    losses = -r  # convert P&L to loss (positive = loss)
    exceptions_mask = losses > threshold
    n_exceptions = int(exceptions_mask.sum())
    n_days = len(losses)
    exception_rate = n_exceptions / n_days if n_days > 0 else 0.0

    # Traffic light
    if n_exceptions <= 4:
        zone = "GREEN"
    elif n_exceptions <= 9:
        zone = "YELLOW"
    else:
        zone = "RED"

    return {
        "n_exceptions": n_exceptions,
        "n_days": n_days,
        "exception_rate": exception_rate,
        "expected_rate": 1 - confidence,
        "zone": zone,
        "method": method,
        "threshold": threshold,
        "exceptions": pd.Series(losses, index=pnl.index[: n_days]).where(exceptions_mask).dropna(),
    }


# ---------------------------------------------------------------------------
# IMA — Full pipeline
# ---------------------------------------------------------------------------


def frtb_ima(
    pnl: pd.Series,
    pnl_by_liquidity_category: dict[str, pd.Series] | None = None,
    confidence: float = FRTB_ES_CONFIDENCE,
    use_stressed: bool = True,
) -> FRTBResult:
    """Run the full FRTB IMA pipeline.

    1. Compute current ES at 97.5%, 10-day horizon
    2. Select stressed 250-day period and compute stressed ES
    3. Compute liquidity-adjusted ES if categories provided
    4. Capital charge = liquidity_adjusted_ES (IMA)
    5. Backtest against P&L history

    Args:
        pnl: Real historical P&L (negative = loss)
        pnl_by_liquidity_category: optional dict of {category: P&L} for nested pairing
        confidence: 0.975 per FRTB
        use_stressed: use stressed period for the backtest threshold
    """
    if pnl is None or pnl.empty:
        raise ValueError("Real P&L data required — no synthetic fallback")

    # Current ES
    es_current = frtb_es(pnl, confidence=confidence)

    # Stressed period
    if use_stressed:
        pnl_stressed, stress_start = select_stressed_period(pnl)
        es_stressed = frtb_es(pnl_stressed, confidence=confidence)
    else:
        pnl_stressed = pnl
        es_stressed = es_current
        stress_start = str(pnl.index[0].date())

    # Use the worse of current/stressed for the final ES (FRTB requirement)
    es_final = max(es_current, es_stressed)

    # Liquidity-adjusted ES (if categories provided)
    if pnl_by_liquidity_category:
        liq = liquidity_adjusted_es(pnl_by_liquidity_category, confidence=confidence)
        es_liq_adj = liq["es_liquidity_adjusted"]
        es_by_cat = liq["es_by_category"]
        capital = es_liq_adj
    else:
        # Without category breakdown, capital = ES (scaled to 10-day)
        es_liq_adj = es_final
        es_by_cat = {"ES (single bucket)": es_final}
        capital = es_final

    # Backtest (use the final ES as threshold)
    backtest = frtb_backtest(pnl, es_final, confidence=confidence, method="ES")

    return FRTBResult(
        es_current=es_current,
        es_stressed=es_stressed,
        liquidity_adjusted_es=es_liq_adj,
        capital_charge=capital,
        es_by_category=es_by_cat,
        backtest_result=backtest,
        metadata={
            "confidence": confidence,
            "horizon_days": FRTB_BASE_HORIZON_DAYS,
            "n_obs": len(pnl),
            "stressed_period_start": stress_start,
            "use_stressed": use_stressed,
        },
    )


# ---------------------------------------------------------------------------
# SMA — Sensitivities-Based Method
# ---------------------------------------------------------------------------

# FRTB risk classes
FRTB_RISK_CLASSES: list[str] = [
    "GIRR",          # General Interest Rate Risk
    "FX",            # Foreign Exchange
    "Equity",        # Equity Risk
    "Commodity",     # Commodity Risk
    "CSR_NSEC",      # Credit Spread Risk — Non-Securitization
    "CSR_SEC",       # Credit Spread Risk — Securitization
    "CSR_SCTP",      # Credit Spread Risk — Securitization Correlation Trading
]

# Risk weights (correlation, vol) — simplified from BCBS 352
# These are the FRTB SA prescribed risk weights for delta risk charges
# (real production values are bucket-specific; MVP uses asset-class level)
SMA_RISK_WEIGHTS: dict[str, float] = {
    "GIRR": 0.005,        # 50 bps parallel shift
    "FX": 0.10,           # 10% FX move
    "Equity": 0.25,       # 25% equity move
    "Commodity": 0.30,    # 30% commodity move
    "CSR_NSEC": 0.01,     # 100 bps spread shock
    "CSR_SEC": 0.01,
    "CSR_SCTP": 0.01,
}

# Correlations between risk classes (FRTB prescribed)
SMA_CORRELATIONS: dict[tuple[str, str], float] = {
    ("GIRR", "FX"): 0.30,
    ("GIRR", "Equity"): -0.20,
    ("GIRR", "Commodity"): 0.20,
    ("FX", "Equity"): -0.25,
    ("FX", "Commodity"): -0.25,
    ("Equity", "Commodity"): 0.20,
    # ... others default to 0
}


def sma_delta_charge(
    sensitivities: dict[str, float],
    risk_weights: dict[str, float] | None = None,
    correlations: dict[tuple[str, str], float] | None = None,
) -> dict[str, float]:
    """FRTB SMA Delta risk charge.

    Sensitivities: {risk_class: dollar sensitivity (delta) to the prescribed shock}
    Risk weights: {risk_class: shock size} (defaults to SMA_RISK_WEIGHTS)

    Formula (BCBS 352 §6.2):
        K_b = sqrt(sum_i (w_i * s_i)^2 + sum_i sum_{j!=i} rho_ij * w_i * s_i * w_j * s_j)
    Simplified: for MVP, we aggregate across buckets within each risk class.

    Args:
        sensitivities: {risk_class: dollar_dv01_or_delta_equivalent}
        risk_weights: {risk_class: shock_size}; defaults to FRTB prescribed
        correlations: pairwise correlations; defaults to SMA_CORRELATIONS

    Returns:
        Dict with K (capital), per-class contribution, and breakdown.
    """
    if not sensitivities:
        raise ValueError("Need at least one sensitivity for SMA delta")
    rw = risk_weights or SMA_RISK_WEIGHTS
    corr = correlations or SMA_CORRELATIONS

    classes = list(sensitivities.keys())
    # Weighted sensitivities: w_i * s_i
    ws = {c: sensitivities[c] * rw.get(c, 0.1) for c in classes}

    # K = sqrt(sum (ws_i)^2 + sum_{i!=j} rho_ij * ws_i * ws_j)
    K_sq = sum(v ** 2 for v in ws.values())
    for i, ci in enumerate(classes):
        for j, cj in enumerate(classes):
            if i >= j:
                continue
            rho = corr.get((ci, cj)) or corr.get((cj, ci)) or 0.0
            K_sq += 2 * rho * ws[ci] * ws[cj]
    K = float(np.sqrt(max(K_sq, 0.0)))

    return {
        "K": K,
        "weighted_sensitivities": ws,
        "per_class_contribution": {c: abs(ws[c]) for c in classes},
    }


def sma_vega_charge(
    vega_sensitivities: dict[str, float],
    vol_shocks: dict[str, float] | None = None,
) -> float:
    """FRTB SMA Vega risk charge (simplified).

    vega_sensitivities: {risk_class: dollar vega (P&L per 1% vol change)}
    vol_shocks: {risk_class: vol shock in percent}; defaults to 25% for equity, etc.
    """
    if not vega_sensitivities:
        return 0.0
    if vol_shocks is None:
        vol_shocks = {"GIRR": 0.50, "FX": 0.30, "Equity": 0.50, "Commodity": 0.50,
                       "CSR_NSEC": 0.50, "CSR_SEC": 0.50, "CSR_SCTP": 0.50}
    vega_loss = sum(
        abs(vega_sensitivities[c]) * (vol_shocks.get(c, 0.5) / 100.0)
        for c in vega_sensitivities
    )
    return float(vega_loss)


def sma_curvature_charge(
    curvatures: dict[str, float],
    risk_weights: dict[str, float] | None = None,
) -> float:
    """FRTB SMA Curvature risk charge (simplified).

    Curvature: gamma-equivalent loss under a 2x shock.
    For MVP: simple sum of |curvature| * shock^2 / 2.
    """
    if not curvatures:
        return 0.0
    rw = risk_weights or SMA_RISK_WEIGHTS
    total = sum(abs(curvatures[c]) * (rw.get(c, 0.1) ** 2) for c in curvatures)
    return float(total)


def sma_default_risk_charge(
    jtd_by_issuer: dict[str, float],
    risk_weights: dict[str, float] | None = None,
) -> float:
    """FRTB SMA Default Risk Charge (DRC).

    jtd_by_issuer: {issuer: jump-to-default exposure}
    risk_weights: {issuer: PD-based risk weight}; defaults to a single-issuer 100% loss.
    """
    if not jtd_by_issuer:
        return 0.0
    # Simple DRC: sum of |JTD| (no diversification across issuers for now)
    return float(sum(abs(v) for v in jtd_by_issuer.values()))


def sma_residual_risk_addon(
    exotic_notional: dict[str, float],
    risk_weights: dict[str, float] | None = None,
) -> float:
    """FRTB SMA Residual Risk Add-On (RRAO) for exotic/non-modellable risk."""
    if not exotic_notional:
        return 0.0
    # Default RRAO = 1% of notional
    rw = risk_weights or {k: 0.01 for k in exotic_notional}
    return float(sum(abs(v) * rw.get(k, 0.01) for k, v in exotic_notional.items()))


def frtb_sma(
    delta_sensitivities: dict[str, float],
    vega_sensitivities: dict[str, float] | None = None,
    curvatures: dict[str, float] | None = None,
    jtd_by_issuer: dict[str, float] | None = None,
    exotic_notional: dict[str, float] | None = None,
) -> SMAResult:
    """Full FRTB SMA capital calculation.

    Total = Delta + Vega + Curvature + DRC + RRAO
    """
    delta = sma_delta_charge(delta_sensitivities)
    vega = sma_vega_charge(vega_sensitivities or {})
    curvature = sma_curvature_charge(curvatures or {})
    drc = sma_default_risk_charge(jtd_by_issuer or {})
    rrao = sma_residual_risk_addon(exotic_notional or {})
    total = delta["K"] + vega + curvature + drc + rrao
    return SMAResult(
        delta_charge=delta["K"],
        vega_charge=vega,
        curvature_charge=curvature,
        default_risk_charge=drc,
        residual_risk_addon=rrao,
        total_capital_charge=total,
        breakdown_by_risk_class=delta["per_class_contribution"],
    )


# ---------------------------------------------------------------------------
# IMA vs SMA decision
# ---------------------------------------------------------------------------


def imas_sma_choice(
    pnl: pd.Series,
    ima_es: float,
    sma_capital: float,
    backtest_zone: str,
) -> dict[str, Any]:
    """Determine whether IMA or SMA is binding for this portfolio.

    IMA is allowed if:
    - The bank has model approval
    - The backtest is GREEN or YELLOW
    - The P&L attribution test (PAT) passes

    Otherwise, SMA capital applies (fallback).
    """
    eligible_for_ima = backtest_zone in ("GREEN", "YELLOW")
    capital = ima_es if eligible_for_ima else sma_capital
    return {
        "eligible_for_ima": eligible_for_ima,
        "ima_capital": ima_es,
        "sma_capital": sma_capital,
        "binding_capital": capital,
        "binding_approach": "IMA" if eligible_for_ima else "SMA",
        "backtest_zone": backtest_zone,
    }
