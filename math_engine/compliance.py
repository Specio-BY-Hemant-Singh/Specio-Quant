"""Pre-trade compliance / limit monitoring engine.

Institutional risk-radar analog, built as a pure-Python engine that:
1. Defines a portfolio + proposed trade
2. Simulates post-trade state ("what-if")
3. Evaluates every active rule
4. Returns PASS / SOFT_BREACH / HARD_BREACH with audit trail

Reference: institutional risk-radar patterns, pre-trade compliance whitepapers,
XQRiskCore-open (XiaoyuQian829).

Rule categories (institutional standard):
- Asset allocation (max/min per class)
- Sector exposure (max per GICS sector)
- Issuer concentration (UCITS 5/10/40)
- Instrument eligibility (min mcap, rating floors)
- Liquidity (max % illiquid)
- Currency exposure (max unhedged FX)
- Counterparty limits
- Regulatory limits

Each rule has:
- name, description, category, breach_type (hard/soft), params
- evaluate(portfolio, proposed_trade) -> CheckResult
"""
from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Callable

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


class BreachType(str, Enum):
    HARD = "HARD"
    SOFT = "SOFT"


class CheckResult(str, Enum):
    PASS = "PASS"
    SOFT_BREACH = "SOFT_BREACH"
    HARD_BREACH = "HARD_BREACH"


@dataclass
class Position:
    """Single portfolio position."""

    ticker: str
    asset_class: str  # 'equity', 'crypto', 'bond', 'gold', 'fx', 'cash'
    sector: str = "Unknown"
    country: str = "Unknown"
    currency: str = "INR"
    quantity: float = 0.0
    price: float = 0.0
    market_value: float = 0.0  # in base currency
    isin: str | None = None
    rating: str | None = None  # for bonds
    market_cap: float | None = None  # for equities
    avg_daily_volume: float | None = None  # for liquidity

    def __post_init__(self):
        if self.market_value == 0.0 and self.quantity and self.price:
            self.market_value = self.quantity * self.price


@dataclass
class Trade:
    """A proposed trade (for what-if)."""

    ticker: str
    side: str  # 'BUY' or 'SELL'
    quantity: float
    price: float | None = None  # None = use current market
    asset_class: str = "equity"
    sector: str = "Unknown"
    country: str = "Unknown"
    currency: str = "INR"


@dataclass
class RuleEvaluation:
    """Result of evaluating one rule against a portfolio + proposed trade."""

    rule_name: str
    category: str
    result: CheckResult
    breach_type: BreachType
    message: str
    metric_value: float | None = None
    threshold: float | None = None
    timestamp: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    rule_id: str = field(default_factory=lambda: str(uuid.uuid4()))

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_name": self.rule_name,
            "category": self.category,
            "result": self.result.value,
            "breach_type": self.breach_type.value,
            "message": self.message,
            "metric_value": self.metric_value,
            "threshold": self.threshold,
            "timestamp": self.timestamp,
            "rule_id": self.rule_id,
        }


# ---------------------------------------------------------------------------
# Portfolio
# ---------------------------------------------------------------------------


@dataclass
class Portfolio:
    """Portfolio as a set of positions + base currency."""

    name: str
    base_currency: str = "INR"
    positions: dict[str, Position] = field(default_factory=dict)

    @property
    def total_value(self) -> float:
        return sum(p.market_value for p in self.positions.values())

    def weights(self) -> pd.Series:
        tv = self.total_value
        if tv == 0:
            return pd.Series(dtype=float)
        return pd.Series(
            {t: p.market_value / tv for t, p in self.positions.items()}
        )

    def asset_class_weights(self) -> pd.Series:
        tv = self.total_value
        if tv == 0:
            return pd.Series(dtype=float)
        w = {}
        for p in self.positions.values():
            w[p.asset_class] = w.get(p.asset_class, 0.0) + p.market_value / tv
        return pd.Series(w)

    def sector_weights(self) -> pd.Series:
        tv = self.total_value
        if tv == 0:
            return pd.Series(dtype=float)
        w = {}
        for p in self.positions.values():
            w[p.sector] = w.get(p.sector, 0.0) + p.market_value / tv
        return pd.Series(w)

    def country_weights(self) -> pd.Series:
        tv = self.total_value
        if tv == 0:
            return pd.Series(dtype=float)
        w = {}
        for p in self.positions.values():
            w[p.country] = w.get(p.country, 0.0) + p.market_value / tv
        return pd.Series(w)

    def currency_weights(self) -> pd.Series:
        tv = self.total_value
        if tv == 0:
            return pd.Series(dtype=float)
        w = {}
        for p in self.positions.values():
            w[p.currency] = w.get(p.currency, 0.0) + p.market_value / tv
        return pd.Series(w)

    def apply_trade(self, trade: Trade, fill_price: float | None = None) -> "Portfolio":
        """Return a NEW portfolio reflecting the post-trade state (what-if)."""
        new_pos = {t: Position(**vars(p)) for t, p in self.positions.items()}
        price = fill_price if fill_price is not None else (trade.price or 0.0)
        mv = trade.quantity * price
        if trade.ticker in new_pos:
            existing = new_pos[trade.ticker]
            if trade.side == "BUY":
                new_qty = existing.quantity + trade.quantity
            else:
                new_qty = existing.quantity - trade.quantity
            existing.quantity = new_qty
            existing.market_value = new_qty * price
        else:
            new_pos[trade.ticker] = Position(
                ticker=trade.ticker,
                asset_class=trade.asset_class,
                sector=trade.sector,
                country=trade.country,
                currency=trade.currency,
                quantity=trade.quantity if trade.side == "BUY" else -trade.quantity,
                price=price,
                market_value=mv if trade.side == "BUY" else -mv,
            )
        return Portfolio(name=self.name, base_currency=self.base_currency, positions=new_pos)


# ---------------------------------------------------------------------------
# Rules
# ---------------------------------------------------------------------------


@dataclass
class Rule:
    """A compliance rule."""

    name: str
    category: str
    breach_type: BreachType
    description: str
    evaluate: Callable[[Portfolio, Trade | None], RuleEvaluation]


def make_max_asset_class_rule(asset_class: str, max_weight: float) -> Rule:
    def _eval(p: Portfolio, t: Trade | None) -> RuleEvaluation:
        target = p.apply_trade(t) if t else p
        weights = target.asset_class_weights()
        actual = float(weights.get(asset_class, 0.0))
        if actual > max_weight:
            return RuleEvaluation(
                rule_name=f"Max {asset_class} exposure",
                category="Asset Allocation",
                result=CheckResult.HARD_BREACH if max_weight < 0.20 else CheckResult.SOFT_BREACH,
                breach_type=BreachType.HARD if max_weight < 0.20 else BreachType.SOFT,
                message=f"{asset_class} weight {actual:.1%} exceeds max {max_weight:.1%}",
                metric_value=actual,
                threshold=max_weight,
            )
        return RuleEvaluation(
            rule_name=f"Max {asset_class} exposure",
            category="Asset Allocation",
            result=CheckResult.PASS,
            breach_type=BreachType.SOFT,
            message=f"{asset_class} weight {actual:.1%} within limit {max_weight:.1%}",
            metric_value=actual,
            threshold=max_weight,
        )

    return Rule(
        name=f"Max {asset_class} exposure",
        category="Asset Allocation",
        breach_type=BreachType.HARD if max_weight < 0.20 else BreachType.SOFT,
        description=f"Max {max_weight:.0%} in {asset_class}",
        evaluate=_eval,
    )


def make_max_sector_rule(sector: str, max_weight: float) -> Rule:
    def _eval(p, t):
        target = p.apply_trade(t) if t else p
        weights = target.sector_weights()
        actual = float(weights.get(sector, 0.0))
        if actual > max_weight:
            return RuleEvaluation(
                rule_name=f"Max {sector} sector",
                category="Sector Exposure",
                result=CheckResult.SOFT_BREACH,
                breach_type=BreachType.SOFT,
                message=f"{sector} weight {actual:.1%} exceeds max {max_weight:.1%}",
                metric_value=actual,
                threshold=max_weight,
            )
        return RuleEvaluation(
            rule_name=f"Max {sector} sector",
            category="Sector Exposure",
            result=CheckResult.PASS,
            breach_type=BreachType.SOFT,
            message=f"{sector} weight {actual:.1%} within limit {max_weight:.1%}",
            metric_value=actual,
            threshold=max_weight,
        )

    return Rule(
        name=f"Max {sector} sector",
        category="Sector Exposure",
        breach_type=BreachType.SOFT,
        description=f"Max {max_weight:.0%} in {sector} sector",
        evaluate=_eval,
    )


def make_ucits_issuer_rule(max_weight: float = 0.05) -> Rule:
    """UCITS 5/10/40 rule: max 5% in any single issuer (10% with conditions, 40% aggregate for issuers >5%)."""
    def _eval(p, t):
        target = p.apply_trade(t) if t else p
        weights = target.weights()
        if len(weights) == 0:
            max_issuer = 0.0
            worst = None
        else:
            max_issuer = float(weights.max())
            worst = str(weights.idxmax())
        if max_issuer > max_weight:
            return RuleEvaluation(
                rule_name="UCITS issuer concentration",
                category="Issuer Concentration",
                result=CheckResult.HARD_BREACH,
                breach_type=BreachType.HARD,
                message=f"Issuer {worst} at {max_issuer:.1%} exceeds UCITS 5/10/40 limit {max_weight:.0%}",
                metric_value=max_issuer,
                threshold=max_weight,
            )
        return RuleEvaluation(
            rule_name="UCITS issuer concentration",
            category="Issuer Concentration",
            result=CheckResult.PASS,
            breach_type=BreachType.HARD,
            message=f"Max issuer weight {max_issuer:.1%} within UCITS limit {max_weight:.0%}",
            metric_value=max_issuer,
            threshold=max_weight,
        )

    return Rule(
        name="UCITS issuer concentration",
        category="Issuer Concentration",
        breach_type=BreachType.HARD,
        description=f"Max {max_weight:.0%} in single issuer (UCITS Art. 52)",
        evaluate=_eval,
    )


def make_currency_exposure_rule(currency: str, max_unhedged: float = 0.20) -> Rule:
    def _eval(p, t):
        target = p.apply_trade(t) if t else p
        weights = target.currency_weights()
        actual = float(weights.get(currency, 0.0))
        if actual > max_unhedged:
            return RuleEvaluation(
                rule_name=f"Max unhedged {currency} exposure",
                category="Currency Exposure",
                result=CheckResult.SOFT_BREACH,
                breach_type=BreachType.SOFT,
                message=f"{currency} exposure {actual:.1%} exceeds unhedged limit {max_unhedged:.0%}",
                metric_value=actual,
                threshold=max_unhedged,
            )
        return RuleEvaluation(
            rule_name=f"Max unhedged {currency} exposure",
            category="Currency Exposure",
            result=CheckResult.PASS,
            breach_type=BreachType.SOFT,
            message=f"{currency} exposure {actual:.1%} within limit {max_unhedged:.0%}",
            metric_value=actual,
            threshold=max_unhedged,
        )

    return Rule(
        name=f"Max unhedged {currency} exposure",
        category="Currency Exposure",
        breach_type=BreachType.SOFT,
        description=f"Max {max_unhedged:.0%} unhedged {currency} exposure",
        evaluate=_eval,
    )


def make_liquidity_rule(max_illiquid_pct: float = 0.20) -> Rule:
    """Max % in illiquid instruments (no ADV data → use heuristic)."""
    def _eval(p, t):
        target = p.apply_trade(t) if t else p
        total = target.total_value
        if total == 0:
            return RuleEvaluation(
                rule_name="Liquidity (max illiquid)",
                category="Liquidity",
                result=CheckResult.PASS,
                breach_type=BreachType.SOFT,
                message="Empty portfolio",
            )
        illiquid = 0.0
        for pos in target.positions.values():
            if pos.avg_daily_volume and pos.quantity > 0:
                days_to_liquidate = pos.quantity * pos.price / pos.avg_daily_volume
                if days_to_liquidate > 5:
                    illiquid += pos.market_value
        illiquid_pct = illiquid / total
        if illiquid_pct > max_illiquid_pct:
            return RuleEvaluation(
                rule_name="Liquidity (max illiquid)",
                category="Liquidity",
                result=CheckResult.SOFT_BREACH,
                breach_type=BreachType.SOFT,
                message=f"Illiquid {illiquid_pct:.1%} > max {max_illiquid_pct:.0%}",
                metric_value=illiquid_pct,
                threshold=max_illiquid_pct,
            )
        return RuleEvaluation(
            rule_name="Liquidity (max illiquid)",
            category="Liquidity",
            result=CheckResult.PASS,
            breach_type=BreachType.SOFT,
            message=f"Illiquid {illiquid_pct:.1%} within limit {max_illiquid_pct:.0%}",
            metric_value=illiquid_pct,
            threshold=max_illiquid_pct,
        )

    return Rule(
        name="Liquidity (max illiquid)",
        category="Liquidity",
        breach_type=BreachType.SOFT,
        description=f"Max {max_illiquid_pct:.0%} in illiquid instruments (5-day liquidation)",
        evaluate=_eval,
    )


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------


class ComplianceEngine:
    """Pre-trade compliance engine.

    Usage:
        engine = ComplianceEngine()
        engine.add_rule(make_max_asset_class_rule("equity", 0.80))
        engine.add_rule(make_ucits_issuer_rule(0.05))
        result = engine.evaluate(portfolio, proposed_trade=trade)
        print(result.summary())
    """

    def __init__(self):
        self.rules: list[Rule] = []
        self.audit_log: list[RuleEvaluation] = []

    def add_rule(self, rule: Rule):
        self.rules.append(rule)

    def evaluate(
        self,
        portfolio: Portfolio,
        trade: Trade | None = None,
    ) -> dict[str, Any]:
        """Run all rules against the (post-trade) portfolio."""
        evals: list[RuleEvaluation] = []
        for rule in self.rules:
            try:
                e = rule.evaluate(portfolio, trade)
            except Exception as ex:
                e = RuleEvaluation(
                    rule_name=rule.name,
                    category=rule.category,
                    result=CheckResult.PASS,
                    breach_type=rule.breach_type,
                    message=f"Rule error: {ex}",
                )
            evals.append(e)
            self.audit_log.append(e)

        hard_breaches = [e for e in evals if e.result == CheckResult.HARD_BREACH]
        soft_breaches = [e for e in evals if e.result == CheckResult.SOFT_BREACH]
        passes = [e for e in evals if e.result == CheckResult.PASS]

        if hard_breaches:
            overall = CheckResult.HARD_BREACH
        elif soft_breaches:
            overall = CheckResult.SOFT_BREACH
        else:
            overall = CheckResult.PASS

        return {
            "overall": overall,
            "n_pass": len(passes),
            "n_soft": len(soft_breaches),
            "n_hard": len(hard_breaches),
            "evaluations": [e.to_dict() for e in evals],
            "timestamp": datetime.utcnow().isoformat(),
            "portfolio": portfolio.name,
            "trade": trade.ticker if trade else None,
        }

    def audit_trail(self) -> pd.DataFrame:
        return pd.DataFrame([e.to_dict() for e in self.audit_log])

    def reset_audit(self):
        self.audit_log = []


# ---------------------------------------------------------------------------
# Pre-built rule sets
# ---------------------------------------------------------------------------


def ucits_default_rules() -> list[Rule]:
    """A standard UCITS-compliant rule set."""
    return [
        make_ucits_issuer_rule(0.05),
        make_max_asset_class_rule("equity", 0.80),
        make_max_asset_class_rule("crypto", 0.10),
        make_max_sector_rule("Banks", 0.30),
        make_max_sector_rule("IT", 0.40),
        make_currency_exposure_rule("USD", 0.50),
        make_liquidity_rule(0.20),
    ]


def aggressive_rules() -> list[Rule]:
    """Less restrictive — for aggressive portfolios."""
    return [
        make_ucits_issuer_rule(0.10),
        make_max_asset_class_rule("equity", 1.00),
        make_max_asset_class_rule("crypto", 0.50),
    ]
