"""Pure-Python math engine for the portfolio optimizer.

Day 11 update: v1.0 exports — added Brinson attribution, Almgren-Chriss, 
compliance, multi-portfolio, SHAP, ML, scenarios, currency.
"""

from .returns import simple_returns, log_returns, excess_returns
from .covariance import sample_cov, ledoit_wolf_cov, ewma_cov, annualized_cov
from .expected_returns import historical_mean_return, capm_return, black_litterman_prior, implied_equilibrium_return
from .optimizers import (
    BaseOptimizer, MeanVarianceOptimizer, BlackLittermanOptimizer, HRPOptimizer,
    RiskParityOptimizer, CVaROptimizer, EqualWeightOptimizer, InverseVolOptimizer,
    list_optimizers,
)
from .risks import (
    portfolio_metrics, historical_var, parametric_var, monte_carlo_var,
    expected_shortfall, max_drawdown, stress_test, risk_contribution, HISTORICAL_SCENARIOS,
)
from .factors import barra_style_exposures, sector_exposures, factor_returns_regression
from .backtest import BacktestEngine, BacktestResult, compare_strategies

# v1.0 additions
from .attribution import (
    Segment, PeriodAttribution,
    brinson_hood_beebower, brinson_fachler, karnosky_singer,
    link_carino, link_grap, link_frongello, link_menchero, segments_from_weights,
)
from .execution import AC2005, AC2000, AC2005Params, calibrate_impact_params
from .compliance import (
    ComplianceEngine, Portfolio, Position, Trade, Rule, RuleEvaluation,
    BreachType, CheckResult, ucits_default_rules, aggressive_rules,
)
from .portfolio import Sleeve, HouseView, PortfolioGroup
from .shap_attribution import (
    ShapAttribution, shap_attribution_linear, shap_attribution_tree,
    portfolio_return_attribution, explain_optimizer_choice,
)
from .ml_forecaster import (
    make_features, linear_forecast, ensemble_forecast, forecast_to_bl_views,
    HAS_LIGHTGBM, HAS_TORCH,
)
from .scenarios import (
    fit_t_copula, generate_t_copula_scenarios, fit_gpd_tail,
    generate_evt_scenarios, extreme_scenarios, apply_scenarios,
)
from .currency import (
    get_fx_rates, convert_to_base, optimal_fx_hedge, FXHedgeResult, MultiCurrencyPortfolio,
)

__all__ = [
    "simple_returns", "log_returns", "excess_returns",
    "sample_cov", "ledoit_wolf_cov", "ewma_cov", "annualized_cov",
    "historical_mean_return", "capm_return", "black_litterman_prior", "implied_equilibrium_return",
    "BaseOptimizer", "MeanVarianceOptimizer", "BlackLittermanOptimizer", "HRPOptimizer",
    "RiskParityOptimizer", "CVaROptimizer", "EqualWeightOptimizer", "InverseVolOptimizer",
    "list_optimizers",
    "portfolio_metrics", "historical_var", "parametric_var", "monte_carlo_var",
    "expected_shortfall", "max_drawdown", "stress_test", "risk_contribution",
    "HISTORICAL_SCENARIOS",
    "barra_style_exposures", "sector_exposures", "factor_returns_regression",
    "BacktestEngine", "BacktestResult", "compare_strategies",
    "Segment", "PeriodAttribution",
    "brinson_hood_beebower", "brinson_fachler", "karnosky_singer",
    "link_carino", "link_grap", "link_frongello", "link_menchero",
    "segments_from_weights",
    "AC2005", "AC2000", "AC2005Params", "calibrate_impact_params",
    "ComplianceEngine", "Portfolio", "Position", "Trade", "Rule", "RuleEvaluation",
    "BreachType", "CheckResult",
    "ucits_default_rules", "aggressive_rules",
    "Sleeve", "HouseView", "PortfolioGroup",
    "ShapAttribution", "shap_attribution_linear", "shap_attribution_tree",
    "portfolio_return_attribution", "explain_optimizer_choice",
    "make_features", "linear_forecast", "ensemble_forecast", "forecast_to_bl_views",
    "HAS_LIGHTGBM", "HAS_TORCH",
    "fit_t_copula", "generate_t_copula_scenarios", "fit_gpd_tail",
    "generate_evt_scenarios", "extreme_scenarios", "apply_scenarios",
    "get_fx_rates", "convert_to_base", "optimal_fx_hedge", "FXHedgeResult", "MultiCurrencyPortfolio",
]
