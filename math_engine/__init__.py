"""Pure-Python math engine for the portfolio optimizer.

Layer rule: NOTHING in here imports Streamlit, FastAPI, or any DB/UI module.
Everything takes DataFrames in and returns dataclasses / DataFrames out.

ALL DATA MUST BE REAL. No synthetic or hypothetical data in any code path.
If data is missing, raise an error — never fabricate.
"""

from .returns import simple_returns, log_returns, excess_returns
from .covariance import (
    sample_cov,
    ledoit_wolf_cov,
    ewma_cov,
    annualized_cov,
)
from .expected_returns import (
    historical_mean_return,
    capm_return,
    black_litterman_prior,
    implied_equilibrium_return,
)
from .optimizers import (
    BaseOptimizer,
    MeanVarianceOptimizer,
    BlackLittermanOptimizer,
    HRPOptimizer,
    RiskParityOptimizer,
    CVaROptimizer,
    EqualWeightOptimizer,
    InverseVolOptimizer,
    list_optimizers,
)
from .risks import (
    portfolio_metrics,
    historical_var,
    parametric_var,
    monte_carlo_var,
    expected_shortfall,
    max_drawdown,
    stress_test,
    risk_contribution,
    HISTORICAL_SCENARIOS,
)
from .factors import (
    barra_style_exposures,
    sector_exposures,
    factor_returns_regression,
)
from .backtest import (
    BacktestEngine,
    BacktestResult,
    compare_strategies,
)

# v1.0 — Brinson attribution
from .attribution import (
    Segment,
    PeriodAttribution,
    brinson_hood_beebower,
    brinson_fachler,
    karnosky_singer,
    link_carino,
    link_grap,
    link_frongello,
    link_menchero,
    segments_from_weights,
)

# v1.0 — Almgren-Chriss execution
from .execution import (
    AC2005,
    AC2000,
    AC2005Params,
    calibrate_impact_params,
)

# v1.0 — Compliance / Risk Radar analog
from .compliance import (
    ComplianceEngine,
    Portfolio,
    Position,
    Trade,
    Rule,
    RuleEvaluation,
    BreachType,
    CheckResult,
    make_max_asset_class_rule,
    make_max_sector_rule,
    make_ucits_issuer_rule,
    make_currency_exposure_rule,
    make_liquidity_rule,
    ucits_default_rules,
    aggressive_rules,
)

# v1.0 — Multi-portfolio
from .portfolio import (
    Sleeve,
    HouseView,
    PortfolioGroup,
)

# v1.0 — SHAP factor attribution
from .shap_attribution import (
    ShapAttribution,
    shap_attribution_linear,
    shap_attribution_tree,
    portfolio_return_attribution,
    explain_optimizer_choice,
)

# v1.0 — ML return forecasting
from .ml_forecaster import (
    make_features,
    linear_forecast,
    ensemble_forecast,
    forecast_to_bl_views,
    HAS_LIGHTGBM,
    HAS_TORCH,
)

# v1.0 — Extreme scenarios
from .scenarios import (
    fit_t_copula,
    generate_t_copula_scenarios,
    extreme_scenario_t_copula,
    fit_gpd_tail,
    generate_evt_scenarios,
    extreme_scenarios,
    apply_scenarios,
)

# v1.0 — Multi-currency / FX
from .currency import (
    get_fx_rates,
    convert_to_base,
    optimal_fx_hedge,
    FXHedgeResult,
    MultiCurrencyPortfolio,
)

# v1.1 — FRTB (Basel III/IV market risk standard)
from .frtb import (
    frtb_es,
    select_stressed_period,
    liquidity_adjusted_es,
    frtb_backtest,
    frtb_ima,
    sma_delta_charge,
    sma_vega_charge,
    sma_curvature_charge,
    sma_default_risk_charge,
    sma_residual_risk_addon,
    frtb_sma,
    imas_sma_choice,
    FRTBResult,
    SMAResult,
    LIQUIDITY_HORIZONS,
    FRTB_ES_CONFIDENCE,
    FRTB_BASE_HORIZON_DAYS,
    FRTB_RISK_CLASSES,
    SMA_RISK_WEIGHTS,
)

# v1.1 — Technical indicators
from .technical import (
    sma,
    ema,
    macd,
    rsi,
    bollinger_bands,
    atr,
    stochastic_oscillator,
    obv,
    donchian_channels,
    vwap,
    zscore,
    generate_signals,
)

# v1.1 — LLM-powered analyst insights (optional, graceful fallback)
from .llm_analyst import (
    AnalystInsight,
    build_analyst_prompt,
    generate_analyst_insight,
    call_llm,
    llm_available,
    HAS_OPENAI,
    HAS_ANTHROPIC,
    HAS_GEMINI,
)


__all__ = [
    # v0.1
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
    # v1.0 — attribution
    "Segment", "PeriodAttribution",
    "brinson_hood_beebower", "brinson_fachler", "karnosky_singer",
    "link_carino", "link_grap", "link_frongello", "link_menchero",
    "segments_from_weights",
    # v1.0 — execution
    "AC2005", "AC2000", "AC2005Params", "calibrate_impact_params",
    # v1.0 — compliance
    "ComplianceEngine", "Portfolio", "Position", "Trade", "Rule", "RuleEvaluation",
    "BreachType", "CheckResult",
    "make_max_asset_class_rule", "make_max_sector_rule", "make_ucits_issuer_rule",
    "make_currency_exposure_rule", "make_liquidity_rule",
    "ucits_default_rules", "aggressive_rules",
    # v1.0 — multi-portfolio
    "Sleeve", "HouseView", "PortfolioGroup",
    # v1.0 — SHAP
    "ShapAttribution", "shap_attribution_linear", "shap_attribution_tree",
    "portfolio_return_attribution", "explain_optimizer_choice",
    # v1.0 — ML
    "make_features", "linear_forecast", "ensemble_forecast", "forecast_to_bl_views",
    "HAS_LIGHTGBM", "HAS_TORCH",
    # v1.0 — scenarios
    "fit_t_copula", "generate_t_copula_scenarios", "extreme_scenario_t_copula",
    "fit_gpd_tail", "generate_evt_scenarios", "extreme_scenarios", "apply_scenarios",
    # v1.0 — currency
    "get_fx_rates", "convert_to_base", "optimal_fx_hedge", "FXHedgeResult", "MultiCurrencyPortfolio",
    # v1.1 — FRTB
    "frtb_es", "select_stressed_period", "liquidity_adjusted_es", "frtb_backtest", "frtb_ima",
    "sma_delta_charge", "sma_vega_charge", "sma_curvature_charge",
    "sma_default_risk_charge", "sma_residual_risk_addon", "frtb_sma", "imas_sma_choice",
    "FRTBResult", "SMAResult",
    "LIQUIDITY_HORIZONS", "FRTB_ES_CONFIDENCE", "FRTB_BASE_HORIZON_DAYS",
    "FRTB_RISK_CLASSES", "SMA_RISK_WEIGHTS",
    # v1.1 — Technical
    "sma", "ema", "macd", "rsi", "bollinger_bands", "atr", "stochastic_oscillator",
    "obv", "donchian_channels", "vwap", "zscore", "generate_signals",
    # v1.1 — LLM
    "AnalystInsight", "build_analyst_prompt", "generate_analyst_insight", "call_llm",
    "llm_available", "HAS_OPENAI", "HAS_ANTHROPIC", "HAS_GEMINI",
]
