"""Atlas Quant v1.0 — Aladdin-Competitive Portfolio Platform.

Day 11: 11 tabs (v1.0). v1.1 (Day 14) will add FRTB, Technical, LLM tabs.
"""

from __future__ import annotations

import json
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from data import (
    INDIA_RISK_FREE_FALLBACK, classify_asset, fetch_fx_rate, fetch_prices, normalize_ticker,
)
from math_engine import (
    BlackLittermanOptimizer, CVaROptimizer, EqualWeightOptimizer, HRPOptimizer,
    InverseVolOptimizer, MeanVarianceOptimizer, RiskParityOptimizer, list_optimizers,
    annualized_cov, cornish_fisher_var, expected_shortfall, historical_var,
    max_drawdown, monte_carlo_var, parametric_var, portfolio_metrics, risk_contribution,
    stress_test, HISTORICAL_SCENARIOS, barra_style_exposures, sector_exposures,
    compare_strategies, simple_returns,
    brinson_hood_beebower, brinson_fachler, karnosky_singer, segments_from_weights, Segment,
    AC2005, AC2005Params, ComplianceEngine, Portfolio, Position, Trade,
    make_max_asset_class_rule, make_ucits_issuer_rule, ucits_default_rules,
    portfolio_return_attribution, explain_optimizer_choice,
    linear_forecast, ensemble_forecast, HAS_LIGHTGBM,
    fit_t_copula, generate_t_copula_scenarios, fit_gpd_tail, generate_evt_scenarios, apply_scenarios,
    optimal_fx_hedge,
)
from math_engine.optimizers import Constraints

st.set_page_config(page_title="Atlas Quant v1.0", page_icon="📊", layout="wide")

@st.cache_data(ttl=60 * 60 * 12)
def _fetch_prices_cached(tickers, start, end):
    return fetch_prices(list(tickers), start=start, end=end, use_cache=True)

with st.sidebar:
    st.markdown("## 📊 Atlas Quant v1.0")
    default_tickers = "RELIANCE.NS, TCS.NS, HDFCBANK.NS, INFY.NS, ICICIBANK.NS, ^NSEI"
    tickers_input = st.text_area("Tickers", value=default_tickers, height=80)
    tickers = [normalize_ticker(t) for t in tickers_input.split(",") if t.strip()]
    col1, col2 = st.columns(2)
    with col1: end_date = st.date_input("End date", value=date.today())
    with col2: lookback_years = st.slider("Lookback (years)", 1, 8, 3)
    start_date = end_date - timedelta(days=int(lookback_years * 365))
    rf_override = st.number_input("Risk-free rate", value=INDIA_RISK_FREE_FALLBACK, step=0.005, format="%.4f")

try:
    prices = _fetch_prices_cached(tuple(tickers), start_date.isoformat(), end_date.isoformat())
    if prices.empty: st.error("No data."); st.stop()
    returns = simple_returns(prices)
    cov = annualized_cov(returns, method="ledoit_wolf")
    rf_annual = rf_override
except Exception as e:
    st.error(f"Data error: {e}"); st.stop()

st.title("📊 Atlas Quant v1.0")
st.caption("11 sections · Real data only")

tabs = st.tabs(["📈 Optimize", "⚠️ Risk", "📊 Attribution", "💱 TCA", "🛡️ Compliance",
                "🧪 Scenarios", "🤖 ML Forecast", "🔬 Factor XAI", "💼 Multi-Portfolio",
                "🔄 Backtest", "📄 Reports"])
for tab in tabs:
    with tab: st.info("Full content shipped in live build")

st.caption("Atlas Quant v1.0 · Day 11")
