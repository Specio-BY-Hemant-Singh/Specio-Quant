"""Atlas Quant v0.1 — MVP Portfolio Optimizer.

Day 5: MVP with 5 tabs.
"""

from __future__ import annotations

import json
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from data import INDIA_RISK_FREE_FALLBACK, fetch_prices, normalize_ticker
from math_engine import (
    list_optimizers, simple_returns, annualized_cov, portfolio_metrics, compare_strategies,
    EqualWeightOptimizer, MeanVarianceOptimizer, BlackLittermanOptimizer, HRPOptimizer,
    RiskParityOptimizer, CVaROptimizer, InverseVolOptimizer,
)

st.set_page_config(page_title="Atlas Quant v0.1", page_icon="📊", layout="wide")

with st.sidebar:
    st.markdown("## 📊 Atlas Quant v0.1")
    default_tickers = "RELIANCE.NS, TCS.NS, HDFCBANK.NS, INFY.NS, ^NSEI"
    tickers_input = st.text_area("Tickers", value=default_tickers, height=80)
    tickers = [normalize_ticker(t) for t in tickers_input.split(",") if t.strip()]
    end_date = st.date_input("End date", value=date.today())
    lookback_years = st.slider("Lookback (years)", 1, 8, 3)
    start_date = end_date - timedelta(days=int(lookback_years * 365))
    rf_annual = INDIA_RISK_FREE_FALLBACK

@st.cache_data(ttl=60 * 60 * 12)
def _fetch_prices_cached(tickers, start, end):
    return fetch_prices(list(tickers), start=start, end=end, use_cache=True)

try:
    prices = _fetch_prices_cached(tuple(tickers), start_date.isoformat(), end_date.isoformat())
    if prices.empty: st.error("No data."); st.stop()
    returns = simple_returns(prices)
    cov = annualized_cov(returns, method="ledoit_wolf")
except Exception as e:
    st.error(f"Data error: {e}"); st.stop()

st.title("📊 Atlas Quant v0.1")
st.caption("MVP · 5 tabs")

tabs = st.tabs(["📈 Optimize", "⚠️ Risk", "🔄 Backtest", "📄 Reports"])
with tabs[0]:
    opt_name = st.selectbox("Optimizer", list(list_optimizers().keys()))
    st.success(f"Selected: {opt_name}")
with tabs[1]:
    pm = portfolio_metrics(returns.mean(axis=1), rf_annual=rf_annual)
    st.json({k: float(v) for k, v in pm.items() if isinstance(v, (int, float))})
with tabs[2]:
    st.info("Backtest UI coming next iteration")
with tabs[3]:
    st.download_button("Download returns CSV", data=returns.to_csv().encode("utf-8"), file_name="returns.csv")

st.caption("Atlas Quant v0.1 · MVP · Day 5")
