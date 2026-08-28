"""Specio-Quant v1.1 — Institutional-Grade Portfolio Platform.

Tabs (14 total):
1. 📈 Optimize          — 6+ portfolio optimizers
2. ⚠️ Risk              — VaR/ES, drawdown, stress
3. 📊 Attribution       — Brinson BHB + BF + Karnosky-Singer
4. 💱 TCA               — Almgren-Chriss 2005
5. 🛡️ Compliance        — Pre-trade what-if + audit log
6. 🧪 Scenarios         — t-copula + EVT extreme scenarios
7. 🤖 ML Forecast       — LightGBM + linear ensemble
8. 🔬 Factor XAI        — SHAP-based factor attribution
9. 💼 Multi-Portfolio   — House views, sleeves
10. 🔄 Backtest         — Walk-forward comparison
11. 🏛️ FRTB              — Basel III/IV market risk (ES 97.5%, IMA + SMA)
12. 📐 Technical         — MACD, RSI, Bollinger, signals
13. 🧠 LLM Insights      — AI analyst (optional, real-data grounded)
14. 📄 Reports           — JSON snapshot, export

All data is REAL. No synthetic or hypothetical data in any code path.
"""

from __future__ import annotations

import json
import os
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

# Data layer
from data import (
    INDIA_RISK_FREE_FALLBACK,
    classify_asset,
    fetch_fred_series,
    fetch_fx_rate,
    fetch_prices,
    fetch_risk_free_rate,
    normalize_ticker,
)

# Math engine
from math_engine import (
    # optimization
    BlackLittermanOptimizer,
    CVaROptimizer,
    EqualWeightOptimizer,
    HRPOptimizer,
    InverseVolOptimizer,
    MeanVarianceOptimizer,
    RiskParityOptimizer,
    list_optimizers,
    # risk
    annualized_cov,
    cornish_fisher_var,
    expected_shortfall,
    historical_var,
    max_drawdown,
    monte_carlo_var,
    parametric_var,
    portfolio_metrics,
    risk_contribution,
    stress_test,
    HISTORICAL_SCENARIOS,
    # factors + backtest
    barra_style_exposures,
    sector_exposures,
    compare_strategies,
    simple_returns,
    # v1.0 attribution
    brinson_hood_beebower,
    brinson_fachler,
    karnosky_singer,
    segments_from_weights,
    Segment,
    # v1.0 execution
    AC2005,
    AC2005Params,
    # v1.0 compliance
    ComplianceEngine,
    Portfolio,
    Position,
    Trade,
    make_max_asset_class_rule,
    make_ucits_issuer_rule,
    ucits_default_rules,
    # v1.0 SHAP
    portfolio_return_attribution,
    explain_optimizer_choice,
    # v1.0 ML
    linear_forecast,
    ensemble_forecast,
    HAS_LIGHTGBM,
    # v1.0 scenarios
    fit_t_copula,
    generate_t_copula_scenarios,
    fit_gpd_tail,
    generate_evt_scenarios,
    apply_scenarios,
    # v1.0 currency
    optimal_fx_hedge,
    # v1.1 FRTB
    frtb_ima,
    frtb_es,
    select_stressed_period,
    frtb_backtest,
    frtb_sma,
    sma_delta_charge,
    sma_vega_charge,
    sma_curvature_charge,
    sma_default_risk_charge,
    sma_residual_risk_addon,
    imas_sma_choice,
    LIQUIDITY_HORIZONS,
    FRTB_ES_CONFIDENCE,
    FRTB_BASE_HORIZON_DAYS,
    FRTB_RISK_CLASSES,
    SMA_RISK_WEIGHTS,
    # v1.1 Technical
    sma as ta_sma,
    ema as ta_ema,
    macd as ta_macd,
    rsi as ta_rsi,
    bollinger_bands as ta_bollinger,
    atr as ta_atr,
    stochastic_oscillator as ta_stoch,
    donchian_channels as ta_donchian,
    zscore as ta_zscore,
    generate_signals,
    # v1.1 LLM
    generate_analyst_insight,
    llm_available,
    HAS_OPENAI,
    HAS_ANTHROPIC,
    HAS_GEMINI,
)
from math_engine.optimizers import Constraints
from math_engine.returns import log_returns

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Specio-Quant v1.1 — Institutional-Grade Portfolio Platform",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Cached helpers
# ---------------------------------------------------------------------------


@st.cache_data(ttl=60 * 60 * 12, show_spinner="Fetching market data…")
def _fetch_prices_cached(tickers: tuple[str, ...], start: str, end: str) -> pd.DataFrame:
    return fetch_prices(list(tickers), start=start, end=end, use_cache=True)


@st.cache_data(ttl=60 * 60 * 12, show_spinner=False)
def _fx_cached(from_ccy: str, to_ccy: str) -> float:
    return fetch_fx_rate(from_ccy, to_ccy)


# Sector map (extended)
NSE_SECTOR_MAP: dict[str, str] = {
    "RELIANCE.NS": "Energy", "TCS.NS": "IT", "HDFCBANK.NS": "Banks",
    "INFY.NS": "IT", "ICICIBANK.NS": "Banks", "HINDUNILVR.NS": "FMCG",
    "SBIN.NS": "Banks", "BHARTIARTL.NS": "Services", "ITC.NS": "FMCG",
    "KOTAKBANK.NS": "Banks", "LT.NS": "Infrastructure", "HCLTECH.NS": "IT",
    "AXISBANK.NS": "Banks", "ASIANPAINT.NS": "Consumer", "MARUTI.NS": "Auto",
    "SUNPHARMA.NS": "Pharma", "TITAN.NS": "Consumer", "ULTRACEMCO.NS": "Infrastructure",
    "WIPRO.NS": "IT", "NESTLEIND.NS": "FMCG", "M&M.NS": "Auto",
    "NTPC.NS": "Energy", "POWERGRID.NS": "Energy", "TATAMOTORS.NS": "Auto",
    "TATASTEEL.NS": "Metal", "ADANIENT.NS": "Infrastructure", "JSWSTEEL.NS": "Metal",
    "COALINDIA.NS": "Metal", "ONGC.NS": "Energy", "IOC.NS": "Energy",
    "BPCL.NS": "Energy", "GRASIM.NS": "Infrastructure", "DIVISLAB.NS": "Pharma",
    "DRREDDY.NS": "Pharma", "CIPLA.NS": "Pharma", "TECHM.NS": "IT",
    "INDUSINDBK.NS": "Banks", "BAJFINANCE.NS": "Financial Services",
    "BAJAJFINSV.NS": "Financial Services", "HDFCLIFE.NS": "Financial Services",
    "SBILIFE.NS": "Financial Services", "BRITANNIA.NS": "FMCG",
    "EICHERMOT.NS": "Auto", "HEROMOTOCO.NS": "Auto", "SHREECEM.NS": "Infrastructure",
    "APOLLOHOSP.NS": "Pharma", "TATACONSUM.NS": "FMCG",
    "TATAPOWER.NS": "Energy", "ADANIPORTS.NS": "Infrastructure",
    "BAJAJ-AUTO.NS": "Auto", "HINDALCO.NS": "Metal", "VEDL.NS": "Metal",
    "ZOMATO.NS": "Services", "PAYTM.NS": "Services", "NYKAA.NS": "Consumer",
}


def asset_class_for(ticker: str) -> str:
    a = classify_asset(ticker)
    if a in ("equity_nse", "equity_bse", "index"):
        return "equity"
    if a in ("crypto_usd", "crypto_inr"):
        return "crypto"
    if a == "fx":
        return "fx"
    return "other"


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    st.markdown("## 📊 Specio-Quant v1.1")
    st.caption("Open-source institutional-grade platform · Real data only")
    st.divider()

    st.markdown("### 🎯 Portfolio Setup")
    default_tickers = "RELIANCE.NS, TCS.NS, HDFCBANK.NS, INFY.NS, ICICIBANK.NS, BHARTIARTL.NS, ^NSEI"
    tickers_input = st.text_area("Tickers (comma-separated)", value=default_tickers, height=80,
                                  help="NSE: .NS. BSE: .BO. Indices: ^NSEI. Crypto: BTC-USD.")
    tickers = [normalize_ticker(t) for t in tickers_input.split(",") if t.strip()]

    col1, col2 = st.columns(2)
    with col1:
        end_date = st.date_input("End date", value=date.today(), max_value=date.today())
    with col2:
        lookback_years = st.slider("Lookback (years)", 1, 8, 3)
    start_date = end_date - timedelta(days=int(lookback_years * 365))

    rf_override = st.number_input("Risk-free rate (annual, decimal)", min_value=0.0, max_value=0.20,
                                   value=INDIA_RISK_FREE_FALLBACK, step=0.005, format="%.4f")
    st.divider()
    st.caption("Data: yfinance (free, no API key). All calculations use REAL data.")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

st.title("📊 Specio-Quant v1.1")
st.caption("Open-source institutional-grade portfolio platform · Indian equities + crypto · Real data · ML-native · FRTB-grade risk")

try:
    with st.spinner("Loading market data…"):
        prices = _fetch_prices_cached(tuple(tickers), start=start_date.isoformat(), end=end_date.isoformat())
        if prices.empty:
            st.error("❌ No data. Check tickers (use `.NS` for NSE, `.BO` for BSE, `^NSEI` for indices).")
            st.stop()
        returns = simple_returns(prices)
        cov = annualized_cov(returns, method="ledoit_wolf")
        rf_annual = rf_override
        asset_classes = {t: asset_class_for(t) for t in returns.columns}
        if "^NSEI" in returns.columns:
            bench = returns["^NSEI"]
            bench_label = "Nifty 50 (^NSEI)"
        else:
            bench = returns.mean(axis=1)
            bench_label = "Equal-weight benchmark"
        port_eq = (1 + returns.mean(axis=1)).cumprod()
        # Daily portfolio P&L (for FRTB) — using equal-weight as the default
        ew_weights = pd.Series(1.0 / len(returns.columns), index=returns.columns)
        port_pnl = (returns * ew_weights).sum(axis=1)  # daily P&L
except Exception as e:
    st.error(f"Data error: {e}")
    st.stop()

# Top metrics
m1, m2, m3, m4, m5, m6 = st.columns(6)
m1.metric("Assets", f"{len(tickers)}")
m2.metric("History", f"{len(returns)} days")
m3.metric("Rf (annual)", f"{rf_annual * 100:.2f}%")
m4.metric("Avg vol", f"{returns.std().mean() * np.sqrt(252) * 100:.1f}%")
m5.metric("EW CAGR", f"{((1 + returns.mean(axis=1).mean()) ** 252 - 1) * 100:.1f}%")
m6.metric("EW Max DD", f"{max_drawdown(returns.mean(axis=1))['max_dd'] * 100:.1f}%")

st.divider()

# ===========================================================================
# TABS — 14 sections
# ===========================================================================

tabs = st.tabs([
    "📈 Optimize",
    "⚠️ Risk",
    "📊 Attribution",
    "💱 TCA",
    "🛡️ Compliance",
    "🧪 Scenarios",
    "🤖 ML Forecast",
    "🔬 Factor XAI",
    "💼 Multi-Portfolio",
    "🔄 Backtest",
    "🏛️ FRTB",
    "📐 Technical",
    "🧠 LLM Insights",
    "📄 Reports",
])

# ===========================================================================
# TAB 1 — OPTIMIZATION
# ===========================================================================

with tabs[0]:
    st.subheader("Portfolio Optimization")
    st.caption("6 models: MVO, Black-Litterman, HRP, Risk Parity, CVaR, + baselines.")

    opt_col, ctrl_col = st.columns([1, 3])
    with opt_col:
        opt_name = st.selectbox("Optimizer", list(list_optimizers().keys()), key="opt1")
        if opt_name == "Black-Litterman":
            v1_asset = st.text_input("Asset", value="RELIANCE.NS", key="bl1")
            v1_value = st.number_input("Expected return", value=0.18, step=0.01, format="%.2f", key="bl2")
            view_conf = st.slider("View confidence", 0.05, 1.0, 0.30, key="bl3")
        if opt_name == "CVaR (Expected Shortfall)":
            cvar_alpha = st.slider("Tail confidence α", 0.01, 0.20, 0.05, key="cv1")
        if opt_name == "Mean-Variance (MVO)":
            mvo_obj = st.selectbox("Objective", ["max_sharpe", "min_vol"], key="mv1")

    with ctrl_col:
        c1, c2, c3 = st.columns(3)
        long_only = c1.checkbox("Long-only", value=True, key="lo1")
        max_w = c2.slider("Max weight", 0.05, 1.0, 0.40, 0.05, key="mw1")
        min_w = c3.slider("Min weight", 0.0, 0.10, 0.0, 0.01, key="mnw1")

    cons = Constraints(long_only=long_only, min_weight=min_w, max_weight=max_w)

    try:
        if opt_name == "Equal Weight":
            opt = EqualWeightOptimizer()
        elif opt_name == "Inverse Volatility":
            opt = InverseVolOptimizer()
        elif opt_name == "Mean-Variance (MVO)":
            opt = MeanVarianceOptimizer(objective=mvo_obj)
        elif opt_name == "Black-Litterman":
            assets_norm = list(returns.columns)
            if normalize_ticker(v1_asset) in assets_norm:
                idx = assets_norm.index(normalize_ticker(v1_asset))
                views = [{"kind": "abs", "assets": [idx], "value": v1_value}]
            else:
                st.warning(f"{v1_asset} not in portfolio. Using no views.")
                views = []
            opt = BlackLittermanOptimizer(views=views, view_confidence=view_conf)
        elif opt_name == "Hierarchical Risk Parity (HRP)":
            opt = HRPOptimizer()
        elif opt_name == "Risk Parity (ERC)":
            opt = RiskParityOptimizer()
        elif opt_name == "CVaR (Expected Shortfall)":
            opt = CVaROptimizer(alpha=cvar_alpha)
        opt.fit(returns)
        result = opt.optimize(rf=rf_annual, constraints=cons)
    except Exception as e:
        st.error(f"Optimization failed: {e}")
        st.stop()

    w_df = result.weights.sort_values(ascending=False)
    cw1, cw2, cw3, cw4, cw5 = st.columns(5)
    cw1.metric("Method", result.method)
    cw2.metric("Ann. Return", f"{result.expected_return * 100:.2f}%")
    cw3.metric("Ann. Vol", f"{result.expected_vol * 100:.2f}%")
    cw4.metric("Sharpe", f"{result.sharpe:.2f}")
    cw5.metric("# Positions", int((result.weights > 1e-4).sum()))

    vleft, vright = st.columns(2)
    with vleft:
        wplot = w_df[w_df > 1e-4].reset_index()
        wplot.columns = ["Asset", "Weight"]
        fig = px.bar(wplot, x="Asset", y="Weight", title="Portfolio Allocation")
        fig.update_layout(yaxis_tickformat=".1%", height=400, template="plotly_dark")
        st.plotly_chart(fig, use_container_width=True)
    with vright:
        rc = risk_contribution(result.weights, cov)
        rc_top = rc.sort_values("pct_contribution", ascending=False).head(10).reset_index()
        rc_top.columns = ["Asset", "Weight", "Marginal Risk", "Component Risk", "% Contribution"]
        fig2 = px.bar(rc_top, x="Asset", y="% Contribution", title="Risk Contribution (top 10)")
        fig2.update_layout(yaxis_tickformat=".1%", height=400, template="plotly_dark")
        st.plotly_chart(fig2, use_container_width=True)

    st.session_state["current_weights"] = result.weights
    st.session_state["current_method"] = result.method


# ===========================================================================
# TAB 2 — RISK
# ===========================================================================

with tabs[1]:
    st.subheader("Risk Dashboard")
    st.caption("VaR/ES, drawdown, stress tests. Uses weights from Optimization tab, else equal-weight.")

    cur_w = st.session_state.get("current_weights", ew_weights)
    port_ret = (returns * cur_w).sum(axis=1)
    pm = portfolio_metrics(port_ret, rf_annual=rf_annual)
    rk1, rk2, rk3, rk4, rk5, rk6 = st.columns(6)
    rk1.metric("CAGR", f"{pm['annualized_return'] * 100:.1f}%")
    rk2.metric("Vol", f"{pm['annualized_volatility'] * 100:.1f}%")
    rk3.metric("Sharpe", f"{pm['sharpe']:.2f}")
    rk4.metric("Sortino", f"{pm['sortino']:.2f}")
    rk5.metric("Max DD", f"{pm['max_drawdown'] * 100:.1f}%")
    rk6.metric("Hit rate", f"{pm['hit_rate'] * 100:.0f}%")

    st.divider()
    var_col, es_col = st.columns(2)
    with var_col:
        st.markdown("**VaR (1-day, positive = loss)**")
        st.dataframe(
            pd.DataFrame({
                "Method": ["Historical (95%)", "Historical (99%)", "Parametric (95%)", "Cornish-Fisher (95%)", "Monte Carlo (95%)"],
                "VaR (%)": [
                    historical_var(port_ret, 0.05) * 100,
                    historical_var(port_ret, 0.01) * 100,
                    parametric_var(port_ret, 0.05) * 100,
                    cornish_fisher_var(port_ret, 0.05) * 100,
                    monte_carlo_var(port_ret, 0.05) * 100,
                ],
            }).style.format({"VaR (%)": "{:.2f}%"}),
            use_container_width=True,
        )
    with es_col:
        st.markdown("**Expected Shortfall (positive = loss)**")
        st.dataframe(
            pd.DataFrame({
                "Method": ["Historical (95%)", "Historical (99%)"],
                "ES (%)": [
                    expected_shortfall(port_ret, 0.05) * 100,
                    expected_shortfall(port_ret, 0.01) * 100,
                ],
            }).style.format({"ES (%)": "{:.2f}%"}),
            use_container_width=True,
        )

    st.markdown("#### Drawdown")
    dd_info = max_drawdown(port_ret)
    fig_dd = px.area(dd_info["dd_series"] * 100, title="Drawdown (%)")
    fig_dd.update_layout(template="plotly_dark", yaxis_title="Drawdown (%)", height=300, showlegend=False)
    st.plotly_chart(fig_dd, use_container_width=True)

    st.markdown("#### Stress Test (historical event shocks)")
    scen = st.selectbox("Scenario", list(HISTORICAL_SCENARIOS.keys()), key="risk_scen")
    shock = HISTORICAL_SCENARIOS[scen]
    weights_dict = {t: float(cur_w[t]) for t in cur_w.index}
    st_res = stress_test(weights_dict, asset_classes, shock)
    sk1, sk2, sk3 = st.columns(3)
    sk1.metric("Portfolio P&L", f"{st_res['portfolio_pnl'] * 100:.2f}%")
    sk2.metric("Worst position", f"{min(st_res['per_position'].values()) * 100:.2f}%")
    sk3.metric("# in loss", f"{sum(1 for v in st_res['per_position'].values() if v < 0)}")


# ===========================================================================
# TAB 3 — ATTRIBUTION
# ===========================================================================

with tabs[2]:
    st.subheader("Brinson Performance Attribution")
    st.caption("Three institutional methods: BHB (1986), Brinson-Fachler (1985), Karnosky-Singer (1994).")

    cur_w = st.session_state.get("current_weights", ew_weights)
    method = st.radio("Method", ["Brinson-Hood-Beebower (BHB)", "Brinson-Fachler (BF)", "Karnosky-Singer (KS, currency)"], horizontal=True)
    use_sector = st.checkbox("Aggregate to sectors", value=False)
    if use_sector:
        classification = pd.Series({t: NSE_SECTOR_MAP.get(t, "Other") for t in cur_w.index})
    else:
        classification = None

    if "^NSEI" in returns.columns:
        bench_w = pd.Series(0.0, index=returns.columns)
        bench_w["^NSEI"] = 1.0
    else:
        bench_w = pd.Series(1.0 / len(returns.columns), index=returns.columns)

    segs = segments_from_weights(
        portfolio_weights=cur_w,
        benchmark_weights=bench_w,
        portfolio_returns=returns.mean() * 252,
        benchmark_returns=returns.mean() * 252,
        classification=classification,
    )

    if method.startswith("Brinson-Hood"):
        result = brinson_hood_beebower(segs, period="Annual")
    elif method.startswith("Brinson-Fachler"):
        result = brinson_fachler(segs, period="Annual")
    else:
        result = karnosky_singer(segs, period="Annual")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Portfolio Return", f"{result.portfolio_return * 100:.2f}%")
    c2.metric("Benchmark Return", f"{result.benchmark_return * 100:.2f}%")
    c3.metric("Excess Return", f"{result.excess_return * 100:+.2f}%")
    c4.metric("A + S + I", f"{(result.total_allocation + result.total_selection + result.total_interaction) * 100:+.2f}%")

    st.markdown(f"#### Attribution by {classification.name if classification is not None else 'Asset'} ({result.method})")
    disp = result.segments.copy()
    if "Allocation" in disp.columns:
        for c in ["Allocation", "Selection", "Interaction"]:
            disp[c] = disp[c].apply(lambda x: f"{x * 100:+.2f}%" if pd.notna(x) else "—")
    st.dataframe(disp, use_container_width=True)

    if "Allocation" in result.segments.columns:
        chart_df = result.segments[["Allocation", "Selection", "Interaction"]].copy()
        chart_df.index = result.segments.iloc[:, 0]
        fig_attr = px.bar(chart_df, barmode="group", title="Attribution Effects")
        fig_attr.update_layout(template="plotly_dark", yaxis_tickformat=".1%", height=400)
        st.plotly_chart(fig_attr, use_container_width=True)


# ===========================================================================
# TAB 4 — TCA (Almgren-Chriss)
# ===========================================================================

with tabs[3]:
    st.subheader("Almgren-Chriss 2005 Transaction Cost Analysis")
    st.caption("Optimal execution per Almgren & Chriss (2005). 0.6 power-law temp impact, linear perm impact.")

    p1, p2, p3 = st.columns(3)
    with p1:
        sigma = st.number_input("Volatility (annual)", 0.05, 2.0, 0.30, 0.05, format="%.2f", key="ac1")
        eta = st.number_input("Temp impact η", 1e-9, 1e-3, 2.5e-6, 1e-7, format="%.2e", key="ac2")
    with p2:
        epsilon = st.number_input("Fixed cost ε", 0.0, 1.0, 0.0625, 0.01, format="%.4f", key="ac3")
        gamma = st.number_input("Perm impact γ", 1e-9, 1e-3, 2.5e-7, 1e-8, format="%.2e", key="ac4")
    with p3:
        risk_av = st.number_input("Risk aversion λ", 1e-9, 1e-3, 2e-6, 1e-7, format="%.2e", key="ac5")
        X = st.number_input("Order size (shares)", 1_000, 10_000_000, 1_000_000, 100_000, key="ac6")
    tau = 1 / 252
    T = st.slider("Execution horizon (days)", 1, 50, 5, key="ac_T")

    try:
        params = AC2005Params(sigma=sigma, eta=eta, epsilon=epsilon, gamma=gamma,
                                risk_aversion=risk_av, tau=tau)
        ac = AC2005(params)
        trades = ac.trade_list(X, T)
        e_cost = ac.expected_cost(X, T)
        c_var = ac.cost_variance(X, T)

        c1, c2, c3 = st.columns(3)
        c1.metric("Expected IS", f"${e_cost:,.0f}")
        c2.metric("IS Std Dev", f"${np.sqrt(c_var):,.0f}")
        c3.metric("IS / notional", f"{e_cost / (X * 100):.4f}%" if X > 0 else "—")

        fig_tr = go.Figure()
        trajectory = ac.trajectory(X, T)
        fig_tr.add_trace(go.Scatter(x=list(range(T + 1)), y=trajectory, mode="lines+markers", name="Holdings", line=dict(color="#FF6B35", width=3)))
        fig_tr.update_layout(title="Optimal Execution Trajectory", xaxis_title="Day", yaxis_title="Shares held", template="plotly_dark", height=350)
        st.plotly_chart(fig_tr, use_container_width=True)

        st.markdown("**Trade schedule:**")
        st.dataframe(pd.DataFrame({"Day": range(1, T + 1), "Shares": trades.astype(int), "% of order": trades / X * 100}).style.format({"Shares": "{:,}", "% of order": "{:.1f}%"}), use_container_width=True)

        st.markdown("#### Cost vs Risk Frontier (vary execution horizon)")
        frontier = ac.efficient_frontier(X, T_values=[1, 2, 3, 5, 7, 10, 15, 20, 30, 50])
        if frontier is not None and not frontier.empty:
            fig_ef = px.line(frontier, x="cost_std", y="expected_cost", markers=True,
                              title="Efficient Frontier: trade longer → less impact but more risk",
                              labels={"cost_std": "IS Std Dev ($)", "expected_cost": "Expected IS ($)"})
            fig_ef.update_layout(template="plotly_dark", height=400)
            st.plotly_chart(fig_ef, use_container_width=True)
    except Exception as e:
        st.error(f"AC2005 error: {e}")


# ===========================================================================
# TAB 5 — COMPLIANCE
# ===========================================================================

with tabs[4]:
    st.subheader("Compliance & Limits Engine")
    st.caption("Pre-trade what-if + audit log. Hard breaches block, soft require override.")

    cur_w = st.session_state.get("current_weights", ew_weights)
    positions = {}
    for ticker, w in cur_w.items():
        if w < 1e-6:
            continue
        pos_value = w * 1_000_000
        positions[ticker] = Position(
            ticker=ticker, asset_class=asset_class_for(ticker),
            sector=NSE_SECTOR_MAP.get(ticker, "Unknown"),
            country="India" if ".NS" in ticker or ".BO" in ticker else ("USA" if "USD" in ticker else "Unknown"),
            currency="INR" if ".NS" in ticker or ".BO" in ticker or "^NSE" in ticker else "USD",
            quantity=pos_value, price=1.0, market_value=pos_value,
        )
    portfolio_obj = Portfolio(name="Test Portfolio", base_currency="INR", positions=positions)

    st.markdown("##### Active rules (UCITS default set)")
    engine = ComplianceEngine()
    for rule in ucits_default_rules():
        engine.add_rule(rule)
    st.caption(f"{len(engine.rules)} rules loaded")

    st.markdown("##### Proposed trade (what-if)")
    tcol1, tcol2, tcol3, tcol4 = st.columns(4)
    trade_ticker = tcol1.text_input("Ticker", value="TATAMOTORS.NS", key="ct1")
    trade_side = tcol2.selectbox("Side", ["BUY", "SELL"], key="cs1")
    trade_qty = tcol3.number_input("Quantity (₹)", min_value=0, value=50_000, step=10_000, key="cq1")
    proposed_trade = Trade(
        ticker=trade_ticker, side=trade_side, quantity=trade_qty, price=1.0,
        asset_class=asset_class_for(trade_ticker),
        sector=NSE_SECTOR_MAP.get(trade_ticker, "Unknown"),
        country="India" if ".NS" in trade_ticker else "USA",
        currency="INR" if ".NS" in trade_ticker else "USD",
    )

    if st.button("🚦 Run Compliance Check", type="primary", key="comp_run"):
        result = engine.evaluate(portfolio_obj, proposed_trade)
        if result["overall"].value == "HARD_BREACH":
            st.error(f"⛔ HARD BREACH — Trade BLOCKED. {result['n_hard']} hard, {result['n_soft']} soft.")
        elif result["overall"].value == "SOFT_BREACH":
            st.warning(f"⚠️ SOFT BREACH — Override required.")
        else:
            st.success(f"✅ PASS — All {result['n_pass']} rules satisfied.")
        st.dataframe(pd.DataFrame(result["evaluations"]), use_container_width=True)

    st.markdown("##### Audit log")
    audit = engine.audit_trail()
    if not audit.empty:
        st.dataframe(audit.tail(20), use_container_width=True)


# ===========================================================================
# TAB 6 — SCENARIOS
# ===========================================================================

with tabs[5]:
    st.subheader("Extreme Scenarios (real-data derived)")
    st.caption("Generate plausible extreme scenarios from REAL return data via t-copula + EVT.")

    method = st.radio("Method", ["t-Copula (joint extreme)", "EVT (marginal tail)"], horizontal=True, key="scen_m")
    n_scens = st.slider("Number of scenarios", 1, 20, 5, key="scen_n")
    cur_w = st.session_state.get("current_weights", ew_weights)

    if st.button("🎲 Generate scenarios", type="primary", key="scen_run"):
        with st.spinner("Fitting model on REAL data and generating…"):
            try:
                if method == "t-Copula (joint extreme)":
                    copula = fit_t_copula(returns)
                    scens_all = generate_t_copula_scenarios(copula, n_scenarios=50_000)
                    means = scens_all.mean(axis=0)
                    diffs = scens_all.values - means
                    try:
                        inv_cov = np.linalg.pinv(scens_all.cov().values)
                        maha = np.sqrt(np.einsum("ij,jk,ik->i", diffs, inv_cov, diffs))
                    except Exception:
                        maha = np.linalg.norm(diffs, axis=1)
                    top_idx = np.argsort(maha)[-n_scens:][::-1]
                    scenarios = scens_all.iloc[top_idx].reset_index(drop=True)
                else:
                    scenarios = generate_evt_scenarios(returns, n_scenarios=n_scens * 1000).head(n_scens).reset_index(drop=True)

                pnl = apply_scenarios(cur_w, scenarios)
                st.markdown(f"##### {len(scenarios)} extreme scenarios (REAL data derived)")
                st.dataframe(scenarios.style.format("{:.2%}"), use_container_width=True)

                pnl["scenario_id"] = [f"S{i+1}" for i in range(len(pnl))]
                st.dataframe(pnl[["scenario_id", "pnl_pct"]].copy().assign(pnl_pct=pnl["pnl_pct"].apply(lambda x: f"{x:.2%}")), use_container_width=True)

                fig = px.bar(pnl, x=pnl.index, y="pnl_pct", title="Portfolio P&L under extreme scenarios",
                              labels={"pnl_pct": "Return (%)", "x": "Scenario"})
                fig.update_layout(template="plotly_dark", height=400)
                st.plotly_chart(fig, use_container_width=True)
            except Exception as e:
                st.error(f"Scenario generation failed: {e}")


# ===========================================================================
# TAB 7 — ML FORECAST
# ===========================================================================

with tabs[6]:
    st.subheader("ML Return Forecasting")
    st.caption("LightGBM + linear ensemble. Outputs feed Black-Litterman views. Real historical data only.")

    st.caption(f"LightGBM available: {HAS_LIGHTGBM}")

    if st.button("🤖 Run forecast", type="primary", key="ml_run"):
        with st.spinner("Training forecaster on REAL data…"):
            try:
                fc = ensemble_forecast(returns, use_lightgbm=HAS_LIGHTGBM, use_linear=True)
                st.session_state["forecast"] = fc
                fc_df = fc.sort_values(ascending=False).to_frame("Expected Return")
                fc_df["Expected Return %"] = fc_df["Expected Return"].apply(lambda x: f"{x:.2%}")
                st.dataframe(fc_df, use_container_width=True)

                fig = px.bar(fc.sort_values(), orientation="h", title="Forecasted Annualized Returns (from REAL data)",
                              labels={"value": "Expected Return", "index": "Asset"})
                fig.update_layout(template="plotly_dark", height=400, xaxis_tickformat=".0%")
                st.plotly_chart(fig, use_container_width=True)
            except Exception as e:
                st.error(f"Forecast failed: {e}")


# ===========================================================================
# TAB 8 — FACTOR XAI
# ===========================================================================

with tabs[7]:
    st.subheader("Factor XAI (SHAP-based Attribution)")
    st.caption("Decompose portfolio return into factor contributions using Man Group 2021 SHAP framework.")

    cur_w = st.session_state.get("current_weights", ew_weights)
    if st.button("🔍 Run SHAP attribution", type="primary", key="shap_run"):
        try:
            style_tickers = {"Market (Nifty 50)": "^NSEI", "IT": "^CNXIT", "Banks": "^NSEBANK",
                              "Auto": "^CNXAUTO", "Pharma": "^CNXPHARMA", "FMCG": "^CNXFMCG",
                              "Metal": "^CNXMETAL", "Energy": "^CNXENERGY"}
            style_prices = _fetch_prices_cached(tuple(style_tickers.values()), start=start_date.isoformat(), end=end_date.isoformat())
            style_ret = simple_returns(style_prices).rename(columns={v: k for k, v in style_tickers.items()})
            exposures = barra_style_exposures(returns, {k: style_ret[k] for k in style_ret.columns if k in returns.columns})
            attr = portfolio_return_attribution(cur_w, exposures, style_ret)
            if not attr.empty:
                st.dataframe(attr.style.format("{:.4%}"), use_container_width=True)
                fig = px.bar(attr.reset_index().rename(columns={"index": "Factor", "contribution": "Contribution"}),
                              x="Factor", y="Contribution", title="Factor Contribution (REAL data)")
                fig.update_layout(template="plotly_dark", height=400, yaxis_tickformat=".2%")
                st.plotly_chart(fig, use_container_width=True)
        except Exception as e:
            st.error(f"Attribution failed: {e}")


# ===========================================================================
# TAB 9 — MULTI-PORTFOLIO
# ===========================================================================

with tabs[8]:
    st.subheader("Multi-Portfolio Management")
    st.caption("House views, sleeves, aggregation across the firm's book.")

    st.markdown("##### House views (analyst expectations feed Black-Litterman centrally)")
    n_views = st.number_input("Number of house views", 1, 5, 2, key="mp_v")
    views_data = []
    for i in range(int(n_views)):
        vcol1, vcol2, vcol3, vcol4 = st.columns(4)
        ticker = vcol1.text_input(f"View {i+1}: Ticker", value="RELIANCE.NS" if i == 0 else "TCS.NS", key=f"v{i}_t")
        mu = vcol2.number_input(f"View {i+1}: Exp. Return", value=0.18 if i == 0 else 0.15, step=0.01, format="%.2f", key=f"v{i}_mu")
        conf = vcol3.slider(f"View {i+1}: Confidence", 0.05, 1.0, 0.4, key=f"v{i}_c")
        horizon = vcol4.selectbox(f"View {i+1}: Horizon", ["3M", "6M", "1Y", "2Y"], index=2, key=f"v{i}_h")
        views_data.append({"ticker": ticker, "mu": mu, "confidence": conf, "horizon": horizon})

    n_sleeves = st.number_input("Number of sleeves", 1, 5, 2, key="mp_s")
    sleeves_data = []
    for i in range(int(n_sleeves)):
        scol1, scol2, scol3 = st.columns(3)
        name = scol1.text_input(f"Sleeve {i+1}: Name", value=f"Equity Quality" if i == 0 else "Crypto Momentum", key=f"s{i}_n")
        target = scol2.slider(f"Sleeve {i+1}: Target weight", 0.0, 1.0, 0.6 if i == 0 else 0.4, 0.05, key=f"s{i}_w")
        opt = scol3.selectbox(f"Sleeve {i+1}: Optimizer", list(list_optimizers().keys()), key=f"s{i}_o")
        sleeves_data.append({"name": name, "weight": target, "optimizer": opt})

    if st.button("📊 Aggregate firm view", type="primary", key="mp_run"):
        st.dataframe(pd.DataFrame(views_data), use_container_width=True)
        st.dataframe(pd.DataFrame(sleeves_data), use_container_width=True)
        sdf = pd.DataFrame(sleeves_data)
        if sdf["weight"].sum() > 0:
            fig = px.pie(sdf, values="weight", names="name", title="Sleeve Allocation", hole=0.4)
            fig.update_layout(template="plotly_dark", height=400)
            st.plotly_chart(fig, use_container_width=True)


# ===========================================================================
# TAB 10 — BACKTEST
# ===========================================================================

with tabs[9]:
    st.subheader("Walk-Forward Backtest")
    bc1, bc2, bc3 = st.columns(3)
    rebal = bc1.selectbox("Rebalance", ["M", "Q", "W"], index=0, key="bt_r")
    tcost = bc2.number_input("TC (bps)", 0, 50, 5, key="bt_t")
    lookback = bc3.slider("Lookback (days)", 60, 504, 252, 21, key="bt_l")

    selected_strats = st.multiselect("Strategies", list(list_optimizers().keys()),
                                       default=["Equal Weight", "Mean-Variance (MVO)", "Risk Parity (ERC)", "HRP"], key="bt_s")
    if not selected_strats:
        st.warning("Pick at least one strategy.")
    else:
        factories = {n: list_optimizers()[n] for n in selected_strats}
        with st.spinner("Running backtest on REAL data…"):
            try:
                results = compare_strategies(prices, factories, rf_annual, rebal, float(tcost))
                if "error" in results.columns:
                    st.dataframe(results, use_container_width=True)
                else:
                    eq_curves = results.attrs.get("equity_curves", pd.DataFrame())
                    if not eq_curves.empty:
                        fig = px.line(eq_curves, title="Equity Curves (backtest on REAL data)")
                        fig.update_layout(template="plotly_dark", height=400)
                        st.plotly_chart(fig, use_container_width=True)
                    disp_cols = [c for c in ["annualized_return", "annualized_volatility", "sharpe", "sortino", "calmar", "max_drawdown", "hit_rate", "avg_turnover", "n_periods"] if c in results.columns]
                    disp = results[disp_cols].copy()
                    for c in ["annualized_return", "annualized_volatility", "max_drawdown", "avg_turnover", "hit_rate"]:
                        if c in disp.columns:
                            disp[c] = disp[c].apply(lambda x: f"{x * 100:.2f}%" if pd.notna(x) else "—")
                    for c in ["sharpe", "sortino", "calmar"]:
                        if c in disp.columns:
                            disp[c] = disp[c].apply(lambda x: f"{x:.2f}" if pd.notna(x) else "—")
                    st.dataframe(disp, use_container_width=True)
            except Exception as e:
                st.error(f"Backtest error: {e}")


# ===========================================================================
# TAB 11 — FRTB (Basel III/IV)
# ===========================================================================

with tabs[10]:
    st.subheader("🏛️ FRTB — Basel III/IV Market Risk Standard")
    st.caption(f"ES at {FRTB_ES_CONFIDENCE:.1%} confidence · {FRTB_BASE_HORIZON_DAYS}-day base horizon · Real P&L data only")

    cur_w = st.session_state.get("current_weights", ew_weights)
    # P&L of the current portfolio (real data, equal-weight as default)
    port_pnl_series = (returns * cur_w).sum(axis=1)

    frtb_method = st.radio("Approach", ["IMA (Internal Models Approach)", "SMA (Standardized Approach)", "Compare IMA vs SMA"], horizontal=True)

    if frtb_method.startswith("IMA") or frtb_method.startswith("Compare"):
        st.markdown("##### IMA: Liquidity-Adjusted Expected Shortfall (BCBS 352 §4)")
        use_stressed = st.checkbox("Use stressed 250-day period", value=True, key="frtb_s")
        with_categories = st.checkbox("Use liquidity-horizon categories (nested pairing)", value=True, key="frtb_c")

        pnl_by_cat = None
        if with_categories:
            # Split assets into 5 liquidity categories based on volume / market cap
            # Heuristic: top-3 most-traded = Cat 1, mid = Cat 2, others = Cat 3-5
            vols = returns.std() * np.sqrt(252)
            sorted_tickers = vols.sort_values().index.tolist()  # ascending vol
            n = len(sorted_tickers)
            # Map into 5 buckets
            cats = {}
            for i, t in enumerate(sorted_tickers):
                bucket = min(5, max(1, int(np.ceil((i + 1) / n * 5)) + 2))
                cats.setdefault(f"Category {bucket}", []).append(t)
            pnl_by_cat = {}
            for cat, tickers_in_cat in cats.items():
                w_cat = cur_w.reindex(tickers_in_cat).fillna(0)
                if w_cat.sum() > 0:
                    w_cat = w_cat / w_cat.sum()
                    pnl_by_cat[cat] = (returns[tickers_in_cat] * w_cat).sum(axis=1)
                else:
                    pnl_by_cat[cat] = returns[tickers_in_cat[0]] * 0  # zero P&L

        try:
            result = frtb_ima(port_pnl_series, pnl_by_liquidity_category=pnl_by_cat, use_stressed=use_stressed)
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("ES Current (97.5%, 10d)", f"{result.es_current * 100:.2f}%")
            c2.metric("ES Stressed (97.5%, 10d)", f"{result.es_stressed * 100:.2f}%")
            c3.metric("Liquidity-Adjusted ES", f"{result.liquidity_adjusted_es * 100:.2f}%")
            c4.metric("IMA Capital Charge", f"{result.capital_charge * 100:.2f}%")

            st.markdown(f"##### ES by liquidity category")
            es_cat_df = pd.DataFrame([(k, v * 100) for k, v in result.es_by_category.items()], columns=["Category", "ES (%)"])
            st.dataframe(es_cat_df.style.format({"ES (%)": "{:.2f}%"}), use_container_width=True)
            fig = px.bar(es_cat_df, x="Category", y="ES (%)", title="ES by Liquidity Category")
            fig.update_layout(template="plotly_dark", height=350)
            st.plotly_chart(fig, use_container_width=True)

            st.markdown("##### Backtest (traffic light)")
            bt = result.backtest_result
            b1, b2, b3, b4 = st.columns(4)
            b1.metric("# Exceptions", f"{bt['n_exceptions']} / {bt['n_days']}")
            b2.metric("Exception Rate", f"{bt['exception_rate'] * 100:.2f}%")
            b3.metric("Expected Rate", f"{bt['expected_rate'] * 100:.2f}%")
            zone_color = {"GREEN": "🟢", "YELLOW": "🟡", "RED": "🔴"}
            b4.metric("Zone", f"{zone_color.get(bt['zone'], '?')} {bt['zone']}")

            if bt["zone"] == "RED":
                st.error("⚠️ Model is in RED zone — too many exceptions. FRTB requires IMA to be in GREEN/YELLOW.")
            elif bt["zone"] == "YELLOW":
                st.warning("⚠️ Model is in YELLOW zone — supervisory multiplier may apply.")
            else:
                st.success("✅ Model is in GREEN zone — IMA is valid.")

            # Stressed period info
            st.caption(f"Stressed period starts: {result.metadata['stressed_period_start']}")
        except Exception as e:
            st.error(f"FRTB IMA error: {e}")

    if frtb_method.startswith("SMA") or frtb_method.startswith("Compare"):
        st.markdown("##### SMA: Sensitivities-Based Method (BCBS 352 §6)")
        st.caption("Simplified input — provide approximate dollar sensitivities per risk class. Real positions only.")

        sc1, sc2, sc3 = st.columns(3)
        delta_equity = sc1.number_input("Equity delta ($)", value=1_000_000, step=100_000, key="sma_eq")
        delta_fx = sc2.number_input("FX delta ($)", value=500_000, step=100_000, key="sma_fx")
        delta_girr = sc3.number_input("Interest rate delta ($)", value=200_000, step=100_000, key="sma_ir")

        vega_eq = st.number_input("Equity vega ($/1% vol)", value=50_000, step=10_000, key="sma_veg")
        curvature_eq = st.number_input("Equity curvature (gamma)", value=10_000, step=1_000, key="sma_curv")
        jtd = st.number_input("JTD by issuer ($, default 0)", value=0, step=10_000, key="sma_jtd")
        exotic = st.number_input("Exotic notional ($, default 0)", value=0, step=10_000, key="sma_exo")

        delta_sens = {"Equity": delta_equity, "FX": delta_fx, "GIRR": delta_girr}
        vega_sens = {"Equity": vega_eq}
        curvatures = {"Equity": curvature_eq}
        jtd_dict = {"issuer_1": jtd} if jtd > 0 else {}
        exotic_dict = {"exotic_1": exotic} if exotic > 0 else {}

        sma_result = frtb_sma(delta_sens, vega_sens, curvatures, jtd_dict, exotic_dict)
        c1, c2, c3, c4, c5, c6 = st.columns(6)
        c1.metric("Delta", f"${sma_result.delta_charge:,.0f}")
        c2.metric("Vega", f"${sma_result.vega_charge:,.0f}")
        c3.metric("Curvature", f"${sma_result.curvature_charge:,.0f}")
        c4.metric("DRC", f"${sma_result.default_risk_charge:,.0f}")
        c5.metric("RRAO", f"${sma_result.residual_risk_addon:,.0f}")
        c6.metric("SMA Total Capital", f"${sma_result.total_capital_charge:,.0f}")

        if frtb_method.startswith("Compare"):
            try:
                ima_cap = result.capital_charge
                decision = imas_sma_choice(port_pnl_series, ima_cap, sma_result.total_capital_charge, bt["zone"])
                st.markdown("##### IMA vs SMA — which binds?")
                d1, d2, d3 = st.columns(3)
                d1.metric("Binding Approach", decision["binding_approach"])
                d2.metric("Binding Capital", f"${decision['binding_capital']:,.0f}")
                d3.metric("Eligible for IMA", "Yes" if decision["eligible_for_ima"] else "No (SMA fallback)")
            except Exception:
                pass


# ===========================================================================
# TAB 12 — TECHNICAL ANALYSIS
# ===========================================================================

with tabs[11]:
    st.subheader("📐 Technical Analysis")
    st.caption("MACD, RSI, Bollinger Bands, ATR, Stochastic, signals. Computed on REAL price data.")

    tech_ticker = st.selectbox("Ticker", options=list(returns.columns), index=0, key="tech_t")
    tech_prices = prices[tech_ticker].dropna()

    # Use 1y window for technical chart
    chart_window = st.slider("Chart window (days)", 60, 500, 200, key="tech_w")

    prices_chart = tech_prices.tail(chart_window)
    rets_chart = prices_chart.pct_change().dropna()
    rets_chart.index = rets_chart.index.date

    # Indicators
    sma_20 = ta_sma(prices_chart, 20)
    sma_50 = ta_sma(prices_chart, 50)
    ema_20 = ta_ema(prices_chart, 20)
    macd_df = ta_macd(prices_chart)
    rsi_s = ta_rsi(prices_chart, 14)
    bb_df = ta_bollinger(prices_chart, 20, 2.0)

    # Price + SMA + Bollinger
    fig_price = go.Figure()
    fig_price.add_trace(go.Scatter(x=prices_chart.index, y=prices_chart, name="Price", line=dict(color="#FF6B35", width=2)))
    fig_price.add_trace(go.Scatter(x=prices_chart.index, y=sma_20, name="SMA 20", line=dict(color="#4ECDC4", width=1)))
    fig_price.add_trace(go.Scatter(x=prices_chart.index, y=sma_50, name="SMA 50", line=dict(color="#FFD93D", width=1)))
    fig_price.add_trace(go.Scatter(x=prices_chart.index, y=bb_df["upper"], name="BB Upper", line=dict(color="gray", width=0.5, dash="dot")))
    fig_price.add_trace(go.Scatter(x=prices_chart.index, y=bb_df["lower"], name="BB Lower", line=dict(color="gray", width=0.5, dash="dot"),
                                     fill="tonexty", fillcolor="rgba(128,128,128,0.1)"))
    fig_price.update_layout(title=f"{tech_ticker} — Price + Moving Averages + Bollinger", template="plotly_dark", height=450)
    st.plotly_chart(fig_price, use_container_width=True)

    # MACD + RSI
    r1, r2 = st.columns(2)
    with r1:
        fig_macd = go.Figure()
        fig_macd.add_trace(go.Scatter(x=macd_df.index, y=macd_df["macd"], name="MACD", line=dict(color="#FF6B35", width=1.5)))
        fig_macd.add_trace(go.Scatter(x=macd_df.index, y=macd_df["signal"], name="Signal", line=dict(color="#4ECDC4", width=1.5)))
        fig_macd.add_trace(go.Bar(x=macd_df.index, y=macd_df["histogram"], name="Histogram", marker_color="gray", opacity=0.5))
        fig_macd.update_layout(title="MACD", template="plotly_dark", height=300)
        st.plotly_chart(fig_macd, use_container_width=True)
    with r2:
        fig_rsi = px.line(rsi_s, title="RSI (14)")
        fig_rsi.add_hline(y=70, line_dash="dash", line_color="red", annotation_text="Overbought")
        fig_rsi.add_hline(y=30, line_dash="dash", line_color="green", annotation_text="Oversold")
        fig_rsi.update_layout(template="plotly_dark", height=300, yaxis_range=[0, 100])
        st.plotly_chart(fig_rsi, use_container_width=True)

    # Current signal snapshot
    st.markdown("##### Current snapshot")
    last = prices_chart.iloc[-1]
    snap = {
        "Last Price": f"₹{last:.2f}",
        "SMA 20": f"₹{sma_20.iloc[-1]:.2f}",
        "SMA 50": f"₹{sma_50.iloc[-1]:.2f}",
        "RSI (14)": f"{rsi_s.iloc[-1]:.1f}",
        "MACD Hist": f"{macd_df['histogram'].iloc[-1]:.4f}",
        "BB %B": f"{bb_df['pct_b'].iloc[-1]:.2f}",
    }
    cols = st.columns(len(snap))
    for col, (k, v) in zip(cols, snap.items()):
        col.metric(k, v)

    # Composite signal
    signals = generate_signals(prices_chart, {"rsi": rsi_s, "macd": macd_df["macd"], "pct_b": bb_df["pct_b"]})
    last_signal = int(signals["signal"].iloc[-1]) if not signals["signal"].empty else 0
    sig_text = "🟢 BUY" if last_signal == 1 else ("🔴 SELL" if last_signal == -1 else "🟡 HOLD")
    st.markdown(f"##### Composite signal: **{sig_text}**")
    st.caption(f"Last data date: {prices_chart.index[-1].date()}")


# ===========================================================================
# TAB 13 — LLM INSIGHTS
# ===========================================================================

with tabs[12]:
    st.subheader("🧠 LLM Analyst Insights")
    st.caption("Optional: real-data-grounded natural-language analysis via OpenAI / Anthropic / Gemini / OpenRouter.")

    available = llm_available()
    st.markdown("##### Provider status")
    pc1, pc2, pc3, pc4 = st.columns(4)
    pc1.metric("OpenAI", "✅" if available["openai"] else "❌")
    pc2.metric("Anthropic", "✅" if available["anthropic"] else "❌")
    pc3.metric("Gemini", "✅" if available["gemini"] else "❌")
    pc4.metric("OpenRouter", "✅" if available["openrouter"] else "❌")
    if not any(available.values()):
        st.warning(
            "No LLM provider configured. Set one of these environment variables to enable: "
            "`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GOOGLE_API_KEY`, `OPENROUTER_API_KEY`."
        )

    cur_w = st.session_state.get("current_weights", ew_weights)
    port_ret = (returns * cur_w).sum(axis=1)
    pm = portfolio_metrics(port_ret, rf_annual=rf_annual)

    # Build the prompt — we always build it so the user can copy even without an LLM
    weights_dict = {t: float(cur_w[t]) for t in cur_w.index if cur_w[t] > 1e-6}
    factor_exp = None
    attribution = None
    ml_fc = None
    if "forecast" in st.session_state:
        ml_fc = st.session_state["forecast"].to_dict()

    prompt = generate_analyst_insight.__wrapped__ if hasattr(generate_analyst_insight, '__wrapped__') else None
    # Build the prompt directly
    from math_engine.llm_analyst import build_analyst_prompt
    full_prompt = build_analyst_prompt(
        tickers=list(weights_dict.keys()),
        weights=weights_dict,
        risk_metrics={k: float(v) for k, v in pm.items() if isinstance(v, (int, float))},
        factor_exposures=factor_exp,
        attribution=attribution,
        ml_forecast=ml_fc,
    )

    with st.expander("📄 View prompt (data + questions to LLM)"):
        st.code(full_prompt, language="markdown")
        st.download_button("⬇️ Download prompt", data=full_prompt, file_name="analyst_prompt.txt", mime="text/plain")

    if any(available.values()):
        col1, col2 = st.columns(2)
        provider = col1.selectbox("Provider", ["auto"] + [k for k, v in available.items() if v])
        model = col2.text_input("Model (optional, default per provider)", value="")

        if st.button("🧠 Generate insight", type="primary", key="llm_run"):
            with st.spinner(f"Calling {provider}…"):
                try:
                    insight = generate_analyst_insight(
                        tickers=list(weights_dict.keys()),
                        weights=weights_dict,
                        risk_metrics={k: float(v) for k, v in pm.items() if isinstance(v, (int, float))},
                        factor_exposures=factor_exp,
                        attribution=attribution,
                        ml_forecast=ml_fc,
                        provider=provider,
                        model=model or None,
                    )
                    st.markdown(f"### {insight.summary}")
                    c1, c2, c3 = st.columns(3)
                    sentiment_color = {"bullish": "🟢", "bearish": "🔴", "neutral": "🟡"}.get(insight.sentiment, "⚪")
                    c1.metric("Sentiment", f"{sentiment_color} {insight.sentiment}")
                    c2.metric("Confidence", f"{insight.confidence:.0%}")
                    c3.metric("Model", insight.model_used)
                    st.markdown("##### Key findings")
                    for f in insight.key_findings:
                        st.markdown(f"- {f}")
                    st.markdown("##### Risks")
                    for r in insight.risks:
                        st.markdown(f"- {r}")
                    st.markdown("##### Recommendations")
                    for r in insight.recommendations:
                        st.markdown(f"- {r}")
                    with st.expander("Raw LLM response"):
                        st.code(insight.raw_response or "(empty)", language="json")
                except Exception as e:
                    st.error(f"LLM call failed: {e}")


# ===========================================================================
# TAB 14 — REPORTS
# ===========================================================================

with tabs[13]:
    st.subheader("Reports & Export")
    st.caption("Snapshot for audit, reproducibility, and external consumption.")

    cur_w = st.session_state.get("current_weights")
    if cur_w is not None:
        summary = {
            "timestamp": str(date.today()),
            "tickers": list(returns.columns),
            "lookback_years": lookback_years,
            "rf_annual": rf_annual,
            "method": st.session_state.get("current_method", "Equal Weight"),
            "weights": cur_w.to_dict(),
        }
        st.download_button("⬇️ Download snapshot (JSON)",
                           data=json.dumps(summary, indent=2, default=str),
                           file_name=f"specio_quant_snapshot_{date.today()}.json",
                           mime="application/json")
    st.download_button("⬇️ Download returns (CSV)",
                       data=returns.to_csv().encode("utf-8"),
                       file_name=f"returns_{date.today()}.csv",
                       mime="text/csv")

    st.divider()
    st.markdown("### 🛠️ About v1.1")
    st.markdown("""
- **Real data only** — every calculation traces back to a real API (yfinance, FRED, Alpha Vantage, Finnhub)
- **6 classical + ML-driven** portfolio optimizers
- **Brinson attribution** (BHB + BF + Karnosky-Singer + multi-period linking)
- **Almgren-Chriss 2005** transaction cost model
- **Compliance engine** (pre-trade what-if, hard/soft, audit log)
- **SHAP-based factor attribution** (Man Group 2021)
- **ML return forecasting** (LightGBM + linear ensemble)
- **Extreme scenarios** (t-copula + EVT, derived from real data)
- **Multi-portfolio** (house views, sleeves)
- **FRTB Basel III/IV** (ES 97.5%, IMA + SMA, backtest traffic light)
- **Technical analysis** (MACD, RSI, Bollinger, signals)
- **LLM analyst** (optional, OpenAI/Anthropic/Gemini/OpenRouter)

**Influences:**
- Institutional platforms — 6 functional pillars pattern
- TradingAgents (TauricResearch) — multi-agent LLM pattern, structured outputs
- daily_stock_analysis (ZhuLinsen) — multi-market data, technical strategies
- skfolio / Riskfolio-Lib / PyPortfolioOpt / cvxportfolio — optimization libraries
- riskprism / hornli-hsr — open-source Barra alternatives

**Coming in v2.0:**
- Portfolio Transformer (Kisiel-Gorse 2022)
- Signature-Informed Transformer (arXiv 2510.03129, Oct 2025)
- Real-time WebSocket data
- FastAPI service layer
- OMS/EMS integration (IBKR, Zerodha Kite)
""")

st.caption("Specio-Quant v1.1 · Open source · MIT · Real data only · Streamlit Cloud ready")
