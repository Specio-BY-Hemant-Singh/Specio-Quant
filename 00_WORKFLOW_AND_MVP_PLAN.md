# Portfolio Optimizer + Risk Dashboard — SSS-Tier Build

> **Codename:** *Atlas Quant* (placeholder — rename freely)
> **Audience:** Quant analysts, buy-side investment firms, prop shops, family offices — **India-first** (NSE/BSE equities + crypto + Indian risk-free rate)
> **Goal:** Open-source, institution-grade portfolio construction + risk analytics platform
> **MVP target:** 3–4 days, then a 4–6 week hardening pass
> **Deploy target:** Streamlit Community Cloud (free public demo)

---

## 0.1 India-Specific Adjustments (v1 final stack)

| Concern | Choice | Why |
|---|---|---|
| **Indian equities data** | `yfinance` with `.NS` (NSE) and `.BO` (BSE) suffixes | Free, no API key, works for the full Nifty 500 + indices. Examples: `RELIANCE.NS`, `TCS.NS`, `^NSEI` (Nifty 50), `^NSEBANK` (Bank Nifty). |
| **Crypto data** | `yfinance` (BTC-USD, ETH-USD, etc.) + `ccxt` for INR pairs (BTC-INR via WazirX/CoinDCX) | yfinance is free and reliable; ccxt for INR-denominated prices when needed. |
| **Indian risk-free rate** | RBI 10-Year G-Sec yield, scraped from RBI website; fallback constant 6.75% (2026) | Most accurate free proxy. Cached for 24h. |
| **Indian indices / universe** | Nifty 50 (`^NSEI`), Nifty 500 (`^CRSLDX`), sectoral indices (Nifty IT, Bank, Auto, Pharma, FMCG, Metal, Energy, Realty) | All available on yfinance. |
| **Currency** | INR base, FX-adjusted returns where crypto is USD-denominated | Use `INR=X` (USD/INR) from yfinance. |
| **Market hours** | 9:15 AM – 3:30 PM IST, Mon–Fri (excluding NSE holidays) | Calendar handled in backtest engine. |
| **Factor model** | Barra-lite for **Nifty 500** universe (10 styles × 12 industries); data from yfinance + NSE sector classifications | Smaller universe than US Russell 3000, but same methodology. |
| **Sector classification** | NSE sector indices or hard-coded GICS mapping for top 100 NSE stocks | Sufficient for MVP factor model. |
| **Tax-aware optimization (v2)** | LTCG 12.5% (>1yr), STCG 15% (<1yr) on equities; 30% on crypto | Add as a constraint later; for MVP we just log. |
| **Streamlit Cloud notes** | 1GB RAM limit, cold start, public repo required | Cache aggressively with `st.cache_data` and `st.cache_resource`, prefer polars over pandas for memory. |

**Ticker format examples for the UI:**
- `RELIANCE.NS`, `TCS.NS`, `HDFCBANK.NS`, `INFY.NS` (NSE)
- `RELIANCE.BO` (BSE)
- `^NSEI` (Nifty 50 index)
- `BTC-USD`, `ETH-USD` (crypto, USD)
- `BTC-INR` via ccxt (crypto, INR)

---

## 0. TL;DR

- **Stack that actually works in 2026:** Python core (`polars` + `numpy` + `scipy`), `skfolio` (or `Riskfolio-Lib` for breadth) as the optimization engine, `statsmodels`/`arch` for econometrics, `yfinance`/`SEC EDGAR` for free data, `FastAPI` for the API layer, **Streamlit for MVP → React + Plotly for the production dashboard**, `Postgres` + `DuckDB` for storage, `MLflow` for experiment tracking.
- **Architecture:** a 4-layer separation — *Data → Math Engine → API/Service → UI* — with the math engine **decoupled from the UI** (this is what most DIY dashboards get wrong and what makes them unmaintainable).
- **MVP scope (Days 1–4):** classical optimization stack (Mean-Variance, Black-Litterman, HRP, Risk Parity, CVaR) + a risk dashboard with VaR/CVaR, drawdown, factor exposure, stress tests, and one machine-learning enhancement (Black-Litterman with ML return views).
- **Differentiation vs open-source peers:** none of the existing projects (`PyPortfolioOpt`, `Riskfolio-Lib`, `skfolio`, `market-risk-dashboard`, `p_and_l_risk_dashboard`) bundle **all five** of (a) multi-model optimization, (b) Barra-style factor decomposition, (c) full risk engine with parametric/historical/MC VaR, (d) walk-forward backtest harness, (e) institutional dashboard UX. That's the gap we fill.

---

## 1. Landscape Analysis (what's out there, what's missing)

### 1.1 Open-source portfolio optimization libraries

| Library | Strengths | Weakness vs our goal | Verdict |
|---|---|---|---|
| **skfolio** (arXiv 2507.04176, July 2025) | scikit-learn API, 20+ risk measures incl. CDaR/EDaR, walk-forward CV, Black-Litterman with factor views, entropy pooling. Maintained by Hugging Face/Orión Finance. | Library only — no data layer, no UI, no factor model. | **Adopt as primary engine** |
| **Riskfolio-Lib** | Broadest solver coverage (LP/QP/SOCP/SDP), 30+ portfolios (incl. Risk Parity variants), Plotly plotting. | Heavier, less ML-native than skfolio. | Use as secondary engine for cross-validation |
| **PyPortfolioOpt** (JOSS paper) | Most popular (JOSS), clean MVO/Black-Litterman/HRP API. | scipy backend historically less numerically stable, less coverage of risk measures. | Reference implementation, can swap in |
| **cvxportfolio** | Designed for *backtesting* with transaction costs, rolling optimization. | Narrower optimization coverage. | Adopt for backtest loop |
| **Deepdow** | Connects deep learning → portfolio weights in single forward pass. | Research-grade, no UI. | Use as ML layer inspiration |
| **empyrial** | All-in-one, batteries-included. | Less rigorous math, less actively maintained. | Skip |
| **FactorAnalytics** (braverock) | Closest to a Barra-style open-source factor model. | R package, no Python equivalent in scope. | Borrow methodology only |

### 1.2 Open-source risk dashboards (what people have actually built)

| Project | Stack | Lesson for us |
|---|---|---|
| `market-risk-dashboard` (TR-3N) | Streamlit + yfinance + scipy | The "CSV-tickers-in" UX is good — keep it as a v0 entry point |
| `risk-dashboard` (manyan-chan) | Streamlit + Plotly, stress scenarios | Stress-test UI patterns translate directly to our scenario engine |
| `p_and_l_risk_dashboard` (sm2774us) | Dash + Postgres + Docker, MVC separation | **MVC separation is the right call** — math decoupled from presentation |
| `ShufangWashU/market-risk-dashboard` | Streamlit + GARCH + Monte Carlo | GARCH and Monte Carlo are table-stakes for institutional feel |
| `ScottMorgan85/portfolio-dashboard` | Streamlit + HRP dendrograms | Hierarchical clustering viz is a great "aha" moment — include it |
| `JCP9415/crypto-risk-management-pro` | Streamlit, Bayesian quantitative risk analysis | Crypto VaR with backtesting — shows the backtest module has demand |
| `saanvikanodia` real-time risk dashboard | Streamlit, parametric + historical VaR, contribution-to-risk, stress shock combinations | **This is the closest UX inspiration** — copy the layout philosophy |

**Common gap across all of these:** every one of them is a single-Streamlit-file demo with simulated or shallow data, none have a real data layer, none have a proper factor model, none have walk-forward validation, and none have a stable API for institutional integration. **That's our wedge.**

### 1.3 Factor model / Barra alternatives

| Project | What it does | Lesson |
|---|---|---|
| **riskprism** (wanxinwanxin) | Open-source Barra-style model: market + 9 styles + 30 industries, ~2800 US names, daily cross-sections from SEC EDGAR. Published artifacts + MCP server. | **Closest competitor to Barra we've seen.** Their MCP server approach is interesting. |
| **hornli-hsr** (Hornliquant) | Open-source Barra-specific-return model, Russell 3000, EWMA cov. | Reference for EWMA covariance |
| **openfactor** (ralliesai) | Multi-factor risk model, open data | Validates demand for an open alternative |
| **RiskModels.app** | API-native Barra decomposition w/ ETF hedge ratios | Validates the API-first delivery model |
| **Genesis Risk Monitor** | €25/mo Barra-style + VaR + stress | The "Barra for the rest of us" market is real |

**Institutional benchmarks** (commercial, for reference only): MSCI BarraOne (~$100K+/yr), Bloomberg PORT (~$24K+ Terminal req), FactSet Risk (~$12–40K), Axioma/Qontigo (~$30–80K). **The affordable alternative tier is a real, growing market.**

### 1.4 Research papers to internalize (so we get the math right)

1. **Markowitz (1952)** — the original MVO; understand its well-documented instability.
2. **Black & Litterman (1992)** — Bayesian prior + analyst views, the institutional default.
3. **Lopez de Prado (2016)** — Hierarchical Risk Parity, ML-inspired, more robust than MVO. **Paper: *Building Diversified Portfolios that Outperform Out-of-Sample*.**
4. **Rockafellar & Uryasev (2002)** — CVaR optimization, the modern tail-risk standard.
5. **Menchero, Orr & Wang (2011)** — Barra USE4 methodology. The reference for cross-sectional factor estimation.
6. **Ledoit & Wolf (2004)** — Covariance shrinkage, the noise-killer for small N.
7. **Cooper et al. (2020)** — Black-Litterman with Risk Parity prior (relevant for hedge funds).
8. **arXiv 2507.04176 (2025)** — skfolio design paper, read for design philosophy.
9. **arXiv 2402.16609 (2024)** — Transformer + Black-Litterman hybrid.
10. **arXiv 2508.11856 (Aug 2025)** — RL + Bayesian HRP, frontier direction for v2.
11. **arXiv 2411.05807 (2024)** — Unification of HRP and Min-Variance, more advanced HRP theory.
12. **Riskfolio-Lib docs** — practical solver selection table (LP/QP/SOCP/SDP per risk measure).

### 1.5 Internal stack patterns at real quant firms (signals from job posts + LinkedIn)

- **Lazard** (Senior Quant Developer posting, Boston): Python preferred; **Polars/DuckDB/scikit-learn**; portfolio construction = optimizer/rebalancer + constraint management + universe logic. **The constraint-management abstraction is the key thing most DIY projects miss.**
- **Carlos Toledo** (LinkedIn): "enterprise-grade quantitative execution engine on AWS/Kubernetes, end-to-end ML pipelines… Python, TypeScript (NestJS), **FastAPI, Polars, PostgreSQL, Redis, scikit-learn, MLflow, Docker, Kubernetes, AWS (EKS, SQS, S3, RDS, ECR)**" — this is the modern quant stack and our target.
- **Buy-side standard** (recurring pattern in JD analysis): research notebook → backtest harness → optimizer service → risk service → factor service → OMS integration. We replicate this in MVP form.

---

## 2. Recommended Tech Stack (v1)

| Layer | Choice | Why |
|---|---|---|
| **DataFrames** | `polars` (primary) + `pandas` (interop) | 5–10× faster than pandas, lazy eval, Arrow-native, used at Lazard/Carlos Toledo. |
| **Analytics DB** | `DuckDB` (local) + `Postgres` (team) | DuckDB for research/exploration, Postgres for the deployed app. |
| **Optimization engine** | `skfolio` (primary) + `Riskfolio-Lib` (fallback) | sklearn API = testable, scikit-learn cross-validation out of the box. |
| **Econometrics** | `statsmodels`, `arch` (GARCH), `scipy` | Standard. |
| **Risk math** | Custom + `arch` + numpy vectorization | No good Python risk-only lib exists; build it. |
| **Covariance** | `sklearn.covariance.LedoitWolf` (shrinkage) | Noise killer for small N. |
| **Factor model** | DIY Barra-lite (10 styles + 12 industries, US universe) following riskprism methodology | Differentiator. |
| **Data sources (MVP)** | `yfinance` (prices), `pandas-datareader` (FRED for risk-free rate), SEC EDGAR (fundamentals for factor model) | Free, no API key, no vendor lock-in. |
| **Data sources (v2)** | Polygon.io, Tiingo, Alpha Vantage (intraday), Quandl (fundamentals) | When we have paying users. |
| **API layer** | `FastAPI` + `pydantic v2` | Async, typed, the de-facto standard. |
| **Dashboard (MVP)** | `Streamlit` + `Plotly` | Fastest path to a working demo. |
| **Dashboard (v2)** | React + Plotly Dash or Vite + Tremor + Plotly.js | When we need institutional UX. |
| **Auth (MVP)** | Streamlit's built-in + simple bearer token | Don't over-engineer. |
| **Auth (v2)** | Auth0 or Clerk | When we have multi-tenant. |
| **Experiment tracking** | `MLflow` | Standard. |
| **Testing** | `pytest` + `hypothesis` (property-based) + `pandera` (data schemas) | Math bugs are silent killers — we test hard. |
| **Container** | `Docker` (single file for MVP), then docker-compose | Reproducibility. |
| **CI** | GitHub Actions | Standard. |
| **Hosting (MVP)** | Streamlit Community Cloud | Free demo deploy. |
| **Hosting (v2)** | AWS (ECS Fargate) or Railway | When we're ready. |

---

## 3. Architecture (4 layers, decoupled)

```
┌──────────────────────────────────────────────────────────────┐
│                      PRESENTATION LAYER                      │
│   Streamlit MVP ──► React + Plotly v2 ──► API clients v3     │
│   (decision UI, dashboards, reports, what-if sandbox)        │
└────────────────────────┬─────────────────────────────────────┘
                         │ HTTP / JSON
┌────────────────────────▼─────────────────────────────────────┐
│                   SERVICE / API LAYER (FastAPI)              │
│   /optimize   /risk   /backtest   /factors   /data           │
│   Each endpoint → typed pydantic → service → response        │
└────────────────────────┬─────────────────────────────────────┘
                         │
┌────────────────────────▼─────────────────────────────────────┐
│                  MATH / DOMAIN ENGINE (pure Python)          │
│  ┌────────────┐  ┌────────────┐  ┌─────────────┐  ┌────────┐│
│  │ Optimizer  │  │   Risk     │  │   Factor    │  │Backtest││
│  │  Service   │  │  Service   │  │   Service   │  │ Engine ││
│  │            │  │            │  │             │  │        ││
│  │ MVO        │  │ VaR/CVaR   │  │ Barra-lite  │  │Walk-   ││
│  │ Black-     │  │ Parametric │  │ 10 styles   │  │forward ││
│  │ Litterman  │  │ Historical│  │ 12 inds     │  │CV      ││
│  │ HRP        │  │ Monte Carlo│  │ US universe │  │Tcost   ││
│  │ Risk Parity│  │ Stress    │  │ EWMA cov    │  │Rebal   ││
│  │ CVaR       │  │ Drawdown  │  │             │  │        ││
│  └────────────┘  └────────────┘  └─────────────┘  └────────┘│
└────────────────────────┬─────────────────────────────────────┘
                         │
┌────────────────────────▼─────────────────────────────────────┐
│                       DATA LAYER                             │
│  Polars/Parquet (prices) ─► DuckDB (research) ─► Postgres    │
│  yfinance │ SEC EDGAR │ FRED │ internal uploads              │
└──────────────────────────────────────────────────────────────┘
```

**Key design rules:**
1. The math engine **never imports** Streamlit, FastAPI, or any UI/db code. It's a pure-Python library that takes DataFrames in, returns dataclasses out. This is the single most important architectural decision.
2. The API layer is **thin** — it validates, calls the engine, returns. No business logic.
3. The dashboard is **dumb** — it calls the API. When you replace Streamlit with React, you don't touch the math.
4. Every optimization run is **logged to MLflow** with inputs, params, outputs, version. Reproducibility = institutional credibility.

---

## 4. Day-by-Day MVP Plan (4 days)

> Assumption: one strong engineer + AI pair-programming. If you have a team, parallelize Days 2 and 3.

### Day 1 — Foundation: scaffold, data layer, math skeleton

**Goal:** A working repo that can pull data, compute returns/covariance, and run a basic Mean-Variance optimization end-to-end via Streamlit. **Show it works.**

- [ ] Repo scaffold (poetry, pre-commit, ruff, mypy, pytest, GitHub Actions, Docker)
- [ ] `pyproject.toml` with the full dep set
- [ ] `data/` layer: `yfinance` adapter → `polars` → parquet cache; FRED risk-free; SEC EDGAR fundamentals fetcher stub
- [ ] `math/` skeleton:
  - `returns.py`: simple, log, excess returns
  - `covariance.py`: sample, Ledoit-Wolf shrinkage, EWMA, exponential-weighted
  - `expected_returns.py`: historical mean, CAPM, Black-Litterman prior (implied)
  - `optimizer/base.py`: `BaseOptimizer` (sklearn-style `fit(X) → weights_`)
  - `optimizer/mvo.py`: classic mean-variance with `cvxpy`/skfolio backend
- [ ] `app.py` (Streamlit): 1 tab — "Tickers in → weights out" using MVO
- [ ] **Smoke test:** type `AAPL, MSFT, SPY`, get a working allocation + efficient frontier plot

**Definition of done:** `streamlit run app.py` works, produces a sensible allocation, all tests green.

### Day 2 — Multi-model optimization layer

**Goal:** Six optimization models available, all unit-tested with known-answer regressions.

- [ ] `BlackLitterman` — full BL with views (absolute + relative)
- [ ] `HRP` (Hierarchical Risk Parity) — via skfolio or DIY with `scipy.cluster.hierarchy`
- [ ] `RiskParity` — equal risk contribution (spin-off from BL)
- [ ] `CVaR` optimization — Rockafellar-Uryasev formulation
- [ ] `MaxSharpe` (already in MVO, but expose as a separate optimizer)
- [ ] `EqualWeight` & `InverseVol` baselines
- [ ] Constraint engine: long-only, box (per-asset min/max), sector, turnover, leverage cap, tracking error to benchmark
- [ ] Streamlit UI: optimizer selector + constraint panel + results table + efficient frontier / risk-contribution chart
- [ ] **MLflow integration** for every optimization run

**Definition of done:** Six optimizers, each with at least 3 unit tests, all visible in the dashboard with constraint controls.

### Day 3 — Risk engine + factor decomposition

**Goal:** Institutional-feel risk analytics. This is the differentiator.

- [ ] `risk/metrics.py`: annualized return, vol, Sharpe, Sortino, Calmar, max DD, ulcer index
- [ ] `risk/var_es.py`:
  - Parametric (variance-covariance, Cornish-Fisher)
  - Historical simulation
  - Monte Carlo (10k paths, configurable)
  - All at multiple confidence levels (95%, 99%) and horizons (1d, 5d, 21d)
- [ ] `risk/stress.py`: pre-built scenarios (2008 GFC, COVID Mar-2020, 2022 rates shock) + custom shock matrix
- [ ] `risk/contribution.py`: marginal/component contribution to risk (so PMs can see "what's driving my vol")
- [ ] `factors/`: Barra-lite — 10 styles (market, size, value, momentum, quality, vol, growth, leverage, liquidity, dividend yield) + 12 industries, daily cross-section regression on Russell-3000-equivalent
- [ ] `factors/exposures.py`: given a portfolio, show factor exposures + marginal contribution to factor risk
- [ ] Streamlit risk tab: VaR/ES over time, drawdown curve, factor exposure bar, stress test sandbox

**Definition of done:** Type a portfolio in, get a real risk report with all five methods + factor decomposition.

### Day 4 — Backtest harness + dashboard polish + deploy

**Goal:** A walk-throughable demo that a quant analyst would actually take seriously.

- [ ] `backtest/engine.py`: walk-forward with `cvxportfolio`-style transaction costs, rolling rebalance (weekly/monthly/quarterly)
- [ ] `backtest/metrics.py`: full attribution (CAGR, Sharpe, Sortino, IR, hit rate, turnover, capacity)
- [ ] `backtest/compare.py`: side-by-side backtests of all six optimizers
- [ ] `app.py` polish:
  - Sidebar: portfolio setup (tickers or CSV upload, weight input mode)
  - Tab 1: Optimization (all 6 models, constraints, frontier)
  - Tab 2: Risk Dashboard (VaR, ES, drawdown, rolling vol, factor exposures, stress test)
  - Tab 3: Backtest (walk-forward comparison, equity curve, attribution table)
  - Tab 4: Factor Analysis (style drift, sector exposure, factor contribution)
  - Tab 5: Report export (PDF via `streamlit-pdf-export` or HTML)
- [ ] README with screenshots, architecture diagram, quickstart, CLI examples
- [ ] Deploy to Streamlit Community Cloud (free, public)
- [ ] Record a 5-min walkthrough GIF

**Definition of done:** A non-technical PM can hit the public URL, type 5 tickers, and walk through a complete analysis in 10 minutes.

---

## 5. Project Structure

```
portfolio-optimizer-mvp/
├── pyproject.toml
├── README.md
├── docker-compose.yml
├── .github/workflows/ci.yml
├── data/
│   ├── raw/                    # parquet cache
│   ├── adapters/               # yfinance, edgar, fred
│   └── schemas/                # pandera schemas
├── math/                       # pure-Python engine
│   ├── returns.py
│   ├── covariance.py
│   ├── expected_returns.py
│   ├── optimizer/
│   │   ├── base.py
│   │   ├── mvo.py
│   │   ├── black_litterman.py
│   │   ├── hrp.py
│   │   ├── risk_parity.py
│   │   ├── cvar.py
│   │   └── constraints.py
│   ├── risk/
│   │   ├── metrics.py
│   │   ├── var_es.py
│   │   ├── stress.py
│   │   └── contribution.py
│   ├── factors/
│   │   ├── barra_lite.py
│   │   ├── exposures.py
│   │   └── data.py
│   └── backtest/
│       ├── engine.py
│       ├── metrics.py
│       └── compare.py
├── api/                        # FastAPI service
│   ├── main.py
│   ├── routes/
│   └── models/
├── app.py                      # Streamlit entry
├── pages/                      # Streamlit multi-page
│   ├── 1_optimization.py
│   ├── 2_risk_dashboard.py
│   ├── 3_backtest.py
│   ├── 4_factor_analysis.py
│   └── 5_reports.py
├── tests/                      # pytest + hypothesis
├── notebooks/                  # research notebooks
└── deploy/                     # Dockerfile, streamlit config
```

---

## 6. Post-MVP Refinement Roadmap (4–6 weeks)

**Phase 2 — Hardening (Weeks 2–3)**
- Replace Streamlit with React + Plotly.js (Tremor for primitives) for true institutional UX
- Add user accounts (Auth0), portfolio save/load, multi-portfolio comparison
- Wire to a real data vendor (Polygon/Tiingo) for intraday and survivorship-bias-free history
- Add fixed-income, FX, options, crypto asset class support
- Add constraint backtest (does the rebal respect turnover/leverage caps?)

**Phase 3 — ML Differentiation (Weeks 3–4)**
- ML return-forecasting pipeline (LightGBM, LSTM) feeding Black-Litterman views
- End-to-end "financially-guided" training (differentiable Sharpe + CVaR + RP loss, arXiv 2605.28853)
- Reinforcement learning allocator (attention + Dirichlet, arXiv 2510.06466) — gated behind an "experimental" tab
- AutoML for factor selection

**Phase 4 — Production (Weeks 4–6)**
- AWS deploy (ECS Fargate + RDS Postgres + S3 + CloudFront)
- Role-based access (analyst, PM, risk officer, admin)
- Audit log of every optimization decision
- OMS/broker integration (IBKR via `ib_insync`, Alpaca)
- Slack/email alerts on threshold breaches (VaR > X, drawdown > Y)
- SOC2-ready logging, encryption at rest, SSO

**Phase 5 — Monetization (after product-market fit)**
- Free tier: 5-ticker portfolios, daily updates, single user
- Pro: $49/mo — unlimited portfolios, intraday, factor model, API access
- Team: $299/mo — multi-user, SSO, audit log, deployment
- Enterprise: $2K+/mo — on-prem, custom factors, SLA, dedicated support
- API-as-product: $0.001/call for portfolio risk decomposition (RiskModels.app model)

---

## 7. Risks & Mitigations

| Risk | Mitigation |
|---|---|
| Math bugs in optimization → silent P&L loss | Property-based tests (`hypothesis`), known-answer regression tests, MLflow-traced runs |
| yfinance rate limits / data quality | Cache aggressively in parquet, have Polygon/Tiingo as drop-in replacement |
| Streamlit single-user limitation | Throttling + clear roadmap to React v2 |
| Ledoit-Wolf misapplied in non-stationary regimes | Use rolling window, expose EWMA as alternative |
| Black-Litterman views are subjective garbage | Default to "no views" → market-implied prior; require explicit user input |
| Look-ahead bias in factor model | Strict point-in-time data, walk-forward CV, time-shifted fundamentals |
| Scoping creep → 4-day MVP becomes 4-week MVP | Hard scope guardrail. Anything not in §4 goes in the "Phase 2" list. |

---

## 8. First Questions for You (so we can start Day 1 cleanly)

Before I scaffold, I want to lock in 3 decisions:

1. **Primary asset class for MVP:** US equities (default, easiest data), global equities, equities + crypto, or multi-asset (slower)?
2. **Primary user persona:** individual quant analyst (1 user, lots of power), small fund team (5–10 users, multi-portfolio), or enterprise desk (compliance, audit, multi-tenancy)?
3. **Deployment shape:** pure local (no deploy), Streamlit Cloud (free public demo), or full AWS from Day 1 (heavier)?

Once you say "go" with those three answered, I'll start Day 1. Repo layout, `pyproject.toml`, data layer, and the first working MVO end-to-end in one push.

---

*Document version 0.1 — research grounded as of Aug 2026, will be updated as we build.*
