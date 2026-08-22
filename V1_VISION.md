# Atlas Quant v1.0 — Aladdin-Competitive Vision

> **Goal:** Build the open-source, ML-native alternative to BlackRock Aladdin.
> Not literally competing with 5,500 engineers and a $1B+ budget — but delivering
> 80% of the analytical capabilities with 100% transparency, modern ML at the core,
> and the agility of a small team.

---

## 0. The honest framing

| | Aladdin | Atlas Quant v1.0 |
|---|---|---|
| Engineers | 5,500 | Open source (1–10) |
| Risk factors | 5,000+ | 50–200 (Barra-lite, full factor model) |
| AUM analyzed | $20T+ | Yours |
| Asset classes | All (incl. private markets via Preqin) | Equities, crypto, FX, fixed income (phase 2) |
| ML/DL | Internal, black-box | Open, explainable, SHAP/LIME native |
| Real-time | Yes (FIX gateway) | Daily–minute (extendable) |
| Compliance | Risk Radar (institutional) | Full pre-trade what-if + audit log |
| Attribution | Black-box, vendor-locked | Brinson BHB+BF+Karnosky-Singer, SHAP-augmented |
| TX cost | Internal | Almgren-Chriss 2005 with calibration |
| Scenarios | Internal | Copula + evtGAN (Tail-GAN 2022) |
| Cost | Custom ($$$$) | Free + self-host |
| **Transparency** | **Opaque** | **Full audit trail, open math** |

**The wedge:** Aladdin's biggest weakness is its opacity. Quants and risk officers
can't see the math. We make the math auditable, the ML explainable, and the
workflow programmable.

---

## 1. What "Aladdin-competitive" means in v1.0

Aladdin's 6 functional pillars (per their own docs):
1. **Unified data framework** — positions, analytics, reporting in one place
2. **Multi-asset risk models** — factor-based, thousands of factors
3. **Asset allocation / portfolio construction** — MVO, BL, scenarios
4. **Stress testing + what-if** — historical + forward-looking
5. **Performance attribution** — Brinson, factor, multi-period
6. **Compliance & oversight** — Risk Radar for limit monitoring

Our v1.0 must cover all 6 — and add the ML-native layer that Aladdin
historically lacked (and is now racing to add).

---

## 2. v1.0 Capabilities (mapped to research)

### 2.1 Portfolio Construction — 6+ optimizers
- Mean-Variance (MVO) — Markowitz 1952 ✅ (already in MVP)
- Black-Litterman — Black & Litterman 1992 ✅ (already in MVP)
- HRP — Lopez de Prado 2016 ✅ (already in MVP)
- Risk Parity / ERC — Maillard 2010 ✅ (already in MVP)
- CVaR — Rockafellar-Uryasev 2002 ✅ (already in MVP)
- **NEW: Portfolio Transformer** — Kisiel & Gorse 2022 (direct Sharpe optimization via attention)
- **NEW: Resource Allocation Transformer (RAT)** — Malwandla 2025 (self-supervised allocation, handles variable sizes)
- **NEW: Signature-Informed Transformer (SIT)** — arXiv 2510.03129, Oct 2025 (path signatures + cross-asset attention + CVaR training)

### 2.2 Risk Engine — 5+ VaR methods, full attribution
- Historical, Parametric, Cornish-Fisher, Monte Carlo ✅
- **NEW: Expected Shortfall via EVT (Generalized Pareto tail)**
- **NEW: Stress VaR (sVaR) — historical + hypothetical**
- Marginal/Component/Percentage risk contribution ✅
- **NEW: SHAP-based factor attribution (Man Group 2021 framework)**

### 2.3 Transaction Cost Analysis
- **NEW: Almgren-Chriss 2005 model** with proper 0.6 power law for temp impact
  and linear perm impact (per FrontierView by Gareth Cooke)
- Calibration via heteroskedastic WLS (synthetic fills, recover η/γ)
- Optimal execution trajectory
- Cost vs risk frontier visualization

### 2.4 Performance Attribution — institutional grade
- **NEW: Brinson-Hood-Beebower (BHB, 1986)** — 3-effect
- **NEW: Brinson-Fachler (BF, 1985)** — 3-effect with benchmark-total allocation
- **NEW: Karnosky-Singer (1994)** — 4-effect currency attribution
- **NEW: Multi-period linking** — Cariño, GRAP, Frongello, Menchero, Bacon-geometric
- **NEW: Hierarchical roll-up** (Bacon 2008, any depth)
- **NEW: SHAP-based ML attribution** (per Man Group 2021)

### 2.5 Compliance & Limits Engine — Risk Radar analog
- **NEW: Pre-trade what-if** — simulate post-trade portfolio, check limits
- **NEW: Hard vs soft breach** — hard blocks, soft requires override
- **NEW: Rule categories:**
  - Asset allocation (max equity, min bonds, max alternatives)
  - Sector exposure (max any GICS sector)
  - Issuer concentration (UCITS 5/10/40)
  - Instrument eligibility (min market cap, rating floors)
  - Liquidity (max % in illiquid)
  - Currency exposure (max unhedged FX)
  - Counterparty limits
- **NEW: Audit log** — every check, every override, every decision

### 2.6 Multi-Portfolio Management — house views & sleeves
- **NEW: Parent/child portfolios** — model portfolio + sub-portfolios
- **NEW: House views** — analyst views feed Black-Litterman centrally
- **NEW: Sleeve aggregation** — combine sleeves, check aggregated limits
- **NEW: Cross-portfolio consistency checks** — total exposure, total FX

### 2.7 ML Return Forecasting — explainable
- **NEW: LightGBM forecaster** with SHAP feature importance
- **NEW: LSTM forecaster** with attention (per Sci Rep 2025)
- **NEW: Ensemble** (blend of GBM + LSTM + historical mean)
- **NEW: SHAP explanations** for every prediction (regulatory requirement)
- Outputs feed Black-Litterman views (closes the loop)

### 2.8 Scenario Generation — copula + EVT + GAN
- **NEW: Historical scenarios** (5+ prebuilt + custom) ✅
- **NEW: t-copula scenario generation** with Mahalanobis distance
  (per DiVA 2018 thesis) — extreme but plausible
- **NEW: EVT tail scenarios** (GPD fit on tail, Generalized Pareto)
- **NEW: Tail-GAN** (Cont 2022) for synthetic extreme scenarios
  (optional, larger memory)

### 2.9 Multi-Currency & FX Hedging
- **NEW: Native FX handling** — positions in any currency, base in INR/USD
- **NEW: FX hedging optimization** — minimize unhedged exposure subject to hedge cost
- **NEW: Carry trade considerations**
- **NEW: Real-time FX rate from yfinance**

### 2.10 Reporting & Audit
- **NEW: PDF report generation** (reportlab) with charts
- **NEW: Daily snapshot** — full portfolio state JSON
- **NEW: Audit trail** — every decision, every override
- **NEW: Reproducible runs** — inputs + code version + outputs

### 2.11 UI / UX — institutional polish
- Dark theme, professional layout ✅
- **NEW: Tab structure:** Optimize | Risk | Attribution | Compliance | Scenarios | ML | Multi-Portfolio | Reports
- **NEW: Portfolio selector** (when multiple portfolios defined)
- **NEW: Audit log viewer**
- **NEW: Export all** (JSON snapshot, CSV, PDF)

---

## 3. Architecture additions for v1.0

```
math_engine/                       # PURE PYTHON, NO UI
├── attribution/                   # NEW
│   ├── brinson.py                # BHB, BF, multi-period linking
│   ├── shap_attribution.py       # SHAP-based factor attribution
│   └── factor_decomp.py          # style/factor contribution
├── execution/                     # NEW
│   ├── almgren_chriss.py         # AC 2005 with calibration
│   └── impact_models.py          # power-law impact, square-root rule
├── compliance/                    # NEW
│   ├── engine.py                 # pre-trade what-if, hard/soft
│   ├── rules.py                  # rule types (concentration, sector, etc.)
│   └── audit.py                  # audit log
├── portfolio/                     # NEW
│   ├── multi_portfolio.py        # parent/child, aggregation
│   ├── house_views.py            # central views feed BL
│   └── sleeves.py                # sleeve definitions
├── ml/                            # NEW
│   ├── forecaster.py             # LightGBM + LSTM ensemble
│   ├── shap_explain.py           # SHAP integration
│   └── transformer.py            # Portfolio Transformer (Kisiel-Gorse)
├── scenarios/                     # NEW
│   ├── copula.py                 # t-copula scenarios
│   ├── evt.py                    # EVT tail (GPD)
│   └── tail_gan.py               # optional: Tail-GAN
├── currency/                      # NEW
│   ├── fx.py                     # FX rates, hedging
│   └── hedging.py                # hedge ratio optimization
└── reports/                       # NEW
    ├── pdf.py                    # reportlab PDF generation
    └── snapshot.py               # JSON snapshot
```

Plus a richer `streamlit_app.py` with all the new tabs, and a
`portfolio_state.json` schema for multi-portfolio.

---

## 4. Research grounding (per the user's "current articles, papers, projects")

| Capability | Source |
|---|---|
| Almgren-Chriss 2005 | Almgren & Chriss (2005), [FrontierView](https://garethcooke.com/projects/frontierview), [PyPI](https://pypi.org/project/almgren-chriss/) |
| Brinson BHB | Brinson, Hood, Beebower (1986), [pybrinson](https://gghez.github.io/pybrinson/) |
| Brinson-Fachler | Brinson & Fachler (1985) |
| Karnosky-Singer | Karnosky & Singer (1994) |
| Cariño linking | Cariño (1999) |
| HRP | Lopez de Prado (2016), [paper](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2708678) |
| Risk Parity | Maillard, Roncalli, Teïletche (2010) |
| Portfolio Transformer | Kisiel & Gorse (2022), [paper](https://dl.acm.org/doi/10.1007/978-3-031-23492-7_6) |
| Signature-Informed Transformer | arXiv 2510.03129 (Oct 2025) |
| Resource Allocation Transformer | Malwandla (2025), [PDF](https://www.actuarialsociety.org.za/wp-content/uploads/2025/11/2025-ASSA-MalwandlaCo-Learning-FIN.pdf) |
| LSTM + regime switching | Sci Rep 2025, [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC12658033/) |
| SHAP attribution | Man Group 2021, [paper](https://www.man.com/insights/shining-light-machine-learning) |
| Copula stress testing | DiVA 2018, [thesis](https://www.diva-portal.org/smash/get/diva2:1326352/FULLTEXT01.pdf) |
| Tail-GAN | Cont et al. 2022, [arXiv 2506.06380](https://arxiv.org/html/2506.06380v1) |
| EVT-GAN | Boulaguiem et al. 2022 |
| Pre-trade compliance | Aladdin Risk Radar docs, [XQRiskCore](https://github.com/XiaoyuQian829/XQRiskCore-open) |
| Explainable AI in Finance | CFA Institute 2025, [report](https://rpc.cfainstitute.org/research/reports/2025/explainable-ai-in-finance) |
| Aladdin capabilities | [BlackRock Aladdin](https://www.blackrock.com/aladdin), [Wikipedia](https://en.wikipedia.org/wiki/Aladdin_(BlackRock)) |
| State Street Alpha (competitor) | State Street + Charles River 2018 ($2.6B) |
| SimCorp + Axioma (competitor) | Deutsche Börse 2023 ($4.3B) |
| Finbourne LUSID (open alternative) | [finbourne.com](https://www.finbourne.com) |

---

## 5. Phasing

### v0.1 (DONE) — MVP
- 6 classical optimizers, basic risk, single backtest, Streamlit ✅
- ~3,000 lines, single-day deploy

### v1.0 (NOW) — Aladdin-competitive
- Brinson attribution (BHB + BF + KS + multi-period)
- Almgren-Chriss 2005 transaction cost
- Compliance engine (pre-trade what-if, hard/soft, audit)
- Multi-portfolio (house views, sleeves, aggregation)
- SHAP-based factor attribution
- ML return forecaster (LightGBM + LSTM + SHAP)
- Copula-based extreme scenarios
- Multi-currency + FX hedging
- ~8,000–10,000 lines, 1–2 week implementation

### v1.1 — Production polish
- PDF reporting
- Audit log UI
- Portfolio snapshot JSON
- Reproducible runs

### v2.0 — Frontier ML
- Portfolio Transformer (Kisiel-Gorse 2022)
- Signature-Informed Transformer (arXiv 2510.03129)
- Tail-GAN scenarios
- Reinforcement learning allocator

### v3.0 — Enterprise
- Multi-tenancy
- SSO (Auth0)
- API-first (FastAPI)
- OMS/EMS integration (IBKR, Zerodha Kite)
- Real-time WebSocket data

---

## 6. Success metrics for v1.0

A v1.0 demo that a quant analyst would take seriously must:

1. **In one URL**, show:
   - Optimize 8+ models (6 classical + 2 ML) with constraints
   - Show attribution in 3 ways (Brinson, factor, SHAP)
   - Run a what-if trade through the compliance engine
   - Display TCA from Almgren-Chriss for a rebalance
   - Generate 5 extreme scenarios via copula + EVT
   - Show multi-portfolio aggregation

2. **In the backtest**, prove:
   - All 6 classical + 2 ML models side-by-side
   - Transaction costs from Almgren-Chriss
   - Walk-forward with proper rebalancing
   - Performance metrics institutional-grade

3. **In the audit log**, show:
   - Every optimization decision
   - Every compliance check
   - Every override
   - Every model version used

If we hit all three, we have something that genuinely competes with the
analytical core of Aladdin — at 1% the cost and 100% the transparency.
