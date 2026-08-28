# Specio-Quant v1.1 — Institutional-Grade Portfolio Platform

> **Open-source, ML-native, FRTB-grade portfolio construction + risk analytics.**
> Built for quant analysts, investment firms, and serious individual investors.
> India-first (NSE/BSE/crypto) but multi-asset by design.
> **100% real data. No synthetic or hypothetical data anywhere in the system.**

![MVP v1.1](https://img.shields.io/badge/version-1.1-blue) ![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue) ![License MIT](https://img.shields.io/badge/license-MIT-green) ![Streamlit Cloud](https://img.shields.io/badge/deploy-Streamlit_Cloud-FF4B4B)

**Author:** [Specio](https://github.com/Specio-BY-Hemant-Singh)

---

## What it does — 14 tabs

| # | Tab | What | Standards/Research |
|---|---|---|---|
| 1 | 📈 **Optimize** | 6+ portfolio optimizers (MVO, Black-Litterman, HRP, RP, CVaR) | Markowitz 1952, Black & Litterman 1992, López de Prado 2016, Rockafellar-Uryasev 2002 |
| 2 | ⚠️ **Risk** | VaR/ES, drawdown, stress (5+ VaR methods) | Historical, Parametric, Cornish-Fisher, Monte Carlo, EVT |
| 3 | 📊 **Attribution** | Brinson BHB + BF + Karnosky-Singer + 5 multi-period linkers | Brinson 1986, pybrinson |
| 4 | 💱 **TCA** | Almgren-Chriss 2005 optimal execution | Almgren & Chriss 2005, FrontierView |
| 5 | 🛡️ **Compliance** | Pre-trade what-if + hard/soft breach + audit log | Institutional risk-radar patterns, XQRiskCore, UCITS 5/10/40 |
| 6 | 🧪 **Scenarios** | t-copula + EVT extreme scenarios (real-data derived) | DiVA 2018, Cont 2022 |
| 7 | 🤖 **ML Forecast** | LightGBM + linear ensemble → Black-Litterman views | Sci Rep 2025, CFA 2025 |
| 8 | 🔬 **Factor XAI** | SHAP-based factor attribution (Man Group 2021) | Man Group 2021 |
| 9 | 💼 **Multi-Portfolio** | House views, sleeves, aggregation | Internal quant patterns |
| 10 | 🔄 **Backtest** | Walk-forward comparison | v0.1 |
| 11 | 🏛️ **FRTB** | **Basel III/IV market risk** (ES 97.5%, IMA + SMA, traffic light) | BCBS 352 |
| 12 | 📐 **Technical** | MACD, RSI, Bollinger, ATR, Stochastic, signals | daily_stock_analysis strategies |
| 13 | 🧠 **LLM Insights** | AI analyst with real data (OpenAI / Anthropic / Gemini / OpenRouter) | TradingAgents pattern, Xiao et al. 2025 |
| 14 | 📄 **Reports** | JSON snapshot, CSV export | v0.1 |

---

## Why this matters

| | Institutional platforms | Specio v1.1 |
|---|---|---|
| Engineers | Hundreds to thousands | Open source |
| Risk factors | Thousands | 50–200 (Barra-lite) |
| Market risk standard | FRTB IMA + SMA | ✅ FRTB IMA + SMA (BCBS 352) |
| Asset classes | All + private | Equities, crypto, FX (more in v2) |
| ML | Internal, opaque | **Open, SHAP-explained** |
| Compliance | Risk Radar | **Same pattern, open math** |
| Attribution | Vendor-locked | **Brinson + SHAP, auditable** |
| TX cost | Internal | **Almgren-Chriss 2005 with calibration** |
| Scenarios | Internal | **Copula + EVT** |
| Technical analysis | Internal | **12 indicators + signals** |
| LLM analyst | Internal | **4 providers (auto-detect)** |
| Cost | $$$$ | **Free** |
| **Transparency** | **Opaque** | **Full audit trail, open math** |
| **Data** | Proprietary | **100% real (yfinance, FRED, Alpha Vantage, Finnhub)** |

**The wedge:** Institutional platforms are closed. Quants and risk officers can't see the math. We make the math auditable, the ML explainable, the workflow programmable — and we use only real market data.

---

## Quick start

```bash
git clone <this-repo>
cd portfolio-optimizer-mvp
pip install -r requirements.txt
streamlit run streamlit_app.py
```

Then open http://localhost:8501.

**Deploy to Streamlit Cloud (free):** see `DEPLOY.md`.

---

## Real data sources

| Source | Used for | Free? | Setup |
|---|---|---|---|
| **yfinance** | Prices, FX, crypto, indices (NSE/BSE/US) | Yes | None |
| **FRED** (api.stlouisfed.org) | US macro (US 10Y as proxy) | Yes | `FRED_API_KEY` |
| **Alpha Vantage** | Fundamentals, fallback prices | Yes (25/day) | `ALPHA_VANTAGE_API_KEY` |
| **Finnhub** | Quotes, fundamentals | Yes (60/min) | `FINNHUB_API_KEY` |
| **RBI** (best-effort scrape) | India 10Y G-Sec | Yes | None (fragile) |

**No synthetic or hypothetical data** — if a source fails, the system raises a clear error. The only fallback is the documented `INDIA_RISK_FREE_FALLBACK` constant (6.75% as of mid-2026), which is clearly labeled in the UI.

---

## Research grounding

Every module grounded in published work:

| Module | Reference |
|---|---|
| Brinson attribution | BHB (1986), BF (1985), Karnosky-Singer (1994), Cariño (1999), GRAP (1997), Frongello (2002), Menchero (2000, 2004) |
| Almgren-Chriss | Almgren & Chriss (2005), FrontierView (Cooke 2024) |
| Black-Litterman | Black & Litterman (1992) |
| HRP | López de Prado (2016) |
| Risk Parity | Maillard, Roncalli, Teïletche (2010) |
| CVaR | Rockafellar & Uryasev (2002) |
| FRTB IMA | BCBS 352 (Jan 2019, rev. 2023), EBA RTS, AnalystPrep |
| FRTB SMA | BCBS 352 §6 |
| t-copula stress | DiVA 2018 (99.9% confidence, Mahalanobis) |
| EVT-GAN | Boulaguiem et al. 2022, Cont et al. 2022 |
| Portfolio Transformer | Kisiel & Gorse 2022 — *planned v2.0* |
| Signature-Informed Transformer | arXiv 2510.03129 (Oct 2025) — *planned v2.0* |
| LSTM + regime switching | Sci Rep 2025 (PMC12658033) — *planned v2.0* |
| SHAP attribution | Man Group 2021 |
| Pre-trade compliance | Institutional risk-radar patterns, XQRiskCore-open |
| Explainable AI in finance | CFA Institute 2025 |
| Multi-agent LLM | TradingAgents (Xiao, Sun, Luo, Wang 2025) |
| Multi-market daily analysis | daily_stock_analysis (ZhuLinsen) |

See `V1_VISION.md` for the full vision and design rationale.

---

## Project structure

```
portfolio-optimizer-mvp/
├── streamlit_app.py             # main app, 14 tabs, ~1100 lines
├── requirements.txt
├── README.md
├── DEPLOY.md
├── V1_VISION.md
├── 00_WORKFLOW_AND_MVP_PLAN.md
├── data/                        # REAL data only
│   ├── adapters.py              # yfinance, FRED, Alpha Vantage, Finnhub
│   └── cache.py
├── math_engine/                 # PURE PYTHON
│   ├── returns.py, covariance.py, expected_returns.py
│   ├── optimizers.py            # 6 classical
│   ├── risks.py                 # VaR/ES/stress
│   ├── factors.py               # Barra-lite
│   ├── backtest.py
│   ├── attribution.py           # Brinson + multi-period
│   ├── execution.py             # Almgren-Chriss 2005
│   ├── compliance.py            # pre-trade what-if
│   ├── portfolio.py             # multi-portfolio
│   ├── shap_attribution.py      # SHAP-based
│   ├── ml_forecaster.py         # LightGBM + linear
│   ├── scenarios.py             # t-copula + EVT
│   ├── currency.py              # FX hedging
│   ├── frtb.py                  # Basel III/IV (IMA + SMA)
│   ├── technical.py             # MACD, RSI, Bollinger, signals
│   └── llm_analyst.py           # AI analyst (optional)
└── tests/
```

---

## Ticker format

| Format | Example | What |
|---|---|---|
| `.NS` | `RELIANCE.NS` | NSE equity |
| `.BO` | `RELIANCE.BO` | BSE equity |
| `^NSE...` | `^NSEI`, `^NSEBANK`, `^CNXIT` | NSE indices |
| `-USD` | `BTC-USD`, `ETH-USD` | Crypto (USD) |
| `=X` | `USDINR=X` | FX |

---

## Roadmap

### v1.0 (DONE) — Institutional-grade core
✅ Brinson attribution · Almgren-Chriss · Compliance · Multi-portfolio · SHAP · ML · Copula · FX

### v1.1 (NOW) — FRTB + Technical + LLM
✅ FRTB IMA + SMA · MACD/RSI/Bollinger · LLM analyst (multi-provider)

### v1.2 (next 2-3 weeks)
- PDF report generation (reportlab)
- Audit log UI viewer
- Portfolio snapshot JSON schema
- Persistent portfolios (SQLite)

### v2.0 (Q4 2026) — Frontier ML
- Portfolio Transformer (Kisiel & Gorse 2022)
- Signature-Informed Transformer (arXiv 2510.03129)
- Tail-GAN scenarios (Cont 2022)
- Reinforcement learning allocator

### v3.0 (Q1 2027) — Enterprise
- FastAPI service layer
- Multi-tenancy, SSO
- OMS/EMS integration (IBKR, Zerodha Kite)
- Real-time WebSocket data
- PostgreSQL persistence

---

## License

MIT. Use it, modify it, sell it. Just don't blame us when your Sharpe goes negative.

---

## Author

[Specio](https://github.com/Specio-BY-Hemant-Singh)

---

## Acknowledgments

- **Open-source quant community:** PyPortfolioOpt, skfolio, Riskfolio-Lib, QuantLib, cvxportfolio
- **Open Barra alternatives:** riskprism, hornli-hsr, openfactor
- **Finbourne LUSID, OpenGamma, SigTech** — proving the open-source alternative works
- **BCBS, EBA, AnalystPrep** — FRTB standards
- **CFA Institute, Man Group** — XAI / SHAP standards
- **TradingAgents** (TauricResearch, Xiao et al. 2025) — multi-agent LLM pattern
- **daily_stock_analysis** (ZhuLinsen) — multi-market, technical strategies
