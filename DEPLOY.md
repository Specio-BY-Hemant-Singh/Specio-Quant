# Deploy to Streamlit Cloud — 5 minute cheatsheet

## Step 1: Push to GitHub

```bash
cd portfolio-optimizer-mvp
git init
git add .
git commit -m "Atlas Quant v0.1 — MVP"
# Create a new public repo on GitHub, then:
git remote add origin https://github.com/<your-username>/atlas-quant.git
git branch -M main
git push -u origin main
```

> The repo **must be public** for the Streamlit Cloud free tier.

## Step 2: Deploy on Streamlit Cloud

1. Go to **https://share.streamlit.io** and sign in with GitHub
2. Click **"New app"**
3. Fill in:
   - **Repository:** `<your-username>/atlas-quant`
   - **Branch:** `main`
   - **Main file path:** `streamlit_app.py`
   - **App URL:** pick any (e.g. `atlas-quant-mvp.streamlit.app`)
4. Click **Deploy**
5. Wait ~3-5 min for it to install dependencies from `requirements.txt`
6. You'll get a public URL like `https://atlas-quant-mvp.streamlit.app`

## Step 3 (optional): Set secrets for production data

If you later add paid data APIs (Polygon, Alpha Vantage, etc.), go to the app's **Settings → Secrets** and add:

```toml
POLYGON_API_KEY = "..."
ALPHA_VANTAGE_KEY = "..."
```

Then read in Python via `st.secrets["POLYGON_API_KEY"]`.

## Streamlit Cloud limits (free tier)

- **RAM:** 1 GB — keep universe < ~50 tickers
- **CPU:** shared
- **Apps:** public only
- **Sleeps:** app sleeps after inactivity; first request is slow (~30s)
- **Bandwidth:** generous for the demo

## Local test before deploy

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

Then open http://localhost:8501.

## Ticker format cheatsheet (paste into the sidebar)

```
RELIANCE.NS, TCS.NS, HDFCBANK.NS, INFY.NS, ICICIBANK.NS, BHARTIARTL.NS, ITC.NS, LT.NS
```

Or for indices + crypto mix:
```
^NSEI, ^NSEBANK, ^CNXIT, ^CNXFMCG, BTC-USD, ETH-USD
```

## Troubleshooting

| Symptom | Fix |
|---|---|
| "No module named 'cvxpy'" | Streamlit Cloud didn't finish installing. Check **Manage app → Logs**. Try a re-deploy. |
| "No data returned" | yfinance rate limit. Wait 60s, refresh. Or check tickers — use `.NS` suffix. |
| App slow on first load | Normal — Streamlit Cloud cold start. Subsequent loads are fast. |
| "Address already in use" | `streamlit run streamlit_app.py --server.port 8502` |
| Ticker not found | Use uppercase + correct suffix. `RELIANCE.NS` (NSE) or `RELIANCE.BO` (BSE). |

## What's next (v0.2+)

Once the MVP is live and you have feedback:

- v0.2: Full Barra-lite for Nifty 500, ML return forecasting
- v0.3: Replace Streamlit with React + FastAPI for production UX
- v0.4: Multi-user, persistent portfolios, broker integration
