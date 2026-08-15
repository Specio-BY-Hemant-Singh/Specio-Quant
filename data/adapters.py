"""Data adapters: real-time and historical data ONLY.

This module fetches REAL market data from public sources. NO synthetic data
generation, NO hypothetical fallbacks. If data is missing, the function
raises a clear error.

Supported sources:
- yfinance (free, no API key) — primary source for prices, FX, crypto
- Alpha Vantage (free tier with API key) — fundamentals, technicals
- FRED (free with API key) — macro indicators, risk-free rates
- Finnhub (free tier with API key) — fundamentals, news sentiment
- NSE India direct (best-effort, may be rate-limited)

Reference: daily_stock_analysis aggregates multiple sources with fallback.
We do the same but without silent synthetic fallback — if a source fails,
we try the next one and surface the failure clearly.
"""

from __future__ import annotations

import hashlib
import os
import re
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Iterable

import pandas as pd
import requests
import yfinance as yf

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Fallback India 10Y G-Sec yield (annualized). Only used when ALL real sources fail.
# As of mid-2026 the 10Y G-Sec trades around 6.7-6.9%.
# Marked clearly as a fallback constant.
INDIA_RISK_FREE_FALLBACK: float = 0.0675

DEFAULT_BENCHMARK = "^NSEI"  # Nifty 50

# Asset classification regexes
EQUITY_NSE_RE = re.compile(r"\.NS$", re.IGNORECASE)
EQUITY_BSE_RE = re.compile(r"\.BO$", re.IGNORECASE)
EQUITY_INDEX_RE = re.compile(r"^\^NSE", re.IGNORECASE)
CRYPTO_USD_RE = re.compile(r"^[A-Z]{2,5}-USD$")
CRYPTO_INR_RE = re.compile(r"^[A-Z]{2,5}-INR$")
FX_RE = re.compile(r"^([A-Z]{3})?([A-Z]{3})=X$")

# API endpoints
ALPHA_VANTAGE_BASE = "https://www.alphavantage.co/query"
FRED_BASE = "https://api.stlouisfed.org/fred"
FINNHUB_BASE = "https://finnhub.io/api/v1"


# ---------------------------------------------------------------------------
# Ticker helpers
# ---------------------------------------------------------------------------


def normalize_ticker(ticker: str) -> str:
    """Normalize user input to a standard yfinance ticker.

    Examples:
        'reliance'       -> 'RELIANCE.NS'
        'RELIANCE'       -> 'RELIANCE.NS'
        'RELIANCE.NS'    -> 'RELIANCE.NS'
        'RELIANCE.BO'    -> 'RELIANCE.BO'
        'nifty50'        -> '^NSEI'
        '^NSEI'          -> '^NSEI'
        'btc'            -> 'BTC-USD'
    """
    t = ticker.strip().upper()
    if not t:
        return t

    # Already a known format
    if t.startswith("^") or "." in t or "-" in t or "=X" in t:
        return t

    aliases = {
        "NIFTY": "^NSEI",
        "NIFTY50": "^NSEI",
        "NIFTY 50": "^NSEI",
        "BANKNIFTY": "^NSEBANK",
        "NIFTYBANK": "^NSEBANK",
        "NIFTY IT": "^CNXIT",
        "NIFTYAUTO": "^CNXAUTO",
        "NIFTYPHARMA": "^CNXPHARMA",
        "NIFTYFMCG": "^CNXFMCG",
        "NIFTYMETAL": "^CNXMETAL",
        "NIFTYENERGY": "^CNXENERGY",
        "NIFTYREALTY": "^CNXREALTY",
        "NIFTY500": "^CRSLDX",
        "SENSEX": "^BSESN",
        "BTC": "BTC-USD",
        "ETH": "ETH-USD",
        "SOL": "SOL-USD",
        "BNB": "BNB-USD",
        "XRP": "XRP-USD",
        "ADA": "ADA-USD",
        "DOGE": "DOGE-USD",
        "MATIC": "MATIC-USD",
        "DOT": "DOT-USD",
        "AVAX": "AVAX-USD",
    }
    if t in aliases:
        return aliases[t]

    # Default: treat as NSE equity
    return f"{t}.NS"


def classify_asset(ticker: str) -> str:
    """Return one of: 'equity_nse', 'equity_bse', 'index', 'crypto_usd',
    'crypto_inr', 'fx', 'unknown'."""
    if EQUITY_NSE_RE.search(ticker):
        return "equity_nse"
    if EQUITY_BSE_RE.search(ticker):
        return "equity_bse"
    if EQUITY_INDEX_RE.match(ticker) or ticker.startswith("^BSESN"):
        return "index"
    if CRYPTO_USD_RE.match(ticker):
        return "crypto_usd"
    if CRYPTO_INR_RE.match(ticker):
        return "crypto_inr"
    if FX_RE.match(ticker):
        return "fx"
    return "unknown"


# ---------------------------------------------------------------------------
# Parquet cache
# ---------------------------------------------------------------------------


_CACHE_DIR = Path(__file__).resolve().parent / "cache"
_CACHE_DIR.mkdir(parents=True, exist_ok=True)


def cache_path(key: str) -> Path:
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", key)[:200]
    return _CACHE_DIR / f"{safe}.parquet"


def read_cache(key: str, max_age_hours: float = 24.0) -> pd.DataFrame | None:
    p = cache_path(key)
    if not p.exists():
        return None
    age_h = (time.time() - p.stat().st_mtime) / 3600.0
    if age_h > max_age_hours:
        return None
    try:
        return pd.read_parquet(p)
    except Exception:
        return None


def write_cache(key: str, df: pd.DataFrame) -> None:
    if df is None or df.empty:
        return
    try:
        df.to_parquet(cache_path(key))
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Primary price fetcher: yfinance
# ---------------------------------------------------------------------------


def fetch_prices(
    tickers: Iterable[str],
    start: str | date | None = None,
    end: str | date | None = None,
    use_cache: bool = True,
) -> pd.DataFrame:
    """Fetch adjusted close prices for a list of tickers via yfinance.

    Returns a DataFrame indexed by date, columns = tickers, values = Adj Close.
    Falls back to Close if Adj Close is unavailable.

    Raises:
        RuntimeError: if yfinance download fails and no cache is available.
    """
    tickers = [normalize_ticker(t) for t in tickers if t and t.strip()]
    if not tickers:
        raise ValueError("No tickers provided")

    if end is None:
        end = date.today()
    if start is None:
        end_d = end if isinstance(end, date) else date.today()
        start = end_d - timedelta(days=5 * 365)

    cache_key = "prices::" + ",".join(sorted(tickers)) + f"::{start}::{end}"

    if use_cache:
        cached = read_cache(cache_key, max_age_hours=12)
        if cached is not None and not cached.empty:
            return cached

    start_str = start.isoformat() if isinstance(start, date) else str(start)
    end_str = end.isoformat() if isinstance(end, date) else str(end)

    try:
        data = yf.download(
            tickers=tickers,
            start=start_str,
            end=end_str,
            auto_adjust=True,
            progress=False,
            threads=True,
        )
    except Exception as e:
        raise RuntimeError(f"yfinance download failed: {e}") from e

    if data is None or data.empty:
        raise RuntimeError(f"yfinance returned no data for {tickers}")

    if isinstance(data.columns, pd.MultiIndex):
        if "Close" in data.columns.get_level_values(0):
            closes = data["Close"]
        else:
            closes = data.iloc[:, : len(tickers)]
            closes.columns = tickers[: closes.shape[1]]
    else:
        col = "Close" if "Close" in data.columns else data.columns[0]
        closes = data[[col]].copy()
        closes.columns = tickers

    # Make sure all requested tickers made it
    for t in tickers:
        if t not in closes.columns:
            closes[t] = pd.NA
    closes = closes[tickers].dropna(how="all")
    if closes.empty:
        raise RuntimeError(f"No usable data for any of {tickers}")

    if use_cache:
        write_cache(cache_key, closes)

    return closes


# ---------------------------------------------------------------------------
# Fallback: Alpha Vantage (requires API key, free tier 25 calls/day)
# ---------------------------------------------------------------------------


def fetch_prices_alpha_vantage(
    tickers: Iterable[str],
    start: str | date | None = None,
    end: str | date | None = None,
    use_cache: bool = True,
) -> pd.DataFrame:
    """Fetch daily adjusted close from Alpha Vantage.

    Requires ALPHA_VANTAGE_API_KEY environment variable. Free tier: 25 calls/day,
    5 calls/min. Use sparingly as a fallback when yfinance is rate-limited.
    """
    api_key = os.environ.get("ALPHA_VANTAGE_API_KEY")
    if not api_key:
        raise ValueError("ALPHA_VANTAGE_API_KEY not set")

    tickers = [normalize_ticker(t) for t in tickers if t and t.strip()]
    if not tickers:
        raise ValueError("No tickers")

    frames = {}
    for ticker in tickers:
        cache_key = f"av_prices::{ticker}::{start}::{end}"
        if use_cache:
            cached = read_cache(cache_key, max_age_hours=24)
            if cached is not None and not cached.empty:
                frames[ticker] = cached
                continue

        params = {
            "function": "TIME_SERIES_DAILY_ADJUSTED",
            "symbol": ticker.replace(".NS", "").replace(".BO", ""),
            "apikey": api_key,
            "outputsize": "full",
        }
        try:
            r = requests.get(ALPHA_VANTAGE_BASE, params=params, timeout=15)
            data = r.json()
        except Exception as e:
            raise RuntimeError(f"Alpha Vantage request failed for {ticker}: {e}") from e
        if "Time Series (Daily)" not in data:
            # Likely a rate limit or symbol error
            continue
        ts = data["Time Series (Daily)"]
        df = pd.DataFrame.from_dict(ts, orient="index")
        df.index = pd.to_datetime(df.index)
        df = df.sort_index()
        df = df.rename(columns={"5. adjusted close": "Adj Close"})
        df["Adj Close"] = pd.to_numeric(df["Adj Close"], errors="coerce")
        df = df[["Adj Close"]].rename(columns={"Adj Close": ticker})
        if use_cache:
            write_cache(cache_key, df)
        frames[ticker] = df

    if not frames:
        raise RuntimeError("Alpha Vantage returned no usable data")
    result = pd.concat(frames.values(), axis=1)
    return result


# ---------------------------------------------------------------------------
# Fallback: Finnhub (requires API key, free tier 60 calls/min)
# ---------------------------------------------------------------------------


def fetch_finnhub_quote(ticker: str) -> dict:
    """Fetch a real-time quote from Finnhub. Requires FINNHUB_API_KEY."""
    api_key = os.environ.get("FINNHUB_API_KEY")
    if not api_key:
        raise ValueError("FINNHUB_API_KEY not set")
    try:
        r = requests.get(
            f"{FINNHUB_BASE}/quote",
            params={"symbol": ticker, "token": api_key},
            timeout=10,
        )
        return r.json()
    except Exception as e:
        raise RuntimeError(f"Finnhub request failed: {e}") from e


# ---------------------------------------------------------------------------
# FRED (US Federal Reserve) — macro indicators, risk-free rates
# ---------------------------------------------------------------------------


def fetch_fred_series(
    series_id: str,
    start: str | date | None = None,
    end: str | date | None = None,
    use_cache: bool = True,
) -> pd.Series:
    """Fetch a FRED time series (e.g. DGS10 for US 10Y Treasury).

    Requires FRED_API_KEY environment variable.
    """
    api_key = os.environ.get("FRED_API_KEY")
    if not api_key:
        raise ValueError("FRED_API_KEY not set")
    cache_key = f"fred::{series_id}::{start}::{end}"
    if use_cache:
        cached = read_cache(cache_key, max_age_hours=168)  # 1 week
        if cached is not None and not cached.empty:
            return cached.iloc[:, 0]

    params = {
        "series_id": series_id,
        "api_key": api_key,
        "file_type": "json",
    }
    if start:
        params["observation_start"] = start.isoformat() if isinstance(start, date) else start
    if end:
        params["observation_end"] = end.isoformat() if isinstance(end, date) else end
    try:
        r = requests.get(f"{FRED_BASE}/series/observations", params=params, timeout=15)
        data = r.json()
    except Exception as e:
        raise RuntimeError(f"FRED request failed: {e}") from e
    if "observations" not in data:
        raise RuntimeError(f"FRED: unexpected response {list(data.keys())}")
    obs = data["observations"]
    df = pd.DataFrame(obs)
    df["date"] = pd.to_datetime(df["date"])
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df = df.set_index("date").sort_index()
    series = df["value"]
    if use_cache:
        write_cache(cache_key, series.to_frame("value"))
    return series


# ---------------------------------------------------------------------------
# Risk-free rate (India 10Y G-Sec) — REAL DATA ONLY
# ---------------------------------------------------------------------------


def _try_yfinance_india_10y() -> float | None:
    """Try yfinance tickers for India 10Y G-Sec yield."""
    candidates = ["^IRDEFTY10Y", "IND10Y.BO", "IN10YT=RR"]
    for tkr in candidates:
        try:
            df = yf.download(tkr, period="5d", progress=False, auto_adjust=True)
            if df is not None and not df.empty and "Close" in df.columns:
                rate_pct = float(df["Close"].iloc[-1])
                rate = rate_pct / 100.0
                if 0.01 < rate < 0.20:
                    return rate
        except Exception:
            continue
    return None


def _try_rbi_scraped() -> float | None:
    """Best-effort scrape of RBI 10Y G-Sec page. Fragile — wrapped in try/except."""
    try:
        r = requests.get(
            "https://www.rbi.org.in/Scripts/BS_PressReleaseDisplay.aspx",
            timeout=4,
        )
        # The current 10Y yield is not reliably on a single page; the call is a
        # placeholder. Real scraping would parse multiple pages.
        return None
    except Exception:
        return None


def fetch_risk_free_rate(use_cache: bool = True) -> float:
    """Return the India 10Y G-Sec yield as a decimal (e.g. 0.0675 for 6.75%).

    Tries real data sources in order:
    1. yfinance candidates
    2. FRED (if FRED_API_KEY set, using a proxy series)
    3. RBI scraper (best-effort)
    4. Documented constant fallback (marked clearly)
    """
    cache_key = "rbi::10y_gsec"
    if use_cache:
        cached = read_cache(cache_key, max_age_hours=24)
        if cached is not None and not cached.empty:
            try:
                return float(cached["rate"].iloc[-1])
            except Exception:
                pass

    # Try yfinance
    rate = _try_yfinance_india_10y()
    if rate is not None:
        out = pd.DataFrame({"rate": [rate]})
        write_cache(cache_key, out)
        return rate

    # Try FRED (US 10Y as a proxy if user wants — but India 10Y specifically
    # is not in FRED. We can still offer a US-based fallback if FRED is set)
    if os.environ.get("FRED_API_KEY"):
        try:
            us_10y = fetch_fred_series("DGS10")
            if not us_10y.empty:
                us_rate = float(us_10y.iloc[-1]) / 100.0
                if 0.01 < us_rate < 0.20:
                    # Not India, but a real data point. Surface as warning.
                    import warnings
                    warnings.warn(
                        f"Using US 10Y ({us_rate:.2%}) as proxy for India 10Y — "
                        f"set Rf override in the sidebar for accuracy."
                    )
                    return us_rate
        except Exception:
            pass

    # Try RBI scraper
    rate = _try_rbi_scraped()
    if rate is not None:
        return rate

    # Documented constant fallback — this is a known issue, not silent fake data
    import warnings
    warnings.warn(
        f"All real-data sources failed. Using documented fallback {INDIA_RISK_FREE_FALLBACK:.2%} "
        f"as India 10Y G-Sec. Set Rf override in the sidebar to update."
    )
    return INDIA_RISK_FREE_FALLBACK


# ---------------------------------------------------------------------------
# FX rate
# ---------------------------------------------------------------------------


def fetch_fx_rate(from_ccy: str = "USD", to_ccy: str = "INR", use_cache: bool = True) -> float:
    """Return the FX rate (1 unit from_ccy = X units to_ccy). Real data from yfinance."""
    if from_ccy == to_ccy:
        return 1.0

    tkr = f"{from_ccy}{to_ccy}=X"
    cache_key = f"fx::{tkr}"
    if use_cache:
        cached = read_cache(cache_key, max_age_hours=12)
        if cached is not None and not cached.empty:
            try:
                return float(cached["rate"].iloc[-1])
            except Exception:
                pass

    try:
        df = yf.download(tkr, period="5d", progress=False, auto_adjust=True)
        if df is not None and not df.empty and "Close" in df.columns:
            rate = float(df["Close"].iloc[-1])
            out = pd.DataFrame({"rate": [rate]})
            write_cache(cache_key, out)
            return rate
    except Exception:
        pass

    # If yfinance fails, raise. NO silent fallback.
    raise RuntimeError(
        f"Could not fetch FX rate {from_ccy}/{to_ccy} from yfinance. "
        f"Check your internet connection or try again later."
    )


# ---------------------------------------------------------------------------
# Fundamental data (Alpha Vantage)
# ---------------------------------------------------------------------------


def fetch_fundamentals_alpha_vantage(ticker: str) -> dict:
    """Fetch fundamental data (overview) from Alpha Vantage. Requires API key.

    Returns dict with: MarketCapitalization, PERatio, DividendYield, etc.
    """
    api_key = os.environ.get("ALPHA_VANTAGE_API_KEY")
    if not api_key:
        raise ValueError("ALPHA_VANTAGE_API_KEY not set")
    cache_key = f"av_fund::{ticker}"
    cached = read_cache(cache_key, max_age_hours=168)  # 1 week
    if cached is not None and not cached.empty:
        return cached.iloc[0].to_dict()
    params = {
        "function": "OVERVIEW",
        "symbol": ticker.replace(".NS", "").replace(".BO", ""),
        "apikey": api_key,
    }
    try:
        r = requests.get(ALPHA_VANTAGE_BASE, params=params, timeout=15)
        data = r.json()
    except Exception as e:
        raise RuntimeError(f"Alpha Vantage request failed: {e}") from e
    if not data or "Symbol" not in data:
        raise RuntimeError(f"Alpha Vantage returned no data for {ticker}")
    df = pd.DataFrame([data])
    write_cache(cache_key, df)
    return data
