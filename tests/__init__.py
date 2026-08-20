"""Quick smoke test for the data layer (runs without scipy/cvxpy)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from data.adapters import normalize_ticker, classify_asset, INDIA_RISK_FREE_FALLBACK


def test_normalize_nse():
    assert normalize_ticker("RELIANCE") == "RELIANCE.NS"
    assert normalize_ticker("reliance.ns") == "RELIANCE.NS"
    assert normalize_ticker("RELIANCE.NS") == "RELIANCE.NS"


def test_normalize_indices():
    assert normalize_ticker("NIFTY") == "^NSEI"
    assert normalize_ticker("NIFTY50") == "^NSEI"
    assert normalize_ticker("BANKNIFTY") == "^NSEBANK"
    assert normalize_ticker("^NSEI") == "^NSEI"


def test_normalize_crypto():
    assert normalize_ticker("BTC") == "BTC-USD"


def test_classify_asset():
    assert classify_asset("RELIANCE.NS") == "equity_nse"
    assert classify_asset("RELIANCE.BO") == "equity_bse"
    assert classify_asset("^NSEI") == "index"
    assert classify_asset("BTC-USD") == "crypto_usd"
    assert classify_asset("BTC-INR") == "crypto_inr"
    assert classify_asset("USDINR=X") == "fx"


def test_risk_free_fallback_is_decimal():
    assert 0 < INDIA_RISK_FREE_FALLBACK < 0.20
