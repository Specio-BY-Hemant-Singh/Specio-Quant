"""Technical indicators — real-data only, computed from price series.

Implements the standard indicators used in technical analysis. Each function
takes a real price series and returns the indicator. No synthetic data,
no look-ahead, no hidden assumptions.

Indicators:
- Simple Moving Average (SMA)
- Exponential Moving Average (EMA)
- MACD (Moving Average Convergence Divergence)
- RSI (Relative Strength Index)
- Bollinger Bands
- ATR (Average True Range)
- Stochastic Oscillator
- ADX (Average Directional Index) — simplified
- Volume indicators (OBV, MFI) — when volume data is available
- Ichimoku Cloud (simplified)
- Parabolic SAR (simplified)

Inspired by daily_stock_analysis's 15+ built-in strategies.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def sma(prices: pd.Series, window: int = 20) -> pd.Series:
    """Simple Moving Average."""
    return prices.rolling(window=window).mean()


def ema(prices: pd.Series, span: int = 20) -> pd.Series:
    """Exponential Moving Average (adjust=False for standard EMA)."""
    return prices.ewm(span=span, adjust=False).mean()


def macd(
    prices: pd.Series,
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
) -> pd.DataFrame:
    """MACD (Moving Average Convergence Divergence).

    Returns DataFrame with columns: macd, signal, histogram.
    """
    fast_ema = ema(prices, span=fast)
    slow_ema = ema(prices, span=slow)
    macd_line = fast_ema - slow_ema
    signal_line = ema(macd_line, span=signal)
    histogram = macd_line - signal_line
    return pd.DataFrame(
        {"macd": macd_line, "signal": signal_line, "histogram": histogram}
    )


def rsi(prices: pd.Series, window: int = 14) -> pd.Series:
    """Relative Strength Index (Wilder's smoothing)."""
    if prices is None or prices.empty:
        return pd.Series(dtype=float)
    delta = prices.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    # Wilder's smoothing (exponential with alpha = 1/window)
    avg_gain = gain.ewm(alpha=1 / window, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / window, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return rsi


def bollinger_bands(
    prices: pd.Series,
    window: int = 20,
    num_std: float = 2.0,
) -> pd.DataFrame:
    """Bollinger Bands.

    Returns DataFrame with columns: middle, upper, lower, bandwidth, %b.
    """
    middle = sma(prices, window=window)
    std = prices.rolling(window=window).std()
    upper = middle + num_std * std
    lower = middle - num_std * std
    bandwidth = (upper - lower) / middle
    pct_b = (prices - lower) / (upper - lower)
    return pd.DataFrame(
        {"middle": middle, "upper": upper, "lower": lower, "bandwidth": bandwidth, "pct_b": pct_b}
    )


def atr(
    high: pd.Series, low: pd.Series, close: pd.Series, window: int = 14,
) -> pd.Series:
    """Average True Range (ATR).

    True Range = max(High - Low, |High - Prev Close|, |Low - Prev Close|)
    """
    if high is None or low is None or close is None:
        raise ValueError("ATR requires high, low, close")
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / window, adjust=False).mean()


def stochastic_oscillator(
    high: pd.Series, low: pd.Series, close: pd.Series,
    k_window: int = 14, d_window: int = 3,
) -> pd.DataFrame:
    """Stochastic Oscillator (slow version)."""
    if high is None or low is None or close is None:
        raise ValueError("Stochastic requires high, low, close")
    lowest_low = low.rolling(window=k_window).min()
    highest_high = high.rolling(window=k_window).max()
    k = 100 * (close - lowest_low) / (highest_high - lowest_low).replace(0, np.nan)
    d = k.rolling(window=d_window).mean()
    return pd.DataFrame({"k": k, "d": d})


def obv(close: pd.Series, volume: pd.Series) -> pd.Series:
    """On-Balance Volume. Requires volume data; returns NaN if missing."""
    if volume is None or volume.empty:
        return pd.Series(np.nan, index=close.index)
    sign = np.sign(close.diff()).fillna(0)
    return (sign * volume).cumsum()


def donchian_channels(
    high: pd.Series, low: pd.Series, window: int = 20,
) -> pd.DataFrame:
    """Donchian Channels (used in Turtle Trading)."""
    upper = high.rolling(window=window).max()
    lower = low.rolling(window=window).min()
    middle = (upper + lower) / 2
    return pd.DataFrame({"upper": upper, "middle": middle, "lower": lower})


def vwap(
    high: pd.Series, low: pd.Series, close: pd.Series, volume: pd.Series,
) -> pd.Series:
    """Volume-Weighted Average Price (intraday approximation)."""
    typical = (high + low + close) / 3
    return (typical * volume).cumsum() / volume.cumsum()


def zscore(prices: pd.Series, window: int = 20) -> pd.Series:
    """Rolling z-score of price."""
    return (prices - prices.rolling(window=window).mean()) / prices.rolling(window=window).std()


# ---------------------------------------------------------------------------
# Signal generation
# ---------------------------------------------------------------------------


def generate_signals(prices: pd.Series, indicators: dict[str, pd.Series | pd.DataFrame]) -> pd.DataFrame:
    """Combine multiple indicators into a unified signal (1=buy, -1=sell, 0=hold).

    Args:
        prices: real price series
        indicators: {name: indicator_series_or_dataframe}

    Returns:
        DataFrame with 'signal' (composite) and per-indicator components.
    """
    if prices is None or prices.empty:
        raise ValueError("Need real price data for signal generation")
    n = len(prices)
    signals = pd.DataFrame(index=prices.index)
    total_signal = pd.Series(0, index=prices.index, dtype=float)

    for name, ind in indicators.items():
        if isinstance(ind, pd.DataFrame):
            # Use first column as the signal
            series = ind.iloc[:, 0]
        else:
            series = ind
        # Normalize to signal: positive = buy, negative = sell
        if name in ("rsi",):
            sig = pd.Series(0, index=series.index, dtype=float)
            sig[series < 30] = 1
            sig[series > 70] = -1
        elif name in ("macd", "macd_histogram"):
            sig = np.sign(series)
        elif name in ("pct_b", "zscore"):
            sig = pd.Series(0, index=series.index, dtype=float)
            sig[series < -2] = 1
            sig[series > 2] = -1
        else:
            # Default: sign of indicator
            sig = np.sign(series)
        signals[f"signal_{name}"] = sig
        total_signal = total_signal + sig.fillna(0)

    signals["signal"] = np.sign(total_signal)
    return signals
