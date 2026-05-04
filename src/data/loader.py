"""
S&P 500 Data Loader
===================
Fetches S&P 500 data and computes log/simple returns.
"""

import numpy as np
import pandas as pd
import yfinance as yf

SP500_TICKER = "^GSPC"
TRADING_DAYS_PER_YEAR = 252


def fetch_sp500(start: str, end: str) -> pd.DataFrame:
    """
    Fetch S&P 500 data with OHLCV, log returns, and simple returns.
    """
    df = yf.Ticker(SP500_TICKER).history(start=start, end=end, auto_adjust=False)
    
    if df.empty:
        raise ValueError(f"No data for {SP500_TICKER} between {start} and {end}")
    
    # Clean index
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df.index.name = "Date"
    
    # Keep OHLCV columns
    cols = ["Open", "High", "Low", "Close", "Volume", "Adj Close"]
    df = df[[c for c in cols if c in df.columns]].copy()
    
    # Compute returns using Adjusted Close
    df["simple_return"] = df["Adj Close"].pct_change()
    df["log_return"] = np.log(df["Adj Close"] / df["Adj Close"].shift(1))
    
    # Data quality: forward-fill missing, remove weekends
    df[["Open", "High", "Low", "Close", "Adj Close"]] = df[["Open", "High", "Low", "Close", "Adj Close"]].ffill()
    df = df[df.index.dayofweek < 5]
    
    return df


def get_return_statistics(df: pd.DataFrame) -> dict:
    """Compute return statistics for VaR calculations."""
    log_ret = df["log_return"].dropna()
    
    return {
        "mean_daily": log_ret.mean(),
        "std_daily": log_ret.std(),
        "mean_annual": log_ret.mean() * TRADING_DAYS_PER_YEAR,
        "std_annual": log_ret.std() * np.sqrt(TRADING_DAYS_PER_YEAR),
        "skewness": log_ret.skew(),
        "kurtosis": log_ret.kurtosis(),
        "n_observations": len(log_ret),
    }


def compute_rolling_volatility(df: pd.DataFrame, window: int = 21, annualize: bool = True) -> pd.Series:
    """Compute rolling volatility of log returns."""
    rolling_vol = df["log_return"].rolling(window=window).std()
    if annualize:
        rolling_vol = rolling_vol * np.sqrt(TRADING_DAYS_PER_YEAR)
    return rolling_vol
