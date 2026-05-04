"""
Historical VaR and CVaR
=======================
"""

import numpy as np
import pandas as pd


def historical_var(
    returns,
    confidence: float = 0.95,
    horizon: int = 1,
    portfolio_value: float = 1.0
) -> float:
    """
    Compute Historical VaR (Value at Risk).
    """
    returns = np.asarray(returns)
    returns = returns[~np.isnan(returns)]
    
    # α-quantile of returns (e.g., 5th percentile for 95% confidence)
    alpha = 1 - confidence
    quantile = np.percentile(returns, alpha * 100)
    
    # VaR = negative of quantile (loss is positive)
    var_1day = -quantile * portfolio_value
    
    # Scale to N-day horizon using √N rule
    var_nday = var_1day * np.sqrt(horizon)
    
    return var_nday


def historical_cvar(
    returns,
    confidence: float = 0.95,
    portfolio_value: float = 1.0
) -> float:
    """
    Compute Historical CVaR (Expected Shortfall).
    """
    returns = np.asarray(returns)
    returns = returns[~np.isnan(returns)]
    
    # Find the quantile threshold
    alpha = 1 - confidence
    var_threshold = np.percentile(returns, alpha * 100)
    
    # Average of returns below the threshold
    tail_returns = returns[returns <= var_threshold]
    expected_shortfall = -np.mean(tail_returns) * portfolio_value
    
    return expected_shortfall


def historical_var_series(
    returns,
    confidence: float = 0.95,
    window: int = 252,
    portfolio_value: float = 1.0
) -> pd.Series:
    """
    Compute rolling Historical VaR series.
    """
    returns = pd.Series(returns)
    alpha = 1 - confidence
    
    rolling_var = returns.rolling(window=window).quantile(alpha)
    rolling_var = -rolling_var * portfolio_value
    
    return rolling_var
