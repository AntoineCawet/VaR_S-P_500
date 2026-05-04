"""
Parametric (Gaussian) VaR and CVaR
==================================
"""

import numpy as np
from scipy import stats




def parametric_var(
    returns,
    confidence: float = 0.95,
    horizon: int = 1,
    portfolio_value: float = 1.0
) -> float:
    """
    Compute Parametric (Gaussian) VaR.
    """
    returns = np.asarray(returns)
    returns = returns[~np.isnan(returns)]
    
    mu = np.mean(returns)
    sigma = np.std(returns, ddof=1)
    
    # z_α = Φ⁻¹(α), e.g., z_0.95 = 1.645
    z_alpha = stats.norm.ppf(confidence)
    
    # VaR_1 = -(μ - z_α·σ)·P
    var_1day = -(mu - z_alpha * sigma) * portfolio_value
    
    # Scale to N-day: VaR_N = VaR_1 · √N
    var_nday = var_1day * np.sqrt(horizon)
    
    return var_nday


def parametric_cvar(
    returns,
    confidence: float = 0.95,
    portfolio_value: float = 1.0
) -> float:
    """
    Compute Parametric CVaR (Expected Shortfall).
    """
    returns = np.asarray(returns)
    returns = returns[~np.isnan(returns)]
    
    mu = np.mean(returns)
    sigma = np.std(returns, ddof=1)
    
    z_alpha = stats.norm.ppf(confidence)
    phi_z = stats.norm.pdf(z_alpha)  # φ(z_α)
    
    # ES_α = (-μ + σ·φ(z_α)/(1-α)) · P
    es = (-mu + sigma * phi_z / (1 - confidence)) * portfolio_value
    
    return es


def test_normality(returns):
    """
    Test if returns are normally distributed using Jarque-Bera test.
    
    The JB test checks if skewness = 0 and kurtosis = 3 (normal values).
    
    JB = (n/6) · (S² + (K-3)²/4)
    
    where n = sample size, S = skewness, K = kurtosis.
    Under H0 (normality), JB ~ χ²(2).
    """
    returns = np.asarray(returns)
    returns = returns[~np.isnan(returns)]
    
    jb_stat, p_value = stats.jarque_bera(returns)
    
    skew = stats.skew(returns)
    kurt = stats.kurtosis(returns)  # Excess kurtosis (normal = 0)
    
    if p_value < 0.01:
        interpretation = f"REJECT normality (p={p_value:.2e}). Skew={skew:.2f}, Excess Kurt={kurt:.2f}. Parametric VaR unreliable."
    elif p_value < 0.05:
        interpretation = f"Weak evidence against normality (p={p_value:.3f}). Use with caution."
    else:
        interpretation = f"Cannot reject normality (p={p_value:.3f}). Parametric VaR may be appropriate."
    
    return jb_stat, p_value, interpretation


def get_var_params(returns) -> dict:
    """Return estimated parameters for parametric VaR."""
    returns = np.asarray(returns)
    returns = returns[~np.isnan(returns)]
    
    return {
        "mu": np.mean(returns),
        "sigma": np.std(returns, ddof=1),
        "z_95": stats.norm.ppf(0.95),
        "z_99": stats.norm.ppf(0.99),
        "skewness": stats.skew(returns),
        "kurtosis": stats.kurtosis(returns),
    }
