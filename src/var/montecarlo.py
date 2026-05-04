"""
Monte Carlo VaR and CVaR
========================
"""

import numpy as np
import pandas as pd


def simulate_gbm_paths(
    S0: float,
    mu: float,
    sigma: float,
    T: int,
    n_sims: int = 10000,
    seed: int = None
) -> np.ndarray:
    """
    Simulate GBM paths using the exact solution.
    """
    if seed is not None:
        np.random.seed(seed)
    
    # Generate random shocks for each step
    Z = np.random.standard_normal((n_sims, T))
    
    # Compute log returns for each step
    # r_t = (μ - σ²/2) + σ·Z_t
    drift = mu - 0.5 * sigma**2
    log_returns = drift + sigma * Z
    
    # Cumulative sum to get log(S(t)/S(0))
    cumulative_log_returns = np.cumsum(log_returns, axis=1)
    
    # Prepend zeros for S(0)
    cumulative_log_returns = np.hstack([
        np.zeros((n_sims, 1)),
        cumulative_log_returns
    ])
    
    # Convert to prices
    paths = S0 * np.exp(cumulative_log_returns)
    
    return paths


def monte_carlo_var(
    returns,
    confidence: float = 0.95,
    horizon: int = 1,
    portfolio_value: float = 1.0,
    n_sims: int = 10000,
    seed: int = None
) -> float:
    """
    Compute Monte Carlo VaR by simulating GBM paths.
    """
    returns = np.asarray(returns)
    returns = returns[~np.isnan(returns)]
    
    mu = np.mean(returns)
    sigma = np.std(returns, ddof=1)
    
    if seed is not None:
        np.random.seed(seed)
    
    # Simulate terminal values after 'horizon' days
    # S(T)/S(0) = exp((μ - σ²/2)·T + σ·√T·Z)
    Z = np.random.standard_normal(n_sims)
    drift = (mu - 0.5 * sigma**2) * horizon
    diffusion = sigma * np.sqrt(horizon) * Z
    
    # Simulated returns over the horizon
    sim_returns = drift + diffusion
    
    # Loss = -return
    losses = -sim_returns * portfolio_value
    
    # VaR is the α-quantile of losses
    var = np.percentile(losses, confidence * 100)
    
    return var


def monte_carlo_cvar(
    returns,
    confidence: float = 0.95,
    portfolio_value: float = 1.0,
    n_sims: int = 10000,
    seed: int = None
) -> float:
    """
    Compute Monte Carlo CVaR (Expected Shortfall).
    
    CVaR = E[Loss | Loss > VaR]
    """
    returns = np.asarray(returns)
    returns = returns[~np.isnan(returns)]
    
    mu = np.mean(returns)
    sigma = np.std(returns, ddof=1)
    
    if seed is not None:
        np.random.seed(seed)
    
    Z = np.random.standard_normal(n_sims)
    sim_returns = (mu - 0.5 * sigma**2) + sigma * Z
    losses = -sim_returns * portfolio_value
    
    var = np.percentile(losses, confidence * 100)
    cvar = np.mean(losses[losses >= var])
    
    return cvar


def var_convergence_analysis(
    returns,
    confidence: float = 0.95,
    portfolio_value: float = 1.0,
    sim_counts: list = None,
    n_trials: int = 10
) -> pd.DataFrame:
    """
    Analyze how VaR estimate converges as n_sims increases.
    """
    if sim_counts is None:
        sim_counts = [100, 500, 1000, 5000, 10000, 50000]
    
    results = []
    
    for n_sims in sim_counts:
        var_estimates = []
        for trial in range(n_trials):
            var = monte_carlo_var(
                returns, confidence, horizon=1,
                portfolio_value=portfolio_value,
                n_sims=n_sims, seed=None
            )
            var_estimates.append(var)
        
        results.append({
            "n_sims": n_sims,
            "mean_var": np.mean(var_estimates),
            "std_var": np.std(var_estimates),
            "std_error": np.std(var_estimates) / np.sqrt(n_trials)
        })
    
    return pd.DataFrame(results)


def get_simulation_params(returns) -> dict:
    """Return estimated parameters for Monte Carlo simulation."""
    returns = np.asarray(returns)
    returns = returns[~np.isnan(returns)]
    
    mu = np.mean(returns)
    sigma = np.std(returns, ddof=1)
    
    return {
        "mu_daily": mu,
        "sigma_daily": sigma,
        "drift_adjusted": mu - 0.5 * sigma**2,  # The Itô-corrected drift
        "mu_annual": mu * 252,
        "sigma_annual": sigma * np.sqrt(252),
    }
