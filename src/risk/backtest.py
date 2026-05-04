"""
VaR Backtesting
===============
"""

import numpy as np
from scipy import stats


def count_violations(
    returns,
    var_series
):
    """
    Count days where actual loss exceeded predicted VaR.
    """
    returns = np.asarray(returns)
    var_series = np.asarray(var_series)
    
    # Violation: actual loss exceeds VaR
    # Loss = -return, so violation when return < -VaR
    violations = returns < -var_series
    
    return int(np.sum(violations)), violations


def kupiec_pof_test(
    n_violations: int,
    n_obs: int,
    confidence: float = 0.95
) -> dict:
    """
    Kupiec's Proportion of Failures (POF) test.
    """
    x = n_violations  # violations
    T = n_obs         # total observations
    p0 = 1 - confidence  # expected violation rate (e.g., 0.05 for 95% VaR)
    
    # Handle edge cases
    if x == 0:
        p_hat = 1e-10  # avoid log(0)
    elif x == T:
        p_hat = 1 - 1e-10
    else:
        p_hat = x / T  # MLE estimate
    
    # LR statistic: -2 * ln(L(p0) / L(p_hat))
    # = -2 * [x*ln(p0) + (T-x)*ln(1-p0) - x*ln(p_hat) - (T-x)*ln(1-p_hat)]
    
    log_L_p0 = x * np.log(p0) + (T - x) * np.log(1 - p0)
    log_L_phat = x * np.log(p_hat) + (T - x) * np.log(1 - p_hat)
    
    LR_stat = -2 * (log_L_p0 - log_L_phat)
    
    # p-value from χ²(1)
    p_value = 1 - stats.chi2.cdf(LR_stat, df=1)
    
    # Reject H₀ at 5% significance if p_value < 0.05
    reject = p_value < 0.05
    
    return {
        "expected_violations": p0 * T,
        "observed_violations": x,
        "expected_rate": p0,
        "observed_rate": x / T if T > 0 else 0,
        "LR_stat": LR_stat,
        "p_value": p_value,
        "reject_H0": reject,
        "result": "FAIL" if reject else "PASS"
    }


def traffic_light(
    n_violations: int,
    n_obs: int = 250,
    confidence: float = 0.99
) -> str:
    """
    Basel traffic light classification for VaR model.
    """
    # Scale thresholds based on confidence and observation period
    # Standard thresholds are for 99% VaR, 250 days
    expected = n_obs * (1 - confidence)
    
    # Basel thresholds scaled by expected violations
    # Green: up to ~1.6x expected
    # Yellow: 1.6x to 4x expected
    # Red: > 4x expected
    
    if confidence == 0.99 and n_obs == 250:
        # Standard Basel thresholds
        if n_violations <= 4:
            return "Green"
        elif n_violations <= 9:
            return "Yellow"
        else:
            return "Red"
    else:
        # Scaled thresholds for other settings
        green_threshold = max(4, int(1.6 * expected))
        yellow_threshold = max(9, int(4 * expected))
        
        if n_violations <= green_threshold:
            return "Green"
        elif n_violations <= yellow_threshold:
            return "Yellow"
        else:
            return "Red"


def backtest_var(
    returns,
    var_series,
    confidence: float = 0.95
) -> dict:
    """
    Complete VaR backtest with all metrics.
    """
    returns = np.asarray(returns)
    var_series = np.asarray(var_series)
    
    # Remove NaN
    valid = ~(np.isnan(returns) | np.isnan(var_series))
    returns = returns[valid]
    var_series = var_series[valid]
    
    n_obs = len(returns)
    n_violations, violation_mask = count_violations(returns, var_series)
    
    kupiec = kupiec_pof_test(n_violations, n_obs, confidence)
    zone = traffic_light(n_violations, n_obs, confidence)
    
    return {
        "n_observations": n_obs,
        "n_violations": n_violations,
        "violation_rate": n_violations / n_obs if n_obs > 0 else 0,
        "expected_rate": 1 - confidence,
        "kupiec_LR": kupiec["LR_stat"],
        "kupiec_pvalue": kupiec["p_value"],
        "kupiec_result": kupiec["result"],
        "traffic_light": zone,
        "violation_dates": violation_mask
    }
