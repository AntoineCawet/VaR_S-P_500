"""
Stress Testing
==============
"""

import numpy as np
import pandas as pd



def define_scenarios():
    """
    Define historical stress scenarios with date ranges.
    """
    return {
        "2008 GFC": ("2008-09-01", "2009-03-31"),
        "2020 COVID Crash": ("2020-02-19", "2020-04-30"),
        "2022 Rate Shock": ("2022-01-03", "2022-10-31"),
        "2010 Flash Crash": ("2010-05-03", "2010-05-14"),
    }


def get_scenario_stats(
    returns: pd.Series,
    start: str,
    end: str
) -> dict:
    """
    Compute statistics for a scenario period.
    """
    scenario_returns = returns.loc[start:end]
    
    if len(scenario_returns) == 0:
        return {"error": f"No data for period {start} to {end}"}
    
    # Cumulative return (log returns sum)
    cumulative = scenario_returns.sum()
    
    # Max drawdown from peak
    cumulative_series = scenario_returns.cumsum()
    running_max = cumulative_series.cummax()
    drawdown = cumulative_series - running_max
    max_drawdown = drawdown.min()
    
    return {
        "max_daily_loss": -scenario_returns.min(),  # Positive = loss
        "worst_day": scenario_returns.idxmin(),
        "cumulative_loss": -cumulative if cumulative < 0 else 0,
        "max_drawdown": -max_drawdown,
        "volatility_annual": scenario_returns.std() * np.sqrt(252),
        "n_days": len(scenario_returns),
    }


def stress_test(
    returns: pd.Series,
    scenarios,
    var_1d_95: float = None,
    portfolio_value: float = 1_000_000
) -> pd.DataFrame:
    """
    Run stress test comparing VaR predictions to actual crisis losses.
    """
    if scenarios is None:
        scenarios = define_scenarios()
    
    results = []
    
    for name, (start, end) in scenarios.items():
        stats = get_scenario_stats(returns, start, end)
        
        if "error" in stats:
            continue
        
        # Estimate pre-crisis VaR if not provided
        if var_1d_95 is None:
            # Use 1 year of data before crisis
            pre_crisis_start = pd.to_datetime(start) - pd.Timedelta(days=365)
            pre_crisis = returns.loc[:start].tail(252)
            if len(pre_crisis) > 50:
                var_estimate = -np.percentile(pre_crisis, 5)
            else:
                var_estimate = returns.std() * 1.645  # Parametric fallback
        else:
            var_estimate = var_1d_95
        
        var_dollar = var_estimate * portfolio_value
        actual_loss = stats["max_daily_loss"] * portfolio_value
        
        results.append({
            "scenario": name,
            "period": f"{start} to {end}",
            "max_daily_loss": actual_loss,
            "var_prediction": var_dollar,
            "gap": actual_loss - var_dollar,
            "gap_multiple": actual_loss / var_dollar if var_dollar > 0 else np.inf,
            "cumulative_loss": stats["max_drawdown"] * portfolio_value,
            "volatility": stats["volatility_annual"],
            "worst_day": stats["worst_day"],
            "n_days": stats["n_days"],
        })
    
    return pd.DataFrame(results)


def scenario_summary(stress_results: pd.DataFrame) -> str:
    """Generate a text summary of stress test results."""
    lines = ["STRESS TEST SUMMARY", "=" * 60]
    
    for _, row in stress_results.iterrows():
        lines.append(f"\n{row['scenario']}")
        lines.append("-" * 40)
        lines.append(f"Period: {row['period']}")
        lines.append(f"Worst day: {row['worst_day'].strftime('%Y-%m-%d') if hasattr(row['worst_day'], 'strftime') else row['worst_day']}")
        lines.append(f"Max daily loss: ${row['max_daily_loss']:,.0f}")
        lines.append(f"VaR prediction: ${row['var_prediction']:,.0f}")
        lines.append(f"Gap: ${row['gap']:,.0f} ({row['gap_multiple']:.1f}x worse than VaR)")
        lines.append(f"Total drawdown: ${row['cumulative_loss']:,.0f}")
        lines.append(f"Crisis volatility: {row['volatility']:.1%} annualized")
    
    return "\n".join(lines)
