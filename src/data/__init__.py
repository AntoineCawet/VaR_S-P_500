"""
Data loading and preprocessing module.

Provides:
- fetch_sp500: Fetch S&P 500 data with returns
- get_return_statistics: Compute return statistics
- compute_rolling_volatility: Rolling volatility calculation
"""

from .loader import (
    fetch_sp500,
    get_return_statistics,
    compute_rolling_volatility,
)

__all__ = [
    "fetch_sp500",
    "get_return_statistics",
    "compute_rolling_volatility",
]
