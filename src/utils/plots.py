"""
Plotly Visualization Functions for VaR Analysis
================================================
Professional dark theme with green/red accents for risk visualization.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy import stats


# Dark professional theme colors
COLORS = {
    "background": "#1a1a2e",
    "paper": "#16213e",
    "text": "#e8e8e8",
    "grid": "#2a2a4a",
    "green": "#00d26a",
    "red": "#ff4757",
    "blue": "#3498db",
    "orange": "#f39c12",
    "purple": "#9b59b6",
    "cyan": "#00cec9",
}

LAYOUT_TEMPLATE = dict(
    paper_bgcolor=COLORS["paper"],
    plot_bgcolor=COLORS["background"],
    font=dict(color=COLORS["text"], family="Arial"),
    xaxis=dict(gridcolor=COLORS["grid"], zerolinecolor=COLORS["grid"]),
    yaxis=dict(gridcolor=COLORS["grid"], zerolinecolor=COLORS["grid"]),
    legend=dict(bgcolor="rgba(0,0,0,0.5)"),
)


def plot_returns_distribution(
    returns,
    var_95: float = None,
    var_99: float = None,
    title: str = "Return Distribution with VaR"
) -> go.Figure:
    """
    Histogram of returns with fitted normal curve and VaR lines.
    """
    returns = np.asarray(returns)
    returns = returns[~np.isnan(returns)]
    
    mu, sigma = np.mean(returns), np.std(returns)
    
    fig = go.Figure()
    
    # Histogram
    fig.add_trace(go.Histogram(
        x=returns,
        nbinsx=100,
        name="Actual Returns",
        marker_color=COLORS["blue"],
        opacity=0.7,
        histnorm="probability density",
    ))
    
    # Fitted normal curve
    x_range = np.linspace(returns.min(), returns.max(), 200)
    normal_pdf = stats.norm.pdf(x_range, mu, sigma)
    fig.add_trace(go.Scatter(
        x=x_range,
        y=normal_pdf,
        mode="lines",
        name=f"Normal(μ={mu:.4f}, σ={sigma:.4f})",
        line=dict(color=COLORS["orange"], width=2),
    ))
    
    # VaR lines
    if var_95 is not None:
        fig.add_vline(
            x=-var_95, line=dict(color=COLORS["green"], width=2, dash="dash"),
            annotation_text=f"95% VaR: {var_95:.2%}",
            annotation_position="top left",
            annotation_font_color=COLORS["green"],
        )
    
    if var_99 is not None:
        fig.add_vline(
            x=-var_99, line=dict(color=COLORS["red"], width=2, dash="dash"),
            annotation_text=f"99% VaR: {var_99:.2%}",
            annotation_position="top left",
            annotation_font_color=COLORS["red"],
        )
    
    fig.update_layout(
        title=title,
        xaxis_title="Daily Log Return",
        yaxis_title="Density",
        **LAYOUT_TEMPLATE,
    )
    
    return fig


def plot_var_comparison(
    results,
    title: str = "VaR Method Comparison"
) -> go.Figure:
    """
    Grouped bar chart comparing VaR methods.
    """
    methods = list(results.keys())
    metrics = list(results[methods[0]].keys())
    
    colors = [COLORS["green"], COLORS["blue"], COLORS["red"], COLORS["orange"]]
    
    fig = go.Figure()
    
    for i, metric in enumerate(metrics):
        values = [results[m].get(metric, 0) for m in methods]
        fig.add_trace(go.Bar(
            name=metric,
            x=methods,
            y=values,
            marker_color=colors[i % len(colors)],
            text=[f"${v:,.0f}" for v in values],
            textposition="outside",
        ))
    
    fig.update_layout(
        title=title,
        xaxis_title="VaR Method",
        yaxis_title="VaR ($)",
        barmode="group",
        **LAYOUT_TEMPLATE,
    )
    
    return fig


def plot_mc_paths(
    paths: np.ndarray,
    S0: float = None,
    n_show: int = 100,
    title: str = "Monte Carlo Simulation Paths"
) -> go.Figure:
    """
    Spaghetti plot of simulated price paths.
    """
    n_sims, n_steps = paths.shape
    n_show = min(n_show, n_sims)
    
    fig = go.Figure()
    
    # Individual paths (semi-transparent)
    for i in range(n_show):
        fig.add_trace(go.Scatter(
            y=paths[i],
            mode="lines",
            line=dict(color=COLORS["blue"], width=0.5),
            opacity=0.3,
            showlegend=False,
            hoverinfo="skip",
        ))
    
    # Mean path
    mean_path = paths.mean(axis=0)
    fig.add_trace(go.Scatter(
        y=mean_path,
        mode="lines",
        name="Mean Path",
        line=dict(color=COLORS["orange"], width=3),
    ))
    
    # 5th and 95th percentile bands
    p5 = np.percentile(paths, 5, axis=0)
    p95 = np.percentile(paths, 95, axis=0)
    
    fig.add_trace(go.Scatter(
        y=p95,
        mode="lines",
        name="95th Percentile",
        line=dict(color=COLORS["green"], width=2, dash="dash"),
    ))
    
    fig.add_trace(go.Scatter(
        y=p5,
        mode="lines",
        name="5th Percentile",
        line=dict(color=COLORS["red"], width=2, dash="dash"),
    ))
    
    fig.update_layout(
        title=f"{title} ({n_show} of {n_sims} paths)",
        xaxis_title="Time Step (days)",
        yaxis_title="Price",
        **LAYOUT_TEMPLATE,
    )
    
    return fig


def plot_backtest(
    returns: pd.Series,
    var_series: pd.Series,
    title: str = "VaR Backtest"
) -> go.Figure:
    """
    P&L time series with VaR line and violation markers.
    """
    # Align series
    common_idx = returns.index.intersection(var_series.index)
    returns = returns.loc[common_idx]
    var_series = var_series.loc[common_idx]
    
    # Violations: return < -VaR
    violations = returns < -var_series
    
    fig = go.Figure()
    
    # P&L (returns)
    fig.add_trace(go.Scatter(
        x=returns.index,
        y=returns.values,
        mode="lines",
        name="Daily Return",
        line=dict(color=COLORS["blue"], width=1),
    ))
    
    # VaR boundary (negative because it's a loss threshold)
    fig.add_trace(go.Scatter(
        x=var_series.index,
        y=-var_series.values,
        mode="lines",
        name="VaR Threshold",
        line=dict(color=COLORS["orange"], width=2),
    ))
    
    # Violation markers
    violation_dates = returns.index[violations]
    violation_returns = returns.loc[violations]
    
    fig.add_trace(go.Scatter(
        x=violation_dates,
        y=violation_returns.values,
        mode="markers",
        name=f"Violations ({len(violation_dates)})",
        marker=dict(color=COLORS["red"], size=8, symbol="x"),
    ))
    
    # Zero line
    fig.add_hline(y=0, line=dict(color=COLORS["text"], width=1, dash="dot"))
    
    fig.update_layout(
        title=f"{title} — {len(violation_dates)} violations ({len(violation_dates)/len(returns):.1%})",
        xaxis_title="Date",
        yaxis_title="Return",
        **LAYOUT_TEMPLATE,
    )
    
    return fig


def plot_stress_scenarios(
    stress_df: pd.DataFrame,
    title: str = "Stress Test: Actual Loss vs VaR"
) -> go.Figure:
    """
    Bar chart comparing actual crisis losses to VaR predictions.
    """
    fig = go.Figure()
    
    scenarios = stress_df["scenario"].tolist()
    
    # VaR predictions
    fig.add_trace(go.Bar(
        name="VaR Prediction",
        x=scenarios,
        y=stress_df["var_prediction"],
        marker_color=COLORS["green"],
        text=[f"${v:,.0f}" for v in stress_df["var_prediction"]],
        textposition="outside",
    ))
    
    # Actual losses
    fig.add_trace(go.Bar(
        name="Actual Max Loss",
        x=scenarios,
        y=stress_df["max_daily_loss"],
        marker_color=COLORS["red"],
        text=[f"${v:,.0f}" for v in stress_df["max_daily_loss"]],
        textposition="outside",
    ))
    
    # Add gap multiplier annotations
    for i, (_, row) in enumerate(stress_df.iterrows()):
        fig.add_annotation(
            x=row["scenario"],
            y=row["max_daily_loss"] + stress_df["max_daily_loss"].max() * 0.08,
            text=f"{row['gap_multiple']:.1f}x",
            showarrow=False,
            font=dict(color=COLORS["red"], size=14, family="Arial Black"),
        )
    
    fig.update_layout(
        title=title,
        xaxis_title="Crisis Scenario",
        yaxis_title="Loss ($)",
        barmode="group",
        **LAYOUT_TEMPLATE,
    )
    
    return fig


def plot_rolling_volatility(
    returns: pd.Series,
    window: int = 21,
    title: str = "Rolling Volatility"
) -> go.Figure:
    """
    Plot rolling annualized volatility over time.
    """
    rolling_vol = returns.rolling(window=window).std() * np.sqrt(252)
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=rolling_vol.index,
        y=rolling_vol.values,
        mode="lines",
        name=f"{window}-day Rolling Vol",
        line=dict(color=COLORS["purple"], width=2),
        fill="tozeroy",
        fillcolor="rgba(155, 89, 182, 0.3)",
    ))
    
    # Long-term average
    avg_vol = rolling_vol.mean()
    fig.add_hline(
        y=avg_vol,
        line=dict(color=COLORS["orange"], width=2, dash="dash"),
        annotation_text=f"Avg: {avg_vol:.1%}",
        annotation_position="right",
    )
    
    fig.update_layout(
        title=title,
        xaxis_title="Date",
        yaxis_title="Annualized Volatility",
        yaxis_tickformat=".0%",
        **LAYOUT_TEMPLATE,
    )
    
    return fig
