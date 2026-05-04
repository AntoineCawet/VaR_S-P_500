"""
VaR S&P 500 Dashboard
=====================
Interactive Streamlit dashboard for Value at Risk analysis.

Run with: streamlit run app/dashboard.py
"""

import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from datetime import datetime, timedelta
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.loader import fetch_sp500, get_return_statistics, compute_rolling_volatility
from src.var.historical import historical_var, historical_cvar
from src.var.parametric import parametric_var, parametric_cvar, test_normality
from src.var.montecarlo import monte_carlo_var, monte_carlo_cvar, simulate_gbm_paths
from src.risk.backtest import kupiec_pof_test, traffic_light, count_violations
from src.risk.stress import stress_test

# =============================================================================
# PAGE CONFIG
# =============================================================================
st.set_page_config(
    page_title="VaR Dashboard - S&P 500",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Dark theme CSS
st.markdown("""
<style>
    .stApp { background-color: #0e1117; }
    .metric-card {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
        border-radius: 10px;
        padding: 20px;
        text-align: center;
        border: 1px solid #2a2a4a;
    }
    .metric-value { font-size: 28px; font-weight: bold; color: #00d26a; }
    .metric-label { font-size: 14px; color: #888; }
    .green-badge { background-color: #00d26a; color: black; padding: 5px 15px; border-radius: 20px; }
    .yellow-badge { background-color: #f39c12; color: black; padding: 5px 15px; border-radius: 20px; }
    .red-badge { background-color: #ff4757; color: white; padding: 5px 15px; border-radius: 20px; }
</style>
""", unsafe_allow_html=True)

# Colors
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
}

LAYOUT = dict(
    paper_bgcolor=COLORS["paper"],
    plot_bgcolor=COLORS["background"],
    font=dict(color=COLORS["text"]),
    xaxis=dict(gridcolor=COLORS["grid"]),
    yaxis=dict(gridcolor=COLORS["grid"]),
)

# =============================================================================
# CACHED DATA LOADING
# =============================================================================
@st.cache_data(ttl=3600)
def load_data(start: str, end: str) -> pd.DataFrame:
    """Load S&P 500 data with caching."""
    return fetch_sp500(start, end)


@st.cache_data
def compute_var_metrics(returns: np.ndarray, confidence: float, horizon: int, 
                        portfolio_value: float, n_sims: int) -> dict:
    """Compute all VaR metrics."""
    return {
        "historical_var": historical_var(returns, confidence, horizon, portfolio_value),
        "historical_cvar": historical_cvar(returns, confidence, portfolio_value),
        "parametric_var": parametric_var(returns, confidence, horizon, portfolio_value),
        "parametric_cvar": parametric_cvar(returns, confidence, portfolio_value),
        "mc_var": monte_carlo_var(returns, confidence, horizon, portfolio_value, n_sims, seed=42),
        "mc_cvar": monte_carlo_cvar(returns, confidence, portfolio_value, n_sims, seed=42),
    }


# =============================================================================
# SIDEBAR
# =============================================================================
st.sidebar.title("⚙️ Parameters")

# Date range
st.sidebar.subheader("📅 Date Range")
col1, col2 = st.sidebar.columns(2)
default_end = datetime.today()
default_start = default_end - timedelta(days=5*365)

start_date = col1.date_input("Start", default_start)
end_date = col2.date_input("End", default_end)

# Confidence level
st.sidebar.subheader("📊 Risk Parameters")
confidence = st.sidebar.selectbox(
    "Confidence Level",
    options=[0.90, 0.95, 0.99],
    index=1,
    format_func=lambda x: f"{x:.0%}"
)

# Portfolio value
portfolio_value = st.sidebar.number_input(
    "Portfolio Value ($)",
    min_value=10000,
    max_value=100000000,
    value=1000000,
    step=100000,
    format="%d"
)

# Monte Carlo simulations
n_sims = st.sidebar.slider(
    "MC Simulations",
    min_value=1000,
    max_value=100000,
    value=10000,
    step=1000
)

# Horizon
horizon = st.sidebar.radio("VaR Horizon", [1, 10], format_func=lambda x: f"{x}-day")

# =============================================================================
# LOAD DATA
# =============================================================================
try:
    df = load_data(str(start_date), str(end_date))
    returns = df["log_return"].dropna().values
    stats = get_return_statistics(df)
except Exception as e:
    st.error(f"Error loading data: {e}")
    st.stop()

# Compute VaR metrics
metrics = compute_var_metrics(returns, confidence, horizon, portfolio_value, n_sims)

# =============================================================================
# TOP METRICS BAR
# =============================================================================
st.title("📊 VaR Dashboard — S&P 500")

col1, col2, col3, col4, col5 = st.columns(5)

with col1:
    st.metric(
        label=f"{confidence:.0%} {horizon}d VaR",
        value=f"${metrics['historical_var']:,.0f}",
        delta=f"{metrics['historical_var']/portfolio_value:.2%} of portfolio"
    )

with col2:
    st.metric(
        label=f"{confidence:.0%} CVaR (ES)",
        value=f"${metrics['historical_cvar']:,.0f}",
        delta=f"{metrics['historical_cvar']/portfolio_value:.2%} of portfolio"
    )

with col3:
    vol = stats["std_annual"]
    st.metric(
        label="Annualized Volatility",
        value=f"{vol:.1%}",
        delta="Historical"
    )

with col4:
    sharpe = (stats["mean_annual"] - 0.04) / stats["std_annual"]  # Assuming 4% risk-free
    st.metric(
        label="Sharpe Ratio (approx)",
        value=f"{sharpe:.2f}",
        delta="Excess return / vol"
    )

with col5:
    n_obs = len(returns)
    st.metric(
        label="Data Points",
        value=f"{n_obs:,}",
        delta=f"{(end_date - start_date).days // 365} years"
    )

st.divider()

# =============================================================================
# TABS
# =============================================================================
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📈 Market Overview",
    "⚠️ VaR Comparison", 
    "🎲 Monte Carlo",
    "🔁 Backtest",
    "💥 Stress Test"
])

# -----------------------------------------------------------------------------
# TAB 1: MARKET OVERVIEW
# -----------------------------------------------------------------------------
with tab1:
    st.header("Market Overview")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        # Price chart
        fig_price = go.Figure()
        fig_price.add_trace(go.Scatter(
            x=df.index, y=df["Adj Close"],
            mode="lines", name="S&P 500",
            line=dict(color=COLORS["blue"], width=1.5)
        ))
        fig_price.update_layout(
            title="S&P 500 Price",
            xaxis_title="Date", yaxis_title="Price ($)",
            height=350, **LAYOUT
        )
        st.plotly_chart(fig_price, use_container_width=True)
        
        # Rolling volatility
        rolling_vol = compute_rolling_volatility(df, window=21)
        fig_vol = go.Figure()
        fig_vol.add_trace(go.Scatter(
            x=rolling_vol.index, y=rolling_vol.values,
            mode="lines", name="21-day Rolling Vol",
            line=dict(color=COLORS["purple"], width=1.5),
            fill="tozeroy", fillcolor="rgba(155, 89, 182, 0.3)"
        ))
        fig_vol.add_hline(y=rolling_vol.mean(), line=dict(color=COLORS["orange"], dash="dash"),
                         annotation_text=f"Avg: {rolling_vol.mean():.1%}")
        fig_vol.update_layout(
            title="Rolling Volatility (Annualized)",
            xaxis_title="Date", yaxis_title="Volatility",
            yaxis_tickformat=".0%", height=300, **LAYOUT
        )
        st.plotly_chart(fig_vol, use_container_width=True)
    
    with col2:
        # Return distribution
        fig_dist = go.Figure()
        fig_dist.add_trace(go.Histogram(
            x=returns, nbinsx=80, name="Returns",
            marker_color=COLORS["blue"], opacity=0.7
        ))
        
        var_95_pct = -np.percentile(returns, 5)
        var_99_pct = -np.percentile(returns, 1)
        fig_dist.add_vline(x=-var_95_pct, line=dict(color=COLORS["green"], dash="dash"),
                          annotation_text="95% VaR")
        fig_dist.add_vline(x=-var_99_pct, line=dict(color=COLORS["red"], dash="dash"),
                          annotation_text="99% VaR")
        
        fig_dist.update_layout(
            title="Return Distribution",
            xaxis_title="Daily Log Return", yaxis_title="Count",
            height=350, **LAYOUT
        )
        st.plotly_chart(fig_dist, use_container_width=True)
        
        # Stats
        st.subheader("📊 Statistics")
        st.write(f"**Mean (daily):** {stats['mean_daily']*100:.4f}%")
        st.write(f"**Std (daily):** {stats['std_daily']*100:.4f}%")
        st.write(f"**Skewness:** {stats['skewness']:.3f}")
        st.write(f"**Kurtosis:** {stats['kurtosis']:.3f}")
        
        jb, pval, interp = test_normality(returns)
        if pval < 0.05:
            st.error(f"❌ Normality rejected (p={pval:.2e})")
        else:
            st.success(f"✅ Cannot reject normality (p={pval:.3f})")

# -----------------------------------------------------------------------------
# TAB 2: VAR COMPARISON
# -----------------------------------------------------------------------------
with tab2:
    st.header("VaR Method Comparison")
    
    # Compute all variants
    results = {
        "Historical": {
            "1d 95%": historical_var(returns, 0.95, 1, portfolio_value),
            "1d 99%": historical_var(returns, 0.99, 1, portfolio_value),
            "10d 99%": historical_var(returns, 0.99, 10, portfolio_value),
        },
        "Parametric": {
            "1d 95%": parametric_var(returns, 0.95, 1, portfolio_value),
            "1d 99%": parametric_var(returns, 0.99, 1, portfolio_value),
            "10d 99%": parametric_var(returns, 0.99, 10, portfolio_value),
        },
        "Monte Carlo": {
            "1d 95%": monte_carlo_var(returns, 0.95, 1, portfolio_value, n_sims, seed=42),
            "1d 99%": monte_carlo_var(returns, 0.99, 1, portfolio_value, n_sims, seed=42),
            "10d 99%": monte_carlo_var(returns, 0.99, 10, portfolio_value, n_sims, seed=42),
        },
    }
    
    # Metric cards
    col1, col2, col3 = st.columns(3)
    for i, (method, vals) in enumerate(results.items()):
        with [col1, col2, col3][i]:
            st.subheader(method)
            st.metric(f"1d 95% VaR", f"${vals['1d 95%']:,.0f}")
            st.metric(f"1d 99% VaR", f"${vals['1d 99%']:,.0f}")
            st.metric(f"10d 99% VaR", f"${vals['10d 99%']:,.0f}")
    
    # Bar chart
    methods = list(results.keys())
    metrics_list = ["1d 95%", "1d 99%", "10d 99%"]
    colors = [COLORS["green"], COLORS["blue"], COLORS["red"]]
    
    fig_comp = go.Figure()
    for j, metric in enumerate(metrics_list):
        values = [results[m][metric] for m in methods]
        fig_comp.add_trace(go.Bar(
            name=metric, x=methods, y=values,
            marker_color=colors[j],
            text=[f"${v:,.0f}" for v in values],
            textposition="outside"
        ))
    
    fig_comp.update_layout(
        title="VaR Comparison by Method",
        xaxis_title="Method", yaxis_title="VaR ($)",
        barmode="group", height=450, **LAYOUT
    )
    st.plotly_chart(fig_comp, use_container_width=True)

# -----------------------------------------------------------------------------
# TAB 3: MONTE CARLO
# -----------------------------------------------------------------------------
with tab3:
    st.header("Monte Carlo Simulation")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        # Simulate paths
        mu, sigma = np.mean(returns), np.std(returns)
        paths = simulate_gbm_paths(S0=100, mu=mu, sigma=sigma, T=horizon, n_sims=min(n_sims, 5000))
        
        # Plot paths
        fig_paths = go.Figure()
        n_show = min(100, paths.shape[0])
        for i in range(n_show):
            fig_paths.add_trace(go.Scatter(
                y=paths[i], mode="lines",
                line=dict(color=COLORS["blue"], width=0.5),
                opacity=0.2, showlegend=False, hoverinfo="skip"
            ))
        
        mean_path = paths.mean(axis=0)
        p5 = np.percentile(paths, 5, axis=0)
        p95 = np.percentile(paths, 95, axis=0)
        
        fig_paths.add_trace(go.Scatter(y=mean_path, mode="lines", name="Mean",
                                       line=dict(color=COLORS["orange"], width=3)))
        fig_paths.add_trace(go.Scatter(y=p95, mode="lines", name="95th %ile",
                                       line=dict(color=COLORS["green"], width=2, dash="dash")))
        fig_paths.add_trace(go.Scatter(y=p5, mode="lines", name="5th %ile",
                                       line=dict(color=COLORS["red"], width=2, dash="dash")))
        
        fig_paths.update_layout(
            title=f"GBM Simulation ({n_show} paths, {horizon}-day horizon)",
            xaxis_title="Day", yaxis_title="Normalized Price",
            height=400, **LAYOUT
        )
        st.plotly_chart(fig_paths, use_container_width=True)
    
    with col2:
        # Final P&L distribution
        final_returns = (paths[:, -1] / paths[:, 0]) - 1
        pnl = final_returns * portfolio_value
        
        fig_pnl = go.Figure()
        fig_pnl.add_trace(go.Histogram(
            x=pnl, nbinsx=50, name="P&L",
            marker_color=COLORS["blue"], opacity=0.7
        ))
        
        var_mc = np.percentile(-pnl, confidence * 100)
        cvar_mc = np.mean(-pnl[-pnl >= var_mc]) if any(-pnl >= var_mc) else var_mc
        
        fig_pnl.add_vline(x=-var_mc, line=dict(color=COLORS["green"], width=2),
                         annotation_text=f"VaR: ${var_mc:,.0f}")
        fig_pnl.add_vline(x=-cvar_mc, line=dict(color=COLORS["red"], width=2),
                         annotation_text=f"CVaR: ${cvar_mc:,.0f}")
        
        fig_pnl.update_layout(
            title=f"{horizon}-Day P&L Distribution",
            xaxis_title="P&L ($)", yaxis_title="Count",
            height=400, **LAYOUT
        )
        st.plotly_chart(fig_pnl, use_container_width=True)
    
    # MC statistics
    st.subheader("📊 Simulation Statistics")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Mean P&L", f"${pnl.mean():,.0f}")
    col2.metric("Std P&L", f"${pnl.std():,.0f}")
    col3.metric(f"{confidence:.0%} VaR", f"${var_mc:,.0f}")
    col4.metric(f"{confidence:.0%} CVaR", f"${cvar_mc:,.0f}")

# -----------------------------------------------------------------------------
# TAB 4: BACKTEST
# -----------------------------------------------------------------------------
with tab4:
    st.header("VaR Backtest")
    
    # Rolling VaR
    window = 252
    var_series = np.array([
        historical_var(returns[max(0,i-window):i], confidence, portfolio_value=1.0)
        if i >= window else np.nan
        for i in range(len(returns))
    ])
    
    returns_test = returns[window:]
    var_test = var_series[window:]
    
    n_violations, violation_mask = count_violations(returns_test, var_test)
    n_obs = len(returns_test)
    
    # Backtest chart
    dates = df.index[window+1:]  # +1 for NaN from dropna
    
    fig_bt = go.Figure()
    fig_bt.add_trace(go.Scatter(
        x=dates, y=returns_test, mode="lines", name="Returns",
        line=dict(color=COLORS["blue"], width=1)
    ))
    fig_bt.add_trace(go.Scatter(
        x=dates, y=-var_test, mode="lines", name="VaR Threshold",
        line=dict(color=COLORS["orange"], width=2)
    ))
    
    # Violation markers
    violation_dates = dates[violation_mask]
    violation_returns = returns_test[violation_mask]
    fig_bt.add_trace(go.Scatter(
        x=violation_dates, y=violation_returns, mode="markers",
        name=f"Violations ({n_violations})",
        marker=dict(color=COLORS["red"], size=8, symbol="x")
    ))
    
    fig_bt.add_hline(y=0, line=dict(color=COLORS["text"], width=1, dash="dot"))
    fig_bt.update_layout(
        title=f"Backtest: {confidence:.0%} VaR with {n_violations} Violations",
        xaxis_title="Date", yaxis_title="Return",
        height=450, **LAYOUT
    )
    st.plotly_chart(fig_bt, use_container_width=True)
    
    # Kupiec test and traffic light
    col1, col2, col3 = st.columns(3)
    
    kupiec = kupiec_pof_test(n_violations, n_obs, confidence)
    zone = traffic_light(n_violations, n_obs, confidence)
    
    with col1:
        st.subheader("📊 Kupiec POF Test")
        st.write(f"**Observed violations:** {n_violations}")
        st.write(f"**Expected:** {kupiec['expected_violations']:.1f}")
        st.write(f"**LR statistic:** {kupiec['LR_stat']:.4f}")
        st.write(f"**p-value:** {kupiec['p_value']:.4f}")
        if kupiec["result"] == "PASS":
            st.success(f"✅ Test: {kupiec['result']}")
        else:
            st.error(f"❌ Test: {kupiec['result']}")
    
    with col2:
        st.subheader("🚦 Traffic Light")
        badge_class = {"Green": "green-badge", "Yellow": "yellow-badge", "Red": "red-badge"}[zone]
        st.markdown(f'<span class="{badge_class}">{zone}</span>', unsafe_allow_html=True)
        st.write("")
        st.write(f"**Violation rate:** {n_violations/n_obs:.2%}")
        st.write(f"**Expected rate:** {1-confidence:.2%}")
    
    with col3:
        st.subheader("📈 Summary")
        st.write(f"**Observations:** {n_obs:,}")
        st.write(f"**Window:** {window} days")
        st.write(f"**Period:** {dates.min().strftime('%Y-%m-%d')} to {dates.max().strftime('%Y-%m-%d')}")

# -----------------------------------------------------------------------------
# TAB 5: STRESS TEST
# -----------------------------------------------------------------------------
with tab5:
    st.header("Stress Testing")
    
    # Load longer history for stress test
    try:
        df_long = load_data("2005-01-01", str(end_date))
        returns_long = df_long["log_return"].dropna()
        stress_df = stress_test(returns_long, scenarios=None, portfolio_value=portfolio_value)
        
        # Scenario table
        st.subheader("📋 Scenario Analysis")
        display_df = stress_df[["scenario", "period", "max_daily_loss", "var_prediction", 
                                "gap_multiple", "cumulative_loss", "volatility"]].copy()
        display_df.columns = ["Scenario", "Period", "Max Daily Loss", "VaR Prediction",
                              "Gap (x worse)", "Max Drawdown", "Crisis Vol"]
        
        display_df["Max Daily Loss"] = display_df["Max Daily Loss"].apply(lambda x: f"${x:,.0f}")
        display_df["VaR Prediction"] = display_df["VaR Prediction"].apply(lambda x: f"${x:,.0f}")
        display_df["Gap (x worse)"] = display_df["Gap (x worse)"].apply(lambda x: f"{x:.1f}x")
        display_df["Max Drawdown"] = display_df["Max Drawdown"].apply(lambda x: f"${x:,.0f}")
        display_df["Crisis Vol"] = display_df["Crisis Vol"].apply(lambda x: f"{x:.1%}")
        
        st.dataframe(display_df, use_container_width=True, hide_index=True)
        
        # Gap analysis chart
        fig_stress = go.Figure()
        scenarios = stress_df["scenario"].tolist()
        
        fig_stress.add_trace(go.Bar(
            name="VaR Prediction", x=scenarios, y=stress_df["var_prediction"],
            marker_color=COLORS["green"],
            text=[f"${v:,.0f}" for v in stress_df["var_prediction"]],
            textposition="outside"
        ))
        fig_stress.add_trace(go.Bar(
            name="Actual Max Loss", x=scenarios, y=stress_df["max_daily_loss"],
            marker_color=COLORS["red"],
            text=[f"${v:,.0f}" for v in stress_df["max_daily_loss"]],
            textposition="outside"
        ))
        
        fig_stress.update_layout(
            title="VaR Prediction vs Actual Crisis Loss",
            xaxis_title="Scenario", yaxis_title="Loss ($)",
            barmode="group", height=450, **LAYOUT
        )
        st.plotly_chart(fig_stress, use_container_width=True)
        
        # Key insight
        avg_gap = stress_df["gap_multiple"].mean()
        st.warning(f"""
        ⚠️ **Key Insight:** On average, actual crisis losses were **{avg_gap:.1f}x worse** than VaR predicted.
        This demonstrates why stress testing is essential in addition to VaR.
        """)
        
    except Exception as e:
        st.error(f"Error in stress test: {e}")
        st.info("Ensure data covers crisis periods (2008, 2020, 2022)")

# =============================================================================
# FOOTER
# =============================================================================
st.divider()
st.caption("VaR S&P 500 Dashboard | Built with Streamlit & Plotly | Data: Yahoo Finance")
