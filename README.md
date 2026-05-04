# 📊 Value at Risk (VaR) Analysis — S&P 500

> **A production-quality risk management project implementing three VaR methodologies with full mathematical derivations, interactive dashboard, and regulatory backtesting — built to demonstrate quantitative finance expertise for risk/quant roles.**

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B.svg)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

---

## 📑 Table of Contents

- [What is VaR?](#-what-is-var)
- [The Three Methods](#-the-three-methods)
- [Project Structure](#-project-structure)
- [Installation](#-installation)
- [Usage](#-usage)
- [Key Results](#-key-results)
- [Mathematical Background](#-mathematical-background)
- [Interview Q&A](#-interview-qa)
- [License](#-license)

---

## 💡 What is VaR?

**Value at Risk (VaR)** answers one simple question:

> *"What's the maximum I can lose with X% confidence over N days?"*

For example, a **95% 1-day VaR of $20,000** means:
- With 95% confidence, you won't lose more than $20,000 tomorrow
- There's a 5% chance of losing more than $20,000

VaR is the industry standard for market risk measurement, mandated by Basel II/III regulations for banks worldwide.

---

## 🔬 The Three Methods

| Method | How It Works | Best For | Limitation |
|--------|--------------|----------|------------|
| **Historical** | Uses actual past returns — no assumptions | Simple portfolios, quick estimates | Assumes past = future |
| **Parametric** | Assumes returns follow a bell curve (Normal) | Fast calculations, derivatives | Ignores fat tails |
| **Monte Carlo** | Simulates thousands of random scenarios | Complex portfolios, exotic options | Computationally expensive |

### When to Use Each?

- **Historical VaR**: Your go-to for daily risk reports. Fast, intuitive, no math PhD required.
- **Parametric VaR**: When you need analytical solutions (e.g., Greeks-based VaR for options).
- **Monte Carlo VaR**: For structured products, path-dependent options, or when you need full distribution.

---

## 📁 Project Structure

```
var_sp500/
│
├── README.md                    # This file
├── requirements.txt             # Python dependencies
│
├── notebooks/
│   └── VaR_full_analysis.ipynb  # Master notebook with theory + code + charts
│
├── src/
│   ├── data/
│   │   └── loader.py            # Fetch S&P 500 data via yfinance
│   ├── var/
│   │   ├── historical.py        # Historical VaR implementation
│   │   ├── parametric.py        # Parametric (Gaussian) VaR
│   │   └── montecarlo.py        # Monte Carlo VaR with GBM
│   ├── risk/
│   │   ├── backtest.py          # Kupiec test, traffic light system
│   │   └── stress.py            # Stress testing (2008, COVID, etc.)
│   └── utils/
│       └── plots.py             # Reusable Plotly visualizations
│
└── app/
    └── dashboard.py             # Streamlit interactive dashboard
```

---

## 🚀 Installation

### Prerequisites
- Python 3.10 or higher
- pip package manager

### Setup

```bash
# Clone the repository
git clone https://github.com/AntoineCawet/VaR_S-P_500.git
cd VaR_S&P_500

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Dependencies
- `yfinance` — S&P 500 data
- `pandas`, `numpy` — Data manipulation
- `scipy` — Statistical tests
- `plotly` — Interactive charts
- `streamlit` — Dashboard

---

## 🎮 Usage

### Option 1: Jupyter Notebook (Full Analysis)

```bash
cd notebooks
jupyter notebook VaR_full_analysis.ipynb
```

The notebook contains:
- Complete theory with LaTeX formulas
- Step-by-step code with explanations
- Interactive visualizations
- Interview-ready insights

### Option 2: Streamlit Dashboard (Interactive)

```bash
streamlit run app/dashboard.py
```

Then open http://localhost:8501 in your browser.

Dashboard features:
- Date range and confidence level selectors
- Real-time VaR calculations
- Monte Carlo simulation visualization
- Backtest results with traffic light
- Stress test scenario analysis

### Option 3: Python API

```python
from src.data.loader import fetch_sp500
from src.var.historical import historical_var, historical_cvar
from src.var.parametric import parametric_var
from src.var.montecarlo import monte_carlo_var

# Load data
df = fetch_sp500("2020-01-01", "2026-05-02")
returns = df["log_return"].dropna()

# Calculate VaR ($1M portfolio, 95% confidence)
var_hist = historical_var(returns, confidence=0.95, portfolio_value=1_000_000)
var_param = parametric_var(returns, confidence=0.95, portfolio_value=1_000_000)
var_mc = monte_carlo_var(returns, confidence=0.95, portfolio_value=1_000_000, n_sims=10000)

print(f"Historical VaR: ${var_hist:,.0f}")
print(f"Parametric VaR: ${var_param:,.0f}")
print(f"Monte Carlo VaR: ${var_mc:,.0f}")
```

---

## 📈 Key Results

### VaR Comparison ($1M Portfolio)

| Method | 1-Day 95% VaR | 1-Day 99% VaR | 10-Day 99% VaR |
|--------|---------------|---------------|----------------|
| Historical | $20,686 | $41,166 | $130,178 |
| Parametric | $23,572 | $33,495 | $105,920 |
| Monte Carlo | $23,564 | $33,844 | $105,156 |

### Stress Test Results

| Scenario | VaR Prediction | Actual Loss | Gap |
|----------|----------------|-------------|-----|
| 2008 GFC | $23,449 | $94,695 | **4.0x** |
| 2020 COVID | $12,142 | $127,652 | **10.5x** |
| 2022 Rate Shock | $13,108 | $44,199 | **3.4x** |

> ⚠️ **Key Insight**: VaR underestimated crisis losses by 3-10x. This is why regulators require stress testing alongside VaR.

## 📐 Mathematical Background

### Historical VaR

No distributional assumption. Simply take the empirical quantile:

```
VaR_α = -Quantile_{1-α}(r₁, r₂, ..., rₜ)
```

For 95% VaR: negative of the 5th percentile of returns.

### Parametric VaR

Assumes returns ~ N(μ, σ²). Derived from the loss distribution:

```
VaR_α = -(μ - z_α · σ) · P
```

Where:
- `z_α = Φ⁻¹(α)` (inverse normal CDF)
- `z₀.₉₅ = 1.645`, `z₀.₉₉ = 2.326`

### Monte Carlo VaR

Simulate price paths using Geometric Brownian Motion:

```
S(T) = S(0) · exp[(μ - σ²/2)T + σ√T · Z]
```

Where Z ~ N(0,1). The `-σ²/2` is the **Itô correction** from stochastic calculus.

### Multi-Day Scaling (√T Rule)

```
VaR_N = VaR_1 · √N
```

**Proof**: If returns are i.i.d. with variance σ²:
- Var(Σrᵢ) = N·σ²
- σ_N = √N · σ₁
- Since VaR ∝ σ, we get √N scaling

### Expected Shortfall (CVaR)

```
ES_α = E[Loss | Loss > VaR_α]
```

For Normal distribution:
```
ES_α = (-μ + σ · φ(z_α)/(1-α)) · P
```

Where φ is the standard normal PDF.

### Kupiec Backtest (LR Statistic)

```
LR_POF = -2·ln[L(p₀)/L(p̂)] ~ χ²(1)
```

Where p₀ = 1-α (expected violation rate) and p̂ = x/T (observed rate).

---

## 🎤 Interview Q&A

### Q1: Why do quants use log returns instead of simple returns?

**Answer**: Four reasons:
1. **Time additivity**: Multi-period log return = sum of single-period returns
2. **Symmetry**: +5% then -5% equals 0%, not -0.25%
3. **Normality**: Sum of log returns → Normal by CLT
4. **√T scaling**: Enables the Basel square-root-of-time rule for VaR

### Q2: When does parametric VaR fail?

**Answer**: Three main cases:
1. **Fat tails**: Real returns have excess kurtosis (~10-15 vs 3 for Normal), so extreme events are more likely than the model predicts
2. **Negative skewness**: Markets crash faster than they rally
3. **Volatility clustering**: σ is not constant — it spikes in crises (GARCH effects)

### Q3: What is the Itô correction and why does it matter?

**Answer**: The Itô correction is the `-σ²/2` term in the GBM solution. It arises because:
- In stochastic calculus, `(dW)² = dt`, not zero
- When applying Itô's Lemma to `ln(S)`, this creates a drift adjustment
- Without it, `E[S(T)]` would be wrong (overestimated)
- It's the mathematical reason why the "drift" of log-prices differs from the drift of prices

### Q4: Why is Expected Shortfall (ES) preferred over VaR by regulators?

**Answer**: 
1. **ES is coherent**: It satisfies sub-additivity: `ES(A+B) ≤ ES(A) + ES(B)`. VaR can violate this — diversification might appear to increase risk!
2. **Tail awareness**: VaR only tells you the threshold; ES tells you the average loss when things go wrong
3. **Basel III/FRTB**: Regulators replaced 99% VaR with 97.5% ES for market risk capital

### Q5: What does it mean if your VaR model has too few violations?

**Answer**: The model is **too conservative**:
- You're overestimating risk
- The bank holds excess capital → opportunity cost
- Regulators may question the calibration
- Example: 0 violations in 250 days for 95% VaR? Expected is ~12.5 — something's wrong

A good VaR model should have violations **close to the expected rate**, not zero.

---

## 📄 License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

---

## 🙏 Acknowledgments

- [yfinance](https://github.com/ranaroussi/yfinance) for market data
- Basel Committee on Banking Supervision for regulatory framework
- Hull, J.C. "Options, Futures, and Other Derivatives" for theoretical foundations

---

*Built with ❤️ for quant/risk interviews*
