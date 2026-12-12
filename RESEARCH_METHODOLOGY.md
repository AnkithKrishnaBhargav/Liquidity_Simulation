# Liquidity Lab — Research Methodology & Econometric Framework

## 1. Research Objective & Scientific Problem

The central scientific question investigated by Liquidity Lab is:
> **How do the interactions between market maker population density ($N_{\text{MM}}$), endogenous correlated quote withdrawal, inventory constraints, and directional order-flow shocks trigger non-linear liquidity collapse in electronic limit order markets?**

Unlike simplified stylized models, Liquidity Lab models market ecology endogenously using an authoritative C++ limit order book with heterogeneous agent archetypes:
1. **Market Makers:** Provide two-sided passive liquidity using Avellaneda-Stoikov inventory-damped quote ladders.
2. **Noise Traders:** Submit uncoordinated market and limit orders following Poisson arrival processes.
3. **Momentum Traders:** Detect directional price trends and execute aggressive market orders that amplify imbalances.
4. **Liquidity Traders:** Execute exogenous demand for immediacy (cash-in / cash-out).
5. **Institutional Distress Sellers:** Execute massive liquidation tranches during crisis events.

---

## 2. Experimental Crisis Regimes

The simulation implements 5 strictly controlled, reproducible experimental scenarios:

| Scenario Code | Regime Name | Mechanism & Dynamics |
|:---:|:---|:---|
| **-1** | `BASELINE` | Calm market equilibrium. Continuous quoting, unshocked order flow, stable spreads ($\approx \$0.07 - \$0.08$). |
| **0** | `SELL_SHOCK` | Sudden institutional block sell order exhausting top-of-book bid depth. |
| **1** | `LIQUIDITY_FREEZE` | Endogenous withdrawal of quotes by market makers responding to elevated risk. |
| **2** | `VOLATILITY_SPIKE` | Exogenous volatility jump widening spreads and triggering risk-averse quote retraction. |
| **3** | `MARKET_PANIC` | Compound crisis coupling institutional distress selling with simultaneous market maker withdrawal. |

---

## 3. Microstructure Econometric Formulations

### 3.1 Order Flow Imbalance (OFI)
Measures the directional net buying/selling pressure exerted by limit and market orders across ticks:
$$\text{OFI}_t = \frac{\text{Depth}_{\text{Bid}, t}^{\text{top5}} - \text{Depth}_{\text{Ask}, t}^{\text{top5}}}{\max(1, \text{Depth}_{\text{Bid}, t}^{\text{top5}} + \text{Depth}_{\text{Ask}, t}^{\text{top5}})} \in [-1.0, 1.0]$$

### 3.2 Kyle's Lambda ($\lambda$)
Measures adverse selection and price impact per unit of signed order flow:
$$\Delta P_t = \alpha + \lambda \cdot Q_t + \varepsilon_t$$
where $\Delta P_t = P_t - P_{t-1}$ is the mid-price change and $Q_t$ is the signed order volume. Estimated via Ordinary Least Squares (OLS) with standard error and 95% confidence intervals.

### 3.3 Amihud (2002) Illiquidity Ratio
Measures price response per dollar of transaction volume:
$$\text{ILLIQ} = \frac{1}{T} \sum_{t=1}^T \frac{|R_t|}{\text{DollarVolume}_t}$$
where $R_t = \frac{P_t - P_{t-1}}{P_{t-1}}$ is the tick return.

### 3.4 Volume-Synchronized Probability of Toxicity (VPIN)
Implements Easley, Lopez de Prado, and O'Hara (2012):
$$\text{VPIN} = \frac{\sum_{\tau=1}^N |V_\tau^B - V_\tau^S|}{N \cdot V}$$
Volume is discretized into constant-sized volume buckets $V$. Buy volume $V_\tau^B$ and sell volume $V_\tau^S$ are determined via tick classification.

### 3.5 Tail Risk: Value-at-Risk (VaR) & Conditional VaR (CVaR)
Computed on empirical tick log-returns $r_t = \ln(P_t / P_{t-1})$:
$$\text{VaR}_\alpha = -F_R^{-1}(1 - \alpha)$$
$$\text{CVaR}_\alpha = \mathbb{E}[-R \mid R \le -\text{VaR}_\alpha]$$
Evaluated at $\alpha = 0.95$ and $\alpha = 0.99$.

### 3.6 Early Warning: Critical Slowing Down (CSD)
Detects approaching tipping points prior to liquidity collapse:
- **Lag-1 Autocorrelation AR(1):** Tendency of recovery from minor perturbations to slow down as resilience degrades:
  $$\rho_1 = \frac{\sum_{t=2}^W (X_t - \mu)(X_{t-1} - \mu)}{\sum_{t=1}^W (X_t - \mu)^2}$$
- **Variance Amplification:** Order-book depth and spread variance elevate prior to phase transitions.

---

## 4. Separation of Price Recovery vs True Liquidity Recovery

A key scientific discovery implemented in `RecoveryAnalyzer` is the distinction between **Superficial Price Rebound** and **Authentic Order-Book Replenishment**:

```
Pre-Shock Equilibrium (Spread = S_0, CLI = CLI_0)
         |
         v
     [SHOCK AT T_0]
         |
         v
   Depth Evaporates -> Spread Blowout -> Flash Crash
         |
         +---------------------------------------+
         |                                       |
         v                                       v
Mid-Price Rebounds quickly               Liquidity replenishment lags
   (P_t >= 0.98 * P_0)                     (Spread <= 1.5 * S_0, Depth restored)
         |                                       |
       T_price                                 T_liq
         |                                       |
         +-------------------+-------------------+
                             |
                             v
               RECOVERY DIVERGENCE GAP
                 Delta = T_liq - T_price
                 ("Phantom Recovery")
```

### The "Phantom Recovery" Metric:
The **Recovery Divergence Gap** is defined as:
$$\Delta_{\text{recovery}} = T_{\text{liquidity}} - T_{\text{price}}$$
In volatile crises like `MARKET_PANIC`, $\Delta_{\text{recovery}}$ can exceed **50 to 100 ticks**, proving that prices appear to have normalized while the market remains dangerously fragile and susceptible to immediate secondary flash crashes.

---

## 5. Statistical Rigor & Uncertainty Estimation

1. **Wilson Score Confidence Intervals:**
   - Used for binomial proportions (e.g. collapse probability $k/n$).
   - Avoids normal approximation failures near boundaries ($p = 0$ or $p = 1$).
   $$p_{\text{center}} = \frac{\hat{p} + \frac{z^2}{2n}}{1 + \frac{z^2}{n}}, \quad \text{Margin} = \frac{z}{1 + \frac{z^2}{n}} \sqrt{\frac{\hat{p}(1 - \hat{p})}{n} + \frac{z^2}{4n^2}}$$
2. **Empirical Bootstrap Confidence Intervals:**
   - Non-parametric bootstrapping (1,000 resamples with replacement) to estimate 95% confidence intervals for recovery duration, divergence gaps, and Kyle's lambda.
3. **Deterministic Master Seeds:**
   - Every episode is indexed with unique deterministic seeds derived via SHA-256 (`DeterministicRNGStream`), ensuring 100% exact reproduction across all runs.
