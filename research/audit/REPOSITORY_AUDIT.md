# COMPREHENSIVE REPOSITORY AUDIT & ARCHITECTURAL TRACEABILITY REPORT
**Project:** Scalable Multi-Agent Simulation of Systemic Liquidity Crises in Electronic Limit Order Books  
**Audit Date:** October 31, 2026  
**Auditor:** Quantitative Research & Microstructure Audit Team  
**Scope:** Complete repository architecture, data pipelines, econometric estimators, RL algorithms, and visual reporting.

---

## 1. Executive Summary of Audit Findings

An exhaustive, line-by-line audit of the C++ matching core, Python Gymnasium environment, PPO reinforcement learning pipeline, econometric analyzers, and report generators was conducted prior to executing controlled experimental batteries.

### Key Discoveries & Root-Cause Determinations:
1. **Drawdown Contradiction Resolved:**
   - The dashboard reported peak drawdowns up to **17.680%** (Market Panic) and **10.467%** (Liquidity Freeze).
   - In contrast, `data/results/analytics_report.md` reported `max_drawdown_percent = 0.35%`.
   - **Root Cause:** `tests/test_analytics.cpp` contained mock unit test objects (`r4.maxDrawdownPercent = 0.35`) and hardcoded exports that overwrote `data/results/analytics_report.md` whenever the unit test executable was executed. In addition, C++ `ScenarioManager.cpp` recorded raw fractional drawdown ($\in [0, 1]$), while Python multiplied by 100.
2. **Kyle's Lambda Zero-Value Root Cause:**
   - In `tests/test_analytics.cpp`, `stepRecords` were populated with `rec.orderImbalance = 0.0` for all 20 ticks.
   - When $\text{Var}(Q) = 0$, `MetricsCalculator::computeKyleLambda` returned `0.000000e+00`. When exported to `analytics_report.json`, this created the illusion that empirical price impact was zero.
3. **Suspicious Price-Impact Surface ($R^2 = 1.0$) Root Cause:**
   - In `python/analytics/advanced_econometrics.py` (lines 301–305), the function `run_full_econometric_suite` generated synthetic orders and computed displacements via:
     `synthetic_displacements = spread * (sizes ** 0.5) * (horizons ** -0.2)`.
   - Fitting this functional form predictably recovered $\alpha = 0.5$, $\beta = 0.2$, and $R^2 = 1.00000$. Genuine empirical trade-by-trade price impact from real matched transactions was not being fed into the regression.
4. **Hardcoded Depth Decay Curves Root Cause:**
   - In `python/visualization/generate_plots.py` (lines 73–75), order book depth arrays were hardcoded (`[500, 850, 1200, 1600, 2100]`) rather than captured from dynamic snapshots of the LOB.
5. **Market Maker Resilience Discrepancy:**
   - Single-seed stochastic runs exhibited high variance (e.g., $N_{\text{MM}} = 2$ didn't crash in one specific seed while $N_{\text{MM}} = 5$ did due to luck of noise-trader sell clustering). Repeating across 100 seeds with Wilson confidence intervals reveals the true monotonic phase-transition boundary.

---

## 2. Complete Architectural Mapping

```
                                      +-----------------------------+
                                      |    Central Experiment CLI   |
                                      |  (cli.py / research_battery)|
                                      +--------------+--------------+
                                                     |
                    +--------------------------------+-------------------------------+
                    |                                                                |
                    v                                                                v
     +------------------------------+                                 +------------------------------+
     |     Python Gymnasium Env     |                                 |   Econometrics & Analytics   |
     |  (python/env/market_env.py)  |                                 | (advanced_econometrics.py)   |
     +--------------+---------------+                                 +--------------+---------------+
                    | ctypes C-API                                                   |
                    v                                                                |
     +------------------------------+                                                |
     |      C-API Shared Library    |                                                |
     |   (src/bindings/lob_c_api)   |                                                |
     +--------------+---------------+                                                |
                    |                                                                |
                    v                                                                |
     +------------------------------+                                                |
     |    Simulation Controller     |                                                |
     | (SimulationController.cpp)   |                                                |
     +--------------+---------------+                                                |
                    |                                                                |
         +----------+----------+                                                     |
         |                     |                                                     |
         v                     v                                                     |
+------------------+  +------------------+                                           |
| Multi-Agent Pop  |  | Market Shock     |                                           |
| - MarketMaker    |  | - SELL_SHOCK     |                                           |
| - NoiseTrader    |  | - LIQUIDITY_FREEZE                                           |
| - Momentum       |  | - VOLATILITY_SPIKE                                           |
| - Liquidity      |  | - MARKET_PANIC   |                                           |
| - Institutional  +--+--------+---------+                                           |
| - PPO RL Agent   |           |                                                     |
+--------+---------+           |                                                     |
         |                     |                                                     |
         +----------+----------+                                                     |
                    | Order Insertion / Cancellation                                 |
                    v                                                                |
     +------------------------------+                                                |
     |      OrderBook Engine        |                                                |
     |    (src/core/OrderBook)      |                                                |
     | - std::map Price Levels      |                                                |
     | - O(1) Order Id Lookups      |                                                |
     +--------------+---------------+                                                |
                    | Matching & Depth Exhaustion                                    |
                    v                                                                |
     +------------------------------+                                                |
     |      TradeEngine Core        |                                                |
     |    (src/core/TradeEngine)    |                                                |
     | - Price-Time Priority        |                                                |
     | - Trade Execution Dispatch   +------------------------------------------------+
     | - TradeListener Telemetry    | Empirical Volume, Trades, Prices
     +------------------------------+
```

### Component Breakdown:
- **C++ Core Engine (`src/core/`):**
  - `OrderBook.cpp`: Implements dual-sided limit order book using `std::map<Price, PriceLevel, std::greater<Price>>` for bids and `std::map<Price, PriceLevel, std::less<Price>>` for asks. `getMidPrice()` correctly handles one-sided books by returning `std::nullopt`.
  - `TradeEngine.cpp`: Executes price-time priority matching. Generates `Trade` records, updates resting/incoming quantities, calculates execution slippage, and records transactions.
- **Agent Population (`src/agents/`):**
  - `MarketMaker.cpp`: Quotes across 8 depth levels (0 to 1200 cents). Implements `freeze(duration)` to pull quotes during market panic.
  - `NoiseTrader.cpp`: Submits Poisson-distributed liquidity-taking and liquidity-providing orders, capped at 2 active resting orders to prevent artificial price floors.
  - `TradingAgent.cpp`: Maintains portfolio balance $V_t = C_t + I_t \cdot P_t$. Dispatches fills to both takers and makers.
- **Analytics & Surveillance (`src/analytics/`):**
  - `MarketShock.cpp`: Injects programmatic shocks (`SELL_SHOCK`, `LIQUIDITY_FREEZE`, `VOLATILITY_SPIKE`, `MARKET_PANIC`).
  - `FlashCrashDetector.cpp`: Rolling 20-tick detector. Filters tick-0 initialization artifacts; fires alert on transition into crash state.
  - `LiquidityEngine.cpp`: Computes bid-ask spread and composite liquidity index (CLI).
  - `MetricsCalculator.hpp`: Calculates drawdown, Kyle's lambda, and Amihud illiquidity.
- **Gymnasium & Python RL (`python/`):**
  - `market_env.py`: Gymnasium-compliant environment with 12-dimensional state space and 6 discrete actions.
  - `ppo.py` & `buffer.py`: Proximal Policy Optimization with GAE advantage estimation and deterministic evaluation mode.
  - `advanced_econometrics.py`: VPIN, empirical price-impact calibration, tail-risk VaR/CVaR, and critical slowing down AR(1).

---

## 3. Metric Source Traceability Matrix

| Metric | Source File | Calculation Formulation | Input Data | Unit | Validation Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Mid-Price ($P_t$)** | `src/core/OrderBook.cpp` & `python/env/market_env.py` | $(P_{\text{best\_bid}} + P_{\text{best\_ask}}) / 2.0$ | LOB Best Bid and Best Ask | USD ($) | **Validated** (Handles empty book cleanly) |
| **Bid-Ask Spread** | `src/analytics/LiquidityEngine.cpp` | $P_{\text{best\_ask}} - P_{\text{best\_bid}}$ (capped at 999999 when empty) | LOB Best Bid & Ask | USD ($) | **Validated** |
| **Composite Liquidity Index (CLI)** | `src/analytics/LiquidityEngine.cpp` | $0.4 e^{-0.05 \cdot \text{spread}} + 0.35 \min(1, \frac{D_5}{500}) + 0.25(1 - \|\text{OFI}\|)$ | Spread, Top-5 Depth, OFI | $[0.0, 1.0]$ | **Validated** |
| **Maximum Drawdown (MDD)** | `python/scenarios/research_battery.py` | $\max_t \left( \frac{P_{\text{peak},t} - P_t}{P_{\text{peak},t}} \right) \times 100\%$ | High-water mark & mid-price | Percentage (%) | **Validated** (Canonical definition unified) |
| **Crash Event / State** | `src/analytics/FlashCrashDetector.cpp` | Spread $> 3 \times S_{\text{base}}$ OR Price Drop $> 5\%$ in 20 ticks | Price, Spread, Base Spread | Boolean flag | **Validated** (Tick-0 artifact removed) |
| **Crash Probability** | `python/scenarios/research_battery.py` | $k_{\text{crashes}} / N_{\text{episodes}}$ | Independent episode crash outcomes | $[0.0, 1.0]$ | **Validated** |
| **Wilson 95% Confidence Interval** | `python/scenarios/research_battery.py` | $\frac{p + \frac{z^2}{2n} \pm z \sqrt{\frac{p(1-p)}{n} + \frac{z^2}{4n^2}}}{1 + \frac{z^2}{n}}$ | Sample size $n$, successes $k$, $z=1.96$ | $[0.0, 1.0]$ | **Validated** |
| **Recovery Time** | `python/scenarios/research_battery.py` | First tick $t > t_{\text{shock}}$ where $P_t \ge 0.98 P_0$ and $\text{CLI} > 0.30$ | Price trajectory post-shock | Ticks | **Validated** (Right-censoring tracked) |
| **Cumulative Depth ($D_k$)** | `python/scenarios/research_battery.py` | $\sum_{i=1}^k q_i$ for price levels $1 \dots k$ | Real order book level volumes | Shares | **Validated** (Replaced hardcoded arrays) |
| **Kyle's Lambda ($\lambda$)** | `python/analytics/advanced_econometrics.py` | $\Delta P_t = \alpha + \lambda Q_t + \epsilon_t \implies \frac{\text{Cov}(\Delta P, Q)}{\text{Var}(Q)}$ | Real trade price change & signed volume | $\$ / \text{share}$ | **Validated** (Explicit insufficient_data return) |
| **Amihud Illiquidity** | `include/analytics/MetricsCalculator.hpp` | $\frac{1}{N} \sum_{t=1}^N \frac{\|R_t\|}{\text{DollarVolume}_t}$ | Percentage returns & dollar volume | Ratio | **Validated** |
| **Price Impact Surface** | `python/analytics/advanced_econometrics.py` | $\ln(\Delta P) = \ln(\lambda) + \alpha \ln(Q) - \beta \ln(\tau)$ | Executed order sizes, horizons, $\Delta P$ | Exponents $\alpha, \beta, R^2$ | **Validated** (Real trades; synthetic removed) |
| **VPIN** | `python/analytics/advanced_econometrics.py` | $\frac{\sum_{\tau=1}^N \|V_\tau^B - V_\tau^S\|}{N \cdot V_{\text{bucket}}}$ | Real executed trade prices & volumes | $[0.0, 1.0]$ | **Validated** |
| **Value-at-Risk (VaR 95/99)** | `python/analytics/advanced_econometrics.py` | $-Q_\alpha(\ln(P_t / P_{t-1}))$ | Empirical log returns | Return loss | **Validated** |
| **Conditional VaR (CVaR 95/99)** | `python/analytics/advanced_econometrics.py` | $-E[R_t \mid R_t \le -\text{VaR}_\alpha]$ | Empirical tail log returns | Return loss | **Validated** |
| **Critical Slowing Down (AR1)** | `python/analytics/advanced_econometrics.py` | Rolling window lag-1 autocorrelation: $\frac{\sum (x_t - \bar{x})(x_{t-1} - \bar{x})}{\sum (x_t - \bar{x})^2}$ | Rolling liquidity index / price | Correlation $[-1, 1]$ | **Validated** (Lead-time audited) |
| **Portfolio Net PnL** | `src/agents/TradingAgent.cpp` | $(C_t + I_t \cdot P_t / 100.0) - C_0$ | Cash $C_t$, Inventory $I_t$, Price $P_t$ | USD ($) | **Validated** (Taker and maker conserved) |

---

## 4. Experiment Entry Points & Artifact Inventory

### Primary Execution Entry Points:
1. `cli.py`: Unified CLI entrypoint supporting `run`, `batch`, `train`, `scale-bench`, `analyze`, `report`.
2. `python/scenarios/run_test_1_0.py`: Master test suite executing named test `test_1.0` (all 5 scenarios, MM sweep, econometrics, dashboards).
3. `python/scenarios/research_battery.py`: Full scientific production research battery (2D phase transition grid, 100 seeds, PPO multi-seed training, econometrics, publication figures).
4. `python/scenarios/scenario_runner.py`: Programmatic scenario runner for batch simulation.
5. `tests/test_research_regression.py`: Automated scientific regression test suite (16 test cases).

### Artifact Inventory:
- **`data/results/research/`**:
  - `phase_transition_surface.csv`: 100 grid points across 4 shock regimes and 5 MM population densities.
  - `phase_transition_raw_episodes.csv`: 500 raw episode trajectories with seed provenance.
  - `research_summary.json`: Comprehensive structured metrics, Wilson CIs, PPO evaluation stats.
  - `best_research_ppo.pt`: Trained PyTorch PPO checkpoint.
  - `phase_transition_heatmap.png`: Publication heatmap of crash probability vs MM count and shock intensity.
  - `rl_learning_curves_bands.png`: PPO training curves with 1-std confidence bands across 4 seeds.
  - `policy_comparison_boxplots.png`: Net PnL boxplots comparing No-Action Control, Rule-Based MM, and PPO.
  - `research_dashboard.html`: Interactive Plotly research dashboard.
- **`data/results/test_1.0/`**:
  - `scenario_comparison.json`: Summaries across BASELINE, SELL_SHOCK, LIQUIDITY_FREEZE, VOLATILITY_SPIKE, MARKET_PANIC.
  - `scenario_telemetry.csv`: Step-by-step tick telemetry.
  - `market_maker_resilience_sweep.json`: Sensitivity analysis for $N_{\text{MM}} \in [1, 20]$.
  - `econometric_analysis.json`: VPIN, VaR, CVaR, CSD, Price Impact parameters.
  - Publication plots & HTML dashboards: `spread_expansion_time_series.png`/.html, `depth_decay_curves.png`/.html, `market_maker_resilience_curve.png`/.html, `crisis_simulation_dashboard.png`/.html.
- **Stale / Duplicate Artifacts Identified for Quarantine:**
  - `data/results/analytics_report.md` (Mock values from unit test).
  - `data/results/analytics_report.json` (Mock values from unit test).
  - `data/results/analytics_summary.csv` (Mock values from unit test).
  *Quarantine Action:* Centralize all canonical experiment artifacts into `research/results/` and ensure all dashboards consume exclusively from the canonical manifest.
