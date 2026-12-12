# Scalable Multi-Agent Simulation of Liquidity Crises in Electronic Financial Markets

## Overview

This project is a high-performance simulation platform designed to study market microstructure, liquidity evaporation, volatility amplification, and flash crashes in electronic financial markets. It implements an order-driven market based on continuous double auctions using price-time priority Limit Order Books (LOB), populated by heterogeneous algorithmic trading agents.

The core matching engine and agent simulation loop are implemented in modern C++ (C++20) to handle large agent populations and high-frequency order flows at millions of operations per second without the memory and concurrency overhead of interpreted environments.

---

## Architectural Highlights

1. **Ultra-Fast Limit Order Book**:
   - Double-sided auction engine (bids sorted descending, asks sorted ascending).
   - Price-time priority matching with support for full fills, partial fills, marketable limit sweeps, and order cancellations.
   - O(1) order lookups and cancellations via hash-indexed order tracking.
   - Fixed-point integer pricing to prevent floating-point inaccuracies.
   - Sub-microsecond execution latency; benchmarked at approximately 6 million order operations per second.

2. **Microstructure and Market Fragility Analytics**:
   - Bid-ask spread, relative spread, and multi-level order book depth tracking.
   - Real-time Order Book Imbalance (OBI) computation.
   - Amihud illiquidity metric and continuous composite Liquidity Index calculation.
   - Realized log-returns volatility and dual Exponential Moving Average (EMA) trend classification.
   - Real-time Flash Crash surveillance tracking trailing drawdowns, spread blow-outs, and liquidity vacuums.

3. **Heterogeneous Trading Agent Ecosystem**:
   - **Market Makers**: Provide two-sided ladder liquidity; adapt quotes using Avellaneda-Stoikov inventory skewing and volatility-dependent spread widening.
   - **Momentum Traders**: Directional trend followers executing aggressive market orders based on EMA momentum signals.
   - **Liquidity Traders**: Execution agents running passive tranche schedules (TWAP-style) with pegged limit re-quoting.
   - **Noise Traders**: Stochastic Poisson-distributed arrival model introducing exogenous trading entropy.
   - **Institutional Traders**: High-capital participants capable of executing block sweeps and triggering systemic stress.

4. **Crisis Stress Testing Engine**:
   - Programmatic shock injection for `SELL_SHOCK`, `LIQUIDITY_FREEZE`, `VOLATILITY_SPIKE`, and `MARKET_PANIC`.
   - Used to simulate systemic liquidity contagion, quote withdrawal cascades, and market crashes in controlled experiments.

---

## Repository Structure

```
Major_Proj/
├── CMakeLists.txt              # Build configuration (C++20, -O3 optimizations)
├── README.md                   # Project overview and instructions
├── develop-help.md             # In-depth, file-by-file developer reference
├── DEVELOP_HELP.md             # Developer reference (canonical name)
├── result-analysis.md          # 20-minute research-grade empirical results analysis
├── RESULT_ANALYSIS.md          # Research analysis report (canonical name)
├── include/
│   ├── core/                   # Order, Trade, PriceLevel, OrderBook, TradeEngine
│   ├── analytics/              # LiquidityEngine, VolatilityAnalyzer, FlashCrashDetector, MarketShock
│   ├── agents/                 # TradingAgent, MarketMaker, Momentum, Liquidity, Noise, Institutional, RLAgent
│   ├── environment/            # MarketEnvironment, SimulationConfig, SimulationController, ScenarioManager
│   └── bindings/               # C-ABI export headers (lob_c_api.h)
├── src/
│   ├── core/                   # OrderBook and TradeEngine implementations
│   ├── analytics/              # Microstructure and crisis analytics implementations
│   ├── agents/                 # Agent logic implementations
│   ├── environment/            # MarketEnvironment, SimulationController, ScenarioManager implementations
│   ├── bindings/               # C-ABI export implementations (lob_c_api.cpp)
│   └── main.cpp                # 142-agent simulation demonstration
├── python/
│   ├── env/                    # Gymnasium MarketEnv and ctypes C-bindings
│   ├── rl/                     # PyTorch Actor-Critic, RolloutBuffer, PPOAgent, and train
│   └── scenarios/              # Automated ScenarioRunner and parameter sweep engine
└── tests/
    ├── test_order_book.cpp     # Phase 1 unit tests and 250,000 order benchmark
    ├── test_phase2.cpp         # Phase 2 multi-agent, analytics, and shock tests
    ├── test_gym_env.py         # Phase 3 Python Gymnasium test suite
    ├── test_ppo_training.py    # Phase 4 PPO training and network test suite
    ├── test_scenarios.cpp      # Phase 5 C++ ScenarioManager test suite
    └── test_batch_experiments.py # Phase 5 Python batch experiments and resilience sweeps
```

For complete low-level documentation of each file, class, method, and mathematical formula, refer to [develop-help.md](develop-help.md).

---

## Prerequisites and Toolchain

- **C++ Compiler**: GCC 13.0+ (MinGW-W64 on Windows), Clang 16.0+, or MSVC 2022 with full C++20 standard support.
- **Build System**: CMake version 3.20 or newer.
- **Python**: Version 3.10+ (for subsequent reinforcement learning phases).

---

## Build Instructions

### Building on Windows (MinGW / GCC)

From the root directory of the repository:

```powershell
# 1. Generate build files
cmake -B build -G "MinGW Makefiles" -DCMAKE_BUILD_TYPE=Release

# 2. Compile targets
cmake --build build --config Release
```

### Building on Linux / macOS

```bash
# 1. Generate build files
cmake -B build -DCMAKE_BUILD_TYPE=Release

# 2. Compile targets
cmake --build build -j$(nproc)
```

Generated binaries will be located in the `build/` directory:
- `lob_sim.exe`: Multi-agent simulation runner.
- `test_order_book.exe`: LOB verification suite and throughput benchmark.
- `test_phase2.exe`: Multi-agent environment, analytics, and shock test suite.

---

## Running Executables

### 1. Limit Order Book Verification & Throughput Benchmark

```powershell
.\build\test_order_book.exe
```

Expected output:
- Validates basic order placement, quotes, mid-price, and spread.
- Validates O(1) order cancellation.
- Validates price-time priority matching with partial fills.
- Validates multi-level sweeps and execution slippage calculations.
- Runs a 250,000 order randomized stress benchmark, reporting operations per second.

### 2. Multi-Agent System & Crisis Detection Tests

```powershell
.\build\test_phase2.exe
```

Expected output:
- Validates Liquidity Index, Order Book Imbalance, and depth metrics.
- Validates realized volatility calculations and EMA trend identification.
- Simulates an exogenous Sell Shock and verifies that the `FlashCrashDetector` triggers an alert.
- Executes a full 142-agent multi-agent simulation across 50 market ticks.

### 3. Full Multi-Agent Simulation Demo

```powershell
.\build\lob_sim.exe
```

Runs an interactive simulation of 142 heterogeneous agents (5 Market Makers, 20 Momentum Traders, 15 Liquidity Traders, 100 Noise Traders, 2 Institutional Traders) across 80 ticks, injecting a Sell Shock at tick 40 to demonstrate real-time spread expansion, depth decay, and post-shock recovery.

### 4. Python Gymnasium Environment & RL Tests

```powershell
python tests/test_gym_env.py
```

Expected output:
- Loads the compiled `liblob_sim_core.dll` via ctypes without third-party compilation tooling.
- Validates the standard Gymnasium `MarketEnv` API (`reset`, `step`, `action_space`, `observation_space`).
- Tests discrete action execution (`HOLD`, `BUY_MARKET`, `SELL_MARKET`, `LIMIT_BUY`, `LIMIT_SELL`, `CANCEL_ALL`).
- Validates shock injection via Python and verifies that crash flags and rewards update correctly.
- Runs an end-to-end stepping throughput benchmark exceeding 30,000 complete environment steps per second (>4.8 million agent operations per second).

### 5. PPO Policy Training & Verification

To run the complete PPO test suite (network shapes, GAE advantage estimation, checkpoint serialization):

```powershell
python tests/test_ppo_training.py
```

To run a complete PPO training session over 4,000 market steps and save model weights:

```powershell
python python/rl/train.py
```

Expected output:
- Collects on-policy rollouts directly from the C++ market simulation.
- Computes Generalized Advantage Estimation (GAE) with $\gamma = 0.99$ and $\lambda = 0.95$.
- Executes clipped surrogate optimization across 4 mini-batch epochs per iteration.
- Trains at over 1,800 steps per second on CPU.
- Serializes trained policy checkpoints to `data/results/ppo_market_maker.pt`.

### 6. Crisis Scenarios & Automated Parameter Sweeps

To execute the C++ ScenarioManager test suite across all 5 crisis scenarios:

```powershell
.\build\test_scenarios.exe
```

To run the automated Python batch experimentation and market maker resilience sweeps:

```powershell
python tests/test_batch_experiments.py
```

Expected output:
- Simulates comparative market dynamics for `BASELINE`, `SELL_SHOCK`, `LIQUIDITY_FREEZE`, `VOLATILITY_SPIKE`, and `MARKET_PANIC`.
- Sweeps market maker population density from 2 to 10 agents to quantify liquidity buffering against panic liquidations.
- Exports structured experimental comparison to `data/results/scenario_comparison.json`.
- Exports 500-tick granular telemetry to `data/results/scenario_telemetry.csv`.
- Exports resilience sensitivity data to `data/results/market_maker_resilience_sweep.json`.

### 7. Analytics, Microstructure Reporting & Visual Dashboards

To execute the C++ AnalyticsEngine, MetricsCalculator, and ReportGenerator test suite:

```powershell
.\build\test_analytics.exe
```

Expected output:
- Computes Kyle's lambda ($\lambda$) price impact coefficient and Amihud illiquidity ratio.
- Evaluates systemic market risk scores and derives qualitative surveillance insights.
- Exports formatted reports to:
  - `data/results/analytics_report.md` (Markdown format)
  - `data/results/analytics_report.json` (Structured JSON schema)
  - `data/results/analytics_summary.csv` (Tabular CSV summary)

To generate publication-grade static charts and standalone interactive Plotly dashboards:

```powershell
python tests/test_visualization.py
```

Generated Visual Artifacts (`data/results/`):
- `spread_expansion_time_series.png` & `.html`: Dynamic bid-ask spread expansion across all 5 crisis regimes.
- `depth_decay_curves.png` & `.html`: Cumulative Level 1 to Level 5 order book depth decay across normal, freeze, and recovery regimes.
- `market_maker_resilience_curve.png` & `.html`: Peak drawdown suppression and minimum liquidity preservation vs Market Maker count ($N_{\text{MM}}$).
- `crisis_simulation_dashboard.png` & `.html`: 4-panel comprehensive systemic liquidity crisis dashboard.

### 8. Massive Scale Execution, GPU Acceleration & Unified CLI

The framework includes a production-grade Command-Line Interface (`cli.py`) supporting large-scale simulations, GPU-accelerated policy evaluation across millions of decisions, and advanced econometric analytics.

```powershell
# Display CLI commands and options
python cli.py --help

# Run a single crisis simulation with custom parameters
python cli.py run --scenario MARKET_PANIC --duration 100 --intensity 1.8

# Execute massive multi-agent scalability benchmark (millions of evaluations)
python cli.py scale-bench --batch-size 50000 --num-batches 5 --parallel-envs 8 --ticks 20

# Run advanced big-data econometrics suite (VPIN, Price Impact, Tail Risk VaR/ES)
python cli.py analyze --telemetry-csv data/results/scenario_telemetry.csv --output-json data/results/econometric_analysis.json

# Generate publication-grade PNG diagrams and interactive Plotly dashboards
python cli.py report --data-dir data/results

# Train reinforcement learning agent at scale
python cli.py train --steps 1024 --rollout-steps 256 --epochs 4
```

Throughput & Scalability Benchmarks:
- **Vectorized Multi-Agent Policy Inference**: **6,003,265 actions / second** (6.0M+ agent decisions/sec).
- **Concurrent Market Simulation Engine**: **2,583,638 decisions / second** across 8 parallel market instances.
- **Microstructure Econometric Suite**: VPIN (Volume-Synchronized Probability of Toxicity), non-linear price impact power-law fitting, parametric/historical VaR/CVaR at 95% and 99% confidence, and critical slowing down autocorrelation early warning indicators.

---

## Frontend UI (Liquidity Lab)

Typed, static SPA that plots every exported result with provenance. Details and deploy notes live in [`frontend/README.md`](frontend/README.md).

```powershell
python -m api.ingest
cd frontend
npm install
npm run verify-data
npm run dev
```

Checks: `npm run lint`, `npm run test`, `npm run build`, `npm run test:e2e`. Deploy `frontend/dist` on Vercel (`vercel.json`) or GitHub Pages (`BASE_PATH=/<repo>/ npm run build`, workflow `.github/workflows/pages.yml`).

---

## Metrics Reference

- **Mid-Price**: Arithmetic mean of the best bid and best ask: $(P_{\text{bid}} + P_{\text{ask}}) / 2$.
- **Bid-Ask Spread**: Absolute price difference between best ask and best bid: $P_{\text{ask}} - P_{\text{bid}}$.
- **Order Book Imbalance (OBI)**: Normalized ratio between aggregate bid and ask depth across top $K$ levels:
  $$\text{OBI} = \frac{Q_{\text{bid}} - Q_{\text{ask}}}{Q_{\text{bid}} + Q_{\text{ask}}}$$
- **Liquidity Index**: Composite score in $[0.0, 1.0]$ derived from spread tightness, total book depth, and queue balance.
- **Slippage**: Price displacement experienced by aggressive orders relative to the prevailing top of book prior to execution.
- **Realized Volatility**: Sample standard deviation of rolling log-returns across a sliding observation window.
- **Flash Crash Alert**: Triggered when trailing peak drawdown exceeds threshold while order book depth evaporates or spread widens abnormally.
