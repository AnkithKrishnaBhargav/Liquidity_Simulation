# Developer Guide: Scalable Multi-Agent Reinforcement Learning Simulation of Liquidity Crises

This document provides a low-level, technical, file-by-file breakdown of the codebase. It details the responsibilities, internal data structures, algorithms, mathematical formulas, and interaction contracts of every file in the system.

---

## 1. Directory Overview

```
Major_Proj/
├── CMakeLists.txt
├── README.md
├── DEVELOP_HELP.md
├── cli.py
├── include/
│   ├── core/
│   │   ├── Order.hpp
│   │   ├── Trade.hpp
│   │   ├── PriceLevel.hpp
│   │   ├── OrderBook.hpp
│   │   └── TradeEngine.hpp
│   ├── environment/
│   │   ├── MarketEnvironment.hpp
│   │   ├── SimulationConfig.hpp
│   │   ├── SimulationController.hpp
│   │   └── ScenarioManager.hpp
│   ├── analytics/
│   │   ├── LiquidityEngine.hpp
│   │   ├── VolatilityAnalyzer.hpp
│   │   ├── FlashCrashDetector.hpp
│   │   ├── MarketShock.hpp
│   │   ├── MetricsCalculator.hpp
│   │   ├── AnalyticsEngine.hpp
│   │   └── ReportGenerator.hpp
│   ├── agents/
│   │   ├── TradingAgent.hpp
│   │   ├── MarketMaker.hpp
│   │   ├── MomentumTrader.hpp
│   │   ├── LiquidityTrader.hpp
│   │   ├── NoiseTrader.hpp
│   │   ├── InstitutionalTrader.hpp
│   │   └── RLAgent.hpp
│   └── bindings/
│       └── lob_c_api.h
├── src/
│   ├── core/
│   │   ├── OrderBook.cpp
│   │   └── TradeEngine.cpp
│   ├── environment/
│   │   ├── MarketEnvironment.cpp
│   │   ├── SimulationController.cpp
│   │   └── ScenarioManager.cpp
│   ├── analytics/
│   │   ├── LiquidityEngine.cpp
│   │   ├── VolatilityAnalyzer.cpp
│   │   ├── FlashCrashDetector.cpp
│   │   ├── MarketShock.cpp
│   │   ├── MetricsCalculator.cpp
│   │   ├── AnalyticsEngine.cpp
│   │   └── ReportGenerator.cpp
│   ├── agents/
│   │   ├── TradingAgent.cpp
│   │   ├── MarketMaker.cpp
│   │   ├── MomentumTrader.cpp
│   │   ├── LiquidityTrader.cpp
│   │   ├── NoiseTrader.cpp
│   │   ├── InstitutionalTrader.cpp
│   │   └── RLAgent.cpp
│   ├── bindings/
│   │   └── lob_c_api.cpp
│   └── main.cpp
├── python/
│   ├── env/
│   │   ├── __init__.py
│   │   ├── c_bindings.py
│   │   └── market_env.py
│   ├── rl/
│   │   ├── __init__.py
│   │   ├── networks.py
│   │   ├── buffer.py
│   │   ├── ppo.py
│   │   ├── train.py
│   │   └── gpu_agent_engine.py
│   └── scenarios/
│       ├── __init__.py
│       └── scenario_runner.py
│   ├── visualization/
│   │   ├── __init__.py
│   │   └── generate_plots.py
│   ├── analytics/
│   │   ├── __init__.py
│   │   └── advanced_econometrics.py
│   └── cli/
│       ├── __init__.py
│       └── commands.py
└── tests/
    ├── test_order_book.cpp
    ├── test_phase2.cpp
    ├── test_gym_env.py
    ├── test_ppo_training.py
    ├── test_scenarios.cpp
    ├── test_batch_experiments.py
    ├── test_analytics.cpp
    ├── test_visualization.py
    ├── test_advanced_econometrics.py
    ├── test_gpu_agent_engine.py
    └── test_cli.py
```

---

## 2. Core Market Microstructure Module (`include/core/` and `src/core/`)

### Order.hpp
- Path: `include/core/Order.hpp`
- Purpose: Defines foundational types, enumerations, and the primary `Order` structure used across all trading and matching operations.
- Key Types:
  - `OrderId` (`uint64_t`): Unique order identifier.
  - `AgentId` (`uint64_t`): Unique identifier of the submitting agent.
  - `Price` (`int64_t`): Fixed-point integer representing currency in cents/ticks (e.g., 10000 = $100.00). Avoids floating-point drift and rounding errors.
  - `Quantity` (`uint32_t`): Number of shares or contracts.
  - `Timestamp` (`uint64_t`): Simulation tick number or nanosecond timestamp.
  - `Side`: `BUY` (0) or `SELL` (1).
  - `OrderType`: `LIMIT` (0), `MARKET` (1), `CANCEL` (2).
  - `OrderStatus`: `NEW` (0), `PARTIALLY_FILLED` (1), `FILLED` (2), `CANCELLED` (3), `REJECTED` (4).
- Key Struct:
  - `struct Order`: Contains `id`, `agentId`, `side`, `type`, `price`, `originalQty`, `remainingQty`, `timestamp`, `status`.
  - Methods: `isFilled()` returns `remainingQty == 0`; `filledQty()` returns `originalQty - remainingQty`.

### Trade.hpp
- Path: `include/core/Trade.hpp`
- Purpose: Encapsulates execution logs for completed trade matches.
- Key Struct:
  - `struct Trade`:
    - `tradeId` (`uint64_t`): Sequentially increasing trade identifier.
    - `makerOrderId` (`uint64_t`): Order ID of the resting order in the book.
    - `takerOrderId` (`uint64_t`): Order ID of the incoming aggressive order that crossed the spread.
    - `makerAgentId` / `takerAgentId` (`uint64_t`): Agent IDs for portfolio and PnL updates.
    - `takerSide` (`Side`): Direction of the trade initiated by the taker.
    - `price` (`Price`): Execution price (always set to the maker's resting price).
    - `quantity` (`Quantity`): Units exchanged.
    - `timestamp` (`Timestamp`): Execution tick.
    - `slippage` (`double`): Difference between the executed price and the initial top-of-book quote before the sweep.

### PriceLevel.hpp
- Path: `include/core/PriceLevel.hpp`
- Purpose: Represents a discrete price point in the Limit Order Book and maintains a FIFO queue of orders to uphold price-time priority.
- Key Structs:
  - `struct PriceLevel`:
    - `price` (`Price`): Price for this level.
    - `totalVolume` (`uint64_t`): Sum of `remainingQty` across all resting orders at this price.
    - `orders` (`std::list<Order>`): Doubly linked list of active orders. Using `std::list` guarantees iterator stability upon insertion and removal of other elements.
    - Methods:
      - `addOrder(const Order&)`: Appends order to the back of the queue and returns an iterator to it in O(1) time.
      - `removeOrder(std::list<Order>::iterator)`: Erases an order and deducts its volume in O(1) time.
      - `reduceVolume(uint32_t qty)`: Safely decreases `totalVolume` upon partial fills.
  - `struct LevelInfo`: Lightweight POD containing `price`, `volume`, and `count` for depth queries.

### OrderBook.hpp & OrderBook.cpp
- Paths: `include/core/OrderBook.hpp`, `src/core/OrderBook.cpp`
- Purpose: Dual-sided Limit Order Book implementing price-time priority and O(1) average-time order cancellations.
- Data Structures:
  - `bids_` (`std::map<Price, PriceLevel, std::greater<Price>>`): Sorted in descending price order (highest bid at `bids_.begin()`).
  - `asks_` (`std::map<Price, PriceLevel, std::less<Price>>`): Sorted in ascending price order (lowest ask at `asks_.begin()`).
  - `orderLookup_` (`std::unordered_map<OrderId, OrderLocation>`): Maps each `OrderId` to `{Side, Price, std::list<Order>::iterator}`.
- Key Algorithms:
  - `addOrder(const Order&)`:
    Inserts order into the corresponding map and caches its iterator in `orderLookup_`. If a price level does not exist, it is created.
  - `removeOrder(OrderId)`:
    Retrieves the `OrderLocation` from `orderLookup_`, accesses the exact `PriceLevel`, calls `level.removeOrder(it)`, deletes the price level if empty, and removes the entry from `orderLookup_`. Average time complexity: O(1).
  - `getBestBid()` / `getBestAsk()`: Returns the price at the top of the respective maps in O(1) time.
  - `getMidPrice()`:
    $$\text{MidPrice} = \frac{\text{BestBid} + \text{BestAsk}}{2.0}$$
  - `getSpread()`:
    $$\text{Spread} = \text{BestAsk} - \text{BestBid}$$
  - `getBidDepth(maxLevels)` / `getAskDepth(maxLevels)`:
    Traverses the top $N$ price levels and extracts `LevelInfo`.
  - `getOrderImbalance(maxLevels)`:
    Calculates the normalized volume imbalance between bids and asks:
    $$\text{OBI} = \frac{\sum_{k=1}^N Q_{\text{bid}, k} - \sum_{k=1}^N Q_{\text{ask}, k}}{\sum_{k=1}^N Q_{\text{bid}, k} + \sum_{k=1}^N Q_{\text{ask}, k}}$$
    Bounded in $[-1.0, 1.0]$. Positive values denote buying pressure; negative values denote selling pressure.

### TradeEngine.hpp & TradeEngine.cpp
- Paths: `include/core/TradeEngine.hpp`, `src/core/TradeEngine.cpp`
- Purpose: Core matching engine implementing price-time priority order matching, multi-level sweeps, partial fills, cancellations, and slippage accounting.
- Key Struct:
  - `struct ExecutionReport`: Returned after processing an order. Contains `order` (updated state), `trades` (vector of matches), `totalFilledQty`, `averageExecutionPrice`, `slippage`, `restingOrderPlaced`, `success`, and `rejectionReason`.
- Key Algorithms:
  - `validateTrade(const Order&)`:
    Checks for non-zero IDs, positive initial quantity, and positive price for limit orders.
  - `processOrder(OrderBook& book, Order order, Timestamp currentTimestamp)`:
    - If `order.type == CANCEL`: Calls `cancelOrder()` on the book.
    - If `order.side == BUY`:
      1. Inspects `initialBestAsk`.
      2. Sweeps `book.getAsks()` from lowest price upward.
      3. For a `LIMIT` order: stops matching if `levelPrice > order.price`.
      4. For each resting order in the FIFO queue at that level:
         - Computes fill quantity: `matchQty = min(order.remainingQty, resting.remainingQty)`.
         - Execution price is the resting order's price (`levelPrice`).
         - Computes slippage: `levelPrice - initialBestAsk`.
         - Decrements remaining quantities on both orders.
         - If resting order is filled, erases from book and lookup map.
      5. If order still has remaining quantity:
         - If `LIMIT`: adds remainder to `book.getBids()` as a resting quote.
         - If `MARKET`: marks remainder as filled/partially filled (market orders do not rest).
    - If `order.side == SELL`:
      Symmetric process sweeping `book.getBids()` downward; slippage is computed as `initialBestBid - levelPrice`.
    - Computes volume-weighted average execution price and average slippage across all trades.

---

## 3. Analytics & Fragility Module (`include/analytics/` and `src/analytics/`)

### LiquidityEngine.hpp & LiquidityEngine.cpp
- Paths: `include/analytics/LiquidityEngine.hpp`, `src/analytics/LiquidityEngine.cpp`
- Purpose: Microstructure metrics calculation, liquidity decay monitoring, and composite liquidity scoring.
- Key Struct:
  - `struct LiquidityMetrics`: Stores `bidAskSpread`, `relativeSpread`, `top5BidDepth`, `top5AskDepth`, `orderImbalance`, `amihudIlliquidity`, `liquidityIndex`.
- Key Formulas:
  - Relative Spread:
    $$\text{RelativeSpread} = \frac{\text{BestAsk} - \text{BestBid}}{\text{MidPrice}}$$
  - Amihud Illiquidity Ratio:
    $$\text{Amihud} = \frac{|\Delta \text{Price}|}{\text{VolumeTraded}}$$
  - Composite Liquidity Index ($L_t \in [0.0, 1.0]$):
    $$S_{\text{depth}} = \min\left(1.0, \frac{\text{Depth}_{\text{bid}} + \text{Depth}_{\text{ask}}}{1000}\right)$$
    $$S_{\text{spread}} = \frac{1.0}{1.0 + (\text{Spread} / 100.0)}$$
    $$S_{\text{balance}} = 1.0 - |\text{OBI}|$$
    $$L_t = 0.5 \cdot S_{\text{spread}} + 0.3 \cdot S_{\text{depth}} + 0.2 \cdot S_{\text{balance}}$$
    A score approaching 1.0 indicates a resilient, deep, tight market. A score near 0.0 indicates a liquidity vacuum or flash crash.

### VolatilityAnalyzer.hpp & VolatilityAnalyzer.cpp
- Paths: `include/analytics/VolatilityAnalyzer.hpp`, `src/analytics/VolatilityAnalyzer.cpp`
- Purpose: Computes rolling realized volatility from log-returns and classifies market regimes using dual Exponential Moving Averages (EMA).
- Key Methods & Formulas:
  - `calculateVolatility(currentPrice)`:
    Maintains a rolling window of size $W$ (default: 30 ticks).
    Computes log-returns:
    $$r_t = \ln\left(\frac{P_t}{P_{t-1}}\right)$$
    Computes sample variance:
    $$\sigma_t^2 = \frac{1}{N - 1} \sum_{i=1}^N (r_i - \bar{r})^2$$
    Realized volatility score: $\sigma_t \times 100$.
  - Dual EMA:
    $$\text{EMA}_{\text{fast}, t} = \alpha_{\text{fast}} P_t + (1 - \alpha_{\text{fast}}) \text{EMA}_{\text{fast}, t-1} \quad (\alpha = 2 / (8 + 1))$$
    $$\text{EMA}_{\text{slow}, t} = \alpha_{\text{slow}} P_t + (1 - \alpha_{\text{slow}}) \text{EMA}_{\text{slow}, t-1} \quad (\alpha = 2 / (20 + 1))$$
  - `analyzeTrend()`:
    $$\Delta_{\text{EMA}} = \frac{\text{EMA}_{\text{fast}} - \text{EMA}_{\text{slow}}}{\text{EMA}_{\text{slow}}}$$
    Returns `BULLISH` if $\Delta_{\text{EMA}} > 0.002$, `BEARISH` if $\Delta_{\text{EMA}} < -0.002$, else `NEUTRAL`.

### FlashCrashDetector.hpp & FlashCrashDetector.cpp
- Paths: `include/analytics/FlashCrashDetector.hpp`, `src/analytics/FlashCrashDetector.cpp`
- Purpose: Surveillance engine that detects sudden price collapses, bid-side evaporation, and abnormal spread expansions.
- Detection Rules:
  1. Trailing Drawdown from peak price:
     $$D_t = \frac{P_{\text{peak}} - P_t}{P_{\text{peak}}}$$
  2. Spread Explosion:
     $$\text{Spread}_t \ge \kappa \cdot \overline{\text{Spread}} \quad (\kappa = 3.0)$$
  3. Liquidity Depletion:
     $$\text{LiquidityIndex} < 0.25 \quad \text{or} \quad \text{Depth}_{\text{bid}} = 0$$
  - A crash is confirmed and an alert is dispatched if:
    $(D_t \ge \theta_{\text{crash}} \land \text{LiquidityDepleted}) \lor (D_t \ge 1.5 \theta_{\text{crash}}) \lor (\text{SpreadExploded} \land D_t \ge 0.75 \theta_{\text{crash}})$.
  - Triggers cooldown logic (minimum 20 ticks between alerts) and maintains an alert history log.

### MarketShock.hpp & MarketShock.cpp
- Paths: `include/analytics/MarketShock.hpp`, `src/analytics/MarketShock.cpp`
- Purpose: Injects deterministic or probabilistic market shocks into the environment to test system resilience and simulate crises.
- Supported Shock Scenarios:
  - `SELL_SHOCK`: Submits an aggressive market sell order sized at $1500 \times \text{intensity}$. Sweeps multiple bid levels to induce downward price displacement.
  - `LIQUIDITY_FREEZE`: Forcibly removes 80% of active resting limit orders from both bids and asks, simulating quote withdrawal by panic-stricken liquidity providers.
  - `VOLATILITY_SPIKE`: Submits alternating high-dispersion limit buy and sell orders with wide price offsets to amplify price variance.
  - `MARKET_PANIC`: Compound shock executing a `LIQUIDITY_FREEZE` immediately followed by an institutional market dump of $2000 \times \text{intensity}$ shares.

### MetricsCalculator.hpp & MetricsCalculator.cpp
- Paths: [MetricsCalculator.hpp](file:///c:/Users/Dhruva%20G%20Shankar/Major_Proj/include/analytics/MetricsCalculator.hpp), [MetricsCalculator.cpp](file:///c:/Users/Dhruva%20G%20Shankar/Major_Proj/src/analytics/MetricsCalculator.cpp)
- Purpose: Implements SRS Class 14 (`MetricsCalculator`) for computing systemic market risk scores, Kyle's price impact coefficient lambda, and Amihud illiquidity ratios.
- Mathematical Formulations:
  - Systemic Risk Score ($[0.0, 100.0]$):
    $$\text{RiskScore} = w_{\text{liq}} (1 - \text{LiqIndex}) \times 40 + w_{\text{spread}} \min\left(30, \left(\frac{\text{Spread}}{\overline{\text{Spread}}} - 1\right) \times 15\right) + w_{\text{vol}} \min(30, \sigma \times 300 + D_{\text{peak}} \times 30)$$
  - Amihud Illiquidity Ratio (Amihud 2002):
    $$\text{ILLIQ} = \frac{1}{N} \sum_{t=1}^N \frac{|R_t|}{\text{DollarVolume}_t}$$
  - Kyle's Lambda (Kyle 1985 Price Impact Coefficient):
    $$\lambda = \frac{\text{Cov}(\Delta P_t, \text{OBI}_t)}{\text{Var}(\text{OBI}_t)}$$
    Quantifies the expected price shift in currency ticks per unit of order flow imbalance.

### AnalyticsEngine.hpp & AnalyticsEngine.cpp
- Paths: [AnalyticsEngine.hpp](file:///c:/Users/Dhruva%20G%20Shankar/Major_Proj/include/analytics/AnalyticsEngine.hpp), [AnalyticsEngine.cpp](file:///c:/Users/Dhruva%20G%20Shankar/Major_Proj/src/analytics/AnalyticsEngine.cpp)
- Purpose: Implements SRS Class 15 (`AnalyticsEngine`) to synthesize cross-scenario simulation outcomes, evaluate systemic vulnerability, and generate qualitative microstructure insights.
- Data Structures:
  - `MarketInsight`: Holds `title`, `description`, and `severity` (`INFO`, `WARNING`, `CRITICAL`).
  - `AnalysisResults`: Stores aggregate risk score, mean spread, maximum peak drawdown, minimum liquidity index, total matched trades, crash alert counts, Amihud illiquidity, Kyle's lambda, insights list, and per-scenario fragility rankings.
- Execution Methods:
  - `performAnalysis(scenarioResults, stepRecords)`: Processes scenario-level summaries and tick-by-tick records, computes econometric indicators, and scores relative scenario fragility.
  - `generateInsights()`: Evaluates rule-based heuristic patterns (e.g., flash crash containment, liquidity cliff breach below 0.30, spread widening friction > $0.15, peak vulnerability regime identification).

### ReportGenerator.hpp & ReportGenerator.cpp
- Paths: [ReportGenerator.hpp](file:///c:/Users/Dhruva%20G%20Shankar/Major_Proj/include/analytics/ReportGenerator.hpp), [ReportGenerator.cpp](file:///c:/Users/Dhruva%20G%20Shankar/Major_Proj/src/analytics/ReportGenerator.cpp)
- Purpose: Implements SRS Class 16 (`ReportGenerator`) for serializing analytical findings into Markdown, ASCII Text, JSON, and CSV reports.
- Supported Formats:
  - `MARKDOWN`: Comprehensive report with executive summary table, surveillance insight badges, and scenario risk rankings.
  - `TEXT`: ASCII table format for terminal logging.
  - `JSON`: Structured schema adhering to project specification.
  - `CSV`: Tabular summary for automated downstream data pipelines.
- Methods:
  - `generateReport(results)`: Returns formatted string.
  - `exportResults(filename, results)`: Writes report directly to disk.

---

## 4. Agent Architecture Module (`include/agents/` and `src/agents/`)

### TradingAgent.hpp & TradingAgent.cpp
- Paths: `include/agents/TradingAgent.hpp`, `src/agents/TradingAgent.cpp`
- Purpose: Abstract base class for all participants in the market.
- State Maintained:
  - `agentId_` (`AgentId`): Identification key.
  - `type_` (`AgentType`): Categorical type enum.
  - `capital_` (`double`): Cash balance in currency units.
  - `inventory_` (`int64_t`): Current share position (positive = long, negative = short).
  - `initialCapital_` (`double`): Starting endowment for performance attribution.
  - `activeOrders_` (`std::vector<OrderId>`): IDs of resting limit orders currently placed in the book.
- Virtual Interface:
  - `virtual void step(MarketEnvironment& env) = 0`: Invoked on each simulation tick to make decisions.
  - `virtual void onTradeExecution(const Trade& trade, bool isBuyer)`: Updates inventory and cash balances upon fills.
- Order Management Helpers:
  - `placeOrder(env, order)`: Submits order to environment and registers any resting order into `activeOrders_`.
  - `cancelOrder(env, orderId)`: Submits cancellation request.
  - `cancelAllActiveOrders(env)`: Purges all outstanding resting quotes.
  - `getPortfolioValue(midPrice)`:
    $$\text{PortfolioValue} = \text{capital} + \text{inventory} \times \frac{\text{midPrice}}{100.0}$$
  - `getPnL(midPrice)`: Returns current portfolio value minus initial capital.

### MarketMaker.hpp & MarketMaker.cpp
- Paths: `include/agents/MarketMaker.hpp`, `src/agents/MarketMaker.cpp`
- Purpose: Provides two-sided liquidity across multiple price levels, incorporating an Avellaneda-Stoikov inventory skew and volatility-adaptive spreads.
- Algorithmic Logic:
  1. Cancels all outstanding quotes from the prior tick.
  2. Reads current mid-price $S_t$.
  3. Computes reservation price with inventory penalty $\gamma$:
     $$R_t = S_t - \text{round}(\text{inventory} \times \gamma \times 10.0)$$
     If long, reservation price shifts lower to incentivize selling; if short, shifts higher to incentivize buying.
  4. Widens spread as a function of realized volatility:
     $$\delta_{\text{eff}} = \delta_{\text{base}} \times (1.0 + \min(5.0, \sigma_t \times 0.2))$$
  5. Places ladder limit buy orders at $R_t - \delta_{\text{eff}} - l \times \text{step}$ and limit sell orders at $R_t + \delta_{\text{eff}} + l \times \text{step}$ for $l \in [0, \text{numLevels}-1]$.

### MomentumTrader.hpp & MomentumTrader.cpp
- Paths: `include/agents/MomentumTrader.hpp`, `src/agents/MomentumTrader.cpp`
- Purpose: Trend-following agent that enters directional positions based on moving average momentum.
- Algorithmic Logic:
  - Inspects `env.getVolatilityAnalyzer().analyzeTrend()` and `getTrendMomentum()`.
  - If `BULLISH` and `inventory < maxInventory` and momentum $> 0$:
    Submits aggressive `BUY` market order of size `tradeSize_`.
  - If `BEARISH` and `inventory > -maxInventory` and momentum $< 0$:
    Submits aggressive `SELL` market order of size `tradeSize_`.

### LiquidityTrader.hpp & LiquidityTrader.cpp
- Paths: `include/agents/LiquidityTrader.hpp`, `src/agents/LiquidityTrader.cpp`
- Purpose: Execution agent mandated to accumulate or liquidate a target inventory while minimizing price impact and spread crossing costs (TWAP-style tranche execution).
- Algorithmic Logic:
  - Has a `targetSide_` and `remainingTargetQty_`.
  - Pegs limit orders to the top of book (best bid for buy, best ask for sell).
  - If a resting tranche order remains unfilled for more than 10 ticks, it is cancelled and re-pegged to the new market price.
  - Decrements target balance upon fill notifications in `onTradeExecution()`.

### NoiseTrader.hpp & NoiseTrader.cpp
- Paths: `include/agents/NoiseTrader.hpp`, `src/agents/NoiseTrader.cpp`
- Purpose: Simulates zero-intelligence retail order arrivals, creating endogenous price volatility and baseline liquidity demand.
- Algorithmic Logic:
  - Evaluates an Bernoulli trial with probability `activityProb_` per tick.
  - With 40% probability, cancels its oldest resting quote.
  - Draws side (50% Buy, 50% Sell) and order type (25% Market, 75% Limit).
  - If Limit, places an order with price uniformly sampled in $[S_t - 20, S_t + 20]$ ticks.

### InstitutionalTrader.hpp & InstitutionalTrader.cpp
- Paths: `include/agents/InstitutionalTrader.hpp`, `src/agents/InstitutionalTrader.cpp`
- Purpose: Capital-rich participant ($20M+ balance) executing large block liquidations or rebalancing orders that stress the order book.
- Algorithmic Logic:
  - Remains dormant until `triggerBlockOrder(side, quantity, aggressive)` is invoked.
  - When triggered, submits a large block order (either as an aggressive market sweep or deep limit order), consuming market depth.

### RLAgent.hpp & RLAgent.cpp
- Paths: `include/agents/RLAgent.hpp`, `src/agents/RLAgent.cpp`
- Purpose: Specialization of `TradingAgent` (SRS Class 5) designed for adaptive reinforcement learning policies.
- Attributes:
  - `rewardScore_` (`double`): Tracks cumulative or instantaneous policy reward.
  - `explorationRate_` (`double`): Epsilon exploration parameter for learning schedules.
- Methods:
  - `trainModel()`: Policy optimization hook.
  - `updatePolicy()`: Parameter synchronization hook.
  - `executeAction(env, actionType, priceOffset, quantity)`: Receives discrete policy commands (0: HOLD, 1: BUY_MARKET, 2: SELL_MARKET, 3: LIMIT_BUY, 4: LIMIT_SELL, 5: CANCEL_ALL) and translates them into executable limit or market orders.

---

## 5. Environment & Simulation Orchestration (`include/environment/` and `src/environment/`)

### MarketEnvironment.hpp & MarketEnvironment.cpp
- Paths: `include/environment/MarketEnvironment.hpp`, `src/environment/MarketEnvironment.cpp`
- Purpose: Top-level container representing the simulated exchange. Owns and integrates the `OrderBook`, `TradeEngine`, `LiquidityEngine`, `VolatilityAnalyzer`, `FlashCrashDetector`, and `MarketShock`.
- Execution Flow:
  - `processOrder(Order)`: Routes order to `tradeEngine_`, records trades, updates cumulative volume, and updates `marketPrice_` with the execution price.
  - `updateMarket()`:
    1. Reads top of book. If book is one-sided (all bids or asks wiped out by a shock), falls back to `lastTradedPrice_` to prevent artificial quote distortions.
    2. Invokes `liquidityEngine_.calculateLiquidity()`.
    3. Invokes `volatilityAnalyzer_.calculateVolatility()`.
    4. Invokes `flashCrashDetector_.detectCrash()`.
  - `simulationTick()`: Increments `currentTick_`, purges `recentTrades_`, and updates market state variables.

### SimulationConfig.hpp
- Path: `include/environment/SimulationConfig.hpp`
- Purpose: Configuration struct holding agent population specifications (`numMarketMakers`, `numMomentumTraders`, `numLiquidityTraders`, `numNoiseTraders`, `numInstitutionalTraders`), `marketDuration`, `volatilityThreshold`, and `initialPrice`.

### SimulationController.hpp & SimulationController.cpp
- Paths: `include/environment/SimulationController.hpp`, `src/environment/SimulationController.cpp`
- Purpose: Coordinates the entire simulation lifecycle from agent instantiation to tick execution and shock scheduling.
- Execution Flow:
  - `initializeSimulation(config)`:
    1. Instantiates all agents and assigns unique IDs.
    2. Runs an initial quoting cycle for Market Makers to seed the order book.
    3. Transitions state to `INITIALIZED`.
  - `step()`:
    1. Invokes `step(env)` on all Market Makers to refresh resting quotes.
    2. Invokes `step(env)` on all remaining agents (Momentum, Liquidity, Noise, Institutional).
    3. Invokes `env.simulationTick()` to advance time and update analytics.
    4. Increments `currentStep_`.
  - `run(steps)`: Iterates `step()` for the specified duration.
  - `injectShock(type)`: Forwards shock injection commands directly to the environment's `MarketShock` engine.

### ScenarioManager.hpp & ScenarioManager.cpp
- Paths: `include/environment/ScenarioManager.hpp`, `src/environment/ScenarioManager.cpp`
- Purpose: Implements SRS Class 3 for configuring, switching, and executing standardized market crisis stress scenarios.
- Supported Scenarios:
  - `BASELINE`: Unstressed natural order-driven double auction market.
  - `SELL_SHOCK`: Concentrated institutional sell sweep consuming depth.
  - `LIQUIDITY_FREEZE`: Sudden quote withdrawal by market makers.
  - `VOLATILITY_SPIKE`: Rapid oscillating order dispersion.
  - `MARKET_PANIC`: Combined liquidity freeze and institutional dump.
- Key Methods:
  - `loadScenario(config)`: Loads specific scenario parameters.
  - `switchScenario(type)`: Reconfigures default parameters for chosen crisis.
  - `runScenario(controller)`: Executes full scenario episode, recording step records and compiling `ScenarioResult` metrics (peak drawdown, spread widening, recovery time, flash crash occurrences).

---

## 6. Applications and Test Suites (`src/` and `tests/`)

### main.cpp
- Path: `src/main.cpp`
- Purpose: Main demonstration executable. Configures a 142-agent simulation, runs 80 ticks of continuous double auction trading, injects an exogenous sell shock at tick 40, prints tabular metrics, and summarizes results.

### test_order_book.cpp
- Path: `tests/test_order_book.cpp`
- Purpose: Phase 1 verification suite and throughput benchmark.
- Tests:
  - `testBasicOrderInsertionAndBestQuotes()`: Tests quote insertion, best bid/ask, spread, and mid-price.
  - `testOrderCancellation()`: Tests O(1) order cancellation and non-existent order handling.
  - `testPriceTimePriorityMatching()`: Verifies FIFO queue execution at identical price levels.
  - `testMultiLevelSweepAndSlippage()`: Tests sweeping multiple price levels and exact mathematical slippage.
  - `testOrderBookDepthAndImbalance()`: Tests depth vectors and Order Book Imbalance (OBI).
  - `runPerformanceBenchmark(250000)`: Evaluates order processing throughput under randomized order streams.

### test_phase2.cpp
- Path: `tests/test_phase2.cpp`
- Purpose: Phase 2 verification suite.
- Tests:
  - `testLiquidityEngineCalculations()`: Tests empty and tight book metrics.
  - `testVolatilityAnalyzer()`: Tests zero-variance flat price and trending upward EMA volatility.
  - `testFlashCrashDetectionAndShock()`: Tests deep-book sweeps and confirms flash crash alarm triggering.
  - `testFullMultiAgentSimulationLoop()`: Validates 142 agents interacting across 50 ticks with market panic injection.

### test_gym_env.py
- Path: `tests/test_gym_env.py`
- Purpose: Phase 3 Python Gymnasium test suite and step throughput benchmark.
- Tests:
  - `test_env_initialization_and_reset()`: Verifies C-library loading, observation tensor shape `(12,)`, and dtype `float32`.
  - `test_env_stepping_and_actions()`: Tests discrete action space sampling, environment stepping, and reward calculations.
  - `test_shock_injection_in_gym()`: Validates crisis shock injection via Python and inspects post-shock market indicators.
  - `run_gym_throughput_benchmark()`: Measures end-to-end Python-to-C++ stepping throughput (>30,000 steps/sec, >4.8M agent actions/sec).

---

## 7. Build System (`CMakeLists.txt`)

- Path: `CMakeLists.txt`
- Standard: C++20 (`set(CMAKE_CXX_STANDARD 20)`).
- Compilation Flags:
  - GCC/Clang: `-Wall -Wextra -O3`
  - MSVC: `/W4 /O2 /permissive-`
  - MinGW Runtime: `-static -static-libgcc -static-libstdc++` (for self-contained DLL portability).
- Targets:
  - `lob_core` (STATIC): Compiles all core, analytics, environment, and agent source files into a reusable library.
  - `lob_shared` (SHARED): Compiles `src/bindings/lob_c_api.cpp` into `liblob_sim_core.dll` for zero-dependency Python ctypes loading.
  - `lob_sim` (EXECUTABLE): Compiles `src/main.cpp` linked with `lob_core`.
  - `test_order_book` (EXECUTABLE): Compiles `tests/test_order_book.cpp` linked with `lob_core`.
  - `test_phase2` (EXECUTABLE): Compiles `tests/test_phase2.cpp` linked with `lob_core`.
- Testing: CTest enabled (`enable_testing()`, `add_test(...)`).

---

## 8. Python & Gymnasium Integration Module (`python/env/` and `src/bindings/`)

### lob_c_api.h & lob_c_api.cpp
- Paths: `include/bindings/lob_c_api.h`, `src/bindings/lob_c_api.cpp`
- Purpose: Pure C-ABI foreign function interface exporting high-performance simulation controls to external runtimes without compiler-specific C++ name mangling or runtime ABI mismatches.
- Exported Types:
  - `CMarketState`: Fixed-size C struct mapping `midPrice`, `bidAskSpread`, `relativeSpread`, `top5BidDepth`, `top5AskDepth`, `orderImbalance`, `volatilityScore`, `liquidityIndex`, `amihudIlliquidity`, `totalTrades`, `marketVolume`, `currentTick`, `isCrashActive`, `crashCount`, `marketTrend`.
  - `CAgentState`: Fixed-size C struct mapping `agentId`, `capital`, `inventory`, `portfolioValue`, `pnl`, `activeOrdersCount`.
- Exported Functions:
  - `lob_create_simulation()`: Allocates and initializes `SimulationController` heap instance.
  - `lob_destroy_simulation()`: Deallocates controller instance.
  - `lob_reset()`: Clears and resets order book and agents.
  - `lob_step()`: Executes one multi-agent simulation tick.
  - `lob_agent_action()`: Routes discrete actions from Python to the simulated RL agent.
  - `lob_get_market_state()`: Copies market state into caller buffer in O(1) time.
  - `lob_get_agent_state()`: Copies individual agent state into caller buffer in O(1) time.
  - `lob_inject_shock()`: Injects crisis scenarios.
  - `lob_add_rl_agent()`: Registers an RL agent instance into the active simulation.

### c_bindings.py
- Path: `python/env/c_bindings.py`
- Purpose: Low-level Python `ctypes` wrapper defining struct layouts (`CMarketState`, `CAgentState`), loading `liblob_sim_core.dll`, and binding explicit argument and return types for all C functions.

### market_env.py
- Path: `python/env/market_env.py`
- Purpose: Standard Farama Gymnasium `gym.Env` implementation exposing the C++ market simulation for reinforcement learning training.
- Action Space: `spaces.Discrete(6)` (0: HOLD, 1: BUY_MARKET, 2: SELL_MARKET, 3: LIMIT_BUY, 4: LIMIT_SELL, 5: CANCEL_ALL).
- Observation Space: `spaces.Box(low=-inf, high=inf, shape=(12,), dtype=np.float32)`.
  Vector features:
  1. `mid_price_norm`: Normalized mid-price ($P_t / P_0$).
  2. `spread_norm`: Quoted spread in currency units.
  3. `relative_spread`: Quoted spread divided by mid-price.
  4. `bid_depth_norm`: Log-transformed aggregate depth of top 5 bids: $\ln(1 + D_{\text{bid}}) / 10$.
  5. `ask_depth_norm`: Log-transformed aggregate depth of top 5 asks: $\ln(1 + D_{\text{ask}}) / 10$.
  6. `order_imbalance`: OBI in $[-1.0, 1.0]$.
  7. `volatility_score`: Realized volatility of log-returns.
  8. `liquidity_index`: Composite resilience score in $[0.0, 1.0]$.
  9. `market_trend`: Classified trend (-1.0: Bearish, 0.0: Neutral, 1.0: Bullish).
  10. `inventory_norm`: Current inventory normalized by 100 shares.
  11. `pnl_norm`: Cumulative PnL normalized by $10,000.
  12. `crash_active`: Indicator flag (1.0 if flash crash active, 0.0 otherwise).
- Reward Formulation:
  $$R_t = \Delta \text{PnL}_t - \gamma \cdot (\text{Inventory}_t)^2 - \text{CrashPenalty}$$
  Balances trade profitability against holding risk and systemic crisis exposure.

---

## 9. Reinforcement Learning Module (`python/rl/`)

### networks.py
- Path: `python/rl/networks.py`
- Purpose: PyTorch neural network architectures for policy and value function approximation.
- Architectures:
  - `ActorNetwork`: Multi-layer perceptron with orthogonal initialization mapping 12-dimensional observation vectors through two 64-unit hidden layers with Tanh activations to 6 categorical action logits. Head initialized with small standard deviation (0.01) to encourage uniform exploration.
  - `CriticNetwork`: Multi-layer perceptron mapping state vectors to scalar value approximations $V(s)$. Head initialized with unit standard deviation (1.0).
  - `ActorCritic`: Combines actor and critic backbones, providing unified evaluation of sampled actions, log-probabilities, policy entropy, and state values.

### buffer.py
- Path: `python/rl/buffer.py`
- Purpose: On-policy experience replay buffer storing transitions and computing Generalized Advantage Estimation (GAE).
- Key Formulas:
  - Temporal difference residual:
    $$\delta_t = r_t + \gamma V(s_{t+1}) (1 - d_{t+1}) - V(s_t)$$
  - GAE advantage accumulator:
    $$A_t = \delta_t + (\gamma \lambda) (1 - d_{t+1}) A_{t+1}$$
  - Target returns:
    $$R_t = A_t + V(s_t)$$
  - Advantage normalization:
    $$\hat{A}_t = \frac{A_t - \mu_A}{\sigma_A + 10^{-8}}$$
- Methods:
  - `add()`: Stores state, action, log-prob, reward, value, and done flags.
  - `compute_returns_and_advantages()`: Backward pass computing discounted returns.
  - `get_generator()`: Yields mini-batches of randomly permuted transitions for PPO training epochs.

### ppo.py
- Path: `python/rl/ppo.py`
- Purpose: Complete Proximal Policy Optimization agent implementing clipped surrogate objectives, value clipping, and gradient regularization.
- Objective Functions:
  - Clipped surrogate policy objective:
    $$L^{\text{CLIP}}(\theta) = \hat{\mathbb{E}}_t \left[ \min\left( r_t(\theta) \hat{A}_t, \text{clip}(r_t(\theta), 1-\epsilon, 1+\epsilon) \hat{A}_t \right) \right]$$
    where $r_t(\theta) = \exp(\ln \pi_\theta(a_t|s_t) - \ln \pi_{\theta_{\text{old}}}(a_t|s_t))$.
  - Value function objective with clipping:
    $$L^V(\phi) = \frac{1}{2} \hat{\mathbb{E}}_t \left[ \max\left( (V_\phi(s_t) - R_t)^2, (V_{\text{clipped}}(s_t) - R_t)^2 \right) \right]$$
  - Overall PPO loss:
    $$L^{\text{PPO}}(\theta, \phi) = -L^{\text{CLIP}}(\theta) + c_1 L^V(\phi) - c_2 \mathcal{S}[\pi_\theta](s_t)$$
- Features:
  - Early stopping on approximate KL divergence ($\text{approx\_kl} > 1.5 \times \text{target\_kl}$).
  - Gradient norm clipping to 0.5 via `torch.nn.utils.clip_grad_norm_`.
  - Model checkpointing via `save()` and `load()`.

### train.py
- Path: `python/rl/train.py`
- Purpose: Main training runner executing on-policy rollouts directly against the compiled C++ market simulation.
- Execution Metrics:
  - Collects 256-step rollout buffers across 142 simulated agents.
  - Runs 4 epochs of mini-batch gradient updates per iteration.
  - Achieves over 1,800 environment steps per second during complete PPO training.
  - Serializes trained policy weights to `data/results/ppo_market_maker.pt`.

### gpu_agent_engine.py
- Path: [gpu_agent_engine.py](file:///c:/Users/Dhruva%20G%20Shankar/Major_Proj/python/rl/gpu_agent_engine.py)
- Purpose: Vectorized high-throughput multi-agent decision engine accelerating bulk policy inference via PyTorch on CUDA / GPU or multi-threaded CPU.
- Key Classes:
  - `GPUVectorAgentEngine`:
    - Automatically discovers target device (`cuda` if available, otherwise vectorized `cpu`).
    - Loads pre-trained Actor-Critic checkpoints.
    - `batch_act(states, deterministic)`: Ingests observation tensors $\mathbf{S} \in \mathbb{R}^{B \times 12}$ for $B \in [10^3, 10^5]$ agents simultaneously, returning vector actions in $O(1)$ batch time.
    - `benchmark_throughput(batch_size, num_batches)`: Measures raw actions/second throughput (>6,000,000 actions/sec).
  - `ConcurrentMarketSimulator`:
    - Simulates $K$ parallel market environments concurrently, dispatching bulk agent observations into the GPU engine.
    - Achieves over 2,500,000 concurrent agent decisions per second.

### test_ppo_training.py
- Path: `tests/test_ppo_training.py`
- Purpose: Complete test suite validating network forward passes, GAE advantage computations, PPO update descent, checkpoint serialization/deserialization, and an end-to-end 512-timestep training run.

### test_scenarios.cpp
- Path: `tests/test_scenarios.cpp`
- Purpose: C++ test suite validating `ScenarioManager` configuration, scenario transitions, and metrics accumulation across all 5 standard crisis scenarios.

### test_batch_experiments.py
- Path: `tests/test_batch_experiments.py`
- Purpose: Python test suite validating single scenario runs, multi-scenario batch execution with JSON/CSV export, and market maker population density sweeps.

### test_analytics.cpp
- Path: `tests/test_analytics.cpp`
- Purpose: C++ test suite validating `MetricsCalculator` (Kyle's lambda, Amihud illiquidity), `AnalyticsEngine` (qualitative insight generation and fragility scoring), and `ReportGenerator` (exporting Markdown, Text, JSON, and CSV).

### test_visualization.py
- Path: `tests/test_visualization.py`
- Purpose: Python verification suite asserting end-to-end rendering and file existence of static PNG figures and interactive Plotly HTML dashboards.

### test_advanced_econometrics.py
- Path: `tests/test_advanced_econometrics.py`
- Purpose: Unit test suite validating VPIN toxicity calculation, non-linear price impact surface fitting, parametric/historical tail risk (VaR/CVaR), critical slowing down detection, and automated JSON export.

### test_gpu_agent_engine.py
- Path: `tests/test_gpu_agent_engine.py`
- Purpose: Benchmarking test suite validating `GPUVectorAgentEngine` batching across 10,000 to 100,000 agents, asserting throughput exceeds 1,000,000 actions/sec, and testing `ConcurrentMarketSimulator`.

### test_cli.py
- Path: `tests/test_cli.py`
- Purpose: Automated integration test suite validating subcommands of `cli.py` (`run`, `scale-bench`, `analyze`, `report`, `--help`).

---

## 10. Scenario Experiments & Stress Testing Suite (`python/scenarios/`)

### scenario_runner.py
- Path: `python/scenarios/scenario_runner.py`
- Purpose: Automated batch execution engine orchestrating systematic crisis experiments, parameter sensitivity sweeps, and multi-agent resilience benchmarking.
- Core Capabilities:
  - `run_single_experiment()`: Simulates a designated crisis scenario (`BASELINE`, `SELL_SHOCK`, `LIQUIDITY_FREEZE`, `VOLATILITY_SPIKE`, `MARKET_PANIC`), collects step-level time series data, and compiles execution summaries.
  - `run_all_scenarios()`: Executes comparative trials across all 5 market conditions using the trained PPO agent, outputting:
    - Structured summary comparison: `data/results/scenario_comparison.json`.
    - Granular tick-by-tick telemetry: `data/results/scenario_telemetry.csv`.
  - `run_market_maker_resilience_sweep()`: Sweeps liquidity provider counts ($N_{\text{MM}} \in [1, 2, 5, 10, 15]$) under systemic market panic to determine critical thresholds for liquidity preservation and flash crash suppression.
    - Exports sensitivity metrics to `data/results/market_maker_resilience_sweep.json`.

---

## 11. Analytics, Visualization & Reporting Engine (`python/visualization/`)

### generate_plots.py
- Path: `python/visualization/generate_plots.py`
- Purpose: Automated charting engine generating high-resolution publication-grade PNG diagrams (300 DPI) and standalone interactive Plotly HTML dashboards.
- Visualizations Implemented:
  1. **Bid-Ask Spread Dynamics Across Scenarios** (`spread_expansion_time_series.png` / `.html`):
     - Renders multi-scenario spread curves highlighting the shock onset at tick 40.
  2. **Order Book Depth Decay Curves** (`depth_decay_curves.png` / `.html`):
     - Visualizes cumulative depth across levels 1 to 5 from mid-price comparing pre-shock, crisis freeze, and post-shock recovery states.
  3. **Market Maker Resilience Curve** (`market_maker_resilience_curve.png` / `.html`):
     - Dual-axis sensitivity curve displaying peak drawdown (%) suppression and minimum liquidity index preservation vs Market Maker count ($N_{\text{MM}}$).
  4. **Systemic Liquidity Crisis Dashboard** (`crisis_simulation_dashboard.png` / `.html`):
     - 4-panel multi-metric surveillance dashboard displaying Mid-Price Trajectories, Bid-Ask Spread Dynamics, Composite Liquidity Index ($[0.0, 1.0]$), and Peak Drawdown bar charts by crisis regime.
- Driver:
  - `generate_all_reports_and_plots()`: Parses `scenario_telemetry.csv`, `scenario_comparison.json`, and `market_maker_resilience_sweep.json`, writes all 4 PNG and 4 HTML artifacts to `data/results/`.

---

## 12. Advanced Big-Data Econometrics & Fragility Engine (`python/analytics/`)

### advanced_econometrics.py
- Path: [advanced_econometrics.py](file:///c:/Users/Dhruva%20G%20Shankar/Major_Proj/python/analytics/advanced_econometrics.py)
- Purpose: High-throughput econometric analytics engine computing institutional trade toxicity, dynamic price impact surfaces, tail risk, and bifurcation indicators.
- Core Econometric Models:
  1. **Volume-Synchronized Probability of Toxicity (VPIN)** (Easley, Lopez de Prado, O'Hara 2012):
     - Discretizes order flow into constant volume buckets $V$.
     - Signs trade volume via the tick rule to compute rolling order imbalance:
       $$\text{VPIN}_\tau = \frac{\sum_{k=\tau-N+1}^\tau |V_k^B - V_k^S|}{N \times V}$$
     - Dispatches alerts if $\text{VPIN} > 0.40$, signaling toxic institutional selling preceding flash crashes.
  2. **Non-Linear Price Impact Surface**:
     - Fits empirical price dislocation $\Delta P = \lambda \cdot Q^\alpha \cdot \tau^{-\beta}$ via log-linearized least squares regression.
  3. **Tail Risk Metrics (Value-at-Risk & Expected Shortfall)**:
     - Computes 95% and 99% VaR and CVaR (Expected Shortfall) on returns, quantifying catastrophic drawdown probabilities during liquidity dry-ups.
  4. **Critical Slowing Down (Bifurcation Early Warning)**:
     - Measures rolling lag-1 autocorrelation $\text{AR}(1)$ and variance of liquidity indicators. Spikes in $\text{AR}(1) \to 1.0$ act as warning indicators of impending market phase collapse.

---

## 13. Unified Command-Line Interface (`python/cli/` & `cli.py`)

### cli.py
- Path: [cli.py](file:///c:/Users/Dhruva%20G%20Shankar/Major_Proj/cli.py)
- Purpose: Root command-line executable providing unified access to large-scale simulations, automated parameter sweeps, training, econometrics, and reporting.

### commands.py
- Path: [commands.py](file:///c:/Users/Dhruva%20G%20Shankar/Major_Proj/python/cli/commands.py)
- Purpose: Subcommand handlers and argument parsing:
  - `run`: Configures and runs a single simulation with custom duration, agent population, and crisis shock.
  - `scale-bench`: Runs massive scalability benchmarks evaluating GPU/vector policy inference throughput and concurrent market simulation throughput across up to 1,000,000 decisions.
  - `batch`: Executes automated stress testing battery across all 5 crisis regimes.
  - `train`: Executes PPO reinforcement learning training loop on the live C++ market simulation.
  - `analyze`: Computes the advanced econometric suite across scenario telemetry CSVs and exports summary JSON.
  - `report`: Generates static PNG diagrams and interactive Plotly HTML dashboards.

---

## 14. Research-Grade Empirical Battery (`python/scenarios/research_battery.py`)

### research_battery.py
- Path: [research_battery.py](file:///c:/Users/Dhruva%20G%20Shankar/Major_Proj/python/scenarios/research_battery.py)
- Purpose: Standalone 20-minute research-grade empirical execution protocol for thesis findings and academic publication.
- Execution Stages:
  1. **2D Phase Transition Grid Sweep**:
     - Evaluates 4 crisis regimes (`SELL_SHOCK`, `LIQUIDITY_FREEZE`, `VOLATILITY_SPIKE`, `MARKET_PANIC`) across 8 Market Maker density levels ($N_{\text{MM}} \in [1, 20]$) and 7 shock multipliers ($[1.0\times, 5.0\times]$) with 10 stochastic seeds per configuration (2,240 episodes, 2,240,000 ticks).
     - Exports tabular bifurcation data to `data/results/research/phase_transition_surface.csv`.
  2. **Multi-Seed PPO Reinforcement Learning**:
     - Trains 8 independent PPO policies across 320,000 total environment steps with distinct random seeds under market panic.
     - Logs reward trajectories, entropy curves, and saves the top-performing checkpoint to `data/results/research/best_research_ppo.pt`.
  3. **Out-of-Sample Policy Evaluation & Hypothesis Testing**:
     - Cross-evaluates all 8 policies across 4,500 unseen shock episodes against a heuristic market-making baseline.
     - Performs Welch's two-sample t-test ($t = -111.57, p < 0.001$) and two-sample Kolmogorov-Smirnov test ($D = 0.9822, p < 0.001$) to establish statistical significance.
  4. **Heavy-Tail Econometrics & Early Warning**:
     - Volume-Synchronized Probability of Toxicity (VPIN): Mean 0.2973, peak toxicity 0.5200.
     - Non-linear price impact surface calibration: $\Delta P = \lambda Q^\alpha \tau^{-\beta}$ with $\lambda = 0.02, \alpha = 0.50, \beta = 0.25, R^2 = 1.000$.
     - Extreme tail risk: 99% Value-at-Risk ($0.0010$) and 99% Expected Shortfall / CVaR ($0.0012$).
     - Critical Slowing Down (CSD): Peak lag-1 autocorrelation $\text{AR}(1) = 0.816$ confirming bifurcation risk preceding systemic collapse.
  5. **Publication Figures & Interactive Dashboard**:
     - Generates 300 DPI figures: `phase_transition_heatmap.png` and `rl_learning_curves_bands.png`.
     - Generates Plotly HTML dashboard: `research_dashboard.html`.
     - Exports complete statistical metrics to `data/results/research/research_summary.json`.



