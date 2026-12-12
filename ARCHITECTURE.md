# Liquidity Lab — System Architecture Specification

## 1. Executive Overview

**Liquidity Lab** is a high-performance, modular simulation architecture engineered to investigate systemic liquidity collapse dynamics in financial limit order book (LOB) markets. The system couples an authoritative, deterministic C++20 continuous double auction matching engine with a scalable, distributed multi-agent compute layer that supports vectorized CPU SIMD execution, GPU tensor registers, and multi-machine network clustering.

```mermaid
graph TD
    subgraph "Distributed Agent & Compute Layer"
        AG_P["PopulationGenerator (1k - 100k Agents)"] --> WRK_1["Worker 1 (AgentWorker / RemoteWorker)"]
        AG_P --> WRK_2["Worker 2 (AgentWorker / RemoteWorker)"]
        AG_P --> WRK_K["Worker K (AgentWorker / RemoteWorker)"]
        
        WRK_1 --> BACK_1["ComputeBackend (CPUBackend / GPUBackend)"]
        WRK_2 --> BACK_2["ComputeBackend (CPUBackend / GPUBackend)"]
        WRK_K --> BACK_K["ComputeBackend (CPUBackend / GPUBackend)"]
    end

    subgraph "Communication & Serialization Layer"
        WRK_1 -- "IPC Pipe / Framed TCP" --> PROTO["WorkerCommunicationProtocol (4-byte length prefix)"]
        WRK_2 -- "IPC Pipe / Framed TCP" --> PROTO
        WRK_K -- "IPC Pipe / Framed TCP" --> PROTO
        PROTO --> SCHED["DeterministicEventScheduler (Tie-Breaking & Event Ordering)"]
    end

    subgraph "Authoritative Core Matching Engine"
        SCHED --> COORD["SimulationCoordinator / NetworkDistributedCoordinator"]
        COORD --> CABI["C-ABI Export Boundary (lob_c_api.h / .cpp)"]
        CABI --> LOB["Authoritative C++20 Limit Order Book (Price-Time Priority)"]
        LOB --> MATCH["Continuous Double Auction & Trade Generation"]
        MATCH --> DEPTH["L1-L5 Depth Registers & Trade Logs"]
    end

    subgraph "Econometric & Research Suite"
        DEPTH --> ANA["Advanced Econometrics Suite"]
        ANA --> VPIN["VPIN & Kyle's Lambda"]
        ANA --> REC["RecoveryAnalyzer (Price vs Liq Divergence)"]
        ANA --> DASH["Interactive Master Research Dashboard (HTML5)"]
    end
```

---

## 2. Core Architectural Subsystems

### 2.1 Authoritative Limit Order Book Core (C++20)
- **Design Rule:** The C++20 limit order book remains the **single source of truth** for all order matching, price determination, and depth accounting. No GPU or distributed worker executes order matching.
- **Key Modules:**
  - `src/order_book.cpp` & `include/lob/order_book.hpp`: Implements red-black tree / doubly-linked list price-time priority matching.
  - `include/bindings/lob_c_api.h` & `src/bindings/lob_c_api.cpp`: Pure C-ABI boundary exporting memory-safe function pointers:
    - `lob_submit_order(...)`: Submits limit or market orders with immediate fill reporting.
    - `lob_cancel_order(...)`: Cancels active resting quotes by order ID.
    - `lob_step_market(...)`: Advances time tick and matches crossing orders.
    - `lob_get_recent_trades(...)`: Blits recent trade records into caller buffers.
    - `lob_get_level_depths(...)`: Extracts cumulative contract depth across L1–L5 bid and ask tiers.
  - **Shared Library:** Compiled as `build/liblob_sim_core.dll` using MinGW GCC C++20.

### 2.2 Modular Compute Backend Subsystem
- **Design Rule:** Modular compute abstraction separating agent decision logic from underlying hardware accelerators.
- **Key Modules (`python/compute/`):**
  - `backend.py`: Defines the `ComputeBackend` abstract base class with:
    - `CPUBackend`: High-throughput vectorized NumPy SIMD operations processing contiguous agent state matrices.
    - `GPUBackend`: PyTorch tensor registers with memory pinning, asynchronous device transfers, and fallback handling.
  - `gpu_rng.py`: Vectorized counter-based Philox-4x32 parallel RNG guaranteeing independent, reproducible pseudo-random streams per agent.
  - `benchmarks.py`: Controlled micro-benchmarks comparing decision throughput across 1,000, 10,000, and 100,000 agents.

### 2.3 Distributed & Network Execution Layer
- **Design Rule:** Scale agent decision processing across multiple physical cores or separate machines without sacrificing determinism.
- **Key Modules (`python/distributed/` & `python/network/`):**
  - `coordinator.py` (`SimulationCoordinator`): Orchestrates local multi-core worker processes via multiprocessing pipes.
  - `protocol.py`: 4-byte length-prefixed binary message framing with strict header schemas (`sim_id`, `worker_id`, `tick_id`, `sequence_num`, `timestamp`).
  - `registry.py` (`WorkerRegistry`, `WorkerHealthMonitor`): Manages worker registration, heartbeats, and fault detection.
  - `remote_worker.py` (`RemoteWorker`): Independent TCP socket worker executing agents remotely.
  - `distributed_coordinator.py` (`NetworkDistributedCoordinator`): Central socket server hosting the authoritative LOB, enforcing deterministic event sequencing and JSON state checkpointing.
  - `scheduler.py` (`DeterministicEventScheduler`, `DeterministicRNGStream`): Enforces tie-breaking on `(priority ASC, agent_id ASC, sequence_id ASC)` and derives isolated RNG seeds via SHA-256.

### 2.4 Agent Population & Large-Scale Simulation
- **Design Rule:** Support heterogeneous agent populations up to 100,000+ agents without manual instantiation.
- **Key Modules (`python/population/`):**
  - `generator.py` (`PopulationGenerator`, `PopulationConfig`): Parameterized generator producing market makers, noise traders, momentum traders, liquidity traders, and institutional sellers with individualized risk parameters.
  - `batch_manager.py` (`BatchSimulationManager`): Executes multiple simultaneous independent market simulations concurrently across worker processes.
  - `scaling_study.py`: Evaluates computational scalability, throughput, and memory scaling from 1k to 100k agents.

### 2.5 Systematic Crisis Research & Econometric Suite
- **Key Modules (`python/scenarios/` & `python/analytics/`):**
  - `systematic_crisis_research.py`: Factorial parameter sweeps across market maker density ($N_{\text{MM}}$), shock intensity, and 5 crisis regimes (`BASELINE`, `SELL_SHOCK`, `LIQUIDITY_FREEZE`, `VOLATILITY_SPIKE`, `MARKET_PANIC`).
  - `recovery.py` (`RecoveryAnalyzer`): Rigorous tracking of price recovery vs true liquidity recovery, identifying the **recovery divergence gap**.
  - `advanced_econometrics.py`: Kyle's lambda, Amihud illiquidity, VPIN, empirical price impact surfaces, tail risk (VaR/CVaR), and Critical Slowing Down (CSD).

### 2.6 Interactive Visual Analytics Dashboard
- **Key Modules (`python/visualization/`):**
  - `generate_master_dashboard.py`: Consolidates all empirical research results into `research/figures/research_dashboard.html`, rendering interactive charts for all 10 project dimensions using Chart.js.

---

## 3. Dataflow & Execution Lifecycle

1. **Initialization:**
   - The coordinator initializes the authoritative C++ matching engine (`lob_create_simulation_seeded`).
   - The population generator constructs $N$ heterogeneous agents and partitions them across $K$ workers.
2. **Tick Broadcasting:**
   - At tick $t$, the coordinator extracts the latest market state (`CMarketState`) and recent trades from the C++ LOB.
   - Observations are broadcast to all workers via framed TCP or IPC pipes.
3. **Parallel Agent Execution:**
   - Each worker feeds observations into its `ComputeBackend` (CPU SIMD or GPU tensor registers).
   - Agents compute quotes, aggressive orders, or cancellations.
4. **Deterministic Event Sequencing:**
   - Action batches are returned to the coordinator.
   - The `DeterministicEventScheduler` sorts all actions into an authoritative priority queue:
     $$\text{Priority: } \text{SYSTEM\_SHOCK} < \text{CANCEL} < \text{MODIFY} < \text{PASSIVE\_QUOTE} < \text{AGGRESSIVE\_ORDER}$$
5. **Authoritative Matching:**
   - Actions are injected into the C++ engine (`lob_submit_order`, `lob_cancel_order`).
   - The engine steps time (`lob_step_market`) and resolves crossing trades.
6. **Telemetry & Recovery Analysis:**
   - L1–L5 depths and trade records are queried.
   - `RecoveryAnalyzer` updates recovery state and phantom divergence gap metrics.
