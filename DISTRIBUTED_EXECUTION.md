# Liquidity Lab — Distributed Simulation Across Computing Resources

## 1. Executive Summary

Phase 8 extends Liquidity Lab from local multiprocessing to **genuine distributed execution across independent network processes and physical machines**. 

The distributed architecture guarantees:
1. **Single Authoritative Matching Engine:** The market is hosted by a single central coordinator hosting the C++20 limit order book. Remote nodes never execute independent matching engines for the same instrument.
2. **Deterministic Event Sequencing:** Regardless of network arrival order or socket latency jitter, actions are sorted deterministically using a multi-attribute priority queue before C++ execution.
3. **Robust Communication Protocol:** Custom binary-framed TCP protocol preventing message corruption, action loss, and duplicate order execution.
4. **Fault Tolerance & Checkpointing:** Real-time worker heartbeat monitoring, stale worker eviction, and automated JSON state checkpointing.

```mermaid
sequenceDiagram
    autonumber
    participant W1 as RemoteWorker 1 (Node A)
    participant W2 as RemoteWorker 2 (Node B)
    participant C as NetworkDistributedCoordinator
    participant LOB as Authoritative C++ LOB Engine

    Note over W1,C: Registration & Handshake
    W1->>C: REGISTER(WorkerID, NumAgents, Host, PID)
    W2->>C: REGISTER(WorkerID, NumAgents, Host, PID)
    C-->>W1: ACK_REGISTRATION(SimID, MarketConfig)
    C-->>W2: ACK_REGISTRATION(SimID, MarketConfig)

    loop Every Simulation Tick (t = 1..T)
        C->>LOB: lob_get_market_state() & lob_get_level_depths()
        LOB-->>C: Current Mid-Price, Spread, Depth
        C->>W1: OBSERVATION_BROADCAST(Tick t, MarketObservation)
        C->>W2: OBSERVATION_BROADCAST(Tick t, MarketObservation)
        
        par Agent Decisions on Remote Nodes
            W1->>W1: Compute Actions (CPU/GPU Tensor Backend)
            W2->>W2: Compute Actions (CPU/GPU Tensor Backend)
        end
        
        W1->>C: ACTION_BATCH(Worker 1, Tick t, Seq N, Actions)
        W2->>C: ACTION_BATCH(Worker 2, Tick t, Seq M, Actions)
        
        Note over C: Deterministic Tie-Breaking & Sequencing
        C->>C: DeterministicEventScheduler.sort()
        C->>LOB: lob_submit_order() & lob_cancel_order()
        C->>LOB: lob_step_market()
        LOB-->>C: Matched Trades & New Book State
    end
```

---

## 2. Network Communication Protocol

Located in `python/network/protocol.py`, all network communication utilizes a **4-byte length-prefixed framing protocol** over persistent TCP sockets:

### 2.1 Packet Binary Wire Format
```
+-------------------+---------------------------------------------------------+
| Length (4 Bytes)  | Serialized JSON Payload (UTF-8)                         |
| uint32 (Big-End)  | { header: {...}, body: {...} }                          |
+-------------------+---------------------------------------------------------+
```

### 2.2 Standard Message Header Schema (`NetworkMessageHeader`)
Every transmission includes strict tracking attributes to guarantee deduplication and sequence auditability:
- `simulation_id` (str): UUID identifying the active experimental trial.
- `message_id` (str): Globally unique UUID for every packet.
- `message_type` (str): Enumerated payload type (`REGISTER`, `HEARTBEAT`, `OBSERVATION`, `ACTIONS`, `EXECUTION_REPORT`, `CHECKPOINT`, `SHUTDOWN`).
- `worker_id` (str): Unique identifier of the transmitting or receiving node.
- `tick_id` (int): Simulation tick counter.
- `sequence_number` (int): Monotonically increasing per-worker counter to prevent duplicate action processing.
- `timestamp` (float): High-resolution Unix timestamp (seconds).

---

## 3. Worker Lifecycle & Health Monitoring

Located in `python/network/registry.py`:
- **Worker Registration (`WorkerRegistry`):** Tracks registered workers, assigned agent ID partitions, IP addresses, ports, and hardware capabilities.
- **Health & Heartbeat Monitoring (`WorkerHealthMonitor`):**
  - Remote workers transmit periodic `HEARTBEAT` messages.
  - The coordinator tracks `last_heartbeat` timestamps.
  - Workers failing to respond within `heartbeat_timeout_sec` (default: 5.0s) are flagged as `DEAD`.
  - Stale worker agent allocations can be reassigned or gracefully liquidated to protect market integrity.

---

## 4. Deterministic Event Sequencing & Distributed Correctness

A fundamental risk in distributed simulations is network jitter altering the arrival sequence of orders, producing non-deterministic outcomes. Liquidity Lab eliminates this through two layers:

1. **Deterministic RNG Partitioning (`DeterministicRNGStream`):**
   - Agent random seeds are derived via cryptographic SHA-256:
     $$\text{Seed}_{\text{agent}} = \text{SHA256}(\text{MasterSeed} \parallel \text{AgentID} \parallel \text{Tag})$$
   - Agents partitioned on Machine 1 generate the identical random sequences regardless of whether they run locally or remotely.
2. **Deterministic Priority Queue Tie-Breaking (`DeterministicEventScheduler`):**
   - Actions collected from all remote workers are staged in a tick-buffer.
   - Events are sorted according to a deterministic 3-tuple:
     $$\text{Event Order} = (\text{Priority ASC}, \text{AgentID ASC}, \text{SequenceID ASC})$$
   - Priority hierarchy:
     1. `SYSTEM_SHOCK (Priority 0)`
     2. `ORDER_CANCELLATION (Priority 1)`
     3. `ORDER_MODIFICATION (Priority 2)`
     4. `PASSIVE_LIMIT_QUOTE (Priority 3)`
     5. `AGGRESSIVE_MARKET_ORDER (Priority 4)`

---

## 5. Checkpointing & State Recovery

The `NetworkDistributedCoordinator` implements state checkpointing:
- **On-Demand & Periodic Checkpoints:** Exports full engine state, tick number, active agent inventory balances, resting order counts, and trade logs to `checkpoint_tick_<T>.json`.
- **Integrity Validation:** Validates cumulative order volume and trade counts against the C++ engine before persisting state to disk.

---

## 6. Execution Modes Comparison

Liquidity Lab supports three verified deployment models:

| Execution Model | Agent Layer | Communication | Matching Engine | Use Case |
| :--- | :--- | :--- | :--- | :--- |
| **1. Single-Process** | In-process Python | Direct memory calls | Authoritative C++ LOB | Unit testing, rapid debugging, algorithmic validation |
| **2. Local Multiprocessing** | $K$ Python worker processes | OS bidirectional pipes | Authoritative C++ LOB | Multi-core workstations (up to 20 cores, $>157\text{k}$ orders/s) |
| **3. Network Distributed** | Remote nodes (`RemoteWorker`) | 4-byte framed TCP | Authoritative C++ LOB | Multi-machine clusters, large population partitions |

---

## 7. Verification & Automated Tests

Automated integration tests in `tests/test_remote_distributed.py` verify:
1. TCP server/client socket binding, handshake, and registration protocol.
2. Binary framing encode/decode integrity under TCP packet fragmentation.
3. Multi-worker action aggregation and deterministic trade matching in the C++ engine.
4. JSON checkpoint creation, serialization, and disk export.
