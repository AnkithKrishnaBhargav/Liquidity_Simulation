# Architecture — liquidity-sim

Companion implementation for the thesis **Simulating Liquidity Collapse in Limit Order Book Markets Using Multi-Agent Reinforcement Learning**.

This document describes the system as it exists in the repository. Phase history and deviations live in [`REPO_STATE.md`](REPO_STATE.md). Setup and commands live in [`README.md`](README.md).

---

## 1. Purpose

`liquidity-sim` is a discrete-tick limit-order-book (LOB) market. Heterogeneous agents submit orders to a price-time-priority book. Named shocks can drain liquidity, freeze market-maker quotes, spike volatility, or trigger a panic. Analytics score spread, depth, a Kyle-lambda liquidity index, and flash-crash risk. Local PPO uses Stable-Baselines3; distributed scenario sweeps and PPO use Ray / RLlib. A Streamlit dashboard configures, runs, and compares simulations.

The design is a **single simulation kernel** (`SimulationController` + `MarketEnvironment`) reused by:

| Path | Who owns it |
|---|---|
| CLI run | `scripts/run_simulation.py` |
| Dashboard run | `src/dashboard/runner.py` (daemon thread) |
| Local PPO training | `scripts/train_ppo.py` via `LOBTradingEnv` |
| GPU/CPU batched inference | `GPUBatchEngine` inside the tick loop |
| Distributed scenario batch | Ray `ComputeNode` / `ScenarioScheduler` |
| Distributed PPO | `src/distributed/rllib_ppo.py` |

---

## 2. Tech stack (locked)

Do not swap these. See `.cursor/rules/tech-stack.mdc`.

| Concern | Choice |
|---|---|
| Language | Python 3.10+ |
| RL | PyTorch, Gymnasium, Stable-Baselines3 (local debug), RLlib (distributed) |
| Distributed compute | Ray + Ray RLlib |
| GPU | CUDA via `torch.cuda.is_available()`, CPU fallback — never fail a run solely because CUDA is missing |
| Numerics | NumPy, Pandas, SciPy |
| Config | JSON (`config/rl.json`) and YAML (scenarios); validated with Pydantic |
| Storage | CSV/Parquet intended for ticks; JSON for configs and run metrics. SQLite is in the locked stack but **not implemented** — run metadata is `status.json` / `run_meta.json` / `metrics.json` |
| Visualization | Plotly (dashboard), Matplotlib (static HTML reports) |
| Dashboard | Streamlit |
| Testing | pytest (`pythonpath = .`) |

The RL split is mandatory: **SB3 for single-agent local debug**, **RLlib for distributed training**. They share `LOBTradingEnv`; they do not share a trainer.

---

## 3. Repository layout

```
liquidity-sim/
├── config/
│   ├── default_scenario.yaml      # 50 agents, 500 ticks, no shock
│   ├── rl.json                    # PPO reward weights and env knobs
│   └── scenarios/                 # named shocks (sell_shock, …)
├── data/                          # gitignored outputs (except .gitkeep)
│   ├── runs/<run_id>/             # ticks.csv, metrics.json, …
│   ├── models/                    # SB3/RLlib checkpoints
│   └── tb_logs/                   # TensorBoard (SB3)
├── scripts/                       # CLI entry points
├── src/
│   ├── market/                   # LOB, matching, market state
│   ├── agents/                    # TradingAgent + strategies + RLAgent
│   ├── sim/                       # tick loop, config, scenarios
│   ├── shocks/                    # named shock strategies
│   ├── analytics/                 # per-tick + cross-run + HTML reports
│   ├── rl/                        # Gymnasium env, reward, batched inference
│   ├── distributed/               # Ray scheduler, aggregator, RLlib PPO
│   └── dashboard/                 # Streamlit UI
└── tests/
```

Imports resolve from the repository root (`import src.market`). Scripts insert that path themselves; pytest sets it in `pytest.ini`.

---

## 4. Layered architecture

Five thesis layers plus the sim loop and UI that glue them.

```
  ┌─────────────────────────────────────────────────────────────────┐
  │  UI / reports                                                   │
  │  src/dashboard/     Streamlit + Plotly                         │
  │  src/analytics/     liquidity, volatility, crash, HTML reports  │
  └──────────────────────────────┬────────────────────────────────┘
                                   │  ticks.csv / metrics.json
  ┌──────────────────────────────▼────────────────────────────────┐
  │  Distribution layer            src/distributed/               │
  │  ScenarioScheduler, LoadBalancer, ResultAggregator, RLlib PPO   │
  │  scripts/run_distributed.py                                      │
  └──────────────────────────────┬────────────────────────────────┘
                                   │  jobs / checkpoints
  ┌──────────────────────────────▼────────────────────────────────┐
  │  Compute layer                 src/rl/batch_inference.py      │
  │                                src/distributed/scheduler.py     │
  │  GPUBatchEngine  — one policy forward on CUDA, else CPU          │
  │  ComputeNode      — Ray actor wrapping SimulationController        │
  └──────────────────────────────┬────────────────────────────────┘
                                   │  actions / rollouts
  ┌──────────────────────────────▼────────────────────────────────┐
  │  Learning layer                src/rl/                        │
  │  LOBTradingEnv, RewardEngine, encode_observation               │
  │  train_ppo.py (SB3, local)  |  rllib_ppo.py (cluster)          │
  └──────────────────────────────┬────────────────────────────────┘
                                   │  Observation / Action
          ┌────────────────────────┴────────────────────────┐
          │                                                 │
  ┌───────▼──────────────────┐              ┌────────────▼─────────┐
  │  Agent layer              │  observe /   │  Market layer         │
  │  src/agents/              │  decide /    │  src/market/         │
  │  TradingAgent             │  place_order │  OrderBook           │
  │  MarketMaker, Momentum,   │              │  MatchingEngine      │
  │  Liquidity, Noise,        │              │  MarketEnvironment    │
  │  Institutional, RLAgent  │              │  src/sim/  controller │
  └───────────────────────────┘              │  src/shocks/ shocks  │
                                               └───────────────────────┘
```

### Package dependencies

Dependencies point **down** toward the market. Analytics and the dashboard read artifacts; they do not own the book.

```
dashboard ──────────► sim ──► agents ──► market
     │                 │          ▲
     │                 ├──► shocks
     │                 └──► rl (GPUBatchEngine, RLAgent)
     │
analytics ──────────► (ticks.csv / metrics.json)
     ▲
distributed ──► sim (ComputeNode runs SimulationController)
     └──► rl (RLlib registers LOBTradingEnv)
```

`src/rl` depends on `src/agents` and `src/market` (the Gym env *is* a market plus background agents). `src/agents/rl_agent.py` depends on `src/rl.env` for encoding and action mapping. That is the only intentional cycle (agent ↔ rl); keep it at encode/decode, not training.

---

## 5. Tick loop (the kernel)

Every run — CLI, dashboard thread, or Ray worker — is one `SimulationController` owning one `MarketEnvironment` and a list of `TradingAgent`s.

### Lifecycle

```
SimulationConfig  ──►  initialize_simulation
                            │
                            ├─ seed RNG (random + numpy)
                            ├─ MarketEnvironment.initialize(seed_orders)
                            ├─ build rule-based agents from agent_mix
                            ├─ optionally append N RLAgents sharing one PPO
                            ├─ ScenarioManager.load_scenario (if named)
                            ├─ MarketShock.bind_agents
                            └─ updateEnvironment()   # tick-0 snapshot
                                      │
                        start_simulation
                            │  for tick in 1..market_duration
                            │       _run_tick(seed)
                            │
                            └─ _flush_ticks() → ticks.csv + metrics.json
```

### One tick (`_run_tick`)

Order of operations is load-bearing. A mixed shuffle let takers hit MM quotes after makers had already acted, leaving a one-sided book at snapshot time (NaN spread, exploded liquidity). Current order:

```
1. Shuffle agents (seed + time_step) for matching fairness only.
2. If >1 RLAgent share the same policy: one GPUBatchEngine forward.
3. Takers act (observe → decide → place_order / cancel).
4. sync_resting_fills for every agent (maker fills credited).
5. Makers act (cancel/replace quotes).
6. If still one-sided and not in a liquidity freeze: optional same-tick MM refresh.
7. ScenarioManager.maybe_inject  — shock after quoting so stress is visible at tick-end.
8. MarketEnvironment.simulation_tick()  — clock += 1, recompute mid/spread/depth.
9. Decrement liquidity_freeze_remaining if > 0.
10. updateEnvironment()  — rolling vol, liquidity_index, crash_flag.
11. Append one row to ticks.csv (live-readable; flushed again at end).
```

Matching is **continuous**, not a per-tick call auction. Each `place_order` immediately calls `MarketEnvironment.process_order` → `MatchingEngine.match`. Unfilled limit quantity rests; unfilled market quantity expires.

CSV tick numbers are `time_step` **after** `simulation_tick`. Shock triggers keyed `"at tick N"` therefore match `time_step + 1` *before* the clock advances (clock 49 → logged tick 50). Do not drop that map.

---

## 6. Market layer (`src/market/`)

| Type | Role |
|---|---|
| `Side` / `OrderType` | `BUY`/`SELL`, `LIMIT`/`MARKET` |
| `Order` | Validated dataclass: id, agent_id, side, price, quantity, timestamp, type. Limit requires price; market forbids it. |
| `OrderBook` | Bid/ask price levels, FIFO (timestamp) at each price. `add_order`, cancel, `best_bid`/`best_ask`, depth, `is_two_sided`. |
| `Trade` | Immutable fill: price, qty, buy_id, sell_id. |
| `MatchingEngine.match` | Price-time matching. Full/partial fills mutate remaining quantities. `last_slippage` is adverse VWAP vs the pre-match best quote (market orders). |
| `MarketEnvironment` | Owns book + engine + derived state. `process_order` matches then rests leftover limit qty. `initialize` seeds synthetic two-sided limits around `reference_price` (default 100). |

Derived state recomputed after every order and every `simulation_tick`:

- `mid_price` — midpoint of best bid/ask; remaining quote if one-sided; reference if empty
- `bid_ask_spread` — `None` when one-sided or empty
- `market_depth` — top `depth_levels` (default 5) of `(price, qty)`
- `order_imbalance` — `(bid_qty − ask_qty) / (bid_qty + ask_qty)` over visible depth
- `market_volume` — cumulative executed quantity
- `volatility` — written by the controller (rolling mid-return std + optional `volatility_boost`)
- Shock fields: `liquidity_freeze_remaining`, `sell_shock_remaining`, `sell_shock_spread_mult`, pin/ask prices

`is_two_sided` is true only when both sides have resting quantity. Liquidity analytics treat a one-sided book as index `0.0` (no two-sided liquidity), not as infinite liquidity.

---

## 7. Agent layer (`src/agents/`)

### Contract

Every trader is a `TradingAgent`:

1. `observe(market)` → `Observation` (spread, depth, volatility, imbalance, own inventory, mid). Agents **copy** market fields; they do not recompute them.
2. `decide(obs)` → `Action` (`BUY`, `SELL`, `LIMIT_ORDER`, `CANCEL`, `HOLD`) and one or more `OrderIntent`s (side, qty, type, price).
3. `place_order` / `cancel_order` submit that intent to `MarketEnvironment`.
4. `sync_resting_fills` credits inventory/capital when a resting limit is filled by someone else.

Size and price live on `OrderIntent` after `decide()`, not on `Action`.

### Rule-based types (`strategies.py`)

Default mix is 10 / 10 / 10 / 15 / 5 over 50 agents (`config/default_scenario.yaml`).

| Class | Config key | Behaviour |
|---|---|---|
| `MarketMaker` | `market_maker` | Symmetric bid/ask around mid; widens with vol; inventory skew; clamped so quotes rest instead of crossing. `HOLD` while `liquidity_freeze_remaining > 0`. Half-spread multiplied by `sell_shock_spread_mult` during dump + recovery. |
| `MomentumTrader` | `momentum` | Buy/sell on an N-tick mid uptrend/downtrend. |
| `LiquidityTrader` | `liquidity` | TWAP-like slices when the spread is tight. |
| `NoiseTrader` | `noise` | Random buy/sell/hold with random size. |
| `InstitutionalTrader` | `institutional` | Infrequent parent orders; optional child limit slices. |

### `RLAgent`

Wraps a trained SB3 PPO. `decide` encodes the observation to a 5-d vector and calls `policy.predict`. `apply_action` commits a **precomputed** action so the batched path does not call `predict` twice. Optional `exploration_rate` samples uniformly from the discrete action set.

RL agents are **appended** to the rule-based mix (`--rl-agents N`); they are not a `SimulationConfig.agent_mix` key.

---

## 8. Simulation and scenarios (`src/sim/`, `src/shocks/`)

### `SimulationConfig`

Pydantic model: `num_agents`, `agent_mix`, `market_duration`, `volatility_threshold`, `seed`. Mix keys must sum to `num_agents`. Load via `from_file` (YAML or JSON).

### `ScenarioManager`

Loads `config/scenarios/<name>.yaml`. A `ScenarioSpec` is a shock type + intensity + trigger + optional nested `simulation` overrides.

Triggers:

- `"at tick N"` — fires when the **upcoming logged** tick equals N
- `"if volatility > X"` — fires when current volatility exceeds X (`volatility_spike.yaml`)

After a one-shot trigger, `sell_shock` continues for `freeze_ticks` via `sell_shock_remaining`.

### `MarketShock` strategies

| Type | What it does |
|---|---|
| `sell_shock` | Population-floored market sells plus a distressed bid pin below the **pre-shock** mid (not re-pinned each tick). MM quotes pulled during the dump window. After the window, `decay_sell_pressure` walks wings in so recovery is not a cliff. |
| `liquidity_freeze` | Cancel MM quotes and hold them dark for K ticks (`liquidity_freeze_remaining`). One-sided book / NaN spread / liq `0.0` during the freeze is intended stress. |
| `volatility_spike` | Noise-trader buy/sell burst plus `amplify_volatility` (`volatility_boost` persists because the controller overwrites `volatility` each tick). |
| `market_panic` | Simultaneous sells tagged to every agent type. |

Bundled scenarios share a 50-agent mix over 150 ticks. Three inject at tick 50; `volatility_spike` uses a volatility trigger.

---

## 9. Analytics (`src/analytics/`)

Two timescales: **inside the tick loop** and **post-run / cross-run**.

### Per tick (controller `updateEnvironment`)

| Class | Output |
|---|---|
| `VolatilityAnalyzer` | Population std of simple mid returns over 20 ticks. Visible to agents on the **next** tick. `analyze_trend` is OLS slope + total return (up/down/flat) for reports. |
| `LiquidityEngine` | Inverse of book-walk Kyle lambda (`1 / mean impact per unit volume`). One-sided or empty book → `0.0`. Also `measure_spread`. |
| `FlashCrashDetector` | `True` iff peak-to-last mid drop **> 5%** within **10** ticks **and** last liquidity index **< 1.0**. `send_alert` is a structured log + in-memory event, not an external notifier. Both conditions required: a still-depressed mid with refilled liquidity clears the flag. |

### End of run

`MetricsCalculator.compute_metrics` → `SimulationController.last_metrics` and `data/runs/<id>/metrics.json`:

- `risk_score` ∈ [0, 1] from max drawdown, scaled mean vol, crash rate
- `risk.level` — low / medium / high
- `pnl_by_agent_type`, `max_drawdown`, `crash_ticks`, `crash_rate`

### Cross-run / HTML (`AnalyticsEngine`, `ReportGenerator`)

Reads existing `ticks.csv` (does **not** re-simulate). Collapse probability (tick and run fractions where `crash_flag` fired), spread widening vs a baseline window, depth-decay curves (mean qty by book level, crash vs calm). Matplotlib PNGs + self-contained HTML (`report.html` with base64-embedded figures). Metric exports are `analysis.json` / `analysis.csv` so they do not overwrite `metrics.json`.

---

## 10. Learning layer (`src/rl/`)

### `LOBTradingEnv` (Gymnasium)

One RL-controlled slot plus deterministic background flow (two `MarketMaker`s, two `LiquidityTrader`s).

| Space | Spec |
|---|---|
| Observation | `Box(5)`: `[spread, depth, volatility, order_imbalance, inventory]`. Depth is the **scalar sum** of visible bid+ask quantity. Missing spread → `0.0`. |
| Action | `Discrete(5)`: BUY, SELL, LIMIT_ORDER, CANCEL, HOLD |

`intents_for_action` maps those onto Phase-1/2 `OrderIntent`s (market buy/sell, or a two-sided limit around mid ± `limit_offset`).

Episode length and sizes come from `config/rl.json` (`max_episode_steps` 256, `order_size` 1.0, …).

### `RewardEngine`

```
r = PNL_WEIGHT * Δ marked-to-mid P&L
  − INVENTORY_RISK_WEIGHT * inventory² * (1 + vol)
  − SLIPPAGE_WEIGHT * |slippage|
  + LIQUIDITY_CONTRIBUTION_WEIGHT * maker_fill_qty
```

Weights are the uppercase keys in `config/rl.json`. Maker fills require `sync_resting_fills`.

### Local training vs distributed training

| | Local | Distributed |
|---|---|---|
| Trainer | Stable-Baselines3 PPO `MlpPolicy` | Ray RLlib `PPOConfig` |
| Script | `scripts/train_ppo.py` | `scripts/run_distributed.py --train` |
| Checkpoints | `data/models/ppo_<UTC>.zip` | RLlib `save_to_path` every K iters |
| Device | `cuda` iff available else `cpu` | `num_env_runners` scaled to available CPUs |
| Logs | TensorBoard under `data/tb_logs/` | RLlib / Ray |

`tensorboard` is pinned because SB3 refuses to write TB logs without it. It is a training logger, not a second dashboard.

### `GPUBatchEngine`

When the controller has **more than one** `RLAgent` sharing `id(policy)`:

1. Observe the book once at the start of the tick (before same-tick placements).
2. Stack encodings, one policy forward on CUDA or CPU.
3. `RLAgent.apply_action` per agent.
4. Apply those actions in the existing taker/maker walk so matching order is unchanged.

A lone RL agent still uses per-agent `decide()` / `predict`. Disable with `SimulationController(..., batch_inference=False)`. `select_device` never fails when CUDA is missing.

---

## 11. Distribution layer (`src/distributed/`)

Ray actors wrap the **same** `SimulationController`. RLlib training is a **separate** `--train` path, not mixed into scenario worker actors.

| Piece | Role |
|---|---|
| `run_simulation_job` / `execute_run` | One config → one run directory. `execute_run` is `ray.remote(max_retries=2)`. |
| `ComputeNode` | Actor: `run_job` or `drain` from a shared `LoadBalancer`. |
| `LoadBalancer` | Shared queue; workers `pull()` the next pending job. |
| `ScenarioScheduler` | Assigns a batch of `SimulationConfig` jobs to workers. |
| `ResultAggregator.collect` | Merge per-node `ticks.csv` / metrics into `aggregated/` with a `run_id` column. |
| `register_lob_env` / `build_ppo_config` / `train_rllib_ppo` | Gymnasium + RLlib registry; checkpoint every K iterations. |

Actor options: `max_restarts=2`, `max_task_retries=2`, `num_cpus=0` on the scheduler so it cannot deadlock CPU reservations.

Local `ray.init` when `--address` is omitted; pass `--address` for a cluster. Workers import `src.*`, so the repo root must be on `PYTHONPATH` (`runtime_env` on the CLI). Ray 2.58 removed `local_mode`; tests/CLI catch `RuntimeError` and fall back to a small local cluster.

---

## 12. Dashboard (`src/dashboard/`)

Entry: `streamlit run src/dashboard/app.py` from the repo root.

| Module | Role |
|---|---|
| `app.py` | Tabs: **Configure** / **Run** / **Analyze** / **Export** |
| `io.py` | Scenario/policy/run pickers; read `ticks.csv`, `status.json`, `run_meta.json` |
| `runner.py` | `start_run` — daemon thread around `SimulationController`; live poll of `ticks.csv` |
| `charts.py` | Plotly mid-price, spread, liquidity index, volatility; overlay of past runs |

Configure: agent mix, duration, seed, optional named shock, optional N RL agents + `data/models/*.zip`. Analyze: `AnalyticsEngine` collapse probability + `MetricsCalculator` risk score. Export: HTML report and JSON (`analysis.json` if generated, else `metrics.json`).

Live charts poll CSV written **per tick** (`_append_tick_csv`); they are not a subprocess. Run metadata is JSON files, not SQLite.

---

## 13. Data and artifacts

### Config in

| File | Contents |
|---|---|
| `config/default_scenario.yaml` | Baseline 50-agent, 500-tick run |
| `config/scenarios/*.yaml` | Named shock + optional sim overrides |
| `config/rl.json` | Reward weights and `LOBTradingEnv` knobs |

### Run out (`data/runs/<run_id>/`)

| File | When | Contents |
|---|---|---|
| `ticks.csv` | Header at init; one row per tick; rewritten at flush | `tick, mid_price, spread, depth, volume, imbalance, liquidity_index, volatility, crash_flag`. `depth` is JSON of top-of-book levels; `volume` is cumulative; `crash_flag` is 0/1. |
| `metrics.json` | End of run | Risk score, P&L by type, drawdown, crash counts |
| `status.json` / `run_meta.json` | Dashboard jobs | Live status and config snapshot |
| `report.html`, `figures/*.png`, `analysis.json` | `generate_report.py` | Static report; does not overwrite `metrics.json` |

Distributed batches also write `aggregated/ticks.csv` (with `run_id`) and combined metrics.

Checkpoints: `data/models/`. TensorBoard: `data/tb_logs/`.

---

## 14. Entry points

| Command | Layer |
|---|---|
| `python scripts/run_simulation.py --config config/default_scenario.yaml` | Sim kernel |
| `python scripts/run_simulation.py --scenario sell_shock` | + shocks |
| `python scripts/run_simulation.py --rl-agents N --policy data/models/ppo_<ts>.zip` | + RL agents |
| `python scripts/train_ppo.py --timesteps 10000` | SB3 PPO |
| `python scripts/benchmark_gpu.py` | Batched vs per-agent inference |
| `python scripts/run_distributed.py -n 2` | Ray scenario batch |
| `python scripts/run_distributed.py --train --iters 5 -k 5` | RLlib PPO |
| `python scripts/generate_report.py --run-id <id>` | HTML report from existing ticks |
| `streamlit run src/dashboard/app.py` | UI |
| `python -m pytest tests/` | Full suite |

Makefile wrappers: `setup`, `test`, `run-demo`, `dashboard`. GNU Make is optional; README lists PowerShell equivalents.

Public imports:

```python
from src.market import Order, OrderBook, MatchingEngine, MarketEnvironment, Side, OrderType, Trade
from src.agents import TradingAgent, MarketMaker, MomentumTrader, LiquidityTrader, NoiseTrader, InstitutionalTrader, RLAgent, Action
from src.sim import SimulationConfig, SimulationController, ScenarioManager
from src.shocks import MarketShock
from src.analytics import LiquidityEngine, VolatilityAnalyzer, FlashCrashDetector, MetricsCalculator, AnalyticsEngine, ReportGenerator
from src.rl import LOBTradingEnv, RewardEngine, GPUBatchEngine
from src.distributed import ScenarioScheduler, LoadBalancer, ResultAggregator, run_scenario_batch, build_ppo_config
```

---

## 15. Design constraints that later work must keep

These are not optional polish; they are load-bearing mechanics. Details and numbers are in `REPO_STATE.md` (Phase 12 and sell_shock fixes).

1. **Takers then makers.** Snapshot at tick-end should be two-sided unless a shock or freeze says otherwise. Do not go back to a fully shuffled observe/decide/submit walk.
2. **One-sided liquidity is `0.0`.** Never invert a ~0 Kyle lambda into `1e12`.
3. **Shock inject after quoting.** Stress must be visible in the same tick’s CSV row.
4. **Tick mapping.** `"at tick N"` matches `time_step + 1` before `simulation_tick`. Changing this logs the shock one tick late.
5. **`sell_shock` pin is from the pre-shock mid.** Re-pinning off a falling mid compounds the slide. Recovery uses decaying shock wings as BBO; snapping `sell_shock_spread_mult` to 1.0 makes MM 0.2 quotes the inside market on the first post-dump tick.
6. **Crash detector is conjunction.** Drop **and** thin liquidity. A healed book with a still-low mid is not a crash.
7. **`liquidity_freeze` holes are intended.** NaN spread and liq `0.0` while MMs are dark is not a regression of the one-sided sentinel.
8. **SB3 vs RLlib stay split.** Local debug vs distributed training. Do not collapse to one trainer.
9. **CUDA is optional.** `select_device` / `torch.cuda.is_available()`; CPU fallback is a successful run.
10. **SQLite is not wired.** If a later phase adds it, keep JSON/CSV as the live dashboard contract unless that phase migrates the dashboard too.
