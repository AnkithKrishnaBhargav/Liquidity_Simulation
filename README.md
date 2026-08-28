# liquidity-sim

Companion implementation for the thesis
**Simulating Liquidity Collapse in Limit Order Book Markets Using Multi-Agent Reinforcement Learning**.

`liquidity-sim` is a limit-order-book market simulator. Heterogeneous trading
agents (market makers, momentum, liquidity, noise, institutional, and PPO
`RLAgent`s) interact on a price-time-priority book. Named shocks can trigger
sell-offs, liquidity freezes, volatility bursts, or panics. Analytics score
spread, depth, liquidity, and flash-crash risk. Local PPO uses
Stable-Baselines3; distributed scenario sweeps and PPO use Ray / RLlib. A
Streamlit dashboard configures, runs, and compares simulations.

Tick logs land in `data/runs/<run_id>/ticks.csv`. Per-phase notes live in
[`REPO_STATE.md`](REPO_STATE.md).

## Setup

Python 3.10+ (this repo is developed on 3.13). From the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Unix / macOS / Git Bash:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Or: `make setup` (GNU Make). CPU-only PyTorch is expected when CUDA is absent.
Confirm the stack:

```powershell
python -c "import torch, gymnasium, stable_baselines3, ray; print('cuda:', torch.cuda.is_available())"
```

Imports resolve from the repository root (`pythonpath` is set in `pytest.ini`;
scripts also insert it themselves):

```python
import src.market
import src.agents
```

## Quickstart

Activate the venv, then either CLI or dashboard.

### CLI run

Default 50-agent, 500-tick scenario (writes `data/runs/<run_id>/ticks.csv`):

```powershell
python scripts/run_simulation.py --config config/default_scenario.yaml
```

Named shock (150 ticks; injects at tick 50):

```powershell
python scripts/run_simulation.py --scenario sell_shock
```

Other bundled shocks: `liquidity_freeze`, `volatility_spike`, `market_panic`.

Or: `make run-demo` (same as the default config, `--run-id demo`).

### Dashboard launch

From the repository root:

```powershell
streamlit run src/dashboard/app.py
```

Or: `make dashboard`.

Tabs: **Configure** agent mix and duration, **Run** a background simulation with
live Plotly charts, **Analyze** overlay past runs, **Export** HTML/JSON.

### Other entry points

| Command | What it does |
|---|---|
| `python scripts/train_ppo.py --timesteps 10000` | Local SB3 PPO on `LOBTradingEnv` |
| `python scripts/run_simulation.py --rl-agents N --policy data/models/ppo_<ts>.zip` | Mix N trained RL agents into a run |
| `python scripts/run_distributed.py -n 2` | Local Ray batch of scenario runs |
| `python scripts/run_distributed.py --address <ray>` | Same jobs on a Ray cluster |
| `python scripts/generate_report.py --run-id <id>` | Matplotlib HTML report from existing ticks |
| `python -m pytest tests/` | Full suite (`make test`) |

## Architecture

Five thesis layers, mapped onto `src/` (plus the sim loop and UI that glue them).

```
  +------------------------------------------------------------------+
  |  UI / reports                                                    |
  |  src/dashboard/     Streamlit + Plotly                           |
  |  src/analytics/     liquidity, volatility, crash, HTML reports   |
  +--------------------------------+---------------------------------+
                                   |
  +--------------------------------v---------------------------------+
  |  Distribution layer            src/distributed/                  |
  |  ScenarioScheduler, LoadBalancer, ResultAggregator, RLlib PPO    |
  |  scripts/run_distributed.py                                      |
  +--------------------------------+---------------------------------+
                                   |  jobs / checkpoints
  +--------------------------------v---------------------------------+
  |  Compute layer                 src/rl/batch_inference.py         |
  |                                src/distributed/scheduler.py      |
  |  GPUBatchEngine  --  one policy forward on CUDA, else CPU        |
  |  ComputeNode     --  Ray actor wrapping SimulationController     |
  +--------------------------------+---------------------------------+
                                   |  actions / rollouts
  +--------------------------------v---------------------------------+
  |  Learning layer                src/rl/                           |
  |  LOBTradingEnv, RewardEngine, encode_observation                 |
  |  scripts/train_ppo.py  (SB3, local)  |  rllib_ppo.py (cluster)   |
  +--------------------------------+---------------------------------+
                                   |  Observation / Action
          +------------------------+------------------------+
          |                                                 |
  +-------v------------------+              +---------------v--------+
  |  Agent layer             |  observe /   |  Market layer          |
  |  src/agents/             |  decide /    |  src/market/           |
  |  TradingAgent            |  place_order |  OrderBook             |
  |  MarketMaker, Momentum,  |              |  MatchingEngine        |
  |  Liquidity, Noise,       |              |  MarketEnvironment     |
  |  Institutional, RLAgent  |              |  src/sim/  controller  |
  +--------------------------+              |  src/shocks/  shocks   |
                                            +------------------------+
```

| Layer | `src/` | Responsibility |
|---|---|---|
| **Agent** | `src/agents/` | Rule-based traders and `RLAgent` (`observe` / `decide` / `place_order`) |
| **Market** | `src/market/`, `src/sim/`, `src/shocks/` | LOB, matching, tick loop, scenario shocks |
| **Learning** | `src/rl/` | Gymnasium env, reward, SB3 PPO (local debug) |
| **Compute** | `src/rl/batch_inference.py`, `ComputeNode` | Batched GPU/CPU inference; one sim per Ray worker |
| **Distribution** | `src/distributed/` | Ray scheduler, load balancer, aggregator, RLlib PPO |

Configs are YAML/JSON under `config/`. Tick logs are CSV under `data/runs/`.

## Troubleshooting

### GPU / no-GPU

Training and batched inference call `torch.cuda.is_available()` and fall back
to CPU. A missing NVIDIA driver or a CPU-only PyTorch wheel is not a run
failure. `scripts/train_ppo.py`, `GPUBatchEngine` / `select_device`, and
`scripts/benchmark_gpu.py` all take that path.

- Check: `python -c "import torch; print(torch.cuda.is_available(), torch.__version__)"`
- This machine’s venv is `torch==2.8.0+cpu` → `cuda: False`. That is expected.
- To use a GPU, install a CUDA PyTorch build that matches your driver, then
  re-run the check. Do not change the rest of the locked stack.

### Local Ray vs cluster Ray

`scripts/run_distributed.py` starts a **local** Ray instance when `--address`
is omitted:

```powershell
python scripts/run_distributed.py -n 2
python scripts/run_distributed.py --train --iters 5 -k 5
```

Point at an existing cluster with `--address` (Ray client URL or
`host:port`). `--num-cpus` applies only to local `ray.init`; it is ignored
when `--address` is set.

`--local-mode` is single-process debug. Ray 2.58 removed `local_mode` and
raises `RuntimeError`; the CLI and tests catch that and fall back to a small
local cluster (`num_cpus=2` in tests).

Workers import `src.*`, so the repo root must be on `PYTHONPATH`. The CLI
sets that in `runtime_env`. If a cluster worker fails with
`ModuleNotFoundError: src`, start Ray with the same working tree (or an
equivalent `runtime_env`) on every node.

## Tech stack (locked)

Do not swap these.

| Concern | Choice |
|---|---|
| Language | Python 3.10+ |
| RL | PyTorch, Gymnasium, Stable-Baselines3 (single-agent dev/debug), RLlib (distributed) |
| Distributed compute | Ray + Ray RLlib |
| GPU | CUDA via PyTorch (`torch.cuda`), auto-fallback to CPU |
| Numerics | NumPy, Pandas, SciPy |
| Storage | SQLite (run metadata) + CSV/Parquet (tick-level logs) + JSON (configs) |
| Visualization | Plotly (dashboard), Matplotlib (static report figures) |
| Dashboard | Streamlit |
| Testing | pytest |
