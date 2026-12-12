import os
import sys
import time
import multiprocessing as mp
from multiprocessing.connection import Connection
import ctypes
from ctypes import byref, c_uint32, c_double, c_uint64, c_size_t
from typing import List, Dict, Tuple, Optional, Any

from python.env.c_bindings import (
    load_lob_library, CMarketState, CAgentState, CTradeRecord
)
from .types import (
    DistributedSimConfig, MarketObservation, AgentAction,
    ActionBatch, WorkerRegistration, WorkerHeartbeat,
    TradeReport, AgentType, Side, OrderType, ActionPriority
)
from .agents import (
    DistributedAgent, DistributedMarketMaker, DistributedNoiseTrader,
    DistributedMomentumTrader, DistributedLiquidityTrader, DistributedInstitutionalTrader
)
from .worker import AgentWorker, worker_process_main
from .scheduler import (
    DeterministicEventScheduler, DeterministicRNGStream,
    SimulationEvent, EventType, EventPriority
)

class SimulationCoordinator:
    """
    Central authoritative coordinator for distributed multi-agent limit order book simulations.
    
    Responsibilities:
    1. Manages authoritative C++ Limit Order Book matching engine.
    2. Partitions heterogeneous agents across N independent worker processes.
    3. Distributes market observations and fill notifications.
    4. Gathers action batches and enforces deterministic event sequencing.
    5. Injects sequenced actions into the authoritative C++ matching engine.
    6. Monitors worker process health and heartbeats.
    7. Supports seamless single-process fallback mode.
    """
    def __init__(self, config: Optional[DistributedSimConfig] = None):
        self.config = config or DistributedSimConfig()
        self.lib = load_lob_library()
        self.sim_handle = None

        self._market_state_buf = CMarketState()
        self._max_trades_buffer = 1000
        self._trades_buffer = (CTradeRecord * self._max_trades_buffer)()
        self._trades_count = c_size_t(0)

        self.workers: Dict[str, Dict[str, Any]] = {}
        self.local_workers: List[AgentWorker] = []
        self.all_agents: Dict[int, DistributedAgent] = {}
        self.is_running = False
        self.current_tick = 0
        self.recent_trades: List[TradeReport] = []

        # Deterministic Event Scheduler for explicit tie-breaking and replay
        self.scheduler = DeterministicEventScheduler()

        # Telemetry metrics
        self.total_orders_submitted = 0
        self.total_orders_cancelled = 0
        self.total_orders_modified = 0
        self.total_actions_processed = 0

        self._init_authoritative_engine()
        self._partition_and_initialize_agents()

    def _init_authoritative_engine(self):
        """Initializes the authoritative C++ Limit Order Book matching engine."""
        if self.sim_handle is not None:
            self.lib.lob_destroy_simulation(self.sim_handle)

        # We initialize C++ simulation with 0 internal agents because all agents
        # are managed in the distributed worker layer and submit actions authoritatively.
        self.sim_handle = self.lib.lob_create_simulation_seeded(
            0, 0, 0, 0, 0, # Zero C++ internal agents
            self.config.market_duration,
            self.config.initial_price,
            self.config.random_seed
        )
        self.current_tick = 0

    def _create_agents(self) -> List[DistributedAgent]:
        """Creates the full population of heterogeneous agents with globally unique IDs."""
        agents: List[DistributedAgent] = []
        base_seed = self.config.random_seed

        # 1. Market Makers (IDs 1001..1000+N)
        for i in range(self.config.num_market_makers):
            aid = 1001 + i
            seed_i = DeterministicRNGStream.derive_seed(base_seed, aid, "mm")
            agents.append(DistributedMarketMaker(
                agent_id=aid,
                initial_capital=1000000.0,
                seed=seed_i
            ))

        # 2. Momentum Traders (IDs 2001..2000+N)
        for i in range(self.config.num_momentum_traders):
            aid = 2001 + i
            seed_i = DeterministicRNGStream.derive_seed(base_seed, aid, "mom")
            agents.append(DistributedMomentumTrader(
                agent_id=aid,
                seed=seed_i
            ))

        # 3. Liquidity Traders (IDs 3001..3000+N)
        for i in range(self.config.num_liquidity_traders):
            aid = 3001 + i
            side = Side.BUY if (i % 2 == 0) else Side.SELL
            seed_i = DeterministicRNGStream.derive_seed(base_seed, aid, "liq")
            agents.append(DistributedLiquidityTrader(
                agent_id=aid,
                side=side,
                seed=seed_i
            ))

        # 4. Noise Traders (IDs 4001..4000+N)
        for i in range(self.config.num_noise_traders):
            aid = 4001 + i
            seed_i = DeterministicRNGStream.derive_seed(base_seed, aid, "noise")
            agents.append(DistributedNoiseTrader(
                agent_id=aid,
                seed=seed_i
            ))

        # 5. Institutional Traders (IDs 9001..9000+N)
        for i in range(self.config.num_institutional_traders):
            aid = 9001 + i
            seed_i = DeterministicRNGStream.derive_seed(base_seed, aid, "inst")
            agents.append(DistributedInstitutionalTrader(
                agent_id=aid,
                seed=seed_i
            ))

        for a in agents:
            self.all_agents[a.agent_id] = a

        return agents

    def _partition_and_initialize_agents(self):
        """Partitions agents across worker processes in a balanced allocation."""
        all_agents = self._create_agents()
        num_workers = max(1, self.config.num_workers)

        # Allocate agents to worker partitions
        worker_partitions: List[List[DistributedAgent]] = [[] for _ in range(num_workers)]
        for idx, agent in enumerate(all_agents):
            w_idx = idx % num_workers
            worker_partitions[w_idx].append(agent)

        if self.config.single_process or num_workers == 1:
            # Single-process mode: run workers in-process
            for w_idx in range(num_workers):
                worker_id = f"worker_{w_idx}"
                worker = AgentWorker(worker_id=worker_id, pipe=None)
                worker.register_agents(worker_partitions[w_idx])
                self.local_workers.append(worker)
                self.workers[worker_id] = {
                    "type": "local",
                    "worker": worker,
                    "agent_count": len(worker_partitions[w_idx]),
                    "healthy": True
                }
        else:
            # Multi-process mode: spawn independent worker processes
            ctx = mp.get_context("spawn")
            for w_idx in range(num_workers):
                worker_id = f"worker_{w_idx}"
                parent_conn, child_conn = ctx.Pipe()
                proc = ctx.Process(
                    target=worker_process_main,
                    args=(worker_id, child_conn, worker_partitions[w_idx]),
                    daemon=True
                )
                proc.start()

                # Await registration message
                if parent_conn.poll(timeout=self.config.worker_timeout_seconds):
                    msg_type, reg = parent_conn.recv()
                    if msg_type != "REGISTERED":
                        raise RuntimeError(f"Unexpected handshake response from {worker_id}: {msg_type}")
                else:
                    proc.kill()
                    raise TimeoutError(f"Worker {worker_id} failed to register within {self.config.worker_timeout_seconds}s")

                self.workers[worker_id] = {
                    "type": "process",
                    "process": proc,
                    "pipe": parent_conn,
                    "pid": proc.pid,
                    "agent_count": len(worker_partitions[w_idx]),
                    "healthy": True,
                    "last_seen": time.time()
                }

        self.is_running = True

    def get_market_observation(self) -> MarketObservation:
        """Extracts the authoritative market observation from the C++ matching engine."""
        self.lib.lob_get_market_state(self.sim_handle, byref(self._market_state_buf))
        ms = self._market_state_buf

        # Extract recent trades
        self.lib.lob_get_recent_trades(
            self.sim_handle,
            self._trades_buffer,
            self._max_trades_buffer,
            byref(self._trades_count)
        )
        recent_trades: List[TradeReport] = []
        for i in range(self._trades_count.value):
            tr = self._trades_buffer[i]
            recent_trades.append(TradeReport(
                trade_id=tr.tradeId,
                maker_order_id=tr.makerOrderId,
                taker_order_id=tr.takerOrderId,
                maker_agent_id=tr.makerAgentId,
                taker_agent_id=tr.takerAgentId,
                taker_side=tr.takerSide,
                price=tr.price,
                quantity=tr.quantity,
                timestamp=tr.timestamp
            ))

        self.recent_trades = recent_trades

        return MarketObservation(
            current_tick=ms.currentTick,
            mid_price=ms.midPrice,
            bid_ask_spread=ms.bidAskSpread,
            relative_spread=ms.relativeSpread,
            top5_bid_depth=ms.top5BidDepth,
            top5_ask_depth=ms.top5AskDepth,
            order_imbalance=ms.orderImbalance,
            volatility_score=ms.volatilityScore,
            liquidity_index=ms.liquidityIndex,
            is_crash_active=bool(ms.isCrashActive),
            crash_count=ms.crashCount,
            market_trend=ms.marketTrend,
            market_volume=ms.marketVolume,
            total_trades=ms.totalTrades,
            recent_trades=recent_trades
        )

    def step(self) -> MarketObservation:
        """
        Executes one full distributed simulation cycle:
        1. Query authoritative C++ matching engine for observation.
        2. Distribute observation to all worker processes.
        3. Collect action batches from all workers.
        4. Sort collected actions for deterministic event sequencing.
        5. Inject actions into authoritative C++ matching engine.
        6. Advance simulation clock and recalculate market indicators.
        """
        if not self.is_running:
            raise RuntimeError("SimulationCoordinator is not running.")

        # 1. Obtain current authoritative observation
        obs = self.get_market_observation()

        # 2 & 3. Distribute observation and collect action batches
        action_batches: List[ActionBatch] = []

        if self.local_workers:
            for worker in self.local_workers:
                batch = worker.step_agents(obs)
                action_batches.append(batch)
        else:
            # Broadcast "STEP" command to all worker processes
            for w_info in self.workers.values():
                pipe: Connection = w_info["pipe"]
                pipe.send(("STEP", obs))

            # Gather batches with health monitoring & timeout check
            timeout = self.config.worker_timeout_seconds
            for w_id, w_info in self.workers.items():
                pipe: Connection = w_info["pipe"]
                if pipe.poll(timeout=timeout):
                    msg_type, payload = pipe.recv()
                    if msg_type == "BATCH":
                        action_batches.append(payload)
                        w_info["last_seen"] = time.time()
                    elif msg_type == "ERROR":
                        w_info["healthy"] = False
                        raise RuntimeError(f"Worker {w_id} encountered fatal error:\n{payload}")
                    else:
                        raise RuntimeError(f"Unexpected response from {w_id}: {msg_type}")
                else:
                    w_info["healthy"] = False
                    raise TimeoutError(f"Worker {w_id} failed to return action batch within {timeout}s")

        # 4. Deterministic Event Scheduling & Tie-Breaking
        # Feed all worker actions into the deterministic event scheduler
        seq_counter = 0
        for batch in action_batches:
            for act in batch.actions:
                seq_counter += 1
                ev_type = EventType.LIMIT_ORDER
                if act.order_type == int(OrderType.CANCEL):
                    ev_type = EventType.CANCEL
                elif act.order_type == int(OrderType.MARKET):
                    ev_type = EventType.MARKET_ORDER

                self.scheduler.schedule_event(
                    timestamp=self.current_tick,
                    event_type=ev_type,
                    agent_id=act.agent_id,
                    order_id=act.order_id,
                    side=act.side,
                    price=act.price,
                    quantity=act.quantity,
                    target_order_id=act.target_cancel_id,
                    sequence_id=seq_counter
                )

        # Pop all events for this tick in strict deterministic priority order
        tick_events = self.scheduler.pop_events_for_tick(self.current_tick)

        # 5. Inject events into Authoritative C++ Matching Engine
        filled_qty_buf = c_uint32(0)
        avg_price_buf = c_double(0.0)

        for ev in tick_events:
            self.total_actions_processed += 1
            if ev.event_type == int(EventType.SHOCK):
                if ev.shock_type is not None:
                    intensity = ev.intensity if ev.intensity is not None else 2.0
                    self._apply_shock_event(ev.shock_type, intensity)

            elif ev.event_type == int(EventType.CANCEL) and ev.target_order_id is not None:
                self.lib.lob_cancel_order(self.sim_handle, c_uint64(ev.target_order_id))
                self.total_orders_cancelled += 1

            elif ev.event_type == int(EventType.MODIFY) and ev.target_order_id is not None:
                self.lib.lob_cancel_order(self.sim_handle, c_uint64(ev.target_order_id))
                self.lib.lob_submit_order(
                    self.sim_handle,
                    c_uint64(ev.order_id),
                    c_uint64(ev.agent_id),
                    ctypes.c_int32(ev.side),
                    ctypes.c_int32(int(OrderType.LIMIT)),
                    ctypes.c_int64(ev.price),
                    ctypes.c_uint32(ev.quantity),
                    byref(filled_qty_buf),
                    byref(avg_price_buf)
                )
                self.total_orders_modified += 1

            else:
                order_t = int(OrderType.MARKET) if ev.event_type == int(EventType.MARKET_ORDER) else int(OrderType.LIMIT)
                self.lib.lob_submit_order(
                    self.sim_handle,
                    c_uint64(ev.order_id),
                    c_uint64(ev.agent_id),
                    ctypes.c_int32(ev.side),
                    ctypes.c_int32(order_t),
                    ctypes.c_int64(ev.price),
                    ctypes.c_uint32(ev.quantity),
                    byref(filled_qty_buf),
                    byref(avg_price_buf)
                )
                self.total_orders_submitted += 1

        # 6. Advance Authoritative Simulation Clock
        self.lib.lob_step_market(self.sim_handle)
        self.current_tick += 1

        return self.get_market_observation()

    def schedule_shock_at_tick(self, tick: int, shock_type: int, intensity: float = 2.0):
        """Schedules a future shock event in the deterministic scheduler."""
        return self.scheduler.schedule_shock(tick, shock_type, intensity)

    def schedule_order_modification(
        self,
        tick: int,
        agent_id: int,
        target_order_id: int,
        new_price: int,
        new_quantity: int,
        side: int = 0
    ) -> int:
        """Schedules a limit order modification (cancel & replace with new parameters)."""
        new_order_id = (agent_id * 10000000) + int(time.time() * 1000) % 1000000
        return self.scheduler.schedule_event(
            timestamp=tick,
            event_type=EventType.MODIFY,
            agent_id=agent_id,
            order_id=new_order_id,
            side=side,
            price=new_price,
            quantity=new_quantity,
            target_order_id=target_order_id
        )

    def export_event_trace(self, filepath: str):
        """Saves simulation trace to JSON for deterministic replay."""
        self.scheduler.export_trace_json(filepath)

    def _apply_shock_event(self, shock_type: int, intensity: float):
        self.lib.lob_inject_shock(self.sim_handle, ctypes.c_int32(shock_type), ctypes.c_double(intensity))
        if shock_type in (2, 4):
            freeze_ticks = int(max(5.0, 5.0 * intensity))
            if self.local_workers:
                for w in self.local_workers:
                    w.freeze_market_makers(freeze_ticks)
            else:
                for w_info in self.workers.values():
                    pipe: Connection = w_info["pipe"]
                    pipe.send(("FREEZE_MMS", freeze_ticks))
                    if pipe.poll(timeout=2.0):
                        pipe.recv()

    def run(self, num_ticks: int) -> MarketObservation:
        """Runs the distributed simulation for a specified number of ticks."""
        latest_obs = None
        for _ in range(num_ticks):
            latest_obs = self.step()
        return latest_obs

    def inject_shock(self, shock_type: int, intensity: float = 2.0):
        """
        Injects a systemic shock into the simulation:
        If liquidity freeze or panic, notifies worker market makers to freeze quotes.
        Also triggers C++ shock injection if applicable.
        """
        self.lib.lob_inject_shock(self.sim_handle, ctypes.c_int32(shock_type), ctypes.c_double(intensity))

        # If freeze or panic (shock_type == 2 or 4), freeze worker market makers
        if shock_type in (2, 4):
            freeze_ticks = int(max(5.0, 5.0 * intensity))
            if self.local_workers:
                for w in self.local_workers:
                    w.freeze_market_makers(freeze_ticks)
            else:
                for w_info in self.workers.values():
                    pipe: Connection = w_info["pipe"]
                    pipe.send(("FREEZE_MMS", freeze_ticks))
                    if pipe.poll(timeout=2.0):
                        pipe.recv() # wait for ACK

    def check_worker_health(self) -> Dict[str, WorkerHeartbeat]:
        """Queries health status and heartbeats from all worker processes."""
        heartbeats: Dict[str, WorkerHeartbeat] = {}
        if self.local_workers:
            for w in self.local_workers:
                heartbeats[w.worker_id] = w.get_heartbeat()
        else:
            for w_id, w_info in self.workers.items():
                pipe: Connection = w_info["pipe"]
                pipe.send(("HEARTBEAT",))
                if pipe.poll(timeout=self.config.worker_timeout_seconds):
                    msg_type, hb = pipe.recv()
                    if msg_type == "HEARTBEAT":
                        heartbeats[w_id] = hb
                        w_info["healthy"] = hb.healthy
                else:
                    w_info["healthy"] = False
                    heartbeats[w_id] = WorkerHeartbeat(
                        worker_id=w_id,
                        pid=w_info.get("pid", 0),
                        step=self.current_tick,
                        timestamp=time.time(),
                        active_agents_count=w_info.get("agent_count", 0),
                        healthy=False
                    )
        return heartbeats

    def stop(self):
        """Gracefully terminates worker processes and destroys the C++ simulation engine."""
        if not self.is_running:
            return

        self.is_running = False

        # Terminate worker processes
        if not self.local_workers:
            for w_id, w_info in self.workers.items():
                try:
                    pipe: Connection = w_info["pipe"]
                    pipe.send(("STOP",))
                    proc: mp.Process = w_info["process"]
                    proc.join(timeout=1.0)
                    if proc.is_alive():
                        proc.terminate()
                except Exception:
                    pass

        self.workers.clear()
        self.local_workers.clear()

        if self.sim_handle is not None:
            self.lib.lob_destroy_simulation(self.sim_handle)
            self.sim_handle = None

    def __del__(self):
        self.stop()
