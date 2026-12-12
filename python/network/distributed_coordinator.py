import os
import sys
import time
import socket
import select
import threading
import json
import ctypes
from ctypes import byref, c_uint32, c_double, c_uint64, c_size_t
from typing import List, Dict, Any, Optional

from python.env.c_bindings import (
    load_lob_library, CMarketState, CAgentState, CTradeRecord
)
from python.distributed.types import (
    MarketObservation, AgentAction, DistributedSimConfig,
    OrderType, Side
)
from python.distributed.scheduler import (
    DeterministicEventScheduler, EventType, EventPriority
)
from .protocol import NetworkProtocol, NetworkMessageHeader
from .registry import WorkerRegistry, WorkerHealthMonitor, RemoteWorkerNode

class NetworkDistributedCoordinator:
    """
    Authoritative Central Coordinator supporting genuine multi-machine distributed execution
    over TCP/IP network sockets.
    Preserves the single-threaded deterministic C++ Limit Order Book as authoritative source of truth.
    """
    def __init__(
        self,
        config: Optional[DistributedSimConfig] = None,
        bind_host: str = "127.0.0.1",
        bind_port: int = 8765,
        expected_workers: int = 2
    ):
        self.config = config or DistributedSimConfig()
        self.bind_host = bind_host
        self.bind_port = bind_port
        self.expected_workers = expected_workers
        self.sim_id = f"sim_{int(time.time())}"

        self.lib = load_lob_library()
        self.sim_handle = None

        self._market_state_buf = CMarketState()
        self._max_trades_buffer = 1000
        self._trades_buffer = (CTradeRecord * self._max_trades_buffer)()
        self._trades_count = c_size_t(0)

        self.registry = WorkerRegistry()
        self.health_monitor = WorkerHealthMonitor(self.registry, timeout_seconds=10.0)
        self.scheduler = DeterministicEventScheduler()

        self.server_sock: Optional[socket.socket] = None
        self.is_running = False
        self.current_tick = 0
        self.seq_num = 0

        # Telemetry
        self.total_orders_submitted = 0
        self.total_orders_cancelled = 0
        self.network_roundtrip_ms = 0.0

        self._init_c_engine()
        self._start_server()

    def _init_c_engine(self):
        if self.sim_handle is not None:
            self.lib.lob_destroy_simulation(self.sim_handle)

        # 0 internal agents: all agent logic runs on distributed nodes
        self.sim_handle = self.lib.lob_create_simulation_seeded(
            0, 0, 0, 0, 0,
            self.config.market_duration,
            self.config.initial_price,
            self.config.random_seed
        )
        self.current_tick = 0

    def _start_server(self):
        self.server_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.server_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.server_sock.bind((self.bind_host, self.bind_port))
        self.server_sock.listen(10)
        self.is_running = True

    def wait_for_workers(self, count: Optional[int] = None, timeout: float = 10.0) -> bool:
        """Blocks until expected number of remote workers connect and register."""
        target = count if count is not None else self.expected_workers
        start_time = time.time()

        while len(self.registry.workers) < target:
            if time.time() - start_time > timeout:
                return False

            r, _, _ = select.select([self.server_sock], [], [], 0.2)
            if r:
                client_sock, client_addr = self.server_sock.accept()
                msg = NetworkProtocol.read_message(client_sock)
                if msg:
                    header, payload = msg
                    if header.msg_type == "REGISTER":
                        w_id = payload["worker_id"]
                        self.registry.register_worker(
                            worker_id=w_id,
                            address=client_addr[0],
                            port=client_addr[1],
                            sock=client_sock,
                            assigned_agent_ids=payload.get("assigned_agent_ids", [])
                        )
                        # Reply with REGISTER_ACK
                        ack_frame = NetworkProtocol.encode_message(
                            sim_id=self.sim_id,
                            msg_type="REGISTER_ACK",
                            worker_id="coordinator",
                            tick_id=0,
                            sequence_num=0,
                            payload={"status": "CONNECTED", "sim_id": self.sim_id}
                        )
                        client_sock.sendall(ack_frame)

        return True

    def get_market_observation(self) -> MarketObservation:
        self.lib.lob_get_market_state(self.sim_handle, byref(self._market_state_buf))
        ms = self._market_state_buf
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
            recent_trades=[]
        )

    def step(self, timeout: float = 5.0) -> MarketObservation:
        """
        Executes one full distributed simulation tick across network nodes:
        1. Queries authoritative C++ Limit Order Book for state.
        2. Broadcasts framed OBSERVATION message to all remote workers over TCP.
        3. Collects ACTION_BATCH responses.
        4. Schedules and sequences actions via DeterministicEventScheduler.
        5. Injects orders into authoritative C++ matching engine.
        6. Advances simulation clock.
        """
        obs = self.get_market_observation()
        self.seq_num += 1

        obs_payload = {
            "current_tick": obs.current_tick,
            "mid_price": obs.mid_price,
            "bid_ask_spread": obs.bid_ask_spread,
            "relative_spread": obs.relative_spread,
            "top5_bid_depth": obs.top5_bid_depth,
            "top5_ask_depth": obs.top5_ask_depth,
            "order_imbalance": obs.order_imbalance,
            "volatility_score": obs.volatility_score,
            "liquidity_index": obs.liquidity_index,
            "is_crash_active": obs.is_crash_active,
            "market_trend": obs.market_trend,
            "market_volume": obs.market_volume,
            "total_trades": obs.total_trades
        }
        frame = NetworkProtocol.encode_message(
            sim_id=self.sim_id,
            msg_type="OBSERVATION",
            worker_id="coordinator",
            tick_id=self.current_tick,
            sequence_num=self.seq_num,
            payload=obs_payload
        )

        t0_net = time.perf_counter()

        # Broadcast OBSERVATION to all workers
        for node in self.registry.get_all_workers():
            try:
                node.sock.sendall(frame)
            except Exception:
                node.status = "DISCONNECTED"

        # Receive ACTION_BATCH responses
        action_batches: List[List[Dict[str, Any]]] = []
        for node in self.registry.get_all_workers():
            if node.status == "DISCONNECTED":
                continue
            node.sock.settimeout(timeout)
            try:
                resp = NetworkProtocol.read_message(node.sock)
                if resp:
                    header, payload = resp
                    if header.msg_type == "ACTION_BATCH":
                        # Sequence validation & deduplication
                        if header.sequence_num <= node.last_sequence_num and node.last_sequence_num > 0:
                            # Dropping duplicate message
                            continue
                        node.last_sequence_num = header.sequence_num
                        action_batches.append(payload.get("actions", []))
                        self.registry.update_heartbeat(node.worker_id)
            except socket.timeout:
                node.status = "UNRESPONSIVE"

        self.network_roundtrip_ms = (time.perf_counter() - t0_net) * 1000.0

        # Sequence actions via DeterministicEventScheduler
        seq_idx = 0
        for actions in action_batches:
            for act in actions:
                seq_idx += 1
                ev_type = EventType.LIMIT_ORDER
                if act.get("order_type") == int(OrderType.CANCEL):
                    ev_type = EventType.CANCEL
                elif act.get("order_type") == int(OrderType.MARKET):
                    ev_type = EventType.MARKET_ORDER

                self.scheduler.schedule_event(
                    timestamp=self.current_tick,
                    event_type=ev_type,
                    agent_id=act["agent_id"],
                    order_id=act["order_id"],
                    side=act["side"],
                    price=act["price"],
                    quantity=act["quantity"],
                    target_order_id=act.get("target_cancel_id"),
                    sequence_id=seq_idx
                )

        # Pop sequenced events and execute against C++ matching engine
        events = self.scheduler.pop_events_for_tick(self.current_tick)
        filled_qty = c_uint32(0)
        avg_price = c_double(0.0)

        for ev in events:
            if ev.event_type == int(EventType.CANCEL) and ev.target_order_id is not None:
                self.lib.lob_cancel_order(self.sim_handle, c_uint64(ev.target_order_id))
                self.total_orders_cancelled += 1
            else:
                self.lib.lob_submit_order(
                    self.sim_handle,
                    c_uint64(ev.order_id),
                    c_uint64(ev.agent_id),
                    ctypes.c_int32(ev.side),
                    ctypes.c_int32(ev.event_type == int(EventType.MARKET_ORDER)),
                    ctypes.c_int64(ev.price),
                    ctypes.c_uint32(ev.quantity),
                    byref(filled_qty),
                    byref(avg_price)
                )
                self.total_orders_submitted += 1

        # Advance C++ simulation clock
        self.lib.lob_step_market(self.sim_handle)
        self.current_tick += 1

        return self.get_market_observation()

    def create_checkpoint(self, filepath: str) -> Dict[str, Any]:
        """Broadcasts CHECKPOINT to all network workers and saves state to JSON."""
        chk_frame = NetworkProtocol.encode_message(
            sim_id=self.sim_id,
            msg_type="CHECKPOINT",
            worker_id="coordinator",
            tick_id=self.current_tick,
            sequence_num=self.seq_num + 1,
            payload={}
        )
        worker_states = {}
        for node in self.registry.get_all_workers():
            try:
                node.sock.sendall(chk_frame)
                msg = NetworkProtocol.read_message(node.sock)
                if msg and msg[0].msg_type == "CHECKPOINT_ACK":
                    worker_states[node.worker_id] = msg[1]
            except Exception:
                pass

        obs = self.get_market_observation()
        checkpoint = {
            "sim_id": self.sim_id,
            "tick": self.current_tick,
            "market_price": obs.mid_price,
            "workers": worker_states
        }
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(checkpoint, f, indent=2)
        return checkpoint

    def stop(self):
        """Sends SHUTDOWN message to remote workers, closes sockets, and destroys C++ engine."""
        if not self.is_running:
            return
        self.is_running = False

        shutdown_frame = NetworkProtocol.encode_message(
            sim_id=self.sim_id,
            msg_type="SHUTDOWN",
            worker_id="coordinator",
            tick_id=self.current_tick,
            sequence_num=self.seq_num + 1,
            payload={}
        )
        for node in self.registry.get_all_workers():
            try:
                node.sock.sendall(shutdown_frame)
            except Exception:
                pass

        for node in self.registry.get_all_workers():
            try:
                node.sock.close()
            except Exception:
                pass

        if self.server_sock:
            try:
                self.server_sock.close()
            except Exception:
                pass
            self.server_sock = None

        if self.sim_handle is not None:
            self.lib.lob_destroy_simulation(self.sim_handle)
            self.sim_handle = None

    def __del__(self):
        self.stop()
