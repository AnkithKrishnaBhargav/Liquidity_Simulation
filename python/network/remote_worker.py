import os
import sys
import time
import socket
import argparse
from typing import List, Dict, Any, Optional

from .protocol import NetworkProtocol, NetworkMessageHeader
from python.distributed.types import MarketObservation, AgentAction, ActionBatch, TradeReport
from python.distributed.agents import (
    DistributedAgent, DistributedMarketMaker, DistributedNoiseTrader,
    DistributedMomentumTrader, DistributedLiquidityTrader, DistributedInstitutionalTrader
)

class RemoteWorker:
    """
    Remote distributed worker process designed to execute on separate physical machines.
    Communicates with the central authoritative SimulationCoordinator via TCP/IP sockets.
    """
    def __init__(
        self,
        worker_id: str,
        coordinator_host: str = "127.0.0.1",
        coordinator_port: int = 8765,
        agents: Optional[List[DistributedAgent]] = None
    ):
        self.worker_id = worker_id
        self.coordinator_host = coordinator_host
        self.coordinator_port = coordinator_port
        self.agents: Dict[int, DistributedAgent] = {}
        self.sock: Optional[socket.socket] = None
        self.is_running = False
        self.seq_num = 0
        self.sim_id = "default_sim"

        if agents:
            for a in agents:
                self.agents[a.agent_id] = a

    def connect_and_register(self, timeout: float = 5.0) -> bool:
        """Establishes TCP connection to the coordinator and performs registration handshake."""
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.sock.settimeout(timeout)
        try:
            self.sock.connect((self.coordinator_host, self.coordinator_port))
        except Exception as e:
            return False

        # Send REGISTER message
        self.seq_num += 1
        reg_payload = {
            "worker_id": self.worker_id,
            "assigned_agent_ids": list(self.agents.keys()),
            "agent_count": len(self.agents),
            "pid": os.getpid()
        }
        frame = NetworkProtocol.encode_message(
            sim_id=self.sim_id,
            msg_type="REGISTER",
            worker_id=self.worker_id,
            tick_id=0,
            sequence_num=self.seq_num,
            payload=reg_payload
        )
        self.sock.sendall(frame)

        # Wait for REGISTER_ACK
        msg = NetworkProtocol.read_message(self.sock)
        if not msg:
            self.sock.close()
            return False

        header, payload = msg
        if header.msg_type != "REGISTER_ACK":
            self.sock.close()
            return False

        self.sim_id = header.sim_id
        self.is_running = True
        return True

    def run_worker_loop(self):
        """Main event loop receiving market observations and returning batched agent actions."""
        if not self.sock:
            raise RuntimeError("Cannot start worker loop: socket not connected.")

        try:
            while self.is_running:
                msg = NetworkProtocol.read_message(self.sock)
                if not msg:
                    break

                header, payload = msg

                if header.msg_type == "OBSERVATION":
                    # Reconstruct MarketObservation
                    obs = MarketObservation(
                        current_tick=payload["current_tick"],
                        mid_price=payload["mid_price"],
                        bid_ask_spread=payload["bid_ask_spread"],
                        relative_spread=payload["relative_spread"],
                        top5_bid_depth=payload["top5_bid_depth"],
                        top5_ask_depth=payload["top5_ask_depth"],
                        order_imbalance=payload["order_imbalance"],
                        volatility_score=payload["volatility_score"],
                        liquidity_index=payload["liquidity_index"],
                        is_crash_active=payload["is_crash_active"],
                        crash_count=payload.get("crash_count", 0),
                        market_trend=payload["market_trend"],
                        market_volume=payload["market_volume"],
                        total_trades=payload["total_trades"],
                        recent_trades=[]
                    )

                    # Step local agents and collect actions
                    batch_actions = []
                    for agent in self.agents.values():
                        act_list = agent.step(obs)
                        for a in act_list:
                            batch_actions.append({
                                "agent_id": a.agent_id,
                                "side": a.side,
                                "order_type": a.order_type,
                                "price": a.price,
                                "quantity": a.quantity,
                                "order_id": a.order_id,
                                "target_cancel_id": a.target_cancel_id,
                                "priority": a.priority,
                                "action_type": a.action_type
                            })

                    # Send ACTION_BATCH
                    self.seq_num += 1
                    resp_frame = NetworkProtocol.encode_message(
                        sim_id=self.sim_id,
                        msg_type="ACTION_BATCH",
                        worker_id=self.worker_id,
                        tick_id=obs.current_tick,
                        sequence_num=self.seq_num,
                        payload={"actions": batch_actions, "count": len(batch_actions)}
                    )
                    self.sock.sendall(resp_frame)

                elif header.msg_type == "HEARTBEAT":
                    self.seq_num += 1
                    hb_frame = NetworkProtocol.encode_message(
                        sim_id=self.sim_id,
                        msg_type="HEARTBEAT_ACK",
                        worker_id=self.worker_id,
                        tick_id=header.tick_id,
                        sequence_num=self.seq_num,
                        payload={"healthy": True, "active_agents": len(self.agents)}
                    )
                    self.sock.sendall(hb_frame)

                elif header.msg_type == "CHECKPOINT":
                    # Checkpoint agent states
                    checkpoint_data = {
                        "worker_id": self.worker_id,
                        "tick_id": header.tick_id,
                        "agents": {
                            aid: {
                                "capital": a.capital,
                                "inventory": a.inventory,
                                "active_orders": a.active_orders
                            }
                            for aid, a in self.agents.items()
                        }
                    }
                    self.seq_num += 1
                    chk_frame = NetworkProtocol.encode_message(
                        sim_id=self.sim_id,
                        msg_type="CHECKPOINT_ACK",
                        worker_id=self.worker_id,
                        tick_id=header.tick_id,
                        sequence_num=self.seq_num,
                        payload=checkpoint_data
                    )
                    self.sock.sendall(chk_frame)

                elif header.msg_type == "SHUTDOWN":
                    self.is_running = False
                    break

        except Exception:
            pass
        finally:
            self.stop()

    def stop(self):
        self.is_running = False
        if self.sock:
            try:
                self.sock.close()
            except Exception:
                pass
            self.sock = None
