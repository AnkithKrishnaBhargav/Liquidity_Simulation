import os
import sys
import time
import traceback
from typing import Dict, List, Optional, Any
from multiprocessing.connection import Connection

from .types import (
    MarketObservation, AgentAction, ActionBatch,
    WorkerRegistration, WorkerHeartbeat, TradeReport
)
from .agents import DistributedAgent, DistributedMarketMaker

class AgentWorker:
    """
    Worker container managing an isolated partition of distributed agents.
    Can execute either inside an independent worker process communicating via IPC Pipe,
    or directly in-process for single-process evaluation.
    """
    def __init__(
        self,
        worker_id: str,
        pipe: Optional[Connection] = None
    ):
        self.worker_id = worker_id
        self.pipe = pipe
        self.pid = os.getpid()
        self.agents: Dict[int, DistributedAgent] = {}
        self.is_running = False
        self.step_count = 0
        self.last_heartbeat_time = time.time()

    def add_agent(self, agent: DistributedAgent):
        """Adds an agent to this worker's partition."""
        self.agents[agent.agent_id] = agent

    def register_agents(self, agent_list: List[DistributedAgent]):
        for agent in agent_list:
            self.add_agent(agent)

    def handle_trades(self, recent_trades: List[TradeReport]):
        """
        Dispatches trade execution fills to local agents to maintain accurate
        inventory and cash accounting.
        """
        if not recent_trades or not self.agents:
            return

        for tr in recent_trades:
            # Check if any local agent was taker
            if tr.taker_agent_id in self.agents:
                is_buyer = (tr.taker_side == 0)
                self.agents[tr.taker_agent_id].on_trade(tr, is_buyer=is_buyer)

            # Check if any local agent was maker
            if tr.maker_agent_id in self.agents:
                is_buyer = (tr.taker_side != 0)
                self.agents[tr.maker_agent_id].on_trade(tr, is_buyer=is_buyer)

    def step_agents(self, obs: MarketObservation) -> ActionBatch:
        """
        Executes one decision tick across all partitioned agents and batches actions.
        """
        # 1. Update local agent portfolios from trades
        self.handle_trades(obs.recent_trades)

        # 2. Collect actions from all agents
        batch_actions: List[AgentAction] = []
        for agent in self.agents.values():
            agent_actions = agent.step(obs)
            if agent_actions:
                batch_actions.extend(agent_actions)

        self.step_count = obs.current_tick
        self.last_heartbeat_time = time.time()

        return ActionBatch(
            worker_id=self.worker_id,
            step=obs.current_tick,
            actions=batch_actions
        )

    def freeze_market_makers(self, ticks: int):
        """Triggers quote withdrawal across local market makers during panic freeze."""
        for agent in self.agents.values():
            if isinstance(agent, DistributedMarketMaker):
                agent.freeze(ticks)

    def get_heartbeat(self) -> WorkerHeartbeat:
        return WorkerHeartbeat(
            worker_id=self.worker_id,
            pid=self.pid,
            step=self.step_count,
            timestamp=time.time(),
            active_agents_count=len(self.agents),
            healthy=True
        )

    def run_worker_loop(self):
        """
        Main execution loop for worker running in a separate multiprocessing.Process.
        """
        if self.pipe is None:
            raise RuntimeError(f"Cannot run worker loop for {self.worker_id} without IPC Pipe.")

        self.pid = os.getpid()
        self.is_running = True

        # Send initial registration to coordinator
        reg = WorkerRegistration(
            worker_id=self.worker_id,
            pid=self.pid,
            assigned_agent_ids=list(self.agents.keys()),
            status="READY"
        )
        self.pipe.send(("REGISTERED", reg))

        try:
            while self.is_running:
                if not self.pipe.poll(timeout=1.0):
                    continue

                msg = self.pipe.recv()
                msg_type = msg[0]

                if msg_type == "STEP":
                    obs: MarketObservation = msg[1]
                    action_batch = self.step_agents(obs)
                    self.pipe.send(("BATCH", action_batch))

                elif msg_type == "HEARTBEAT":
                    hb = self.get_heartbeat()
                    self.pipe.send(("HEARTBEAT", hb))

                elif msg_type == "FREEZE_MMS":
                    ticks = msg[1]
                    self.freeze_market_makers(ticks)
                    self.pipe.send(("ACK", None))

                elif msg_type == "STOP":
                    self.is_running = False
                    self.pipe.send(("STOPPED", None))
                    break

                else:
                    self.pipe.send(("UNKNOWN_CMD", msg_type))

        except (EOFError, BrokenPipeError, KeyboardInterrupt):
            pass
        except Exception as e:
            try:
                err_trace = traceback.format_exc()
                self.pipe.send(("ERROR", f"{str(e)}\n{err_trace}"))
            except Exception:
                pass
        finally:
            self.is_running = False
            try:
                self.pipe.close()
            except Exception:
                pass


def worker_process_main(worker_id: str, pipe: Connection, agents: List[DistributedAgent]):
    """Entry point for spawned worker processes."""
    worker = AgentWorker(worker_id=worker_id, pipe=pipe)
    worker.register_agents(agents)
    worker.run_worker_loop()
