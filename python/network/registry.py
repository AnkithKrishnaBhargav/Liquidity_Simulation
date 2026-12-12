import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any

@dataclass
class RemoteWorkerNode:
    worker_id: str
    address: str
    port: int
    sock: Any
    assigned_agent_ids: List[int]
    registered_at: float = field(default_factory=time.time)
    last_heartbeat: float = field(default_factory=time.time)
    status: str = "READY" # READY, BUSY, UNRESPONSIVE, DISCONNECTED
    ping_latency_ms: float = 0.0
    last_sequence_num: int = 0

class WorkerRegistry:
    """
    Maintains centralized state and network metadata for all registered remote workers.
    """
    def __init__(self):
        self.workers: Dict[str, RemoteWorkerNode] = {}

    def register_worker(
        self,
        worker_id: str,
        address: str,
        port: int,
        sock: Any,
        assigned_agent_ids: List[int]
    ) -> RemoteWorkerNode:
        node = RemoteWorkerNode(
            worker_id=worker_id,
            address=address,
            port=port,
            sock=sock,
            assigned_agent_ids=assigned_agent_ids,
            registered_at=time.time(),
            last_heartbeat=time.time(),
            status="READY"
        )
        self.workers[worker_id] = node
        return node

    def get_worker(self, worker_id: str) -> Optional[RemoteWorkerNode]:
        return self.workers.get(worker_id)

    def update_heartbeat(self, worker_id: str, latency_ms: float = 0.0):
        if worker_id in self.workers:
            self.workers[worker_id].last_heartbeat = time.time()
            self.workers[worker_id].ping_latency_ms = latency_ms
            self.workers[worker_id].status = "READY"

    def remove_worker(self, worker_id: str):
        if worker_id in self.workers:
            node = self.workers.pop(worker_id)
            try:
                node.sock.close()
            except Exception:
                pass

    def get_all_workers(self) -> List[RemoteWorkerNode]:
        return list(self.workers.values())


class WorkerHealthMonitor:
    """
    Supervises remote worker connectivity, tracking heartbeats and detecting dead nodes.
    """
    def __init__(self, registry: WorkerRegistry, timeout_seconds: float = 10.0):
        self.registry = registry
        self.timeout_seconds = timeout_seconds

    def check_health(self) -> Dict[str, bool]:
        now = time.time()
        health_status: Dict[str, bool] = {}
        for worker_id, node in self.registry.workers.items():
            is_healthy = (now - node.last_heartbeat <= self.timeout_seconds)
            health_status[worker_id] = is_healthy
            node.status = "READY" if is_healthy else "UNRESPONSIVE"
        return health_status
