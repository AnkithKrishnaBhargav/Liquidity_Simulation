import heapq
import json
import hashlib
from dataclasses import dataclass, field, asdict
from enum import IntEnum
from typing import List, Dict, Optional, Any, Tuple

class EventType(IntEnum):
    SHOCK = 0
    CANCEL = 1
    MODIFY = 2
    LIMIT_ORDER = 3
    MARKET_ORDER = 4

class EventPriority(IntEnum):
    SYSTEM_SHOCK = 0
    CANCELLATION = 1
    MODIFICATION = 2
    PASSIVE_QUOTE = 3
    AGGRESSIVE_ORDER = 4

@dataclass(order=True)
class SimulationEvent:
    # Sorting key fields for strict deterministic tie-breaking:
    timestamp: int
    priority: int
    agent_id: int
    sequence_id: int
    event_id: int

    # Non-key payload fields
    event_type: int = field(compare=False, default=int(EventType.LIMIT_ORDER))
    order_id: int = field(compare=False, default=0)
    side: int = field(compare=False, default=0)
    price: int = field(compare=False, default=0)
    quantity: int = field(compare=False, default=0)
    target_order_id: Optional[int] = field(compare=False, default=None)
    shock_type: Optional[int] = field(compare=False, default=None)
    intensity: Optional[float] = field(compare=False, default=None)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "event_id": self.event_id,
            "timestamp": self.timestamp,
            "priority": self.priority,
            "agent_id": self.agent_id,
            "sequence_id": self.sequence_id,
            "event_type": self.event_type,
            "order_id": self.order_id,
            "side": self.side,
            "price": self.price,
            "quantity": self.quantity,
            "target_order_id": self.target_order_id,
            "shock_type": self.shock_type,
            "intensity": self.intensity
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "SimulationEvent":
        return cls(
            timestamp=d["timestamp"],
            priority=d["priority"],
            agent_id=d["agent_id"],
            sequence_id=d["sequence_id"],
            event_id=d["event_id"],
            event_type=d["event_type"],
            order_id=d.get("order_id", 0),
            side=d.get("side", 0),
            price=d.get("price", 0),
            quantity=d.get("quantity", 0),
            target_order_id=d.get("target_order_id"),
            shock_type=d.get("shock_type"),
            intensity=d.get("intensity")
        )


class DeterministicRNGStream:
    """
    Generates reproducible, statistically isolated random seeds for independent
    subsystems and agents to prevent cross-worker random number stream interference.
    """
    @staticmethod
    def derive_seed(master_seed: int, agent_id: int, stream_tag: str = "main") -> int:
        h = hashlib.sha256()
        h.update(str(master_seed).encode("utf-8"))
        h.update(str(agent_id).encode("utf-8"))
        h.update(stream_tag.encode("utf-8"))
        digest = h.digest()
        # Return unsigned 32-bit integer
        return int.from_bytes(digest[:4], byteorder="big")


class DeterministicEventScheduler:
    """
    Priority-queue event scheduler enforcing strict deterministic event sequencing,
    tie-breaking, modification handling, and simulation replay.
    """
    def __init__(self):
        self._queue: List[SimulationEvent] = []
        self._event_counter = 0
        self.recorded_trace: List[Dict[str, Any]] = []

    def schedule_event(
        self,
        timestamp: int,
        event_type: EventType,
        agent_id: int,
        order_id: int = 0,
        side: int = 0,
        price: int = 0,
        quantity: int = 0,
        target_order_id: Optional[int] = None,
        shock_type: Optional[int] = None,
        intensity: Optional[float] = None,
        sequence_id: int = 0
    ) -> int:
        """Schedules a simulation event into the priority queue."""
        self._event_counter += 1
        eid = self._event_counter

        # Determine priority tier
        if event_type == EventType.SHOCK:
            prio = int(EventPriority.SYSTEM_SHOCK)
        elif event_type == EventType.CANCEL:
            prio = int(EventPriority.CANCELLATION)
        elif event_type == EventType.MODIFY:
            prio = int(EventPriority.MODIFICATION)
        elif event_type == EventType.LIMIT_ORDER:
            prio = int(EventPriority.PASSIVE_QUOTE)
        else:
            prio = int(EventPriority.AGGRESSIVE_ORDER)

        event = SimulationEvent(
            timestamp=timestamp,
            priority=prio,
            agent_id=agent_id,
            sequence_id=sequence_id,
            event_id=eid,
            event_type=int(event_type),
            order_id=order_id,
            side=side,
            price=price,
            quantity=quantity,
            target_order_id=target_order_id,
            shock_type=shock_type,
            intensity=intensity
        )

        heapq.heappush(self._queue, event)
        return eid

    def schedule_shock(self, timestamp: int, shock_type: int, intensity: float = 2.0) -> int:
        return self.schedule_event(
            timestamp=timestamp,
            event_type=EventType.SHOCK,
            agent_id=0, # System agent
            shock_type=shock_type,
            intensity=intensity,
            sequence_id=0
        )

    def pop_events_for_tick(self, tick: int) -> List[SimulationEvent]:
        """
        Pops all events scheduled for the current tick in strictly sorted
        deterministic priority order.
        """
        events: List[SimulationEvent] = []
        while self._queue and self._queue[0].timestamp <= tick:
            ev = heapq.heappop(self._queue)
            events.append(ev)
            self.recorded_trace.append(ev.to_dict())
        return events

    def pending_count(self) -> int:
        return len(self._queue)

    def export_trace_json(self, filepath: str):
        """Exports the recorded event trace to a deterministic replay JSON file."""
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump({
                "total_events": len(self.recorded_trace),
                "events": self.recorded_trace
            }, f, indent=2)

    @classmethod
    def load_trace_json(cls, filepath: str) -> "DeterministicEventScheduler":
        """Loads an event trace from a JSON file into a ready-to-replay scheduler."""
        scheduler = cls()
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
        for ev_dict in data.get("events", []):
            ev = SimulationEvent.from_dict(ev_dict)
            heapq.heappush(scheduler._queue, ev)
        return scheduler
