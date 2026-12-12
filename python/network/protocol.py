import struct
import json
import uuid
import time
from dataclasses import dataclass, asdict, field
from typing import Dict, Any, Optional, Tuple

@dataclass
class NetworkMessageHeader:
    sim_id: str
    msg_id: str
    msg_type: str        # REGISTER, REGISTER_ACK, HEARTBEAT, HEARTBEAT_ACK, OBSERVATION, ACTION_BATCH, CHECKPOINT, SHUTDOWN
    worker_id: str
    tick_id: int
    sequence_num: int
    timestamp: float = field(default_factory=time.time)

class NetworkProtocol:
    """
    Binary-framed JSON communication protocol for distributed simulation nodes.
    Frame layout: [4 bytes payload length (big-endian)] + [UTF-8 JSON payload]
    """
    HEADER_STRUCT = struct.Struct(">I")

    @classmethod
    def encode_message(
        cls,
        sim_id: str,
        msg_type: str,
        worker_id: str,
        tick_id: int,
        sequence_num: int,
        payload: Dict[str, Any]
    ) -> bytes:
        header = NetworkMessageHeader(
            sim_id=sim_id,
            msg_id=str(uuid.uuid4())[:8],
            msg_type=msg_type,
            worker_id=worker_id,
            tick_id=tick_id,
            sequence_num=sequence_num,
            timestamp=time.time()
        )
        msg_dict = {
            "header": asdict(header),
            "payload": payload
        }
        json_bytes = json.dumps(msg_dict).encode("utf-8")
        frame = cls.HEADER_STRUCT.pack(len(json_bytes)) + json_bytes
        return frame

    @classmethod
    def read_message(cls, sock) -> Optional[Tuple[NetworkMessageHeader, Dict[str, Any]]]:
        """Reads exactly one complete framed message from socket."""
        raw_len = cls._recv_exact(sock, cls.HEADER_STRUCT.size)
        if not raw_len:
            return None
        payload_len = cls.HEADER_STRUCT.unpack(raw_len)[0]
        json_data = cls._recv_exact(sock, payload_len)
        if not json_data:
            return None

        msg_dict = json.loads(json_data.decode("utf-8"))
        h_dict = msg_dict["header"]
        header = NetworkMessageHeader(
            sim_id=h_dict["sim_id"],
            msg_id=h_dict["msg_id"],
            msg_type=h_dict["msg_type"],
            worker_id=h_dict["worker_id"],
            tick_id=h_dict["tick_id"],
            sequence_num=h_dict["sequence_num"],
            timestamp=h_dict["timestamp"]
        )
        return header, msg_dict.get("payload", {})

    @staticmethod
    def _recv_exact(sock, n_bytes: int) -> Optional[bytes]:
        data = bytearray()
        while len(data) < n_bytes:
            packet = sock.recv(n_bytes - len(data))
            if not packet:
                return None
            data.extend(packet)
        return bytes(data)
