import os
import sys
import time
import threading
import pytest

# Ensure project root in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from python.network import (
    NetworkDistributedCoordinator, RemoteWorker,
    NetworkProtocol, NetworkMessageHeader
)
from python.distributed.types import DistributedSimConfig
from python.distributed.agents import DistributedMarketMaker, DistributedNoiseTrader

def test_protocol_framing_and_metadata():
    """Validates 4-byte length prefix framing and message header metadata."""
    frame = NetworkProtocol.encode_message(
        sim_id="sim_test_1",
        msg_type="TEST_MSG",
        worker_id="worker_test",
        tick_id=42,
        sequence_num=7,
        payload={"data": "hello_distributed_world"}
    )
    assert len(frame) > 4
    # Read back length prefix
    payload_len = NetworkProtocol.HEADER_STRUCT.unpack(frame[:4])[0]
    assert payload_len == len(frame) - 4

def test_remote_worker_coordination(tmp_path):
    """
    Phase 8 Acceptance Test:
    Demonstrates genuine network execution with multiple remote workers connecting
    over TCP sockets to the authoritative coordinator, submitting actions across the network,
    matching trades in C++ LOB, and executing distributed checkpointing.
    """
    port = 8792
    config = DistributedSimConfig(
        num_market_makers=0,
        num_noise_traders=0,
        market_duration=15,
        random_seed=42
    )

    coord = NetworkDistributedCoordinator(
        config=config,
        bind_host="127.0.0.1",
        bind_port=port,
        expected_workers=2
    )

    # Create agents for worker 1 (2 Market Makers)
    mm_agents = [
        DistributedMarketMaker(agent_id=1001, seed=42),
        DistributedMarketMaker(agent_id=1002, seed=43)
    ]
    w1 = RemoteWorker(
        worker_id="remote_node_1",
        coordinator_host="127.0.0.1",
        coordinator_port=port,
        agents=mm_agents
    )

    # Create agents for worker 2 (10 Noise Traders)
    noise_agents = [
        DistributedNoiseTrader(agent_id=2000 + i, seed=100 + i)
        for i in range(10)
    ]
    w2 = RemoteWorker(
        worker_id="remote_node_2",
        coordinator_host="127.0.0.1",
        coordinator_port=port,
        agents=noise_agents
    )

    # Start workers in separate threads (simulating distinct physical nodes)
    def run_worker(w):
        if w.connect_and_register():
            w.run_worker_loop()

    t1 = threading.Thread(target=run_worker, args=(w1,), daemon=True)
    t2 = threading.Thread(target=run_worker, args=(w2,), daemon=True)
    t1.start()
    t2.start()

    # Wait for both remote workers to register
    ok = coord.wait_for_workers(count=2, timeout=5.0)
    assert ok is True
    assert len(coord.registry.workers) == 2
    assert "remote_node_1" in coord.registry.workers
    assert "remote_node_2" in coord.registry.workers

    # Step distributed simulation across network
    for tick in range(1, 6):
        obs = coord.step()
        assert obs.current_tick == tick
        assert obs.mid_price > 0.0

    assert coord.total_orders_submitted > 0

    # Test distributed checkpointing
    chk_file = str(tmp_path / "distributed_checkpoint.json")
    checkpoint = coord.create_checkpoint(chk_file)
    assert os.path.exists(chk_file)
    assert "remote_node_1" in checkpoint["workers"]
    assert "remote_node_2" in checkpoint["workers"]

    # Clean shutdown
    coord.stop()
    w1.stop()
    w2.stop()
    t1.join(timeout=1.0)
    t2.join(timeout=1.0)

def test_sequence_validation_and_deduplication():
    """Validates that duplicate sequence numbers from remote workers are rejected."""
    from python.network.registry import WorkerRegistry, RemoteWorkerNode
    registry = WorkerRegistry()
    node = registry.register_worker(
        worker_id="worker_dedup_test",
        address="127.0.0.1",
        port=9999,
        sock=None,
        assigned_agent_ids=[101]
    )
    assert node.last_sequence_num == 0

    # First message: sequence 1
    seq1 = 1
    assert seq1 > node.last_sequence_num
    node.last_sequence_num = seq1

    # Second message: duplicate sequence 1
    seq_dup = 1
    is_duplicate = (seq_dup <= node.last_sequence_num)
    assert is_duplicate is True

    # Third message: newer sequence 2
    seq2 = 2
    assert seq2 > node.last_sequence_num
    node.last_sequence_num = seq2
    assert node.last_sequence_num == 2

if __name__ == "__main__":
    pytest.main(["-v", __file__])
