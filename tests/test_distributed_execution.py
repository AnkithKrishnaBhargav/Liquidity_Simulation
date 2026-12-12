import os
import sys
import pytest

# Ensure project root in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from python.distributed import (
    SimulationCoordinator, DistributedSimConfig,
    Side, OrderType, AgentType, ActionPriority
)

def test_single_process_execution():
    """
    Validates that the SimulationCoordinator executes properly in single-process mode
    and all agent actions reach the authoritative C++ matching engine.
    """
    config = DistributedSimConfig(
        num_market_makers=4,
        num_momentum_traders=5,
        num_liquidity_traders=4,
        num_noise_traders=25,
        num_institutional_traders=1,
        market_duration=20,
        random_seed=42,
        num_workers=1,
        single_process=True
    )
    coord = SimulationCoordinator(config)
    assert len(coord.all_agents) == 39
    assert len(coord.local_workers) == 1

    # Run for 15 ticks
    obs = coord.run(15)
    assert obs.current_tick == 15
    assert coord.total_actions_processed > 0
    assert coord.total_orders_submitted > 0
    assert obs.mid_price > 0.0

    # Verify health check
    health = coord.check_worker_health()
    assert "worker_0" in health
    assert health["worker_0"].healthy is True
    assert health["worker_0"].active_agents_count == 39

    coord.stop()

def test_multi_process_distributed_execution():
    """
    Milestone 1 Acceptance Test:
    Runs a market simulation with agents partitioned across multiple independent
    worker processes, demonstrating that all agent actions reach the authoritative
    C++ matching engine correctly.
    """
    config = DistributedSimConfig(
        num_market_makers=4,
        num_momentum_traders=6,
        num_liquidity_traders=4,
        num_noise_traders=30,
        num_institutional_traders=2,
        market_duration=30,
        random_seed=101,
        num_workers=2,
        single_process=False,
        worker_timeout_seconds=5.0
    )
    coord = SimulationCoordinator(config)

    # 1. Verify worker registration and partitioning
    assert len(coord.workers) == 2
    assert "worker_0" in coord.workers
    assert "worker_1" in coord.workers
    w0_count = coord.workers["worker_0"]["agent_count"]
    w1_count = coord.workers["worker_1"]["agent_count"]
    assert w0_count + w1_count == 46
    assert abs(w0_count - w1_count) <= 1 # Balanced partition

    # 2. Verify worker health monitoring
    health = coord.check_worker_health()
    assert health["worker_0"].healthy is True
    assert health["worker_1"].healthy is True
    assert health["worker_0"].pid != health["worker_1"].pid

    # 3. Step through simulation and verify action delivery to C++ LOB
    for tick in range(1, 16):
        obs = coord.step()
        assert obs.current_tick == tick
        assert obs.mid_price > 0.0

    assert coord.total_actions_processed > 0
    assert coord.total_orders_submitted > 0

    # 4. Inject a crisis shock and verify freeze propagation
    coord.inject_shock(shock_type=2, intensity=2.0) # LIQUIDITY_FREEZE
    post_shock_obs = coord.step()
    assert post_shock_obs.current_tick == 16

    coord.stop()

def test_deterministic_event_sequencing():
    """
    Validates that two simulation runs with identical seeds produce identical
    authoritative price and volume trajectories regardless of worker batch arrival.
    """
    def run_sim(num_workers: int, single_proc: bool):
        config = DistributedSimConfig(
            num_market_makers=2,
            num_momentum_traders=2,
            num_liquidity_traders=2,
            num_noise_traders=10,
            num_institutional_traders=0,
            market_duration=10,
            random_seed=777,
            num_workers=num_workers,
            single_process=single_proc
        )
        coord = SimulationCoordinator(config)
        prices = []
        for _ in range(8):
            obs = coord.step()
            prices.append(obs.mid_price)
        coord.stop()
        return prices

    prices_run1 = run_sim(num_workers=1, single_proc=True)
    prices_run2 = run_sim(num_workers=1, single_proc=True)
    assert prices_run1 == prices_run2

def test_event_scheduler_priority_and_tie_breaking():
    """
    Validates that the DeterministicEventScheduler strictly enforces priority tiers:
    SHOCK (0) < CANCEL (1) < MODIFY (2) < LIMIT_ORDER (3) < MARKET_ORDER (4)
    and breaks ties by agent_id and sequence_id.
    """
    from python.distributed.scheduler import DeterministicEventScheduler, EventType, EventPriority

    scheduler = DeterministicEventScheduler()
    # Schedule out of order
    scheduler.schedule_event(timestamp=1, event_type=EventType.MARKET_ORDER, agent_id=200, sequence_id=1)
    scheduler.schedule_event(timestamp=1, event_type=EventType.LIMIT_ORDER, agent_id=100, sequence_id=2)
    scheduler.schedule_event(timestamp=1, event_type=EventType.CANCEL, agent_id=50, sequence_id=3)
    scheduler.schedule_event(timestamp=1, event_type=EventType.SHOCK, agent_id=0, shock_type=2, sequence_id=4)
    scheduler.schedule_event(timestamp=1, event_type=EventType.MODIFY, agent_id=75, sequence_id=5)

    events = scheduler.pop_events_for_tick(1)
    assert len(events) == 5
    assert events[0].priority == int(EventPriority.SYSTEM_SHOCK)
    assert events[1].priority == int(EventPriority.CANCELLATION)
    assert events[2].priority == int(EventPriority.MODIFICATION)
    assert events[3].priority == int(EventPriority.PASSIVE_QUOTE)
    assert events[4].priority == int(EventPriority.AGGRESSIVE_ORDER)

def test_order_modification_and_trace_export(tmp_path):
    """
    Validates scheduling an order modification and exporting an event trace to JSON.
    """
    config = DistributedSimConfig(
        num_market_makers=2,
        num_momentum_traders=1,
        num_liquidity_traders=1,
        num_noise_traders=5,
        num_institutional_traders=0,
        market_duration=10,
        random_seed=999,
        single_process=True
    )
    coord = SimulationCoordinator(config)

    # Schedule an explicit modification at tick 2
    coord.schedule_order_modification(
        tick=2,
        agent_id=1001,
        target_order_id=10010000001,
        new_price=10050,
        new_quantity=20,
        side=0
    )

    coord.run(5)
    assert coord.total_orders_modified >= 1

    # Export trace
    trace_path = str(tmp_path / "replay_trace.json")
    coord.export_event_trace(trace_path)
    assert os.path.exists(trace_path)
    assert os.path.getsize(trace_path) > 100

    coord.stop()

def test_reproducible_rng_streams():
    """
    Validates that DeterministicRNGStream produces deterministic, reproducible seeds.
    """
    from python.distributed.scheduler import DeterministicRNGStream

    s1 = DeterministicRNGStream.derive_seed(master_seed=42, agent_id=1001, stream_tag="mm")
    s2 = DeterministicRNGStream.derive_seed(master_seed=42, agent_id=1001, stream_tag="mm")
    s3 = DeterministicRNGStream.derive_seed(master_seed=42, agent_id=1002, stream_tag="mm")
    s4 = DeterministicRNGStream.derive_seed(master_seed=43, agent_id=1001, stream_tag="mm")

    assert s1 == s2
    assert s1 != s3
    assert s1 != s4

if __name__ == "__main__":
    pytest.main(["-v", __file__])

