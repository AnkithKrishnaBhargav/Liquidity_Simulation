"""Tests for MarketShock strategies, ScenarioManager, and scenario configs."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.agents import MarketMaker
from src.analytics import LiquidityEngine
from src.market import MarketEnvironment, Order, OrderType, Side
from src.shocks import (
    SHOCK_TYPES,
    MarketShock,
    liquidity_freeze,
    market_panic,
    sell_shock,
    volatility_spike,
)
from src.sim import ScenarioManager, SimulationController
from src.sim.config import SimulationConfig
from src.sim.scenario_manager import parse_trigger

REPO_ROOT = Path(__file__).resolve().parents[1]
SCENARIOS_DIR = REPO_ROOT / "config" / "scenarios"


def _limit(
    order_id: str,
    side: Side,
    price: float,
    quantity: float,
    *,
    agent_id: str = "market_maker-000",
    timestamp: float = 0.0,
) -> Order:
    return Order(
        id=order_id,
        agent_id=agent_id,
        side=side,
        price=price,
        quantity=quantity,
        timestamp=timestamp,
        type=OrderType.LIMIT,
    )


def seeded_market(*, levels: int = 8, mm_size: float = 15.0) -> MarketEnvironment:
    """Tight MM quotes plus a wide seed backup so freeze still has a book."""
    env = MarketEnvironment()
    orders: list[Order] = []
    for index in range(levels):
        dist = 0.05 * (index + 1)
        orders.append(
            _limit(
                f"mm-bid-{index}",
                Side.BUY,
                round(100.0 - dist, 10),
                mm_size,
                timestamp=float(index),
            )
        )
        orders.append(
            _limit(
                f"mm-ask-{index}",
                Side.SELL,
                round(100.0 + dist, 10),
                mm_size,
                timestamp=float(index),
            )
        )
    orders.append(
        _limit(
            "seed-bid",
            Side.BUY,
            98.0,
            10.0,
            agent_id="seed",
            timestamp=100.0,
        )
    )
    orders.append(
        _limit(
            "seed-ask",
            Side.SELL,
            102.0,
            10.0,
            agent_id="seed",
            timestamp=100.0,
        )
    )
    env.initialize(orders)
    return env


def _metrics(env: MarketEnvironment) -> tuple[float, float | None]:
    liquidity = LiquidityEngine().calculate_liquidity(env)
    return liquidity, env.spread


def _degraded(
    before_liq: float,
    before_spread: float | None,
    after_liq: float,
    after_spread: float | None,
) -> bool:
    liquidity_drop = after_liq < before_liq * 0.9
    if after_spread is None and before_spread is not None:
        spread_wider = True
    elif before_spread is None or after_spread is None:
        spread_wider = False
    else:
        spread_wider = after_spread > before_spread * 1.1
    return liquidity_drop or spread_wider


def _window_after_shock(
    env: MarketEnvironment, shock: MarketShock, shock_type: str, ticks: int = 3
) -> tuple[float, float | None, float, float | None]:
    before_liq, before_spread = _metrics(env)
    shock.inject_shock(env, shock_type)
    liqs = [LiquidityEngine().calculate_liquidity(env)]
    spreads = [env.spread]
    for _ in range(ticks):
        env.simulation_tick()
        liqs.append(LiquidityEngine().calculate_liquidity(env))
        spreads.append(env.spread)
    after_liq = min(liqs)
    finite = [s for s in spreads if s is not None]
    after_spread = None if not finite and any(s is None for s in spreads) else (
        max(finite) if finite else None
    )
    if any(s is None for s in spreads) and before_spread is not None:
        after_spread = None
    return before_liq, before_spread, after_liq, after_spread


@pytest.mark.parametrize("shock_type", list(SHOCK_TYPES))
def test_each_shock_degrades_liquidity_or_widens_spread(shock_type: str) -> None:
    env = seeded_market()
    shock = MarketShock(shock_intensity=1.0, freeze_ticks=5)
    mm = MarketMaker("market_maker-000")
    mm._live_order_ids = [  # noqa: SLF001 — bind existing MM quotes
        order.id for order in env.book if str(order.agent_id).startswith("market_maker")
    ]
    shock.bind_agents([mm])

    before_liq, before_spread, after_liq, after_spread = _window_after_shock(
        env, shock, shock_type
    )
    assert before_liq > 0
    assert before_spread is not None and before_spread > 0
    assert _degraded(before_liq, before_spread, after_liq, after_spread), (
        f"{shock_type} did not degrade liquidity or widen spread "
        f"(liq {before_liq:.4g} -> {after_liq:.4g}, "
        f"spread {before_spread} -> {after_spread})"
    )


def test_shock_strategies_are_registered() -> None:
    assert sell_shock is not None
    assert liquidity_freeze is not None
    assert volatility_spike is not None
    assert market_panic is not None
    shock = MarketShock()
    with pytest.raises(ValueError, match="unknown shock type"):
        shock.inject_shock(seeded_market(), "not_a_shock")


def test_amplify_volatility_sets_boost() -> None:
    env = seeded_market()
    env.volatility = 0.01
    shock = MarketShock(shock_intensity=1.0)
    shock.inject_shock(env, "sell_shock")  # last_market for no-arg call
    shock.amplify_volatility()
    assert env.volatility_boost > 0
    assert env.volatility > 0.01


def test_liquidity_freeze_stops_market_maker_quotes() -> None:
    env = seeded_market()
    mm = MarketMaker("market_maker-000")
    mm._market = env
    shock = MarketShock(freeze_ticks=4)
    shock.bind_agents([mm])
    shock.inject_shock(env, "liquidity_freeze")
    assert env.liquidity_freeze_remaining == 4
    mm_resting = [
        order for order in env.book if str(order.agent_id).startswith("market_maker")
    ]
    assert mm_resting == []
    from src.agents.base import Action

    obs = mm.observe(env)
    assert mm.decide(obs) is Action.HOLD


@pytest.mark.parametrize(
    ("name", "shock_type"),
    [
        ("sell_shock", "sell_shock"),
        ("liquidity_freeze", "liquidity_freeze"),
        ("volatility_spike", "volatility_spike"),
        ("market_panic", "market_panic"),
    ],
)
def test_scenario_configs_load(name: str, shock_type: str) -> None:
    manager = ScenarioManager()
    spec = manager.load_scenario(name)
    assert spec.name == name
    assert spec.shock_type == shock_type
    assert spec.simulation is not None
    assert spec.simulation.num_agents == 50
    assert (SCENARIOS_DIR / f"{name}.yaml").is_file()


def test_switch_scenario_resets_trigger() -> None:
    manager = ScenarioManager()
    first = manager.load_scenario("sell_shock")
    assert first.shock_type == "sell_shock"
    manager._fired = True  # noqa: SLF001
    second = manager.switch_scenario("market_panic")
    assert second.shock_type == "market_panic"
    assert manager._fired is False  # noqa: SLF001


def test_parse_trigger_tick_and_volatility() -> None:
    tick = parse_trigger("at tick 200")
    assert tick.kind == "tick"
    assert tick.at_tick == 200
    assert tick.matches(200, 0.0) is True
    assert tick.matches(199, 0.0) is False

    vol = parse_trigger("if volatility > 0.05")
    assert vol.kind == "volatility"
    assert vol.volatility_gt == pytest.approx(0.05)
    assert vol.matches(1, 0.06) is True
    assert vol.matches(1, 0.05) is False


def test_maybe_inject_fires_at_named_tick(tmp_path: Path) -> None:
    scenarios = tmp_path / "scenarios"
    scenarios.mkdir()
    (scenarios / "sell_shock.yaml").write_text(
        "\n".join(
            [
                "name: sell_shock",
                "shock_type: sell_shock",
                "shock_intensity: 1.0",
                'trigger: "at tick 2"',
                "freeze_ticks: 1",
            ]
        ),
        encoding="utf-8",
    )
    manager = ScenarioManager(scenarios_dir=scenarios)
    manager.load_scenario("sell_shock")
    env = seeded_market()
    before, _ = _metrics(env)
    assert manager.maybe_inject(env) is False
    env.time_step = 1
    assert manager.maybe_inject(env) is True
    after, _ = _metrics(env)
    assert after < before
    assert manager.maybe_inject(env) is False


def test_controller_injects_scenario_during_loop(tmp_path: Path) -> None:
    scenarios = tmp_path / "scenarios"
    scenarios.mkdir()
    (scenarios / "liquidity_freeze.yaml").write_text(
        "\n".join(
            [
                "name: liquidity_freeze",
                "shock_type: liquidity_freeze",
                "shock_intensity: 1.0",
                'trigger: "at tick 3"',
                "freeze_ticks: 5",
                "simulation:",
                "  num_agents: 5",
                "  agent_mix:",
                "    market_maker: 1",
                "    momentum: 1",
                "    liquidity: 1",
                "    noise: 1",
                "    institutional: 1",
                "  market_duration: 8",
                "  volatility_threshold: 0.05",
                "  seed: 7",
            ]
        ),
        encoding="utf-8",
    )
    manager = ScenarioManager(scenarios_dir=scenarios)
    spec = manager.load_scenario("liquidity_freeze")
    assert spec.simulation is not None
    controller = SimulationController(
        run_id="shock-loop",
        output_root=tmp_path,
        scenario_manager=manager,
    )
    controller.initialize_simulation(spec.simulation)
    path = controller.start_simulation()
    frame = pd.read_csv(path)
    assert manager._fired is True  # noqa: SLF001
    assert len(frame) == 8
    assert controller.market is not None


def test_controller_scenario_name_loads_bundled_config(tmp_path: Path) -> None:
    tiny = SimulationConfig.model_validate(
        {
            "num_agents": 5,
            "agent_mix": {
                "market_maker": 1,
                "momentum": 1,
                "liquidity": 1,
                "noise": 1,
                "institutional": 1,
            },
            "market_duration": 4,
            "volatility_threshold": 0.05,
            "seed": 3,
        }
    )
    controller = SimulationController(
        run_id="named",
        output_root=tmp_path,
        scenario="liquidity_freeze",
    )
    controller.initialize_simulation(tiny)
    assert controller.scenario_manager.active is not None
    assert controller.scenario_manager.active.shock_type == "liquidity_freeze"
    controller.start_simulation()
    assert controller.scenario_manager.shock is not None


# Mid gap at tick 55 vs a no-shock baseline. Crash detector is 5% peak-to-last
# within 10 ticks and liquidity_index < 1.0. Peak drop should stay in 5–10%.
_SELL_SHOCK_MID_GAP = 0.15
_COMPARE_TICKS = 75
_INJECT_TICK = 50
_POST_SHOCK_TICK = 55
_CRASH_DROP_PCT = 0.05
_CRASH_DROP_PCT_MAX = 0.12


def test_sell_shock_submits_volume_and_moves_mid_vs_default(tmp_path: Path) -> None:
    """sell_shock must persist across ticks, move mid, and trip crash_flag."""
    default_path = REPO_ROOT / "config" / "default_scenario.yaml"
    baseline_cfg = SimulationConfig.from_yaml(default_path).model_copy(
        update={"market_duration": _COMPARE_TICKS}
    )

    shock_manager = ScenarioManager()
    spec = shock_manager.switch_scenario("sell_shock")
    assert spec.simulation is not None
    assert spec.trigger.kind == "tick"
    assert spec.trigger.at_tick == _INJECT_TICK
    shock_cfg = spec.simulation.model_copy(update={"market_duration": _COMPARE_TICKS})
    assert shock_cfg.seed == baseline_cfg.seed
    assert shock_cfg.agent_mix == baseline_cfg.agent_mix

    shock_controller = SimulationController(
        run_id="sell-shock-reg",
        output_root=tmp_path,
        scenario_manager=shock_manager,
    )
    shock_controller.initialize_simulation(shock_cfg)
    shock_path = shock_controller.start_simulation()

    eval_info = shock_manager.last_trigger_eval
    assert shock_manager._fired is True  # noqa: SLF001
    assert eval_info is not None
    assert eval_info["matches"] is True
    assert eval_info["tick_for_match"] == _INJECT_TICK
    assert eval_info["time_step"] == _INJECT_TICK - 1  # time_step + 1 mapping
    assert shock_manager.shock is not None
    assert shock_manager.shock.last_submitted_volume > 0
    assert shock_manager.shock.last_order_count > 0
    assert shock_manager.shock.inject_count == spec.freeze_ticks

    baseline = SimulationController(run_id="default-noshock", output_root=tmp_path)
    baseline.initialize_simulation(baseline_cfg)
    base_path = baseline.start_simulation()

    shocked = pd.read_csv(shock_path)
    plain = pd.read_csv(base_path)
    shock_mid = float(shocked.loc[shocked["tick"] == _POST_SHOCK_TICK, "mid_price"].iloc[0])
    base_mid = float(plain.loc[plain["tick"] == _POST_SHOCK_TICK, "mid_price"].iloc[0])
    gap = abs(shock_mid - base_mid)
    assert gap > _SELL_SHOCK_MID_GAP, (
        f"sell_shock mid at tick {_POST_SHOCK_TICK} ({shock_mid:.4f}) vs "
        f"default_scenario seed {baseline_cfg.seed} ({base_mid:.4f}) "
        f"gap={gap:.4f} <= {_SELL_SHOCK_MID_GAP}; submitted_qty="
        f"{shock_manager.shock.last_submitted_volume:.4f}"
    )

    mid_49 = float(shocked.loc[shocked["tick"] == _INJECT_TICK - 1, "mid_price"].iloc[0])
    mid_50 = float(shocked.loc[shocked["tick"] == _INJECT_TICK, "mid_price"].iloc[0])
    mid_51 = float(shocked.loc[shocked["tick"] == _INJECT_TICK + 1, "mid_price"].iloc[0])
    assert mid_50 < mid_49
    assert mid_51 < mid_49, (
        f"sell_shock recovered by tick {_INJECT_TICK + 1}: "
        f"mid {mid_49:.4f} -> {mid_50:.4f} -> {mid_51:.4f}"
    )

    window = shocked[
        (shocked["tick"] >= _INJECT_TICK)
        & (shocked["tick"] < _INJECT_TICK + spec.freeze_ticks)
    ]
    peak = float(shocked.loc[shocked["tick"] < _INJECT_TICK, "mid_price"].max())
    trough = float(window["mid_price"].min())
    drop_pct = (peak - trough) / peak
    assert drop_pct > _CRASH_DROP_PCT, (
        f"peak-to-trough drop {drop_pct:.4%} at ticks {_INJECT_TICK}-"
        f"{_INJECT_TICK + spec.freeze_ticks - 1} did not exceed 5% "
        f"(peak={peak:.4f} trough={trough:.4f})"
    )
    assert drop_pct < _CRASH_DROP_PCT_MAX, (
        f"peak-to-trough drop {drop_pct:.4%} is too severe for a liquidity "
        f"crisis (want 5–10%, peak={peak:.4f} trough={trough:.4f})"
    )
    assert int(shocked["crash_flag"].sum()) > 0, (
        "crash_flag never fired; need >5% peak-to-last drop within 10 ticks "
        f"and liquidity_index < 1.0 (max drop={drop_pct:.4%}, "
        f"min liq in window={float(window['liquidity_index'].min()):.4g})"
    )

    last_crisis = _INJECT_TICK + spec.freeze_ticks - 1
    rec0 = last_crisis + 1
    rec3 = last_crisis + 4

    def _spread(tick: int) -> float:
        val = shocked.loc[shocked["tick"] == tick, "spread"].iloc[0]
        assert pd.notna(val), f"spread missing at tick {tick}"
        return float(val)

    def _liq(tick: int) -> float:
        return float(shocked.loc[shocked["tick"] == tick, "liquidity_index"].iloc[0])

    spread_crisis = _spread(last_crisis)
    spread_0 = _spread(rec0)
    spread_3 = _spread(rec3)
    liq_crisis = _liq(last_crisis)
    liq_0 = _liq(rec0)
    liq_3 = _liq(rec3)
    assert spread_crisis > 1.0
    assert spread_0 > 0.35, (
        f"spread snapped to {spread_0:.4f} at tick {rec0} right after crisis "
        f"{spread_crisis:.4f} at tick {last_crisis}"
    )
    assert spread_3 < spread_0 * 0.9, (
        f"spread did not improve over recovery ticks {rec0}->{rec3}: "
        f"{spread_0:.4f} -> {spread_3:.4f}"
    )
    assert liq_0 < 8.0, (
        f"liquidity_index snapped to {liq_0:.3f} at tick {rec0} from "
        f"crisis {liq_crisis:.3f} at tick {last_crisis}"
    )
    assert liq_3 > liq_0, (
        f"liquidity_index did not improve over recovery ticks {rec0}->{rec3}: "
        f"{liq_0:.3f} -> {liq_3:.3f}"
    )
