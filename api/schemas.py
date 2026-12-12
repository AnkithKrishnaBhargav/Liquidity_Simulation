"""Output data contract (pydantic side).

Every JSON file written to ``frontend/public/data`` is validated against these models, and
``frontend/src/data/schemas.ts`` declares the same shapes in Zod. ``contract.schema.json`` is
generated from this module; the frontend test-suite fails if the two sides disagree.

Conventions (see DATA_CONTRACT.md):
- every field is always present; a value that does not exist in the source is ``null``
- percentages are in percent units (0-100) unless the name ends in ``_prob``/``_frac``
- extra keys are rejected on both sides
"""
from __future__ import annotations

from typing import Literal, Union

from pydantic import BaseModel, ConfigDict

CONTRACT_VERSION = "1.1.0"

Regime = Literal["BASELINE", "SELL_SHOCK", "LIQUIDITY_FREEZE", "VOLATILITY_SPIKE", "MARKET_PANIC"]
Study = Literal["S1", "S2", "S3", "S4", "S5", "S6"]
Tier = Literal["primary", "legacy", "fixture"]
WilsonSource = Literal["file", "computed"]
DepthStage = Literal["pre_shock", "shock_onset", "crisis_freeze", "recovery", "post_shock"]
ScalingStudy = Literal["phase9_population", "phase13_population", "milestone3_workers"]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


# --------------------------------------------------------------------------- rows


class SweepEpisode(Strict):
    study: Study
    regime: Regime
    n_mm: int
    intensity: float
    seed: int
    episode: Union[int, None]
    crashed: bool
    max_drawdown: Union[float, None]
    peak_spread: Union[float, None]
    peak_spread_sentinel: bool
    recovered: Union[bool, None]
    recovery_ticks: Union[float, None]
    right_censored: Union[bool, None]


class SweepCell(Strict):
    study: Study
    regime: Regime
    n_mm: int
    intensity: float
    n: int
    k: int
    collapse_prob: float
    wilson_lo: float
    wilson_hi: float
    wilson_source: WilsonSource
    max_drawdown: Union[float, None]
    peak_spread: Union[float, None]
    peak_spread_sentinel: bool
    depth_depletion: Union[float, None]
    recovery_gap_ticks: Union[float, None]
    recovery_gap_ci_lo: Union[float, None]
    recovery_gap_ci_hi: Union[float, None]
    price_recovery_rate: Union[float, None]
    liquidity_recovery_rate: Union[float, None]
    price_recovery_ticks: Union[float, None]
    liquidity_recovery_ticks: Union[float, None]
    kyle_lambda: Union[float, None]


class AblationRow(Strict):
    study: Literal["S4"]
    config: str
    label: str
    regime: Regime
    intensity: float
    n_mm: int
    n_institutional: int
    n_momentum: int
    n: int
    k: int
    collapse_prob: float
    wilson_lo: float
    wilson_hi: float
    wilson_source: WilsonSource
    max_drawdown: float
    spread_expansion: float
    depth_depletion: float
    recovery_gap_reported: float
    recovery_gap_reliable: bool


class ScalingRow(Strict):
    study: ScalingStudy
    population_size: int
    num_workers: int
    num_ticks: int
    init_runtime_sec: Union[float, None]
    sim_runtime_sec: float
    total_runtime_sec: Union[float, None]
    orders: Union[int, None]
    orders_cancelled: Union[int, None]
    orders_per_sec: float
    events_per_sec: Union[float, None]
    decisions_per_sec: Union[float, None]
    memory_mb: float
    cpu_utilization_pct: float
    speedup_reported: Union[float, None]
    speedup_total_runtime: Union[float, None]
    parallel_efficiency_pct: Union[float, None]
    comm_overhead_ms: Union[float, None]


class ExecutionModeRow(Strict):
    mode: str
    label: str
    workers: int
    runtime_sec: float
    orders_matched: int
    orders_per_sec: float
    speedup_reported: float
    efficiency_reported: float
    efficiency_valid: bool
    same_workload_as_baseline: bool


class ComputeBenchRow(Strict):
    num_agents: int
    num_market_makers: int
    num_noise_traders: int
    num_iterations: int
    total_decisions: int
    cpu_runtime_sec: float
    cpu_latency_ms: float
    cpu_decisions_per_sec: float
    cpu_memory_mb: float
    gpu_runtime_sec: float
    gpu_latency_ms: float
    gpu_decisions_per_sec: float
    gpu_memory_mb: float
    speedup: float
    gpu_execution_mode: str
    gpu_device: str
    cuda_available: bool
    d2h_transfer_sec: Union[float, None]
    note: str


class FeasibilityRow(Strict):
    agents: int
    allocation_time_sec: float
    buffer_memory_mb: float
    decision_time_sec: float
    decisions_per_sec: float
    orders_generated: int
    feasible: bool
    recommendation: str


class EconometricsSummary(Strict):
    regime: Regime
    source_seed: Union[int, None]
    seed_crashed: Union[bool, None]
    max_drawdown: float
    drawdown_censored: bool
    drawdown_series: list[float]
    kyle_lambda: float
    kyle_se: float
    kyle_t: float
    kyle_p: float
    kyle_r2: float
    kyle_ci_lo: float
    kyle_ci_hi: float
    kyle_n: int
    amihud_ratio: float
    amihud_median: float
    amihud_n: int
    vpin_mean: float
    vpin_max: float
    vpin_alert: bool
    var_95: float
    var_99: float
    cvar_95: float
    cvar_99: float
    max_loss: float
    downside_deviation: float
    csd_max_ar1: float
    csd_final_ar1: float
    csd_pre_shock_max_ar1: float
    csd_post_shock_max_ar1: float
    csd_lead_time_ticks: int
    csd_bifurcation_risk: bool
    csd_early_warning_valid: bool
    surface_lambda: float
    surface_alpha: float
    surface_beta: float
    surface_r2: float
    surface_n: int
    surface_residual_sd: float
    surface_status: str


class PPOEpisode(Strict):
    regime: Regime
    episode: int
    seed: int
    control_pnl: float
    control_inventory: int
    rule_pnl: float
    rule_inventory: int
    ppo_pnl: float
    ppo_inventory: int
    diff_ppo_vs_rule: float


class PPOEvalSummary(Strict):
    study: Study
    scope: Literal["ALL", "BASELINE", "SELL_SHOCK", "LIQUIDITY_FREEZE", "VOLATILITY_SPIKE", "MARKET_PANIC"]
    values_from: Literal["file", "recomputed"]
    n: int
    sd_ddof: Union[int, None]
    control_mean: float
    control_sd: float
    rule_mean: float
    rule_sd: float
    ppo_mean: float
    ppo_sd: float
    ppo_median: Union[float, None]
    ppo_aggregate_mean: Union[float, None]
    ppo_aggregate_sd: Union[float, None]
    diff_mean: Union[float, None]
    welch_t: float
    welch_p: float
    paired_t: Union[float, None]
    paired_p: Union[float, None]
    ks_stat: float
    ks_p: float
    cohens_d_paired: Union[float, None]
    cohens_d_pooled: Union[float, None]
    cohens_d_unspecified: Union[float, None]
    ppo_vs_control_t: Union[float, None]
    ppo_vs_control_p: Union[float, None]
    ppo_vs_control_p_is_upper_bound: bool
    ppo_negative_episodes: Union[int, None]


class TickTelemetry(Strict):
    regime: Regime
    tick: int
    mid: float
    bid: Union[float, None]
    ask: Union[float, None]
    spread: float
    book_empty: bool
    bid_depth_l1: Union[float, None]
    bid_depth_l2: Union[float, None]
    bid_depth_l3: Union[float, None]
    bid_depth_l4: Union[float, None]
    bid_depth_l5: Union[float, None]
    ask_depth_l1: Union[float, None]
    ask_depth_l2: Union[float, None]
    ask_depth_l3: Union[float, None]
    ask_depth_l4: Union[float, None]
    ask_depth_l5: Union[float, None]
    liquidity_index: float
    crash_flag: bool
    volume: Union[int, None]
    total_trades: Union[int, None]
    inventory: Union[int, None]
    pnl: Union[float, None]
    action: Union[int, None]


class DepthSnapshotRow(Strict):
    episode: int
    seed: int
    tick: int
    regime: Regime
    intensity: float
    shock_tick: int
    stage: DepthStage
    level: int
    bid_depth: float
    ask_depth: float
    cum_bid_depth: float
    cum_ask_depth: float
    cum_total_depth: float


ROW_MODELS: dict[str, type[Strict]] = {
    m.__name__: m
    for m in (
        SweepEpisode,
        SweepCell,
        AblationRow,
        ScalingRow,
        ExecutionModeRow,
        ComputeBenchRow,
        FeasibilityRow,
        EconometricsSummary,
        PPOEpisode,
        PPOEvalSummary,
        TickTelemetry,
        DepthSnapshotRow,
    )
}
RowSchemaName = Literal[
    "SweepEpisode",
    "SweepCell",
    "AblationRow",
    "ScalingRow",
    "ExecutionModeRow",
    "ComputeBenchRow",
    "FeasibilityRow",
    "EconometricsSummary",
    "PPOEpisode",
    "PPOEvalSummary",
    "TickTelemetry",
    "DepthSnapshotRow",
]


# --------------------------------------------------------------------------- envelope


class DatasetEnvelope(Strict):
    id: str
    row_schema: RowSchemaName
    contract_version: str
    rows: list[dict]


# --------------------------------------------------------------------------- manifest


class SourceFile(Strict):
    path: str
    sha256: str
    bytes: int
    rows: Union[int, None]


class CrossCheck(Strict):
    path: str
    sha256: str
    check: str
    passed: bool


class Provenance(Strict):
    value: Union[str, None]
    source: Union[str, None]


class SeedRange(Strict):
    min: int
    max: int
    count: Union[int, None]
    contiguous: Union[bool, None]
    source: str


class DerivedField(Strict):
    field: str
    method: str


class DatasetEntry(Strict):
    id: str
    title: str
    row_schema: RowSchemaName
    study: Union[str, None]
    tier: Tier
    path: str
    row_count: int
    output_sha256: str
    source: SourceFile
    cross_checks: list[CrossCheck]
    generating_script: Union[str, None]
    git_commit: Provenance
    generated_at: Provenance
    seed_range: Union[SeedRange, None]
    derived_fields: list[DerivedField]
    unavailable_fields: list[str]
    caveats: list[str]


class UnexportedSource(Strict):
    path: str
    sha256: str
    bytes: int
    reason: str


class StudySetup(Strict):
    id: str
    title: str
    script: str
    n_mm_levels: list[int]
    intensities: list[float]
    episodes_per_cell: list[int]
    horizon_ticks: Union[int, None]
    shock_tick: Union[int, None]
    crash_definition: str
    setup_source: str


class Manifest(Strict):
    contract_version: str
    generated_at: str
    generator: str
    repo_commit: Union[str, None]
    repo_dirty: Union[bool, None]
    datasets: list[DatasetEntry]
    studies: list[StudySetup]
    unexported_sources: list[UnexportedSource]


# --------------------------------------------------------------------------- reconciliation

FactTopic = Literal[
    "test_count", "throughput", "threshold", "philox", "study_table", "ppo", "econometrics"
]
FactStatus = Literal["discrepancy", "consistent", "unverified", "extraction_failed"]


class SourceRef(Strict):
    kind: Literal["doc", "data", "code", "static_count"]
    path: str
    line: Union[int, None]
    locator: str
    excerpt: Union[str, None]


class Observation(Strict):
    role: Literal["reference", "claim", "context"]
    value: Union[float, str, None]
    display: str
    comparator: Literal["eq", "gte", "lte"]
    agrees: Union[bool, None]
    source: SourceRef
    note: Union[str, None]


class Fact(Strict):
    id: str
    topic: FactTopic
    claim: str
    unit: Union[str, None]
    status: FactStatus
    inconsistency_ref: Union[str, None]
    observations: list[Observation]


class StatusCounts(Strict):
    discrepancy: int
    consistent: int
    unverified: int
    extraction_failed: int


class ReconciliationReport(Strict):
    contract_version: str
    generated_at: str
    documents_scanned: list[str]
    counts: StatusCounts
    counts_by_topic: dict[str, StatusCounts]
    facts: list[Fact]


DOCUMENT_MODELS: dict[str, type[Strict]] = {
    "DatasetEnvelope": DatasetEnvelope,
    "Manifest": Manifest,
    "ReconciliationReport": ReconciliationReport,
}


def contract_json_schema() -> dict:
    """JSON Schema for every row and document model, keyed by model name."""
    out: dict[str, dict] = {}
    for name, model in {**ROW_MODELS, **DOCUMENT_MODELS}.items():
        out[name] = model.model_json_schema(mode="serialization")
    return {"contract_version": CONTRACT_VERSION, "schemas": out}
