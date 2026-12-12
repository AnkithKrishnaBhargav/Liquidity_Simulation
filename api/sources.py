"""Raw-file contract: the exact shape ingest expects from research/results and data/results.

CSV sources are checked against an exact column set; JSON sources are parsed with pydantic
models that forbid unknown keys. Any drift raises ``SourceSchemaError`` before data is emitted.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, ValidationError


class SourceSchemaError(ValueError):
    """A raw file no longer matches the shape ingest was written against."""


class IntegrityError(ValueError):
    """A raw file has the right shape but fails a consistency rule (k/n, Wilson, cross-file)."""


# --------------------------------------------------------------------------- CSV


@dataclass(frozen=True)
class CsvSpec:
    path: str
    columns: tuple[str, ...]


CSV_SPECS: dict[str, CsvSpec] = {
    s.path: s
    for s in (
        CsvSpec(
            "research/results/scenario_raw_episodes.csv",
            ("scenario", "episode", "seed", "initial_price", "final_price", "min_price",
             "max_drawdown_percent", "avg_spread", "max_spread", "min_liquidity_index",
             "avg_liquidity_index", "total_volume", "total_trades", "has_crashed",
             "recovery_time", "right_censored"),
        ),
        CsvSpec(
            "research/results/scenario_results.csv",
            ("scenario", "sample_size", "mean_max_drawdown", "median_max_drawdown",
             "p95_max_drawdown", "std_max_drawdown", "crash_probability", "wilson_ci_lower",
             "wilson_ci_upper", "mean_spread", "max_spread", "min_liquidity_index",
             "avg_liquidity_index", "mean_recovery_time", "total_volume", "total_trades"),
        ),
        CsvSpec(
            "research/results/market_maker_raw_episodes.csv",
            ("num_market_makers", "scenario", "seed", "max_drawdown_percent", "avg_spread",
             "max_spread", "min_liquidity_index", "avg_liquidity_index", "has_crashed",
             "recovery_time", "right_censored", "final_price", "initial_price"),
        ),
        CsvSpec(
            "research/results/market_maker_population_results.csv",
            ("num_market_makers", "scenario", "sample_size", "mean_mdd", "median_mdd", "p95_mdd",
             "std_mdd", "crash_count", "crash_probability", "wilson_ci_lower", "wilson_ci_upper",
             "mean_spread", "max_spread", "min_liquidity_index", "avg_liquidity_index",
             "mean_recovery_time", "censored_crashes"),
        ),
        CsvSpec(
            "research/results/systematic_crisis_results.csv",
            ("scenario", "num_market_makers", "shock_intensity", "sample_size", "collapse_prob",
             "collapse_ci_lower", "collapse_ci_upper", "mean_peak_spread", "mean_spread_expansion",
             "mean_depth_depletion_pct", "mean_max_drawdown_pct", "price_recovery_rate",
             "liquidity_recovery_rate", "mean_price_rec_ticks", "mean_liq_rec_ticks",
             "mean_recovery_divergence_gap", "gap_ci_lower", "gap_ci_upper", "mean_kyles_lambda",
             "mean_amihud"),
        ),
        CsvSpec(
            "research/results/systemic_liquidity_collapse_study.csv",
            ("scenario", "num_market_makers", "shock_intensity", "sample_size", "collapse_prob",
             "collapse_ci_lower", "collapse_ci_upper", "mean_drawdown_pct", "mean_peak_spread",
             "mean_spread_expansion", "mean_depth_depletion_pct", "mean_recovery_divergence_gap",
             "gap_ci_lower", "gap_ci_upper", "mean_kyles_lambda", "mean_amihud"),
        ),
        CsvSpec(
            "data/results/research/phase_transition_raw_episodes.csv",
            ("episode_id", "scenario", "market_makers", "shock_intensity", "seed",
             "crash_triggered", "peak_spread", "baseline_spread", "recovered", "recovery_ticks"),
        ),
        CsvSpec(
            "data/results/research/phase_transition_surface.csv",
            ("scenario", "market_makers", "shock_intensity", "valid_episodes", "crash_count",
             "crash_probability", "ci_lower_95", "ci_upper_95", "mean_peak_spread",
             "recovery_count", "mean_recovery_ticks"),
        ),
        CsvSpec(
            "research/results/scenario_telemetry.csv",
            ("scenario", "tick", "price", "spread", "liquidity_index", "volume", "total_trades",
             "is_crash"),
        ),
        CsvSpec(
            "data/results/scenario_telemetry.csv",
            ("scenario", "tick", "price", "spread", "liquidity_index", "inventory", "pnl",
             "is_crash", "action", "volume", "total_trades"),
        ),
        CsvSpec(
            "data/results/test_1.0/scenario_telemetry.csv",
            ("scenario", "tick", "price", "spread", "liquidity_index", "inventory", "pnl",
             "is_crash", "action", "volume", "total_trades"),
        ),
        CsvSpec(
            "research/results/order_book_depth_snapshots.csv",
            ("episode", "seed", "tick", "stage", "level", "bid_depth_level", "ask_depth_level",
             "cum_bid_depth", "cum_ask_depth", "cum_total_depth"),
        ),
        CsvSpec(
            "research/results/econometric_results.csv",
            ("scenario", "max_drawdown_percent", "kyle_lambda", "kyle_t_stat", "kyle_p_val",
             "kyle_r2", "amihud_ratio", "mean_vpin", "max_vpin", "vpin_alert", "csd_max_ar1",
             "csd_pre_shock_ar1", "csd_lead_time_ticks", "csd_bifurcation_risk", "surface_lambda",
             "surface_alpha", "surface_beta", "surface_r2", "surface_status", "var_95", "var_99",
             "cvar_95", "cvar_99"),
        ),
        CsvSpec(
            "research/results/ppo_evaluation_results.csv",
            ("scenario", "episode", "seed", "control_pnl", "control_inventory", "rule_based_pnl",
             "rule_based_inventory", "ppo_pnl", "ppo_inventory", "pnl_diff_ppo_vs_rule"),
        ),
        CsvSpec(
            "research/results/gpu_acceleration_results.csv",
            ("num_agents", "num_iterations", "total_decisions_evaluated",
             "cpu_total_runtime_seconds", "cpu_per_iteration_latency_ms", "cpu_decisions_per_sec",
             "gpu_total_runtime_seconds", "gpu_per_iteration_latency_ms", "gpu_decisions_per_sec",
             "speedup", "gpu_execution_mode", "gpu_memory_mb"),
        ),
        CsvSpec(
            "research/results/scalability_results.csv",
            ("population_size", "num_market_makers", "num_noise_traders", "num_ticks",
             "init_time_seconds", "sim_runtime_seconds", "total_runtime_seconds", "total_orders",
             "orders_per_second", "events_per_second", "memory_mb", "cpu_utilization_pct"),
        ),
        CsvSpec(
            "research/results/scalability_benchmark_results.csv",
            ("num_agents", "num_workers", "single_process", "num_ticks",
             "simulation_runtime_seconds", "orders_per_second", "events_per_second", "memory_mb",
             "cpu_utilization_pct", "speedup", "parallel_efficiency_pct"),
        ),
        CsvSpec(
            "research/results/comprehensive_scalability_study.csv",
            ("population_size", "num_ticks", "sim_runtime_sec", "total_orders_matched",
             "orders_per_second", "agent_decisions_per_second", "memory_mb",
             "cpu_utilization_pct"),
        ),
    )
}


def read_csv(root: Path, rel: str) -> list[dict[str, str]]:
    spec = CSV_SPECS.get(rel)
    if spec is None:
        raise KeyError(f"no CsvSpec registered for {rel}")
    with open(root / rel, newline="", encoding="utf-8") as fh:
        reader = csv.reader(fh)
        try:
            header = next(reader)
        except StopIteration as exc:
            raise SourceSchemaError(f"{rel}: empty file") from exc
        if len(set(header)) != len(header):
            raise SourceSchemaError(f"{rel}: duplicate columns in header {header}")
        missing = [c for c in spec.columns if c not in header]
        unexpected = [c for c in header if c not in spec.columns]
        if missing or unexpected:
            raise SourceSchemaError(
                f"{rel}: column drift (missing={missing}, unexpected={unexpected})"
            )
        rows = []
        for i, values in enumerate(reader, start=2):
            if len(values) != len(header):
                raise SourceSchemaError(f"{rel}:{i}: expected {len(header)} fields, got {len(values)}")
            rows.append(dict(zip(header, values)))
    if not rows:
        raise SourceSchemaError(f"{rel}: no data rows")
    return rows


# --------------------------------------------------------------------------- cell parsers


def as_float(v: str) -> float:
    try:
        x = float(v)
    except ValueError as exc:
        raise SourceSchemaError(f"not a number: {v!r}") from exc
    if not math.isfinite(x):
        raise SourceSchemaError(f"non-finite number: {v!r}")
    return x


def opt_float(v: str) -> Optional[float]:
    return None if v == "" else as_float(v)


def as_int(v: str) -> int:
    x = as_float(v)
    if x != int(x):
        raise SourceSchemaError(f"not an integer: {v!r}")
    return int(x)


def as_bool(v: str) -> bool:
    if v in ("True", "true"):
        return True
    if v in ("False", "false"):
        return False
    raise SourceSchemaError(f"not a boolean: {v!r}")


def as_bool01(v: str) -> bool:
    if v == "1":
        return True
    if v == "0":
        return False
    raise SourceSchemaError(f"not a 0/1 flag: {v!r}")


# --------------------------------------------------------------------------- JSON


class Raw(BaseModel):
    model_config = ConfigDict(extra="forbid")


class RawExperimentManifest(Raw):
    manifest_id: str
    created_at: str
    git_commit: str
    experiments: list[Any]
    artifacts: dict[str, str]
    summary_metrics: dict[str, Any]


class RawSystematicCrisisManifest(Raw):
    experiment_id: str
    objective: str
    seed_range: tuple[int, int]
    total_episodes: int
    output_files: list[str]
    runtime_seconds: float


class RawS3Summary(Raw):
    scenario: str
    num_market_makers: int
    shock_intensity: float
    sample_size: int
    collapse_prob: float
    collapse_ci_lower: float
    collapse_ci_upper: float
    mean_peak_spread: float
    mean_spread_expansion: float
    mean_depth_depletion_pct: float
    mean_max_drawdown_pct: float
    price_recovery_rate: float
    liquidity_recovery_rate: float
    mean_price_rec_ticks: float
    mean_liq_rec_ticks: float
    mean_recovery_divergence_gap: float
    gap_ci_lower: float
    gap_ci_upper: float
    mean_kyles_lambda: float
    mean_amihud: float


class RawThreshold(Raw):
    critical_mm_threshold: Optional[int]
    sub_critical_mm: list[int]
    super_critical_mm: list[int]


class RawS3Meta(Raw):
    generated_at: str
    total_episodes: int
    total_summaries: int
    runtime_seconds: float


class RawS3(Raw):
    meta: RawS3Meta
    critical_thresholds: dict[str, RawThreshold]
    summaries: list[RawS3Summary]


class RawS4Sweep(Raw):
    scenario: str
    num_market_makers: int
    shock_intensity: float
    sample_size: int
    collapse_prob: float
    collapse_ci_lower: float
    collapse_ci_upper: float
    mean_drawdown_pct: float
    mean_peak_spread: float
    mean_spread_expansion: float
    mean_depth_depletion_pct: float
    mean_recovery_divergence_gap: float
    gap_ci_lower: float
    gap_ci_upper: float
    mean_kyles_lambda: float
    mean_amihud: float


class RawAblation(Raw):
    collapse_prob: float
    collapse_ci: tuple[float, float]
    mean_drawdown_pct: float
    mean_spread_expansion: float
    mean_depth_depletion_pct: float
    mean_divergence_gap: float


class RawS4(Raw):
    timestamp: str
    total_runtime_seconds: float
    total_sweep_configurations: int
    sweep_results: list[RawS4Sweep]
    ablation_study: dict[str, RawAblation]


class RawGpuBench(Raw):
    num_agents: int
    num_market_makers: int
    num_noise_traders: int
    num_iterations: int
    total_decisions_evaluated: int
    cpu_total_runtime_seconds: float
    cpu_per_iteration_latency_ms: float
    cpu_decisions_per_sec: float
    cpu_memory_mb: float
    gpu_total_runtime_seconds: float
    gpu_per_iteration_latency_ms: float
    gpu_decisions_per_sec: float
    gpu_memory_mb: float
    speedup: float
    gpu_execution_mode: str
    gpu_device: str
    d2h_transfer_time_sec: Optional[float]
    note: str


class RawGpu(Raw):
    timestamp: str
    device: str
    hardware_cuda_available: bool
    benchmarks: list[RawGpuBench]


class RawScalabilityExp(Raw):
    population_size: int
    num_market_makers: int
    num_noise_traders: int
    num_ticks: int
    init_time_seconds: float
    sim_runtime_seconds: float
    total_runtime_seconds: float
    total_orders: int
    orders_per_second: float
    events_per_second: float
    memory_mb: float
    cpu_utilization_pct: float


class RawScalability(Raw):
    timestamp: str
    experiments: list[RawScalabilityExp]


class RawBenchmarkRow(Raw):
    num_agents: int
    num_workers: int
    single_process: bool
    num_ticks: int
    simulation_runtime_seconds: float
    total_runtime_seconds: float
    total_orders: int
    orders_per_second: float
    total_events: int
    events_per_second: float
    memory_mb: float
    cpu_utilization_pct: float
    comm_overhead_ms: float
    speedup: float
    parallel_efficiency_pct: float


class RawBenchmark(Raw):
    timestamp: str
    system_cpu_cores: int
    benchmarks: list[RawBenchmarkRow]


class RawPopulationScaling(Raw):
    mode: str
    population_size: int
    num_ticks: int
    init_time_sec: float
    sim_runtime_sec: float
    total_orders_matched: int
    total_orders_cancelled: int
    orders_per_second: float
    agent_decisions_per_second: float
    memory_mb: float
    cpu_utilization_pct: float


class RawExecutionMode(Raw):
    mode: str
    workers: int
    runtime_sec: float
    orders_matched: int
    orders_per_sec: float
    speedup: float
    efficiency: float


class RawFeasibility(Raw):
    agents: int
    allocation_time_sec: float
    buffer_memory_mb: float
    single_cycle_decision_time_sec: float
    decision_throughput_per_sec: float
    orders_generated_per_cycle: int
    is_computationally_feasible: bool
    hardware_recommendation: str


class RawComprehensive(Raw):
    timestamp: str
    total_study_runtime_sec: float
    hardware_environment: dict[str, str]
    population_scaling: list[RawPopulationScaling]
    execution_modes: list[RawExecutionMode]
    one_million_agent_feasibility: RawFeasibility


class RawResearchSummaryS6(Raw):
    sample_size: int
    control_mean_pnl: float
    control_std_pnl: float
    rule_based_mean_pnl: float
    rule_based_std_pnl: float
    ppo_mean_pnl: float
    ppo_std_pnl: float
    ppo_median_pnl: float
    welch_t_statistic: float
    welch_p_value: float
    paired_t_statistic: float
    paired_p_value: float
    ks_statistic: float
    ks_p_value: float
    cohens_d: float


class RawLegacyHypothesis(Raw):
    num_eval_episodes: int
    no_action_mean_pnl: float
    no_action_std_pnl: float
    no_action_mean_drawdown: float
    rule_based_mean_pnl: float
    rule_based_std_pnl: float
    rule_based_mean_drawdown: float
    ppo_primary_mean_pnl: float
    ppo_primary_std_pnl: float
    ppo_primary_mean_drawdown: float
    ppo_aggregate_mean_pnl: float
    ppo_aggregate_std_pnl: float
    welch_t_stat_vs_rule_based: float
    welch_p_val_vs_rule_based: str
    paired_t_stat_vs_rule_based: float
    paired_p_val_vs_rule_based: str
    ks_stat_vs_rule_based: float
    ks_p_val_vs_rule_based: str
    cohens_d_vs_rule_based: float
    welch_t_stat_vs_no_action: float
    welch_p_val_vs_no_action: str
    ppo_beats_rule_based: bool
    ppo_beats_no_action: bool


class RawLegacySurface(Raw):
    lambda_coeff: float
    alpha_power: float
    beta_power: float
    r_squared: float


class RawLegacyTail(Raw):
    var_95: float
    cvar_95: float
    var_99: float
    cvar_99: float
    max_loss: float
    downside_deviation: float


class RawLegacyEconometrics(Raw):
    vpin_mean: float
    vpin_max: float
    vpin_status: str
    surface_fit: RawLegacySurface
    tail_risk: RawLegacyTail
    csd_summary: dict[str, Any]


class RawLegacyResearchSummary(Raw):
    mode: str
    total_execution_seconds: float
    total_execution_minutes: float
    phase_transition_grid_points: int
    raw_episodes_recorded: int
    rl_seeds_trained: int
    hypothesis_testing: RawLegacyHypothesis
    econometrics: RawLegacyEconometrics


class RawCanonicalDrawdown(Raw):
    max_drawdown_percent: float
    peak_price: float
    trough_price: float
    peak_index: int
    trough_index: int
    drawdown_series: list[float]
    status: str
    is_censored: bool


class RawTailRisk(Raw):
    status: str
    var_95: float
    cvar_95: float
    var_99: float
    cvar_99: float
    max_loss: float
    downside_deviation: float


class RawAmihud(Raw):
    amihud_ratio: float
    median_illiq: float
    status: str
    sample_size: int


class RawKyle(Raw):
    status: str
    sufficient_data: bool
    lambda_coeff: float
    alpha: float
    standard_error: float
    t_statistic: float
    p_value: float
    r_squared: float
    sample_size: int
    confidence_interval_95: tuple[float, float]


class RawVpin(Raw):
    mean_vpin: float
    max_vpin: float
    toxicity_alert: bool
    status: str


class RawCsd(Raw):
    max_ar1: float
    final_ar1: float
    pre_shock_max_ar1: float
    post_shock_max_ar1: float
    lead_time_ticks: int
    bifurcation_risk: bool
    early_warning_valid: bool


class RawSurface(Raw):
    status: str
    lambda_coeff: float
    alpha_power: float
    beta_power: float
    r_squared: float
    sample_size: int
    residual_std: float


class RawEconRegime(Raw):
    canonical_drawdown: RawCanonicalDrawdown
    tail_risk: RawTailRisk
    amihud_illiquidity: RawAmihud
    kyles_lambda: RawKyle
    vpin: RawVpin
    critical_slowing_down: RawCsd
    price_impact_surface: RawSurface


class RawDepthStage(Raw):
    mean: list[float]
    std: list[float]
    median: list[float]


JSON_MODELS: dict[str, type[BaseModel]] = {
    "research/results/experiment_manifest.json": RawExperimentManifest,
    "research/results/systematic_crisis_manifest.json": RawSystematicCrisisManifest,
    "research/results/systematic_crisis_results.json": RawS3,
    "research/results/systemic_liquidity_collapse_study.json": RawS4,
    "research/results/gpu_acceleration_results.json": RawGpu,
    "research/results/scalability_results.json": RawScalability,
    "research/results/scalability_benchmark_results.json": RawBenchmark,
    "research/results/comprehensive_scalability_study.json": RawComprehensive,
    "research/results/research_summary.json": RawResearchSummaryS6,
    "data/results/research/research_summary.json": RawLegacyResearchSummary,
}

# Top-level dicts keyed by regime/stage rather than fixed field names.
JSON_MAP_MODELS: dict[str, type[BaseModel]] = {
    "research/results/statistical_analysis.json": RawEconRegime,
    "research/results/order_book_depth_snapshots.json": RawDepthStage,
}


def read_json(root: Path, rel: str) -> Any:
    with open(root / rel, encoding="utf-8") as fh:
        payload = json.load(fh)
    try:
        if rel in JSON_MODELS:
            return JSON_MODELS[rel].model_validate(payload)
        if rel in JSON_MAP_MODELS:
            if not isinstance(payload, dict):
                raise SourceSchemaError(f"{rel}: expected an object at top level")
            model = JSON_MAP_MODELS[rel]
            return {k: model.model_validate(v) for k, v in payload.items()}
    except ValidationError as exc:
        raise SourceSchemaError(f"{rel}: JSON shape drift\n{exc}") from exc
    raise KeyError(f"no JSON model registered for {rel}")


# --------------------------------------------------------------------------- hashing


TEXT_SUFFIXES = {".csv", ".json", ".md", ".html", ".txt", ".py"}


def file_digest(path: Path) -> tuple[str, int]:
    """(SHA-256, size) of the file; text files are measured with CRLF normalised to LF.

    The repo is checked out with ``core.autocrlf``, so raw bytes differ between Windows and
    Linux working trees. Normalising makes the hash match git's stored content on every OS.
    """
    data = path.read_bytes()
    if path.suffix.lower() in TEXT_SUFFIXES:
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest(), len(data)


def count_csv_rows(path: Path) -> int:
    with open(path, newline="", encoding="utf-8") as fh:
        return max(0, sum(1 for _ in csv.reader(fh)) - 1)
