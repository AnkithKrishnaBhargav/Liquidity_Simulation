/**
 * Data contract (Zod side). Mirrors api/schemas.py field for field; contract.test.ts fails if the
 * two drift apart. Every field is always present (missing values are null) and unknown keys are
 * rejected, so a renamed or added column breaks validation instead of silently passing through.
 */
import { z } from 'zod'

export const CONTRACT_VERSION = '1.1.0'

const num = z.number()
const int = z.int()
const nnum = z.number().nullable()
const nint = z.int().nullable()
const nbool = z.boolean().nullable()

export const Regime = z.enum(['BASELINE', 'SELL_SHOCK', 'LIQUIDITY_FREEZE', 'VOLATILITY_SPIKE', 'MARKET_PANIC'])
export const Study = z.enum(['S1', 'S2', 'S3', 'S4', 'S5', 'S6'])
export const Tier = z.enum(['primary', 'legacy', 'fixture'])
export const WilsonSource = z.enum(['file', 'computed'])
export const DepthStage = z.enum(['pre_shock', 'shock_onset', 'crisis_freeze', 'recovery', 'post_shock'])
export const ScalingStudy = z.enum(['phase9_population', 'phase13_population', 'milestone3_workers'])

// ----------------------------------------------------------------------------- rows

export const SweepEpisode = z.strictObject({
  study: Study,
  regime: Regime,
  n_mm: int,
  intensity: num,
  seed: int,
  episode: nint,
  crashed: z.boolean(),
  max_drawdown: nnum,
  peak_spread: nnum,
  peak_spread_sentinel: z.boolean(),
  recovered: nbool,
  recovery_ticks: nnum,
  right_censored: nbool,
})

export const SweepCell = z.strictObject({
  study: Study,
  regime: Regime,
  n_mm: int,
  intensity: num,
  n: int,
  k: int,
  collapse_prob: num,
  wilson_lo: num,
  wilson_hi: num,
  wilson_source: WilsonSource,
  max_drawdown: nnum,
  peak_spread: nnum,
  peak_spread_sentinel: z.boolean(),
  depth_depletion: nnum,
  recovery_gap_ticks: nnum,
  recovery_gap_ci_lo: nnum,
  recovery_gap_ci_hi: nnum,
  price_recovery_rate: nnum,
  liquidity_recovery_rate: nnum,
  price_recovery_ticks: nnum,
  liquidity_recovery_ticks: nnum,
  kyle_lambda: nnum,
})

export const AblationRow = z.strictObject({
  study: z.literal('S4'),
  config: z.string(),
  label: z.string(),
  regime: Regime,
  intensity: num,
  n_mm: int,
  n_institutional: int,
  n_momentum: int,
  n: int,
  k: int,
  collapse_prob: num,
  wilson_lo: num,
  wilson_hi: num,
  wilson_source: WilsonSource,
  max_drawdown: num,
  spread_expansion: num,
  depth_depletion: num,
  recovery_gap_reported: num,
  recovery_gap_reliable: z.boolean(),
})

export const ScalingRow = z.strictObject({
  study: ScalingStudy,
  population_size: int,
  num_workers: int,
  num_ticks: int,
  init_runtime_sec: nnum,
  sim_runtime_sec: num,
  total_runtime_sec: nnum,
  orders: nint,
  orders_cancelled: nint,
  orders_per_sec: num,
  events_per_sec: nnum,
  decisions_per_sec: nnum,
  memory_mb: num,
  cpu_utilization_pct: num,
  speedup_reported: nnum,
  speedup_total_runtime: nnum,
  parallel_efficiency_pct: nnum,
  comm_overhead_ms: nnum,
})

export const ExecutionModeRow = z.strictObject({
  mode: z.string(),
  label: z.string(),
  workers: int,
  runtime_sec: num,
  orders_matched: int,
  orders_per_sec: num,
  speedup_reported: num,
  efficiency_reported: num,
  efficiency_valid: z.boolean(),
  same_workload_as_baseline: z.boolean(),
})

export const ComputeBenchRow = z.strictObject({
  num_agents: int,
  num_market_makers: int,
  num_noise_traders: int,
  num_iterations: int,
  total_decisions: int,
  cpu_runtime_sec: num,
  cpu_latency_ms: num,
  cpu_decisions_per_sec: num,
  cpu_memory_mb: num,
  gpu_runtime_sec: num,
  gpu_latency_ms: num,
  gpu_decisions_per_sec: num,
  gpu_memory_mb: num,
  speedup: num,
  gpu_execution_mode: z.string(),
  gpu_device: z.string(),
  cuda_available: z.boolean(),
  d2h_transfer_sec: nnum,
  note: z.string(),
})

export const FeasibilityRow = z.strictObject({
  agents: int,
  allocation_time_sec: num,
  buffer_memory_mb: num,
  decision_time_sec: num,
  decisions_per_sec: num,
  orders_generated: int,
  feasible: z.boolean(),
  recommendation: z.string(),
})

export const EconometricsSummary = z.strictObject({
  regime: Regime,
  source_seed: nint,
  seed_crashed: nbool,
  max_drawdown: num,
  drawdown_censored: z.boolean(),
  drawdown_series: z.array(num),
  kyle_lambda: num,
  kyle_se: num,
  kyle_t: num,
  kyle_p: num,
  kyle_r2: num,
  kyle_ci_lo: num,
  kyle_ci_hi: num,
  kyle_n: int,
  amihud_ratio: num,
  amihud_median: num,
  amihud_n: int,
  vpin_mean: num,
  vpin_max: num,
  vpin_alert: z.boolean(),
  var_95: num,
  var_99: num,
  cvar_95: num,
  cvar_99: num,
  max_loss: num,
  downside_deviation: num,
  csd_max_ar1: num,
  csd_final_ar1: num,
  csd_pre_shock_max_ar1: num,
  csd_post_shock_max_ar1: num,
  csd_lead_time_ticks: int,
  csd_bifurcation_risk: z.boolean(),
  csd_early_warning_valid: z.boolean(),
  surface_lambda: num,
  surface_alpha: num,
  surface_beta: num,
  surface_r2: num,
  surface_n: int,
  surface_residual_sd: num,
  surface_status: z.string(),
})

export const PPOEpisode = z.strictObject({
  regime: Regime,
  episode: int,
  seed: int,
  control_pnl: num,
  control_inventory: int,
  rule_pnl: num,
  rule_inventory: int,
  ppo_pnl: num,
  ppo_inventory: int,
  diff_ppo_vs_rule: num,
})

export const PPOEvalSummary = z.strictObject({
  study: Study,
  scope: z.enum(['ALL', 'BASELINE', 'SELL_SHOCK', 'LIQUIDITY_FREEZE', 'VOLATILITY_SPIKE', 'MARKET_PANIC']),
  values_from: z.enum(['file', 'recomputed']),
  n: int,
  sd_ddof: nint,
  control_mean: num,
  control_sd: num,
  rule_mean: num,
  rule_sd: num,
  ppo_mean: num,
  ppo_sd: num,
  ppo_median: nnum,
  ppo_aggregate_mean: nnum,
  ppo_aggregate_sd: nnum,
  diff_mean: nnum,
  welch_t: num,
  welch_p: num,
  paired_t: nnum,
  paired_p: nnum,
  ks_stat: num,
  ks_p: num,
  cohens_d_paired: nnum,
  cohens_d_pooled: nnum,
  cohens_d_unspecified: nnum,
  ppo_vs_control_t: nnum,
  ppo_vs_control_p: nnum,
  ppo_vs_control_p_is_upper_bound: z.boolean(),
  ppo_negative_episodes: nint,
})

export const TickTelemetry = z.strictObject({
  regime: Regime,
  tick: int,
  mid: num,
  bid: nnum,
  ask: nnum,
  spread: num,
  book_empty: z.boolean(),
  bid_depth_l1: nnum,
  bid_depth_l2: nnum,
  bid_depth_l3: nnum,
  bid_depth_l4: nnum,
  bid_depth_l5: nnum,
  ask_depth_l1: nnum,
  ask_depth_l2: nnum,
  ask_depth_l3: nnum,
  ask_depth_l4: nnum,
  ask_depth_l5: nnum,
  liquidity_index: num,
  crash_flag: z.boolean(),
  volume: nint,
  total_trades: nint,
  inventory: nint,
  pnl: nnum,
  action: nint,
})

export const DepthSnapshotRow = z.strictObject({
  episode: int,
  seed: int,
  tick: int,
  regime: Regime,
  intensity: num,
  shock_tick: int,
  stage: DepthStage,
  level: int,
  bid_depth: num,
  ask_depth: num,
  cum_bid_depth: num,
  cum_ask_depth: num,
  cum_total_depth: num,
})

export const ROW_SCHEMAS = {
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
} as const

export type RowSchemaName = keyof typeof ROW_SCHEMAS
export const RowSchemaName = z.enum(Object.keys(ROW_SCHEMAS) as [RowSchemaName, ...RowSchemaName[]])

// ----------------------------------------------------------------------------- envelope

export const DatasetEnvelope = z.strictObject({
  id: z.string(),
  row_schema: RowSchemaName,
  contract_version: z.string(),
  rows: z.array(z.record(z.string(), z.unknown())),
})

// ----------------------------------------------------------------------------- manifest

export const SourceFile = z.strictObject({ path: z.string(), sha256: z.string(), bytes: int, rows: nint })
export const CrossCheck = z.strictObject({ path: z.string(), sha256: z.string(), check: z.string(), passed: z.boolean() })
export const Provenance = z.strictObject({ value: z.string().nullable(), source: z.string().nullable() })
export const SeedRange = z.strictObject({ min: int, max: int, count: nint, contiguous: nbool, source: z.string() })
export const DerivedField = z.strictObject({ field: z.string(), method: z.string() })

export const DatasetEntry = z.strictObject({
  id: z.string(),
  title: z.string(),
  row_schema: RowSchemaName,
  study: z.string().nullable(),
  tier: Tier,
  path: z.string(),
  row_count: int,
  output_sha256: z.string(),
  source: SourceFile,
  cross_checks: z.array(CrossCheck),
  generating_script: z.string().nullable(),
  git_commit: Provenance,
  generated_at: Provenance,
  seed_range: SeedRange.nullable(),
  derived_fields: z.array(DerivedField),
  unavailable_fields: z.array(z.string()),
  caveats: z.array(z.string()),
})

export const UnexportedSource = z.strictObject({ path: z.string(), sha256: z.string(), bytes: int, reason: z.string() })

export const StudySetup = z.strictObject({
  id: z.string(),
  title: z.string(),
  script: z.string(),
  n_mm_levels: z.array(int),
  intensities: z.array(num),
  episodes_per_cell: z.array(int),
  horizon_ticks: nint,
  shock_tick: nint,
  crash_definition: z.string(),
  setup_source: z.string(),
})

export const Manifest = z.strictObject({
  contract_version: z.string(),
  generated_at: z.string(),
  generator: z.string(),
  repo_commit: z.string().nullable(),
  repo_dirty: nbool,
  datasets: z.array(DatasetEntry),
  studies: z.array(StudySetup),
  unexported_sources: z.array(UnexportedSource),
})

// ----------------------------------------------------------------------------- reconciliation

export const FactTopic = z.enum(['test_count', 'throughput', 'threshold', 'philox', 'study_table', 'ppo', 'econometrics'])
export const FactStatus = z.enum(['discrepancy', 'consistent', 'unverified', 'extraction_failed'])

export const SourceRef = z.strictObject({
  kind: z.enum(['doc', 'data', 'code', 'static_count']),
  path: z.string(),
  line: nint,
  locator: z.string(),
  excerpt: z.string().nullable(),
})

export const Observation = z.strictObject({
  role: z.enum(['reference', 'claim', 'context']),
  value: z.union([z.number(), z.string(), z.null()]),
  display: z.string(),
  comparator: z.enum(['eq', 'gte', 'lte']),
  agrees: nbool,
  source: SourceRef,
  note: z.string().nullable(),
})

export const Fact = z.strictObject({
  id: z.string(),
  topic: FactTopic,
  claim: z.string(),
  unit: z.string().nullable(),
  status: FactStatus,
  inconsistency_ref: z.string().nullable(),
  observations: z.array(Observation),
})

export const StatusCounts = z.strictObject({ discrepancy: int, consistent: int, unverified: int, extraction_failed: int })

export const ReconciliationReport = z.strictObject({
  contract_version: z.string(),
  generated_at: z.string(),
  documents_scanned: z.array(z.string()),
  counts: StatusCounts,
  counts_by_topic: z.record(z.string(), StatusCounts),
  facts: z.array(Fact),
})

export const DOCUMENT_SCHEMAS = { DatasetEnvelope, Manifest, ReconciliationReport } as const

// ----------------------------------------------------------------------------- inferred types

export type Regime = z.infer<typeof Regime>
export type Study = z.infer<typeof Study>
export type Tier = z.infer<typeof Tier>
export type SweepEpisode = z.infer<typeof SweepEpisode>
export type SweepCell = z.infer<typeof SweepCell>
export type AblationRow = z.infer<typeof AblationRow>
export type ScalingRow = z.infer<typeof ScalingRow>
export type ExecutionModeRow = z.infer<typeof ExecutionModeRow>
export type ComputeBenchRow = z.infer<typeof ComputeBenchRow>
export type FeasibilityRow = z.infer<typeof FeasibilityRow>
export type EconometricsSummary = z.infer<typeof EconometricsSummary>
export type PPOEpisode = z.infer<typeof PPOEpisode>
export type PPOEvalSummary = z.infer<typeof PPOEvalSummary>
export type TickTelemetry = z.infer<typeof TickTelemetry>
export type DepthSnapshotRow = z.infer<typeof DepthSnapshotRow>
export type DatasetEnvelope = z.infer<typeof DatasetEnvelope>
export type DatasetEntry = z.infer<typeof DatasetEntry>
export type StudySetup = z.infer<typeof StudySetup>
export type Manifest = z.infer<typeof Manifest>
export type Observation = z.infer<typeof Observation>
export type Fact = z.infer<typeof Fact>
export type ReconciliationReport = z.infer<typeof ReconciliationReport>

export type RowOf<N extends RowSchemaName> = z.infer<(typeof ROW_SCHEMAS)[N]>
