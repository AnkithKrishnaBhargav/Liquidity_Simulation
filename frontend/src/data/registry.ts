/**
 * Known dataset ids and the row schema each one carries. Lets callers write
 * `client.dataset('s4_systemic_collapse_cells')` and get `SweepCell[]` back without a cast.
 * registry.test.ts fails if this list and manifest.json disagree.
 */
import type { RowSchemaName } from './schemas'

export const DATASETS = {
  s1_scenario_episodes: 'SweepEpisode',
  s1_scenario_cells: 'SweepCell',
  s2_mm_population_episodes: 'SweepEpisode',
  s2_mm_population_cells: 'SweepCell',
  s3_systematic_crisis_cells: 'SweepCell',
  s4_systemic_collapse_cells: 'SweepCell',
  s4_ablation: 'AblationRow',
  s5_phase_transition_episodes: 'SweepEpisode',
  s5_phase_transition_cells: 'SweepCell',
  telemetry_s1_seed3000: 'TickTelemetry',
  telemetry_legacy_i1_8: 'TickTelemetry',
  telemetry_fixture_i2_5: 'TickTelemetry',
  econometrics_s1_seed3000: 'EconometricsSummary',
  depth_snapshots: 'DepthSnapshotRow',
  ppo_s6_episodes: 'PPOEpisode',
  ppo_s6_summary: 'PPOEvalSummary',
  ppo_s5_legacy_summary: 'PPOEvalSummary',
  compute_bench_phase7: 'ComputeBenchRow',
  scaling_phase9: 'ScalingRow',
  scaling_phase13: 'ScalingRow',
  scaling_milestone3: 'ScalingRow',
  execution_modes_phase13: 'ExecutionModeRow',
  feasibility_1m_phase13: 'FeasibilityRow',
} as const satisfies Record<string, RowSchemaName>

export type DatasetId = keyof typeof DATASETS
export type SchemaOf<I extends DatasetId> = (typeof DATASETS)[I]

export function isDatasetId(id: string): id is DatasetId {
  return Object.hasOwn(DATASETS, id)
}
