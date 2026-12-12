import type { AblationRow, Fact, SweepCell } from '../data/schemas'

export function intervalsOverlap(a: { wilson_lo: number; wilson_hi: number }, b: { wilson_lo: number; wilson_hi: number }): boolean {
  return a.wilson_lo <= b.wilson_hi && b.wilson_lo <= a.wilson_hi
}

export interface Uptick {
  from: SweepCell
  to: SweepCell
  overlap: boolean
}

/** Adjacent N_MM levels where collapse probability rises with more market makers. */
export function upticks(cells: SweepCell[]): Uptick[] {
  const s = [...cells].sort((a, b) => a.n_mm - b.n_mm)
  const out: Uptick[] = []
  for (let i = 1; i < s.length; i++) {
    if (s[i].collapse_prob > s[i - 1].collapse_prob) out.push({ from: s[i - 1], to: s[i], overlap: intervalsOverlap(s[i - 1], s[i]) })
  }
  return out
}

/**
 * Documented claims about individual sweep cells, keyed by reconciliation fact id. Only the cell
 * coordinates live here; values and sources come from the reconciliation report and the data.
 */
export const DOCUMENTED_CELLS: Record<string, { study: SweepCell['study']; regime: SweepCell['regime']; intensity: number; n_mm: number }> = {
  'threshold.phase14.freeze_n8': { study: 'S4', regime: 'LIQUIDITY_FREEZE', intensity: 2.5, n_mm: 8 },
  'threshold.phase14.freeze_n12': { study: 'S4', regime: 'LIQUIDITY_FREEZE', intensity: 2.5, n_mm: 12 },
}

export interface DocumentedCell {
  fact: Fact
  n_mm: number
}

export function documentedCells(facts: Fact[], study: string, regime: string, intensity: number): DocumentedCell[] {
  return Object.entries(DOCUMENTED_CELLS)
    .filter(([, c]) => c.study === study && c.regime === regime && c.intensity === intensity)
    .flatMap(([id, c]) => {
      const fact = facts.find((f) => f.id === id)
      return fact ? [{ fact, n_mm: c.n_mm }] : []
    })
}

const ABLATION_METRICS = ['k', 'n', 'collapse_prob', 'wilson_lo', 'wilson_hi', 'max_drawdown', 'spread_expansion', 'depth_depletion', 'recovery_gap_reported'] as const

/** Groups of ablation configs whose reported results are identical in every metric. */
export function identicalAblations(rows: AblationRow[]): { configs: AblationRow[]; metrics: number }[] {
  const by = new Map<string, AblationRow[]>()
  for (const r of rows) {
    const key = ABLATION_METRICS.map((m) => r[m]).join('|')
    by.set(key, [...(by.get(key) ?? []), r])
  }
  return [...by.values()].filter((g) => g.length > 1).map((configs) => ({ configs, metrics: ABLATION_METRICS.length }))
}

/** Configuration fields that differ inside a group of identical-result configs. */
const SETTING_FIELDS = ['n_mm', 'n_institutional', 'n_momentum'] as const
export type SettingField = (typeof SETTING_FIELDS)[number]

export function differingSettings(group: AblationRow[]): SettingField[] {
  return SETTING_FIELDS.filter((f) => new Set(group.map((r) => r[f])).size > 1)
}
