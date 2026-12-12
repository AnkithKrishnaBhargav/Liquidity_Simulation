import { readFileSync } from 'node:fs'
import { describe, expect, it } from 'vitest'
import { AblationRow, DatasetEnvelope, ReconciliationReport, SweepCell } from '../data/schemas'
import { differingSettings, documentedCells, identicalAblations, intervalsOverlap, upticks } from './sweep'

const load = (name: string) => JSON.parse(readFileSync(new URL(`../../public/data/${name}`, import.meta.url), 'utf8'))
const rowsOf = <T,>(name: string, schema: { parse: (x: unknown) => T }): T[] => DatasetEnvelope.parse(load(name)).rows.map((r) => schema.parse(r))

const cell = (n_mm: number, p: number, lo: number, hi: number) => ({ n_mm, collapse_prob: p, wilson_lo: lo, wilson_hi: hi }) as SweepCell

describe('upticks', () => {
  it('lists adjacent increases in N order with their overlap', () => {
    const ups = upticks([cell(4, 0.5, 0.3, 0.7), cell(1, 0.2, 0.05, 0.5), cell(2, 0.1, 0.0, 0.3), cell(8, 0.9, 0.8, 1)])
    expect(ups.map((u) => [u.from.n_mm, u.to.n_mm, u.overlap])).toEqual([
      [2, 4, true],
      [4, 8, false],
    ])
  })

  it('treats touching intervals as overlapping', () => {
    expect(intervalsOverlap({ wilson_lo: 0, wilson_hi: 0.5 }, { wilson_lo: 0.5, wilson_hi: 1 })).toBe(true)
  })

  it('finds the documented LIQUIDITY_FREEZE rise and both cells resolve to facts', () => {
    const cells = rowsOf('s4_systemic_collapse_cells.json', SweepCell).filter((c) => c.regime === 'LIQUIDITY_FREEZE' && c.intensity === 2.5)
    const report = ReconciliationReport.parse(load('reconciliation.json'))
    const docs = documentedCells(report.facts, 'S4', 'LIQUIDITY_FREEZE', 2.5)
    expect(docs.map((d) => d.n_mm).sort((a, b) => a - b)).toEqual([8, 12])
    const up = upticks(cells).find((u) => u.from.n_mm === 8 && u.to.n_mm === 12)
    expect(up).toBeDefined()
    expect(up!.overlap).toBe(true)
  })
})

describe('identicalAblations', () => {
  it('flags configurations whose results match on every metric', () => {
    const rows = rowsOf('s4_ablation.json', AblationRow)
    const groups = identicalAblations(rows)
    for (const g of groups) {
      expect(g.configs.length).toBeGreaterThan(1)
      expect(differingSettings(g.configs).length).toBeGreaterThan(0)
      const [a, ...rest] = g.configs
      for (const b of rest) {
        expect([b.k, b.n, b.max_drawdown, b.spread_expansion, b.depth_depletion]).toEqual([a.k, a.n, a.max_drawdown, a.spread_expansion, a.depth_depletion])
      }
    }
  })

  it('does not group rows that differ in any metric', () => {
    const rows = rowsOf('s4_ablation.json', AblationRow)
    const tweaked = rows.map((r, i) => ({ ...r, max_drawdown: (r.max_drawdown ?? 0) + i }))
    expect(identicalAblations(tweaked)).toEqual([])
  })
})
