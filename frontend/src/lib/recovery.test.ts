import { readFileSync } from 'node:fs'
import { describe, expect, it } from 'vitest'
import { DatasetEnvelope, Manifest, SweepCell, TickTelemetry } from '../data/schemas'
import { computeRecovery, SUSTAIN_TICKS, type RecoveryInput } from './recovery'
import { telemetrySeries } from './replay'

const load = (name: string) => JSON.parse(readFileSync(new URL(`../../public/data/${name}`, import.meta.url), 'utf8'))
const rowsOf = <T,>(name: string, schema: { parse: (x: unknown) => T }): T[] => DatasetEnvelope.parse(load(name)).rows.map((r) => schema.parse(r))

describe('recovery invariant: T_liq >= T_price wherever both are defined', () => {
  it('holds for every S3 cell that exports both mean recovery times', () => {
    const cells = rowsOf('s3_systematic_crisis_cells.json', SweepCell)
    const both = cells.filter((c) => c.price_recovery_ticks != null && c.liquidity_recovery_ticks != null)
    expect(both.length).toBeGreaterThan(0)
    for (const c of both) expect(c.liquidity_recovery_ticks, `${c.regime} N=${c.n_mm} i=${c.intensity}`).toBeGreaterThanOrEqual(c.price_recovery_ticks as number)
  })

  it('holds for the mean divergence gap of every S3 and S4 cell', () => {
    const cells = [...rowsOf('s3_systematic_crisis_cells.json', SweepCell), ...rowsOf('s4_systemic_collapse_cells.json', SweepCell)]
    const gaps = cells.filter((c) => c.recovery_gap_ticks != null)
    expect(gaps.length).toBeGreaterThan(0)
    for (const c of gaps) expect(c.recovery_gap_ticks, `${c.study} ${c.regime} N=${c.n_mm} i=${c.intensity}`).toBeGreaterThanOrEqual(0)
  })

  it('holds for every recorded telemetry episode under both rules', () => {
    const rows = rowsOf('telemetry_s1_seed3000.json', TickTelemetry)
    const shockTick = Manifest.parse(load('manifest.json')).studies.find((s) => s.id === 'S1')?.shock_tick
    expect(shockTick).toBeTypeOf('number')
    const regimes = [...new Set(rows.map((r) => r.regime))]
    let checked = 0
    for (const regime of regimes) {
      const s = telemetrySeries(rows, regime)!
      for (const rule of ['code', 'specified'] as const) {
        const r = computeRecovery({ ticks: s.ticks, price: s.mid, spread: s.spread, liquidity: s.liquidity, depth: null, shockTick: shockTick! }, rule)
        expect(r).not.toBeNull()
        if (r!.tPrice != null && r!.tLiq != null) {
          checked++
          expect(r!.tLiq, `${regime} ${rule}`).toBeGreaterThanOrEqual(r!.tPrice)
        }
      }
    }
    expect(checked).toBeGreaterThan(0)
  })
})

describe('computeRecovery', () => {
  const base = (over: Partial<RecoveryInput>): RecoveryInput => {
    const ticks = Array.from({ length: 20 }, (_, i) => i)
    return {
      ticks,
      price: ticks.map(() => 100),
      spread: ticks.map(() => 0.2),
      liquidity: ticks.map(() => 1),
      depth: ticks.map(() => 1000),
      shockTick: 5,
      ...over,
    }
  }

  it('takes the reference from the last tick before the shock', () => {
    const r = computeRecovery(base({ price: [90, 91, 92, 93, 100, ...Array(15).fill(100)] }), 'code')!
    expect(r.refTick).toBe(4)
    expect(r.p0).toBe(100)
  })

  it('finds the first post-shock tick at 98% of P0', () => {
    const price = [100, 100, 100, 100, 100, 80, 90, 97.9, 98.5, 99, ...Array(10).fill(100)]
    expect(computeRecovery(base({ price }), 'code')!.tPrice).toBe(8)
  })

  it('specified rule needs the spread condition held for the full window', () => {
    const spread = base({}).spread.slice()
    // widened from the shock, back under 1.5*S0 at t=8, broken at t=10, held from t=11 onwards
    for (let t = 5; t < 8; t++) spread[t] = 1
    spread[10] = 1
    const r = computeRecovery(base({ spread }), 'specified')!
    expect(r.tSpread).toBe(11)
    expect(SUSTAIN_TICKS).toBe(5)
  })

  it('specified rule reports liquidity as not evaluable without depth', () => {
    const r = computeRecovery(base({ depth: null }), 'specified')!
    expect(r.tLiq).toBeNull()
    expect(r.liqUnavailable).toMatch(/depth/)
    expect(r.gap).toBeNull()
  })

  it('specified rule uses depth >= 80% of baseline when depth exists', () => {
    const depth = base({}).depth!.slice()
    for (let t = 5; t < 9; t++) depth[t] = 500
    const r = computeRecovery(base({ depth }), 'specified')!
    expect(r.tLiq).toBe(9)
  })

  it('code rule accepts the absolute fallbacks and has no hold period', () => {
    const liquidity = base({}).liquidity.map((_, t) => (t >= 5 && t < 7 ? 0.1 : t === 7 ? 0.55 : 1))
    const r = computeRecovery(base({ liquidity }), 'code')!
    expect(r.tLiq).toBe(7)
  })

  it('returns null without a pre-shock tick', () => {
    expect(computeRecovery(base({ shockTick: 0 }), 'code')).toBeNull()
  })
})
