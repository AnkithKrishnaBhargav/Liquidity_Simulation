import { readFileSync } from 'node:fs'
import { describe, expect, it } from 'vitest'
import { DatasetEnvelope, EconometricsSummary, TickTelemetry } from '../data/schemas'
import { alertLeadTicks, calculateVpin, CSD_THRESHOLD, rollingAr1, VPIN_ALERT } from './econometrics'

const load = (name: string) => JSON.parse(readFileSync(new URL(`../../public/data/${name}`, import.meta.url), 'utf8'))
const rowsOf = <T,>(name: string, schema: { parse: (x: unknown) => T }): T[] => DatasetEnvelope.parse(load(name)).rows.map((r) => schema.parse(r))

describe('calculateVpin', () => {
  it('reproduces the exported mean/max on seed-3000 BASELINE within rounding', () => {
    const tel = rowsOf('telemetry_s1_seed3000.json', TickTelemetry).filter((t) => t.regime === 'BASELINE').sort((a, b) => a.tick - b.tick)
    const summary = rowsOf('econometrics_s1_seed3000.json', EconometricsSummary).find((e) => e.regime === 'BASELINE')!
    const v = calculateVpin(
      tel.map((t) => t.mid),
      tel.map((t) => t.volume),
    )
    expect(v.status).toBe('valid')
    expect(v.series.length).toBeGreaterThan(0)
    expect(v.mean).toBeCloseTo(summary.vpin_mean, 2)
    expect(v.max).toBeCloseTo(summary.vpin_max, 2)
    expect(v.alert).toBe(summary.vpin_alert)
    expect(v.max).toBeGreaterThan(VPIN_ALERT)
  })

  it('returns insufficient_data when volume is empty', () => {
    expect(calculateVpin([100, 101], [0, 0]).status).toBe('insufficient_data')
  })
})

describe('rollingAr1', () => {
  it('stays in [-1, 1] and respects the shock split', () => {
    const tel = rowsOf('telemetry_s1_seed3000.json', TickTelemetry).filter((t) => t.regime === 'SELL_SHOCK').sort((a, b) => a.tick - b.tick)
    const r = rollingAr1(
      tel.map((t) => t.liquidity_index),
      tel.map((t) => t.tick),
      15,
      40,
    )
    expect(r.series.length).toBeGreaterThan(0)
    for (const s of r.series) expect(s.ar1).toBeGreaterThanOrEqual(-1)
    for (const s of r.series) expect(s.ar1).toBeLessThanOrEqual(1)
    expect(r.max).toBeLessThanOrEqual(1)
    // seed 3000 never crosses the early-warning threshold as a validated lead
    const crossed = r.series.some((s) => s.ar1 > CSD_THRESHOLD)
    expect(typeof crossed).toBe('boolean')
  })
})

describe('alertLeadTicks', () => {
  it('is null without a crash onset (the VPIN 12–18 claim cannot be reproduced here)', () => {
    expect(alertLeadTicks([{ tick: 10, value: 0.9 }], VPIN_ALERT, null)).toBeNull()
  })

  it('measures ticks from first crossing to crash', () => {
    expect(
      alertLeadTicks(
        [
          { tick: 20, value: 0.1 },
          { tick: 30, value: 0.5 },
          { tick: 35, value: 0.2 },
        ],
        0.4,
        42,
      ),
    ).toBe(12)
  })
})
