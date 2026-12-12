import { readFileSync } from 'node:fs'
import { describe, expect, it } from 'vitest'
import { inferK, wilsonInterval, Z_95 } from './stats'

const fixture = JSON.parse(
  readFileSync(new URL('../../../api/tests/fixtures/wilson_cases.json', import.meta.url), 'utf8'),
) as {
  z: number
  tolerance: number
  cases: { k: number; n: number; lo: number; hi: number; published: [number, number] | null }[]
  not_k_over_n: { p: number; n: number }[]
}

describe('wilsonInterval (shared fixture with api/stats.py)', () => {
  it('uses the same z', () => {
    expect(Z_95).toBe(fixture.z)
  })

  for (const c of fixture.cases) {
    it(`${c.k}/${c.n}`, () => {
      const [lo, hi] = wilsonInterval(c.k, c.n)
      expect(Math.abs(lo - c.lo)).toBeLessThanOrEqual(fixture.tolerance)
      expect(Math.abs(hi - c.hi)).toBeLessThanOrEqual(fixture.tolerance)
      if (c.published) {
        expect(lo.toFixed(3)).toBe(c.published[0].toFixed(3))
        expect(hi.toFixed(3)).toBe(c.published[1].toFixed(3))
      }
    })
  }

  it('rejects k outside [0, n]', () => {
    expect(() => wilsonInterval(6, 5)).toThrow(RangeError)
    expect(() => wilsonInterval(0, 0)).toThrow(RangeError)
  })
})

describe('inferK', () => {
  it('recovers k from k/n', () => {
    for (const c of fixture.cases) expect(inferK(c.k / c.n, c.n)).toBe(c.k)
  })
  for (const { p, n } of fixture.not_k_over_n) {
    it(`rejects p=${p} for n=${n}`, () => {
      expect(() => inferK(p, n)).toThrow(RangeError)
    })
  }
})
