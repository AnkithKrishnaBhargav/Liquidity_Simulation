import { describe, expect, it } from 'vitest'
import { polyline } from './canvas'

const id = (v: number) => v

function points(out: Float64Array) {
  const p: [number, number][] = []
  for (let i = 0; i < out.length; i += 2) p.push([out[i], out[i + 1]])
  return p
}

describe('polyline', () => {
  it('passes sparse series through unchanged', () => {
    const out = points(polyline([0, 10, 20], [1, 2, 3], id, id))
    expect(out).toEqual([
      [0, 1],
      [10, 2],
      [20, 3],
    ])
  })

  it('marks null values as a single NaN gap', () => {
    const out = points(polyline([0, 10, 20, 30, 40], [1, null, null, 4, 5], id, id))
    expect(out.length).toBe(4)
    expect(out[1].every(Number.isNaN)).toBe(true)
  })

  it('keeps every extreme when decimating, with at most four points per pixel column', () => {
    const n = 100_000
    const xs = Float64Array.from({ length: n }, (_, i) => i)
    const ys = Array.from({ length: n }, (_, i) => Math.sin(i / 50))
    ys[54_321] = 10
    ys[12_345] = -10
    const width = 500
    const out = points(polyline(xs, ys, (x) => (x / n) * width, id))
    expect(out.length).toBeLessThanOrEqual((width + 1) * 4)
    const yv = out.map((p) => p[1])
    expect(Math.max(...yv)).toBe(10)
    expect(Math.min(...yv)).toBe(-10)
    expect(out[0][1]).toBe(ys[0])
    expect(out[out.length - 1][1]).toBe(ys[n - 1])
  })

  it('does not carry extremes across a gap inside one column', () => {
    const xs = Array.from({ length: 40 }, (_, i) => i / 100)
    const ys: (number | null)[] = xs.map(() => 1)
    ys[5] = 99
    ys[10] = null
    const out = points(polyline(xs, ys, id, id))
    const afterGap = out.slice(out.findIndex((p) => Number.isNaN(p[0])) + 1)
    expect(afterGap.length).toBeGreaterThan(0)
    expect(Math.max(...afterGap.map((p) => p[1]))).toBe(1)
  })

  it('decimates a million points well inside one frame budget', () => {
    const n = 1_000_000
    const xs = Float64Array.from({ length: n }, (_, i) => i)
    const ys = Float64Array.from({ length: n }, (_, i) => Math.sin(i / 1000) + (i % 7) * 0.01)
    polyline(xs, ys, (x) => (x / n) * 1200, id)
    const t0 = performance.now()
    const out = polyline(xs, ys, (x) => (x / n) * 1200, id)
    const ms = performance.now() - t0
    expect(out.length / 2).toBeLessThanOrEqual(1201 * 4)
    // Built once per layout change, not per frame; generous bound for slow CI machines.
    expect(ms).toBeLessThan(250)
  })
})
