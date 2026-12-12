import { describe, expect, it } from 'vitest'
import type { DepthSnapshotRow, TickTelemetry } from '../data/schemas'
import { toSearch, parseShared } from './query'
import { depthEvents, depthFrames, frameAtTick, imbalance, indexAt, spans, telemetryEvents, telemetrySeries } from './replay'
import { ReplayClock } from './replayClock'

const tick = (t: number, over: Partial<TickTelemetry> = {}): TickTelemetry => ({
  regime: 'SELL_SHOCK',
  tick: t,
  mid: 100,
  bid: 99.9,
  ask: 100.1,
  spread: 0.2,
  book_empty: false,
  bid_depth_l1: null,
  bid_depth_l2: null,
  bid_depth_l3: null,
  bid_depth_l4: null,
  bid_depth_l5: null,
  ask_depth_l1: null,
  ask_depth_l2: null,
  ask_depth_l3: null,
  ask_depth_l4: null,
  ask_depth_l5: null,
  liquidity_index: 0.8,
  crash_flag: false,
  volume: 10,
  total_trades: 0,
  inventory: null,
  pnl: null,
  action: null,
  ...over,
})

describe('telemetrySeries and events', () => {
  const rows = [
    tick(3, { total_trades: 9, crash_flag: true }),
    tick(1, { total_trades: 4 }),
    tick(2, { total_trades: 4, book_empty: true }),
    tick(4, { total_trades: 12 }),
  ]
  const s = telemetrySeries(rows, 'SELL_SHOCK')!

  it('sorts ticks and derives per-tick trades from the cumulative count', () => {
    expect(s.ticks).toEqual([1, 2, 3, 4])
    expect(s.trades).toEqual([4, 0, 5, 3])
  })

  it('nulls the spread where the book was empty', () => {
    expect(s.spread).toEqual([0.2, null, 0.2, 0.2])
  })

  it('emits shock, trade, crash and empty-book edges in tick order', () => {
    const e = telemetryEvents(s, { tick: 2, intensity: 2 })
    expect(e.map((x) => `${x.tick}:${x.kind}`)).toEqual(['1:trade', '2:shock', '2:book', '3:crash', '3:trade', '4:crash', '4:trade'])
    expect(new Set(e.map((x) => x.id)).size).toBe(e.length)
  })

  it('emits no shock event for an unshocked baseline', () => {
    expect(telemetryEvents(s, { tick: 2, intensity: 0 }).some((x) => x.kind === 'shock')).toBe(false)
  })

  it('finds spans and indexes by tick', () => {
    expect(spans([1, 2, 3, 4, 5], [false, true, true, false, true])).toEqual([
      [2, 3],
      [5, 5],
    ])
    expect(indexAt([1, 2, 5], 4)).toBe(1)
    expect(indexAt([1, 2, 5], 0)).toBe(-1)
  })
})

describe('depth frames', () => {
  const snap = (tick: number, level: number, bid: number, ask: number): DepthSnapshotRow =>
    ({ seed: 7, tick, level, bid_depth: bid, ask_depth: ask, cum_bid_depth: bid * level, cum_ask_depth: ask * level, stage: tick < 10 ? 'pre_shock' : 'shock' }) as DepthSnapshotRow
  const frames = depthFrames([snap(12, 1, 50, 80), snap(5, 2, 100, 100), snap(5, 1, 100, 100), snap(12, 2, 40, 100)], 7)

  it('holds the latest snapshot without interpolating', () => {
    expect(frameAtTick(frames, 4)).toBeNull()
    expect(frameAtTick(frames, 11)).toBe(frames[0])
    expect(frameAtTick(frames, 12)).toBe(frames[1])
  })

  it('computes imbalance from the deepest cumulative level', () => {
    expect(imbalance(frames[1])).toBeCloseTo((80 - 200) / 280)
  })

  it('reports per-level depth decreases as net withdrawals', () => {
    const w = depthEvents(frames, null).filter((e) => e.kind === 'withdrawal')
    expect(w.map((e) => e.text)).toEqual(['L1 bid −50 (100 → 50) since t=5', 'L1 ask −20 (100 → 80) since t=5', 'L2 bid −60 (100 → 40) since t=5'])
  })
})

describe('ReplayClock', () => {
  it('clamps seeks and floors steps', () => {
    const c = new ReplayClock(1, 100, 4)
    c.seek(500)
    expect(c.get().t).toBe(100)
    c.seek(10.7)
    c.step(1)
    expect(c.get().t).toBe(11)
    c.step(-50)
    expect(c.get().t).toBe(1)
  })

  it('notifies subscribers on change', () => {
    const c = new ReplayClock(0, 10, 4)
    let calls = 0
    const off = c.subscribe(() => calls++)
    c.seek(3)
    c.setSpeed(8)
    off()
    c.seek(4)
    expect(calls).toBe(2)
    expect(c.get().speed).toBe(8)
  })
})

describe('shared query params', () => {
  it('round-trips through the URL', () => {
    const qs = toSearch({ regime: 'LIQUIDITY_FREEZE', nmm: 8, intensity: 2.5, seed: null })
    expect(qs).toBe('?regime=LIQUIDITY_FREEZE&nmm=8&intensity=2.5')
    expect(parseShared(new URLSearchParams(qs))).toEqual({ regime: 'LIQUIDITY_FREEZE', nmm: 8, intensity: 2.5, seed: null })
  })

  it('drops invalid values', () => {
    expect(parseShared(new URLSearchParams('?regime=NOPE&nmm=abc&seed='))).toEqual({ regime: null, nmm: null, intensity: null, seed: null })
  })
})
