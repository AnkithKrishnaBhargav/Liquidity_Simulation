import type { DepthSnapshotRow, Regime, TickTelemetry } from '../data/schemas'
import { fmtInt, fmtNum } from './format'
import { stageLabel } from './depth'

/** Column-oriented view of one recorded episode, for canvas drawing and O(1) lookups by index. */
export interface TelemetrySeries {
  regime: Regime
  ticks: number[]
  mid: number[]
  bid: (number | null)[]
  ask: (number | null)[]
  /** null where the book was empty (spread sentinel). */
  spread: (number | null)[]
  liquidity: number[]
  volume: (number | null)[]
  /** Trades executed in each tick: differences of the cumulative total_trades column. */
  trades: (number | null)[]
  crash: boolean[]
  bookEmpty: boolean[]
}

export function telemetrySeries(rows: TickTelemetry[], regime: Regime): TelemetrySeries | null {
  const r = rows.filter((x) => x.regime === regime).sort((a, b) => a.tick - b.tick)
  if (!r.length) return null
  return {
    regime,
    ticks: r.map((x) => x.tick),
    mid: r.map((x) => x.mid),
    bid: r.map((x) => x.bid),
    ask: r.map((x) => x.ask),
    spread: r.map((x) => (x.book_empty ? null : x.spread)),
    liquidity: r.map((x) => x.liquidity_index),
    volume: r.map((x) => x.volume),
    trades: r.map((x, i) => {
      if (x.total_trades == null) return null
      if (i === 0) return x.total_trades
      const prev = r[i - 1].total_trades
      return prev == null ? null : x.total_trades - prev
    }),
    crash: r.map((x) => x.crash_flag),
    bookEmpty: r.map((x) => x.book_empty),
  }
}

/** Index of the last recorded tick at or before t, or -1. Ticks are sorted ascending. */
export function indexAt(ticks: number[], t: number): number {
  let lo = 0
  let hi = ticks.length - 1
  let best = -1
  while (lo <= hi) {
    const m = (lo + hi) >> 1
    if (ticks[m] <= t) {
      best = m
      lo = m + 1
    } else hi = m - 1
  }
  return best
}

/** Contiguous [start, end] tick ranges where flag is true. */
export function spans(ticks: number[], flag: boolean[]): [number, number][] {
  const out: [number, number][] = []
  let start: number | null = null
  ticks.forEach((t, i) => {
    if (flag[i] && start == null) start = t
    if (!flag[i] && start != null) {
      out.push([start, ticks[i - 1]])
      start = null
    }
  })
  if (start != null) out.push([start, ticks[ticks.length - 1]])
  return out
}

// ----------------------------------------------------------------------------- depth

export interface DepthFrame {
  tick: number
  stage: DepthSnapshotRow['stage']
  levels: { level: number; bid: number; ask: number }[]
  cumBid: number
  cumAsk: number
}

/** Recorded snapshots of one episode, sorted by tick. */
export function depthFrames(rows: DepthSnapshotRow[], seed: number): DepthFrame[] {
  const bySeed = rows.filter((r) => r.seed === seed)
  const ticks = [...new Set(bySeed.map((r) => r.tick))].sort((a, b) => a - b)
  return ticks.map((tick) => {
    const at = bySeed.filter((r) => r.tick === tick).sort((a, b) => a.level - b.level)
    const deepest = at[at.length - 1]
    return {
      tick,
      stage: at[0].stage,
      levels: at.map((r) => ({ level: r.level, bid: r.bid_depth, ask: r.ask_depth })),
      cumBid: deepest.cum_bid_depth,
      cumAsk: deepest.cum_ask_depth,
    }
  })
}

/** Most recent snapshot at or before t (snapshots are held, never interpolated, in the simulator). */
export function frameAtTick(frames: DepthFrame[], t: number): DepthFrame | null {
  const i = indexAt(
    frames.map((f) => f.tick),
    t,
  )
  return i < 0 ? null : frames[i]
}

/** (bid − ask) / (bid + ask) over the cumulative depth of all recorded levels; null on an empty book. */
export function imbalance(f: DepthFrame): number | null {
  const total = f.cumBid + f.cumAsk
  return total > 0 ? (f.cumBid - f.cumAsk) / total : null
}

// ----------------------------------------------------------------------------- events

export type EventKind = 'shock' | 'trade' | 'crash' | 'book' | 'withdrawal' | 'stage'

export interface ReplayEvent {
  id: string
  tick: number
  kind: EventKind
  text: string
}

export function telemetryEvents(s: TelemetrySeries, shock: { tick: number; intensity: number } | null): ReplayEvent[] {
  const out: ReplayEvent[] = []
  if (shock && shock.intensity > 0) {
    out.push({ id: 'shock', tick: shock.tick, kind: 'shock', text: `Shock injected (intensity ${fmtNum(shock.intensity, 1)})` })
  }
  s.ticks.forEach((t, i) => {
    const n = s.trades[i]
    if (n != null && n > 0) {
      const v = s.volume[i]
      out.push({ id: `trade-${t}`, tick: t, kind: 'trade', text: `${fmtInt(n)} trades${v != null ? ` · ${fmtInt(v)} shares` : ''}` })
    }
    const prevCrash = i > 0 && s.crash[i - 1]
    if (s.crash[i] && !prevCrash) out.push({ id: `crash-${t}`, tick: t, kind: 'crash', text: 'Crash flag raised' })
    if (!s.crash[i] && prevCrash) out.push({ id: `crash-end-${t}`, tick: t, kind: 'crash', text: 'Crash flag cleared' })
    const prevEmpty = i > 0 && s.bookEmpty[i - 1]
    if (s.bookEmpty[i] && !prevEmpty) out.push({ id: `book-${t}`, tick: t, kind: 'book', text: 'Book emptied on one side (spread sentinel)' })
  })
  return sortEvents(out)
}

/** Depth decreases between consecutive snapshots: net quote withdrawal, since individual cancels are not recorded. */
export function depthEvents(frames: DepthFrame[], shock: { tick: number; intensity: number } | null): ReplayEvent[] {
  const out: ReplayEvent[] = []
  if (shock && shock.intensity > 0) {
    out.push({ id: 'shock', tick: shock.tick, kind: 'shock', text: `Shock injected (intensity ${fmtNum(shock.intensity, 1)})` })
  }
  frames.forEach((f, i) => {
    out.push({ id: `stage-${f.tick}`, tick: f.tick, kind: 'stage', text: `Snapshot recorded: ${stageLabel(f.stage)}` })
    const prev = frames[i - 1]
    if (!prev) return
    for (const l of f.levels) {
      const p = prev.levels.find((x) => x.level === l.level)
      if (!p) continue
      for (const side of ['bid', 'ask'] as const) {
        const d = l[side] - p[side]
        if (d < 0) {
          out.push({
            id: `w-${f.tick}-${l.level}-${side}`,
            tick: f.tick,
            kind: 'withdrawal',
            text: `L${l.level} ${side} −${fmtInt(-d)} (${fmtInt(p[side])} → ${fmtInt(l[side])}) since t=${prev.tick}`,
          })
        }
      }
    }
  })
  return sortEvents(out)
}

const KIND_ORDER: Record<EventKind, number> = { shock: 0, stage: 1, crash: 2, book: 3, withdrawal: 4, trade: 5 }

function sortEvents(e: ReplayEvent[]): ReplayEvent[] {
  return e.sort((a, b) => a.tick - b.tick || KIND_ORDER[a.kind] - KIND_ORDER[b.kind])
}
