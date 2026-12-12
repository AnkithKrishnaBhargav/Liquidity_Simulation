import { median, quantile } from 'd3-array'
import type { DepthSnapshotRow } from '../data/schemas'

export interface LevelSummary {
  level: number
  bid: number
  ask: number
  cumTotal: number
  cumQ1: number
  cumQ3: number
}

export interface StageSummary {
  stage: DepthSnapshotRow['stage']
  tick: number
  levels: LevelSummary[]
}

export interface DepthSummary {
  stages: StageSummary[]
  episodes: number
  maxLevel: number
  /** Largest per-level median on either side; a stable scale for animation. */
  maxSide: number
}

/** Per stage and level: medians across episodes (the distribution is skewed, so not means). */
export function summariseDepth(rows: DepthSnapshotRow[]): DepthSummary {
  const byStage = new Map<string, DepthSnapshotRow[]>()
  for (const r of rows) byStage.set(r.stage, [...(byStage.get(r.stage) ?? []), r])
  const stages: StageSummary[] = [...byStage.values()]
    .map((rs) => {
      const levels = [...new Set(rs.map((r) => r.level))].sort((a, b) => a - b)
      return {
        stage: rs[0].stage,
        tick: median(rs, (r) => r.tick) ?? rs[0].tick,
        levels: levels.map((level) => {
          const at = rs.filter((r) => r.level === level)
          const cum = at.map((r) => r.cum_total_depth)
          return {
            level,
            bid: median(at, (r) => r.bid_depth) ?? 0,
            ask: median(at, (r) => r.ask_depth) ?? 0,
            cumTotal: median(cum) ?? 0,
            cumQ1: quantile(cum, 0.25) ?? 0,
            cumQ3: quantile(cum, 0.75) ?? 0,
          }
        }),
      }
    })
    .sort((a, b) => a.tick - b.tick)
  return {
    stages,
    episodes: new Set(rows.map((r) => r.episode)).size,
    maxLevel: Math.max(...rows.map((r) => r.level)),
    maxSide: Math.max(1, ...stages.flatMap((s) => s.levels.flatMap((l) => [l.bid, l.ask]))),
  }
}

export interface InterpolatedFrame {
  tick: number
  /** Nearest recorded stage at or before this tick, and the next one. */
  from: StageSummary
  to: StageSummary
  /** 0 at `from`, 1 at `to`. */
  t: number
  levels: { level: number; bid: number; ask: number }[]
}

/** Linear interpolation between recorded stage snapshots; exact at the recorded ticks. */
export function frameAt(stages: StageSummary[], tick: number): InterpolatedFrame {
  const first = stages[0]
  const last = stages[stages.length - 1]
  const clamped = Math.max(first.tick, Math.min(last.tick, tick))
  let i = stages.findIndex((_, k) => k === stages.length - 1 || stages[k + 1].tick > clamped)
  if (i === stages.length - 1) i = Math.max(0, stages.length - 2)
  const from = stages[i]
  const to = stages[Math.min(stages.length - 1, i + 1)]
  const span = to.tick - from.tick
  const t = span > 0 ? (clamped - from.tick) / span : 0
  const lerp = (a: number, b: number) => a + (b - a) * t
  return {
    tick: clamped,
    from,
    to,
    t,
    levels: from.levels.map((l, k) => ({
      level: l.level,
      bid: lerp(l.bid, to.levels[k]?.bid ?? l.bid),
      ask: lerp(l.ask, to.levels[k]?.ask ?? l.ask),
    })),
  }
}

export function stageLabel(stage: string): string {
  return stage.replace(/_/g, ' ')
}
