import { useEffect, useMemo, useRef, useState } from 'react'
import { DepthLadder } from '../charts/DepthLadder'
import type { DatasetEntry, DepthSnapshotRow } from '../data/schemas'
import { frameAt, stageLabel, summariseDepth } from '../lib/depth'
import { fmtInt } from '../lib/format'
import { prefersReducedMotion } from '../lib/motion'

const LOOP_MS = 14000
const FRAME_MS = 50

/**
 * Looping replay of the recorded depth snapshots: per-level medians across episodes, linearly
 * interpolated between the recorded lifecycle stages. Paused by default for reduced-motion users.
 */
export function OrderBookHero({ rows, entry }: { rows: DepthSnapshotRow[]; entry: DatasetEntry }) {
  const summary = useMemo(() => summariseDepth(rows), [rows])
  const first = summary.stages[0].tick
  const last = summary.stages[summary.stages.length - 1].tick
  const [playing, setPlaying] = useState(() => !prefersReducedMotion())
  const [tick, setTick] = useState(first)
  const tickRef = useRef(first)

  useEffect(() => {
    if (!playing) return
    let raf = 0
    let lastPaint = 0
    let start: number | null = null
    const offset = ((tickRef.current - first) / (last - first || 1)) * LOOP_MS
    const step = (now: number) => {
      start ??= now - offset
      if (now - lastPaint >= FRAME_MS) {
        lastPaint = now
        const phase = ((now - start) % LOOP_MS) / LOOP_MS
        tickRef.current = first + phase * (last - first)
        setTick(tickRef.current)
      }
      raf = requestAnimationFrame(step)
    }
    raf = requestAnimationFrame(step)
    return () => cancelAnimationFrame(raf)
  }, [playing, first, last])

  const frame = frameAt(summary.stages, tick)
  const atStage = summary.stages.find((s) => Math.abs(s.tick - frame.tick) < 0.5)
  const seeds = entry.seed_range
  const stageText = atStage
    ? `${stageLabel(atStage.stage)} (recorded)`
    : `${stageLabel(frame.from.stage)} → ${stageLabel(frame.to.stage)} (interpolated)`

  return (
    <figure
      className="relative m-0 flex flex-col gap-3 rounded-panel border border-border bg-surface/60 p-4"
      aria-label={`Animated replay of median order-book depth at levels 1 to ${summary.maxLevel} across ${summary.stages.length} recorded lifecycle stages, ${summary.episodes} episodes.`}
    >
      <div className="flex items-center justify-between gap-2 text-2xs">
        <span className="uppercase tracking-wider text-faint">Order book replay</span>
        <span className="num text-muted" aria-live="off">
          t = {frame.tick.toFixed(0).padStart(3, ' ')} · {stageText}
        </span>
      </div>
      <div className="opacity-90 saturate-[.85]">
        <DepthLadder
          interactive={false}
          levels={frame.levels}
          max={summary.maxSide}
          format={(v) => fmtInt(Math.round(v))}
          label="Order book replay"
          rowHeight={30}
        />
      </div>
      <div className="relative h-1.5 rounded-full bg-raised" aria-hidden>
        {summary.stages.map((s) => (
          <span
            key={s.stage}
            title={stageLabel(s.stage)}
            className="absolute top-1/2 size-1.5 -translate-x-1/2 -translate-y-1/2 rounded-full bg-faint"
            style={{ left: `${((s.tick - first) / (last - first || 1)) * 100}%` }}
          />
        ))}
        <span
          className="absolute inset-y-0 left-0 rounded-full bg-bid/50"
          style={{ width: `${((frame.tick - first) / (last - first || 1)) * 100}%` }}
        />
      </div>
      <figcaption className="flex items-start justify-between gap-3 text-2xs text-faint">
        <span>
          Median per-level depth across {summary.episodes} episodes
          {seeds ? (
            <>
              {' '}
              (seeds <span className="num">{seeds.min}–{seeds.max}</span>)
            </>
          ) : null}

          . {entry.title}. Frames between the {summary.stages.length} recorded stages are linearly interpolated. Source{' '}
          <code className="num">{entry.source.path}</code>.
        </span>
        <button
          type="button"
          onClick={() => setPlaying((p) => !p)}
          aria-pressed={!playing}
          className="shrink-0 rounded border border-border px-2 py-0.5 text-muted hover:bg-raised hover:text-text"
        >
          {playing ? 'Pause' : 'Play'}
        </button>
      </figcaption>
    </figure>
  )
}
