import { useEffect, useRef } from 'react'
import { fmtInt } from '../lib/format'
import type { ReplayClock } from '../lib/replayClock'
import { MONO, prepareCanvas, SANS, usePalette } from './canvas'
import { useWidth } from './hooks'

export interface LadderFrame {
  levels: { level: number; bid: number; ask: number }[]
}

export interface CanvasLadderProps {
  /** Snapshot shown at tick t, or null when nothing has been recorded yet. */
  frameAt: (t: number) => LadderFrame | null
  levels: number
  /** Fixed axis maximum so bar lengths are comparable across frames. */
  max: number
  clock: ReplayClock
  /** Skip the bar-length tween (prefers-reduced-motion). */
  instant: boolean
  rowHeight?: number
}

const TWEEN_MS = 140

/**
 * Bid/ask depth ladder drawn on canvas and driven directly by the replay clock (no React render per
 * frame). Values printed beside the bars are the recorded snapshot; only bar lengths are tweened.
 */
export function CanvasLadder({ frameAt, levels, max, clock, instant, rowHeight = 28 }: CanvasLadderProps) {
  const [wrap, width] = useWidth<HTMLDivElement>()
  const canvas = useRef<HTMLCanvasElement>(null)
  const palette = usePalette()
  const head = 20
  const height = head + levels * rowHeight

  useEffect(() => {
    const c = canvas.current
    if (!c || width <= 0) return
    let shown: number[] = []
    let from: number[] = []
    let target: LadderFrame | null = null
    let start = 0
    let raf = 0

    const paint = (now: number) => {
      const ctx = prepareCanvas(c, width, height)
      if (!ctx) return
      const mid = width / 2
      const gutter = 18
      const half = Math.max(10, mid - gutter - 4)
      const k = instant ? 1 : Math.min(1, (now - start) / TWEEN_MS)
      const ease = 1 - (1 - k) ** 3
      ctx.font = SANS
      ctx.textBaseline = 'middle'
      ctx.fillStyle = palette.bid
      ctx.textAlign = 'right'
      ctx.fillText('◀ BID', mid - gutter - 4, 9)
      ctx.fillStyle = palette.ask
      ctx.textAlign = 'left'
      ctx.fillText('ASK ▶', mid + gutter + 4, 9)
      for (let i = 0; i < levels; i++) {
        const y = head + i * rowHeight
        const cy = y + rowHeight / 2
        ctx.font = MONO
        ctx.fillStyle = palette.muted
        ctx.textAlign = 'center'
        ctx.fillText(`L${i + 1}`, mid, cy)
        const lvl = target?.levels[i]
        if (!lvl) {
          ctx.fillStyle = palette.faint
          ctx.fillText('—', mid - gutter - 14, cy)
          ctx.fillText('—', mid + gutter + 14, cy)
          continue
        }
        const goal = [lvl.bid, lvl.ask]
        const cur = goal.map((g, s) => (from[i * 2 + s] ?? 0) + (g - (from[i * 2 + s] ?? 0)) * ease)
        shown[i * 2] = cur[0]
        shown[i * 2 + 1] = cur[1]
        const bw = (Math.min(max, cur[0]) / max) * half
        const aw = (Math.min(max, cur[1]) / max) * half
        const bh = rowHeight - 8
        ctx.globalAlpha = 0.85
        ctx.fillStyle = palette.bid
        ctx.fillRect(mid - gutter - 4 - bw, y + 4, bw, bh)
        ctx.fillStyle = palette.ask
        ctx.fillRect(mid + gutter + 4, y + 4, aw, bh)
        ctx.globalAlpha = 1
        ctx.font = MONO
        const label = (v: number, w: number, side: 'bid' | 'ask') => {
          const inside = w > half - 46
          const outward = side === 'bid' ? -1 : 1
          const edge = mid + outward * (gutter + 4 + w)
          const dir = inside ? -outward : outward
          ctx.fillStyle = inside ? palette.surface : palette.text
          ctx.textAlign = dir < 0 ? 'right' : 'left'
          ctx.fillText(fmtInt(v), edge + dir * 4, cy)
        }
        label(lvl.bid, bw, 'bid')
        label(lvl.ask, aw, 'ask')
      }
      if (k < 1) raf = requestAnimationFrame(paint)
    }

    const sync = () => {
      const next = frameAt(clock.get().t)
      if (next === target) return
      from = shown.slice()
      target = next
      start = performance.now()
      cancelAnimationFrame(raf)
      raf = requestAnimationFrame(paint)
    }
    sync()
    const off = clock.subscribe(sync)
    return () => {
      off()
      cancelAnimationFrame(raf)
    }
  }, [frameAt, levels, max, clock, instant, width, height, rowHeight, palette, head])

  return (
    <div ref={wrap} className="relative w-full" style={{ height }}>
      <canvas ref={canvas} aria-hidden className="absolute inset-0" />
    </div>
  )
}
