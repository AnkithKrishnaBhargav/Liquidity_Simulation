import { extent } from 'd3-array'
import { scaleLinear } from 'd3-scale'
import { memo, useEffect, useMemo, useRef, useState, type KeyboardEvent, type PointerEvent, type ReactNode } from 'react'
import type { Token } from '../../tailwind.config'
import { indexAt } from '../lib/replay'
import type { ReplayClock } from '../lib/replayClock'
import { fillBand, hatch, MONO, polyline, prepareCanvas, SANS, strokePolyline, usePalette } from './canvas'
import { ChartFrame, TipRow } from './core'

export interface CanvasLine {
  id: string
  label: string
  color: Token
  values: ArrayLike<number | null>
  dash?: number[]
  format?: (v: number) => string
}

export interface CanvasSpan {
  x0: number
  x1: number
  label: string
  color: Token
  /** 'hatch' for states (crash), 'fill' for intervals (gap). */
  style: 'hatch' | 'fill'
}

export interface CanvasMarker {
  x: number
  label: string
  color: Token
}

export interface CanvasThreshold {
  y: number
  label: string
  color: Token
}

export interface CanvasSeriesProps {
  ticks: number[]
  lines: CanvasLine[]
  band?: { lo: ArrayLike<number | null>; hi: ArrayLike<number | null>; color: Token; label: string }
  label: string
  height?: number
  yFormat?: (v: number) => string
  yLabel?: string
  yDomain?: [number, number]
  xDomain?: [number, number]
  markers?: CanvasMarker[]
  spans?: CanvasSpan[]
  thresholds?: CanvasThreshold[]
  /** Playback cursor; without a clock the chart is static. */
  clock?: ReplayClock
  /** Snap the cursor to recorded ticks instead of gliding between them. */
  snap?: boolean
  compact?: boolean
}

const FULL = { top: 10, right: 12, bottom: 26, left: 56 }
const COMPACT = { top: 6, right: 8, bottom: 16, left: 44 }
const NONE: never[] = []
const fixed2 = (v: number) => v.toFixed(2)

/**
 * Canvas time series for long replays. The data layer is drawn once per layout/theme (decimated to
 * the pixel grid); playback only repaints a cursor layer, so frame cost does not grow with the data.
 * Pass stable (memoised) props: a changed array or formatter triggers a full redraw.
 */
export const CanvasSeries = memo(function CanvasSeries({
  ticks,
  lines,
  band,
  label,
  height = 220,
  yFormat = fixed2,
  yLabel,
  yDomain,
  xDomain,
  markers = NONE,
  spans = NONE,
  thresholds = NONE,
  clock,
  snap = false,
  compact = false,
}: CanvasSeriesProps) {
  const [hover, setHover] = useState<number | null>(null)
  const M = compact ? COMPACT : FULL

  const valueAt = (i: number) =>
    lines.map((l) => {
      const v = l.values[i]
      return `${l.label} ${v == null ? 'not recorded' : (l.format ?? yFormat)(v)}`
    })

  const describe = (i: number) => {
    const parts = valueAt(i)
    if (band) {
      const lo = band.lo[i]
      const hi = band.hi[i]
      if (lo != null && hi != null) parts.push(`${band.label} ${yFormat(lo)} to ${yFormat(hi)}`)
    }
    const inSpans = spans.filter((s) => ticks[i] >= s.x0 && ticks[i] <= s.x1).map((s) => s.label)
    return `Tick ${ticks[i]}: ${parts.join(', ')}${inSpans.length ? `; ${inSpans.join(', ')}` : ''}`
  }

  const onKeyDown = (e: KeyboardEvent) => {
    const cur = hover ?? (clock ? Math.max(0, indexAt(ticks, clock.get().t)) : -1)
    let next: number | null = null
    if (e.key === 'ArrowRight') next = Math.min(ticks.length - 1, cur + 1)
    else if (e.key === 'ArrowLeft') next = Math.max(0, cur - 1)
    else if (e.key === 'Home') next = 0
    else if (e.key === 'End') next = ticks.length - 1
    else if (e.key === 'Escape') return setHover(null)
    else if (e.key === 'Enter' && clock && hover != null) {
      clock.pause()
      clock.seek(ticks[hover])
      return
    } else return
    e.preventDefault()
    setHover(next)
  }

  const tooltip =
    hover != null
      ? {
          x: 0,
          y: 0,
          content: (
            <div className="flex flex-col gap-0.5">
              <p className="mb-0.5 font-medium">
                Tick <span className="num">{ticks[hover]}</span>
              </p>
              {lines.map((l) => {
                const v = l.values[hover]
                return <TipRow key={l.id} label={l.label} value={v == null ? 'not recorded' : (l.format ?? yFormat)(v)} />
              })}
              {band && band.lo[hover] != null && band.hi[hover] != null && (
                <TipRow label={band.label} value={`${yFormat(band.lo[hover] as number)} – ${yFormat(band.hi[hover] as number)}`} />
              )}
              {spans
                .filter((s) => ticks[hover] >= s.x0 && ticks[hover] <= s.x1)
                .map((s) => (
                  <p key={s.label} className="text-faint">
                    {s.label}
                  </p>
                ))}
              {clock && <p className="mt-0.5 text-faint">Click or Enter to move playback here</p>}
            </div>
          ),
        }
      : null

  return (
    <ChartFrame
      label={label}
      announce={hover != null ? describe(hover) : null}
      onKeyDown={onKeyDown}
      onLeave={() => setHover(null)}
      tooltip={null}
    >
      {(width) => (
        <Layers
          width={width}
          height={height}
          margin={M}
          ticks={ticks}
          lines={lines}
          band={band}
          yFormat={yFormat}
          yLabel={yLabel}
          yDomain={yDomain}
          xDomain={xDomain}
          markers={markers}
          spans={spans}
          thresholds={thresholds}
          clock={clock}
          snap={snap}
          compact={compact}
          hover={hover}
          setHover={setHover}
          tooltip={tooltip?.content ?? null}
        />
      )}
    </ChartFrame>
  )
})

interface LayersProps extends Omit<CanvasSeriesProps, 'label' | 'height'> {
  width: number
  height: number
  margin: typeof FULL
  hover: number | null
  setHover: (i: number | null) => void
  tooltip: ReactNode
}

function Layers({
  width,
  height,
  margin: M,
  ticks,
  lines,
  band,
  yFormat = fixed2,
  yLabel,
  yDomain,
  xDomain,
  markers = NONE,
  spans = NONE,
  thresholds = NONE,
  clock,
  snap,
  compact,
  hover,
  setHover,
  tooltip,
}: LayersProps) {
  const base = useRef<HTMLCanvasElement>(null)
  const overlay = useRef<HTMLCanvasElement>(null)
  const palette = usePalette()
  const innerW = Math.max(10, width - M.left - M.right)
  const innerH = Math.max(10, height - M.top - M.bottom)

  const scales = useMemo(() => {
    const xd = xDomain ?? ([ticks[0] ?? 0, ticks[ticks.length - 1] ?? 1] as [number, number])
    const x = scaleLinear().domain(xd).range([0, innerW])
    let yd = yDomain
    if (!yd) {
      const vals: number[] = []
      const take = (arr: ArrayLike<number | null>) => {
        for (let i = 0; i < arr.length; i++) {
          const v = arr[i]
          if (v != null && Number.isFinite(v)) vals.push(v)
        }
      }
      lines.forEach((l) => take(l.values))
      if (band) {
        take(band.lo)
        take(band.hi)
      }
      thresholds.forEach((t) => vals.push(t.y))
      const [a, b] = vals.length ? (extent(vals) as [number, number]) : [0, 1]
      const pad = (b - a || Math.abs(b) || 1) * 0.08
      yd = [a - pad, b + pad]
    }
    const y = scaleLinear().domain(yd).range([innerH, 0]).nice(compact ? 3 : 5)
    return { x, y }
  }, [ticks, lines, band, thresholds, yDomain, xDomain, innerW, innerH, compact])

  // Static layer: everything except the cursor. Redrawn on data, size or theme change only.
  useEffect(() => {
    const c = base.current
    if (!c) return
    const ctx = prepareCanvas(c, width, height)
    if (!ctx) return
    const { x, y } = scales
    const X = (v: number) => M.left + x(v)
    const Y = (v: number) => M.top + y(v)
    ctx.font = MONO
    ctx.textBaseline = 'middle'

    for (const t of y.ticks(compact ? 3 : 5)) {
      ctx.strokeStyle = palette.grid
      ctx.lineWidth = 1
      ctx.beginPath()
      ctx.moveTo(M.left, Math.round(Y(t)) + 0.5)
      ctx.lineTo(M.left + innerW, Math.round(Y(t)) + 0.5)
      ctx.stroke()
      ctx.fillStyle = palette.faint
      ctx.textAlign = 'right'
      ctx.fillText(yFormat(t), M.left - 6, Y(t))
    }
    ctx.textAlign = 'center'
    ctx.textBaseline = 'top'
    for (const t of x.ticks(compact ? 4 : 8)) ctx.fillText(String(t), X(t), M.top + innerH + 4)
    if (!compact) {
      ctx.font = SANS
      ctx.fillStyle = palette.muted
      ctx.fillText('Tick', M.left + innerW / 2, M.top + innerH + 15)
      if (yLabel) {
        ctx.save()
        ctx.translate(12, M.top + innerH / 2)
        ctx.rotate(-Math.PI / 2)
        ctx.fillText(yLabel, 0, 0)
        ctx.restore()
      }
    }

    ctx.save()
    ctx.beginPath()
    ctx.rect(M.left, M.top, innerW, innerH)
    ctx.clip()
    for (const s of spans) {
      const x0 = X(s.x0) - 0.5
      const w = Math.max(2, X(s.x1) - X(s.x0) + 1)
      if (s.style === 'fill') {
        ctx.fillStyle = palette[s.color]
        ctx.globalAlpha = 0.16
        ctx.fillRect(x0, M.top, w, innerH)
        ctx.globalAlpha = 1
      } else {
        hatch(ctx, x0, M.top, w, innerH, palette[s.color])
      }
    }
    for (const t of thresholds) {
      ctx.strokeStyle = palette[t.color]
      ctx.setLineDash([4, 3])
      ctx.lineWidth = 1
      ctx.beginPath()
      ctx.moveTo(M.left, Math.round(Y(t.y)) + 0.5)
      ctx.lineTo(M.left + innerW, Math.round(Y(t.y)) + 0.5)
      ctx.stroke()
      ctx.setLineDash([])
    }
    if (band) {
      ctx.fillStyle = palette[band.color]
      ctx.globalAlpha = 0.18
      fillBand(ctx, ticks, band.lo, band.hi, X, Y)
      ctx.globalAlpha = 1
    }
    for (const l of lines) {
      ctx.strokeStyle = palette[l.color]
      ctx.lineWidth = compact ? 1.25 : 1.6
      ctx.setLineDash(l.dash ?? [])
      strokePolyline(ctx, polyline(ticks, l.values, X, Y))
      ctx.setLineDash([])
    }
    for (const m of markers) {
      ctx.strokeStyle = palette[m.color]
      ctx.lineWidth = 1.25
      ctx.setLineDash([2, 2])
      ctx.beginPath()
      ctx.moveTo(Math.round(X(m.x)) + 0.5, M.top)
      ctx.lineTo(Math.round(X(m.x)) + 0.5, M.top + innerH)
      ctx.stroke()
      ctx.setLineDash([])
    }
    ctx.restore()

    ctx.font = SANS
    ctx.textBaseline = 'top'
    for (const t of thresholds) {
      ctx.fillStyle = palette[t.color]
      ctx.textAlign = 'right'
      ctx.fillText(t.label, M.left + innerW - 2, Y(t.y) + 2)
    }
    markers.forEach((m, i) => {
      ctx.fillStyle = palette[m.color]
      ctx.textAlign = X(m.x) > M.left + innerW - 60 ? 'right' : 'left'
      ctx.fillText(m.label, X(m.x) + (ctx.textAlign === 'right' ? -3 : 3), M.top + 1 + (i % 3) * 11)
    })
  }, [scales, palette, width, height, innerW, innerH, M, ticks, lines, band, spans, thresholds, markers, yFormat, yLabel, compact])

  // Cursor layer: redrawn per animation frame by the clock, and on hover.
  useEffect(() => {
    const c = overlay.current
    if (!c) return
    const draw = () => {
      const ctx = prepareCanvas(c, width, height)
      if (!ctx) return
      const { x, y } = scales
      const X = (v: number) => M.left + x(v)
      const Y = (v: number) => M.top + y(v)
      const dot = (i: number, ring: boolean) => {
        for (const l of lines) {
          const v = l.values[i]
          if (v == null) continue
          ctx.beginPath()
          ctx.arc(X(ticks[i]), Y(v), ring ? 4 : 3.25, 0, Math.PI * 2)
          ctx.fillStyle = ring ? palette.surface : palette[l.color]
          ctx.strokeStyle = palette[l.color]
          ctx.lineWidth = 1.5
          ctx.fill()
          ctx.stroke()
        }
      }
      if (clock) {
        const t = clock.get().t
        const i = indexAt(ticks, t)
        const cx = X(snap && i >= 0 ? ticks[i] : t)
        ctx.strokeStyle = palette.text
        ctx.globalAlpha = 0.7
        ctx.lineWidth = 1
        ctx.beginPath()
        ctx.moveTo(Math.round(cx) + 0.5, M.top)
        ctx.lineTo(Math.round(cx) + 0.5, M.top + innerH)
        ctx.stroke()
        ctx.globalAlpha = 1
        if (i >= 0) dot(i, false)
      }
      if (hover != null) {
        ctx.strokeStyle = palette.faint
        ctx.setLineDash([2, 3])
        ctx.beginPath()
        ctx.moveTo(Math.round(X(ticks[hover])) + 0.5, M.top)
        ctx.lineTo(Math.round(X(ticks[hover])) + 0.5, M.top + innerH)
        ctx.stroke()
        ctx.setLineDash([])
        dot(hover, true)
      }
    }
    draw()
    return clock?.subscribe(draw)
  }, [clock, scales, palette, width, height, innerH, M, ticks, lines, hover, snap])

  const nearest = (e: PointerEvent<HTMLCanvasElement>) => {
    const box = e.currentTarget.getBoundingClientRect()
    const t = scales.x.invert(e.clientX - box.left - M.left)
    const i = indexAt(ticks, t)
    if (i < 0) return 0
    return i < ticks.length - 1 && t - ticks[i] > ticks[i + 1] - t ? i + 1 : i
  }

  const hx = hover != null ? M.left + scales.x(ticks[hover]) : 0
  return (
    <div className="relative" style={{ height }}>
      <canvas ref={base} aria-hidden className="absolute inset-0" />
      <canvas
        ref={overlay}
        aria-hidden
        className={`absolute inset-0 ${clock ? 'cursor-col-resize' : 'cursor-crosshair'}`}
        onPointerMove={(e) => {
          const i = nearest(e)
          setHover(i)
          if (clock && e.buttons === 1) clock.seek(ticks[i])
        }}
        onPointerDown={(e) => {
          if (!clock) return
          clock.pause()
          clock.seek(ticks[nearest(e)])
        }}
      />
      {tooltip && hover != null && (
        <div
          aria-hidden
          className="pointer-events-none absolute z-20 max-w-64 rounded border border-border bg-raised/95 px-2.5 py-1.5 text-2xs text-text shadow-lg shadow-black/30"
          style={{ top: M.top, ...(hx > width / 2 ? { right: width - hx + 12 } : { left: hx + 12 }) }}
        >
          {tooltip}
        </div>
      )}
    </div>
  )
}
