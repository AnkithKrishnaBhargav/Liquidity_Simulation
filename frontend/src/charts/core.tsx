import type { KeyboardEvent, ReactNode } from 'react'
import type { Token } from '../../tailwind.config'
import { tok, useWidth, type Shape } from './hooks'

export interface TooltipState {
  x: number
  y: number
  content: ReactNode
}

interface ChartFrameProps {
  /** Summary read when the chart receives focus. */
  label: string
  /** Text describing the active datum, announced politely to screen readers. */
  announce: string | null
  tooltip: TooltipState | null
  onKeyDown?: (e: KeyboardEvent) => void
  onFocus?: () => void
  onLeave?: () => void
  interactive?: boolean
  legend?: ReactNode
  children: (width: number) => ReactNode
  className?: string
}

export function ChartFrame({
  label,
  announce,
  tooltip,
  onKeyDown,
  onFocus,
  onLeave,
  interactive = true,
  legend,
  children,
  className = '',
}: ChartFrameProps) {
  const [ref, width] = useWidth<HTMLDivElement>()
  const hint = interactive ? ' Use arrow keys to move between values.' : ''
  return (
    <figure className={`m-0 flex flex-col gap-2 ${className}`}>
      {legend}
      <div
        ref={ref}
        role="group"
        aria-roledescription="chart"
        aria-label={label + hint}
        tabIndex={interactive ? 0 : undefined}
        onKeyDown={onKeyDown}
        onFocus={onFocus}
        onBlur={onLeave}
        onPointerLeave={onLeave}
        className="relative w-full rounded-sm focus-visible:outline-offset-4"
      >
        {width > 0 && children(width)}
        {tooltip && <Tooltip {...tooltip} width={width} />}
        <span aria-live="polite" className="sr-only">
          {announce ?? ''}
        </span>
      </div>
    </figure>
  )
}

export function Tooltip({ x, y, content, width }: TooltipState & { width: number }) {
  const left = x > width / 2
  return (
    <div
      aria-hidden
      className="pointer-events-none absolute z-20 max-w-64 rounded border border-border bg-raised/95 px-2.5 py-1.5 text-2xs text-text shadow-lg shadow-black/30 backdrop-blur-sm"
      style={{
        top: Math.max(0, y - 8),
        left: left ? undefined : x + 12,
        right: left ? width - x + 12 : undefined,
      }}
    >
      {content}
    </div>
  )
}

export function TipRow({ label, value, swatch }: { label: ReactNode; value: ReactNode; swatch?: ReactNode }) {
  return (
    <div className="flex items-baseline justify-between gap-3">
      <span className="flex items-center gap-1.5 text-muted">
        {swatch}
        {label}
      </span>
      <span className="num text-text">{value}</span>
    </div>
  )
}

export function Marker({ shape, x, y, r = 3.5, fill, stroke }: { shape: Shape; x: number; y: number; r?: number; fill: string; stroke?: string }) {
  const common = { fill, stroke: stroke ?? tok('surface'), strokeWidth: 1.25 }
  switch (shape) {
    case 'square':
      return <rect x={x - r} y={y - r} width={r * 2} height={r * 2} {...common} />
    case 'diamond':
      return <path d={`M${x},${y - r * 1.3}L${x + r * 1.3},${y}L${x},${y + r * 1.3}L${x - r * 1.3},${y}Z`} {...common} />
    case 'triangle':
      return <path d={`M${x},${y - r * 1.3}L${x + r * 1.2},${y + r}L${x - r * 1.2},${y + r}Z`} {...common} />
    default:
      return <circle cx={x} cy={y} r={r} {...common} />
  }
}

export function LegendSwatch({ color, shape, dash }: { color: Token; shape: Shape; dash?: string }) {
  return (
    <svg width="22" height="10" aria-hidden className="shrink-0">
      <line x1="1" x2="21" y1="5" y2="5" stroke={tok(color)} strokeWidth="1.75" strokeDasharray={dash} />
      <Marker shape={shape} x={11} y={5} r={3} fill={tok(color)} />
    </svg>
  )
}
