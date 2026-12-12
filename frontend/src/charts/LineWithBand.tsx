import { extent } from 'd3-array'
import { scaleLinear, scaleLog, scalePoint } from 'd3-scale'
import { area, line } from 'd3-shape'
import { useMemo, type PointerEvent } from 'react'
import type { Token } from '../../tailwind.config'
import { ChartFrame, LegendSwatch, Marker, TipRow, Tooltip } from './core'
import { SHAPES, tok, useIndexNav, type Shape } from './hooks'

export interface BandPoint {
  x: number
  y: number | null
  lo?: number | null
  hi?: number | null
  /** Extra text for the tooltip, e.g. "k = 11 of 25". */
  note?: string
}

export interface BandSeries {
  id: string
  label: string
  color: Token
  dash?: string
  shape?: Shape
  points: BandPoint[]
}

export interface LineWithBandProps {
  series: BandSeries[]
  /** Accessible summary of what the chart shows. */
  label: string
  xLabel: string
  yLabel: string
  height?: number
  /** 'linear' | 'log' numeric x, or 'category' with xCategories labelling x = 0..k-1. */
  xType?: 'linear' | 'log' | 'category'
  xCategories?: string[]
  xFormat?: (x: number) => string
  yFormat?: (y: number) => string
  yDomain?: [number, number]
  /** 'points' draws markers with interval whiskers instead of a line and shaded band. */
  variant?: 'line' | 'points'
  bandLabel?: string
  /** Pairs of x values on the first series to connect and label, e.g. a non-monotonic step. */
  highlights?: { x0: number; x1: number; label: string }[]
}

const M = { top: 10, right: 16, bottom: 34, left: 52 }

export function LineWithBand({
  series,
  label,
  xLabel,
  yLabel,
  height = 240,
  xType = 'linear',
  xCategories,
  xFormat = (x) => String(x),
  yFormat = (y) => String(y),
  yDomain,
  variant = 'line',
  bandLabel = '95% interval',
  highlights = [],
}: LineWithBandProps) {
  const styled = series.map((s, i) => ({ ...s, shape: s.shape ?? SHAPES[i % SHAPES.length] }))
  const xs = useMemo(() => [...new Set(series.flatMap((s) => s.points.map((p) => p.x)))].sort((a, b) => a - b), [series])
  const nav = useIndexNav(xs.length)
  const fmtX = (x: number) => (xType === 'category' ? (xCategories?.[x] ?? String(x)) : xFormat(x))

  const describe = (i: number) => {
    const x = xs[i]
    const parts = styled.map((s) => {
      const p = s.points.find((q) => q.x === x)
      if (!p || p.y == null) return `${s.label}: no value`
      const band = p.lo != null && p.hi != null ? `, ${bandLabel} ${yFormat(p.lo)} to ${yFormat(p.hi)}` : ''
      return `${s.label}: ${yFormat(p.y)}${band}${p.note ? ` (${p.note})` : ''}`
    })
    return `${xLabel} ${fmtX(x)}. ${parts.join('; ')}`
  }

  const legend = (
    <figcaption className="flex flex-wrap gap-x-4 gap-y-1 text-2xs text-muted">
      {styled.map((s) => (
        <span key={s.id} className="flex items-center gap-1.5">
          <LegendSwatch color={s.color} shape={s.shape} dash={s.dash} />
          {s.label}
        </span>
      ))}
      {styled.some((s) => s.points.some((p) => p.lo != null)) && (
        <span className="text-faint">{variant === 'line' ? `shaded: ${bandLabel}` : `whiskers: ${bandLabel}`}</span>
      )}
    </figcaption>
  )

  return (
    <ChartFrame
      label={label}
      legend={legend}
      announce={nav.index != null ? describe(nav.index) : null}
      onKeyDown={nav.onKeyDown}
      onLeave={() => nav.setIndex(null)}
      tooltip={null}
    >
      {(width) => {
        const innerW = Math.max(10, width - M.left - M.right)
        const innerH = height - M.top - M.bottom
        const allY = series.flatMap((s) => s.points.flatMap((p) => [p.y, p.lo, p.hi])).filter((v): v is number => v != null)
        const [y0, y1] = yDomain ?? (extent(allY) as [number, number])
        const pad = yDomain ? 0 : (y1 - y0 || Math.abs(y1) || 1) * 0.08
        const floor = y0 >= 0 && y0 - pad < 0 ? 0 : y0 - pad
        const y = scaleLinear()
          .domain([yDomain ? y0 : floor, y1 + pad])
          .nice()
          .range([innerH, 0])

        let xPos: (v: number) => number
        let xTicks: number[]
        if (xType === 'category') {
          const sp = scalePoint<number>().domain(xs).range([0, innerW]).padding(0.5)
          xPos = (v) => sp(v) ?? 0
          xTicks = xs
        } else if (xType === 'log') {
          const sl = scaleLog().domain(extent(xs) as [number, number]).range([0, innerW])
          xPos = (v) => sl(v)
          xTicks = xs
        } else {
          const sl = scaleLinear().domain(extent(xs) as [number, number]).range([0, innerW])
          xPos = (v) => sl(v)
          xTicks = xs.length <= 12 ? xs : sl.ticks(8)
        }

        const step = xs.length > 1 ? innerW / xs.length : innerW
        const offset = (si: number) =>
          variant === 'points' && styled.length > 1 ? (si - (styled.length - 1) / 2) * Math.min(10, step / (styled.length + 1)) : 0

        const nearest = (px: number) => {
          let best = 0
          xs.forEach((v, i) => {
            if (Math.abs(xPos(v) - px) < Math.abs(xPos(xs[best]) - px)) best = i
          })
          return best
        }
        const onMove = (e: PointerEvent<SVGRectElement>) => {
          const box = e.currentTarget.getBoundingClientRect()
          nav.setIndex(nearest(e.clientX - box.left))
        }

        const active = nav.index != null ? xs[nav.index] : null
        const tip =
          active != null ? (
            <div className="flex flex-col gap-0.5">
              <p className="mb-0.5 font-medium">
                {xLabel} <span className="num">{fmtX(active)}</span>
              </p>
              {styled.map((s) => {
                const p = s.points.find((q) => q.x === active)
                return (
                  <TipRow
                    key={s.id}
                    swatch={<LegendSwatch color={s.color} shape={s.shape} dash={s.dash} />}
                    label={s.label}
                    value={
                      p?.y == null ? (
                        '—'
                      ) : (
                        <>
                          {yFormat(p.y)}
                          {p.lo != null && p.hi != null && (
                            <span className="text-muted">
                              {' '}
                              [{yFormat(p.lo)}, {yFormat(p.hi)}]
                            </span>
                          )}
                          {p.note && <span className="block text-right text-faint">{p.note}</span>}
                        </>
                      )
                    }
                  />
                )
              })}
            </div>
          ) : null

        return (
          <>
            <svg width={width} height={height} className="block overflow-visible" aria-hidden>
              <g transform={`translate(${M.left},${M.top})`}>
                {y.ticks(5).map((t) => (
                  <g key={t} transform={`translate(0,${y(t)})`}>
                    <line x2={innerW} stroke={tok('grid')} />
                    <text x={-8} dy="0.32em" textAnchor="end" className="num" fontSize={10} fill={tok('faint')}>
                      {yFormat(t)}
                    </text>
                  </g>
                ))}
                {xTicks.map((t) => (
                  <text key={t} x={xPos(t)} y={innerH + 16} textAnchor="middle" className="num" fontSize={10} fill={tok('faint')}>
                    {fmtX(t)}
                  </text>
                ))}
                <text x={innerW / 2} y={innerH + 30} textAnchor="middle" fontSize={10} fill={tok('muted')}>
                  {xLabel}
                </text>
                <text transform={`translate(${-40},${innerH / 2}) rotate(-90)`} textAnchor="middle" fontSize={10} fill={tok('muted')}>
                  {yLabel}
                </text>

                {active != null && <line x1={xPos(active)} x2={xPos(active)} y2={innerH} stroke={tok('faint')} strokeDasharray="2 3" />}

                {styled.map((s, si) => {
                  const pts = [...s.points].sort((a, b) => a.x - b.x)
                  const dx = offset(si)
                  if (variant === 'points') {
                    return (
                      <g key={s.id}>
                        {pts.map((p) =>
                          p.lo != null && p.hi != null ? (
                            <g key={p.x} stroke={tok(s.color)} strokeWidth={1.25}>
                              <line x1={xPos(p.x) + dx} x2={xPos(p.x) + dx} y1={y(p.lo)} y2={y(p.hi)} />
                              <line x1={xPos(p.x) + dx - 4} x2={xPos(p.x) + dx + 4} y1={y(p.lo)} y2={y(p.lo)} />
                              <line x1={xPos(p.x) + dx - 4} x2={xPos(p.x) + dx + 4} y1={y(p.hi)} y2={y(p.hi)} />
                            </g>
                          ) : null,
                        )}
                        {pts.map((p) =>
                          p.y != null ? (
                            <Marker key={p.x} shape={s.shape} x={xPos(p.x) + dx} y={y(p.y)} r={p.x === active ? 5 : 4} fill={tok(s.color)} />
                          ) : null,
                        )}
                      </g>
                    )
                  }
                  const bandPath = area<BandPoint>()
                    .defined((p) => p.lo != null && p.hi != null)
                    .x((p) => xPos(p.x))
                    .y0((p) => y(p.lo as number))
                    .y1((p) => y(p.hi as number))(pts)
                  const linePath = line<BandPoint>()
                    .defined((p) => p.y != null)
                    .x((p) => xPos(p.x))
                    .y((p) => y(p.y as number))(pts)
                  return (
                    <g key={s.id}>
                      {bandPath && <path d={bandPath} fill={tok(s.color)} fillOpacity={0.14} />}
                      {linePath && <path d={linePath} fill="none" stroke={tok(s.color)} strokeWidth={1.75} strokeDasharray={s.dash} />}
                      {pts.length <= 40 &&
                        pts.map((p) =>
                          p.y != null ? <Marker key={p.x} shape={s.shape} x={xPos(p.x)} y={y(p.y)} r={p.x === active ? 4.5 : 3} fill={tok(s.color)} /> : null,
                        )}
                      {pts.length > 40 && active != null && (() => {
                        const p = pts.find((q) => q.x === active)
                        return p?.y != null ? <Marker shape={s.shape} x={xPos(p.x)} y={y(p.y)} r={4} fill={tok(s.color)} /> : null
                      })()}
                    </g>
                  )
                })}
                {highlights.map((h) => {
                  const pts = styled[0]?.points ?? []
                  const a = pts.find((p) => p.x === h.x0)
                  const b = pts.find((p) => p.x === h.x1)
                  if (a?.y == null || b?.y == null) return null
                  const dx = offset(0)
                  const ax = xPos(a.x) + dx
                  const bx = xPos(b.x) + dx
                  const top = Math.min(y(a.hi ?? a.y), y(b.hi ?? b.y)) - 10
                  return (
                    <g key={`${h.x0}-${h.x1}`} stroke={tok('crisis')} fill="none">
                      <circle cx={ax} cy={y(a.y)} r={7.5} strokeWidth={1.5} />
                      <circle cx={bx} cy={y(b.y)} r={7.5} strokeWidth={1.5} />
                      <path d={`M${ax},${y(a.y) - 8}V${top}H${bx}V${y(b.y) - 8}`} strokeWidth={1.25} strokeDasharray="3 2" />
                      <text x={(ax + bx) / 2} y={top - 4} textAnchor="middle" fontSize={10} fill={tok('crisis')} stroke="none">
                        {h.label}
                      </text>
                    </g>
                  )
                })}
                <rect width={innerW} height={innerH} fill="transparent" onPointerMove={onMove} />
              </g>
            </svg>
            {tip && active != null && <Tooltip x={xPos(active) + M.left} y={M.top} content={tip} width={width} />}
          </>
        )
      }}
    </ChartFrame>
  )
}
