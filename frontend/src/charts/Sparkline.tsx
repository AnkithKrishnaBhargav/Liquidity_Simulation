import { extent } from 'd3-array'
import { scaleLinear } from 'd3-scale'
import { line } from 'd3-shape'
import type { Token } from '../../tailwind.config'
import { ChartFrame, Tooltip } from './core'
import { tok, useIndexNav } from './hooks'

export interface SparklineProps {
  values: (number | null)[]
  /** Label for each point (e.g. tick or stage name). */
  labels: string[]
  /** What is plotted, e.g. "Median cumulative depth". */
  label: string
  format?: (v: number) => string
  color?: Token
  height?: number
  /** Highlight the minimum point. */
  markMin?: boolean
}

export function Sparkline({ values, labels, label, format = (v) => String(v), color = 'text', height = 36, markMin = false }: SparklineProps) {
  const nav = useIndexNav(values.length)
  const defined = values.filter((v): v is number => v != null)
  const summary = defined.length
    ? `${label}: ${values.length} points from ${labels[0]} to ${labels[labels.length - 1]}; first ${format(defined[0])}, last ${format(
        defined[defined.length - 1],
      )}, minimum ${format(Math.min(...defined))}, maximum ${format(Math.max(...defined))}.`
    : `${label}: no values`
  const describe = (i: number) => `${labels[i]}: ${values[i] == null ? 'no value' : format(values[i] as number)}`
  const minIdx = markMin && defined.length ? values.indexOf(Math.min(...defined)) : -1

  return (
    <ChartFrame
      label={summary}
      announce={nav.index != null ? describe(nav.index) : null}
      onKeyDown={nav.onKeyDown}
      onLeave={() => nav.setIndex(null)}
      tooltip={null}
    >
      {(width) => {
        const pad = 4
        const x = scaleLinear()
          .domain([0, Math.max(1, values.length - 1)])
          .range([pad, width - pad])
        const [lo, hi] = defined.length ? (extent(defined) as [number, number]) : [0, 1]
        const y = scaleLinear()
          .domain(lo === hi ? [lo - 1, hi + 1] : [lo, hi])
          .range([height - pad, pad])
        const d = line<number | null>()
          .defined((v) => v != null)
          .x((_, i) => x(i))
          .y((v) => y(v as number))(values)
        const act = nav.index
        return (
          <>
            <svg
              width={width}
              height={height}
              className="block"
              aria-hidden
              onPointerMove={(e) => {
                const box = e.currentTarget.getBoundingClientRect()
                nav.setIndex(Math.max(0, Math.min(values.length - 1, Math.round(x.invert(e.clientX - box.left)))))
              }}
            >
              {d && <path d={d} fill="none" stroke={tok(color)} strokeWidth={1.5} strokeLinejoin="round" />}
              {minIdx >= 0 && <circle cx={x(minIdx)} cy={y(values[minIdx] as number)} r={3} fill={tok('crisis')} />}
              {act != null && values[act] != null && (
                <>
                  <line x1={x(act)} x2={x(act)} y1={0} y2={height} stroke={tok('faint')} strokeDasharray="2 2" />
                  <circle cx={x(act)} cy={y(values[act] as number)} r={3} fill={tok(color)} stroke={tok('surface')} />
                </>
              )}
            </svg>
            {act != null && (
              <Tooltip
                x={x(act)}
                y={height}
                width={width}
                content={
                  <span>
                    <span className="text-muted">{labels[act]} </span>
                    <span className="num">{values[act] == null ? '—' : format(values[act] as number)}</span>
                  </span>
                }
              />
            )}
          </>
        )
      }}
    </ChartFrame>
  )
}
