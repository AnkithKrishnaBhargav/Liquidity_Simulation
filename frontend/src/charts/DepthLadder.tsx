import { scaleLinear } from 'd3-scale'
import type { ReactNode } from 'react'
import { ChartFrame, TipRow } from './core'
import { tok, useIndexNav, useWidth } from './hooks'

export interface LadderLevel {
  level: number
  bid: number | null
  ask: number | null
}

export interface DepthLadderProps {
  levels: LadderLevel[]
  label: string
  /** Fixed axis maximum, so animated frames share one scale. */
  max?: number
  format?: (v: number) => string
  unit?: string
  /** Decorative mode for the hero: no focus, no tooltip, hidden from assistive tech. */
  interactive?: boolean
  rowHeight?: number
  showValues?: boolean
}

export function DepthLadder({
  levels,
  label,
  max,
  format = (v) => v.toFixed(0),
  unit = 'shares',
  interactive = true,
  rowHeight = 26,
  showValues = true,
}: DepthLadderProps) {
  const nav = useIndexNav(levels.length)
  const describe = (i: number) => {
    const l = levels[i]
    const f = (v: number | null) => (v == null ? 'not recorded' : `${format(v)} ${unit}`)
    return `Level ${l.level}: bid depth ${f(l.bid)}, ask depth ${f(l.ask)}`
  }
  const head = 18
  const height = head + levels.length * rowHeight

  const body = (width: number) => {
    const mid = width / 2
    const labelW = 30
    const half = Math.max(10, mid - labelW / 2 - 4)
    const top = max ?? Math.max(1, ...levels.flatMap((l) => [l.bid ?? 0, l.ask ?? 0]))
    const w = scaleLinear().domain([0, top]).range([0, half]).clamp(true)
    const act = interactive ? nav.index : null
    return (
      <>
        <svg width={width} height={height} className="block" aria-hidden>
          <text x={mid - labelW / 2 - 4} y={11} textAnchor="end" fontSize={10} fill={tok('bid')} fontWeight={600}>
            ◀ BID
          </text>
          <text x={mid + labelW / 2 + 4} y={11} fontSize={10} fill={tok('ask')} fontWeight={600}>
            ASK ▶
          </text>
          {levels.map((l, i) => {
            const y = head + i * rowHeight
            const bh = rowHeight - 6
            const bw = l.bid == null ? 0 : w(l.bid)
            const aw = l.ask == null ? 0 : w(l.ask)
            const isActive = act === i
            const bidEdge = mid - labelW / 2 - 4 - bw
            const askEdge = mid + labelW / 2 + 4 + aw
            const bidInside = bw > half - 50
            const askInside = aw > half - 50
            return (
              <g key={l.level} onPointerEnter={() => interactive && nav.setIndex(i)}>
                {isActive && <rect x={0} y={y} width={width} height={rowHeight} fill={tok('raised')} />}
                <rect x={mid - labelW / 2 - 4 - bw} y={y + 3} width={bw} height={bh} rx={1.5} fill={tok('bid')} fillOpacity={0.8} />
                <rect x={mid + labelW / 2 + 4} y={y + 3} width={aw} height={bh} rx={1.5} fill={tok('ask')} fillOpacity={0.8} />
                <text x={mid} y={y + rowHeight / 2} dy="0.32em" textAnchor="middle" className="num" fontSize={10} fill={tok('muted')}>
                  L{l.level}
                </text>
                {showValues && (
                  <>
                    <text
                      x={bidInside ? bidEdge + 4 : bidEdge - 4}
                      y={y + rowHeight / 2}
                      dy="0.32em"
                      textAnchor={bidInside ? 'start' : 'end'}
                      className="num"
                      fontSize={10}
                      fill={tok(bidInside ? 'surface' : 'muted')}
                    >
                      {l.bid == null ? '—' : format(l.bid)}
                    </text>
                    <text
                      x={askInside ? askEdge - 4 : askEdge + 4}
                      y={y + rowHeight / 2}
                      dy="0.32em"
                      textAnchor={askInside ? 'end' : 'start'}
                      className="num"
                      fontSize={10}
                      fill={tok(askInside ? 'surface' : 'muted')}
                    >
                      {l.ask == null ? '—' : format(l.ask)}
                    </text>
                  </>
                )}
              </g>
            )
          })}
        </svg>
        {act != null && (
          <div
            aria-hidden
            className="pointer-events-none absolute z-20 rounded border border-border bg-raised/95 px-2.5 py-1.5 text-2xs shadow-lg shadow-black/30"
            style={{ top: head + (act + 1) * rowHeight, left: mid - 80, width: 160 }}
          >
            <p className="mb-0.5 font-medium text-text">Level L{levels[act].level}</p>
            <TipRow label={<span className="text-bid">◀ Bid</span>} value={levels[act].bid == null ? '—' : format(levels[act].bid)} />
            <TipRow label={<span className="text-ask">Ask ▶</span>} value={levels[act].ask == null ? '—' : format(levels[act].ask)} />
          </div>
        )}
      </>
    )
  }

  if (!interactive) {
    return <DecorativeLadder height={height}>{body}</DecorativeLadder>
  }
  return (
    <ChartFrame
      label={label}
      announce={nav.index != null ? describe(nav.index) : null}
      onKeyDown={nav.onKeyDown}
      onLeave={() => nav.setIndex(null)}
      tooltip={null}
    >
      {body}
    </ChartFrame>
  )
}

function DecorativeLadder({ height, children }: { height: number; children: (w: number) => ReactNode }) {
  const [ref, width] = useWidth<HTMLDivElement>()
  return (
    <div ref={ref} aria-hidden className="relative w-full" style={{ height }}>
      {width > 0 && children(width)}
    </div>
  )
}
