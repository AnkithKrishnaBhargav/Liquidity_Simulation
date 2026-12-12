import { useId, useState, type KeyboardEvent } from 'react'
import { ChartFrame, TipRow } from './core'
import { heatFill, tok } from './hooks'

export interface HeatCell {
  /** Position on the colour scale; null renders an unfilled "no data" cell. */
  value: number | null
  /** Text printed in the cell, so the value never depends on colour alone. */
  text: string
  /** Extra tooltip rows, e.g. [["Wilson 95% CI", "[0.12, 0.77]"]]. */
  detail?: [string, string][]
  /** Draw a hatched overlay (e.g. small sample or flagged cell). */
  flagged?: boolean
  /** Short tag printed in the cell corner and the tooltip, e.g. "low n". */
  tag?: string
}

export interface HeatAxis {
  key: string
  label: string
}

export interface HeatmapProps {
  rows: HeatAxis[]
  cols: HeatAxis[]
  cell: (row: HeatAxis, col: HeatAxis) => HeatCell | null
  label: string
  xLabel: string
  yLabel: string
  domain?: [number, number]
  legendLabel: string
  formatLegend?: (v: number) => string
  rowHeight?: number
  marginLeft?: number
  showLegend?: boolean
  /** Legend text for the hatch pattern; omitted when no cell is flagged. */
  hatchLabel?: string
  /** Click / Enter on a cell. */
  onSelect?: (row: HeatAxis, col: HeatAxis) => void
  selected?: { row: string; col: string } | null
}

const M = { top: 6, right: 8, bottom: 34 }

export function HeatLegend({
  label,
  domain = [0, 1],
  format = (v) => v.toFixed(1),
  hatchLabel,
}: {
  label: string
  domain?: [number, number]
  format?: (v: number) => string
  hatchLabel?: string
}) {
  return (
    <div className="flex flex-wrap items-center gap-2 text-2xs text-muted">
      <span>{label}</span>
      <span className="num text-faint">{format(domain[0])}</span>
      <span aria-hidden className="h-2 w-28 rounded-sm" style={{ background: `linear-gradient(90deg, ${heatFill(0)}, ${heatFill(0.5)}, ${heatFill(1)})` }} />
      <span className="num text-faint">{format(domain[1])}</span>
      {hatchLabel && (
        <span className="ml-2 flex items-center gap-1 text-faint">
          <svg width="14" height="10" aria-hidden>
            <defs>
              <pattern id="hl-hatch" width="4" height="4" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
                <line y2="4" stroke={tok('text')} strokeOpacity="0.5" strokeWidth="1.25" />
              </pattern>
            </defs>
            <rect width="14" height="10" fill="url(#hl-hatch)" stroke={tok('border')} />
          </svg>
          {hatchLabel}
        </span>
      )}
      <span className="ml-2 flex items-center gap-1 text-faint">
        <svg width="12" height="10" aria-hidden>
          <rect width="12" height="10" fill="none" stroke={tok('border')} strokeDasharray="2 2" />
        </svg>
        no data
      </span>
    </div>
  )
}

export function Heatmap({
  rows,
  cols,
  cell,
  label,
  xLabel,
  yLabel,
  domain = [0, 1],
  legendLabel,
  formatLegend = (v) => v.toFixed(1),
  rowHeight = 30,
  marginLeft = 128,
  showLegend = true,
  hatchLabel,
  onSelect,
  selected,
}: HeatmapProps) {
  const [active, setActive] = useState<{ r: number; c: number } | null>(null)
  const hatchId = `hm-${useId().replace(/[^a-zA-Z0-9_-]/g, '')}`
  const norm = (v: number) => (v - domain[0]) / (domain[1] - domain[0] || 1)

  const onKeyDown = (e: KeyboardEvent) => {
    const cur = active ?? { r: 0, c: -1 }
    if ((e.key === 'Enter' || e.key === ' ') && onSelect && active && active.c >= 0) {
      e.preventDefault()
      onSelect(rows[active.r], cols[active.c])
      return
    }
    const moves: Record<string, { r: number; c: number }> = {
      ArrowRight: { r: cur.r, c: Math.min(cols.length - 1, cur.c + 1) },
      ArrowLeft: { r: cur.r, c: Math.max(0, cur.c - 1) },
      ArrowDown: { r: Math.min(rows.length - 1, cur.r + 1), c: Math.max(0, cur.c) },
      ArrowUp: { r: Math.max(0, cur.r - 1), c: Math.max(0, cur.c) },
      Home: { r: cur.r, c: 0 },
      End: { r: cur.r, c: cols.length - 1 },
    }
    if (e.key === 'Escape') return setActive(null)
    if (!moves[e.key]) return
    e.preventDefault()
    setActive(moves[e.key])
  }

  const describe = (r: number, c: number) => {
    const v = cell(rows[r], cols[c])
    const extra = v?.detail?.map(([k, d]) => `${k} ${d}`).join(', ')
    const tag = v?.tag ? ` (${v.tag})` : ''
    const hint = onSelect ? '. Press Enter for details' : ''
    return `${yLabel} ${rows[r].label}, ${xLabel} ${cols[c].label}: ${v ? v.text : 'no data'}${tag}${extra ? `; ${extra}` : ''}${hint}`
  }

  const height = M.top + rows.length * rowHeight + M.bottom
  const anyFlagged = rows.some((r) => cols.some((c) => cell(r, c)?.flagged))

  return (
    <ChartFrame
      label={label + (onSelect ? ' Select a cell with Enter to open its seeds.' : '')}
      legend={showLegend ? <HeatLegend label={legendLabel} domain={domain} format={formatLegend} hatchLabel={anyFlagged ? hatchLabel : undefined} /> : undefined}
      announce={active && active.c >= 0 ? describe(active.r, active.c) : null}
      onKeyDown={onKeyDown}
      onLeave={() => setActive(null)}
      tooltip={null}
    >
      {(width) => {
        const innerW = Math.max(10, width - marginLeft - M.right)
        const cw = innerW / cols.length
        const act = active && active.c >= 0 ? active : null
        const actCell = act ? cell(rows[act.r], cols[act.c]) : null
        return (
          <>
            <svg width={width} height={height} className="block" aria-hidden>
              <defs>
                <pattern id={hatchId} width="5" height="5" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
                  <line y2="5" stroke={tok('text')} strokeOpacity="0.35" strokeWidth="1.25" />
                </pattern>
              </defs>
              <g transform={`translate(${marginLeft},${M.top})`}>
                {rows.map((row, r) => (
                  <text key={row.key} x={-8} y={r * rowHeight + rowHeight / 2} dy="0.32em" textAnchor="end" className="num" fontSize={10} fill={tok('muted')}>
                    {row.label}
                  </text>
                ))}
                {cols.map((col, c) => (
                  <text key={col.key} x={c * cw + cw / 2} y={rows.length * rowHeight + 14} textAnchor="middle" className="num" fontSize={10} fill={tok('faint')}>
                    {col.label}
                  </text>
                ))}
                <text x={innerW / 2} y={rows.length * rowHeight + 29} textAnchor="middle" fontSize={10} fill={tok('muted')}>
                  {xLabel}
                </text>
                {rows.map((row, r) =>
                  cols.map((col, c) => {
                    const v = cell(row, col)
                    const t = v?.value == null ? null : norm(v.value)
                    const isActive = act?.r === r && act?.c === c
                    const isSelected = selected?.row === row.key && selected?.col === col.key
                    return (
                      <g
                        key={`${row.key}:${col.key}`}
                        transform={`translate(${c * cw},${r * rowHeight})`}
                        onPointerEnter={() => setActive({ r, c })}
                        onClick={onSelect && v ? () => onSelect(row, col) : undefined}
                        style={onSelect && v ? { cursor: 'pointer' } : undefined}
                      >
                        <rect
                          x={1}
                          y={1}
                          width={Math.max(0, cw - 2)}
                          height={rowHeight - 2}
                          rx={2}
                          style={{ fill: heatFill(t) }}
                          stroke={isSelected || isActive ? tok('focus') : t == null ? tok('border') : 'none'}
                          strokeWidth={isSelected ? 2.5 : isActive ? 2 : 1}
                          strokeDasharray={t == null && !isActive && !isSelected ? '2 2' : undefined}
                        />
                        {v?.flagged && <rect x={1} y={1} width={Math.max(0, cw - 2)} height={rowHeight - 2} rx={2} fill={`url(#${hatchId})`} />}
                        {cw > 26 && (
                          <text
                            x={cw / 2}
                            y={rowHeight / 2}
                            dy="0.32em"
                            textAnchor="middle"
                            className="num"
                            fontSize={cw > 54 ? 11 : 9}
                            fill={t != null && t > 0.55 ? tok('surface') : tok(t == null ? 'faint' : 'text')}
                          >
                            {v?.text ?? '—'}
                          </text>
                        )}
                        {v?.tag && cw > 70 && rowHeight >= 26 && (
                          <text x={cw - 4} y={8} textAnchor="end" fontSize={8} fill={t != null && t > 0.55 ? tok('surface') : tok('muted')}>
                            {v.tag}
                          </text>
                        )}
                      </g>
                    )
                  }),
                )}
              </g>
            </svg>
            {act && (
              <div
                aria-hidden
                className="pointer-events-none absolute z-20 max-w-72 rounded border border-border bg-raised/95 px-2.5 py-1.5 text-2xs text-text shadow-lg shadow-black/30"
                style={{
                  top: M.top + (act.r + 1) * rowHeight + 2,
                  left: Math.min(width - 200, Math.max(0, marginLeft + act.c * cw)),
                }}
              >
                <p className="mb-0.5 font-medium">
                  {yLabel} {rows[act.r].label} · {xLabel} {cols[act.c].label}
                </p>
                <TipRow label="Value" value={actCell?.text ?? 'no data'} />
                {actCell?.detail?.map(([k, d]) => <TipRow key={k} label={k} value={d} />)}
                {actCell?.tag && <p className="mt-0.5 text-ask">{actCell.tag}</p>}
                {onSelect && actCell && <p className="mt-0.5 text-faint">Click for seeds</p>}
              </div>
            )}
          </>
        )
      }}
    </ChartFrame>
  )
}
