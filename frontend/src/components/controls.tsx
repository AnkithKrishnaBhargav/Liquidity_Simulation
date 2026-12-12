import { useId, useRef, type KeyboardEvent, type ReactNode } from 'react'

export interface Option<T extends string | number> {
  value: T
  label: ReactNode
}

/** Single-choice button group (radio semantics, arrow-key navigation). */
export function Segmented<T extends string | number>({
  label,
  options,
  value,
  onChange,
}: {
  label: string
  options: Option<T>[]
  value: T
  onChange: (v: T) => void
}) {
  const refs = useRef<(HTMLButtonElement | null)[]>([])
  const onKey = (e: KeyboardEvent, i: number) => {
    const d = e.key === 'ArrowRight' || e.key === 'ArrowDown' ? 1 : e.key === 'ArrowLeft' || e.key === 'ArrowUp' ? -1 : 0
    if (!d) return
    e.preventDefault()
    const j = (i + d + options.length) % options.length
    onChange(options[j].value)
    refs.current[j]?.focus()
  }
  return (
    <div role="radiogroup" aria-label={label} className="inline-flex flex-wrap rounded border border-border p-0.5">
      {options.map((o, i) => {
        const on = o.value === value
        return (
          <button
            key={String(o.value)}
            ref={(el) => {
              refs.current[i] = el
            }}
            type="button"
            role="radio"
            aria-checked={on}
            tabIndex={on ? 0 : -1}
            onClick={() => onChange(o.value)}
            onKeyDown={(e) => onKey(e, i)}
            className={`rounded-sm px-2 py-0.5 text-2xs transition-colors ${on ? 'bg-raised font-medium text-text' : 'text-muted hover:text-text'}`}
          >
            {o.label}
          </button>
        )
      })}
    </div>
  )
}

export interface TabDef<T extends string> {
  id: T
  label: string
}

export function Tabs<T extends string>({
  tabs,
  active,
  onChange,
  label,
  children,
}: {
  tabs: TabDef<T>[]
  active: T
  onChange: (t: T) => void
  label: string
  children: ReactNode
}) {
  const base = useId()
  const refs = useRef<(HTMLButtonElement | null)[]>([])
  const onKey = (e: KeyboardEvent, i: number) => {
    let j: number | null = null
    if (e.key === 'ArrowRight') j = (i + 1) % tabs.length
    else if (e.key === 'ArrowLeft') j = (i - 1 + tabs.length) % tabs.length
    else if (e.key === 'Home') j = 0
    else if (e.key === 'End') j = tabs.length - 1
    if (j == null) return
    e.preventDefault()
    onChange(tabs[j].id)
    refs.current[j]?.focus()
  }
  return (
    <div>
      <div role="tablist" aria-label={label} className="mb-5 flex gap-1 border-b border-border">
        {tabs.map((t, i) => {
          const on = t.id === active
          return (
            <button
              key={t.id}
              ref={(el) => {
                refs.current[i] = el
              }}
              id={`${base}-tab-${t.id}`}
              role="tab"
              type="button"
              aria-selected={on}
              aria-controls={`${base}-panel`}
              tabIndex={on ? 0 : -1}
              onClick={() => onChange(t.id)}
              onKeyDown={(e) => onKey(e, i)}
              className={`-mb-px border-b-2 px-3 py-2 text-xs transition-colors ${
                on ? 'border-bid font-medium text-text' : 'border-transparent text-muted hover:text-text'
              }`}
            >
              {t.label}
            </button>
          )
        })}
      </div>
      <div id={`${base}-panel`} role="tabpanel" aria-labelledby={`${base}-tab-${active}`}>
        {children}
      </div>
    </div>
  )
}

export interface Column<R> {
  key: string
  header: ReactNode
  cell: (row: R) => ReactNode
  numeric?: boolean
  title?: string
}

export function DataTable<R>({ columns, rows, rowKey, caption }: { columns: Column<R>[]; rows: R[]; rowKey: (r: R) => string; caption?: string }) {
  return (
    <div className="overflow-x-auto">
      <table className="w-full border-collapse text-xs">
        {caption && <caption className="sr-only">{caption}</caption>}
        <thead>
          <tr>
            {columns.map((c) => (
              <th
                key={c.key}
                scope="col"
                title={c.title}
                className={`border-b border-border px-2 py-1.5 text-2xs font-medium uppercase tracking-wider text-faint ${
                  c.numeric ? 'text-right' : 'text-left'
                }`}
              >
                {c.header}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr key={rowKey(r)} className="hover:bg-raised/50">
              {columns.map((c) => (
                <td key={c.key} className={`border-b border-border/60 px-2 py-1.5 ${c.numeric ? 'num text-right text-text' : 'text-muted'}`}>
                  {c.cell(r)}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}
