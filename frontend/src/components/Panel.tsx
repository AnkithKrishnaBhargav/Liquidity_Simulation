import { useRef, useState, type ReactNode } from 'react'
import type { DatasetId } from '../data/registry'
import type { DatasetEntry } from '../data/schemas'
import { useManifest } from '../data/useData'
import { downloadCsv, downloadPng, slug } from '../lib/exporters'
import { fmtInt, fmtShortSha } from '../lib/format'
import { CaveatList, SmallNChip } from './badges'
import { DefList, type DefRow } from './DefList'
import { Popover } from './Popover'
import { Load } from './states'

export interface PanelProps {
  title: string
  subtitle?: ReactNode
  /** Datasets the panel's numbers come from (drives the provenance popover). */
  datasets: DatasetId[]
  /** Sample description shown in provenance, e.g. "25 episodes per regime". */
  n?: ReactNode
  /** Smallest per-cell sample size; adds an "n = …" chip when below 30. */
  minN?: number
  /** Rows offered as CSV; omit to hide the button. */
  csv?: () => Record<string, unknown>[]
  caveats?: ReactNode[]
  badges?: ReactNode
  actions?: ReactNode
  className?: string
  children: ReactNode
}

function seedText(e: DatasetEntry): string {
  const s = e.seed_range
  if (!s) return 'not recorded'
  const span = s.min === s.max ? `${s.min}` : `${s.min}–${s.max}`
  return `${span}${s.count != null ? ` (${fmtInt(s.count)} seeds${s.contiguous === false ? ', non-contiguous' : ''})` : ''}`
}

function ProvenanceEntry({ entry }: { entry: DatasetEntry }) {
  const rows: DefRow[] = [
    { label: 'Rows', value: <span className="num">{fmtInt(entry.row_count)}</span> },
    { label: 'Seeds', value: <span className="num">{seedText(entry)}</span> },
    { label: 'Source', value: <code className="num break-all">{entry.source.path}</code> },
    {
      label: 'sha256',
      value: (
        <code className="num" title={entry.source.sha256}>
          {fmtShortSha(entry.source.sha256, 12)}
        </code>
      ),
    },
    { label: 'Script', value: <code className="num break-all">{entry.generating_script ?? '—'}</code> },
    {
      label: 'Commit',
      value: (
        <span title={entry.git_commit.source ?? undefined}>
          <code className="num">{fmtShortSha(entry.git_commit.value)}</code>
          {entry.git_commit.source && <span className="text-faint"> · {entry.git_commit.source}</span>}
        </span>
      ),
    },
    { label: 'Tier', value: entry.tier },
  ]
  return (
    <section className="flex flex-col gap-1.5">
      <p className="text-xs font-medium text-text">
        <code className="num text-bid">{entry.id}</code>
        <span className="block text-muted">{entry.title}</span>
      </p>
      <DefList rows={rows} className="gap-y-0.5 text-2xs" />
      {entry.cross_checks.length > 0 && (
        <p className="text-2xs text-faint">
          Cross-checked: {entry.cross_checks.map((c) => `${c.check} (${c.passed ? 'passed' : 'FAILED'})`).join('; ')}
        </p>
      )}
      <CaveatList caveats={entry.caveats} className="!text-2xs" />
    </section>
  )
}

function Provenance({ ids, n }: { ids: DatasetId[]; n?: ReactNode }) {
  const manifest = useManifest()
  return (
    <div className="flex max-h-[60vh] flex-col gap-3 overflow-auto">
      {n && (
        <p className="text-xs text-muted">
          <span className="text-faint">Sample: </span>
          {n}
        </p>
      )}
      <Load state={manifest} rows={4}>
        {(m) => {
          const entries = ids.map((id) => m.datasets.find((d) => d.id === id)).filter((e): e is DatasetEntry => !!e)
          return entries.map((e) => <ProvenanceEntry key={e.id} entry={e} />)
        }}
      </Load>
    </div>
  )
}

export function Panel({ title, subtitle, datasets, n, minN, csv, caveats = [], badges, actions, className = '', children }: PanelProps) {
  const ref = useRef<HTMLElement>(null)
  const [busy, setBusy] = useState(false)
  const name = slug(title)

  const exportPng = async () => {
    if (!ref.current) return
    setBusy(true)
    try {
      await downloadPng(ref.current, `${name}.png`)
    } finally {
      setBusy(false)
    }
  }

  return (
    <section ref={ref} aria-label={title} className={`flex min-w-0 flex-col rounded-panel border border-border bg-surface ${className}`}>
      <header className="flex flex-wrap items-start justify-between gap-2 border-b border-border px-4 py-3">
        <div className="min-w-0">
          <h2 className="text-sm font-semibold tracking-tight text-text">{title}</h2>
          {subtitle && <p className="mt-0.5 text-xs text-muted">{subtitle}</p>}
          {(badges || minN != null) && (
            <div className="mt-1.5 flex flex-wrap items-center gap-1.5">
              {minN != null && <SmallNChip n={minN} />}
              {badges}
            </div>
          )}
        </div>
        <div data-export-ignore className="flex items-center gap-1.5">
          {actions}
          <Popover label="Provenance" title={`Provenance: ${title}`}>
            <Provenance ids={datasets} n={n} />
          </Popover>
          {csv && (
            <button
              type="button"
              onClick={() => downloadCsv(csv(), `${name}.csv`)}
              className="rounded border border-border px-2 py-0.5 text-2xs text-muted hover:bg-raised hover:text-text"
            >
              CSV
            </button>
          )}
          <button
            type="button"
            onClick={exportPng}
            disabled={busy}
            className="rounded border border-border px-2 py-0.5 text-2xs text-muted hover:bg-raised hover:text-text disabled:opacity-50"
          >
            {busy ? 'PNG…' : 'PNG'}
          </button>
        </div>
      </header>
      <div className="min-w-0 flex-1 px-4 py-3">{children}</div>
      {caveats.length > 0 && (
        <footer className="border-t border-border px-4 py-2.5">
          <CaveatList caveats={caveats} />
        </footer>
      )}
    </section>
  )
}
