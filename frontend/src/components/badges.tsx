import type { ReactNode } from 'react'
import type { ComputeBenchRow, StudySetup } from '../data/schemas'
import { listJoin } from '../lib/format'
import { DefList, type DefRow } from './DefList'

export type Evidence =
  | { kind: 'reproduced'; detail: string }
  | { kind: 'documented'; path: string; line: number | null; excerpt?: string | null; label?: string }
  | { kind: 'calibration'; detail: string }

/** Whether a number was recomputed from a raw data file or exists only in prose. */
export function EvidenceBadge({ evidence }: { evidence: Evidence }) {
  if (evidence.kind === 'reproduced') {
    return (
      <span
        title={evidence.detail}
        className="inline-flex items-center gap-1.5 rounded-sm border border-bid/40 bg-bid/10 px-1.5 py-0.5 text-2xs font-medium text-bid"
      >
        <span aria-hidden>◆</span>Reproduced from raw data
      </span>
    )
  }
  if (evidence.kind === 'calibration') {
    return (
      <span
        title={evidence.detail}
        className="inline-flex items-center gap-1.5 rounded-sm border border-ask/50 bg-ask/10 px-1.5 py-0.5 text-2xs font-medium text-ask"
      >
        <span aria-hidden>⚠</span>Calibration check on generated data, not an empirical finding
      </span>
    )
  }
  const where = `${evidence.path}${evidence.line ? `:${evidence.line}` : ''}`
  return (
    <span
      title={evidence.excerpt ? `${where}\n${evidence.excerpt}` : where}
      className="inline-flex items-center gap-1.5 rounded-sm border border-dashed border-ask/60 px-1.5 py-0.5 text-2xs font-medium text-ask"
    >
      <span aria-hidden>◇</span>
      {evidence.label ?? 'Documented, not reproduced'}
    </span>
  )
}

/** Required wherever a gpu_* field is shown; the wording comes from the data rows. */
export function EmulatedGpuBadge({ rows }: { rows: ComputeBenchRow[] }) {
  const modes = [...new Set(rows.map((r) => r.gpu_execution_mode))]
  const devices = [...new Set(rows.map((r) => r.gpu_device))]
  const cuda = rows.some((r) => r.cuda_available)
  return (
    <span
      title={[...new Set(rows.map((r) => r.note))].join('\n')}
      className="inline-flex items-center gap-1.5 rounded-sm border border-ask/50 bg-ask/10 px-1.5 py-0.5 text-2xs font-medium text-ask"
    >
      <span aria-hidden>⚠</span>
      <span>
        <span className="num">{listJoin(modes)}</span> on <span className="num">{listJoin(devices)}</span>
        {cuda ? '' : ' (no CUDA used)'}
      </span>
    </span>
  )
}

/** Shown on every view that mentions workers or distribution. */
export function LoopbackBanner({ children }: { children?: ReactNode }) {
  return (
    <div className="flex gap-2 rounded-panel border border-ask/40 bg-ask/5 px-3 py-2 text-xs text-text">
      <span aria-hidden className="text-ask">
        ⚠
      </span>
      <div>
        <strong className="font-medium">Validated over loopback on one machine.</strong> Workers are local processes and the
        distributed tests used loopback TCP (127.0.0.1); no multi-host run exists. {children}
      </div>
    </div>
  )
}

/** Flags samples too small for a normal approximation. */
export function SmallNChip({ n }: { n: number }) {
  if (n >= 30) return null
  return (
    <span
      title="Small sample: intervals are wide and adjacent cells often overlap"
      className="num inline-flex items-center rounded-sm border border-crisis/50 px-1.5 py-0.5 text-2xs text-crisis"
    >
      n = {n}
    </span>
  )
}

export function CaveatList({ caveats, className = '' }: { caveats: ReactNode[]; className?: string }) {
  if (!caveats.length) return null
  return (
    <ul className={`flex flex-col gap-1 text-xs text-muted ${className}`}>
      {caveats.map((c, i) => (
        <li key={i} className="flex gap-2">
          <span aria-hidden className="text-ask">
            △
          </span>
          <span>{c}</span>
        </li>
      ))}
    </ul>
  )
}

export function SetupCard({ study }: { study: StudySetup }) {
  const rows: DefRow[] = [
    { label: 'Script', value: <code className="num break-all">{study.script}</code> },
    { label: 'N_MM levels', value: <span className="num">{study.n_mm_levels.join(', ')}</span> },
    { label: 'Intensities', value: <span className="num">{study.intensities.join(', ')}</span> },
    { label: 'Episodes / cell', value: <span className="num">{study.episodes_per_cell.join(', ')}</span> },
    {
      label: 'Horizon / shock',
      value: (
        <span className="num">
          {study.horizon_ticks ?? '—'} / {study.shock_tick ?? '—'} ticks
        </span>
      ),
    },
    { label: 'Crash definition', value: study.crash_definition },
  ]
  return (
    <div className="rounded-panel border border-border bg-raised/50 p-3 text-xs">
      <p className="mb-2 font-medium text-text">
        <span className="num mr-2 text-muted">{study.id}</span>
        {study.title}
      </p>
      <DefList rows={rows} />
    </div>
  )
}
