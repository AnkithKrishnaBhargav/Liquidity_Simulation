import type { ReactNode } from 'react'
import type { Loadable } from '../data/useData'

export function LoadingState({ label = 'Loading data', rows = 3 }: { label?: string; rows?: number }) {
  return (
    <div role="status" aria-live="polite" className="flex flex-col gap-2 py-4">
      <span className="text-2xs uppercase tracking-wider text-faint">{label}…</span>
      {Array.from({ length: rows }, (_, i) => (
        <div
          key={i}
          aria-hidden
          className="h-3 animate-pulse rounded bg-raised"
          style={{ width: `${90 - i * 18}%` }}
        />
      ))}
    </div>
  )
}

export function ErrorState({ error, retry, title = 'Could not load this data' }: { error: Error; retry?: () => void; title?: string }) {
  return (
    <div role="alert" className="flex flex-col gap-2 rounded-panel border border-crisis/50 bg-crisis/5 p-4">
      <p className="font-medium text-text">
        <span aria-hidden className="mr-2 text-crisis">
          ✕
        </span>
        {title}
      </p>
      <pre className="num max-h-40 overflow-auto whitespace-pre-wrap text-2xs text-muted">{error.message}</pre>
      {retry && (
        <button
          type="button"
          onClick={retry}
          className="self-start rounded border border-border px-3 py-1 text-xs text-text hover:bg-raised"
        >
          Retry
        </button>
      )}
    </div>
  )
}

export function EmptyState({ title, children }: { title: string; children?: ReactNode }) {
  return (
    <div className="flex flex-col items-start gap-1 rounded-panel border border-dashed border-border p-4">
      <p className="font-medium text-muted">
        <span aria-hidden className="mr-2">
          ∅
        </span>
        {title}
      </p>
      {children && <div className="text-xs text-faint">{children}</div>}
    </div>
  )
}

interface LoadProps<T> {
  state: Loadable<T>
  children: (data: T) => ReactNode
  /** Returns a reason when the loaded data has nothing to show. */
  empty?: (data: T) => string | false | null | undefined
  loadingLabel?: string
  rows?: number
}

/** Renders the loading, error, empty or ready branch of a Loadable. */
export function Load<T>({ state, children, empty, loadingLabel, rows }: LoadProps<T>) {
  if (state.status === 'loading') return <LoadingState label={loadingLabel} rows={rows} />
  if (state.status === 'error') return <ErrorState error={state.error} retry={state.retry} />
  const reason = empty?.(state.data)
  if (reason) return <EmptyState title={reason} />
  return <>{children(state.data)}</>
}
