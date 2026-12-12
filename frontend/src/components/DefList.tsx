import type { ReactNode } from 'react'

export interface DefRow {
  label: string
  value: ReactNode
}

export function DefList({ rows, className = 'gap-y-1' }: { rows: DefRow[]; className?: string }) {
  return (
    <dl className={`grid grid-cols-[auto_1fr] gap-x-3 ${className}`}>
      {rows.map(({ label, value }) => (
        <div key={label} className="contents">
          <dt className="text-faint">{label}</dt>
          <dd className="text-muted">{value}</dd>
        </div>
      ))}
    </dl>
  )
}
