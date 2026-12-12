import type { ReactNode } from 'react'

export function PageHeader({ eyebrow, title, children }: { eyebrow?: string; title: string; children?: ReactNode }) {
  return (
    <header className="mb-6 max-w-3xl">
      {eyebrow && <p className="mb-1 text-2xs uppercase tracking-widest text-faint">{eyebrow}</p>}
      <h1 className="text-xl font-semibold tracking-tight text-text">{title}</h1>
      {children && <div className="mt-2 text-sm leading-relaxed text-muted">{children}</div>}
    </header>
  )
}
