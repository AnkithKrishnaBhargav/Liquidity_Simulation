import { Suspense, useEffect, type ReactNode } from 'react'
import { NavLink, Outlet, useLocation, useSearchParams } from 'react-router'
import { DefList, type DefRow } from '../components/DefList'
import { Popover } from '../components/Popover'
import { LoadingState } from '../components/states'
import { useDataClient, useManifest } from '../data/useData'
import { fmtShortSha } from '../lib/format'
import { sharedSearch } from '../lib/query'
import { useTheme } from '../lib/theme'
import { IconCrisis, IconMoon, IconMore, IconOverview, IconRecovery, IconSimulator, IconSun } from './icons'
import { RouteErrorBoundary } from './RouteErrorBoundary'

const NAV: { to: string; label: string; icon: () => ReactNode; end?: boolean; shared?: boolean }[] = [
  { to: '/', label: 'Overview', icon: IconOverview, end: true },
  { to: '/simulator', label: 'Simulator', icon: IconSimulator, shared: true },
  { to: '/crisis', label: 'Crisis', icon: IconCrisis, shared: true },
  { to: '/recovery', label: 'Recovery', icon: IconRecovery, shared: true },
  { to: '/more', label: 'More', icon: IconMore },
]

function NavRail() {
  const [sp] = useSearchParams()
  const search = sharedSearch(sp)
  return (
    <nav aria-label="Primary" className="flex w-14 shrink-0 flex-col border-r border-border bg-surface lg:w-52">
      <div className="flex h-12 items-center gap-2 border-b border-border px-4">
        <span aria-hidden className="flex gap-0.5">
          <span className="h-3.5 w-1 rounded-sm bg-bid" />
          <span className="h-3.5 w-1 rounded-sm bg-ask" />
        </span>
        <span className="hidden text-sm font-semibold tracking-tight lg:inline">Liquidity Lab</span>
      </div>
      <ul className="flex flex-col gap-0.5 p-2">
        {NAV.map(({ to, label, icon: Icon, end, shared }) => (
          <li key={to}>
            <NavLink
              to={shared ? `${to}${search}` : to}
              end={end}
              title={label}
              className={({ isActive }) =>
                `relative flex items-center gap-3 rounded px-2.5 py-2 text-xs transition-colors ${
                  isActive ? 'bg-raised font-medium text-text' : 'text-muted hover:bg-raised/60 hover:text-text'
                }`
              }
            >
              {({ isActive }) => (
                <>
                  {isActive && <span aria-hidden className="absolute inset-y-1.5 left-0 w-0.5 rounded bg-bid" />}
                  <Icon />
                  <span className="sr-only lg:not-sr-only">{label}</span>
                </>
              )}
            </NavLink>
          </li>
        ))}
      </ul>
    </nav>
  )
}

function VersionBadge() {
  const manifest = useManifest()
  const client = useDataClient()
  if (manifest.status === 'loading') {
    return <span className="num rounded border border-border px-2 py-0.5 text-2xs text-faint">data …</span>
  }
  if (manifest.status === 'error') {
    return (
      <span role="status" className="rounded border border-crisis/60 px-2 py-0.5 text-2xs text-crisis">
        ✕ data unavailable
      </span>
    )
  }
  const m = manifest.data
  const rows: DefRow[] = [
    { label: 'Contract', value: <span className="num">v{m.contract_version}</span> },
    { label: 'Generated', value: <span className="num">{m.generated_at}</span> },
    { label: 'Generator', value: <code className="num">{m.generator}</code> },
    {
      label: 'Repo commit',
      value: (
        <span className="num" title={m.repo_commit ?? undefined}>
          {fmtShortSha(m.repo_commit)}
          {m.repo_dirty ? ' (uncommitted changes at ingest)' : ''}
        </span>
      ),
    },
    { label: 'Datasets', value: <span className="num">{m.datasets.length}</span> },
    { label: 'Served from', value: client.mode === 'api' ? 'FastAPI' : 'static files (public/data)' },
  ]
  return (
    <Popover
      title="Dataset version"
      ariaLabel={`Dataset version: contract ${m.contract_version}, commit ${fmtShortSha(m.repo_commit)}. Show details`}
      label={
        <span className="num flex items-center gap-1.5">
          <span className="text-faint">data</span>v{m.contract_version}
          <span className="text-faint">·</span>
          {fmtShortSha(m.repo_commit)}
          {m.repo_dirty && <span title="ingested from a working tree with uncommitted changes">*</span>}
        </span>
      }
    >
      <DefList rows={rows} className="gap-y-1 text-2xs" />
    </Popover>
  )
}

function ThemeToggle() {
  const [theme, toggle] = useTheme()
  const next = theme === 'dark' ? 'light' : 'dark'
  return (
    <button
      type="button"
      onClick={toggle}
      aria-label={`Switch to ${next} theme`}
      title={`Switch to ${next} theme`}
      className="rounded border border-border p-1 text-muted hover:bg-raised hover:text-text"
    >
      {theme === 'dark' ? <IconSun /> : <IconMoon />}
    </button>
  )
}

function TopBar() {
  const { pathname } = useLocation()
  const current = NAV.find((n) => (n.end ? pathname === n.to : pathname.startsWith(n.to)))
  return (
    <header className="flex h-12 shrink-0 items-center justify-between gap-3 border-b border-border bg-surface/80 px-4 backdrop-blur">
      <p className="text-xs text-muted">
        <span className="text-faint">Liquidity Lab /</span> <span className="text-text">{current?.label ?? 'Not found'}</span>
      </p>
      <div className="flex items-center gap-2">
        <VersionBadge />
        <ThemeToggle />
      </div>
    </header>
  )
}

/** Hash targets render only after their data loads, so wait for the element instead of scrolling once. */
function useHashScroll() {
  const { pathname, hash } = useLocation()
  useEffect(() => {
    const id = decodeURIComponent(hash.slice(1))
    if (!id) {
      document.getElementById('main')?.scrollTo(0, 0)
      return
    }
    const scroll = () => {
      const el = document.getElementById(id)
      if (el) el.scrollIntoView({ block: 'start' })
      return !!el
    }
    if (scroll()) return
    const mo = new MutationObserver(() => scroll() && stop())
    const timer = setTimeout(() => stop(), 10_000)
    const stop = () => {
      mo.disconnect()
      clearTimeout(timer)
    }
    mo.observe(document.body, { childList: true, subtree: true })
    return stop
  }, [pathname, hash])
}

export function Shell() {
  const { pathname } = useLocation()
  useHashScroll()
  return (
    <div className="flex h-full">
      <a href="#main" className="sr-only-focusable absolute left-2 top-2 z-50 rounded bg-raised px-3 py-1.5 text-xs">
        Skip to content
      </a>
      <NavRail />
      <div className="flex min-w-0 flex-1 flex-col">
        <TopBar />
        <main id="main" tabIndex={-1} className="min-w-0 flex-1 overflow-y-auto">
          <div className="mx-auto w-full max-w-7xl px-4 py-6 lg:px-8">
            <RouteErrorBoundary key={pathname}>
              <Suspense fallback={<LoadingState label="Loading view" rows={5} />}>
                <Outlet />
              </Suspense>
            </RouteErrorBoundary>
          </div>
        </main>
      </div>
    </div>
  )
}
