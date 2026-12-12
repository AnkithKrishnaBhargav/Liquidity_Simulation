import { memo, useEffect, useMemo, useRef, useState } from 'react'
import type { EventKind, ReplayEvent } from '../lib/replay'

const KIND: Record<EventKind, { label: string; cls: string; mark: string }> = {
  shock: { label: 'Shock', cls: 'text-crisis', mark: '⚡' },
  crash: { label: 'Crash', cls: 'text-crisis', mark: '✕' },
  book: { label: 'Empty book', cls: 'text-crisis', mark: '∅' },
  withdrawal: { label: 'Withdrawal', cls: 'text-ask', mark: '▼' },
  trade: { label: 'Trade', cls: 'text-bid', mark: '●' },
  stage: { label: 'Snapshot', cls: 'text-muted', mark: '◇' },
}

const ROW = 26
const OVERSCAN = 8

export interface EventLogProps {
  events: ReplayEvent[]
  tick: number
  onSeek: (tick: number) => void
  height?: number
  /** Kinds that cannot occur for this replay, with the reason (shown instead of a filter chip). */
  unavailable?: Partial<Record<EventKind, string>>
}

/**
 * Virtualised event log: only the rows in view (plus overscan) are in the DOM, so it stays cheap for
 * replays with many events. Follows playback until the user scrolls it.
 */
export const EventLog = memo(function EventLog({ events, tick, onSeek, height = 280, unavailable = {} }: EventLogProps) {
  const kinds = useMemo(() => [...new Set(events.map((e) => e.kind))], [events])
  const [hidden, setHidden] = useState<Set<EventKind>>(new Set())
  const [follow, setFollow] = useState(true)
  const [scrollTop, setScrollTop] = useState(0)
  const box = useRef<HTMLDivElement>(null)
  const programmatic = useRef(false)

  const shown = useMemo(() => events.filter((e) => !hidden.has(e.kind)), [events, hidden])
  const current = useMemo(() => {
    let lo = 0
    let hi = shown.length - 1
    let best = -1
    while (lo <= hi) {
      const m = (lo + hi) >> 1
      if (shown[m].tick <= tick) {
        best = m
        lo = m + 1
      } else hi = m - 1
    }
    return best
  }, [shown, tick])

  useEffect(() => {
    const el = box.current
    if (!el || !follow || current < 0) return
    const top = Math.max(0, (current + 1) * ROW - height + ROW)
    if (Math.abs(el.scrollTop - top) > 1) {
      programmatic.current = true
      el.scrollTop = top
    }
  }, [current, follow, height])

  const first = Math.max(0, Math.floor(scrollTop / ROW) - OVERSCAN)
  const last = Math.min(shown.length, Math.ceil((scrollTop + height) / ROW) + OVERSCAN)
  const rows = shown.slice(first, last)

  return (
    <div className="flex flex-col gap-2">
      <div className="flex flex-wrap items-center gap-1.5 text-2xs">
        {kinds.map((k) => {
          const on = !hidden.has(k)
          return (
            <button
              key={k}
              type="button"
              aria-pressed={on}
              onClick={() =>
                setHidden((h) => {
                  const n = new Set(h)
                  if (on) n.add(k)
                  else n.delete(k)
                  return n
                })
              }
              className={`rounded-sm border px-1.5 py-0.5 ${on ? 'border-border text-text' : 'border-dashed border-border text-faint line-through'}`}
            >
              <span aria-hidden className={`mr-1 ${KIND[k].cls}`}>
                {KIND[k].mark}
              </span>
              {KIND[k].label} <span className="num text-faint">{events.filter((e) => e.kind === k).length}</span>
            </button>
          )
        })}
        {Object.entries(unavailable).map(([k, why]) => (
          <span key={k} title={why} className="rounded-sm border border-dashed border-border px-1.5 py-0.5 text-faint">
            {KIND[k as EventKind].label}: not recorded
          </span>
        ))}
        <button
          type="button"
          aria-pressed={follow}
          onClick={() => setFollow((f) => !f)}
          className={`ml-auto rounded-sm border px-1.5 py-0.5 ${follow ? 'border-bid/60 text-bid' : 'border-border text-muted'}`}
        >
          {follow ? 'Following playback' : 'Follow playback'}
        </button>
      </div>
      <div
        ref={box}
        tabIndex={0}
        role="region"
        aria-label={`Event log, ${shown.length} events; ${current + 1} at or before tick ${tick}`}
        onScroll={(e) => {
          setScrollTop(e.currentTarget.scrollTop)
          if (programmatic.current) programmatic.current = false
          else setFollow(false)
        }}
        className="relative overflow-y-auto rounded border border-border bg-bg/40"
        style={{ height }}
      >
        {shown.length === 0 ? (
          <p className="p-3 text-2xs text-faint">No events match the filters.</p>
        ) : (
          <ul aria-label="Events" style={{ height: shown.length * ROW, position: 'relative' }}>
            {rows.map((e, k) => {
              const i = first + k
              const past = e.tick <= tick
              return (
                <li
                  key={e.id}
                  aria-setsize={shown.length}
                  aria-posinset={i + 1}
                  className="absolute inset-x-0"
                  style={{ top: i * ROW, height: ROW }}
                >
                  <button
                    type="button"
                    onClick={() => onSeek(e.tick)}
                    className={`flex h-full w-full items-center gap-2 px-2 text-left text-2xs hover:bg-raised ${
                      i === current ? 'bg-raised' : ''
                    } ${past ? 'text-text' : 'text-faint'}`}
                  >
                    <span className="num w-10 shrink-0 text-right text-muted">t={e.tick}</span>
                    <span aria-hidden className={`w-3 shrink-0 text-center ${KIND[e.kind].cls}`}>
                      {KIND[e.kind].mark}
                    </span>
                    <span className="sr-only">{KIND[e.kind].label}:</span>
                    <span className="truncate">{e.text}</span>
                  </button>
                </li>
              )
            })}
          </ul>
        )}
      </div>
    </div>
  )
})
