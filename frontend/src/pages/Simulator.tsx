import { memo, useCallback, useEffect, useMemo, useRef, type ReactNode } from 'react'
import { Link } from 'react-router'
import { CanvasLadder } from '../charts/CanvasLadder'
import { CanvasSeries, type CanvasLine, type CanvasMarker, type CanvasSpan } from '../charts/CanvasSeries'
import { Segmented } from '../components/controls'
import { EventLog } from '../components/EventLog'
import { PageHeader } from '../components/PageHeader'
import { Panel } from '../components/Panel'
import { EmptyState, Load } from '../components/states'
import type { DatasetEntry, DepthSnapshotRow, Manifest, Regime, SweepEpisode, TickTelemetry } from '../data/schemas'
import { all, useDataset, useDatasets, useManifest } from '../data/useData'
import { stageLabel } from '../lib/depth'
import { DASH, fmtInt, fmtNum, fmtPct, fmtSpread, REGIME_ORDER, regimeLabel } from '../lib/format'
import { useReducedMotion } from '../lib/motion'
import { toSearch, useQuery } from '../lib/query'
import {
  depthEvents,
  depthFrames,
  frameAtTick,
  imbalance,
  indexAt,
  spans,
  telemetryEvents,
  telemetrySeries,
  type DepthFrame,
  type EventKind,
  type ReplayEvent,
  type TelemetrySeries,
} from '../lib/replay'
import { useClockPlaying, useClockSpeed, useClockTick, useReplayClock, type ReplayClock } from '../lib/replayClock'

/** Replay rate at 1x, in recorded ticks per second. */
const TICKS_PER_SECOND = 4
const SPEEDS = [1, 2, 4, 8, 16, 32] as const

const fmt2 = (v: number) => v.toFixed(2)
const fmt3 = (v: number) => v.toFixed(3)
const fmtImb = (v: number) => (v >= 0 ? '+' : '') + v.toFixed(2)
const fmtDepth = (v: number) => fmtInt(Math.round(v))

interface Shock {
  tick: number
  intensity: number
}

// ----------------------------------------------------------------------------- transport

function Transport({ clock, shockTick, label }: { clock: ReplayClock; shockTick: number | null; label: string }) {
  const playing = useClockPlaying(clock)
  const speed = useClockSpeed(clock)
  const btn = 'rounded border border-border px-2.5 py-1 text-xs text-text hover:bg-raised disabled:opacity-40'
  return (
    <div role="group" aria-label={`${label} playback`} className="flex flex-wrap items-center gap-2">
      <button type="button" className={`${btn} min-w-16`} onClick={() => clock.toggle()} aria-pressed={playing}>
        {playing ? '❚❚ Pause' : '▶ Play'}
      </button>
      <button type="button" className={btn} onClick={() => clock.step(-1)} aria-label="Step back one tick">
        ◀ 1
      </button>
      <button type="button" className={btn} onClick={() => clock.step(1)} aria-label="Step forward one tick">
        1 ▶
      </button>
      <button
        type="button"
        className={btn}
        disabled={shockTick == null}
        onClick={() => {
          clock.pause()
          if (shockTick != null) clock.seek(shockTick)
        }}
      >
        ⚡ Jump to shock
      </button>
      <Segmented label="Speed" value={speed} onChange={(s) => clock.setSpeed(s)} options={SPEEDS.map((s) => ({ value: s, label: `${s}×` }))} />
      <Scrubber clock={clock} />
    </div>
  )
}

function Scrubber({ clock }: { clock: ReplayClock }) {
  const tick = useClockTick(clock)
  return (
    <label className="flex min-w-56 flex-1 items-center gap-2 text-2xs text-muted">
      <span>Tick</span>
      <input
        type="range"
        min={clock.min}
        max={clock.max}
        step={1}
        value={tick}
        onChange={(e) => {
          clock.pause()
          clock.seek(Number(e.target.value))
        }}
        aria-valuetext={`tick ${tick} of ${clock.max}`}
        className="flex-1 accent-[var(--tok-bid)]"
      />
      <span className="num w-16 text-right text-text">
        {tick}
        <span className="text-faint">/{clock.max}</span>
      </span>
    </label>
  )
}

/** Writes the resting tick to the URL when playback stops, so a paused replay is linkable. */
function UrlTick({ clock, onRest }: { clock: ReplayClock; onRest: (t: number) => void }) {
  const tick = useClockTick(clock)
  const playing = useClockPlaying(clock)
  const cb = useRef(onRest)
  const written = useRef(tick)
  useEffect(() => {
    cb.current = onRest
  })
  useEffect(() => {
    if (playing || tick === written.current) return
    const id = setTimeout(() => {
      written.current = tick
      cb.current(tick)
    }, 150)
    return () => clearTimeout(id)
  }, [tick, playing])
  return null
}

function LiveEventLog({ clock, events, unavailable }: { clock: ReplayClock; events: ReplayEvent[]; unavailable: Partial<Record<EventKind, string>> }) {
  const tick = useClockTick(clock)
  const seek = useCallback(
    (t: number) => {
      clock.pause()
      clock.seek(t)
    },
    [clock],
  )
  return <EventLog events={events} tick={tick} onSeek={seek} unavailable={unavailable} height={300} />
}

function Stat({ label, value, cls }: { label: string; value: ReactNode; cls?: string }) {
  return (
    <div className="bg-surface px-3 py-1.5">
      <dt className="text-2xs text-faint">{label}</dt>
      <dd className={`num text-sm ${cls ?? 'text-text'}`}>{value}</dd>
    </div>
  )
}

// ----------------------------------------------------------------------------- telemetry replay

interface TelemetryView {
  s: TelemetrySeries
  shock: Shock | null
  markers: CanvasMarker[]
  spans: CanvasSpan[]
  priceLines: CanvasLine[]
  band: { lo: (number | null)[]; hi: (number | null)[]; color: 'muted'; label: string }
  spreadLines: CanvasLine[]
  liqLines: CanvasLine[]
}

function telemetryView(s: TelemetrySeries, shock: Shock | null): TelemetryView {
  return {
    s,
    shock,
    markers: shock && shock.intensity > 0 ? [{ x: shock.tick, label: `shock ×${fmtNum(shock.intensity, 1)}`, color: 'crisis' }] : [],
    spans: spans(s.ticks, s.crash).map(([x0, x1]) => ({ x0, x1, label: 'crash flag raised', color: 'crisis', style: 'hatch' })),
    priceLines: [{ id: 'mid', label: 'Mid', color: 'text', values: s.mid, format: fmt3 }],
    band: { lo: s.bid, hi: s.ask, color: 'muted', label: 'bid–ask' },
    spreadLines: [{ id: 'spread', label: 'Spread', color: 'ask', values: s.spread, format: fmt3 }],
    liqLines: [{ id: 'cli', label: 'Liquidity index', color: 'bid', values: s.liquidity, format: fmt3 }],
  }
}

function sharedDomain(arrs: ArrayLike<number | null>[], pad = 0.06): [number, number] {
  let lo = Infinity
  let hi = -Infinity
  for (const a of arrs)
    for (let i = 0; i < a.length; i++) {
      const v = a[i]
      if (v == null || !Number.isFinite(v)) continue
      if (v < lo) lo = v
      if (v > hi) hi = v
    }
  if (!Number.isFinite(lo)) return [0, 1]
  const p = (hi - lo || Math.abs(hi) || 1) * pad
  return [lo - p, hi + p]
}

const TelemetryCharts = memo(function TelemetryCharts({
  v,
  clock,
  snap,
  domains,
  xDomain,
  compact,
  imbalanceNote,
}: {
  v: TelemetryView
  clock: ReplayClock
  snap: boolean
  domains: { price: [number, number]; spread: [number, number]; liq: [number, number] } | null
  xDomain: [number, number]
  compact: boolean
  imbalanceNote: string
}) {
  const name = regimeLabel(v.s.regime)
  return (
    <div className="flex min-w-0 flex-col gap-2">
      <CanvasSeries
        ticks={v.s.ticks}
        lines={v.priceLines}
        band={v.band}
        markers={v.markers}
        spans={v.spans}
        clock={clock}
        snap={snap}
        xDomain={xDomain}
        yDomain={domains?.price}
        yFormat={fmt2}
        yLabel="Price"
        height={compact ? 200 : 240}
        label={`${name}: mid-price with bid–ask band, shock marker and crash shading`}
      />
      <div className={`grid gap-2 ${compact ? 'grid-cols-1' : 'sm:grid-cols-3'}`}>
        <CanvasSeries
          ticks={v.s.ticks}
          lines={v.spreadLines}
          markers={v.markers}
          spans={v.spans}
          clock={clock}
          snap={snap}
          xDomain={xDomain}
          yDomain={domains?.spread}
          yFormat={fmt2}
          height={110}
          compact
          label={`${name}: spread`}
        />
        <CanvasSeries
          ticks={v.s.ticks}
          lines={v.liqLines}
          markers={v.markers}
          spans={v.spans}
          clock={clock}
          snap={snap}
          xDomain={xDomain}
          yDomain={domains?.liq}
          yFormat={fmt2}
          height={110}
          compact
          label={`${name}: liquidity index`}
        />
        {!compact && (
          <div className="flex flex-col justify-center rounded border border-dashed border-border px-3 py-2 text-2xs text-muted" style={{ minHeight: 110 }}>
            <p className="text-xs text-text">Order imbalance</p>
            <p>{imbalanceNote}</p>
          </div>
        )}
      </div>
    </div>
  )
})

function TelemetryReadout({ clock, views }: { clock: ReplayClock; views: TelemetryView[] }) {
  const t = useClockTick(clock)
  return (
    <div className="flex flex-col gap-1">
      {views.map((v) => {
        const i = indexAt(v.s.ticks, t)
        const at = <T,>(a: T[]) => (i < 0 ? null : a[i])
        return (
          <dl key={v.s.regime} className="grid grid-cols-3 gap-px overflow-hidden rounded border border-border bg-border sm:grid-cols-5 xl:grid-cols-9">
            <Stat label="Regime" value={regimeLabel(v.s.regime)} />
            <Stat label="Tick" value={t} />
            <Stat label="Mid" value={fmtNum(at(v.s.mid), 3)} />
            <Stat label="Bid" value={fmtNum(at(v.s.bid), 3)} cls="text-bid" />
            <Stat label="Ask" value={fmtNum(at(v.s.ask), 3)} cls="text-ask" />
            <Stat label="Spread" value={at(v.s.bookEmpty) ? 'book empty' : fmtSpread(at(v.s.spread), 3)} />
            <Stat label="Liquidity" value={fmtNum(at(v.s.liquidity), 3)} />
            <Stat label="Trades" value={fmtInt(at(v.s.trades))} />
            <Stat label="Crash flag" value={at(v.s.crash) ? 'RAISED' : 'no'} cls={at(v.s.crash) ? 'text-crisis' : undefined} />
          </dl>
        )
      })}
    </div>
  )
}

function TelemetryReplay({
  rows,
  entry,
  seed,
  regime,
  vs,
  shockFor,
  initialT,
  onRest,
}: {
  rows: TickTelemetry[]
  entry: DatasetEntry
  seed: number
  regime: Regime
  vs: Regime | null
  shockFor: (r: Regime) => Shock | null
  initialT: number | null
  onRest: (t: number) => void
}) {
  const reduced = useReducedMotion()
  const range = useMemo(() => {
    const ts = rows.map((r) => r.tick)
    return [Math.min(...ts), Math.max(...ts)] as [number, number]
  }, [rows])
  const clock = useReplayClock(range[0], range[1], TICKS_PER_SECOND, initialT ?? range[0])

  const shockA = shockFor(regime)
  const shockB = vs ? shockFor(vs) : null
  const a = useMemo(() => {
    const s = telemetrySeries(rows, regime)
    return s && telemetryView(s, shockFor(regime))
  }, [rows, regime, shockFor])
  const b = useMemo(() => {
    if (!vs) return null
    const s = telemetrySeries(rows, vs)
    return s && telemetryView(s, shockFor(vs))
  }, [rows, vs, shockFor])

  const views = useMemo(() => [a, b].filter((x): x is TelemetryView => x != null), [a, b])
  const domains = useMemo(
    () =>
      views.length > 1
        ? {
            price: sharedDomain(views.flatMap((v) => [v.s.mid, v.s.bid, v.s.ask])),
            spread: sharedDomain(views.map((v) => v.s.spread)),
            liq: sharedDomain(views.map((v) => v.s.liquidity)),
          }
        : null,
    [views],
  )
  const events = useMemo(() => {
    if (views.length === 1) return telemetryEvents(views[0].s, views[0].shock)
    return views
      .flatMap((v) =>
        telemetryEvents(v.s, v.shock).map((e) => ({ ...e, id: `${v.s.regime}-${e.id}`, text: `${regimeLabel(v.s.regime)} · ${e.text}` })),
      )
      .sort((x, y) => x.tick - y.tick)
  }, [views])
  const depthCols = entry.unavailable_fields.filter((f) => f.includes('depth'))
  const imbalanceNote = depthCols.length
    ? `Not recorded: order imbalance needs per-level depth, and this telemetry lists ${depthCols.length} depth fields as unavailable. Pick a depth-snapshot seed for the ladder and imbalance.`
    : 'Per-level depth is recorded but not wired here.'
  const unavailable = useMemo<Partial<Record<EventKind, string>>>(
    () => ({
      withdrawal: 'Individual quote cancellations were not logged; depth-snapshot seeds show net withdrawals between snapshots.',
      ...(views.every((v) => !v.s.crash.some(Boolean)) ? { crash: 'The crash flag was never raised in this replay.' } : {}),
    }),
    [views],
  )
  const xDomain = range
  const crashTicks = views.reduce((n, v) => n + v.s.crash.filter(Boolean).length, 0)

  if (!a) return <EmptyState title={`No telemetry for ${regimeLabel(regime)}`} />

  return (
    <Panel
      title={vs ? `${regimeLabel(regime)} vs ${regimeLabel(vs)}` : `Replay · ${regimeLabel(regime)}`}
      subtitle={`Seed ${seed} · recorded telemetry, ${range[1] - range[0] + 1} ticks per regime. One clock drives every chart; drag on any chart to scrub.`}
      datasets={['telemetry_s1_seed3000', 's1_scenario_episodes']}
      n="one seed per regime (illustrative, not a sample)"
      csv={() => rows.filter((r) => r.regime === regime || r.regime === vs)}
      caveats={[
        ...(crashTicks === 0 ? ['The crash flag was never raised in this replay, so there is no crash shading.'] : []),
        'Bid and ask are mid ∓ spread/2; trades per tick are differences of the cumulative trade count.',
        ...entry.caveats,
      ]}
    >
      <div className="flex flex-col gap-3">
        <Transport clock={clock} shockTick={shockA && shockA.intensity > 0 ? shockA.tick : (shockB?.tick ?? null)} label="Replay" />
        <UrlTick clock={clock} onRest={onRest} />
        <TelemetryReadout clock={clock} views={views} />
        <div className={`grid gap-4 ${b ? 'lg:grid-cols-2' : 'xl:grid-cols-[1fr_20rem]'}`}>
          {views.map((v) => (
            <TelemetryCharts
              key={v.s.regime}
              v={v}
              clock={clock}
              snap={reduced}
              domains={domains}
              xDomain={xDomain}
              compact={!!b}
              imbalanceNote={imbalanceNote}
            />
          ))}
          {!b && (
            <div className="flex flex-col gap-2">
              <div className="rounded border border-dashed border-border px-3 py-3 text-2xs text-muted">
                <p className="text-xs text-text">Depth ladder L1–L5</p>
                <p>
                  Not recorded for this seed: the manifest lists <span className="num">{depthCols.join(', ')}</span> as unavailable. Seeds from the depth-snapshot
                  dataset show the ladder.
                </p>
              </div>
              <LiveEventLog clock={clock} events={events} unavailable={unavailable} />
            </div>
          )}
        </div>
        {b && <LiveEventLog clock={clock} events={events} unavailable={unavailable} />}
        {reduced && <p className="text-2xs text-faint">Reduced motion is on: the cursor snaps to recorded ticks and nothing animates between them.</p>}
      </div>
    </Panel>
  )
}

// ----------------------------------------------------------------------------- depth replay

/** Values held from each snapshot until the next, on every integer tick: the replay never interpolates. */
function held(frames: DepthFrame[], from: number, to: number, pick: (f: DepthFrame) => number | null) {
  const ticks: number[] = []
  const values: (number | null)[] = []
  for (let t = from; t <= to; t++) {
    const f = frameAtTick(frames, t)
    ticks.push(t)
    values.push(f ? pick(f) : null)
  }
  return { ticks, values }
}

function DepthReplay({
  rows,
  entry,
  seed,
  initialT,
  onRest,
}: {
  rows: DepthSnapshotRow[]
  entry: DatasetEntry
  seed: number
  initialT: number | null
  onRest: (t: number) => void
}) {
  const reduced = useReducedMotion()
  const frames = useMemo(() => depthFrames(rows, seed), [rows, seed])
  const meta = rows.find((r) => r.seed === seed)
  const shock = useMemo<Shock | null>(() => (meta ? { tick: meta.shock_tick, intensity: meta.intensity } : null), [meta])
  const from = Math.min(frames[0]?.tick ?? 0, shock?.tick ?? Infinity)
  const to = frames[frames.length - 1]?.tick ?? from
  const clock = useReplayClock(from, to, TICKS_PER_SECOND, initialT ?? from)

  const frameAt = useCallback((t: number) => frameAtTick(frames, t), [frames])
  const levels = Math.max(0, ...frames.map((f) => f.levels.length))
  const max = Math.max(1, ...frames.flatMap((f) => f.levels.flatMap((l) => [l.bid, l.ask])))
  const shockTick = shock?.tick ?? null
  const shockIntensity = shock?.intensity ?? 0

  const charts = useMemo(() => {
    const imb = held(frames, from, to, imbalance)
    const bid = held(frames, from, to, (f) => f.cumBid)
    const ask = held(frames, from, to, (f) => f.cumAsk)
    const markers: CanvasMarker[] = [
      ...(shockTick != null && shockIntensity > 0 ? [{ x: shockTick, label: `shock ×${fmtNum(shockIntensity, 1)}`, color: 'crisis' as const }] : []),
      ...frames.map((f) => ({ x: f.tick, label: stageLabel(f.stage), color: 'faint' as const })),
    ]
    return {
      ticks: imb.ticks,
      imbLines: [{ id: 'imb', label: 'Imbalance (bid − ask) / total', color: 'text', values: imb.values, format: fmtImb }] as CanvasLine[],
      depthLines: [
        { id: 'bid', label: 'Cumulative bid depth', color: 'bid', values: bid.values, format: fmtDepth },
        { id: 'ask', label: 'Cumulative ask depth', color: 'ask', values: ask.values, format: fmtDepth, dash: [5, 3] },
      ] as CanvasLine[],
      markers,
      xDomain: [from, to] as [number, number],
      imbDomain: [-1, 1] as [number, number],
      zero: [{ y: 0, label: 'balanced', color: 'faint' as const }],
    }
  }, [frames, from, to, shockTick, shockIntensity])
  const events = useMemo(() => depthEvents(frames, shock), [frames, shock])
  const unavailable = useMemo<Partial<Record<EventKind, string>>>(
    () => ({
      trade: 'Trades were not recorded in the depth snapshots.',
      crash: 'The depth snapshots carry no crash flag.',
      book: 'Best bid and ask were not recorded, so empty-book events cannot be detected.',
    }),
    [],
  )

  if (!frames.length) return <EmptyState title={`No depth snapshots for seed ${seed}`} />

  return (
    <Panel
      title={`Depth replay · ${meta ? regimeLabel(meta.regime) : ''}`}
      subtitle={`Seed ${seed} · ${frames.length} snapshots at t = ${frames.map((f) => f.tick).join(', ')}. Each snapshot is held until the next; nothing is interpolated.`}
      datasets={['depth_snapshots']}
      n="one episode"
      csv={() => rows.filter((r) => r.seed === seed)}
      caveats={[
        'Price, spread and trades were not recorded with these snapshots, so there is no mid-price chart for depth seeds.',
        'Withdrawals in the event log are net depth decreases between snapshots; individual cancellations were not logged.',
        ...entry.caveats,
      ]}
    >
      <div className="flex flex-col gap-3">
        <Transport clock={clock} shockTick={shockTick} label="Depth replay" />
        <UrlTick clock={clock} onRest={onRest} />
        <DepthReadout clock={clock} frameAt={frameAt} />
        <div className="grid gap-4 xl:grid-cols-[1fr_20rem]">
          <div className="flex min-w-0 flex-col gap-3">
            <CanvasLadder frameAt={frameAt} levels={levels} max={max} clock={clock} instant={reduced} />
            <div className="grid gap-2 sm:grid-cols-2">
              <CanvasSeries
                ticks={charts.ticks}
                lines={charts.depthLines}
                markers={charts.markers}
                clock={clock}
                snap
                xDomain={charts.xDomain}
                yFormat={fmtDepth}
                height={150}
                compact
                label="Cumulative bid and ask depth, held between snapshots"
              />
              <CanvasSeries
                ticks={charts.ticks}
                lines={charts.imbLines}
                markers={charts.markers}
                thresholds={charts.zero}
                clock={clock}
                snap
                xDomain={charts.xDomain}
                yDomain={charts.imbDomain}
                yFormat={fmtImb}
                height={150}
                compact
                label="Order imbalance, held between snapshots"
              />
            </div>
            <p className="rounded border border-dashed border-border px-3 py-2 text-2xs text-muted">
              Mid-price, spread and liquidity index were not recorded with these snapshots; pick the tick-telemetry seed for those.
            </p>
          </div>
          <LiveEventLog clock={clock} events={events} unavailable={unavailable} />
        </div>
        {reduced && <p className="text-2xs text-faint">Reduced motion is on: ladder bars jump between snapshots without animating.</p>}
      </div>
    </Panel>
  )
}

function DepthReadout({ clock, frameAt }: { clock: ReplayClock; frameAt: (t: number) => DepthFrame | null }) {
  const t = useClockTick(clock)
  const f = frameAt(t)
  const imb = f ? imbalance(f) : null
  return (
    <dl className="grid grid-cols-2 gap-px overflow-hidden rounded border border-border bg-border sm:grid-cols-5">
      <Stat label="Tick" value={t} />
      <Stat label="Showing snapshot" value={f ? `${stageLabel(f.stage)} (t=${f.tick})` : 'none yet'} />
      <Stat label="Cum. bid" value={f ? fmtInt(f.cumBid) : DASH} cls="text-bid" />
      <Stat label="Cum. ask" value={f ? fmtInt(f.cumAsk) : DASH} cls="text-ask" />
      <Stat label="Imbalance" value={imb == null ? DASH : fmtImb(imb)} />
    </dl>
  )
}

// ----------------------------------------------------------------------------- unrecorded seeds

function UnrecordedSeed({ seed, recorded }: { seed: number; recorded: { seed: number; kind: string }[] }) {
  const state = useDatasets('s1_scenario_episodes', 's2_mm_population_episodes', 's5_phase_transition_episodes')
  return (
    <Panel title={`Seed ${seed}`} datasets={['s1_scenario_episodes', 's2_mm_population_episodes', 's5_phase_transition_episodes']}>
      <div className="flex flex-col gap-4 text-xs">
        <EmptyState title={`Seed ${seed} has no tick-level recording`}>
          Only these seeds were recorded tick by tick:{' '}
          {recorded.map((r, i) => (
            <span key={r.seed}>
              {i > 0 && ', '}
              <Link className="num text-bid hover:underline" to={`/simulator${toSearch({ seed: r.seed })}`}>
                {r.seed}
              </Link>{' '}
              <span className="text-faint">({r.kind})</span>
            </span>
          ))}
          . The episode summary below is everything stored for this seed.
        </EmptyState>
        <Load state={state} rows={3}>
          {(sets) => {
            const eps: (SweepEpisode & { tier: string })[] = sets.flatMap((d) => d.rows.filter((e) => e.seed === seed).map((e) => ({ ...e, tier: d.entry.tier })))
            if (!eps.length) return <p className="text-muted">No episode-level record either: this seed only appears inside cell aggregates.</p>
            return (
              <ul className="flex flex-col divide-y divide-border rounded border border-border">
                {eps.map((e) => (
                  <li key={`${e.study}-${e.regime}-${e.n_mm}-${e.intensity}`} className="flex flex-wrap gap-x-4 gap-y-1 px-3 py-2">
                    <span className="text-text">
                      {e.study}
                      {e.tier !== 'primary' && <span className="ml-1 text-2xs text-faint">({e.tier})</span>}
                    </span>
                    <span>{regimeLabel(e.regime)}</span>
                    <span className="num text-muted">N_MM {e.n_mm}</span>
                    <span className="num text-muted">intensity {fmtNum(e.intensity, 1)}</span>
                    <span className={e.crashed ? 'text-crisis' : 'text-muted'}>{e.crashed ? '✕ collapsed' : '○ no collapse'}</span>
                    {e.max_drawdown != null && <span className="num text-muted">max DD {fmtPct(e.max_drawdown, 2)}</span>}
                    <span className="num text-muted">peak spread {fmtSpread(e.peak_spread)}</span>
                  </li>
                ))}
              </ul>
            )
          }}
        </Load>
      </div>
    </Panel>
  )
}

// ----------------------------------------------------------------------------- page

function SimulatorContent({
  tel,
  depth,
  manifest,
  s1,
}: {
  tel: { rows: TickTelemetry[]; entry: DatasetEntry }
  depth: { rows: DepthSnapshotRow[]; entry: DatasetEntry }
  manifest: Manifest
  s1: SweepEpisode[]
}) {
  const q = useQuery()
  const telSeed = tel.entry.seed_range?.min ?? null
  const depthSeeds = useMemo(() => [...new Set(depth.rows.map((r) => r.seed))].sort((a, b) => a - b), [depth.rows])
  const telRegimes = useMemo(() => REGIME_ORDER.filter((r) => tel.rows.some((x) => x.regime === r)), [tel.rows])
  const seed = q.shared.seed ?? telSeed ?? depthSeeds[0] ?? null
  const kind = seed != null && seed === telSeed ? 'telemetry' : seed != null && depthSeeds.includes(seed) ? 'depth' : 'none'
  const s1Setup = manifest.studies.find((s) => s.id === 'S1')

  const regime: Regime = (kind === 'telemetry' && q.shared.regime && telRegimes.includes(q.shared.regime) ? q.shared.regime : null) ??
    (kind === 'depth' ? (depth.rows.find((r) => r.seed === seed)?.regime ?? 'LIQUIDITY_FREEZE') : (telRegimes.find((r) => r !== 'BASELINE') ?? telRegimes[0]))
  const vsParam = q.get('vs')
  const vs = kind === 'telemetry' ? (telRegimes.find((r) => r === vsParam && r !== regime) ?? null) : null
  const tParam = q.get('t')
  const initialT = tParam != null && Number.isFinite(Number(tParam)) ? Number(tParam) : null

  const shockFor = useCallback(
    (r: Regime): Shock | null => {
      const ep = s1.find((e) => e.seed === telSeed && e.regime === r)
      return ep && s1Setup?.shock_tick != null ? { tick: s1Setup.shock_tick, intensity: ep.intensity } : null
    },
    [s1, telSeed, s1Setup],
  )
  const recording =
    kind === 'telemetry'
      ? { nmm: s1.find((e) => e.seed === seed && e.regime === regime)?.n_mm ?? null, intensity: shockFor(regime)?.intensity ?? null }
      : kind === 'depth'
        ? { nmm: null, intensity: depth.rows.find((r) => r.seed === seed)?.intensity ?? null }
        : null
  const mismatch =
    recording &&
    ((q.shared.nmm != null && recording.nmm != null && q.shared.nmm !== recording.nmm) ||
      (q.shared.intensity != null && recording.intensity != null && q.shared.intensity !== recording.intensity))

  const setParams = q.set
  const onRest = useCallback((t: number) => setParams({ t }), [setParams])
  const pickSeed = (s: number) => q.set({ seed: s, t: null, vs: null, nmm: null, intensity: null })
  const recorded = [
    ...(telSeed != null ? [{ seed: telSeed, kind: 'tick telemetry' }] : []),
    ...depthSeeds.map((s) => ({ seed: s, kind: 'depth snapshots' })),
  ]

  return (
    <div className="flex flex-col gap-4">
      <div className="flex flex-wrap items-end gap-3 rounded-panel border border-border bg-surface px-4 py-3">
        <label className="flex flex-col gap-1 text-2xs text-faint">
          Seed
          <select
            value={seed ?? ''}
            onChange={(e) => pickSeed(Number(e.target.value))}
            className="num rounded border border-border bg-raised px-2 py-1 text-xs text-text"
          >
            {telSeed != null && (
              <optgroup label="Tick telemetry (price, spread, liquidity)">
                <option value={telSeed}>{telSeed}</option>
              </optgroup>
            )}
            <optgroup label="Depth snapshots (L1–L5 ladder)">
              {depthSeeds.map((s) => (
                <option key={s} value={s}>
                  {s}
                </option>
              ))}
            </optgroup>
            {kind === 'none' && seed != null && (
              <optgroup label="Not recorded">
                <option value={seed}>{seed}</option>
              </optgroup>
            )}
          </select>
        </label>
        {kind === 'telemetry' && (
          <>
            <Segmented
              label="Regime"
              value={regime}
              onChange={(r) => q.set({ regime: r, vs: vs === r ? null : vs, intensity: shockFor(r)?.intensity ?? null, nmm: recording?.nmm ?? null })}
              options={telRegimes.map((r) => ({ value: r, label: regimeLabel(r) }))}
            />
            <label className="flex flex-col gap-1 text-2xs text-faint">
              Compare with
              <select
                value={vs ?? ''}
                onChange={(e) => q.set({ vs: e.target.value || null })}
                className="rounded border border-border bg-raised px-2 py-1 text-xs text-text"
              >
                <option value="">none</option>
                {telRegimes
                  .filter((r) => r !== regime)
                  .map((r) => (
                    <option key={r} value={r}>
                      {regimeLabel(r)}
                    </option>
                  ))}
              </select>
            </label>
          </>
        )}
        {kind === 'depth' && <p className="text-xs text-muted">Regime: {regimeLabel(regime)} (the only regime with depth snapshots)</p>}
        <p className="ml-auto max-w-sm text-2xs text-faint">
          Replay of stored recordings only; no live simulation. Selection, comparison and the paused tick are kept in the URL.
        </p>
      </div>

      {mismatch && (
        <p role="note" className="rounded border border-ask/50 bg-ask/5 px-3 py-2 text-xs text-text">
          The link asked for{q.shared.nmm != null && ` N_MM ${q.shared.nmm}`}
          {q.shared.intensity != null && ` intensity ${fmtNum(q.shared.intensity, 1)}`}, but seed {seed} was recorded at
          {recording?.nmm != null && ` N_MM ${recording.nmm}`}
          {recording?.intensity != null && ` intensity ${fmtNum(recording.intensity, 1)}`}. Showing the recording.
        </p>
      )}

      {kind === 'telemetry' && seed != null && (
        <TelemetryReplay
          key={`tel-${seed}`}
          rows={tel.rows}
          entry={tel.entry}
          seed={seed}
          regime={regime}
          vs={vs}
          shockFor={shockFor}
          initialT={initialT}
          onRest={onRest}
        />
      )}
      {kind === 'depth' && seed != null && (
        <DepthReplay key={`depth-${seed}`} rows={depth.rows} entry={depth.entry} seed={seed} initialT={initialT} onRest={onRest} />
      )}
      {kind === 'none' && seed != null && <UnrecordedSeed seed={seed} recorded={recorded} />}
      {seed == null && <EmptyState title="No recorded seeds in the dataset" />}
    </div>
  )
}

export default function Simulator() {
  const state = all(all(useDataset('telemetry_s1_seed3000'), useDataset('depth_snapshots')), all(useManifest(), useDataset('s1_scenario_episodes')))
  return (
    <div className="flex flex-col gap-6">
      <PageHeader eyebrow="Simulator" title="Recorded tick replay">
        Step through stored episodes tick by tick, or put two regimes side by side on one clock. This replays recorded data; it does not run
        the simulator.
      </PageHeader>
      <Load state={state} rows={8}>
        {([[tel, depth], [manifest, s1]]) => <SimulatorContent tel={tel} depth={depth} manifest={manifest} s1={s1.rows} />}
      </Load>
    </div>
  )
}
