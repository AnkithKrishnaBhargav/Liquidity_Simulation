import { useMemo } from 'react'
import { Link } from 'react-router'
import { Sparkline } from '../charts/Sparkline'
import { EmulatedGpuBadge, EvidenceBadge } from '../components/badges'
import { OrderBookHero } from '../components/OrderBookHero'
import { Load } from '../components/states'
import { all, useDatasets, useManifest, useReconciliation } from '../data/useData'
import { buildFindings, buildLimitations, type Finding, type Limitation } from '../lib/findings'
import { fmtInt } from '../lib/format'

const QUESTION_SOURCE = 'SYSTEMIC_LIQUIDITY_COLLAPSE_STUDY.md'

function FindingCard({ f }: { f: Finding }) {
  return (
    <article className="group flex min-w-0 flex-col gap-2 rounded-panel border border-border bg-surface p-4 transition-colors hover:border-faint">
      <p className="text-2xs uppercase tracking-wider text-faint">{f.topic}</p>
      <h3 className="text-sm font-semibold leading-snug text-text">
        <Link to={f.href} className="after:absolute after:inset-0">
          {f.headline}
        </Link>
      </h3>
      <p className="text-xs leading-relaxed text-muted">{f.body}</p>
      {f.spark && (
        <div className="relative z-10 mt-1">
          <Sparkline {...f.spark} />
        </div>
      )}
      <div className="relative z-10 mt-auto flex flex-wrap items-center gap-1.5 pt-1">
        <EvidenceBadge evidence={f.evidence} />
        {f.gpuRows && <EmulatedGpuBadge rows={f.gpuRows} />}
      </div>
      {f.caveat && (
        <p className="flex gap-1.5 text-2xs leading-relaxed text-faint">
          <span aria-hidden className="text-ask">
            △
          </span>
          {f.caveat}
        </p>
      )}
      <span aria-hidden className="text-2xs text-bid">
        Open view →
      </span>
    </article>
  )
}

function LimitationItem({ l }: { l: Limitation }) {
  return (
    <li className="flex flex-col gap-1.5 border-t border-border py-4">
      <div className="flex flex-wrap items-center gap-2">
        <h3 className="text-sm font-semibold text-text">{l.title}</h3>
        <EvidenceBadge evidence={l.evidence} />
        {l.gpuRows && <EmulatedGpuBadge rows={l.gpuRows} />}
      </div>
      <p className="text-xs leading-relaxed text-muted">{l.body}</p>
      {l.evidence.kind === 'documented' && (
        <p className="text-2xs text-faint">
          Source: <code className="num">{l.evidence.path}{l.evidence.line ? `:${l.evidence.line}` : ''}</code>
        </p>
      )}
    </li>
  )
}

export default function Landing() {
  const manifest = useManifest()
  const report = useReconciliation()
  const data = useDatasets(
    's1_scenario_cells',
    's1_scenario_episodes',
    's2_mm_population_cells',
    's4_systemic_collapse_cells',
    'depth_snapshots',
    'compute_bench_phase7',
  )
  const state = all(all(manifest, report), data)

  return (
    <Load
      state={state}
      rows={6}
      loadingLabel="Loading datasets"
      empty={([, sets]) => {
        const emptySet = sets.find((s) => s.rows.length === 0)
        return emptySet ? `Dataset ${emptySet.entry.id} has no rows` : false
      }}
    >
      {([[m, r], [s1Cells, s1Episodes, s2Cells, s4Cells, depth, compute]]) => (
        <LandingContent
          inputs={{
            manifest: m,
            report: r,
            s1Cells: s1Cells.rows,
            s1Episodes: s1Episodes.rows,
            s2Cells: s2Cells.rows,
            s4Cells: s4Cells.rows,
            depth: depth.rows,
            compute: compute.rows,
          }}
          depthEntry={depth.entry}
        />
      )}
    </Load>
  )
}

function LandingContent({
  inputs,
  depthEntry,
}: {
  inputs: Parameters<typeof buildFindings>[0]
  depthEntry: Parameters<typeof OrderBookHero>[0]['entry']
}) {
  const findings = useMemo(() => buildFindings(inputs), [inputs])
  const limitations = useMemo(() => buildLimitations(inputs), [inputs])
  const { manifest, report } = inputs
  const episodes = manifest.datasets
    .filter((d) => d.row_schema === 'SweepEpisode' || d.row_schema === 'PPOEpisode')
    .filter((d) => d.tier === 'primary')
    .reduce((sum, d) => sum + d.row_count, 0)

  return (
    <div className="flex flex-col gap-12">
      <section aria-labelledby="question" className="grid items-center gap-8 lg:grid-cols-[1.1fr_1fr]">
        <div className="flex flex-col gap-4">
          <p className="text-2xs uppercase tracking-widest text-faint">Agent-based limit-order-book crisis experiments</p>
          <h1 id="question" className="text-2xl font-semibold leading-tight tracking-tight text-text lg:text-3xl">
            Does adding market makers keep an order book liquid through a shock, or does liquidity still collapse?
          </h1>
          <p className="max-w-xl text-sm leading-relaxed text-muted">
            Every number on this site is computed in your browser from {manifest.datasets.length} validated datasets, including{' '}
            <span className="num text-text">{fmtInt(episodes)}</span> primary-tier simulated episodes. Where a project document states
            something different, the raw data wins and the difference is listed under{' '}
            <Link to="/more?tab=integrity" className="text-bid underline-offset-2 hover:underline">
              Integrity
            </Link>{' '}
            (<span className="num">{report.counts.discrepancy}</span> so far).
          </p>
          <p className="text-2xs text-faint">
            Question paraphrased from the central research question in <code className="num">{QUESTION_SOURCE}</code>.
          </p>
        </div>
        <OrderBookHero rows={inputs.depth} entry={depthEntry} />
      </section>

      <section aria-labelledby="findings">
        <div className="mb-3 flex flex-wrap items-baseline justify-between gap-2">
          <h2 id="findings" className="text-sm font-semibold uppercase tracking-wider text-muted">
            Key findings
          </h2>
          <p className="flex flex-wrap items-center gap-2 text-2xs text-faint">
            Evidence:
            <EvidenceBadge evidence={{ kind: 'reproduced', detail: 'Recomputed from a raw data file' }} />
            <EvidenceBadge evidence={{ kind: 'documented', path: 'project documents', line: null }} />
          </p>
        </div>
        <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
          {findings.map((f) => (
            <div key={f.id} className="relative flex">
              <FindingCard f={f} />
            </div>
          ))}
        </div>
      </section>

      <section aria-labelledby="limitations" className="max-w-4xl">
        <h2 id="limitations" className="mb-1 text-sm font-semibold uppercase tracking-wider text-muted">
          Limitations
        </h2>
        <p className="mb-2 text-xs text-faint">Read these before citing any number above.</p>
        <ul className="grid gap-x-8 md:grid-cols-2">
          {limitations.map((l) => (
            <LimitationItem key={l.id} l={l} />
          ))}
        </ul>
      </section>
    </div>
  )
}
