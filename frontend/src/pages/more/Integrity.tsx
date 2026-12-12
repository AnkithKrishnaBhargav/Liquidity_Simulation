import { useMemo, useState } from 'react'
import { EvidenceBadge, SetupCard } from '../../components/badges'
import { DataTable, Segmented } from '../../components/controls'
import { Panel } from '../../components/Panel'
import { EmptyState, Load } from '../../components/states'
import type { Fact, Manifest, ReconciliationReport } from '../../data/schemas'
import { all, useManifest, useReconciliation } from '../../data/useData'
import { fmtInt, fmtShortSha } from '../../lib/format'

const STATUS_MARK: Record<Fact['status'], { mark: string; cls: string; label: string }> = {
  discrepancy: { mark: '✕', cls: 'text-crisis', label: 'Discrepancy' },
  consistent: { mark: '✓', cls: 'text-bid', label: 'Consistent' },
  unverified: { mark: '?', cls: 'text-ask', label: 'No data' },
  extraction_failed: { mark: '!', cls: 'text-crisis', label: 'Locator failed' },
}

const PAGE = 25

/** Copy-ready commands from EXPERIMENTS.md §3. Kept as data so the Integrity tab stays honest about the source. */
const REPRODUCE: { title: string; command: string; note: string }[] = [
  {
    title: 'Master regression battery',
    command: 'python -m pytest tests/ -v',
    note: 'C++ matching engine, C-API, compute backends, network protocols, recovery analyser, econometrics.',
  },
  {
    title: 'GPU & compute benchmarks (Phase 7)',
    command: 'python python/compute/benchmarks.py',
    note: 'Outputs research/results/gpu_acceleration_results.json (ingested as compute_bench_phase7).',
  },
  {
    title: 'Population scaling (Phase 9)',
    command: 'python python/population/scaling_study.py',
    note: 'Outputs research/results/scalability_results.* (ingested as scaling_phase9).',
  },
  {
    title: 'Systematic liquidity collapse (Phase 10)',
    command: 'python python/scenarios/systematic_crisis_research.py',
    note: '200 factorial episodes; ingested as s3_systematic_crisis_cells.',
  },
  {
    title: 'Master research dashboard (Phase 11)',
    command: 'python python/visualization/generate_master_dashboard.py',
    note: 'HTML dashboards under research/figures/.',
  },
  {
    title: 'Regenerate frontend data contract',
    command: 'python -m api.ingest',
    note: 'Rewrites frontend/public/data/*.json, manifest.json and reconciliation.json.',
  },
  {
    title: 'Verify dataset hashes',
    command: 'npm run verify-data',
    note: 'Rehashes every dataset under frontend/public/data against manifest.json output_sha256.',
  },
]

function FactRow({ f }: { f: Fact }) {
  const s = STATUS_MARK[f.status]
  const refs = f.observations.filter((o) => o.role === 'reference')
  const claims = f.observations.filter((o) => o.role === 'claim')
  return (
    <li className="grid gap-2 border-b border-border py-3 md:grid-cols-[9rem_1fr]">
      <div className="flex flex-col gap-1">
        <span className={`text-xs font-medium ${s.cls}`}>
          <span aria-hidden className="mr-1.5">
            {s.mark}
          </span>
          {s.label}
        </span>
        <span className="text-2xs text-faint">{f.topic.replace(/_/g, ' ')}</span>
        {f.inconsistency_ref && <span className="num text-2xs text-faint">{f.inconsistency_ref}</span>}
      </div>
      <div className="flex min-w-0 flex-col gap-1.5">
        <p className="text-xs text-text">{f.claim}</p>
        <dl className="grid grid-cols-[auto_auto_1fr] gap-x-3 gap-y-1 text-2xs">
          {[...refs, ...claims].map((o, i) => (
            <div key={i} className="contents">
              <dt className={o.role === 'reference' ? 'text-bid' : 'text-muted'}>{o.role === 'reference' ? 'Data' : 'Document'}</dt>
              <dd className="num text-text">
                {o.display}
                {o.role === 'claim' && o.agrees === false && <span className="ml-1 text-crisis">≠</span>}
                {o.role === 'claim' && o.agrees === true && <span className="ml-1 text-bid">=</span>}
              </dd>
              <dd className="min-w-0 truncate text-faint" title={o.source.excerpt ?? o.source.locator}>
                <code className="num">
                  {o.source.path}
                  {o.source.line ? `:${o.source.line}` : ''}
                </code>
              </dd>
            </div>
          ))}
        </dl>
      </div>
    </li>
  )
}

function FactList({ report }: { report: ReconciliationReport }) {
  const topics = Object.keys(report.counts_by_topic)
  const [topic, setTopic] = useState<string>('all')
  const [status, setStatus] = useState<Fact['status'] | 'all'>('discrepancy')
  const [limit, setLimit] = useState(PAGE)
  const facts = report.facts.filter((f) => (topic === 'all' || f.topic === topic) && (status === 'all' || f.status === status))
  return (
    <Panel
      title="Reconciliation board"
      subtitle={`Every fact ingest extracted from ${report.documents_scanned.length} documents, with the data value it was checked against and the exact source line.`}
      datasets={[]}
      n={`${report.facts.length} facts, generated ${report.generated_at}`}
      badges={<EvidenceBadge evidence={{ kind: 'reproduced', detail: 'reconciliation.json produced by api/reconciliation.py' }} />}
      csv={() =>
        facts.flatMap((f) =>
          f.observations.map((o) => ({
            fact: f.id,
            topic: f.topic,
            status: f.status,
            role: o.role,
            value: o.display,
            agrees: o.agrees,
            path: o.source.path,
            line: o.source.line,
          })),
        )
      }
    >
      <div className="mb-3 flex flex-wrap gap-2">
        <Segmented
          label="Status"
          value={status}
          onChange={(v) => {
            setStatus(v)
            setLimit(PAGE)
          }}
          options={[
            { value: 'all', label: 'All' },
            ...(Object.keys(STATUS_MARK) as Fact['status'][]).map((k) => ({ value: k, label: `${STATUS_MARK[k].label} (${report.counts[k]})` })),
          ]}
        />
        <Segmented
          label="Topic"
          value={topic}
          onChange={(v) => {
            setTopic(v)
            setLimit(PAGE)
          }}
          options={[{ value: 'all', label: 'All topics' }, ...topics.map((t) => ({ value: t, label: t.replace(/_/g, ' ') }))]}
        />
      </div>
      {facts.length ? (
        <>
          <ul>
            {facts.slice(0, limit).map((f) => (
              <FactRow key={f.id} f={f} />
            ))}
          </ul>
          {facts.length > limit && (
            <button
              type="button"
              onClick={() => setLimit((l) => l + PAGE * 2)}
              className="mt-3 rounded border border-border px-3 py-1 text-xs text-muted hover:bg-raised hover:text-text"
            >
              Show more ({facts.length - limit} remaining)
            </button>
          )}
        </>
      ) : (
        <EmptyState title="No facts match these filters" />
      )}
    </Panel>
  )
}

function ProvenanceTable({ manifest }: { manifest: Manifest }) {
  const rows = useMemo(
    () =>
      [...manifest.datasets].sort((a, b) => a.id.localeCompare(b.id)).map((d) => ({
        id: d.id,
        title: d.title,
        tier: d.tier,
        study: d.study ?? '—',
        rows: d.row_count,
        path: d.path,
        sha: d.output_sha256,
        source: d.source.path,
        sourceSha: d.source.sha256,
        script: d.generating_script ?? '—',
        commit: d.git_commit.value,
        generated: d.generated_at.value,
        generatedSrc: d.generated_at.source,
      })),
    [manifest],
  )
  return (
    <Panel
      title="Dataset provenance"
      subtitle={`Contract ${manifest.contract_version} · repo ${fmtShortSha(manifest.repo_commit)}${manifest.repo_dirty ? ' (dirty)' : ''} · generated ${manifest.generated_at}`}
      datasets={[]}
      n={`${manifest.datasets.length} datasets`}
      badges={<EvidenceBadge evidence={{ kind: 'reproduced', detail: 'manifest.json written by api/ingest.py' }} />}
      csv={() => rows}
    >
      <DataTable
        caption="Provenance of every exported dataset"
        rows={rows}
        rowKey={(r) => r.id}
        columns={[
          { key: 'id', header: 'Dataset', cell: (r) => <code className="num text-2xs">{r.id}</code> },
          {
            key: 'tier',
            header: 'Tier',
            cell: (r) => (r.tier === 'primary' ? r.tier : <span className="text-ask">{r.tier}</span>),
          },
          { key: 'study', header: 'Study', cell: (r) => r.study },
          { key: 'n', header: 'Rows', numeric: true, cell: (r) => fmtInt(r.rows) },
          {
            key: 'sha',
            header: 'output_sha256',
            cell: (r) => (
              <code className="num text-2xs" title={r.sha}>
                {r.sha.slice(0, 12)}…
              </code>
            ),
          },
          {
            key: 'src',
            header: 'Source file',
            cell: (r) => (
              <code className="num break-all text-2xs" title={`sha256 ${r.sourceSha}`}>
                {r.source}
              </code>
            ),
          },
          {
            key: 'script',
            header: 'Generating script',
            cell: (r) => <code className="num break-all text-2xs">{r.script}</code>,
          },
        ]}
      />
      <p className="mt-2 text-2xs text-muted">
        Run <code className="num">npm run verify-data</code> to rehash every <code className="num">path</code> and compare it to{' '}
        <code className="num">output_sha256</code>.
      </p>
    </Panel>
  )
}

function ReproducePanel() {
  const [copied, setCopied] = useState<string | null>(null)
  const copy = async (cmd: string) => {
    try {
      await navigator.clipboard.writeText(cmd)
      setCopied(cmd)
      setTimeout(() => setCopied(null), 1500)
    } catch {
      /* clipboard may be denied; the pre is still selectable */
    }
  }
  return (
    <Panel
      title="Reproduce commands"
      subtitle="Copy-ready commands from EXPERIMENTS.md §3, plus the ingest and hash-verify steps used by this UI."
      datasets={[]}
      badges={<EvidenceBadge evidence={{ kind: 'documented', path: 'EXPERIMENTS.md', line: 29, label: 'From EXPERIMENTS.md' }} />}
    >
      <ul className="flex flex-col gap-3">
        {REPRODUCE.map((r) => (
          <li key={r.command} className="rounded border border-border px-3 py-2">
            <div className="mb-1 flex flex-wrap items-center justify-between gap-2">
              <p className="text-xs font-medium text-text">{r.title}</p>
              <button
                type="button"
                onClick={() => copy(r.command)}
                className="rounded border border-border px-2 py-0.5 text-2xs text-muted hover:bg-raised hover:text-text"
              >
                {copied === r.command ? 'Copied' : 'Copy'}
              </button>
            </div>
            <pre className="num overflow-x-auto rounded bg-raised px-2 py-1.5 text-2xs text-bid">{r.command}</pre>
            <p className="mt-1 text-2xs text-muted">{r.note}</p>
          </li>
        ))}
      </ul>
    </Panel>
  )
}

export function IntegrityTab() {
  const state = all(useReconciliation(), useManifest())
  return (
    <Load state={state} rows={6}>
      {([report, manifest]) => (
        <div className="flex flex-col gap-6">
          <ProvenanceTable manifest={manifest} />
          <Panel
            title="Reconciliation summary"
            subtitle="How many documented facts agree with the raw data, by topic."
            datasets={[]}
            csv={() => Object.entries(report.counts_by_topic).map(([topic, c]) => ({ topic, ...c }))}
          >
            <DataTable
              caption="Reconciliation counts by topic"
              rows={Object.entries(report.counts_by_topic)}
              rowKey={([t]) => t}
              columns={[
                { key: 't', header: 'Topic', cell: ([t]) => t.replace(/_/g, ' ') },
                { key: 'd', header: '✕ Discrepancy', numeric: true, cell: ([, c]) => c.discrepancy },
                { key: 'c', header: '✓ Consistent', numeric: true, cell: ([, c]) => c.consistent },
                { key: 'u', header: '? No data', numeric: true, cell: ([, c]) => c.unverified },
                { key: 'f', header: '! Locator failed', numeric: true, cell: ([, c]) => c.extraction_failed },
              ]}
            />
          </Panel>
          <FactList report={report} />
          <ReproducePanel />
          <Panel title="Study setups" subtitle="Transcribed from the generating scripts; ingest fails if a script stops matching." datasets={[]}>
            <div className="grid gap-3 md:grid-cols-2 xl:grid-cols-3">
              {manifest.studies.map((s) => (
                <SetupCard key={s.id} study={s} />
              ))}
            </div>
          </Panel>
          <Panel title="Raw files not exported" subtitle="Files in the scanned result folders that no dataset uses, and why." datasets={[]} csv={() => manifest.unexported_sources}>
            <DataTable
              caption="Unexported raw files"
              rows={manifest.unexported_sources}
              rowKey={(u) => u.path}
              columns={[
                { key: 'p', header: 'File', cell: (u) => <code className="num break-all text-2xs">{u.path}</code> },
                { key: 'r', header: 'Reason', cell: (u) => u.reason },
              ]}
            />
          </Panel>
        </div>
      )}
    </Load>
  )
}
