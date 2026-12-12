import { useState } from 'react'
import { LineWithBand } from '../../charts/LineWithBand'
import { EmulatedGpuBadge, EvidenceBadge, LoopbackBanner } from '../../components/badges'
import { DataTable } from '../../components/controls'
import { Panel } from '../../components/Panel'
import { EmptyState, Load } from '../../components/states'
import type { ComputeBenchRow, ExecutionModeRow, FeasibilityRow, ScalingRow } from '../../data/schemas'
import { useDatasets, useReconciliation } from '../../data/useData'
import { fmtAuto, fmtInt, fmtNum, fmtTimes } from '../../lib/format'

const TENSOR_BANNER =
  'Tensor backend ran as CPU emulation, no CUDA used. gpu_* columns were produced with execution mode cpu_tensor_emulated on device "cpu".'

const ARCH: { id: string; label: string; path: string; blurb: string; x: number; y: number }[] = [
  { id: 'coord', label: 'Coordinator', path: 'python/distributed/coordinator.py', blurb: 'Authoritative tick loop; fans out observations and collects actions.', x: 18, y: 22 },
  { id: 'sched', label: 'Scheduler', path: 'python/distributed/scheduler.py', blurb: 'Deterministic priority-queue event ordering inside the coordinator.', x: 50, y: 10 },
  { id: 'worker', label: 'Workers', path: 'python/network/remote_worker.py', blurb: 'Local processes (or remote over loopback TCP) that run agent policies.', x: 82, y: 22 },
  { id: 'cabi', label: 'C ABI', path: 'include/bindings/lob_c_api.h', blurb: 'ctypes / C API bridge into the C++ matching engine.', x: 32, y: 68 },
  { id: 'lob', label: 'LOB', path: 'src/core/OrderBook.cpp', blurb: 'Price-time priority limit order book and trade engine.', x: 68, y: 68 },
]
const ARCH_EDGES: [string, string][] = [
  ['coord', 'sched'],
  ['coord', 'worker'],
  ['coord', 'cabi'],
  ['cabi', 'lob'],
  ['worker', 'coord'],
]

function TensorBanner() {
  return (
    <div role="note" className="flex gap-2 rounded-panel border border-ask/40 bg-ask/5 px-3 py-2 text-xs text-text">
      <span aria-hidden className="text-ask">
        ⚠
      </span>
      <span>
        <strong className="font-medium">Tensor backend ran as CPU emulation, no CUDA used.</strong> {TENSOR_BANNER.replace(/^Tensor backend ran as CPU emulation, no CUDA used\.\s*/, '')}
      </span>
    </div>
  )
}

function ComputePanel() {
  const state = useDatasets('compute_bench_phase7')
  return (
    <Load state={state} empty={([d]) => !d.rows.length && 'No compute benchmark rows'}>
      {([{ rows, entry }]) => {
        const sorted = [...rows].sort((a, b) => a.num_agents - b.num_agents)
        return (
          <Panel
            title="CPU vs tensor backend (Phase 7)"
            subtitle="Decision-kernel throughput. Every row reports total decisions, wall time and per-iteration latency together."
            datasets={['compute_bench_phase7']}
            n="one run per population size"
            badges={
              <>
                <EmulatedGpuBadge rows={rows} />
                <EvidenceBadge evidence={{ kind: 'reproduced', detail: 'compute_bench_phase7.json from python/compute/benchmarks.py' }} />
              </>
            }
            csv={() => rows}
            caveats={entry.caveats}
          >
            <div className="flex flex-col gap-3">
              <TensorBanner />
              <DataTable
                caption="Phase 7 compute benchmark"
                rows={sorted}
                rowKey={(r) => String(r.num_agents)}
                columns={[
                  { key: 'a', header: 'Agents', numeric: true, cell: (r) => fmtInt(r.num_agents) },
                  { key: 'td', header: 'Total decisions', numeric: true, cell: (r: ComputeBenchRow) => fmtInt(r.total_decisions) },
                  { key: 'ct', header: 'CPU time (s)', numeric: true, cell: (r) => fmtNum(r.cpu_runtime_sec, 5) },
                  { key: 'cl', header: 'CPU latency / iter (ms)', numeric: true, cell: (r) => fmtNum(r.cpu_latency_ms, 3) },
                  { key: 'cd', header: 'CPU decisions/s', numeric: true, cell: (r) => fmtAuto(r.cpu_decisions_per_sec) },
                  { key: 'gt', header: 'Tensor time (s)', numeric: true, cell: (r) => fmtNum(r.gpu_runtime_sec, 5) },
                  { key: 'gl', header: 'Tensor latency / iter (ms)', numeric: true, cell: (r) => fmtNum(r.gpu_latency_ms, 3) },
                  { key: 'gd', header: 'Tensor decisions/s', numeric: true, cell: (r) => fmtAuto(r.gpu_decisions_per_sec) },
                  { key: 's', header: 'Speedup', numeric: true, cell: (r) => fmtTimes(r.speedup) },
                ]}
              />
            </div>
          </Panel>
        )
      }}
    </Load>
  )
}

function configNote(r: ScalingRow) {
  return `${r.num_ticks} ticks · ${r.num_workers} worker${r.num_workers === 1 ? '' : 's'}${r.memory_mb != null ? ` · ${fmtNum(r.memory_mb, 0)} MB` : ''}`
}

function ThroughputPanel() {
  const state = useDatasets('scaling_phase9', 'scaling_phase13', 'scaling_milestone3')
  return (
    <Load state={state} empty={(sets) => sets.every((s) => !s.rows.length) && 'No scaling rows'}>
      {([p9, p13, m3]) => {
        const single = m3.rows.filter((r) => r.num_workers === 1)
        const multi = [...m3.rows].sort((a, b) => a.population_size - b.population_size || a.num_workers - b.num_workers)
        return (
          <>
            <Panel
              title="Matching-engine throughput by population"
              subtitle="Orders per second, single process. Phase 9 is a 10-tick run; Phase 13 is a 15-tick run — compare shapes, not levels."
              datasets={['scaling_phase9', 'scaling_phase13', 'scaling_milestone3']}
              n="one run per population size"
              badges={<EvidenceBadge evidence={{ kind: 'reproduced', detail: 'scaling_phase9 / scaling_phase13 / scaling_milestone3 JSON exports.' }} />}
              csv={() => [...p9.rows, ...p13.rows, ...single]}
              caveats={[...p13.entry.caveats.filter((c) => !/^hardware/i.test(c))]}
            >
              <div className="flex flex-col gap-3">
                <p className="text-2xs text-muted">
                  Configs: Phase 9 — {configNote(p9.rows[0])}; Phase 13 — {configNote(p13.rows[0])}; Milestone 3 (1 worker) —{' '}
                  {configNote(single[0] ?? p9.rows[0])}.
                </p>
                <LineWithBand
                  xType="log"
                  series={[
                    {
                      id: 'p9',
                      label: `Phase 9 (${p9.rows[0]?.num_ticks}-tick runs)`,
                      color: 'bid',
                      points: p9.rows.map((r) => ({ x: r.population_size, y: r.orders_per_sec, note: configNote(r) })),
                    },
                    {
                      id: 'p13',
                      label: `Phase 13 (${p13.rows[0]?.num_ticks}-tick runs)`,
                      color: 'ask',
                      dash: '4 3',
                      points: p13.rows.map((r) => ({ x: r.population_size, y: r.orders_per_sec, note: configNote(r) })),
                    },
                    {
                      id: 'm3',
                      label: `Milestone 3, 1 worker (${single[0]?.num_ticks}-tick runs)`,
                      color: 'muted',
                      dash: '1 3',
                      points: single.map((r) => ({ x: r.population_size, y: r.orders_per_sec, note: configNote(r) })),
                    },
                  ]}
                  label="Orders per second against agent population on a log scale for three benchmark studies"
                  xLabel="Agents (log scale)"
                  yLabel="Orders / s"
                  xFormat={(x) => fmtInt(x)}
                  yFormat={(v) => fmtAuto(v, 3)}
                />
                <DataTable
                  caption="Engine scaling runs with wall time"
                  rows={[...p9.rows, ...p13.rows, ...single].sort((a, b) => a.population_size - b.population_size || a.num_ticks - b.num_ticks)}
                  rowKey={(r) => `${r.study}-${r.population_size}-${r.num_ticks}`}
                  columns={[
                    { key: 's', header: 'Study', cell: (r) => r.study },
                    { key: 'a', header: 'Agents', numeric: true, cell: (r) => fmtInt(r.population_size) },
                    { key: 't', header: 'Ticks', numeric: true, cell: (r) => r.num_ticks },
                    { key: 'sim', header: 'Sim time (s)', numeric: true, cell: (r) => fmtNum(r.sim_runtime_sec, 4) },
                    { key: 'tot', header: 'Total time (s)', numeric: true, cell: (r) => (r.total_runtime_sec == null ? '—' : fmtNum(r.total_runtime_sec, 4)) },
                    { key: 'o', header: 'Orders', numeric: true, cell: (r) => (r.orders == null ? '—' : fmtInt(r.orders)) },
                    { key: 'ops', header: 'Orders/s', numeric: true, cell: (r) => fmtAuto(r.orders_per_sec) },
                    {
                      key: 'lat',
                      header: 'Per-tick latency (ms)',
                      numeric: true,
                      title: 'sim_runtime_sec / num_ticks',
                      cell: (r) => fmtNum((r.sim_runtime_sec / Math.max(1, r.num_ticks)) * 1000, 2),
                    },
                  ]}
                />
              </div>
            </Panel>
            <Panel
              title="Multi-worker runs (Milestone 3)"
              subtitle="Speedup as reported (simulation time only) next to speedup on total runtime, which includes inter-process communication."
              datasets={['scaling_milestone3']}
              n="one run per configuration"
              badges={<EvidenceBadge evidence={{ kind: 'reproduced', detail: 'scaling_milestone3.json' }} />}
              csv={() => multi}
              caveats={m3.entry.caveats}
            >
              <div className="flex flex-col gap-3">
                <LoopbackBanner />
                <DataTable
                  caption="Milestone 3 worker scaling"
                  rows={multi}
                  rowKey={(r) => `${r.population_size}-${r.num_workers}`}
                  columns={[
                    { key: 'a', header: 'Agents', numeric: true, cell: (r) => fmtInt(r.population_size) },
                    { key: 'w', header: 'Workers', numeric: true, cell: (r) => r.num_workers },
                    { key: 'sim', header: 'Sim time (s)', numeric: true, cell: (r) => fmtNum(r.sim_runtime_sec, 4) },
                    { key: 'tot', header: 'Total time (s)', numeric: true, cell: (r) => (r.total_runtime_sec == null ? '—' : fmtNum(r.total_runtime_sec, 4)) },
                    { key: 'o', header: 'Orders/s', numeric: true, cell: (r) => fmtAuto(r.orders_per_sec) },
                    { key: 'sr', header: 'Speedup (reported)', numeric: true, cell: (r) => fmtTimes(r.speedup_reported) },
                    { key: 'st', header: 'Speedup (total runtime)', numeric: true, cell: (r) => fmtTimes(r.speedup_total_runtime) },
                    { key: 'c', header: 'Comm. overhead', numeric: true, cell: (r) => (r.comm_overhead_ms == null ? '—' : `${fmtNum(r.comm_overhead_ms, 1)} ms`) },
                  ]}
                />
              </div>
            </Panel>
          </>
        )
      }}
    </Load>
  )
}

function ExecutionPanel() {
  const state = useDatasets('execution_modes_phase13')
  return (
    <Load state={state} empty={([d]) => !d.rows.length && 'No execution-mode rows'}>
      {([{ rows, entry }]) => {
        const sorted = [...rows] as ExecutionModeRow[]
        return (
          <Panel
            title="Execution modes: single process, multiprocessing, batch"
            subtitle="Wall time, matched orders and throughput. Batch mode processes a different workload, so its speedup is not comparable."
            datasets={['execution_modes_phase13']}
            n="one run per mode"
            badges={<EvidenceBadge evidence={{ kind: 'reproduced', detail: 'execution_modes_phase13.json' }} />}
            csv={() => rows}
            caveats={entry.caveats}
          >
            <div className="flex flex-col gap-3">
              <LoopbackBanner />
              <LineWithBand
                variant="points"
                xType="category"
                xCategories={sorted.map((r) => r.label)}
                series={[
                  {
                    id: 'ops',
                    label: 'Orders / s',
                    color: 'bid',
                    points: sorted.map((r, i) => ({
                      x: i,
                      y: r.orders_per_sec,
                      note: `${fmtInt(r.orders_matched)} orders in ${fmtNum(r.runtime_sec, 3)} s`,
                    })),
                  },
                ]}
                label="Orders per second by execution mode"
                xLabel="Mode"
                yLabel="Orders / s"
                yFormat={(v) => fmtAuto(v, 3)}
              />
              <DataTable
                caption="Execution mode comparison"
                rows={sorted}
                rowKey={(r) => r.mode}
                columns={[
                  { key: 'm', header: 'Mode', cell: (r) => r.label },
                  { key: 'w', header: 'Workers', numeric: true, cell: (r) => r.workers },
                  { key: 't', header: 'Total time (s)', numeric: true, cell: (r) => fmtNum(r.runtime_sec, 4) },
                  { key: 'o', header: 'Orders matched', numeric: true, cell: (r) => fmtInt(r.orders_matched) },
                  { key: 'ops', header: 'Orders/s', numeric: true, cell: (r) => fmtAuto(r.orders_per_sec) },
                  {
                    key: 'lat',
                    header: 'Per-order latency (µs)',
                    numeric: true,
                    cell: (r) => fmtNum((r.runtime_sec / Math.max(1, r.orders_matched)) * 1e6, 2),
                  },
                  {
                    key: 's',
                    header: 'Speedup',
                    numeric: true,
                    cell: (r) => (r.same_workload_as_baseline ? fmtTimes(r.speedup_reported) : <span className="text-ask">not comparable</span>),
                  },
                  {
                    key: 'e',
                    header: 'Efficiency',
                    numeric: true,
                    cell: (r) => (r.efficiency_valid ? fmtNum(r.efficiency_reported, 2) : <span className="text-ask">invalid</span>),
                  },
                ]}
              />
            </div>
          </Panel>
        )
      }}
    </Load>
  )
}

function FeasibilityPanel() {
  const state = useDatasets('feasibility_1m_phase13')
  return (
    <Load state={state} empty={([d]) => !d.rows.length && 'No feasibility rows'}>
      {([{ rows, entry }]) => {
        const r = rows[0] as FeasibilityRow
        return (
          <Panel
            title="One-million-agent feasibility"
            subtitle="Decision kernel and buffer allocation only. Generated orders were not matched through the C++ book."
            datasets={['feasibility_1m_phase13']}
            n="one micro-benchmark"
            badges={<EvidenceBadge evidence={{ kind: 'reproduced', detail: 'feasibility_1m_phase13.json' }} />}
            csv={() => rows}
            caveats={[...entry.caveats, 'Engine wall time for a full 1M-agent matched tick is a projection, not a measured run.']}
          >
            <div className="flex flex-col gap-3">
              <TensorBanner />
              <dl className="grid gap-px overflow-hidden rounded border border-border bg-border sm:grid-cols-2 lg:grid-cols-4">
                {[
                  ['Agents', fmtInt(r.agents)],
                  ['Allocation time', `${fmtNum(r.allocation_time_sec * 1000, 2)} ms`],
                  ['Decision kernel time', `${fmtNum(r.decision_time_sec * 1000, 2)} ms`],
                  ['Decisions / s', fmtAuto(r.decisions_per_sec)],
                  ['Orders generated', fmtInt(r.orders_generated)],
                  ['Buffer memory', `${fmtNum(r.buffer_memory_mb, 2)} MB`],
                  ['Feasible?', r.feasible ? 'yes' : 'no'],
                  ['Engine time (matched)', 'projection — not measured'],
                ].map(([k, v]) => (
                  <div key={k} className="bg-surface px-3 py-2">
                    <dt className="text-2xs text-faint">{k}</dt>
                    <dd className={`num text-sm ${k.startsWith('Engine') ? 'text-ask' : 'text-text'}`}>{v}</dd>
                  </div>
                ))}
              </dl>
              <p className="text-xs text-muted">{r.recommendation}</p>
            </div>
          </Panel>
        )
      }}
    </Load>
  )
}

function ArchitectureDiagram() {
  const [active, setActive] = useState<string>('coord')
  const node = ARCH.find((n) => n.id === active) ?? ARCH[0]
  const pos = Object.fromEntries(ARCH.map((n) => [n.id, n]))
  return (
    <Panel
      title="Runtime architecture"
      subtitle="Click a box to see the module path. Distributed pieces were validated over loopback on one machine."
      datasets={['scaling_milestone3', 'execution_modes_phase13']}
      badges={<EvidenceBadge evidence={{ kind: 'reproduced', detail: 'Module paths from the repository layout.' }} />}
    >
      <div className="flex flex-col gap-3">
        <LoopbackBanner />
        <div className="grid gap-4 lg:grid-cols-[1.4fr_1fr]">
          <svg viewBox="0 0 100 90" role="img" aria-label="Architecture: coordinator, scheduler, workers, C ABI, limit order book" className="w-full rounded border border-border bg-raised/40">
            {ARCH_EDGES.map(([a, b]) => {
              const A = pos[a]
              const B = pos[b]
              return <line key={`${a}-${b}`} x1={A.x} y1={A.y} x2={B.x} y2={B.y} stroke="var(--tok-border)" strokeWidth={0.4} />
            })}
            {ARCH.map((n) => {
              const on = n.id === active
              return (
                <g key={n.id} role="button" tabIndex={0} aria-pressed={on} aria-label={`${n.label}: ${n.path}`} className="cursor-pointer" onClick={() => setActive(n.id)} onKeyDown={(e) => (e.key === 'Enter' || e.key === ' ') && (e.preventDefault(), setActive(n.id))}>
                  <rect
                    x={n.x - 12}
                    y={n.y - 6}
                    width={24}
                    height={12}
                    rx={1.2}
                    fill={on ? 'var(--tok-bid)' : 'var(--tok-surface)'}
                    stroke={on ? 'var(--tok-bid)' : 'var(--tok-border)'}
                    strokeWidth={0.4}
                    opacity={on ? 0.95 : 1}
                  />
                  <text x={n.x} y={n.y + 1.2} textAnchor="middle" fontSize={3.2} fill={on ? 'var(--tok-surface)' : 'var(--tok-text)'} style={{ fontFamily: 'ui-sans-serif, system-ui' }}>
                    {n.label}
                  </text>
                </g>
              )
            })}
          </svg>
          <div className="rounded border border-border px-3 py-3 text-xs">
            <p className="text-sm font-medium text-text">{node.label}</p>
            <p className="mt-1 text-muted">{node.blurb}</p>
            <p className="mt-3 text-2xs text-faint">Module path</p>
            <code className="num break-all text-bid">{node.path}</code>
            {node.id === 'cabi' && (
              <p className="mt-2 text-2xs text-muted">
                Implementation: <code className="num">src/bindings/lob_c_api.cpp</code>
              </p>
            )}
            {node.id === 'lob' && (
              <p className="mt-2 text-2xs text-muted">
                Header: <code className="num">include/core/OrderBook.hpp</code>
              </p>
            )}
            {node.id === 'coord' && (
              <p className="mt-2 text-2xs text-muted">
                Network variant: <code className="num">python/network/distributed_coordinator.py</code>
              </p>
            )}
          </div>
        </div>
      </div>
    </Panel>
  )
}

function DocumentedThroughput() {
  const state = useReconciliation()
  return (
    <Load state={state}>
      {(report) => {
        const facts = report.facts.filter((f) => f.status === 'unverified' && f.topic === 'throughput')
        return (
          <Panel title="Throughput figures without data" subtitle="Stated in project documents; no data file records them, so they cannot be reproduced." datasets={['scaling_phase13']}>
            {facts.length ? (
              <ul className="flex flex-col divide-y divide-border">
                {facts.map((f) => {
                  const claims = f.observations.filter((o) => o.role === 'claim')
                  return claims.map((c, i) => (
                    <li key={`${f.id}-${i}`} className="flex flex-wrap items-center justify-between gap-2 py-2 text-xs">
                      <span className="text-muted">{f.claim}</span>
                      <span className="flex items-center gap-2">
                        <span className="num text-text">{c.display}</span>
                        <EvidenceBadge evidence={{ kind: 'documented', path: c.source.path, line: c.source.line, excerpt: c.source.excerpt }} />
                      </span>
                    </li>
                  ))
                })}
              </ul>
            ) : (
              <EmptyState title="Every throughput figure in the documents has a data file behind it" />
            )}
          </Panel>
        )
      }}
    </Load>
  )
}

export function ScaleTab() {
  return (
    <div className="flex flex-col gap-6">
      <ComputePanel />
      <ThroughputPanel />
      <ExecutionPanel />
      <FeasibilityPanel />
      <ArchitectureDiagram />
      <DocumentedThroughput />
    </div>
  )
}
