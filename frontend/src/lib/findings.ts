/**
 * Landing-page findings and limitations, computed from the data layer. No result value is written
 * here as a literal: every number is read from a dataset, the manifest or the reconciliation report.
 */
import type { Token } from '../../tailwind.config'
import type { Evidence } from '../components/badges'
import type {
  ComputeBenchRow,
  DatasetEntry,
  DepthSnapshotRow,
  Manifest,
  ReconciliationReport,
  SweepCell,
  SweepEpisode,
} from '../data/schemas'
import { summariseDepth, stageLabel } from './depth'
import { fmtCI, fmtInt, fmtTimes, listJoin, regimeLabel } from './format'
import { wilsonInterval } from '../data/stats'

export interface Spark {
  values: number[]
  labels: string[]
  label: string
  format: (v: number) => string
  color: Token
  markMin?: boolean
}

export interface Finding {
  id: string
  topic: string
  headline: string
  body: string
  href: string
  evidence: Evidence
  caveat?: string
  spark?: Spark
  gpuRows?: ComputeBenchRow[]
}

export interface FindingInputs {
  manifest: Manifest
  report: ReconciliationReport
  s1Cells: SweepCell[]
  s1Episodes: SweepEpisode[]
  s2Cells: SweepCell[]
  s4Cells: SweepCell[]
  depth: DepthSnapshotRow[]
  compute: ComputeBenchRow[]
}

function entry(m: Manifest, id: string): DatasetEntry {
  const e = m.datasets.find((d) => d.id === id)
  if (!e) throw new Error(`dataset ${id} missing from manifest`)
  return e
}

export function reproduced(e: DatasetEntry): Evidence {
  const checks = e.cross_checks.filter((c) => c.passed).map((c) => `${c.check} (${c.path})`)
  return {
    kind: 'reproduced',
    detail: [`Read from ${e.source.path}`, ...checks].join('\n'),
  }
}

const kn = (c: { k: number; n: number }) => `${c.k}/${c.n}`

function crisisFinding({ manifest, s1Cells }: FindingInputs): Finding {
  const cells = [...s1Cells].sort((a, b) => b.collapse_prob - a.collapse_prob || a.regime.localeCompare(b.regime))
  const [top, second] = cells
  const none = cells.filter((c) => c.k === 0).map((c) => regimeLabel(c.regime).toLowerCase())
  const setup = manifest.studies.find((s) => s.id === 'S1')
  return {
    id: 'crisis',
    topic: 'Crisis regimes · S1',
    headline: `${regimeLabel(top.regime)} crashed ${kn(top)}`,
    body:
      `${regimeLabel(top.regime)} crashed in ${top.k} of ${top.n} matched-seed episodes (95% CI ${fmtCI(top.wilson_lo, top.wilson_hi)}), ` +
      `${regimeLabel(second.regime).toLowerCase()} in ${kn(second)} ${fmtCI(second.wilson_lo, second.wilson_hi)}.` +
      (none.length ? ` ${listJoin(none).replace(/^./, (c) => c.toUpperCase())} never crashed.` : ''),
    href: '/crisis#regimes',
    evidence: reproduced(entry(manifest, 's1_scenario_cells')),
    caveat: setup ? `Crash = ${setup.crash_definition}.` : undefined,
  }
}

function thresholdFinding({ manifest, s2Cells, s4Cells }: FindingInputs): Finding {
  const ss = s2Cells.filter((c) => c.regime === 'SELL_SHOCK').sort((a, b) => a.n_mm - b.n_mm)
  let ncrit: number | null = null
  for (let i = ss.length - 1; i >= 0 && ss[i].k === 0; i--) ncrit = ss[i].n_mm
  const first = ss[0]
  const zeroN = ss.find((c) => c.n_mm === ncrit)
  const headline =
    ncrit != null && ncrit > first.n_mm
      ? `Sell shock: ${kn(first)} at N=${first.n_mm}, 0/${zeroN?.n} from N=${ncrit}`
      : `Sell shock crash rate by market-maker count`
  const body =
    ncrit != null && ncrit > first.n_mm
      ? `With ${first.n_mm} market maker${first.n_mm === 1 ? '' : 's'}, a sell shock crashed ${first.k} of ${first.n} episodes ` +
        `(95% CI ${fmtCI(first.wilson_lo, first.wilson_hi)}); from N = ${ncrit} upward it crashed in none of ${zeroN?.n} at every level tested.`
      : `Sell-shock crash counts by N: ${ss.map((c) => `N=${c.n_mm} ${kn(c)}`).join(', ')}.`

  const s4 = s4Cells.filter((c) => c.regime === 'SELL_SHOCK')
  const s4MinN = Math.min(...s4.map((c) => c.n_mm))
  const s4At = s4.filter((c) => c.n_mm === s4MinN).sort((a, b) => a.intensity - b.intensity)
  const caveat = s4At.length
    ? `Phase 14 (S4, n = ${s4At[0].n} per cell) recorded ${s4At.map((c) => `${kn(c)} at intensity ${c.intensity}`).join(' and ')} ` +
      `for N = ${s4MinN}: the threshold depends on horizon, intensity and crash definition.`
    : undefined
  return {
    id: 'threshold',
    topic: 'Market-maker density · S2',
    headline,
    body,
    href: '/crisis#thresholds',
    evidence: reproduced(entry(manifest, 's2_mm_population_cells')),
    caveat,
    spark: {
      values: ss.map((c) => c.collapse_prob),
      labels: ss.map((c) => `N=${c.n_mm} · ${kn(c)}`),
      label: 'Sell-shock crash probability by market-maker count',
      format: (v) => v.toFixed(2),
      color: 'crisis',
    },
  }
}

function recoveryFinding({ manifest, s1Episodes }: FindingInputs): Finding {
  const crashed = s1Episodes.filter((e) => e.crashed)
  const censored = crashed.filter((e) => e.right_censored)
  const recovered = crashed.filter((e) => e.recovered && !e.right_censored)
  const other = crashed.length - censored.length - recovered.length
  const ticks = recovered.map((e) => e.recovery_ticks).filter((t): t is number => t != null)
  const maxTicks = ticks.length ? Math.max(...ticks) : null
  const e = entry(manifest, 's1_scenario_cells')
  return {
    id: 'recovery',
    topic: 'Recovery · S1',
    headline: `${censored.length} of ${crashed.length} crashes never recovered`,
    body:
      `Across all S1 regimes ${crashed.length} episodes crashed: ${censored.length} were still unrecovered when observation ended ` +
      `(right-censored) and ${recovered.length} recovered` +
      (maxTicks != null ? ` within ${fmtInt(maxTicks)} tick${maxTicks === 1 ? '' : 's'}` : '') +
      (other > 0 ? `; ${other} have no recovery outcome` : '') +
      '.',
    href: '/recovery#outcomes',
    evidence: reproduced(entry(manifest, 's1_scenario_episodes')),
    caveat: e.caveats.find((c) => /censored/i.test(c)),
  }
}

function depthFinding({ manifest, depth }: FindingInputs): Finding {
  const sum = summariseDepth(depth)
  const top = (s: (typeof sum.stages)[number]) => s.levels[s.levels.length - 1].cumTotal
  const first = sum.stages[0]
  const min = sum.stages.reduce((a, b) => (top(b) < top(a) ? b : a))
  const drop = top(first) > 0 ? (1 - top(min) / top(first)) * 100 : 0
  const e = entry(manifest, 'depth_snapshots')
  return {
    id: 'depth',
    topic: 'Order-book depth',
    headline: `Depth falls ${drop.toFixed(0)}% from ${stageLabel(first.stage)} to ${stageLabel(min.stage)}`,
    body:
      `Median cumulative depth over L1–L${sum.maxLevel} drops from ${fmtInt(Math.round(top(first)))} at "${stageLabel(first.stage)}" ` +
      `(t=${first.tick}) to ${fmtInt(Math.round(top(min)))} at "${stageLabel(min.stage)}" (t=${min.tick}) across ${sum.episodes} episodes.` +
      (min.stage === 'recovery' ? ' The stage labelled "recovery" is the thinnest book of all.' : ''),
    href: '/recovery#depth',
    evidence: reproduced(e),
    caveat: e.title,
    spark: {
      values: sum.stages.map(top),
      labels: sum.stages.map((s) => `${stageLabel(s.stage)} (t=${s.tick})`),
      label: `Median cumulative depth L1–L${sum.maxLevel} by lifecycle stage`,
      format: (v) => fmtInt(Math.round(v)),
      color: 'bid',
      markMin: true,
    },
  }
}

function computeFinding({ manifest, compute }: FindingInputs): Finding {
  const rows = [...compute].sort((a, b) => a.num_agents - b.num_agents)
  const speeds = rows.map((r) => r.speedup)
  const lo = Math.min(...speeds)
  const hi = Math.max(...speeds)
  const modes = [...new Set(rows.map((r) => r.gpu_execution_mode))]
  const devices = [...new Set(rows.map((r) => r.gpu_device))]
  const e = entry(manifest, 'compute_bench_phase7')
  return {
    id: 'compute',
    topic: 'Compute · Phase 7',
    headline: `"GPU" path: ${fmtTimes(lo)} to ${fmtTimes(hi)} of CPU speed`,
    body:
      `Across ${listJoin(rows.map((r) => fmtInt(r.num_agents)))} agents the tensor backend's speedup over the CPU path ranged from ` +
      `${fmtTimes(lo)} to ${fmtTimes(hi)}. It executed as ${listJoin(modes)} on ${listJoin(devices)}` +
      (rows.some((r) => r.cuda_available) ? '.' : ', with CUDA unavailable, so none of this is a GPU result.'),
    href: '/more?tab=scale',
    evidence: reproduced(e),
    caveat: e.caveats.find((c) => /one run/i.test(c)),
    gpuRows: rows,
    spark: {
      values: speeds,
      labels: rows.map((r) => `${fmtInt(r.num_agents)} agents`),
      label: 'Tensor-backend speedup over CPU by agent count',
      format: (v) => fmtTimes(v),
      color: 'ask',
    },
  }
}

function integrityFinding({ manifest, report }: FindingInputs): Finding {
  const c = report.counts
  const total = report.facts.length
  return {
    id: 'integrity',
    topic: 'Data integrity',
    headline: `${c.discrepancy} of ${total} documented facts disagree with the data`,
    body:
      `Ingest checked ${total} facts stated in ${report.documents_scanned.length} documents against the raw files: ` +
      `${c.discrepancy} disagree, ${c.consistent} agree and ${c.unverified} have no data to check against.`,
    href: '/more?tab=integrity',
    evidence: {
      kind: 'reproduced',
      detail: `Compared at ingest (${manifest.generator}, ${report.generated_at}); every claim cites file and line.`,
    },
  }
}

function documentedFinding({ report }: FindingInputs): Finding | null {
  const facts = report.facts.filter((f) => f.status === 'unverified')
  const fact = facts[0]
  const claim = fact?.observations.find((o) => o.role === 'claim')
  if (!fact || !claim) return null
  return {
    id: 'documented',
    topic: 'Throughput claims',
    headline: `README: ${claim.display}`,
    body:
      `${fact.claim}. No data file in the repository records this figure, so it cannot be reproduced` +
      (facts.length > 1 ? `; ${facts.length - 1} other figure${facts.length > 2 ? 's are' : ' is'} in the same position.` : '.'),
    href: '/more?tab=scale',
    evidence: { kind: 'documented', path: claim.source.path, line: claim.source.line, excerpt: claim.source.excerpt },
  }
}

export function buildFindings(input: FindingInputs): Finding[] {
  return [
    crisisFinding(input),
    thresholdFinding(input),
    recoveryFinding(input),
    depthFinding(input),
    computeFinding(input),
    integrityFinding(input),
    documentedFinding(input),
  ].filter((f): f is Finding => f != null)
}

export interface Limitation {
  id: string
  title: string
  body: string
  evidence: Evidence
  gpuRows?: ComputeBenchRow[]
}

/** The loopback restriction has no data file; it is cited from the validation report. */
export const LOOPBACK_SOURCE = {
  path: 'INDEPENDENT_VALIDATION_REPORT.md',
  line: 122,
  excerpt: 'The test suite verified distributed execution over TCP sockets bound to `127.0.0.1`.',
}

export function buildLimitations({ manifest, compute }: Pick<FindingInputs, 'manifest' | 'compute'>): Limitation[] {
  const hw = entry(manifest, 'scaling_phase13')
  const hardware = hw.caveats.find((c) => /^hardware recorded/i.test(c))
  const local = entry(manifest, 'scaling_milestone3').caveats.find((c) => /one machine/i.test(c))
  const gpu = entry(manifest, 'compute_bench_phase7')
  const notes = [...new Set(compute.map((r) => r.note))]

  const small = manifest.studies
    .map((s) => ({ s, n: Math.min(...s.episodes_per_cell) }))
    .filter(({ n }) => n < 30)
    .sort((a, b) => a.n - b.n)
  const minN = small[0]?.n
  const [lo, hi] = minN ? wilsonInterval(1, minN) : [0, 0]

  return [
    {
      id: 'single-machine',
      title: 'Single machine',
      body: [
        'The only hardware environment recorded in the data is one workstation.',
        hardware ? `${hardware}.` : '',
        local ? `${local}.` : '',
      ]
        .filter(Boolean)
        .join(' '),
      evidence: reproduced(hw),
    },
    {
      id: 'cpu-tensor',
      title: 'Tensor backend ran on CPU',
      body: `The "GPU" backend never touched a GPU: ${notes.join(' ')}`,
      evidence: reproduced(gpu),
      gpuRows: compute,
    },
    {
      id: 'loopback',
      title: 'Loopback-only distributed tests',
      body:
        'Distributed execution was only tested over TCP on 127.0.0.1 within the same machine. No multi-host run exists, ' +
        'and no data file records a distributed run.',
      evidence: { kind: 'documented', ...LOOPBACK_SOURCE },
    },
    {
      id: 'small-n',
      title: 'Small n per sweep cell',
      body: small.length
        ? `${listJoin(small.map(({ s, n }) => `${s.id} uses n = ${n}`))} episodes per cell. At n = ${minN}, a single crash ` +
          `gives a 95% Wilson interval of ${fmtCI(lo, hi)}, so neighbouring cells rarely differ significantly.`
        : 'All studies use at least 30 episodes per cell.',
      evidence: {
        kind: 'reproduced',
        detail: `Episodes per cell from the generating scripts (manifest.studies): ${manifest.studies
          .map((s) => `${s.id} ${s.episodes_per_cell.join('/')}`)
          .join(', ')}`,
      },
    },
  ]
}
