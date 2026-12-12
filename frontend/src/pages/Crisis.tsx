import { Link } from 'react-router'
import { HeatLegend, Heatmap } from '../charts/Heatmap'
import { LineWithBand } from '../charts/LineWithBand'
import { SetupCard } from '../components/badges'
import { DataTable, Segmented } from '../components/controls'
import { Drawer } from '../components/Drawer'
import { PageHeader } from '../components/PageHeader'
import { Panel } from '../components/Panel'
import { EmptyState, Load } from '../components/states'
import type { DatasetId } from '../data/registry'
import type { Fact, Manifest, Regime, Study, SweepCell, SweepEpisode } from '../data/schemas'
import { all, useDataset, useDatasets, useManifest, useReconciliation } from '../data/useData'
import { DASH, fmtCI, fmtInt, fmtNum, fmtPct, fmtProb, fmtSpread, listJoin, REGIME_ORDER, regimeLabel } from '../lib/format'
import { toSearch, useQuery } from '../lib/query'
import { differingSettings, documentedCells, identicalAblations, intervalsOverlap, upticks, type SettingField } from '../lib/sweep'

/** Cells with fewer episodes than this are hatched and tagged. */
const LOW_N = 10

type CellDataset = Extract<DatasetId, 's2_mm_population_cells' | 's3_systematic_crisis_cells' | 's4_systemic_collapse_cells' | 's5_phase_transition_cells'>
type EpisodeDataset = Extract<DatasetId, 's2_mm_population_episodes' | 's5_phase_transition_episodes'>

const GRID_STUDIES: { study: Study; id: CellDataset; episodes: EpisodeDataset | null }[] = [
  { study: 'S2', id: 's2_mm_population_cells', episodes: 's2_mm_population_episodes' },
  { study: 'S3', id: 's3_systematic_crisis_cells', episodes: null },
  { study: 'S4', id: 's4_systemic_collapse_cells', episodes: null },
  { study: 'S5', id: 's5_phase_transition_cells', episodes: 's5_phase_transition_episodes' },
]
const DEFAULT_STUDY: Study = 'S4'

const pct0 = (p: number) => fmtPct(p * 100, 0)

const SETTING_LABEL: Record<SettingField, string> = {
  n_mm: 'market makers',
  n_institutional: 'institutional sellers',
  n_momentum: 'momentum traders',
}

/** First N_MM (ascending) with collapse probability <= 0.10: the Phase 10 rule behind "N_crit". */
function criticalN(cells: SweepCell[]): number | null {
  return [...cells].sort((a, b) => a.n_mm - b.n_mm).find((c) => c.collapse_prob <= 0.1)?.n_mm ?? null
}

function claimsOf(fact: Fact | undefined) {
  return fact?.observations.filter((o) => o.role === 'claim') ?? []
}

function SourceRef({ path, line }: { path: string; line: number | null }) {
  return (
    <code className="num text-2xs text-faint">
      {path}
      {line ? `:${line}` : ''}
    </code>
  )
}

// ----------------------------------------------------------------------------- phase heatmaps

function PhaseSection() {
  const q = useQuery()
  const study = (GRID_STUDIES.find((s) => s.study === q.get('study'))?.study ?? DEFAULT_STUDY) as Study
  const cur = GRID_STUDIES.find((s) => s.study === study) ?? GRID_STUDIES[0]
  const state = all(all(useDataset(cur.id), useManifest()), useReconciliation())

  return (
    <Load state={state} rows={8} empty={([[d]]) => !d.rows.length && `No cells in ${cur.id}`}>
      {([[{ rows, entry }, manifest], report]) => {
        const intensities = [...new Set(rows.map((r) => r.intensity))].sort((a, b) => a - b)
        const nmms = [...new Set(rows.map((r) => r.n_mm))].sort((a, b) => b - a)
        const regimes = REGIME_ORDER.filter((r) => rows.some((c) => c.regime === r))
        const find = (regime: Regime, n_mm: number, intensity: number) =>
          rows.find((c) => c.regime === regime && c.n_mm === n_mm && c.intensity === intensity) ?? null
        const minN = Math.min(...rows.map((c) => c.n))
        const lowN = rows.filter((c) => c.n < LOW_N).length

        const documented = Object.values(
          Object.fromEntries(
            regimes.flatMap((r) => intensities.map((i) => [`${r}|${i}`, { r, i, d: documentedCells(report.facts, study, r, i) }])),
          ),
        ).find((x) => x.d.length)
        const firstCrash = REGIME_ORDER.find((r) => rows.some((c) => c.regime === r && c.k > 0)) ?? regimes[0]
        const pRegime = q.shared.regime && regimes.includes(q.shared.regime) ? q.shared.regime : (documented?.r ?? firstCrash)
        const regimeInts = intensities.filter((i) => rows.some((c) => c.regime === pRegime && c.intensity === i))
        const pIntensity =
          q.shared.intensity != null && regimeInts.includes(q.shared.intensity) ? q.shared.intensity : (documented?.r === pRegime ? documented.i : regimeInts[regimeInts.length - 1])
        const drawerCell = q.get('cell') === 'open' && q.shared.nmm != null ? find(pRegime, q.shared.nmm, pIntensity) : null

        return (
          <>
            <Panel
              title="Phase-transition map: collapse probability by intensity and market-maker count"
              subtitle="One panel per regime. Each cell prints crashes / episodes; click a cell for its seeds."
              datasets={[cur.id]}
              n={`${minN === Math.max(...rows.map((c) => c.n)) ? minN : `${minN}–${Math.max(...rows.map((c) => c.n))}`} episodes per cell`}
              minN={minN}
              csv={() => rows}
              caveats={[
                ...(lowN ? [`${lowN} of ${rows.length} cells have n < ${LOW_N}; they are hatched and tagged "low n".`] : []),
                ...(entry.tier !== 'primary' ? [`${entry.tier} tier: shown here only for the threshold comparison.`] : []),
                ...entry.caveats,
              ]}
              actions={
                <Segmented
                  label="Study"
                  value={study}
                  onChange={(s) => q.set({ study: s, cell: null })}
                  options={GRID_STUDIES.map((s) => ({ value: s.study, label: s.study }))}
                />
              }
            >
              <div className="flex flex-col gap-4">
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <HeatLegend label="P(collapse)" hatchLabel={lowN ? `n < ${LOW_N} (low n)` : undefined} />
                  <span className="text-2xs text-faint">
                    {entry.title}
                    {entry.tier !== 'primary' && <span className="ml-2 rounded-sm border border-dashed border-faint px-1">{entry.tier}</span>}
                  </span>
                </div>
                <div className="grid gap-x-6 gap-y-4 sm:grid-cols-2 xl:grid-cols-3">
                  {regimes.map((regime) => (
                    <figure key={regime} className="m-0">
                      <figcaption className={`mb-1 text-xs ${regime === pRegime ? 'text-text' : 'text-muted'}`}>{regimeLabel(regime)}</figcaption>
                      <Heatmap
                        rows={nmms.map((n) => ({ key: String(n), label: String(n) }))}
                        cols={intensities.map((i) => ({ key: String(i), label: fmtNum(i, 1) }))}
                        cell={(row, col) => {
                          const c = find(regime, Number(row.key), Number(col.key))
                          if (!c) return null
                          return {
                            value: c.collapse_prob,
                            text: `${c.k}/${c.n}`,
                            flagged: c.n < LOW_N,
                            tag: c.n < LOW_N ? 'low n' : undefined,
                            detail: [
                              ['n', fmtInt(c.n)],
                              ['P(collapse)', fmtProb(c.collapse_prob)],
                              ['Wilson 95% CI', fmtCI(c.wilson_lo, c.wilson_hi)],
                              ...(c.peak_spread_sentinel ? ([['Peak spread', 'book emptied in ≥1 episode']] as [string, string][]) : []),
                            ],
                          }
                        }}
                        label={`${study} ${regimeLabel(regime)}: collapse counts by shock intensity (columns) and market-maker count (rows)`}
                        xLabel="Intensity"
                        yLabel="N_MM"
                        legendLabel="P(collapse)"
                        rowHeight={nmms.length > 6 ? 24 : 28}
                        marginLeft={34}
                        showLegend={false}
                        selected={regime === pRegime && q.shared.nmm != null ? { row: String(q.shared.nmm), col: String(pIntensity) } : null}
                        onSelect={(row, col) => q.set({ study, regime, nmm: Number(row.key), intensity: Number(col.key), cell: 'open' })}
                      />
                    </figure>
                  ))}
                </div>
              </div>
            </Panel>

            <DensityPanel
              study={study}
              id={cur.id}
              rows={rows}
              regime={pRegime}
              intensity={pIntensity}
              regimes={regimes}
              intensities={regimeInts}
              facts={report.facts}
              onChange={(patch) => q.set(patch)}
            />

            <Drawer
              open={drawerCell != null}
              title={drawerCell ? `${study} · ${regimeLabel(drawerCell.regime)} · N_MM ${drawerCell.n_mm} · intensity ${fmtNum(drawerCell.intensity, 1)}` : ''}
              subtitle={
                drawerCell && (
                  <span className="num">
                    {drawerCell.k}/{drawerCell.n} collapsed · Wilson 95% {fmtCI(drawerCell.wilson_lo, drawerCell.wilson_hi)}
                    {drawerCell.n < LOW_N && <span className="ml-2 text-ask">low n</span>}
                  </span>
                )
              }
              onClose={() => q.set({ cell: null })}
            >
              {drawerCell && <SeedDrawer cell={drawerCell} episodes={cur.episodes} cellsId={cur.id} manifest={manifest} />}
            </Drawer>
          </>
        )
      }}
    </Load>
  )
}

function replayLink(c: SweepCell, seed: number) {
  return `/simulator${toSearch({ regime: c.regime, seed, nmm: c.n_mm, intensity: c.intensity })}`
}

function recordedReplays(m: Manifest): string {
  const parts = m.datasets
    .filter((d) => d.tier === 'primary' && (d.row_schema === 'TickTelemetry' || d.row_schema === 'DepthSnapshotRow') && d.seed_range)
    .map((d) => {
      const s = d.seed_range!
      return `${s.min === s.max ? `seed ${s.min}` : `seeds ${s.min}–${s.max}`} (${d.row_schema === 'TickTelemetry' ? 'tick telemetry' : 'depth snapshots'})`
    })
  return listJoin(parts)
}

function SeedDrawer({ cell, episodes, cellsId, manifest }: { cell: SweepCell; episodes: EpisodeDataset | null; cellsId: CellDataset; manifest: Manifest }) {
  const entry = manifest.datasets.find((d) => d.id === cellsId)
  return (
    <div className="flex flex-col gap-3 text-xs">
      <p className="rounded border border-border bg-raised/50 px-3 py-2 text-2xs text-muted">
        Tick-level recordings exist only for {recordedReplays(manifest)}. Other seeds open the simulator with their episode summary and no replay.
      </p>
      {episodes ? (
        <EpisodeSeeds cell={cell} id={episodes} />
      ) : (
        <EmptyState title="Per-cell seeds were not recorded for this study">
          {entry?.seed_range ? (
            <>
              The study used seeds <span className="num">{entry.seed_range.min}–{entry.seed_range.max}</span> across all cells (source:{' '}
              <span className="num">{entry.seed_range.source}</span>), but no episode-level file maps them to cells, so none can be listed or replayed.
            </>
          ) : (
            'No seed information is available.'
          )}
        </EmptyState>
      )}
    </div>
  )
}

function EpisodeSeeds({ cell, id }: { cell: SweepCell; id: EpisodeDataset }) {
  const state = useDataset(id)
  return (
    <Load state={state} rows={6}>
      {({ rows, entry }) => {
        const eps: SweepEpisode[] = rows
          .filter((e) => e.regime === cell.regime && e.n_mm === cell.n_mm && e.intensity === cell.intensity)
          .sort((a, b) => a.seed - b.seed)
        if (!eps.length) return <EmptyState title="No episodes recorded for this cell" />
        return (
          <>
            <p className="text-2xs text-faint">
              {eps.length} episodes from <span className="num">{entry.source.path}</span>
              {entry.tier !== 'primary' && ` (${entry.tier} tier)`}
            </p>
            <ul className="flex flex-col divide-y divide-border rounded border border-border">
              {eps.map((e) => (
                <li key={e.seed} className="flex items-center gap-3 px-3 py-2">
                  <span className="num w-14 text-text">{e.seed}</span>
                  <span className={`w-20 ${e.crashed ? 'text-crisis' : 'text-muted'}`}>{e.crashed ? '✕ collapsed' : '○ no collapse'}</span>
                  <span className="num flex-1 text-2xs text-muted">
                    {e.max_drawdown != null && `DD ${fmtPct(e.max_drawdown, 1)} · `}
                    peak spread {fmtSpread(e.peak_spread)}
                    {e.crashed &&
                      ` · ${e.right_censored ? 'never recovered (censored)' : e.recovered ? `recovered in ${fmtNum(e.recovery_ticks, 0)} ticks` : e.recovered === false ? 'not recovered' : 'recovery not recorded'}`}
                  </span>
                  <Link to={replayLink(cell, e.seed)} className="shrink-0 text-2xs text-bid hover:underline">
                    Replay in simulator →
                  </Link>
                </li>
              ))}
            </ul>
          </>
        )
      }}
    </Load>
  )
}

// ----------------------------------------------------------------------------- MM density curve

function DensityPanel({
  study,
  id,
  rows,
  regime,
  intensity,
  regimes,
  intensities,
  facts,
  onChange,
}: {
  study: Study
  id: CellDataset
  rows: SweepCell[]
  regime: Regime
  intensity: number
  regimes: Regime[]
  intensities: number[]
  facts: Fact[]
  onChange: (patch: Record<string, string | number | null>) => void
}) {
  const cells = rows.filter((c) => c.regime === regime && c.intensity === intensity).sort((a, b) => a.n_mm - b.n_mm)
  const ups = upticks(cells)
  const docs = documentedCells(facts, study, regime, intensity)
  const docN = new Set(docs.map((d) => d.n_mm))
  const docUps = ups.filter((u) => docN.has(u.from.n_mm) && docN.has(u.to.n_mm))
  const minN = cells.length ? Math.min(...cells.map((c) => c.n)) : 0

  return (
    <Panel
      title="Market-maker density curve"
      subtitle={`${study} · ${regimeLabel(regime)} · intensity ${fmtNum(intensity, 1)}: collapse probability against N_MM with Wilson 95% intervals.`}
      datasets={[id]}
      n={`${minN} episodes per point`}
      minN={minN}
      csv={() => cells}
      actions={
        <div className="flex flex-wrap gap-2">
          <Segmented label="Regime" value={regime} onChange={(r) => onChange({ regime: r, cell: null })} options={regimes.map((r) => ({ value: r, label: regimeLabel(r) }))} />
          {intensities.length > 1 && (
            <Segmented label="Intensity" value={intensity} onChange={(i) => onChange({ intensity: i, cell: null })} options={intensities.map((i) => ({ value: i, label: fmtNum(i, 1) }))} />
          )}
        </div>
      }
    >
      {cells.length ? (
        <div className="grid gap-5 lg:grid-cols-[1.5fr_1fr]">
          <LineWithBand
            variant="points"
            xType="category"
            series={[
              {
                id: 'p',
                label: 'P(collapse)',
                color: 'crisis',
                points: cells.map((c) => ({ x: c.n_mm, y: c.collapse_prob, lo: c.wilson_lo, hi: c.wilson_hi, note: `${c.k} of ${c.n}` })),
              },
            ]}
            highlights={docUps.map((u) => ({ x0: u.from.n_mm, x1: u.to.n_mm, label: `${pct0(u.from.collapse_prob)} → ${pct0(u.to.collapse_prob)}` }))}
            label={`Collapse probability against market-maker count for ${regimeLabel(regime)} at intensity ${intensity}, with Wilson 95% intervals`}
            xLabel="Market makers (N_MM)"
            yLabel="P(collapse)"
            yDomain={[0, 1]}
            yFormat={(v) => v.toFixed(1)}
            bandLabel="Wilson 95% CI"
            height={260}
          />
          <div className="flex flex-col gap-3 text-xs">
            {ups.length === 0 ? (
              <p className="text-muted">Collapse probability never rises with more market makers in this slice.</p>
            ) : (
              <>
                <p className="text-muted">
                  Non-monotonic: collapse probability rises with more market makers at {ups.length} step{ups.length === 1 ? '' : 's'}.
                </p>
                <ul className="flex flex-col gap-2">
                  {ups.map((u) => {
                    const isDoc = docUps.includes(u)
                    return (
                      <li key={u.from.n_mm} className={`rounded border px-3 py-2 ${isDoc ? 'border-crisis/50 bg-crisis/5' : 'border-border'}`}>
                        <p className="num text-text">
                          N={u.from.n_mm}: {pct0(u.from.collapse_prob)} <span className="text-faint">{fmtCI(u.from.wilson_lo, u.from.wilson_hi)}</span> → N=
                          {u.to.n_mm}: {pct0(u.to.collapse_prob)} <span className="text-faint">{fmtCI(u.to.wilson_lo, u.to.wilson_hi)}</span>
                        </p>
                        <p className={u.overlap ? 'text-ask' : 'text-text'}>
                          {u.overlap
                            ? 'The Wilson 95% intervals overlap, so this rise is suggestive, not proven.'
                            : 'The Wilson 95% intervals do not overlap.'}
                        </p>
                        {isDoc &&
                          docs
                            .filter((d) => d.n_mm === u.from.n_mm || d.n_mm === u.to.n_mm)
                            .flatMap((d) => claimsOf(d.fact))
                            .map((o, k) => (
                              <p key={k} className="mt-1 text-2xs text-muted">
                                Documented: “{o.display}” <SourceRef path={o.source.path} line={o.source.line} />
                              </p>
                            ))}
                      </li>
                    )
                  })}
                </ul>
              </>
            )}
          </div>
        </div>
      ) : (
        <EmptyState title={`No ${regimeLabel(regime)} cells at intensity ${intensity} in ${study}`} />
      )}
    </Panel>
  )
}

// ----------------------------------------------------------------------------- threshold card

function ThresholdCard() {
  const state = all(
    useDatasets('s2_mm_population_cells', 's3_systematic_crisis_cells', 's4_systemic_collapse_cells', 's5_phase_transition_cells'),
    all(useReconciliation(), useManifest()),
  )
  return (
    <Load state={state} rows={6}>
      {([[s2, s3, s4, s5], [report, manifest]]) => {
        const fact = (id: string) => report.facts.find((f) => f.id === id)
        const setup = (id: string) => manifest.studies.find((s) => s.id === id)
        const minDensity = fact('threshold.s5.minimum_density')
        const crashFree = fact('threshold.s5.crash_free_n')
        const ncrit10 = fact('threshold.ncrit.sell_shock_2_5.phase10')
        const ncrit14 = fact('threshold.ncrit.sell_shock_2_5.phase14')

        const s3Slice = s3.rows.filter((c) => c.regime === 'SELL_SHOCK' && c.intensity === Math.max(...s3.rows.map((r) => r.intensity))).sort((a, b) => a.n_mm - b.n_mm)
        const s3Crit = criticalN(s3Slice)
        const below = s3Slice.filter((c) => s3Crit != null && c.n_mm < s3Crit).at(-1)
        const at = s3Slice.find((c) => c.n_mm === s3Crit)
        const s5Levels = [...new Set(s5.rows.map((c) => c.n_mm))].sort((a, b) => a - b)
        const s5CrashN = REGIME_ORDER.map((r) => ({
          r,
          ns: [...new Set(s5.rows.filter((c) => c.regime === r && c.k > 0).map((c) => c.n_mm))].sort((a, b) => a - b),
        })).filter((x) => s5.rows.some((c) => c.regime === x.r))
        const s2Shock = s2.rows.filter((c) => c.regime === 'SELL_SHOCK').sort((a, b) => a.n_mm - b.n_mm)
        const s4Shock = s4.rows.filter((c) => c.regime === 'SELL_SHOCK' && c.intensity === (at?.intensity ?? 0))

        const Claim = ({ f }: { f: Fact | undefined }) => (
          <>
            {claimsOf(f).map((o, i) => (
              <blockquote key={i} className="border-l-2 border-ask/60 pl-2 text-xs text-text">
                “{o.display}” <SourceRef path={o.source.path} line={o.source.line} />
              </blockquote>
            ))}
            {f && (
              <p className={`text-2xs ${f.status === 'consistent' ? 'text-bid' : 'text-crisis'}`}>
                {f.status === 'consistent' ? '✓ matches the data' : '✕ the data says otherwise'}
                {f.inconsistency_ref && <span className="num ml-1 text-faint">({f.inconsistency_ref})</span>}
              </p>
            )}
          </>
        )

        return (
          <Panel
            title="Two critical-threshold claims, side by side"
            subtitle="They come from different studies with different horizons, intensities, crash rules and sample sizes, so neither threshold transfers to the other setup."
            datasets={['s5_phase_transition_cells', 's3_systematic_crisis_cells', 's2_mm_population_cells', 's4_systemic_collapse_cells']}
            n="5 episodes per cell in S3 and S5"
            minN={5}
          >
            <div className="grid gap-4 lg:grid-cols-2">
              <section className="flex flex-col gap-2 rounded-panel border border-border p-3">
                <h3 className="text-sm font-semibold text-text">
                  N<sub>MM</sub> ≥ 5 from the 2D grid <span className="ml-1 text-2xs font-normal text-faint">S5 · {s5.entry.tier} tier</span>
                </h3>
                <Claim f={minDensity} />
                <ul className="flex flex-col gap-1 text-xs text-muted">
                  <li>
                    Simulated N<sub>MM</sub> levels: <span className="num text-text">{s5Levels.join(', ')}</span>
                    {minDensity && <span className="text-faint"> · {minDensity.observations.find((o) => o.role === 'reference')?.display}</span>}
                  </li>
                  {crashFree && (
                    <li>
                      Crash-free from: <span className="num text-text">{crashFree.observations.find((o) => o.role === 'reference')?.display}</span>
                    </li>
                  )}
                  {s5CrashN.map(({ r, ns }) => (
                    <li key={r}>
                      {regimeLabel(r)}: {ns.length ? <>collapses at N = <span className="num text-text">{ns.join(', ')}</span></> : 'no collapse at any N or intensity'}
                    </li>
                  ))}
                </ul>
                {setup('S5') && <SetupCard study={setup('S5')!} />}
              </section>

              <section className="flex flex-col gap-2 rounded-panel border border-border p-3">
                <h3 className="text-sm font-semibold text-text">
                  N<sub>crit</sub> = {s3Crit ?? DASH} for Sell shock at intensity {fmtNum(at?.intensity, 1)} <span className="ml-1 text-2xs font-normal text-faint">S3 · Phase 10</span>
                </h3>
                <Claim f={ncrit10} />
                <DataTable
                  caption={`S3 Sell shock at intensity ${at?.intensity}`}
                  rows={s3Slice}
                  rowKey={(c) => String(c.n_mm)}
                  columns={[
                    { key: 'n', header: 'N_MM', numeric: true, cell: (c) => c.n_mm },
                    { key: 'k', header: 'Collapsed', numeric: true, cell: (c) => `${c.k}/${c.n}` },
                    { key: 'ci', header: 'Wilson 95% CI', numeric: true, cell: (c) => fmtCI(c.wilson_lo, c.wilson_hi) },
                  ]}
                />
                {below && at && (
                  <p className={`text-xs ${intervalsOverlap(below, at) ? 'text-ask' : 'text-text'}`}>
                    N={below.n_mm} ({below.k}/{below.n}) vs N={at.n_mm} ({at.k}/{at.n}):{' '}
                    {intervalsOverlap(below, at)
                      ? 'the intervals overlap, so the threshold is not statistically distinguishable at n = 5.'
                      : 'the intervals do not overlap.'}
                  </p>
                )}
                {setup('S3') && <SetupCard study={setup('S3')!} />}
              </section>
            </div>

            <div className="mt-4 grid gap-4 lg:grid-cols-2">
              <section className="flex flex-col gap-2 rounded-panel border border-bid/40 p-3">
                <h3 className="text-xs font-semibold text-text">Strongest evidence: S2, n = {Math.min(...s2Shock.map((c) => c.n))} per cell</h3>
                <p className="num text-xs text-muted">
                  Sell shock: {s2Shock.map((c) => `N=${c.n_mm} ${c.k}/${c.n}`).join(' · ')}
                </p>
                <p className="text-xs text-muted">
                  By the same rule, N<sub>crit</sub> = <span className="num text-text">{criticalN(s2Shock) ?? DASH}</span> at intensity{' '}
                  {fmtNum(s2Shock[0]?.intensity, 1)}, with a {s2Shock[0]?.n}-episode sample per cell.
                </p>
                {setup('S2') && <SetupCard study={setup('S2')!} />}
              </section>
              <section className="flex flex-col gap-2 rounded-panel border border-border p-3">
                <h3 className="text-xs font-semibold text-text">Replication attempt: S4, Phase 14</h3>
                <p className="num text-xs text-muted">
                  Sell shock at intensity {fmtNum(at?.intensity, 1)}: {s4Shock.reduce((s, c) => s + c.k, 0)} collapses in {s4Shock.reduce((s, c) => s + c.n, 0)} episodes
                  across N = {s4Shock.map((c) => c.n_mm).sort((a, b) => a - b).join(', ')}.
                </p>
                <Claim f={ncrit14} />
                {setup('S4') && <SetupCard study={setup('S4')!} />}
              </section>
            </div>
          </Panel>
        )
      }}
    </Load>
  )
}

// ----------------------------------------------------------------------------- ablation

function AblationPanel() {
  const state = useDataset('s4_ablation')
  return (
    <Load state={state} empty={(d) => !d.rows.length && 'No ablation rows'}>
      {({ rows, entry }) => {
        const groups = identicalAblations(rows)
        const unreliableGap = rows.some((r) => !r.recovery_gap_reliable)
        return (
          <Panel
            title="Ablation: which agents drive the collapse?"
            subtitle={`${regimeLabel(rows[0].regime)} at intensity ${fmtNum(rows[0].intensity, 1)}, ${rows[0].n} seeds per configuration (${entry.seed_range?.source ?? 'seeds not recorded'}).`}
            datasets={['s4_ablation']}
            n={`${rows[0].n} episodes per configuration`}
            minN={rows[0].n}
            csv={() => rows}
            caveats={entry.caveats}
          >
            <div className="flex flex-col gap-4">
              {groups.map((g) => {
                const diff = differingSettings(g.configs)
                return (
                  <div key={g.configs.map((c) => c.config).join()} role="note" className="flex gap-2 rounded-panel border border-ask/50 bg-ask/5 px-3 py-2 text-xs text-text">
                    <span aria-hidden className="text-ask">
                      ⚠
                    </span>
                    <span>
                      <strong className="font-semibold">Identical results, verify seeds/config.</strong> {listJoin(g.configs.map((c) => c.label))} report the same value in
                      all {g.metrics} metrics
                      {diff.length > 0 &&
                        ` although their configurations differ (${diff
                          .map((f) => `${SETTING_LABEL[f]}: ${g.configs.map((c) => c[f]).join(' vs ')}`)
                          .join('; ')})`}
. Matching values to the digit after changing the agent mix may mean the change never took effect; treat it as a possible
                      configuration bug, not as evidence that the removed agents do not matter.
                    </span>
                  </div>
                )
              })}
              <div className="grid gap-5 lg:grid-cols-[1fr_1.4fr]">
                <LineWithBand
                  variant="points"
                  xType="category"
                  xCategories={rows.map((r) => r.label)}
                  series={[
                    {
                      id: 'p',
                      label: 'P(collapse)',
                      color: 'crisis',
                      points: rows.map((r, i) => ({ x: i, y: r.collapse_prob, lo: r.wilson_lo, hi: r.wilson_hi, note: `${r.k} of ${r.n}` })),
                    },
                  ]}
                  label={`Collapse probability by ablation configuration with Wilson 95% intervals, ${rows[0].n} episodes each`}
                  xLabel="Configuration"
                  yLabel="P(collapse)"
                  yDomain={[0, 1]}
                  yFormat={(v) => v.toFixed(1)}
                  bandLabel="Wilson 95% CI"
                  height={260}
                />
                <DataTable
                  caption="Ablation results by configuration"
                  rows={rows}
                  rowKey={(r) => r.config}
                  columns={[
                    {
                      key: 'c',
                      header: 'Configuration',
                      cell: (r) => (
                        <span>
                          {r.label}
                          {groups.some((g) => g.configs.includes(r)) && <span className="ml-1 text-ask" title="identical to another configuration">=</span>}
                        </span>
                      ),
                    },
                    { key: 'mix', header: 'MM / inst / mom', numeric: true, cell: (r) => `${r.n_mm} / ${r.n_institutional} / ${r.n_momentum}` },
                    { key: 'k', header: 'Collapsed', numeric: true, cell: (r) => `${r.k}/${r.n}` },
                    { key: 'ci', header: 'Wilson 95% CI', numeric: true, cell: (r) => fmtCI(r.wilson_lo, r.wilson_hi) },
                    { key: 'dd', header: 'Max DD', numeric: true, cell: (r) => fmtPct(r.max_drawdown, 2) },
                    { key: 'sx', header: 'Spread ×', numeric: true, cell: (r) => fmtNum(r.spread_expansion, 2) },
                    { key: 'dp', header: 'Depth depl.', numeric: true, cell: (r) => fmtPct(r.depth_depletion, 2) },
                    {
                      key: 'g',
                      header: 'Gap',
                      numeric: true,
                      title: 'Recovery divergence gap as reported',
                      cell: (r) => (r.recovery_gap_reliable ? fmtNum(r.recovery_gap_reported, 1) : <span className="text-faint">placeholder</span>),
                    },
                  ]}
                />
              </div>
              {unreliableGap && <p className="text-2xs text-faint">The reported recovery gaps are a code placeholder, so they are listed but not plotted.</p>}
            </div>
          </Panel>
        )
      }}
    </Load>
  )
}

// ----------------------------------------------------------------------------- S1 regimes

function RegimePanel() {
  const state = all(useDataset('s1_scenario_cells'), useManifest())
  return (
    <Load state={state} empty={([d]) => !d.rows.length && 'No S1 cells in the dataset'}>
      {([{ rows, entry }, m]) => {
        const cells = REGIME_ORDER.map((r) => rows.find((c) => c.regime === r)).filter((c): c is SweepCell => !!c)
        const n = Math.min(...cells.map((c) => c.n))
        const setup = m.studies.find((s) => s.id === 'S1')
        return (
          <Panel
            title="Crash probability by regime"
            subtitle={`S1 matched-seed comparison · ${setup?.n_mm_levels.join(', ')} market makers · shock intensity ${setup?.intensities.filter((i) => i > 0).join(', ')}`}
            datasets={['s1_scenario_cells', 's1_scenario_episodes']}
            n={`${n} episodes per regime, the same seeds in every regime`}
            minN={n}
            csv={() => cells}
            caveats={[setup ? `Crash = ${setup.crash_definition}.` : '', ...entry.caveats].filter(Boolean)}
          >
            <div className="grid gap-6 lg:grid-cols-[1.3fr_1fr]">
              <LineWithBand
                variant="points"
                xType="category"
                xCategories={cells.map((c) => regimeLabel(c.regime))}
                series={[
                  {
                    id: 'p',
                    label: 'Crash probability',
                    color: 'crisis',
                    points: cells.map((c, i) => ({ x: i, y: c.collapse_prob, lo: c.wilson_lo, hi: c.wilson_hi, note: `${c.k} of ${c.n}` })),
                  },
                ]}
                label={`Crash probability with Wilson 95% intervals for ${cells.length} regimes`}
                xLabel="Regime"
                yLabel="P(crash)"
                yDomain={[0, 1]}
                yFormat={(v) => v.toFixed(2)}
                bandLabel="Wilson 95% CI"
              />
              <DataTable
                caption="S1 crash counts by regime"
                rows={cells}
                rowKey={(c) => c.regime}
                columns={[
                  { key: 'r', header: 'Regime', cell: (c) => regimeLabel(c.regime) },
                  { key: 'k', header: 'Crashed', numeric: true, cell: (c) => `${c.k}/${c.n}` },
                  { key: 'ci', header: 'Wilson 95% CI', numeric: true, cell: (c) => fmtCI(c.wilson_lo, c.wilson_hi) },
                  { key: 'dd', header: 'Mean max DD', numeric: true, cell: (c) => fmtPct(c.max_drawdown, 2) },
                  { key: 'sp', header: 'Mean peak spread', numeric: true, cell: (c) => fmtSpread(c.peak_spread) },
                ]}
              />
            </div>
          </Panel>
        )
      }}
    </Load>
  )
}

export default function Crisis() {
  return (
    <div className="flex flex-col gap-6">
      <PageHeader eyebrow="Crisis" title="Phase transitions, market-maker density and thresholds">
        How often each shock collapses the market across shock intensity and market-maker count, whether more market makers help, and how
        far the documented thresholds hold up. Every proportion carries its Wilson 95% interval; cells with fewer than {LOW_N} episodes are
        marked.
      </PageHeader>
      <PhaseSection />
      <div id="thresholds" className="scroll-mt-4">
        <ThresholdCard />
      </div>
      <div id="ablation" className="scroll-mt-4">
        <AblationPanel />
      </div>
      <div id="regimes" className="scroll-mt-4">
        <RegimePanel />
      </div>
    </div>
  )
}
