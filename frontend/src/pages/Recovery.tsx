import { useMemo, useState } from 'react'
import { CanvasSeries, type CanvasLine, type CanvasMarker, type CanvasSpan, type CanvasThreshold } from '../charts/CanvasSeries'
import { DepthLadder } from '../charts/DepthLadder'
import { LineWithBand } from '../charts/LineWithBand'
import { DataTable, Segmented } from '../components/controls'
import { DefList, type DefRow } from '../components/DefList'
import { PageHeader } from '../components/PageHeader'
import { Panel } from '../components/Panel'
import { EmptyState, Load } from '../components/states'
import type { Regime, Study, SweepCell, SweepEpisode, TickTelemetry } from '../data/schemas'
import { all, useDataset, useManifest } from '../data/useData'
import { stageLabel, summariseDepth } from '../lib/depth'
import { DASH, fmtInt, fmtNum, REGIME_ORDER, regimeLabel } from '../lib/format'
import { useQuery } from '../lib/query'
import { computeRecovery, LIQ_FRACTION, PRICE_FRACTION, SPREAD_MULTIPLE, SUSTAIN_TICKS, type RecoveryRule } from '../lib/recovery'
import { spans, telemetrySeries } from '../lib/replay'

const fmt3 = (v: number) => v.toFixed(3)
const fmt2 = (v: number) => v.toFixed(2)
const tickText = (t: number | null) => (t == null ? DASH : `t = ${t}`)

// ----------------------------------------------------------------------------- dual timeline

function DivergencePanel() {
  const state = all(all(useDataset('telemetry_s1_seed3000'), useManifest()), useDataset('s1_scenario_episodes'))
  return (
    <Load state={state} rows={8} empty={([[t]]) => !t.rows.length && 'No tick telemetry in the dataset'}>
      {([[tel, manifest], eps]) => {
        const shockTick = manifest.studies.find((s) => s.id === 'S1')?.shock_tick
        if (shockTick == null) return <EmptyState title="The S1 setup does not record a shock tick" />
        return (
          <DivergenceContent
            rows={tel.rows}
            seed={tel.entry.seed_range?.min ?? null}
            caveats={tel.entry.caveats}
            episodes={eps.rows}
            shockTick={shockTick}
            crashRule={manifest.studies.find((s) => s.id === 'S1')?.crash_definition ?? null}
          />
        )
      }}
    </Load>
  )
}

function DivergenceContent({
  rows,
  seed,
  caveats,
  episodes,
  shockTick,
  crashRule,
}: {
  rows: TickTelemetry[]
  seed: number | null
  caveats: string[]
  episodes: SweepEpisode[]
  shockTick: number
  crashRule: string | null
}) {
  const q = useQuery()
  const regimes = useMemo(() => REGIME_ORDER.filter((r) => rows.some((x) => x.regime === r)), [rows])
  const deepest = useMemo(() => {
    let best: { r: Regime; dip: number } | null = null
    for (const r of regimes) {
      const s = rows.filter((x) => x.regime === r)
      const pre = s.filter((x) => x.tick < shockTick).at(-1)
      if (!pre) continue
      const dip = Math.min(...s.filter((x) => x.tick >= shockTick).map((x) => x.mid / pre.mid))
      if (!best || dip < best.dip) best = { r, dip }
    }
    return best?.r ?? regimes[0]
  }, [rows, regimes, shockTick])
  const regime = q.shared.regime && regimes.includes(q.shared.regime) ? q.shared.regime : deepest
  const rule: RecoveryRule = q.get('rule') === 'specified' ? 'specified' : 'code'
  const ep = episodes.find((e) => e.seed === seed && e.regime === regime)

  const series = useMemo(() => telemetrySeries(rows, regime), [rows, regime])
  const res = useMemo(
    () => series && computeRecovery({ ticks: series.ticks, price: series.mid, spread: series.spread, liquidity: series.liquidity, depth: null, shockTick }, rule),
    [series, shockTick, rule],
  )

  const chart = useMemo(() => {
    if (!series || !res) return null
    const pn = series.mid.map((p) => p / res.p0)
    const sn = series.spread.map((s) => (s == null ? null : s / res.s0))
    const ln = series.liquidity.map((l) => l / res.cli0)
    const tLiqMark = res.tLiq ?? res.tSpread
    const markers: CanvasMarker[] = [
      { x: shockTick, label: 'shock', color: 'crisis' },
      ...(res.tPrice != null ? [{ x: res.tPrice, label: 'T_price', color: 'text' as const }] : []),
      ...(tLiqMark != null ? [{ x: tLiqMark, label: res.tLiq != null ? 'T_liq' : 'T_spread', color: 'bid' as const }] : []),
    ]
    const sp: CanvasSpan[] = [
      ...spans(series.ticks, series.crash).map(([x0, x1]) => ({ x0, x1, label: 'crash flag', color: 'crisis' as const, style: 'hatch' as const })),
      ...(res.tPrice != null && res.tLiq != null && res.tLiq > res.tPrice
        ? [{ x0: res.tPrice, x1: res.tLiq, label: 'Recovery divergence gap', color: 'ask' as const, style: 'fill' as const }]
        : []),
    ]
    const priceLines: CanvasLine[] = [{ id: 'p', label: 'Mid / P0', color: 'text', values: pn, format: fmt3 }]
    const priceTh: CanvasThreshold[] = [{ y: PRICE_FRACTION, label: `${PRICE_FRACTION}·P0`, color: 'text' }]
    const liqLines: CanvasLine[] = [
      { id: 'l', label: rule === 'code' ? 'Liquidity index / CLI0' : 'Liquidity index / CLI0 (context only)', color: 'bid', values: ln, format: fmt3 },
      { id: 's', label: 'Spread / S0', color: 'ask', values: sn, dash: [5, 3], format: fmt2 },
    ]
    const liqTh: CanvasThreshold[] = [
      ...(rule === 'code' ? [{ y: LIQ_FRACTION, label: `${LIQ_FRACTION}·CLI0`, color: 'bid' as const }] : []),
      { y: SPREAD_MULTIPLE, label: `${SPREAD_MULTIPLE}·S0`, color: 'ask' },
    ]
    const xDomain: [number, number] = [series.ticks[0], series.ticks[series.ticks.length - 1]]
    const minPrice = Math.min(...pn.filter((_, i) => series.ticks[i] >= shockTick))
    return { priceLines, priceTh, liqLines, liqTh, markers, sp, xDomain, minPrice }
  }, [series, res, rule, shockTick])

  if (!series || !res || !chart) return <EmptyState title={`No usable pre-shock reference for ${regimeLabel(regime)}`} />

  const readout: DefRow[] = [
    { label: 'Reference', value: <span className="num">t = {res.refTick} (last tick before the shock at t = {shockTick})</span> },
    { label: 'P0 · S0 · CLI0', value: <span className="num">{fmtNum(res.p0, 2)} · {fmtNum(res.s0, 2)} · {fmtNum(res.cli0, 3)}</span> },
    { label: 'T_price', value: <span className="num text-text">{tickText(res.tPrice)}</span> },
    {
      label: 'T_liq',
      value: res.liqUnavailable ? (
        <span className="text-ask">not evaluable: {res.liqUnavailable}</span>
      ) : (
        <span className="num text-text">{res.tLiq == null ? 'never within the window' : tickText(res.tLiq)}</span>
      ),
    },
    ...(rule === 'specified'
      ? [{ label: 'Spread part', value: <span className="num">{res.tSpread == null ? `never held ${SUSTAIN_TICKS} ticks` : `S ≤ ${SPREAD_MULTIPLE}·S0 held from t = ${res.tSpread}`}</span> }]
      : []),
    {
      label: 'Gap',
      value:
        res.gap == null ? (
          <span className="text-faint">undefined</span>
        ) : (
          <span className="num text-text">
            {res.gap} ticks {res.gap >= 0 ? <span className="text-bid">· T_liq ≥ T_price ✓</span> : <span className="text-crisis">· T_liq &lt; T_price ✕</span>}
          </span>
        ),
    },
  ]

  return (
    <Panel
      title="Price and liquidity recovery in one recorded episode"
      subtitle={`Seed ${seed ?? DASH} · ${regimeLabel(regime)}${ep ? ` · intensity ${fmtNum(ep.intensity, 1)} · N_MM ${ep.n_mm}` : ''}. Top: mid-price over P0. Bottom: liquidity index and spread over their pre-shock values.`}
      datasets={['telemetry_s1_seed3000', 's1_scenario_episodes']}
      n="1 episode per regime"
      minN={1}
      csv={() =>
        series.ticks.map((t, i) => ({
          tick: t,
          price_norm: series.mid[i] / res.p0,
          spread_norm: series.spread[i] == null ? null : (series.spread[i] as number) / res.s0,
          cli_norm: series.liquidity[i] / res.cli0,
        }))
      }
      caveats={[
        'Only one seed has tick-level telemetry, so this is an illustration, not a distribution.',
        'Per-tick book depth was not recorded. The code rule (python/distributed/recovery.py) uses the liquidity index instead of depth, also accepts spread ≤ 0.15 or index ≥ 0.50, and has no hold period.',
        ...caveats,
      ]}
      actions={
        <div className="flex flex-wrap gap-2">
          <Segmented label="Regime" value={regime} onChange={(r) => q.set({ regime: r })} options={regimes.map((r) => ({ value: r, label: regimeLabel(r) }))} />
          <Segmented
            label="Recovery rule"
            value={rule}
            onChange={(r) => q.set({ rule: r === 'code' ? null : r })}
            options={[
              { value: 'code', label: 'As coded' },
              { value: 'specified', label: `Specified (${SUSTAIN_TICKS}-tick hold)` },
            ]}
          />
        </div>
      }
    >
      <div className="grid gap-5 xl:grid-cols-[1fr_17rem]">
        <div className="flex flex-col gap-2">
          <CanvasSeries
            ticks={series.ticks}
            lines={chart.priceLines}
            thresholds={chart.priceTh}
            markers={chart.markers}
            spans={chart.sp}
            xDomain={chart.xDomain}
            yFormat={fmt3}
            yLabel="P / P0"
            height={190}
            label={`Normalised mid-price for ${regimeLabel(regime)}, with the ${PRICE_FRACTION} recovery threshold`}
          />
          <CanvasSeries
            ticks={series.ticks}
            lines={chart.liqLines}
            thresholds={chart.liqTh}
            markers={chart.markers}
            spans={chart.sp}
            xDomain={chart.xDomain}
            yFormat={fmt2}
            yLabel="ratio to pre-shock"
            height={190}
            label={`Normalised liquidity index and spread for ${regimeLabel(regime)}, with recovery thresholds`}
          />
        </div>
        <div className="flex flex-col gap-3 text-xs">
          <DefList rows={readout} />
          {ep && !ep.crashed && (
            <p className="rounded border border-border bg-raised/50 px-3 py-2 text-2xs text-muted">
              This episode did not crash{crashRule ? ` (crash = ${crashRule})` : ''}, so the timeline shows the response to the shock, not recovery from a
              collapse.
            </p>
          )}
          {chart.minPrice >= PRICE_FRACTION && (
            <p className="text-2xs text-muted">
              Price never fell below {PRICE_FRACTION}·P0 after the shock (lowest {fmt3(chart.minPrice)}), so it counts as recovered at the shock tick.
            </p>
          )}
          {rule === 'specified' && (
            <p className="text-2xs text-muted">
              The specified rule needs book depth ≥ {LIQ_FRACTION * 100}% of baseline and spread ≤ {SPREAD_MULTIPLE}·S0 for {SUSTAIN_TICKS} consecutive ticks. Only the
              spread half can be checked here; the liquidity index is drawn for context and not used.
            </p>
          )}
          {res.gap === 0 && <p className="text-2xs text-muted">Price and liquidity recovered on the same tick, so there is no gap to shade.</p>}
        </div>
      </div>
    </Panel>
  )
}

// ----------------------------------------------------------------------------- gap distribution

type GapStudy = Extract<Study, 'S3' | 'S4'>
const GAP_DATASETS = { S3: 's3_systematic_crisis_cells', S4: 's4_systemic_collapse_cells' } as const
const REGIME_COLORS = ['crisis', 'ask', 'bid', 'muted', 'text'] as const

function GapDistribution() {
  const [study, setStudy] = useState<GapStudy>('S4')
  const state = useDataset(GAP_DATASETS[study])
  return (
    <Load state={state} empty={(d) => !d.rows.length && 'No cells in the dataset'}>
      {({ rows, entry }) => <GapContent study={study} setStudy={setStudy} rows={rows} caveats={entry.caveats} />}
    </Load>
  )
}

function GapContent({ study, setStudy, rows, caveats }: { study: GapStudy; setStudy: (s: GapStudy) => void; rows: SweepCell[]; caveats: string[] }) {
  const withGap = rows.filter((c) => c.recovery_gap_ticks != null)
  const intensities = [...new Set(rows.map((r) => r.intensity))].sort((a, b) => a - b)
  const regimes = REGIME_ORDER.filter((r) => withGap.some((c) => c.regime === r))
  const negLo = withGap.filter((c) => c.recovery_gap_ci_lo != null && c.recovery_gap_ci_lo < 0)
  const split = rows.filter((c) => c.price_recovery_ticks != null && c.liquidity_recovery_ticks != null)
  const holds = split.filter((c) => (c.liquidity_recovery_ticks as number) >= (c.price_recovery_ticks as number))
  const minN = Math.min(...rows.map((r) => r.n))

  return (
    <Panel
      title="Recovery divergence gap by regime and market-maker count"
      subtitle="T_liq − T_price in ticks. Each point is a cell mean with its bootstrap 95% interval; one panel per shock intensity."
      datasets={[GAP_DATASETS[study]]}
      n={`${minN} episodes per cell`}
      minN={minN}
      csv={() => withGap}
      caveats={[
        'Episode-level gaps were not exported, so only cell means can be shown, not the spread of individual episodes.',
        ...(negLo.length
          ? [
              `${negLo.length} cell${negLo.length === 1 ? ' has' : 's have'} a negative lower bound, so in at least one episode liquidity recovered before price (T_liq < T_price). ${study === 'S4' ? 'S4 does not export T_price and T_liq separately, so this cannot be checked per episode.' : ''}`,
            ]
          : []),
        ...caveats,
      ]}
      actions={<Segmented label="Study" value={study} onChange={setStudy} options={(['S3', 'S4'] as const).map((s) => ({ value: s, label: s }))} />}
    >
      <div className="flex flex-col gap-5">
        <div className="grid gap-5 lg:grid-cols-2">
          {intensities.map((i) => {
            const at = withGap.filter((c) => c.intensity === i)
            return (
              <figure key={i} className="m-0">
                <figcaption className="mb-1 text-xs text-muted">Intensity {fmtNum(i, 1)}</figcaption>
                {at.length ? (
                  <LineWithBand
                    variant="points"
                    xType="category"
                    series={regimes.map((r, k) => ({
                      id: r,
                      label: regimeLabel(r),
                      color: REGIME_COLORS[k % REGIME_COLORS.length],
                      points: at
                        .filter((c) => c.regime === r)
                        .map((c) => ({ x: c.n_mm, y: c.recovery_gap_ticks, lo: c.recovery_gap_ci_lo, hi: c.recovery_gap_ci_hi, note: `n = ${c.n}` })),
                    }))}
                    label={`${study} recovery divergence gap by market-maker count at intensity ${i}, one point per regime`}
                    xLabel="Market makers (N_MM)"
                    yLabel="Gap (ticks)"
                    yFormat={(v) => fmtNum(v, 1)}
                    bandLabel="bootstrap 95% CI"
                    height={240}
                  />
                ) : (
                  <EmptyState title={`No gaps recorded at intensity ${i}`} />
                )}
              </figure>
            )
          })}
        </div>

        {split.length > 0 ? (
          <div className="flex flex-col gap-2">
            <p className={`text-xs ${holds.length === split.length ? 'text-bid' : 'text-crisis'}`}>
              T_liq ≥ T_price in {holds.length} of {split.length} cells where both means are defined.
            </p>
            <DataTable
              caption={`${study} price and liquidity recovery by cell`}
              rows={split}
              rowKey={(c) => `${c.regime}-${c.n_mm}-${c.intensity}`}
              columns={[
                { key: 'r', header: 'Regime', cell: (c) => regimeLabel(c.regime) },
                { key: 'i', header: 'Intensity', numeric: true, cell: (c) => fmtNum(c.intensity, 1) },
                { key: 'n', header: 'N_MM', numeric: true, cell: (c) => c.n_mm },
                { key: 'pr', header: 'Price recovered', numeric: true, cell: (c) => (c.price_recovery_rate == null ? DASH : `${fmtNum(c.price_recovery_rate * 100, 0)}%`) },
                { key: 'lr', header: 'Liquidity recovered', numeric: true, cell: (c) => (c.liquidity_recovery_rate == null ? DASH : `${fmtNum(c.liquidity_recovery_rate * 100, 0)}%`) },
                { key: 'tp', header: 'Mean T_price', numeric: true, cell: (c) => fmtNum(c.price_recovery_ticks, 1) },
                { key: 'tl', header: 'Mean T_liq', numeric: true, cell: (c) => fmtNum(c.liquidity_recovery_ticks, 1) },
                {
                  key: 'g',
                  header: 'Gap',
                  numeric: true,
                  title: 'Mean over episodes where both recovered; may differ from T_liq − T_price of the means',
                  cell: (c) => (
                    <span className={c.recovery_gap_ci_lo != null && c.recovery_gap_ci_lo < 0 ? 'text-crisis' : undefined}>{fmtNum(c.recovery_gap_ticks, 1)}</span>
                  ),
                },
              ]}
            />
          </div>
        ) : (
          <p className="text-2xs text-faint">{study} does not export T_price and T_liq separately, only their per-episode difference.</p>
        )}
      </div>
    </Panel>
  )
}

// ----------------------------------------------------------------------------- depth & outcomes

function DepthPanel() {
  const state = useDataset('depth_snapshots')
  const [stageIdx, setStageIdx] = useState(0)
  return (
    <Load state={state} empty={(d) => !d.rows.length && 'No depth snapshots in the dataset'}>
      {({ rows, entry }) => <DepthContent rows={rows} entry={entry} stageIdx={stageIdx} setStageIdx={setStageIdx} />}
    </Load>
  )
}

function DepthContent({
  rows,
  entry,
  stageIdx,
  setStageIdx,
}: {
  rows: Parameters<typeof summariseDepth>[0]
  entry: { title: string; caveats: string[] }
  stageIdx: number
  setStageIdx: (i: number) => void
}) {
  const sum = useMemo(() => summariseDepth(rows), [rows])
  const stage = sum.stages[Math.min(stageIdx, sum.stages.length - 1)]
  const top = sum.maxLevel
  return (
    <Panel
      title="Order-book depth through the crisis"
      subtitle={entry.title}
      datasets={['depth_snapshots']}
      n={`${sum.episodes} episodes, ${sum.stages.length} recorded stages, levels L1–L${top}`}
      minN={sum.episodes}
      csv={() => sum.stages.flatMap((s) => s.levels.map((l) => ({ stage: s.stage, tick: s.tick, ...l })))}
      caveats={[...entry.caveats, 'Values are medians across episodes; the band is the interquartile range.']}
      actions={
        <Segmented
          label="Lifecycle stage"
          value={stageIdx}
          onChange={setStageIdx}
          options={sum.stages.map((s, i) => ({ value: i, label: stageLabel(s.stage) }))}
        />
      }
    >
      <div className="grid gap-6 lg:grid-cols-2">
        <div>
          <p className="mb-2 text-2xs text-faint">
            Median depth per level at <span className="text-text">{stageLabel(stage.stage)}</span> (t = <span className="num">{stage.tick}</span>)
          </p>
          <DepthLadder
            levels={stage.levels}
            max={sum.maxSide}
            format={(v) => fmtInt(Math.round(v))}
            label={`Median bid and ask depth per level at ${stageLabel(stage.stage)}, tick ${stage.tick}`}
          />
        </div>
        <LineWithBand
          series={[
            {
              id: 'top',
              label: `Cumulative L1–L${top}`,
              color: 'bid',
              points: sum.stages.map((s) => {
                const l = s.levels[s.levels.length - 1]
                return { x: s.tick, y: l.cumTotal, lo: l.cumQ1, hi: l.cumQ3, note: stageLabel(s.stage) }
              }),
            },
            {
              id: 'l1',
              label: 'L1 only',
              color: 'ask',
              dash: '4 3',
              points: sum.stages.map((s) => ({ x: s.tick, y: s.levels[0].cumTotal, lo: s.levels[0].cumQ1, hi: s.levels[0].cumQ3, note: stageLabel(s.stage) })),
            },
          ]}
          label={`Median cumulative book depth across ${sum.stages.length} lifecycle stages with interquartile band`}
          xLabel="Tick"
          yLabel="Cumulative depth (both sides)"
          yFormat={(v) => fmtInt(Math.round(v))}
          bandLabel="IQR"
        />
      </div>
    </Panel>
  )
}

function RecoveryOutcomes() {
  const state = useDataset('s1_scenario_episodes')
  return (
    <Load state={state} empty={(d) => !d.rows.length && 'No S1 episodes in the dataset'}>
      {({ rows, entry }) => {
        const table = REGIME_ORDER.map((regime) => {
          const eps = rows.filter((e) => e.regime === regime)
          const crashed = eps.filter((e) => e.crashed)
          const recovered = crashed.filter((e) => e.recovered && !e.right_censored)
          const ticks = recovered.map((e) => e.recovery_ticks).filter((t): t is number => t != null)
          return {
            regime,
            episodes: eps.length,
            crashed: crashed.length,
            recovered: recovered.length,
            censored: crashed.filter((e) => e.right_censored).length,
            ticks: ticks.length ? `${Math.min(...ticks)}–${Math.max(...ticks)}` : DASH,
          }
        })
        const anyCrash = table.some((t) => t.crashed > 0)
        return (
          <Panel
            title="What happened after a crash"
            subtitle="Counts, not means: an episode still unrecovered when observation ends is right-censored, and averaging it as if it recovered at the cap understates how long recovery takes."
            datasets={['s1_scenario_episodes']}
            n={`${rows.length} episodes`}
            csv={() => table}
            caveats={entry.caveats}
          >
            {anyCrash ? (
              <DataTable
                caption="Recovery outcomes of crashed S1 episodes by regime"
                rows={table}
                rowKey={(t) => t.regime}
                columns={[
                  { key: 'r', header: 'Regime', cell: (t) => regimeLabel(t.regime as Regime) },
                  { key: 'e', header: 'Episodes', numeric: true, cell: (t) => t.episodes },
                  { key: 'c', header: 'Crashed', numeric: true, cell: (t) => t.crashed },
                  { key: 'rc', header: 'Recovered', numeric: true, cell: (t) => t.recovered },
                  { key: 'rt', header: 'Recovery ticks', numeric: true, cell: (t) => t.ticks },
                  {
                    key: 'cn',
                    header: 'Right-censored',
                    numeric: true,
                    title: 'Still unrecovered when observation ended',
                    cell: (t) => (t.censored ? <span className="text-crisis">{t.censored}</span> : t.censored),
                  },
                ]}
              />
            ) : (
              <EmptyState title="No episode crashed, so there is no recovery to measure" />
            )}
          </Panel>
        )
      }}
    </Load>
  )
}

export default function Recovery() {
  return (
    <div className="flex flex-col gap-6">
      <PageHeader eyebrow="Recovery" title="Price recovery against liquidity recovery">
        After a shock, how long until price is back within {fmtNum((1 - PRICE_FRACTION) * 100, 0)}% of its pre-shock level, how long until the book is
        liquid again, and how that gap varies with regime and market-maker count.
      </PageHeader>
      <div id="divergence" className="scroll-mt-4">
        <DivergencePanel />
      </div>
      <div id="gap" className="scroll-mt-4">
        <GapDistribution />
      </div>
      <div id="depth" className="scroll-mt-4">
        <DepthPanel />
      </div>
      <div id="outcomes" className="scroll-mt-4">
        <RecoveryOutcomes />
      </div>
    </div>
  )
}
