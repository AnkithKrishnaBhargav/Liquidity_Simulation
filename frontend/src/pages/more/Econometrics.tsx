import { useMemo, useState } from 'react'
import { CanvasSeries } from '../../charts/CanvasSeries'
import { LineWithBand } from '../../charts/LineWithBand'
import { EvidenceBadge } from '../../components/badges'
import { DataTable, Segmented } from '../../components/controls'
import { Panel } from '../../components/Panel'
import { EmptyState, Load } from '../../components/states'
import type { EconometricsSummary, Regime, TickTelemetry } from '../../data/schemas'
import { all, useDataset, useManifest, useReconciliation } from '../../data/useData'
import {
  alertLeadTicks,
  calculateVpin,
  CSD_THRESHOLD,
  CSD_WINDOW,
  rollingAr1,
  VPIN_ALERT,
  VPIN_BUCKET,
  VPIN_WINDOW,
} from '../../lib/econometrics'
import { fmtAuto, fmtNum, fmtP, fmtPct, REGIME_ORDER, regimeLabel } from '../../lib/format'

const fmt3 = (v: number) => v.toFixed(3)
const fmt2 = (v: number) => v.toFixed(2)

function useEcon() {
  return all(all(useDataset('econometrics_s1_seed3000'), useDataset('telemetry_s1_seed3000')), all(useManifest(), useReconciliation()))
}

function ordered(rows: EconometricsSummary[]) {
  return REGIME_ORDER.map((r) => rows.find((e) => e.regime === r)).filter((e): e is EconometricsSummary => !!e)
}

export function EconometricsTab() {
  const state = useEcon()
  return (
    <Load state={state} rows={8} empty={([[d]]) => !d.rows.length && 'No econometric summaries in the dataset'}>
      {([[econ, tel], [manifest, report]]) => {
        const rows = ordered(econ.rows)
        const seed = rows[0]?.source_seed
        const crashedIn = rows.filter((e) => e.seed_crashed).map((e) => regimeLabel(e.regime))
        const shockTick = manifest.studies.find((s) => s.id === 'S1')?.shock_tick ?? 40
        const vpinClaim = report.facts.find((f) => f.id === 'econ.legacy.vpin_max')
        const surfaceAlpha = report.facts.find((f) => f.id === 'econ.legacy.surface_alpha')
        const surfaceR2 = report.facts.find((f) => f.id === 'econ.legacy.surface_r2')
        const leadExcerpt = vpinClaim?.observations.find((o) => o.role === 'claim' && /12/.test(o.display + (o.source.excerpt ?? '')))
        return (
          <div className="flex flex-col gap-6">
            <div role="note" className="flex gap-2 rounded-panel border border-ask/40 bg-ask/5 px-3 py-2 text-xs text-text">
              <span aria-hidden className="text-ask">
                ⚠
              </span>
              <span>
                Computed on seed <span className="num">{seed ?? '—'}</span>, which crashed in{' '}
                {crashedIn.length ? crashedIn.join(', ') : 'no regime'}. These statistics describe one illustrative path per regime with{' '}
                <span className="num">{rows[0]?.kyle_n}</span> returns each; they are not crisis evidence.
              </span>
            </div>
            <VpinPanel rows={rows} tel={tel.rows} caveats={econ.entry.caveats} leadExcerpt={leadExcerpt} />
            <KylePanel rows={rows} caveats={econ.entry.caveats} />
            <TailPanel rows={rows} />
            <CsdPanel rows={rows} tel={tel.rows} shockTick={shockTick} />
            <SurfacePanel rows={rows} surfaceAlpha={surfaceAlpha} surfaceR2={surfaceR2} />
            <DrawdownPanel rows={rows} />
          </div>
        )
      }}
    </Load>
  )
}

function VpinPanel({
  rows,
  tel,
  caveats,
  leadExcerpt,
}: {
  rows: EconometricsSummary[]
  tel: TickTelemetry[]
  caveats: string[]
  leadExcerpt?: { display: string; source: { path: string; line: number | null; excerpt: string | null } }
}) {
  const regimes = REGIME_ORDER.filter((r) => rows.some((e) => e.regime === r))
  const [regime, setRegime] = useState<Regime>(regimes.find((r) => r !== 'BASELINE') ?? regimes[0])
  const series = useMemo(() => {
    const ticks = tel.filter((t) => t.regime === regime).sort((a, b) => a.tick - b.tick)
    const vpin = calculateVpin(
      ticks.map((t) => t.mid),
      ticks.map((t) => t.volume),
      VPIN_BUCKET,
      VPIN_WINDOW,
    )
    const crashTick = ticks.find((t) => t.crash_flag)?.tick ?? null
    const lead = alertLeadTicks(
      vpin.series.map((s, i) => ({ tick: i, value: s.vpin })),
      VPIN_ALERT,
      crashTick,
    )
    return { vpin, crashTick, lead, ticks }
  }, [tel, regime])
  const row = rows.find((e) => e.regime === regime)!

  return (
    <Panel
      title="VPIN (volume-synchronised probability of informed trading)"
      subtitle={`Bucket size ${VPIN_BUCKET}, rolling window ${VPIN_WINDOW}. Alert line at ${VPIN_ALERT}. Series recomputed from seed-3000 telemetry; the exported summary stores only mean and max.`}
      datasets={['econometrics_s1_seed3000', 'telemetry_s1_seed3000']}
      n="one seed per regime"
      badges={<EvidenceBadge evidence={{ kind: 'reproduced', detail: 'VPIN series recomputed from telemetry_s1_seed3000 with the same bucket/window as the econometric suite.' }} />}
      csv={() => series.vpin.series.map((s) => ({ regime, bucket: s.bucket, vpin: s.vpin }))}
      caveats={[
        ...caveats.filter((c) => /vpin/i.test(c)),
        `Recomputed mean ${fmtNum(series.vpin.mean, 3)} / max ${fmtNum(series.vpin.max, 3)} (exported ${fmtNum(row.vpin_mean, 3)} / ${fmtNum(row.vpin_max, 3)}).`,
      ]}
      actions={<Segmented label="Regime" value={regime} onChange={setRegime} options={regimes.map((r) => ({ value: r, label: regimeLabel(r) }))} />}
    >
      <div className="grid gap-5 xl:grid-cols-[1.4fr_1fr]">
        {series.vpin.series.length ? (
          <CanvasSeries
            ticks={series.vpin.series.map((s) => s.bucket)}
            lines={[{ id: 'vpin', label: 'VPIN', color: 'ask', values: series.vpin.series.map((s) => s.vpin), format: fmt3 }]}
            thresholds={[{ y: VPIN_ALERT, label: `alert ${VPIN_ALERT}`, color: 'crisis' }]}
            yDomain={[0, 1]}
            yFormat={fmt2}
            yLabel="VPIN"
            height={220}
            label={`VPIN series for ${regimeLabel(regime)} with the ${VPIN_ALERT} toxicity threshold`}
          />
        ) : (
          <EmptyState title={`Insufficient volume buckets for a VPIN series (${series.vpin.numBuckets} < ${VPIN_WINDOW})`} />
        )}
        <div className="flex flex-col gap-3 text-xs">
          <DataTable
            caption="VPIN summary by regime"
            rows={rows}
            rowKey={(e) => e.regime}
            columns={[
              { key: 'r', header: 'Regime', cell: (e) => regimeLabel(e.regime) },
              { key: 'm', header: 'Mean', numeric: true, cell: (e) => fmtNum(e.vpin_mean, 3) },
              { key: 'x', header: 'Max', numeric: true, cell: (e) => fmtNum(e.vpin_max, 3) },
              { key: 'a', header: `> ${VPIN_ALERT}`, cell: (e) => (e.vpin_alert ? <span className="text-crisis">alert</span> : 'no') },
            ]}
          />
          <div className="rounded border border-border px-3 py-2">
            <p className="mb-1 flex flex-wrap items-center gap-2 text-text">
              “12 to 18 ticks lead”
              <EvidenceBadge
                evidence={{
                  kind: 'documented',
                  path: leadExcerpt?.source.path ?? 'RESULT_ANALYSIS.md',
                  line: leadExcerpt?.source.line ?? null,
                  excerpt: leadExcerpt?.source.excerpt,
                  label: 'Documented, not reproduced',
                }}
              />
            </p>
            <p className="text-muted">
              {series.crashTick == null
                ? `Seed 3000 never raises the crash flag in ${regimeLabel(regime)}, so a lead time before crash onset cannot be measured from this telemetry.`
                : series.lead == null
                  ? `Crash at t=${series.crashTick}, but VPIN never crossed ${VPIN_ALERT} beforehand in the recomputed series.`
                  : `Recomputed lead from first VPIN > ${VPIN_ALERT} to crash t=${series.crashTick}: ${series.lead} ticks.`}
            </p>
          </div>
        </div>
      </div>
    </Panel>
  )
}

function KylePanel({ rows, caveats }: { rows: EconometricsSummary[]; caveats: string[] }) {
  return (
    <Panel
      title="Kyle's λ (price impact) by regime"
      subtitle="OLS slope of returns on signed order flow, with 95% confidence interval."
      datasets={['econometrics_s1_seed3000']}
      n={`${rows[0]?.kyle_n} returns per regime, one seed`}
      badges={<EvidenceBadge evidence={{ kind: 'reproduced', detail: 'Values taken from econometrics_s1_seed3000, cross-checked against statistical_analysis.json at ingest.' }} />}
      csv={() => rows.map(({ drawdown_series: _d, ...rest }) => rest)}
      caveats={caveats.filter((c) => /kyle|p of 0/i.test(c))}
    >
      <div className="grid gap-6 xl:grid-cols-[1fr_1.4fr]">
        <LineWithBand
          variant="points"
          xType="category"
          xCategories={rows.map((e) => regimeLabel(e.regime))}
          series={[
            {
              id: 'kyle',
              label: "Kyle's λ",
              color: 'bid',
              points: rows.map((e, i) => ({ x: i, y: e.kyle_lambda, lo: e.kyle_ci_lo, hi: e.kyle_ci_hi, note: `p ${fmtP(e.kyle_p)}` })),
            },
          ]}
          label="Kyle's lambda by regime with 95% confidence intervals"
          xLabel="Regime"
          yLabel="λ"
          yFormat={(v) => fmtAuto(v, 2)}
          bandLabel="95% CI"
        />
        <DataTable
          caption="Kyle's lambda by regime"
          rows={rows}
          rowKey={(e) => e.regime}
          columns={[
            { key: 'r', header: 'Regime', cell: (e) => regimeLabel(e.regime) },
            { key: 'l', header: 'λ', numeric: true, cell: (e) => fmtAuto(e.kyle_lambda) },
            { key: 'p', header: 'p', numeric: true, cell: (e) => fmtP(e.kyle_p) },
            { key: 'r2', header: 'R²', numeric: true, cell: (e) => fmtNum(e.kyle_r2, 3) },
            { key: 'am', header: 'Amihud', numeric: true, cell: (e) => fmtAuto(e.amihud_ratio) },
          ]}
        />
      </div>
    </Panel>
  )
}

function TailPanel({ rows }: { rows: EconometricsSummary[] }) {
  return (
    <Panel
      title="VaR and CVaR (historical, on log-returns)"
      subtitle="95% and 99% loss quantiles and expected shortfall for the same seed."
      datasets={['econometrics_s1_seed3000']}
      n={`${rows[0]?.kyle_n} returns per regime`}
      badges={<EvidenceBadge evidence={{ kind: 'reproduced', detail: 'Tail-risk fields from econometrics_s1_seed3000.' }} />}
      csv={() => rows.map((e) => ({ regime: e.regime, var_95: e.var_95, var_99: e.var_99, cvar_95: e.cvar_95, cvar_99: e.cvar_99, max_loss: e.max_loss }))}
    >
      <div className="grid gap-6 xl:grid-cols-[1fr_1.3fr]">
        <LineWithBand
          variant="points"
          xType="category"
          xCategories={rows.map((e) => regimeLabel(e.regime))}
          series={[
            { id: 'v95', label: 'VaR 95%', color: 'ask', points: rows.map((e, i) => ({ x: i, y: e.var_95 })) },
            { id: 'c95', label: 'CVaR 95%', color: 'crisis', dash: '4 3', points: rows.map((e, i) => ({ x: i, y: e.cvar_95 })) },
            { id: 'v99', label: 'VaR 99%', color: 'muted', points: rows.map((e, i) => ({ x: i, y: e.var_99 })) },
            { id: 'c99', label: 'CVaR 99%', color: 'text', dash: '2 3', points: rows.map((e, i) => ({ x: i, y: e.cvar_99 })) },
          ]}
          label="VaR and CVaR by regime"
          xLabel="Regime"
          yLabel="Loss"
          yFormat={(v) => fmtAuto(v, 2)}
        />
        <DataTable
          caption="Tail risk by regime"
          rows={rows}
          rowKey={(e) => e.regime}
          columns={[
            { key: 'r', header: 'Regime', cell: (e) => regimeLabel(e.regime) },
            { key: 'v95', header: 'VaR 95', numeric: true, cell: (e) => fmtAuto(e.var_95) },
            { key: 'c95', header: 'CVaR 95', numeric: true, cell: (e) => fmtAuto(e.cvar_95) },
            { key: 'v99', header: 'VaR 99', numeric: true, cell: (e) => fmtAuto(e.var_99) },
            { key: 'c99', header: 'CVaR 99', numeric: true, cell: (e) => fmtAuto(e.cvar_99) },
            { key: 'ml', header: 'Max loss', numeric: true, cell: (e) => fmtAuto(e.max_loss) },
          ]}
        />
      </div>
    </Panel>
  )
}

function CsdPanel({ rows, tel, shockTick }: { rows: EconometricsSummary[]; tel: TickTelemetry[]; shockTick: number }) {
  const regimes = REGIME_ORDER.filter((r) => rows.some((e) => e.regime === r))
  const [regime, setRegime] = useState<Regime>(regimes.find((r) => r !== 'BASELINE') ?? regimes[0])
  const ar1 = useMemo(() => {
    const ticks = tel.filter((t) => t.regime === regime).sort((a, b) => a.tick - b.tick)
    return rollingAr1(
      ticks.map((t) => t.liquidity_index),
      ticks.map((t) => t.tick),
      CSD_WINDOW,
      shockTick,
    )
  }, [tel, regime, shockTick])
  const row = rows.find((e) => e.regime === regime)!

  return (
    <Panel
      title="Critical slowing down: rolling AR(1) of the liquidity index"
      subtitle={`Window ${CSD_WINDOW} ticks. Rising AR(1) toward 1 is the early-warning signal; the dashed line is the ${CSD_THRESHOLD} threshold used for lead-time claims.`}
      datasets={['econometrics_s1_seed3000', 'telemetry_s1_seed3000']}
      n="one seed per regime"
      badges={<EvidenceBadge evidence={{ kind: 'reproduced', detail: `AR(1) series recomputed from telemetry liquidity_index with window ${CSD_WINDOW}, matching detect_critical_slowing_down.` }} />}
      csv={() => ar1.series.map((s) => ({ regime, tick: s.tick, ar1: s.ar1 }))}
      caveats={[
        `Exported lead_time_ticks = ${row.csd_lead_time_ticks} and early_warning_valid = ${row.csd_early_warning_valid} (requires a crash onset; seed 3000 has none).`,
        'Bifurcation_risk is driven by the maximum AR(1) over the whole path, including post-shock, so it is not a pure early warning.',
      ]}
      actions={<Segmented label="Regime" value={regime} onChange={setRegime} options={regimes.map((r) => ({ value: r, label: regimeLabel(r) }))} />}
    >
      <div className="grid gap-5 xl:grid-cols-[1.4fr_1fr]">
        <CanvasSeries
          ticks={ar1.series.map((s) => s.tick)}
          lines={[{ id: 'ar1', label: 'Rolling AR(1)', color: 'bid', values: ar1.series.map((s) => s.ar1), format: fmt3 }]}
          thresholds={[
            { y: CSD_THRESHOLD, label: `${CSD_THRESHOLD} threshold`, color: 'crisis' },
          ]}
          markers={[{ x: shockTick, label: 'shock', color: 'crisis' }]}
          yDomain={[-1, 1]}
          yFormat={fmt2}
          yLabel="AR(1)"
          height={220}
          label={`Rolling AR(1) of the liquidity index for ${regimeLabel(regime)} with the ${CSD_THRESHOLD} threshold`}
        />
        <DataTable
          caption="Critical slowing down summary"
          rows={rows}
          rowKey={(e) => e.regime}
          columns={[
            { key: 'r', header: 'Regime', cell: (e) => regimeLabel(e.regime) },
            { key: 'm', header: 'Max AR(1)', numeric: true, cell: (e) => fmtNum(e.csd_max_ar1, 3) },
            { key: 'pre', header: 'Pre-shock max', numeric: true, cell: (e) => fmtNum(e.csd_pre_shock_max_ar1, 3) },
            { key: 'post', header: 'Post-shock max', numeric: true, cell: (e) => fmtNum(e.csd_post_shock_max_ar1, 3) },
            { key: 'lead', header: 'Lead ticks', numeric: true, cell: (e) => e.csd_lead_time_ticks },
            { key: 'ew', header: 'Early warning', cell: (e) => (e.csd_early_warning_valid ? 'valid' : <span className="text-ask">invalid</span>) },
          ]}
        />
      </div>
    </Panel>
  )
}

function SurfacePanel({
  rows,
  surfaceAlpha,
  surfaceR2,
}: {
  rows: EconometricsSummary[]
  surfaceAlpha?: { status: string; observations: { role: string; display: string; source: { path: string; line: number | null; excerpt: string | null } }[] }
  surfaceR2?: { status: string; observations: { role: string; display: string; source: { path: string; line: number | null; excerpt: string | null } }[] }
}) {
  const claim = surfaceR2?.observations.find((o) => o.role === 'claim')
  const ref = surfaceR2?.observations.find((o) => o.role === 'reference')
  const alphaClaim = surfaceAlpha?.observations.find((o) => o.role === 'claim')

  return (
    <Panel
      title="Price-impact surface fit"
      subtitle="ΔP = λ · Q^α · τ^(−β). The S1 seed-3000 fit is empirical on telemetry. The documented R² = 1.0000 / α = 0.5 / β = 0.25 claim is shown separately."
      datasets={['econometrics_s1_seed3000']}
      n={`${rows[0]?.surface_n} observations per regime`}
      badges={<EvidenceBadge evidence={{ kind: 'reproduced', detail: 'S1 surface coefficients from econometrics_s1_seed3000 (fitted on multi-horizon volume/displacement windows).' }} />}
      csv={() =>
        rows.map((e) => ({
          regime: e.regime,
          lambda: e.surface_lambda,
          alpha: e.surface_alpha,
          beta: e.surface_beta,
          r2: e.surface_r2,
          n: e.surface_n,
          status: e.surface_status,
        }))
      }
    >
      <div className="flex flex-col gap-4">
        <DataTable
          caption="Empirical price-impact surface (S1 seed 3000)"
          rows={rows}
          rowKey={(e) => e.regime}
          columns={[
            { key: 'r', header: 'Regime', cell: (e) => regimeLabel(e.regime) },
            { key: 'l', header: 'λ', numeric: true, cell: (e) => fmtAuto(e.surface_lambda) },
            { key: 'a', header: 'α', numeric: true, cell: (e) => fmtNum(e.surface_alpha, 3) },
            { key: 'b', header: 'β', numeric: true, cell: (e) => fmtNum(e.surface_beta, 3) },
            { key: 'r2', header: 'R²', numeric: true, cell: (e) => fmtNum(e.surface_r2, 4) },
            { key: 'n', header: 'n', numeric: true, cell: (e) => e.surface_n },
            { key: 's', header: 'Status', cell: (e) => e.surface_status },
          ]}
        />
        <div role="note" className="flex flex-col gap-2 rounded-panel border border-ask/50 bg-ask/5 px-3 py-3 text-xs text-text">
          <div className="flex flex-wrap items-center gap-2">
            <EvidenceBadge
              evidence={{
                kind: 'calibration',
                detail:
                  'RESULT_ANALYSIS claims R²=1.0000, α=0.500, β=0.250. research_summary.json has R²≈0.19, α≈0.15. The only file with R²=1.0 and α≈0.5 is data/results/test_1.0/econometric_analysis.json (fixture tier). research_battery.py also fits the surface from controlled MarketEnv calibration runs that place synthetic order sizes. Treat the perfect square-root-law numbers as a calibration check on generated data, not an empirical finding.',
              }}
            />
          </div>
          <p>
            Documented claim: R² = 1.0000, α = 0.500, β = 0.250{' '}
            {claim && (
              <code className="num text-2xs text-faint">
                {claim.source.path}
                {claim.source.line ? `:${claim.source.line}` : ''}
              </code>
            )}
            {alphaClaim && !claim && (
              <code className="num text-2xs text-faint">
                {alphaClaim.source.path}
                {alphaClaim.source.line ? `:${alphaClaim.source.line}` : ''}
              </code>
            )}
          </p>
          <p className="text-muted">
            Data behind the reconciliation reference: {ref?.display ?? 'see research_summary.json'} (status{' '}
            <span className="num">{surfaceR2?.status ?? '—'}</span>
            ). Fallback defaults in <code className="num">fit_price_impact_surface</code> when n &lt; 4 are also α = 0.5, β = 0.25 with R² =
            0.
          </p>
        </div>
      </div>
    </Panel>
  )
}

function DrawdownPanel({ rows }: { rows: EconometricsSummary[] }) {
  return (
    <Panel
      title="Drawdown path per regime"
      subtitle="Running drawdown of the same seed, tick by tick."
      datasets={['econometrics_s1_seed3000', 'telemetry_s1_seed3000']}
      n="one seed per regime"
      badges={<EvidenceBadge evidence={{ kind: 'reproduced', detail: 'drawdown_series matched to scenario_raw_episodes / telemetry at ingest.' }} />}
      csv={() => rows.flatMap((e) => e.drawdown_series.map((v, i) => ({ regime: e.regime, tick: i, drawdown: v })))}
    >
      <div className="grid gap-x-6 gap-y-4 sm:grid-cols-2 xl:grid-cols-5">
        {rows.map((e) => (
          <div key={e.regime}>
            <p className="mb-1 flex justify-between text-2xs">
              <span className="text-muted">{regimeLabel(e.regime)}</span>
              <span className="num text-text">max {fmtPct(e.max_drawdown, 2)}</span>
            </p>
            <CanvasSeries
              ticks={e.drawdown_series.map((_, i) => i)}
              lines={[{ id: 'dd', label: 'Drawdown', color: 'crisis', values: e.drawdown_series, format: (v) => fmtPct(v, 2) }]}
              yFormat={(v) => fmtPct(v, 0)}
              height={100}
              compact
              label={`${regimeLabel(e.regime)} drawdown`}
            />
          </div>
        ))}
      </div>
    </Panel>
  )
}
