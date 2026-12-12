/**
 * Every file in public/data must parse under its schema and agree with manifest.json. These run
 * through DataClient with a filesystem-backed fetch, so they exercise the same code path as the UI.
 */
import { createHash } from 'node:crypto'
import { readdirSync, readFileSync } from 'node:fs'
import { describe, expect, it } from 'vitest'
import { DataClient } from './client'
import { DATASETS, type DatasetId } from './registry'
import { ROW_SCHEMAS, SweepCell } from './schemas'
import { inferK, wilsonInterval } from './stats'

const publicDir = new URL('../../public/', import.meta.url)
const dataDir = new URL('data/', publicDir)

const fsFetch: typeof fetch = async (input) => {
  const path = String(input).replace(/^\/+/, '')
  try {
    return new Response(readFileSync(new URL(path, publicDir)), { status: 200 })
  } catch {
    return new Response('not found', { status: 404 })
  }
}

const client = new DataClient({ staticBase: '/', fetch: fsFetch })
const manifest = await client.manifest()

describe('manifest', () => {
  it('lists exactly the dataset files on disk', () => {
    const onDisk = readdirSync(dataDir)
      .filter((f) => f.endsWith('.json'))
      .filter((f) => !['manifest.json', 'reconciliation.json', 'contract.schema.json'].includes(f))
      .map((f) => `data/${f}`)
      .sort()
    expect(manifest.datasets.map((d) => d.path).sort()).toEqual(onDisk)
  })

  it('matches the typed registry', () => {
    const fromManifest = Object.fromEntries(manifest.datasets.map((d) => [d.id, d.row_schema]))
    expect(fromManifest).toEqual(DATASETS)
  })

  it('has unique ids', () => {
    const ids = manifest.datasets.map((d) => d.id)
    expect(new Set(ids).size).toBe(ids.length)
  })
})

describe.each(manifest.datasets.map((d) => [d.id, d] as const))('dataset %s', (id, entry) => {
  it('parses under its row schema with the manifest row count', async () => {
    const { rows } = await client.dataset(id as DatasetId)
    expect(rows.length).toBe(entry.row_count)
  })

  it('has the sha256 recorded in the manifest', () => {
    const bytes = readFileSync(new URL(entry.path, publicDir))
    expect(createHash('sha256').update(bytes).digest('hex')).toBe(entry.output_sha256)
  })

  if (entry.row_schema === 'SweepCell' || entry.row_schema === 'AblationRow') {
    it('has collapse_prob = k/n and a Wilson interval matching (k, n)', async () => {
      const { rows } = await client.dataset(id as DatasetId)
      for (const row of rows as { k: number; n: number; collapse_prob: number; wilson_lo: number; wilson_hi: number }[]) {
        expect(inferK(row.collapse_prob, row.n)).toBe(row.k)
        const [lo, hi] = wilsonInterval(row.k, row.n)
        expect(row.wilson_lo).toBeCloseTo(lo, 4)
        expect(row.wilson_hi).toBeCloseTo(hi, 4)
      }
    })
  }
})

describe('reconciliation', () => {
  it('parses and every locator found its claim', async () => {
    const report = await client.reconciliation()
    expect(report.counts.extraction_failed).toBe(0)
    expect(report.facts.length).toBe(
      report.counts.discrepancy + report.counts.consistent + report.counts.unverified + report.counts.extraction_failed,
    )
  })
})

describe('row schemas reject drift', () => {
  const cell = {
    study: 'S4', regime: 'SELL_SHOCK', n_mm: 1, intensity: 2.5, n: 5, k: 1, collapse_prob: 0.2,
    wilson_lo: 0.036, wilson_hi: 0.624, wilson_source: 'file', max_drawdown: null, peak_spread: null,
    peak_spread_sentinel: false, depth_depletion: null, recovery_gap_ticks: null, recovery_gap_ci_lo: null,
    recovery_gap_ci_hi: null, price_recovery_rate: null, liquidity_recovery_rate: null, price_recovery_ticks: null,
    liquidity_recovery_ticks: null, kyle_lambda: null,
  }

  it('accepts a well-formed row', () => {
    expect(SweepCell.safeParse(cell).success).toBe(true)
  })
  it('rejects an unknown key', () => {
    expect(SweepCell.safeParse({ ...cell, collapse_rate: 0.2 }).success).toBe(false)
  })
  it('rejects a missing key (null must be explicit)', () => {
    const { kyle_lambda: _dropped, ...rest } = cell
    expect(SweepCell.safeParse(rest).success).toBe(false)
  })
  it('rejects a non-integer count', () => {
    expect(SweepCell.safeParse({ ...cell, k: 1.5 }).success).toBe(false)
  })
  it('rejects an unknown regime', () => {
    expect(SweepCell.safeParse({ ...cell, regime: 'FLASH_CRASH' }).success).toBe(false)
  })
  it('covers every row schema in the registry', () => {
    expect(new Set(Object.values(DATASETS))).toEqual(new Set(Object.keys(ROW_SCHEMAS)))
  })
})
