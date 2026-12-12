/**
 * The only way the UI reads data. Two transports, one contract:
 *  - static: `${staticBase}data/*.json` (what GitHub Pages / Vercel serve from public/)
 *  - api:    `${apiBase}/manifest`, `/reconciliation`, `/datasets/{id}` (api/main.py)
 * If the API is configured but unreachable (network error or 5xx), the client switches to static
 * for the rest of the session. Every payload is validated before it is returned.
 */
import { z } from 'zod'
import { DATASETS, type DatasetId, type SchemaOf } from './registry'
import {
  CONTRACT_VERSION,
  DatasetEnvelope,
  Manifest,
  ReconciliationReport,
  ROW_SCHEMAS,
  type DatasetEntry,
  type RowOf,
} from './schemas'

export type DataMode = 'api' | 'static'

export interface ClientOptions {
  /** Base URL of the FastAPI service; null/empty means static-only. */
  apiBase?: string | null
  /** URL prefix public/ is served under, normally import.meta.env.BASE_URL. */
  staticBase: string
  fetch?: typeof fetch
}

export interface LoadedDataset<N extends keyof typeof ROW_SCHEMAS> {
  entry: DatasetEntry
  rows: RowOf<N>[]
}

export class DataError extends Error {
  readonly url: string
  constructor(message: string, url: string, options?: ErrorOptions) {
    super(`${message} (${url})`, options)
    this.name = 'DataError'
    this.url = url
  }
}

class Unreachable extends Error {}

function join(base: string, path: string): string {
  return `${base.replace(/\/+$/, '')}/${path.replace(/^\/+/, '')}`
}

function parse<T>(schema: z.ZodType<T>, payload: unknown, url: string): T {
  const result = schema.safeParse(payload)
  if (!result.success) throw new DataError(`payload violates the data contract:\n${z.prettifyError(result.error)}`, url)
  return result.data
}

function checkVersion(version: string, url: string): void {
  if (version !== CONTRACT_VERSION) {
    throw new DataError(`contract_version ${version} does not match the frontend's ${CONTRACT_VERSION}`, url)
  }
}

export class DataClient {
  private readonly apiBase: string | null
  private readonly staticBase: string
  private readonly fetchImpl: typeof fetch
  private currentMode: DataMode
  private readonly cache = new Map<string, Promise<unknown>>()

  constructor(options: ClientOptions) {
    this.apiBase = options.apiBase ? options.apiBase : null
    this.staticBase = options.staticBase
    this.fetchImpl = options.fetch ?? globalThis.fetch.bind(globalThis)
    this.currentMode = this.apiBase ? 'api' : 'static'
  }

  get mode(): DataMode {
    return this.currentMode
  }

  manifest(): Promise<z.infer<typeof Manifest>> {
    return this.memo('manifest', async () => {
      const { payload, url } = await this.get('/manifest', 'data/manifest.json')
      const manifest = parse(Manifest, payload, url)
      checkVersion(manifest.contract_version, url)
      return manifest
    })
  }

  reconciliation(): Promise<z.infer<typeof ReconciliationReport>> {
    return this.memo('reconciliation', async () => {
      const { payload, url } = await this.get('/reconciliation', 'data/reconciliation.json')
      const report = parse(ReconciliationReport, payload, url)
      checkVersion(report.contract_version, url)
      return report
    })
  }

  dataset<I extends DatasetId>(id: I): Promise<LoadedDataset<SchemaOf<I>>> {
    return this.memo(`dataset:${id}`, async () => {
      const manifest = await this.manifest()
      const entry = manifest.datasets.find((d) => d.id === id)
      if (!entry) throw new DataError(`dataset ${id} is not in the manifest`, 'manifest')
      const expected = DATASETS[id]
      if (entry.row_schema !== expected) {
        throw new DataError(`manifest says ${id} holds ${entry.row_schema}, registry says ${expected}`, entry.path)
      }

      const { payload, url } = await this.get(`/datasets/${encodeURIComponent(id)}`, entry.path)
      const envelope = parse(DatasetEnvelope, payload, url)
      checkVersion(envelope.contract_version, url)
      if (envelope.id !== id || envelope.row_schema !== expected) {
        throw new DataError(`envelope is ${envelope.id}/${envelope.row_schema}, expected ${id}/${expected}`, url)
      }
      const rows = parse(z.array(ROW_SCHEMAS[expected]), envelope.rows, url) as RowOf<SchemaOf<I>>[]
      if (rows.length !== entry.row_count) {
        throw new DataError(`${rows.length} rows but the manifest records ${entry.row_count}`, url)
      }
      return { entry, rows }
    })
  }

  private memo<T>(key: string, load: () => Promise<T>): Promise<T> {
    let hit = this.cache.get(key) as Promise<T> | undefined
    if (!hit) {
      hit = load()
      hit.catch(() => this.cache.delete(key))
      this.cache.set(key, hit)
    }
    return hit
  }

  private async get(apiPath: string, staticPath: string): Promise<{ payload: unknown; url: string }> {
    if (this.currentMode === 'api' && this.apiBase) {
      const url = join(this.apiBase, apiPath)
      try {
        return { payload: await this.fetchJson(url), url }
      } catch (err) {
        if (!(err instanceof Unreachable)) throw err
        console.warn(`[data] API unreachable at ${this.apiBase}; falling back to static files`, err.cause)
        this.currentMode = 'static'
      }
    }
    const url = join(this.staticBase, staticPath)
    try {
      return { payload: await this.fetchJson(url), url }
    } catch (err) {
      if (err instanceof Unreachable) throw new DataError('static data file could not be fetched', url, { cause: err.cause })
      throw err
    }
  }

  private async fetchJson(url: string): Promise<unknown> {
    let res: Response
    try {
      res = await this.fetchImpl(url, { headers: { Accept: 'application/json' }, cache: 'no-cache' })
    } catch (cause) {
      throw new Unreachable('network error', { cause })
    }
    if (res.status >= 500) throw new Unreachable(`HTTP ${res.status}`, { cause: new Error(`HTTP ${res.status}`) })
    if (!res.ok) throw new DataError(`HTTP ${res.status}`, url)
    try {
      return await res.json()
    } catch (cause) {
      throw new DataError('response is not valid JSON', url, { cause })
    }
  }
}

export function clientFromEnv(): DataClient {
  return new DataClient({
    apiBase: import.meta.env.VITE_API_BASE || null,
    staticBase: import.meta.env.BASE_URL,
  })
}
