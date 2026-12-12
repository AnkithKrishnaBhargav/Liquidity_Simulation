import { createContext, useCallback, useContext, useEffect, useState } from 'react'
import { clientFromEnv, type DataClient, type LoadedDataset } from './client'
import type { DatasetId, SchemaOf } from './registry'
import type { Manifest, ReconciliationReport } from './schemas'

export const DataClientContext = createContext<DataClient>(clientFromEnv())

export function useDataClient(): DataClient {
  return useContext(DataClientContext)
}

export type Loadable<T> =
  | { status: 'loading' }
  | { status: 'ready'; data: T }
  | { status: 'error'; error: Error; retry: () => void }

type Settled<T> = { status: 'ready'; data: T } | { status: 'error'; error: Error }

function useLoad<T>(key: string, load: () => Promise<T>): Loadable<T> {
  const [attempt, setAttempt] = useState(0)
  const token = `${key}#${attempt}`
  const [state, setState] = useState<{ token: string; value: Settled<T> } | null>(null)
  const retry = useCallback(() => setAttempt((a) => a + 1), [])

  useEffect(() => {
    let live = true
    load().then(
      (data) => live && setState({ token, value: { status: 'ready', data } }),
      (error: unknown) =>
        live &&
        setState({ token, value: { status: 'error', error: error instanceof Error ? error : new Error(String(error)) } }),
    )
    return () => {
      live = false
    }
  }, [token, load])

  if (!state || state.token !== token) return { status: 'loading' }
  return state.value.status === 'error' ? { ...state.value, retry } : state.value
}

export function useManifest(): Loadable<Manifest> {
  const client = useDataClient()
  return useLoad('manifest', useCallback(() => client.manifest(), [client]))
}

export function useReconciliation(): Loadable<ReconciliationReport> {
  const client = useDataClient()
  return useLoad('reconciliation', useCallback(() => client.reconciliation(), [client]))
}

export function useDataset<I extends DatasetId>(id: I): Loadable<LoadedDataset<SchemaOf<I>>> {
  const client = useDataClient()
  return useLoad(id, useCallback(() => client.dataset(id), [client, id]))
}

export type DatasetTuple<I extends readonly DatasetId[]> = { [K in keyof I]: LoadedDataset<SchemaOf<I[K]>> }

/** Several datasets at once; ready only when all of them are. */
export function useDatasets<const I extends readonly DatasetId[]>(...ids: I): Loadable<DatasetTuple<I>> {
  const client = useDataClient()
  const key = ids.join(',')
  const load = useCallback(
    () => Promise.all(key.split(',').map((id) => client.dataset(id as DatasetId))) as Promise<DatasetTuple<I>>,
    [client, key],
  )
  return useLoad(key, load)
}

/** Combine independent loadables; the first error wins, otherwise loading until all are ready. */
export function all<A, B>(a: Loadable<A>, b: Loadable<B>): Loadable<[A, B]> {
  if (a.status === 'error') return a
  if (b.status === 'error') return b
  if (a.status === 'loading' || b.status === 'loading') return { status: 'loading' }
  return { status: 'ready', data: [a.data, b.data] }
}
