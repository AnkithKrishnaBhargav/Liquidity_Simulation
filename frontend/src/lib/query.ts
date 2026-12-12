import { useCallback, useMemo } from 'react'
import { useSearchParams } from 'react-router'
import { Regime } from '../data/schemas'

/** Query parameters shared by /simulator, /crisis and /recovery, so a selection survives navigation and links. */
export const SHARED_KEYS = ['regime', 'nmm', 'intensity', 'seed'] as const
export type SharedKey = (typeof SHARED_KEYS)[number]

export interface SharedParams {
  regime: Regime | null
  nmm: number | null
  intensity: number | null
  seed: number | null
}

export type ParamPatch = Record<string, string | number | null | undefined>

function num(v: string | null): number | null {
  if (v == null || v.trim() === '') return null
  const n = Number(v)
  return Number.isFinite(n) ? n : null
}

export function parseShared(sp: URLSearchParams): SharedParams {
  const r = Regime.safeParse(sp.get('regime'))
  return { regime: r.success ? r.data : null, nmm: num(sp.get('nmm')), intensity: num(sp.get('intensity')), seed: num(sp.get('seed')) }
}

/** Query string carrying the given values; null/undefined are dropped. */
export function toSearch(values: ParamPatch): string {
  const sp = new URLSearchParams()
  for (const [k, v] of Object.entries(values)) if (v != null && v !== '') sp.set(k, String(v))
  const s = sp.toString()
  return s ? `?${s}` : ''
}

/** The shared subset of the current query string, for links between views. */
export function sharedSearch(sp: URLSearchParams): string {
  return toSearch(Object.fromEntries(SHARED_KEYS.map((k) => [k, sp.get(k)])))
}

export function useQuery() {
  const [sp, setSp] = useSearchParams()
  const shared = useMemo(() => parseShared(sp), [sp])
  const get = useCallback((key: string) => sp.get(key), [sp])
  const set = useCallback(
    (patch: ParamPatch) =>
      setSp(
        (prev) => {
          const next = new URLSearchParams(prev)
          for (const [k, v] of Object.entries(patch)) {
            if (v == null || v === '') next.delete(k)
            else next.set(k, String(v))
          }
          return next
        },
        { replace: true, preventScrollReset: true },
      ),
    [setSp],
  )
  return { shared, get, set }
}
