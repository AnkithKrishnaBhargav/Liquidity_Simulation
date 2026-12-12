import { format } from 'd3-format'
import type { Regime } from '../data/schemas'

/** Spreads at or above this are the engine's empty-book sentinel (999999), not a price. */
export const SENTINEL_SPREAD = 1e5

export const DASH = '—'

const intFmt = format(',d')
const sci = format('.2e')

export function fmtInt(x: number | null | undefined): string {
  return x == null ? DASH : intFmt(x)
}

export function fmtNum(x: number | null | undefined, digits = 2): string {
  return x == null ? DASH : format(`,.${digits}f`)(x)
}

/** Fixed digits for ordinary magnitudes, scientific for very small or very large ones. */
export function fmtAuto(x: number | null | undefined, sig = 3): string {
  if (x == null) return DASH
  const a = Math.abs(x)
  if (a !== 0 && (a < 1e-3 || a >= 1e7)) return format(`.${sig - 1}e`)(x)
  return format(`,.${sig}~r`)(x)
}

/** Values already in percent units (0–100). */
export function fmtPct(x: number | null | undefined, digits = 1): string {
  return x == null ? DASH : `${format(`.${digits}f`)(x)}%`
}

/** Probabilities in 0–1, shown as a proportion. */
export function fmtProb(p: number | null | undefined, digits = 2): string {
  return p == null ? DASH : format(`.${digits}f`)(p)
}

export function fmtCI(lo: number | null | undefined, hi: number | null | undefined, digits = 3): string {
  if (lo == null || hi == null) return DASH
  return `[${format(`.${digits}f`)(lo)}, ${format(`.${digits}f`)(hi)}]`
}

/** p-values: 0 in the data is floating-point underflow, not a true zero. */
export function fmtP(p: number | null | undefined): string {
  if (p == null) return DASH
  if (p === 0) return '< 1e-15'
  return p < 1e-3 ? sci(p) : format('.3f')(p)
}

export function fmtSpread(s: number | null | undefined, digits = 2): string {
  if (s == null) return DASH
  return s >= SENTINEL_SPREAD ? 'book emptied (∞)' : fmtNum(s, digits)
}

export function fmtTimes(x: number | null | undefined, digits = 2): string {
  return x == null ? DASH : `${format(`.${digits}f`)(x)}×`
}

export function fmtShortSha(sha: string | null | undefined, n = 7): string {
  return sha ? sha.slice(0, n) : DASH
}

const REGIME_LABELS: Record<Regime, string> = {
  BASELINE: 'Baseline',
  SELL_SHOCK: 'Sell shock',
  LIQUIDITY_FREEZE: 'Liquidity freeze',
  VOLATILITY_SPIKE: 'Volatility spike',
  MARKET_PANIC: 'Market panic',
}

export function regimeLabel(r: Regime): string {
  return REGIME_LABELS[r]
}

export const REGIME_ORDER: Regime[] = ['BASELINE', 'SELL_SHOCK', 'VOLATILITY_SPIKE', 'LIQUIDITY_FREEZE', 'MARKET_PANIC']

export function listJoin(items: string[]): string {
  if (items.length <= 1) return items.join('')
  return `${items.slice(0, -1).join(', ')} and ${items[items.length - 1]}`
}
