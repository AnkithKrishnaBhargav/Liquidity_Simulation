/**
 * Price vs liquidity recovery for one recorded episode.
 *
 * 'code' reproduces python/distributed/recovery.py, the analyser behind the S3/S4 divergence gaps.
 * 'specified' is the stricter rule (book depth >= 80% of baseline and spread <= 1.5 S0, held for 5
 * ticks); it needs per-tick depth, so liquidity recovery is undefined when depth is not recorded.
 */
export type RecoveryRule = 'code' | 'specified'

export interface RecoveryInput {
  ticks: number[]
  price: number[]
  spread: (number | null)[]
  /** Composite liquidity index (the code's liquidity measure). */
  liquidity: number[]
  /** Total book depth per tick, if recorded. */
  depth: (number | null)[] | null
  shockTick: number
}

export interface RecoveryResult {
  rule: RecoveryRule
  refTick: number
  p0: number
  s0: number
  cli0: number
  d0: number | null
  /** First tick (>= shock) at which price is recovered, or null. */
  tPrice: number | null
  /** First tick at which liquidity is recovered, or null (never, or not evaluable). */
  tLiq: number | null
  /** Why tLiq is null when it is not a plain "never recovered". */
  liqUnavailable: string | null
  /** 'specified' only: first tick of a 5-tick run with spread <= 1.5 S0 (the part that can be evaluated). */
  tSpread: number | null
  gap: number | null
}

export const PRICE_FRACTION = 0.98
export const LIQ_FRACTION = 0.8
export const SPREAD_MULTIPLE = 1.5
export const SUSTAIN_TICKS = 5
/** Absolute fallbacks in recovery.py: spread <= 0.15 or liquidity index >= 0.50 also count. */
export const CODE_SPREAD_FLOOR = 0.15
export const CODE_CLI_FLOOR = 0.5

export function computeRecovery(x: RecoveryInput, rule: RecoveryRule): RecoveryResult | null {
  const ref = x.ticks.reduce((best, t, i) => (t < x.shockTick ? i : best), -1)
  const s0 = ref >= 0 ? x.spread[ref] : null
  if (ref < 0 || s0 == null) return null
  const p0 = x.price[ref]
  const cli0 = x.liquidity[ref]
  const d0 = x.depth?.[ref] ?? null
  const post = x.ticks.map((_, i) => i).filter((i) => x.ticks[i] >= x.shockTick)

  const priceOk = (i: number) => x.price[i] >= PRICE_FRACTION * p0
  const iPrice = post.find(priceOk)
  const tPrice = iPrice == null ? null : x.ticks[iPrice]

  let tLiq: number | null = null
  let tSpread: number | null = null
  let liqUnavailable: string | null = null

  if (rule === 'code') {
    const ok = (i: number) => {
      const s = x.spread[i]
      const spreadOk = s != null && (s <= SPREAD_MULTIPLE * s0 || s <= CODE_SPREAD_FLOOR)
      const cliOk = x.liquidity[i] >= LIQ_FRACTION * cli0 || x.liquidity[i] >= CODE_CLI_FLOOR
      return spreadOk && cliOk
    }
    const i = post.find(ok)
    tLiq = i == null ? null : x.ticks[i]
  } else {
    const spreadOk = (i: number) => x.spread[i] != null && (x.spread[i] as number) <= SPREAD_MULTIPLE * s0
    tSpread = firstSustained(post, spreadOk, x.ticks)
    const depth = x.depth
    if (!depth || d0 == null || depth.every((d) => d == null)) {
      liqUnavailable = 'per-tick book depth is not recorded for this episode'
    } else {
      const both = (i: number) => spreadOk(i) && depth[i] != null && (depth[i] as number) >= LIQ_FRACTION * d0
      tLiq = firstSustained(post, both, x.ticks)
    }
  }
  return { rule, refTick: x.ticks[ref], p0, s0, cli0, d0, tPrice, tLiq, liqUnavailable, tSpread, gap: tPrice != null && tLiq != null ? tLiq - tPrice : null }
}

/** First tick of a run of SUSTAIN_TICKS consecutive indices satisfying ok. */
function firstSustained(idx: number[], ok: (i: number) => boolean, ticks: number[]): number | null {
  let run = 0
  for (let k = 0; k < idx.length; k++) {
    run = ok(idx[k]) ? run + 1 : 0
    if (run >= SUSTAIN_TICKS) return ticks[idx[k - SUSTAIN_TICKS + 1]]
  }
  return null
}
