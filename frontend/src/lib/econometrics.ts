/**
 * Client-side recomputation of VPIN and rolling AR(1) from tick telemetry, matching
 * python/analytics/advanced_econometrics.py (bucket_size=50 / window=15 for VPIN;
 * window=15 for CSD). Series are not exported in econometrics_s1_seed3000.json.
 */

export const VPIN_ALERT = 0.4
export const CSD_THRESHOLD = 0.7
export const VPIN_BUCKET = 50
export const VPIN_WINDOW = 15
export const CSD_WINDOW = 15

export interface VpinResult {
  series: { bucket: number; vpin: number }[]
  mean: number
  max: number
  alert: boolean
  numBuckets: number
  status: 'valid' | 'insufficient_data'
}

/** Volume-synchronised probability of informed trading, tick-rule signed. */
export function calculateVpin(prices: number[], volumes: (number | null)[], bucketSize = VPIN_BUCKET, window = VPIN_WINDOW): VpinResult {
  const px: number[] = []
  const vol: number[] = []
  for (let i = 0; i < prices.length; i++) {
    const v = volumes[i]
    if (v == null || !(v > 0) || !(prices[i] > 0) || !Number.isFinite(prices[i])) continue
    px.push(prices[i])
    vol.push(v)
  }
  const empty = (status: VpinResult['status'], n = 0): VpinResult => ({
    series: [],
    mean: 0,
    max: 0,
    alert: false,
    numBuckets: n,
    status,
  })
  if (px.length < 2) return empty('insufficient_data')

  const signs = new Float64Array(px.length)
  signs[0] = 1
  let sign = 1
  for (let i = 1; i < px.length; i++) {
    const d = px[i] - px[i - 1]
    if (d > 1e-6) sign = 1
    else if (d < -1e-6) sign = -1
    signs[i] = sign
  }

  const buy: number[] = []
  const sell: number[] = []
  let curBuy = 0
  let curSell = 0
  let acc = 0
  for (let i = 0; i < vol.length; i++) {
    let left = vol[i]
    while (left > 0) {
      const need = bucketSize - acc
      const take = Math.min(left, need)
      if (signs[i] > 0) curBuy += take
      else curSell += take
      acc += take
      left -= take
      if (acc >= bucketSize) {
        buy.push(curBuy)
        sell.push(curSell)
        curBuy = 0
        curSell = 0
        acc = 0
      }
    }
  }

  if (buy.length < window) {
    const diffs = buy.map((b, i) => Math.abs(b - sell[i]))
    const meanDiff = diffs.length ? diffs.reduce((a, b) => a + b, 0) / diffs.length : 0
    const v = bucketSize > 0 ? meanDiff / bucketSize : 0
    return {
      series: buy.length ? [{ bucket: 0, vpin: v }] : [],
      mean: v,
      max: v,
      alert: false,
      numBuckets: buy.length,
      status: 'insufficient_data',
    }
  }

  const series: { bucket: number; vpin: number }[] = []
  for (let t = window; t <= buy.length; t++) {
    let imb = 0
    for (let k = t - window; k < t; k++) imb += Math.abs(buy[k] - sell[k])
    series.push({ bucket: t - window, vpin: imb / (window * bucketSize) })
  }
  const vals = series.map((s) => s.vpin)
  const mean = vals.reduce((a, b) => a + b, 0) / vals.length
  const max = Math.max(...vals)
  return { series, mean, max, alert: max > VPIN_ALERT, numBuckets: buy.length, status: 'valid' }
}

export interface Ar1Result {
  /** Tick at the end of each rolling window. */
  series: { tick: number; ar1: number }[]
  max: number
  final: number
  preMax: number
  postMax: number
}

/** Rolling lag-1 autocorrelation of a series (liquidity index for CSD). */
export function rollingAr1(values: number[], ticks: number[], window = CSD_WINDOW, shockTick: number | null = 40): Ar1Result {
  const series: { tick: number; ar1: number }[] = []
  if (values.length < window + 2) return { series, max: 0, final: 0, preMax: 0, postMax: 0 }

  for (let t = window; t < values.length; t++) {
    let mean = 0
    for (let i = t - window; i < t; i++) mean += values[i]
    mean /= window
    let var_ = 0
    let cov = 0
    for (let i = t - window; i < t; i++) {
      const d = values[i] - mean
      var_ += d * d
    }
    var_ /= window
    if (var_ > 1e-9) {
      for (let i = t - window + 1; i < t; i++) cov += (values[i] - mean) * (values[i - 1] - mean)
      cov /= window
      series.push({ tick: ticks[t] ?? t, ar1: Math.max(-1, Math.min(1, cov / var_)) })
    } else {
      series.push({ tick: ticks[t] ?? t, ar1: 0 })
    }
  }

  const vals = series.map((s) => s.ar1)
  const max = vals.length ? Math.max(...vals) : 0
  const final = vals.length ? vals[vals.length - 1] : 0
  let preMax = 0
  let postMax = 0
  for (const s of series) {
    if (shockTick != null && s.tick < shockTick) preMax = Math.max(preMax, s.ar1)
    else postMax = Math.max(postMax, s.ar1)
  }
  return { series, max, final, preMax, postMax: postMax || max }
}

/**
 * Lead time of a VPIN / AR(1) alert before the first crash flag.
 * Returns null when there is no crash (or the series never crosses), so a "12–18 tick lead"
 * claim cannot be reproduced from a non-crashing seed.
 */
export function alertLeadTicks(
  series: { tick: number; value: number }[],
  threshold: number,
  crashTick: number | null,
): number | null {
  if (crashTick == null) return null
  for (const p of series) {
    if (p.value > threshold && p.tick < crashTick) return crashTick - p.tick
  }
  return null
}
