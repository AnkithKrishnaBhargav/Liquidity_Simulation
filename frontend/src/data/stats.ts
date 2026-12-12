/** Mirror of api/stats.py; both are tested against api/tests/fixtures/wilson_cases.json. */

export const Z_95 = 1.959963984540054

/** Wilson score interval for k successes in n trials (clamped to [0, 1]). */
export function wilsonInterval(k: number, n: number, z: number = Z_95): [number, number] {
  if (!Number.isInteger(k) || !Number.isInteger(n)) throw new RangeError('k and n must be integers')
  if (n <= 0) throw new RangeError('n must be positive')
  if (k < 0 || k > n) throw new RangeError(`k=${k} outside [0, n=${n}]`)
  const p = k / n
  const denom = 1 + (z * z) / n
  const centre = (p + (z * z) / (2 * n)) / denom
  const half = (z * Math.sqrt((p * (1 - p)) / n + (z * z) / (4 * n * n))) / denom
  return [Math.max(0, centre - half), Math.min(1, centre + half)]
}

/** Recover the integer count k from p = k/n, or throw if p is not a multiple of 1/n. */
export function inferK(p: number, n: number, tol = 1e-6): number {
  const k = Math.round(p * n)
  if (Math.abs(p * n - k) > tol * Math.max(1, n)) {
    throw new RangeError(`collapse_prob=${p} is not k/n for n=${n} (p*n=${p * n})`)
  }
  return k
}
