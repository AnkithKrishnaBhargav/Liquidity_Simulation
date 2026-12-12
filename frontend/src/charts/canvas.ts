import type { Token } from '../../tailwind.config'
import { tokenValue, useTheme, type Theme } from '../lib/theme'

/** Size a canvas for the device pixel ratio and return a context scaled to CSS pixels. */
export function prepareCanvas(canvas: HTMLCanvasElement, width: number, height: number): CanvasRenderingContext2D | null {
  const dpr = Math.min(3, window.devicePixelRatio || 1)
  const w = Math.max(1, Math.round(width * dpr))
  const h = Math.max(1, Math.round(height * dpr))
  if (canvas.width !== w) canvas.width = w
  if (canvas.height !== h) canvas.height = h
  canvas.style.width = `${width}px`
  canvas.style.height = `${height}px`
  const ctx = canvas.getContext('2d')
  if (!ctx) return null
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
  ctx.clearRect(0, 0, width, height)
  return ctx
}

export type Palette = Record<Token, string>

const TOKENS: Token[] = ['bg', 'surface', 'raised', 'border', 'grid', 'text', 'muted', 'faint', 'bid', 'ask', 'crisis', 'focus']
const palettes = new Map<Theme, Palette>()

/** Resolved token colours for a theme (read from the document once the theme is applied). */
export function paletteFor(theme: Theme): Palette {
  let p = palettes.get(theme)
  if (!p) {
    p = Object.fromEntries(TOKENS.map((t) => [t, tokenValue(t)])) as Palette
    palettes.set(theme, p)
  }
  return p
}

export function usePalette(): Palette {
  const [theme] = useTheme()
  return paletteFor(theme)
}

export const MONO = '10px "JetBrains Mono Variable", ui-monospace, monospace'
export const SANS = '10px "Inter Variable", ui-sans-serif, system-ui, sans-serif'

/**
 * Screen-space polyline for a series, decimated to at most four points per pixel column (first,
 * min, max, last), which keeps every extreme visible. NaN pairs mark gaps (null values).
 * Cost is O(n) once per layout; the result is reused for every animation frame.
 */
export function polyline(
  xs: ArrayLike<number>,
  ys: ArrayLike<number | null>,
  xToPx: (x: number) => number,
  yToPx: (y: number) => number,
): Float64Array {
  const n = xs.length
  const out: number[] = []
  const push = (x: number, y: number) => out.push(x, y)
  const gap = () => {
    if (out.length && !Number.isNaN(out[out.length - 1])) push(NaN, NaN)
  }
  const px0 = n ? xToPx(xs[0]) : 0
  const pxN = n ? xToPx(xs[n - 1]) : 0
  const dense = n > 4 * Math.max(1, Math.abs(pxN - px0))
  if (!dense) {
    for (let i = 0; i < n; i++) {
      const y = ys[i]
      if (y == null || !Number.isFinite(y)) gap()
      else push(xToPx(xs[i]), yToPx(y))
    }
    return Float64Array.from(out)
  }
  let col = NaN
  let first = 0
  let last = 0
  let min = Infinity
  let max = -Infinity
  let has = false
  const flush = () => {
    if (!has) return
    push(col, yToPx(first))
    push(col, yToPx(min))
    push(col, yToPx(max))
    push(col, yToPx(last))
  }
  for (let i = 0; i < n; i++) {
    const y = ys[i]
    const c = Math.round(xToPx(xs[i]))
    if (c !== col) {
      flush()
      col = c
      has = false
      min = Infinity
      max = -Infinity
    }
    if (y == null || !Number.isFinite(y)) {
      flush()
      has = false
      min = Infinity
      max = -Infinity
      gap()
      continue
    }
    if (!has) first = y
    last = y
    if (y < min) min = y
    if (y > max) max = y
    has = true
  }
  flush()
  return Float64Array.from(out)
}

export function strokePolyline(ctx: CanvasRenderingContext2D, pts: Float64Array): void {
  ctx.beginPath()
  let pen = false
  for (let i = 0; i < pts.length; i += 2) {
    const x = pts[i]
    const y = pts[i + 1]
    if (Number.isNaN(x)) {
      pen = false
      continue
    }
    if (pen) ctx.lineTo(x, y)
    else ctx.moveTo(x, y)
    pen = true
  }
  ctx.stroke()
}

/** Filled band between lo and hi, broken at nulls. */
export function fillBand(
  ctx: CanvasRenderingContext2D,
  xs: ArrayLike<number>,
  lo: ArrayLike<number | null>,
  hi: ArrayLike<number | null>,
  xToPx: (x: number) => number,
  yToPx: (y: number) => number,
): void {
  const top = polyline(xs, hi, xToPx, yToPx)
  const bottom = polyline(xs, lo, xToPx, yToPx)
  const segments = (p: Float64Array) => {
    const segs: number[][] = [[]]
    for (let i = 0; i < p.length; i += 2) {
      if (Number.isNaN(p[i])) segs.push([])
      else segs[segs.length - 1].push(p[i], p[i + 1])
    }
    return segs.filter((s) => s.length >= 4)
  }
  const ts = segments(top)
  const bs = segments(bottom)
  ts.forEach((t, k) => {
    const b = bs[k]
    if (!b) return
    ctx.beginPath()
    ctx.moveTo(t[0], t[1])
    for (let i = 2; i < t.length; i += 2) ctx.lineTo(t[i], t[i + 1])
    for (let i = b.length - 2; i >= 0; i -= 2) ctx.lineTo(b[i], b[i + 1])
    ctx.closePath()
    ctx.fill()
  })
}

export function hatch(ctx: CanvasRenderingContext2D, x: number, y: number, w: number, h: number, color: string): void {
  ctx.save()
  ctx.beginPath()
  ctx.rect(x, y, w, h)
  ctx.clip()
  ctx.strokeStyle = color
  ctx.lineWidth = 1
  ctx.beginPath()
  for (let d = -h; d < w; d += 6) {
    ctx.moveTo(x + d, y + h)
    ctx.lineTo(x + d + h, y)
  }
  ctx.stroke()
  ctx.restore()
}
