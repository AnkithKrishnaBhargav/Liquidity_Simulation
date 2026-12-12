import { toPng } from 'html-to-image'
import { tokenValue } from './theme'

function csvCell(v: unknown): string {
  if (v == null) return ''
  const s = typeof v === 'object' ? JSON.stringify(v) : String(v)
  return /[",\r\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s
}

export function toCsv(rows: Record<string, unknown>[]): string {
  if (!rows.length) return ''
  const columns = [...new Set(rows.flatMap((r) => Object.keys(r)))]
  return [columns.join(','), ...rows.map((r) => columns.map((c) => csvCell(r[c])).join(','))].join('\n') + '\n'
}

function download(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob)
  const a = document.createElement('a')
  a.href = url
  a.download = filename
  a.click()
  setTimeout(() => URL.revokeObjectURL(url), 1000)
}

export function downloadCsv(rows: Record<string, unknown>[], filename: string): void {
  download(new Blob([toCsv(rows)], { type: 'text/csv;charset=utf-8' }), filename)
}

/** Rasterise a DOM node (elements marked data-export-ignore are left out). */
export async function downloadPng(node: HTMLElement, filename: string): Promise<void> {
  const dataUrl = await toPng(node, {
    pixelRatio: 2,
    backgroundColor: tokenValue('surface'),
    filter: (el) => !(el instanceof HTMLElement && el.dataset.exportIgnore !== undefined),
  })
  const res = await fetch(dataUrl)
  download(await res.blob(), filename)
}

export function slug(s: string): string {
  return s
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, '-')
    .replace(/^-|-$/g, '')
}
