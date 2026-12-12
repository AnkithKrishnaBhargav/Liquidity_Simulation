import { useCallback, useLayoutEffect, useRef, useState, type KeyboardEvent, type RefObject } from 'react'
import type { Token } from '../../tailwind.config'

export const tok = (t: Token) => `var(--tok-${t})`

/** Sequential fill for a 0..1 heat value, mixed in oklab so it reads in both themes. */
export function heatFill(t: number | null): string {
  if (t == null) return 'transparent'
  const pct = Math.round(6 + Math.max(0, Math.min(1, t)) * 86)
  return `color-mix(in oklab, ${tok('crisis')} ${pct}%, ${tok('surface')})`
}

export type Shape = 'circle' | 'square' | 'diamond' | 'triangle'
export const SHAPES: Shape[] = ['circle', 'square', 'diamond', 'triangle']

/** Width of an element, tracked with ResizeObserver. */
export function useWidth<T extends HTMLElement>(): [RefObject<T | null>, number] {
  const ref = useRef<T>(null)
  const [width, setWidth] = useState(0)
  useLayoutEffect(() => {
    const el = ref.current
    if (!el) return
    setWidth(el.getBoundingClientRect().width)
    const ro = new ResizeObserver(([e]) => setWidth(e.contentRect.width))
    ro.observe(el)
    return () => ro.disconnect()
  }, [])
  return [ref, width]
}

/** Arrow/Home/End navigation over `count` items, active only while the chart has focus or hover. */
export function useIndexNav(count: number) {
  const [index, setIndex] = useState<number | null>(null)
  const onKeyDown = useCallback(
    (e: KeyboardEvent) => {
      if (!count) return
      const cur = index ?? -1
      let next: number | null = null
      if (e.key === 'ArrowRight' || e.key === 'ArrowDown') next = Math.min(count - 1, cur + 1)
      else if (e.key === 'ArrowLeft' || e.key === 'ArrowUp') next = Math.max(0, cur - 1)
      else if (e.key === 'Home') next = 0
      else if (e.key === 'End') next = count - 1
      else if (e.key === 'Escape') next = null
      else return
      e.preventDefault()
      setIndex(next)
    },
    [count, index],
  )
  return { index: index != null && index < count ? index : null, setIndex, onKeyDown }
}
