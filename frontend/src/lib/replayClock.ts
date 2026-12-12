import { useEffect, useState, useSyncExternalStore } from 'react'

export interface ClockState {
  /** Fractional tick; integer parts are recorded ticks. */
  t: number
  playing: boolean
  speed: number
}

/**
 * Playback clock for tick replays. Canvas layers subscribe and redraw imperatively; React components
 * read derived primitives (the integer tick, playing, speed) so they re-render only when those change.
 */
export class ReplayClock {
  min: number
  max: number
  /** Ticks per second at 1x. */
  readonly tps: number
  private state: ClockState
  private readonly listeners = new Set<() => void>()
  private raf = 0
  private last = 0

  constructor(min: number, max: number, tps: number, t = min) {
    this.min = min
    this.max = max
    this.tps = tps
    this.state = { t: Math.max(min, Math.min(max, t)), playing: false, speed: 1 }
  }

  get = (): ClockState => this.state

  subscribe = (listener: () => void): (() => void) => {
    this.listeners.add(listener)
    return () => this.listeners.delete(listener)
  }

  private update(patch: Partial<ClockState>): void {
    this.state = { ...this.state, ...patch }
    this.listeners.forEach((l) => l())
  }

  setRange(min: number, max: number): void {
    this.min = min
    this.max = max
    this.update({ t: Math.max(min, Math.min(max, this.state.t)) })
  }

  seek(t: number): void {
    this.update({ t: Math.max(this.min, Math.min(this.max, t)) })
  }

  step(delta: number): void {
    this.pause()
    this.seek(Math.floor(this.state.t) + delta)
  }

  setSpeed(speed: number): void {
    this.update({ speed })
  }

  play(): void {
    if (this.state.playing) return
    if (this.state.t >= this.max) this.state = { ...this.state, t: this.min }
    this.last = performance.now()
    this.update({ playing: true })
    this.raf = requestAnimationFrame(this.loop)
  }

  pause(): void {
    this.cancel()
    if (this.state.playing) this.update({ playing: false })
  }

  private cancel(): void {
    if (this.raf) cancelAnimationFrame(this.raf)
    this.raf = 0
  }

  toggle(): void {
    if (this.state.playing) this.pause()
    else this.play()
  }

  dispose(): void {
    this.cancel()
    this.state = { ...this.state, playing: false }
  }

  private loop = (now: number): void => {
    const dt = Math.min(0.25, (now - this.last) / 1000)
    this.last = now
    const t = this.state.t + dt * this.tps * this.state.speed
    if (t >= this.max) {
      this.raf = 0
      this.update({ t: this.max, playing: false })
      return
    }
    this.update({ t })
    this.raf = requestAnimationFrame(this.loop)
  }
}

/** One clock per component lifetime; key the owner by its replay so a new replay gets a new clock. */
export function useReplayClock(min: number, max: number, tps: number, initial?: number): ReplayClock {
  const [clock] = useState(() => new ReplayClock(min, max, tps, initial))
  useEffect(() => () => clock.dispose(), [clock])
  return clock
}

/** Integer tick currently displayed. */
export function useClockTick(clock: ReplayClock): number {
  return useSyncExternalStore(clock.subscribe, () => Math.floor(clock.get().t))
}

export function useClockPlaying(clock: ReplayClock): boolean {
  return useSyncExternalStore(clock.subscribe, () => clock.get().playing)
}

export function useClockSpeed(clock: ReplayClock): number {
  return useSyncExternalStore(clock.subscribe, () => clock.get().speed)
}
