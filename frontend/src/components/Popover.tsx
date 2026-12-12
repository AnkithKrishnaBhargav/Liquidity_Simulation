import { useEffect, useId, useRef, useState, type ReactNode } from 'react'

interface PopoverProps {
  label: ReactNode
  /** Accessible name for the trigger when the label is an icon. */
  ariaLabel?: string
  title: string
  children: ReactNode
  align?: 'left' | 'right'
}

export function Popover({ label, ariaLabel, title, children, align = 'right' }: PopoverProps) {
  const [open, setOpen] = useState(false)
  const id = useId()
  const root = useRef<HTMLDivElement>(null)
  const trigger = useRef<HTMLButtonElement>(null)

  useEffect(() => {
    if (!open) return
    const onDown = (e: PointerEvent) => {
      if (!root.current?.contains(e.target as Node)) setOpen(false)
    }
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        setOpen(false)
        trigger.current?.focus()
      }
    }
    document.addEventListener('pointerdown', onDown)
    document.addEventListener('keydown', onKey)
    return () => {
      document.removeEventListener('pointerdown', onDown)
      document.removeEventListener('keydown', onKey)
    }
  }, [open])

  return (
    <div ref={root} className="relative">
      <button
        ref={trigger}
        type="button"
        aria-expanded={open}
        aria-controls={id}
        aria-label={ariaLabel}
        onClick={() => setOpen((o) => !o)}
        className="rounded border border-border px-2 py-0.5 text-2xs text-muted hover:bg-raised hover:text-text aria-expanded:bg-raised aria-expanded:text-text"
      >
        {label}
      </button>
      {open && (
        <div
          id={id}
          role="dialog"
          aria-label={title}
          className={`absolute top-full z-30 mt-1 w-[min(28rem,85vw)] rounded-panel border border-border bg-surface p-3 shadow-2xl shadow-black/40 ${
            align === 'right' ? 'right-0' : 'left-0'
          }`}
        >
          {children}
        </div>
      )}
    </div>
  )
}
