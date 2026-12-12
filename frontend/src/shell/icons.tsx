const common = {
  width: 18,
  height: 18,
  viewBox: '0 0 24 24',
  fill: 'none',
  stroke: 'currentColor',
  strokeWidth: 1.6,
  strokeLinecap: 'round' as const,
  strokeLinejoin: 'round' as const,
  'aria-hidden': true,
}

export const IconOverview = () => (
  <svg {...common}>
    <rect x="3" y="3" width="7" height="9" rx="1" />
    <rect x="14" y="3" width="7" height="5" rx="1" />
    <rect x="14" y="12" width="7" height="9" rx="1" />
    <rect x="3" y="16" width="7" height="5" rx="1" />
  </svg>
)

export const IconSimulator = () => (
  <svg {...common}>
    <path d="M4 7h7M4 11h5M4 15h8M13 7h7M15 11h5M12 15h8" />
    <path d="M12 3v18" strokeDasharray="2 2" />
  </svg>
)

export const IconCrisis = () => (
  <svg {...common}>
    <path d="M3 6l5 5 4-3 4 7 5-9" />
    <path d="M3 20h18" />
  </svg>
)

export const IconRecovery = () => (
  <svg {...common}>
    <path d="M3 17c3 0 4-10 8-10s4 6 10 6" />
    <path d="M17 9l4 4-4 4" />
  </svg>
)

export const IconMore = () => (
  <svg {...common}>
    <circle cx="5" cy="12" r="1.5" />
    <circle cx="12" cy="12" r="1.5" />
    <circle cx="19" cy="12" r="1.5" />
  </svg>
)

export const IconSun = () => (
  <svg {...common}>
    <circle cx="12" cy="12" r="4" />
    <path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4" />
  </svg>
)

export const IconMoon = () => (
  <svg {...common}>
    <path d="M20 14.5A8 8 0 0 1 9.5 4a8 8 0 1 0 10.5 10.5z" />
  </svg>
)
