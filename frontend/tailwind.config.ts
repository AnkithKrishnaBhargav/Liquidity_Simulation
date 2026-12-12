import type { Config } from 'tailwindcss'
import plugin from 'tailwindcss/plugin'

/**
 * Design tokens. Each theme is a full palette; the plugin writes it out as `--tok-*` CSS variables
 * (dark on :root, light under [data-theme=light]) and every Tailwind colour points at a variable,
 * so switching theme is one attribute change and SVG charts can use the same tokens.
 *
 * bid = teal, ask = amber, crisis = one hot magenta. No red/green pair anywhere: state is always
 * carried by text or shape as well as colour.
 */
const themes = {
  dark: {
    bg: '#07080a',
    surface: '#0d0f12',
    raised: '#14171b',
    border: '#22262d',
    grid: '#1a1d22',
    text: '#e4e7eb',
    muted: '#959ca6',
    // faint kept ≥ 4.5:1 on raised for WCAG AA body text
    faint: '#7a828c',
    bid: '#2ec4b6',
    ask: '#f2a541',
    crisis: '#ff3d81',
    focus: '#8ab4ff',
  },
  light: {
    bg: '#f5f5f2',
    surface: '#ffffff',
    raised: '#eeeeea',
    border: '#d6d6cf',
    grid: '#e6e6e0',
    text: '#14161a',
    muted: '#555c66',
    faint: '#646b74',
    bid: '#096e65',
    ask: '#8f5300',
    crisis: '#cc0f55',
    focus: '#0b5cd5',
  },
} as const

export type Token = keyof (typeof themes)['dark']

const vars = (palette: Record<string, string>) =>
  Object.fromEntries(Object.entries(palette).map(([k, v]) => [`--tok-${k}`, v]))

export default {
  content: ['./index.html', './src/**/*.{ts,tsx}'],
  theme: {
    colors: {
      transparent: 'transparent',
      current: 'currentColor',
      ...Object.fromEntries(Object.keys(themes.dark).map((k) => [k, `var(--tok-${k})`])),
    },
    fontFamily: {
      sans: ['"Inter Variable"', 'Inter', 'system-ui', '"Segoe UI"', 'sans-serif'],
      mono: ['"JetBrains Mono Variable"', '"JetBrains Mono"', 'ui-monospace', 'Consolas', 'monospace'],
    },
    extend: {
      fontSize: { '2xs': ['0.6875rem', { lineHeight: '1rem' }] },
      borderRadius: { panel: '6px' },
    },
  },
  plugins: [
    plugin(({ addBase }) => {
      addBase({
        ':root': { ...vars(themes.dark), colorScheme: 'dark' },
        '[data-theme="light"]': { ...vars(themes.light), colorScheme: 'light' },
      })
    }),
  ],
} satisfies Config
