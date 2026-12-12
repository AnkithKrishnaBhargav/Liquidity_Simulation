import { copyFileSync } from 'node:fs'
import { resolve } from 'node:path'
import tailwindcss from '@tailwindcss/vite'
import react from '@vitejs/plugin-react'
import { defineConfig, type Plugin } from 'vitest/config'

// GitHub Pages has no SPA rewrites: serving index.html as 404.html lets deep links like /crisis load.
const spaFallback = (): Plugin => ({
  name: 'spa-404-fallback',
  apply: 'build',
  writeBundle(options) {
    const dir = options.dir ?? 'dist'
    copyFileSync(resolve(dir, 'index.html'), resolve(dir, '404.html'))
  },
})

// BASE_PATH is the sub-path the static build is served from, e.g. "/Mjr_Proj/" on GitHub Pages.
export default defineConfig({
  base: process.env.BASE_PATH ?? '/',
  plugins: [react(), tailwindcss(), spaFallback()],
  test: {
    include: ['src/**/*.test.ts'],
    environment: 'node',
  },
})
