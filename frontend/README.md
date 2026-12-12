# Liquidity Lab (frontend)

Vite + React + TypeScript UI for the agent-based limit-order-book crisis experiments. Every plotted number comes from `public/data/`, which is produced by `python -m api.ingest`.

## Run locally

```bash
# from repo root — regenerate the typed data layer when sources change
python -m api.ingest

cd frontend
npm install
npm run verify-data   # rehash datasets against manifest.json
npm run dev           # http://localhost:5173/
```

## Checks

```bash
npm run lint
npm run test          # vitest (node)
npm run build
npm run preview       # serves dist/
npm run test:e2e      # Playwright smoke per route (serves dist/ via preview)
# First time only:
npx playwright install chromium
# If the bundled browser install hangs on Windows, use system Chrome:
#   set PW_CHANNEL=chrome&& npm run test:e2e
```

## Static deploy

The build is a static SPA (`dist/`). Deep links work offline because Vite copies `index.html` to `404.html` for GitHub Pages, and `vercel.json` rewrites all paths to `index.html` on Vercel.

**Vercel** (root directory = `frontend`):

```bash
cd frontend
npm run build
# or: vercel --prod
```

**GitHub Pages** (project site under `/<repo>/`):

```bash
cd frontend
BASE_PATH=/Mjr_Proj/ npm run build
# publish frontend/dist (see .github/workflows/pages.yml)
```

Set `BASE_PATH` to your repository name with leading and trailing slashes. Omit it (or use `/`) for a custom domain or Vercel.

## Routes

| Path | Role |
|------|------|
| `/` | Overview / findings |
| `/simulator` | Recorded tick replay |
| `/crisis` | Phase maps, density, thresholds, ablation |
| `/recovery` | Divergence gap, depth, outcomes |
| `/more?tab=econometrics` | VPIN, Kyle λ, VaR/CVaR, CSD, surface fit |
| `/more?tab=scale` | Compute, scaling, execution modes, architecture |
| `/more?tab=integrity` | Provenance, reconciliation, reproduce commands |
