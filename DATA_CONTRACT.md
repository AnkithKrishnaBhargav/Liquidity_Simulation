# Data contract

The UI never reads raw result files. `api/ingest.py` turns `research/results/` and `data/results/` into validated JSON in `frontend/public/data/`. The static site and the API both serve those same files.

```
research/results, data/results ──► api/ingest.py ──► frontend/public/data/*.json ──► static build (Pages/Vercel)
         (raw, checked for drift)    (validates)                                  └──► api/main.py (FastAPI)
```

## Commands

```bash
pip install -r api/requirements.txt
python api/ingest.py            # rebuild frontend/public/data (exit 2 on drift/integrity failure; nothing is written)
python api/ingest.py --check    # exit 1 if the committed output is stale
python -m pytest api/tests      # Python tests
uvicorn api.main:app --reload   # GET /datasets, /datasets/{id}, /manifest, /reconciliation; WS /ws/live (Phase 3 stub)

cd frontend && npm test         # Zod/pydantic contract + every data file parses
npm run dev                                      # static mode
VITE_API_BASE=http://localhost:8000 npm run dev  # API mode; falls back to static if the API is unreachable
BASE_PATH=/Mjr_Proj/ npm run build               # GitHub Pages sub-path; omit for Vercel
```

## Files

| File | Shape |
|---|---|
| `<dataset id>.json` | `{id, row_schema, contract_version, rows[]}` |
| `manifest.json` | One entry per dataset. Also: the study setups, and every scanned raw file that was not exported, with the reason |
| `reconciliation.json` | Cross-document facts (see below) |
| `contract.schema.json` | JSON Schema generated from `api/schemas.py` |

Row schemas: `SweepEpisode`, `SweepCell`, `AblationRow`, `ScalingRow`, `ExecutionModeRow`, `ComputeBenchRow`, `FeasibilityRow`, `EconometricsSummary`, `PPOEpisode`, `PPOEvalSummary`, `TickTelemetry`, `DepthSnapshotRow`.

The contract is defined twice and the two definitions are tested against each other:
- `api/schemas.py` (pydantic): validates the data at ingest and in the API.
- `frontend/src/data/schemas.ts` (Zod, with inferred TS types): validates every payload the UI loads.

## Conventions

- **Every field is always present.** A value the source does not contain is `null`, never omitted. Unknown keys are rejected on both sides, and NaN and ±∞ are rejected.
- **Units.**
  - Percentages are 0–100 (`max_drawdown`, `depth_depletion`, `cpu_utilization_pct`).
  - Probabilities are 0–1 (`collapse_prob`, `wilson_lo`, `wilson_hi`).
  - Prices are in dollars.
- **Empty book.** A spread ≥ 1e5 is the simulator's empty-book sentinel (999999). On cells, `peak_spread_sentinel` flags it. On ticks, it sets `book_empty`, and `bid`/`ask` are then null.
- **Telemetry.**
  - `mid` is the source `price` column, which is the env's `mid_price / 100`.
  - `bid` and `ask` are derived as `mid ∓ spread/2`.
  - Per-level depth `*_depth_l1..l5` is not recorded by any run, so it is always null and listed in the manifest's `unavailable_fields`.
- **Recovery split (since 1.1.0).** `price_recovery_rate`, `liquidity_recovery_rate`, `price_recovery_ticks` and `liquidity_recovery_ticks` on `SweepCell` are filled only for S3, the one study whose source reports them. They use the definitions in `python/distributed/recovery.py`: price recovered at the first post-shock tick with P ≥ 0.98·P₀; liquidity recovered at the first tick with liquidity index ≥ 0.80·CLI₀ (or ≥ 0.50) **and** spread ≤ 1.5·S₀ (or ≤ 0.15). Ticks are means over the recovered episodes only, so `recovery_gap_ticks` need not equal their difference.
- **Depth snapshots (since 1.1.0).** `regime`, `intensity` and `shock_tick` on `DepthSnapshotRow` are parsed from the `inject_shock` call in `run_order_book_depth_experiment`; ingest fails if that call stops matching.
- **Tiers.**
  - `primary`: the study files the plan treats as current.
  - `legacy`: older runs with a different setup (S5, 1000/300 ticks).
  - `fixture`: test output, never headline data.
- **Derived values.** Anything not copied verbatim from a source is listed in the manifest's `derived_fields`, together with the method used.

## Integrity rules (ingest fails if any is violated)

- **Raw shape.**
  - Each CSV must have exactly the columns registered in `api/sources.py`.
  - Each JSON source is parsed with a pydantic model that forbids unknown keys.
  - Generating scripts must still contain the code patterns that the transcribed study setup relies on.
- **Collapse probability.** `collapse_prob × n` must be an integer, which becomes `k`.
- **Wilson interval.**
  - If the source has one, it must match the Wilson score interval (z = 1.95996) within 1e-4. `wilson_source` is then `"file"`.
  - If the source has none, ingest computes it and sets `wilson_source` to `"computed"`.
- **Recomputation.**
  - Aggregates are recomputed from the episode files where those exist.
  - CSV/JSON twins of the same table must be identical.
  - The S3 `critical_thresholds` must be reproducible by the Phase 10 rule (the first N_MM with p ≤ 0.10).
  - The PPO summary statistics are recomputed with scipy.

## Provenance (manifest.json)

- **`source.sha256`** is the SHA-256 of the raw file, with CRLF normalised to LF for text files. It therefore matches on Windows and Linux checkouts.
- **`output_sha256`** is the hash of the emitted JSON. `.gitattributes` keeps those files LF.
- **`git_commit`** comes from `research/results/experiment_manifest.json` when that manifest lists the source file. Otherwise it is the last commit that touched the file.
- **`generated_at`**, in order of preference:
  1. a timestamp embedded in the source;
  2. the experiment manifest's `created_at`;
  3. the commit date, which is an upper bound.

  Each `git_commit` and `generated_at` value carries its own `source` field, so the origin is explicit.
- **`seed_range`** comes from the data where seeds are recorded. Otherwise it comes from the seeding formula in the generating script, and `seed_range.source` names it.
- **Reproducible output.** Set `SOURCE_DATE_EPOCH` to fix the top-level timestamps. `--check` ignores `generated_at`, `repo_commit` and `repo_dirty`.

## Reconciliation report

Each fact (a test count, throughput figure, threshold, Philox variant, study table cell, PPO statistic or econometric value) has:
- one **reference**: the raw data, the code, or a static count of `def test_` functions;
- every **claim** found in the top-level `*.md` files and `research/reports/*.md`, with its file, line and excerpt.

A claim agrees with the reference if it equals it at the precision the document prints, by either rounding or truncation. Claims phrased as "exceeds X" use `gte` instead.

| Status | Meaning |
|---|---|
| `discrepancy` | At least one claim disagrees with the reference |
| `consistent` | All claims agree with the reference |
| `unverified` | No reference exists for the claim |
| `extraction_failed` | A document locator matched nothing; tests fail on this |

## Changing the contract

1. Edit `api/schemas.py` and `frontend/src/data/schemas.ts` together. If the change is incompatible, bump `CONTRACT_VERSION` in both.
2. Run `python api/ingest.py` and commit the regenerated `frontend/public/data/`.
3. Check that both test suites pass. They fail on each of these kinds of drift:
   - **Raw sources.** A column or key is added, dropped or renamed (`api/tests/test_source_drift.py`), or a file is corrupted (`test_ingest.py`).
   - **Committed output.** It no longer matches a fresh ingest (`test_committed_output_is_fresh`).
   - **Zod vs pydantic.** The two disagree on any field name, type, nullability, enum or closed/open object (`frontend/src/data/contract.test.ts`).
   - **Data files.** A file fails its Zod schema, or its row count or sha256 differs from the manifest (`data.test.ts`).
