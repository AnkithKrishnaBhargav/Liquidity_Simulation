#!/usr/bin/env node
/**
 * Rehash every dataset listed in public/data/manifest.json and compare to output_sha256.
 * Exit 0 on match, 1 on any mismatch or missing file.
 */
import { createHash } from 'node:crypto'
import { readFileSync, existsSync } from 'node:fs'
import { dirname, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

const root = resolve(dirname(fileURLToPath(import.meta.url)), '..')
const dataDir = join(root, 'public', 'data')
const manifestPath = join(dataDir, 'manifest.json')

if (!existsSync(manifestPath)) {
  console.error(`manifest not found: ${manifestPath}`)
  process.exit(1)
}

const manifest = JSON.parse(readFileSync(manifestPath, 'utf8'))
let failed = 0
let checked = 0

console.log(`contract ${manifest.contract_version} · ${manifest.datasets.length} datasets`)

for (const entry of manifest.datasets) {
  const file = join(dataDir, entry.path.replace(/^data\//, ''))
  const rel = entry.path
  if (!existsSync(file)) {
    console.error(`MISSING  ${rel}`)
    failed++
    continue
  }
  const bytes = readFileSync(file)
  const sha = createHash('sha256').update(bytes).digest('hex')
  checked++
  if (sha !== entry.output_sha256) {
    console.error(`MISMATCH ${rel}`)
    console.error(`  expected ${entry.output_sha256}`)
    console.error(`  got      ${sha}`)
    failed++
  } else {
    console.log(`ok       ${rel}  (${entry.row_count} rows, ${bytes.length} bytes)`)
  }
}

if (failed) {
  console.error(`\n${failed} of ${checked} datasets failed verification`)
  process.exit(1)
}
console.log(`\nAll ${checked} datasets match manifest output_sha256`)
