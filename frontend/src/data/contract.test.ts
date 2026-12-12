/**
 * Schema-drift guard between the two halves of the contract: the Zod schemas here and the pydantic
 * models in api/schemas.py (exported by ingest as public/data/contract.schema.json). Both JSON
 * Schemas are reduced to the same normal form (field names, required set, type, nullability,
 * enum values, closed/open objects) and compared.
 */
import { readFileSync } from 'node:fs'
import { describe, expect, it } from 'vitest'
import { z } from 'zod'
import { CONTRACT_VERSION, DOCUMENT_SCHEMAS, ROW_SCHEMAS } from './schemas'

type Json = { [k: string]: unknown }
type Norm = { [k: string]: unknown }

const contract = JSON.parse(
  readFileSync(new URL('../../public/data/contract.schema.json', import.meta.url), 'utf8'),
) as { contract_version: string; schemas: Record<string, Json> }

function normalize(schema: Json, root: Json): Norm {
  if (typeof schema.$ref === 'string') {
    const name = schema.$ref.replace(/^#\/\$defs\//, '')
    const defs = (root.$defs ?? {}) as Record<string, Json>
    if (!defs[name]) throw new Error(`unresolved ref ${schema.$ref}`)
    return normalize(defs[name], root)
  }

  const variants = (schema.anyOf ?? schema.oneOf) as Json[] | undefined
  if (variants) {
    const isNull = (v: Json) => v.type === 'null'
    const nullable = variants.some(isNull)
    const rest = variants.filter((v) => !isNull(v)).map((v) => normalize(v, root))
    if (rest.length === 1) return { ...rest[0], nullable }
    return { union: rest.map((r) => JSON.stringify(r)).sort(), nullable }
  }

  if (Array.isArray(schema.type)) {
    const types = schema.type.filter((t) => t !== 'null')
    const nullable = types.length < schema.type.length
    if (types.length > 1) {
      return { union: types.map((t) => JSON.stringify(normalize({ type: t }, root))).sort(), nullable }
    }
    const enumValues = Array.isArray(schema.enum) ? schema.enum.filter((v) => v !== null) : undefined
    return { ...normalize({ ...schema, type: types[0], ...(enumValues && { enum: enumValues }) }, root), nullable }
  }

  const type = schema.type
  if (type === 'object') {
    const props = schema.properties as Record<string, Json> | undefined
    if (props) {
      return {
        type: 'object',
        closed: schema.additionalProperties === false,
        required: [...((schema.required as string[] | undefined) ?? [])].sort(),
        properties: Object.fromEntries(
          Object.keys(props)
            .sort()
            .map((k) => [k, normalize(props[k], root)]),
        ),
        nullable: false,
      }
    }
    const values = schema.additionalProperties
    if (values && typeof values === 'object' && Object.keys(values).length > 0) {
      return { type: 'record', values: normalize(values as Json, root), nullable: false }
    }
    return { type: 'object', open: true, nullable: false }
  }
  if (type === 'array') return { type: 'array', items: normalize(schema.items as Json, root), nullable: false }
  if ('const' in schema) return { type, enum: [schema.const], nullable: false }
  if (Array.isArray(schema.enum)) return { type, enum: [...schema.enum].sort(), nullable: false }
  if (typeof type === 'string') return { type, nullable: false }
  throw new Error(`cannot normalise schema ${JSON.stringify(schema)}`)
}

const zodSchemas: Record<string, z.ZodType> = { ...ROW_SCHEMAS, ...DOCUMENT_SCHEMAS }

// 'input' because that is what parsing checks: in 'output' mode a stripping z.object() also reports
// additionalProperties: false and would be indistinguishable from z.strictObject().
function zodNormal(schema: z.ZodType): Norm {
  const json = z.toJSONSchema(schema, { io: 'input', unrepresentable: 'throw' }) as Json
  return normalize(json, json)
}

function pydanticNormal(name: string): Norm {
  const json = contract.schemas[name]
  return normalize(json, json)
}

describe('data contract: Zod vs pydantic', () => {
  it('declares the same contract version', () => {
    expect(contract.contract_version).toBe(CONTRACT_VERSION)
  })

  it('declares the same set of schemas', () => {
    expect(Object.keys(zodSchemas).sort()).toEqual(Object.keys(contract.schemas).sort())
  })

  for (const name of Object.keys(zodSchemas)) {
    it(`${name} has identical fields, types, nullability and enums`, () => {
      expect(zodNormal(zodSchemas[name])).toEqual(pydanticNormal(name))
    })
  }
})

describe('normaliser catches drift', () => {
  const base = z.strictObject({ a: z.number(), b: z.string().nullable(), c: z.enum(['x', 'y']) })
  const variants: [string, z.ZodType][] = [
    ['missing field', z.strictObject({ a: z.number(), b: z.string().nullable() })],
    ['extra field', base.extend({ d: z.boolean() })],
    ['nullability', z.strictObject({ a: z.number().nullable(), b: z.string().nullable(), c: z.enum(['x', 'y']) })],
    ['type', z.strictObject({ a: z.int(), b: z.string().nullable(), c: z.enum(['x', 'y']) })],
    ['enum value', z.strictObject({ a: z.number(), b: z.string().nullable(), c: z.enum(['x', 'z']) })],
    ['open object', z.object({ a: z.number(), b: z.string().nullable(), c: z.enum(['x', 'y']) })],
  ]
  for (const [what, variant] of variants) {
    it(`detects a ${what} change`, () => {
      expect(zodNormal(variant)).not.toEqual(zodNormal(base))
    })
  }
})
