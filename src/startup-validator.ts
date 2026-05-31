// Startup validators for ai-chat-api.
//
// Per plan §5.4, §7.5 — three rules, fail-fast at boot:
//
//   Rule 1 (BYOK): if any CUSTOMER_*_API_KEY is set, PLATE_CUSTOMER_ID must be set.
//   Rule 2 (sandbox/staging/prod): one of PLATE_CUSTOMER_ID or
//          PLATE_INTERNAL_DEPLOYMENT=true must be set.
//   Rule 3 (PLATE_ENV): must be one of {dev, staging, prod, sandbox}.
//
// Also resolves per-provider payer/credential_source state used by the
// cost-reporter. The model-selection logic in index.ts can then use the
// resolved keys without caring about which env var supplied them.

import type { CanonicalProvider, ProviderPayerState } from './cost-reporter.js'

type Env = NodeJS.ProcessEnv

export interface StartupConfig {
  plateEnv: 'dev' | 'staging' | 'prod' | 'sandbox'
  customerId: string | null               // null iff PLATE_INTERNAL_DEPLOYMENT=true
  internalDeployment: boolean
  /** Per-provider payer state, ready to hand to CostReporter. */
  providerPayer: Record<CanonicalProvider, ProviderPayerState>
}

const VALID_ENVS = new Set(['dev', 'staging', 'prod', 'sandbox'])

/**
 * Validate boot configuration. On any rule failure, log a clear error and
 * exit(1). Returns the resolved config when checks pass.
 *
 * This is the only place that may exit the process for env-var reasons.
 */
export function validateOrExit(env: Env = process.env): StartupConfig {
  const errors: string[] = []

  // Rule 3 first — everything else depends on plateEnv.
  const plateEnv = env.PLATE_ENV
  if (!plateEnv) {
    errors.push('PLATE_ENV is required (one of: dev, staging, prod, sandbox)')
  } else if (!VALID_ENVS.has(plateEnv)) {
    errors.push(`PLATE_ENV=${plateEnv} is invalid (allowed: dev, staging, prod, sandbox)`)
  }

  // Rule 1 — BYOK requires PLATE_CUSTOMER_ID.
  const hasAnyCustomerKey = Boolean(
    env.CUSTOMER_ANTHROPIC_API_KEY ||
    env.CUSTOMER_OPENAI_API_KEY ||
    env.CUSTOMER_GEMINI_API_KEY,
  )
  const customerId = env.PLATE_CUSTOMER_ID ?? null
  if (hasAnyCustomerKey && !customerId) {
    errors.push('PLATE_CUSTOMER_ID is required when any CUSTOMER_*_API_KEY is set (BYOK)')
  }

  // Rule 2 — sandbox/staging/prod need PLATE_CUSTOMER_ID OR PLATE_INTERNAL_DEPLOYMENT=true.
  const internalDeployment = isTrue(env.PLATE_INTERNAL_DEPLOYMENT)
  if (plateEnv && plateEnv !== 'dev' && !customerId && !internalDeployment) {
    errors.push(
      `In PLATE_ENV=${plateEnv}, one of these must be set: ` +
      'PLATE_CUSTOMER_ID (customer-facing deployment) OR PLATE_INTERNAL_DEPLOYMENT=true (Plate internal)',
    )
  }

  if (errors.length > 0) {
    console.error('[ai-chat-api] FATAL: startup validation failed:')
    for (const err of errors) console.error(`  - ${err}`)
    process.exit(1)
  }

  // Resolve per-provider payer state. CUSTOMER_* keys take precedence over
  // plate-managed keys (per §7.4); also mirror the customer key into the
  // ai-sdk env var so the Vercel AI SDK picks it up transparently.
  const providerPayer = resolveProviderPayer(env)

  console.log(
    `[ai-chat-api] Startup OK — PLATE_ENV=${plateEnv}, ` +
    `customer_id=${customerId ?? '<internal>'}, ` +
    `payer={anthropic:${providerPayer.anthropic.payer}, openai:${providerPayer.openai.payer}, google:${providerPayer.google.payer}}`,
  )

  return {
    plateEnv: plateEnv as StartupConfig['plateEnv'],
    customerId,
    internalDeployment,
    providerPayer,
  }
}

/**
 * For each provider, decide whether the customer key or the plate key will pay.
 * If a CUSTOMER_* key is present, mirror it into the corresponding standard
 * env var so the AI SDK uses it without code changes.
 */
function resolveProviderPayer(env: Env): Record<CanonicalProvider, ProviderPayerState> {
  // Anthropic
  const anthropicPayer = resolveOne(
    env, 'ANTHROPIC_API_KEY', 'CUSTOMER_ANTHROPIC_API_KEY',
  )
  // OpenAI
  const openaiPayer = resolveOne(
    env, 'OPENAI_API_KEY', 'CUSTOMER_OPENAI_API_KEY',
  )
  // Google (GEMINI_API_KEY is the trap — env var name doesn't match provider name)
  const googlePayer = resolveOne(
    env, 'GEMINI_API_KEY', 'CUSTOMER_GEMINI_API_KEY',
  )
  // Mirror GEMINI into GOOGLE_GENERATIVE_AI_API_KEY (the AI SDK's preferred var).
  if (env.GEMINI_API_KEY && !env.GOOGLE_GENERATIVE_AI_API_KEY) {
    env.GOOGLE_GENERATIVE_AI_API_KEY = env.GEMINI_API_KEY
  }

  return {
    anthropic: anthropicPayer,
    openai: openaiPayer,
    google: googlePayer,
  }
}

function resolveOne(env: Env, plateVar: string, customerVar: string): ProviderPayerState {
  const customerKey = env[customerVar]
  if (customerKey) {
    // Mirror into the plate var so the AI SDK uses it transparently.
    env[plateVar] = customerKey
    return { payer: 'customer_byok', credentialSource: 'customer_key' }
  }
  return { payer: 'plate_managed', credentialSource: 'plate_env_key' }
}

function isTrue(v: string | undefined): boolean {
  return v === 'true' || v === 'TRUE' || v === '1'
}
