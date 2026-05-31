// Cost reporter for ai-chat-api → cost-api.
//
// Per plan §5: thin helper, non-blocking, bounded in-process queue, observable
// via metrics. Normalizes Vercel AI SDK usage into the canonical shape (§9.2)
// and POSTs to cost-api's POST /api/v1/usage/events (§12).
//
// Helper validation rules (§5.5):
//   - Provider must be a known canonical name (anthropic, openai, google).
//     Unknown providers and 'ollama' are dropped at the helper. AI request still succeeds.
//   - Model is accepted as-is. If no pricing row exists, cost-api stores the event
//     with pricing_status='missing_pricing'.
//
// Loss profile (§5.3): queue is in-memory, bounded; drop-oldest on overflow;
// lost on process restart. Reconciliation catches the variance.

import { randomUUID } from 'node:crypto'

// ─── Types ────────────────────────────────────────────────────────────────

/** Canonical provider names (plan §5.5, §7.4 mapping table). */
export type CanonicalProvider = 'anthropic' | 'openai' | 'google'

/** Normalized provider_usage shape (plan §9.2). */
export interface NormalizedProviderUsage {
  _source: 'ai-sdk' | 'raw'
  _provider: CanonicalProvider
  input_tokens: number
  output_tokens: number
  total_tokens: number
  cache_read_tokens?: number | null
  cache_write_tokens?: number | null
  reasoning_tokens?: number | null
  raw_usage?: unknown
}

/** AI SDK usage object (subset we care about). */
interface AISDKUsage {
  inputTokens?: number
  outputTokens?: number
  totalTokens?: number
  cachedInputTokens?: number
  reasoningTokens?: number
}

/** Payload for POST /usage/events. Mirrors models.UsageEventInput in cost-api. */
export interface UsageEventInput {
  event_id: string
  schema_version: string
  source_system?: string
  environment: string
  project_id?: string | null
  component: string
  submodule?: string | null
  run_id?: string | null
  provider: CanonicalProvider
  model: string
  payer: 'plate_managed' | 'customer_byok'
  customer_id?: string | null
  credential_source: 'plate_env_key' | 'customer_key'
  input_tokens: number
  output_tokens: number
  provider_usage?: NormalizedProviderUsage
  usage_source: 'provider_usage' | 'estimated'
  status: 'success' | 'failed' | 'timeout' | 'aborted' | 'partial'
  error_type?: string | null
  latency_ms?: number | null
  trace_id?: string | null
  span_id?: string | null
  metadata?: Record<string, unknown>
}

/** What callers actually pass. The reporter fills in the boilerplate. */
export interface ReportInput {
  provider: string                // helper validates; not yet canonical
  model: string
  inputTokens: number
  outputTokens: number
  status: UsageEventInput['status']
  errorType?: string
  latencyMs?: number
  // Attribution from clientContext / request context:
  component: string
  submodule?: string
  projectId?: string
  runId?: string
  // Optional richer usage from AI SDK (for cache/reasoning forward-compat):
  aiSDKUsage?: AISDKUsage
  // For raw provider responses (Assure path uses this; ai-chat-api uses aiSDKUsage):
  rawProviderUsage?: unknown
  rawProviderSource?: 'raw'        // when set, indicates _source='raw'
  // Optional caller-supplied event_id (for telemetry retry idempotency):
  eventId?: string
}

/** Metrics surface (plan §5.3). */
export interface CostReporterMetrics {
  queue_size: number
  events_flushed: number
  events_dropped: number
  validation_drops: Record<string, number>  // by reason: unknown_provider | ollama | invalid_status | ...
  last_error: string | null
  last_error_at: string | null              // ISO timestamp
  last_flushed_at: string | null
}

/** Per-provider runtime payer state — set at boot by startup-validator. */
export interface ProviderPayerState {
  payer: 'plate_managed' | 'customer_byok'
  credentialSource: 'plate_env_key' | 'customer_key'
}

export interface CostReporterConfig {
  costApiUrl: string                            // e.g. http://localhost:8090
  s2sToken: string
  environment: string                           // PLATE_ENV
  customerId?: string                           // PLATE_CUSTOMER_ID; nullable for internal
  /** Per-provider payer/credential resolution computed at boot. */
  providerPayer: Record<CanonicalProvider, ProviderPayerState>
  /** Queue cap; drop-oldest on overflow. */
  maxQueueSize?: number
  /** Background flush interval ms. */
  flushIntervalMs?: number
  /** Optional logger; defaults to console. */
  logger?: Pick<Console, 'log' | 'warn' | 'error'>
}

// ─── Provider canonicalization (§5.5, §7.4) ───────────────────────────────

const KNOWN_PROVIDERS: ReadonlySet<CanonicalProvider> = new Set(['anthropic', 'openai', 'google'])

/**
 * Map a caller-supplied provider hint to the canonical name, or null if it
 * should be dropped (unknown, or ollama which is excluded from v1 per §5.5).
 *
 * Accepts the env-var-style hint (e.g. 'gemini' or 'GEMINI') and maps it to
 * the canonical name ('google'). GEMINI is the classic trap.
 */
export function canonicalProvider(hint: string): CanonicalProvider | null {
  const h = hint.trim().toLowerCase()
  if (h === 'anthropic') return 'anthropic'
  if (h === 'openai') return 'openai'
  if (h === 'google' || h === 'gemini') return 'google'
  // 'ollama', '', unknown → null (dropped at helper)
  return null
}

// ─── Reporter ──────────────────────────────────────────────────────────────

export class CostReporter {
  private cfg: Required<Omit<CostReporterConfig, 'customerId' | 'logger'>> & Pick<CostReporterConfig, 'customerId' | 'logger'>
  private queue: UsageEventInput[] = []
  private flushing = false
  private metrics: CostReporterMetrics = {
    queue_size: 0,
    events_flushed: 0,
    events_dropped: 0,
    validation_drops: {},
    last_error: null,
    last_error_at: null,
    last_flushed_at: null,
  }
  private timer: NodeJS.Timeout | null = null

  constructor(cfg: CostReporterConfig) {
    this.cfg = {
      maxQueueSize: 1000,
      flushIntervalMs: 2000,
      logger: console,
      ...cfg,
    } as typeof this.cfg
    this.timer = setInterval(() => { void this.flush() }, this.cfg.flushIntervalMs)
    // Don't keep the event loop alive for cost telemetry alone.
    if (typeof this.timer?.unref === 'function') this.timer.unref()
  }

  /** Stop the background flusher and try one final flush. */
  async shutdown(): Promise<void> {
    if (this.timer) clearInterval(this.timer)
    this.timer = null
    await this.flush()
  }

  /** Snapshot current metrics for /admin/stats integration. */
  getMetrics(): CostReporterMetrics {
    return { ...this.metrics, queue_size: this.queue.length, validation_drops: { ...this.metrics.validation_drops } }
  }

  /**
   * Report an AI usage event. Never throws — failures are logged + counted.
   * AI request path must NEVER fail because of cost telemetry (§5.3).
   */
  report(input: ReportInput): void {
    try {
      const event = this.buildEvent(input)
      if (event === null) return  // validation drop, already counted
      this.enqueue(event)
    } catch (err) {
      this.metrics.last_error = String(err)
      this.metrics.last_error_at = new Date().toISOString()
      this.cfg.logger?.warn('[cost-reporter] report failed silently:', err)
    }
  }

  /** Build a UsageEventInput; returns null if validation rejects. */
  private buildEvent(input: ReportInput): UsageEventInput | null {
    const provider = canonicalProvider(input.provider)
    if (provider === null) {
      const reason = input.provider.toLowerCase() === 'ollama' ? 'ollama' : 'unknown_provider'
      this.metrics.validation_drops[reason] = (this.metrics.validation_drops[reason] ?? 0) + 1
      return null
    }

    if (!isValidStatus(input.status)) {
      this.metrics.validation_drops['invalid_status'] = (this.metrics.validation_drops['invalid_status'] ?? 0) + 1
      return null
    }

    // Model is accepted as-is per §5.5.

    const payerState = this.cfg.providerPayer[provider]
    if (!payerState) {
      // Defensive: a provider we recognize but lack payer state for.
      // Should never happen if startup-validator ran. Drop and count.
      this.metrics.validation_drops['no_payer_state'] = (this.metrics.validation_drops['no_payer_state'] ?? 0) + 1
      return null
    }

    const usage = this.normalizeUsage(provider, input)

    const event: UsageEventInput = {
      event_id: input.eventId ?? randomUUID(),
      schema_version: '1.0',
      source_system: 'ai_chat_api',
      environment: this.cfg.environment,
      project_id: input.projectId ?? null,
      component: input.component,
      submodule: input.submodule ?? null,
      run_id: input.runId ?? null,
      provider,
      model: input.model,
      payer: payerState.payer,
      customer_id: (payerState.payer === 'customer_byok')
        ? (this.cfg.customerId ?? null)
        : (this.cfg.customerId ?? null),
      credential_source: payerState.credentialSource,
      input_tokens: clampNonNeg(input.inputTokens),
      output_tokens: clampNonNeg(input.outputTokens),
      provider_usage: usage,
      usage_source: 'provider_usage',
      status: input.status,
      error_type: input.errorType ?? null,
      latency_ms: input.latencyMs ?? null,
    }
    return event
  }

  /** Convert AI SDK or raw provider usage into the canonical normalized shape (§9.2). */
  private normalizeUsage(provider: CanonicalProvider, input: ReportInput): NormalizedProviderUsage {
    if (input.rawProviderSource === 'raw') {
      // Caller is the Assure path (server-side raw HTTP). They've already extracted tokens
      // and pass the raw block via rawProviderUsage.
      return {
        _source: 'raw',
        _provider: provider,
        input_tokens: clampNonNeg(input.inputTokens),
        output_tokens: clampNonNeg(input.outputTokens),
        total_tokens: clampNonNeg(input.inputTokens) + clampNonNeg(input.outputTokens),
        raw_usage: input.rawProviderUsage,
      }
    }

    // AI SDK path (chat).
    const u = input.aiSDKUsage ?? {}
    const inputTokens = clampNonNeg(u.inputTokens ?? input.inputTokens)
    const outputTokens = clampNonNeg(u.outputTokens ?? input.outputTokens)
    const totalTokens = u.totalTokens ?? (inputTokens + outputTokens)
    // Per §9.2 not-reported rule: only include optional fields when provider actually returned them.
    const cacheRead = (typeof u.cachedInputTokens === 'number') ? u.cachedInputTokens : null
    const reasoning = (typeof u.reasoningTokens === 'number') ? u.reasoningTokens : null
    return {
      _source: 'ai-sdk',
      _provider: provider,
      input_tokens: inputTokens,
      output_tokens: outputTokens,
      total_tokens: totalTokens,
      // Omit absent optional fields rather than emitting `null` so JSON stays compact.
      ...(cacheRead !== null ? { cache_read_tokens: cacheRead } : {}),
      ...(reasoning !== null ? { reasoning_tokens: reasoning } : {}),
    }
  }

  private enqueue(event: UsageEventInput): void {
    if (this.queue.length >= this.cfg.maxQueueSize) {
      this.queue.shift()                       // drop-oldest
      this.metrics.events_dropped++
    }
    this.queue.push(event)
    this.metrics.queue_size = this.queue.length
    // Best-effort opportunistic flush — non-blocking.
    if (!this.flushing) {
      void this.flush()
    }
  }

  private async flush(): Promise<void> {
    if (this.flushing) return
    if (this.queue.length === 0) return
    this.flushing = true
    try {
      // Snapshot and clear; on failure we re-enqueue at the head.
      const batch = this.queue.splice(0, this.queue.length)
      for (const event of batch) {
        const ok = await this.post(event)
        if (ok) {
          this.metrics.events_flushed++
          this.metrics.last_flushed_at = new Date().toISOString()
        } else {
          // Re-queue at front, but never grow past the cap (drop-oldest if needed).
          if (this.queue.length >= this.cfg.maxQueueSize) {
            this.queue.shift()
            this.metrics.events_dropped++
          }
          this.queue.unshift(event)
        }
      }
      this.metrics.queue_size = this.queue.length
    } finally {
      this.flushing = false
    }
  }

  private async post(event: UsageEventInput): Promise<boolean> {
    try {
      const res = await fetch(`${this.cfg.costApiUrl}/api/v1/usage/events`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'Authorization': `Bearer ${this.cfg.s2sToken}`,
        },
        body: JSON.stringify(event),
        signal: AbortSignal.timeout(5000),
      })
      if (!res.ok) {
        const body = await res.text().catch(() => '')
        this.metrics.last_error = `HTTP ${res.status}: ${body.slice(0, 200)}`
        this.metrics.last_error_at = new Date().toISOString()
        return false
      }
      return true
    } catch (err) {
      this.metrics.last_error = String(err)
      this.metrics.last_error_at = new Date().toISOString()
      return false
    }
  }
}

// ─── Helpers ───────────────────────────────────────────────────────────────

function clampNonNeg(n: number | undefined | null): number {
  if (typeof n !== 'number' || Number.isNaN(n) || n < 0) return 0
  return Math.floor(n)
}

function isValidStatus(s: string): s is UsageEventInput['status'] {
  return s === 'success' || s === 'failed' || s === 'timeout' || s === 'aborted' || s === 'partial'
}
