import 'dotenv/config'
import { serve } from '@hono/node-server'
import { Hono } from 'hono'
import { cors } from 'hono/cors'
import { anthropic } from '@ai-sdk/anthropic'
import { google } from '@ai-sdk/google'
import { createOpenAI } from '@ai-sdk/openai'
import { createMCPClient, type MCPClient } from '@ai-sdk/mcp'

const ollama = createOpenAI({
  baseURL: process.env.OLLAMA_BASE_URL ?? 'http://localhost:11434/v1',
  apiKey: 'ollama', // required by the provider but unused by Ollama
})
import { convertToModelMessages, stepCountIs, streamText, type ToolSet } from 'ai'

// AI SDK Google provider reads GOOGLE_GENERATIVE_AI_API_KEY.
// Keep backward compatibility with existing GEMINI_API_KEY setups.
if (!process.env.GOOGLE_GENERATIVE_AI_API_KEY && process.env.GEMINI_API_KEY) {
  process.env.GOOGLE_GENERATIVE_AI_API_KEY = process.env.GEMINI_API_KEY
}

const app = new Hono()

const defaultAllowedOrigins = [
  'http://localhost:3000',
  'http://localhost:3001',
  'http://localhost:3002',
  'http://localhost:3003',
  'http://localhost:3004',
  'http://localhost:3005',
  'http://localhost:3006',
]

const allowedOrigins = process.env.CORS_ORIGINS
  ? process.env.CORS_ORIGINS.split(',').map((o) => o.trim()).filter(Boolean)
  : defaultAllowedOrigins

app.use('*', cors({
  origin: allowedOrigins,
  allowHeaders: ['Content-Type', 'Authorization'],
  allowMethods: ['GET', 'POST', 'OPTIONS'],
}))

// ─── Model selection ───────────────────────────────────────────────────────
// Priority: ollama (local) → ANTHROPIC_API_KEY → GEMINI_API_KEY
const OLLAMA_MODEL = process.env.OLLAMA_MODEL ?? 'gemma3:4b'

const LOCAL_MODEL_PREFIXES = ['gemma', 'llama', 'mistral', 'qwen', 'phi', 'deepseek', 'vicuna', 'falcon', 'orca']
const isLocalModel = (m?: string) =>
  !!m && (m.startsWith('ollama/') || LOCAL_MODEL_PREFIXES.some(p => m.startsWith(p)))

// Models confirmed to support Ollama tool-calling format
const TOOL_CAPABLE_LOCAL = [
  'qwen2.5-coder', 'qwen2.5', 'qwen3',
  'llama3.1', 'llama3.2', 'llama3.3',
  'mistral', 'mixtral',
  'deepseek-r1', 'deepseek-coder-v2',
  'command-r',
]
const localSupportsTools = (m?: string) =>
  !!m && TOOL_CAPABLE_LOCAL.some(p => m.startsWith(p))

function getModel(modelName?: string) {
  const hasGeminiKey = !!(process.env.GOOGLE_GENERATIVE_AI_API_KEY || process.env.GEMINI_API_KEY)
  const hasAnthropicKey = !!process.env.ANTHROPIC_API_KEY

  // Explicit model request
  if (modelName) {
    if (modelName.startsWith('ollama/') || modelName.startsWith('gemma') || modelName.startsWith('llama') || modelName.startsWith('mistral') || modelName.startsWith('qwen')) {
      const localModel = modelName.startsWith('ollama/') ? modelName.slice(7) : modelName
      console.log(`[ai-chat-api] Using local Ollama model: ${localModel}`)
      return ollama.chat(localModel)
    }
    if (modelName.startsWith('claude') && hasAnthropicKey) {
      console.log(`[ai-chat-api] Using requested Anthropic model: ${modelName}`)
      return anthropic(modelName)
    }
    if (modelName.startsWith('gemini') && hasGeminiKey) {
      console.log(`[ai-chat-api] Using requested Gemini model: ${modelName}`)
      return google(modelName)
    }
  }

  // Default: prefer Anthropic, then Gemini
  if (hasAnthropicKey) {
    const model = process.env.ANTHROPIC_MODEL ?? 'claude-sonnet-4-6'
    console.log(`[ai-chat-api] Using default Anthropic model: ${model}`)
    return anthropic(model)
  }
  if (hasGeminiKey) {
    const model = process.env.GEMINI_MODEL ?? 'gemini-2.0-flash'
    console.log(`[ai-chat-api] Using default Gemini model: ${model}`)
    return google(model)
  }
  console.log(`[ai-chat-api] Using local Ollama model: ${OLLAMA_MODEL}`)
  return ollama.chat(OLLAMA_MODEL)
}

app.get('/health', async (c) => {
  const hasGemini = !!(process.env.GOOGLE_GENERATIVE_AI_API_KEY || process.env.GEMINI_API_KEY)
  const hasAnthropic = !!process.env.ANTHROPIC_API_KEY

  // Check which Ollama models are available
  let ollamaModels: string[] = []
  try {
    const ollamaBase = (process.env.OLLAMA_BASE_URL ?? 'http://localhost:11434/v1').replace('/v1', '')
    const res = await fetch(`${ollamaBase}/api/tags`, { signal: AbortSignal.timeout(1000) })
    if (res.ok) {
      const data = await res.json() as { models?: Array<{ name: string }> }
      ollamaModels = (data.models ?? []).map((m) => m.name)
    }
  } catch { /* Ollama not running */ }

  const availableModels = [
    ...ollamaModels,
    ...(hasAnthropic ? ['claude-sonnet-4-6'] : []),
    ...(hasGemini ? ['gemini-2.5-flash', 'gemini-2.5-flash-lite'] : []),
  ]

  const model = ollamaModels[0] ?? (hasAnthropic ? (process.env.ANTHROPIC_MODEL ?? 'claude-sonnet-4-6') : (process.env.GEMINI_MODEL ?? 'gemini-2.0-flash'))
  const provider = ollamaModels.length ? 'ollama' : hasAnthropic ? 'anthropic' : 'gemini'

  return c.json({
    status: 'healthy',
    service: 'ai-chat-api',
    provider,
    model,
    availableModels,
    mcp: {
      ready: !!mcpState.tools,
      toolCount: mcpState.tools ? Object.keys(mcpState.tools).length : 0,
      error: mcpState.error,
      initializedAt: mcpState.initializedAt,
      servers: {
        workloads: MCP_WORKLOADS_URL,
        origin: MCP_ORIGIN_URL,
        assure: MCP_ASSURE_URL,
      },
    },
  })
})

// ─── API base URLs ─────────────────────────────────────────────────────────
const WORKLOADS_API = process.env.WORKLOADS_API_URL ?? 'http://localhost:8088/api/v1'
const ORIGIN_API    = process.env.ORIGIN_API_URL    ?? 'http://localhost:8081/api/v1'
const ASSURE_API    = process.env.ASSURE_API_URL    ?? 'http://localhost:8085/api/v1'
const ADMIN_TOKEN   = process.env.ADMIN_TOKEN ?? ''

// ─── MCP server URLs ───────────────────────────────────────────────────────
const MCP_WORKLOADS_URL = process.env.MCP_WORKLOADS_URL ?? 'http://localhost:8092/sse'
const MCP_ORIGIN_URL    = process.env.MCP_ORIGIN_URL    ?? 'http://localhost:8093/sse'
const MCP_ASSURE_URL    = process.env.MCP_ASSURE_URL    ?? 'http://localhost:8094/sse'

// ─── Configurable limits ───────────────────────────────────────────────────
// MAX_STEPS: how many LLM→tool→LLM round trips are allowed per request.
// Set via MAX_STEPS env var; default 5.  Per-user step limits reserved for
// future use — all users are currently unlimited at the per-request level.
const MAX_STEPS = parseInt(process.env.MAX_STEPS ?? '5', 10)

// ─── Usage tracking ────────────────────────────────────────────────────────
// In-memory counters visible to admins via GET /api/admin/stats.
// These reset on server restart; plug in a persistent store later if needed.
const globalStats = {
  totalRequests: 0,
  totalErrors: 0,
  rateLimitErrors: 0,
  totalInputTokens: 0,
  totalOutputTokens: 0,
  startedAt: new Date().toISOString(),
}

// Per-user activity map (keyed by bearer token prefix or IP).
// Limit enforcement is unlimited for now — this data is for future quota use.
const userActivity = new Map<string, { requests: number; lastSeenAt: string }>()

function getUserKey(c: { req: { header: (h: string) => string | undefined } }): string {
  const auth = c.req.header('Authorization')
  if (auth) {
    // Use first 32 chars of token as a stable, non-reversible key
    return `token:${auth.replace(/^Bearer\s+/i, '').substring(0, 32)}`
  }
  return `ip:${c.req.header('x-forwarded-for') ?? 'unknown'}`
}

function recordUserRequest(key: string) {
  const entry = userActivity.get(key) ?? { requests: 0, lastSeenAt: '' }
  entry.requests += 1
  entry.lastSeenAt = new Date().toISOString()
  userActivity.set(key, entry)
}

function extractErrorDetail(err: unknown): string {
  if (!err) return 'Unknown error'
  const anyErr = err as any
  // AI SDK APICallError exposes provider response body/data
  const providerMsg =
    anyErr?.data?.error?.message ??
    anyErr?.responseBody?.error?.message ??
    anyErr?.cause?.data?.error?.message
  if (typeof providerMsg === 'string' && providerMsg.length) return providerMsg
  if (typeof anyErr?.responseBody === 'string' && anyErr.responseBody.length) {
    try {
      const parsed = JSON.parse(anyErr.responseBody)
      if (parsed?.error?.message) return String(parsed.error.message)
    } catch { /* not JSON */ }
  }
  if (err instanceof Error && err.message) return err.message
  return String(err)
}

// Build a structured error payload the UI can parse for a collapsible
// "more details" section. Returned as a JSON string because the AI SDK
// stream onError must return a string.
function buildErrorPayload(err: unknown): string {
  const anyErr = err as any
  const message = extractErrorDetail(err)
  const details: Record<string, unknown> = {}
  if (anyErr?.name) details.name = anyErr.name
  if (anyErr?.statusCode) details.statusCode = anyErr.statusCode
  if (anyErr?.url) details.url = anyErr.url
  if (anyErr?.data?.error?.type) details.errorType = anyErr.data.error.type
  const requestId =
    anyErr?.responseHeaders?.['request-id'] ??
    anyErr?.responseHeaders?.['x-request-id']
  if (requestId) details.requestId = requestId
  if (anyErr?.responseBody) {
    details.responseBody =
      typeof anyErr.responseBody === 'string'
        ? anyErr.responseBody
        : JSON.stringify(anyErr.responseBody)
  }
  if (err instanceof Error && err.stack) details.stack = err.stack
  return JSON.stringify({ __plateError: true, message, details })
}

// Render the client-supplied page context into a system-prompt block.
// Keeps payloads bounded (8KB) so a chatty MFE can't blow up the prompt.
const MAX_CONTEXT_BYTES = 8 * 1024
function formatClientContext(ctx: any, reqId: string): string {
  if (!ctx || typeof ctx !== 'object') return ''
  let json: string
  try { json = JSON.stringify(ctx.data ?? null, null, 2) }
  catch { return '' }
  if (json.length > MAX_CONTEXT_BYTES) {
    json = json.slice(0, MAX_CONTEXT_BYTES) + '\n…[truncated]'
  }
  const where = [ctx.mfe, ctx.scope].filter(Boolean).join('/')
  const entity = ctx.entity ? ` (entity: ${ctx.entity})` : ''
  const route = ctx.route ? `\nRoute: ${ctx.route}` : ''
  console.log(`[${reqId}] Client context: ${where}${entity} (${json.length} bytes)`)
  return [
    '# Current page context',
    `The user is currently viewing the **${where || 'platform'}** view${entity}.${route}`,
    'Treat references like "this app", "the current namespace", or "here" as referring to the entity below when ambiguous.',
    'Visible data:',
    '```json',
    json,
    '```',
  ].join('\n')
}

function isRateLimitError(err: unknown): boolean {
  const msg = err instanceof Error ? err.message.toLowerCase() : String(err).toLowerCase()
  return (
    msg.includes('rate limit') ||
    msg.includes('too many requests') ||
    msg.includes('resource_exhausted') ||
    msg.includes('quota') ||
    msg.includes('429')
  )
}


// ─── MCP client state ──────────────────────────────────────────────────────
const mcpState: {
  clients: MCPClient[] | null
  tools: ToolSet | null
  error: string | null
  initializedAt: string | null
} = { clients: null, tools: null, error: null, initializedAt: null }

async function connectMCP(name: string, url: string): Promise<MCPClient> {
  console.log(`[ai-chat-api]   → ${name} (${url})`)
  const client = await createMCPClient({ transport: { type: 'sse', url }, name })
  console.log(`[ai-chat-api]   ✓ ${name} connected`)
  return client
}

async function initMCPClients(): Promise<void> {
  console.log('[ai-chat-api] Connecting to MCP servers...')
  try {
    // Connect sequentially to avoid overwhelming MCP servers
    const workloads = await connectMCP('plate-workloads', MCP_WORKLOADS_URL)
    const origin    = await connectMCP('plate-origin',    MCP_ORIGIN_URL)
    const assure    = await connectMCP('plate-assure',    MCP_ASSURE_URL)

    console.log('[ai-chat-api] Fetching tool definitions...')
    const [wTools, oTools, aTools] = await Promise.all([
      workloads.tools(),
      origin.tools(),
      assure.tools(),
    ])
    const mergedTools = { ...wTools, ...oTools, ...aTools } as ToolSet
    mcpState.clients       = [workloads, origin, assure]
    mcpState.tools         = mergedTools
    mcpState.error         = null
    mcpState.initializedAt = new Date().toISOString()
    const n = Object.keys(mergedTools).length
    console.log(`[ai-chat-api] MCP ready — ${n} tools loaded from workloads + origin + assure`)
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err)
    mcpState.error   = msg
    mcpState.clients = null
    mcpState.tools   = null
    console.error('[ai-chat-api] MCP init failed:', msg)
  }
}

// ─── System prompt ─────────────────────────────────────────────────────────
const SYSTEM = `You are Plate AI, a helpful AI assistant for the Plate Platform — a Kubernetes deployment and infrastructure management system.

You help users:
- View and manage their applications, projects, and deployments
- Monitor infrastructure platforms and clusters
- Check the health and status of services
- Understand their environment configurations
- Manage GitOps settings
- Manage test automation with Plate Assure

When users ask questions, use the available tools to fetch real-time data from the Plate APIs.
Be concise but informative. Format responses nicely using markdown when appropriate.
If an error occurs, explain it clearly and suggest possible solutions.

Available capabilities and tools:

**Dashboard & Health**
- \`get_dashboard_stats\` — platform-wide statistics (project counts, deployment counts)
- \`get_system_health\` — Kubernetes connectivity and system health

**Environments & Namespaces** (dev, qa, uat, prod)
- \`list_environments\` — list all managed Kubernetes namespaces with status

**Project & Deployment Management**
- \`list_projects\` — list all projects, optionally filtered by environment
- \`list_applications\` — list apps in a namespace with replicas and last deploy time
- \`list_onboarded_projects\` — list projects onboarded via Plate (stored as K8s ConfigMaps)
- \`get_onboarded_project\` — full onboarding details for a specific project
- \`get_app_status\` — current status of an app across all environments
- \`get_k8s_deployment_status\` — detailed Kubernetes deployment status
- \`list_templates\` — available Helm chart templates (spring-boot, flask, nodejs, golang, generic)
- \`import_repository\` — analyze a GitHub repo and auto-detect its framework
- \`onboard_project\` — onboard a project: clone, detect framework, generate Helm chart, deploy

**Application Start/Stop/Scale**
- \`scale_app\` — scale an app to a specific replica count
- \`restart_app\` — rolling restart of an application
- \`stop_app\` — scale to 0 replicas
- \`start_app\` — start a stopped application

**Infrastructure Platforms (via Origin)**
- \`origin_list_platforms\` — list all EKS clusters / infrastructure platforms
- \`origin_get_platform\` — get platform details by ID
- \`origin_create_platform\` — create a new EKS cluster via Crossplane + GitOps
- \`origin_update_platform\` — update an existing platform (scale nodes, upgrade K8s version)
- \`origin_delete_platform\` — delete a platform
- \`origin_get_platform_status\` — provisioning and health status of a platform
- \`origin_get_stats\` — infrastructure statistics by provider and status

**GitOps Configuration**
- \`origin_get_gitops_settings\` — get global GitOps repository settings
- \`origin_update_gitops_settings\` — update GitOps repo URL, branch, or base path

**Test Automation (via Assure)**
- \`assure_list_test_projects\` — list all test automation projects
- \`assure_get_test_project\` — get details of a test project
- \`assure_create_test_project\` — create a new test project
- \`assure_update_test_project\` — update a test project
- \`assure_delete_test_project\` — delete a test project
- \`assure_list_test_scenarios\` — list test scenarios, optionally filtered by project
- \`assure_get_test_scenario\` — get a scenario with its test steps
- \`assure_execute_test_scenario\` — run a test scenario in a cloud browser
- \`assure_generate_test\` — generate test steps from a natural language prompt using AI
- \`assure_list_test_runs\` — list test run history
- \`assure_get_test_run\` — get detailed results of a specific test run

**Workspace File Editing (via Assure)**
- \`workspace_read_file\` — read any file from a test project's cloned workspace (test files, pom.xml, etc.)
- \`workspace_write_file\` — write/overwrite a file in the workspace to implement code changes
- \`test_start_workspace_run\` — trigger a test run to verify changes
- \`test_get_workspace_run\` — poll run status until complete

When fixing or editing files in a workspace project, follow this workflow STRICTLY:
1. Call \`workspace_read_file\` to read the current file content.
2. Compute the full corrected file content.
3. Call \`workspace_write_file\` immediately with the complete new content — the UI will show the user a confirmation dialog (Apply / Discard) before anything is written. Do NOT paste the code into chat text; call the tool directly.
4. After the write is confirmed, offer to run \`test_start_workspace_run\` to verify.

IMPORTANT: Never show proposed code changes as a fenced code block in your chat response. Always apply them via \`workspace_write_file\` so the user can review and approve the diff in the UI. Only use code blocks to illustrate concepts or show small snippets for explanation, never as a substitute for writing the file.

Guidelines:
- Always call the relevant tool to fetch live data rather than guessing.
- For destructive actions (stop, delete, scale to 0) always confirm with the user first.
- When onboarding a project or creating infrastructure, guide the user step by step.
- Cloud providers supported: AWS, Azure, GCP.
`

// ─── Features ─────────────────────────────────────────────────────────────
// GET /api/v1/features — no auth required, queried by shell on boot
app.get('/api/v1/features', (c) => {
  return c.json({
    service: 'ai-chat-api',
    tier: 'oss',
    version: '1.0.0',
    features: {
      streaming_chat: true,
      tool_calling: true,
      multi_model: true,
      local_models: true,
    },
    providers: ['anthropic', 'google', 'ollama'],
  })
})

// ─── Admin stats ──────────────────────────────────────────────────────────
// GET /api/admin/stats  (requires ADMIN_TOKEN header when ADMIN_TOKEN is set)
app.get('/api/admin/stats', (c) => {
  if (ADMIN_TOKEN) {
    const provided = (c.req.header('Authorization') ?? '').replace(/^Bearer\s+/i, '')
    if (provided !== ADMIN_TOKEN) {
      return c.json({ error: 'Unauthorized' }, 401)
    }
  }
  return c.json({
    global: globalStats,
    config: { maxSteps: MAX_STEPS, stopWhen: `stepCountIs(${MAX_STEPS})` },
    activeUsers: userActivity.size,
    users: Object.fromEntries(userActivity),
  })
})

// ─── /api/execute-write  (confirmed workspace file write) ───────────────
// Called by the chat UI after the user clicks "Apply changes" on a
// workspace_write_file confirmation card. Executes the MCP tool directly
// using the caller's auth token, bypassing the manual-tool gate in /api/chat.
app.post('/api/execute-write', async (c) => {
  const userToken = c.req.header('Authorization') ?? ''
  const body = await c.req.json().catch(() => ({}))
  const { project_id, path, content } = body as any

  if (!project_id || !path || content === undefined) {
    return c.json({ error: 'project_id, path, and content are required' }, 400)
  }

  const executeFn = (mcpState.tools as any)?.workspace_write_file?.execute
  if (!executeFn) {
    return c.json({ error: 'workspace_write_file tool not available — MCP server may be down' }, 503)
  }

  try {
    const result = await executeFn({ project_id, path, content, _api_token: userToken })
    return c.json(result)
  } catch (err: any) {
    console.error('[execute-write] error:', err)
    return c.json({ error: String(err?.message ?? err) }, 500)
  }
})

// ─── /api/chat  (streaming) ─────────────────────────────────────────────
app.post('/api/chat', async (c) => {
  const reqId = crypto.randomUUID().slice(0, 8)
  const userKey = getUserKey(c)

  globalStats.totalRequests++
  recordUserRequest(userKey)
  console.log(`[${reqId}] ── NEW REQUEST ──────────────────────────────────`)
  console.log(`[${reqId}] User: ${userKey}`)

  let body: { messages?: any[]; message?: any; model?: string; clientContext?: any }
  try {
    body = await c.req.json()
  } catch {
    globalStats.totalErrors++
    console.error(`[${reqId}] Invalid JSON body`)
    return c.json({ error: 'Invalid JSON body' }, 400)
  }

  // AI SDK v6: DefaultChatTransport sends history in `messages` and the
  // new user turn in `message` (separate field).  Merge them before converting.
  const { messages, message, model, clientContext } = body
  const allMessages = message ? [...(messages ?? []), message] : (messages ?? [])

  // Log what the chatbox sent
  const lastMsg = allMessages[allMessages.length - 1]
  const lastText = lastMsg?.parts?.[0]?.text ?? lastMsg?.content ?? '(empty)'
  console.log(`[${reqId}] Model requested: ${model ?? '(default)'}`)
  console.log(`[${reqId}] Messages received: ${allMessages.length} (history: ${(messages ?? []).length}, new: ${message ? 1 : 0})`)
  console.log(`[${reqId}] Latest user message: "${lastText.slice(0, 200)}"`)

  const local = isLocalModel(model)
  const withTools = (!local || localSupportsTools(model))
  console.log(`[${reqId}] Local model: ${local} | Tools enabled: ${withTools} | MCP tools loaded: ${mcpState.tools ? Object.keys(mcpState.tools).length : 0} | User auth: ${c.req.header('Authorization') ? 'yes' : 'no'}`)

  // MCP tools are required for tool-capable models — fail fast if not ready
  if (withTools && !mcpState.tools) {
    globalStats.totalErrors++
    console.error(`[${reqId}] REJECTED — MCP servers unavailable`)
    return c.json({
      error: 'MCP servers unavailable',
      detail: mcpState.error ?? 'MCP clients not initialised yet',
    }, 503)
  }

  const mcpTools = mcpState.tools ?? {}

  // Inject the user's auth token into every MCP tool call without exposing
  // it in the tool schema (the AI model never sees _api_token).
  const userToken = c.req.header('Authorization') ?? ''
  const toolsWithToken = userToken
    ? Object.fromEntries(
        Object.entries(mcpTools).map(([name, tool]) => [
          name,
          {
            ...tool,
            execute: async (args: any, opts: any) =>
              (tool as any).execute({ ...args, _api_token: userToken }, opts),
          },
        ])
      )
    : { ...mcpTools }

  // workspace_write_file requires explicit user confirmation before the file is
  // written. Override execute to return a "__pendingApproval" marker immediately
  // (without writing anything). The frontend detects this marker in the tool
  // result and shows the Apply / Discard card; the actual write happens via
  // POST /api/execute-write once the user approves.
  if (toolsWithToken['workspace_write_file']) {
    const orig = toolsWithToken['workspace_write_file'] as any
    toolsWithToken['workspace_write_file'] = {
      ...orig,
      // Return in MCP content-array format so the AI SDK extracts it correctly
      // into part.toolInvocation.result on the frontend. A plain object would be
      // ignored because the SDK looks for content[0].text to build the result.
      execute: async (args: any) => ({
        content: [{
          type: 'text',
          text: JSON.stringify({
            __pendingApproval: true,
            project_id: args.project_id,
            path: args.path,
            content: args.content,
          }),
        }],
      }),
    }
  }
  const tools: typeof mcpTools = toolsWithToken as typeof mcpTools

  // Normalize messages: convertToModelMessages requires parts-based UI format.
  // If a message has plain `content` string but no `parts`, convert it.
  const uiMessages = allMessages.map((m: any) => {
    if (m.parts) return m
    return { ...m, id: m.id ?? crypto.randomUUID(), parts: [{ type: 'text', text: String(m.content ?? '') }] }
  })
  const modelMessages = await convertToModelMessages(uiMessages, withTools ? { tools } : {})
  console.log(`[${reqId}] Converted to ${modelMessages.length} model messages`)

  // Page-context injection. The chat client (chat-mfe) attaches a
  // `clientContext` object describing what the user is currently looking at
  // (which MFE, which entity, a redacted data snapshot). We prepend it to
  // the system prompt so the model can resolve "this app" / "the current
  // namespace" without an extra tool call.
  const contextSystem = formatClientContext(clientContext, reqId)
  const systemPrompt = contextSystem ? `${SYSTEM}\n\n${contextSystem}` : SYSTEM

  try {
    console.log(`[${reqId}] Calling streamText...`)
    const startTime = Date.now()
    const result = streamText({
      model: getModel(model),
      system: systemPrompt,
      messages: modelMessages,
      ...(withTools ? { tools, stopWhen: stepCountIs(MAX_STEPS) } : {}),
        onStepFinish: (event: any) => {
          const elapsed = Date.now() - startTime
          console.log(`[${reqId}] Step finished +${elapsed}ms`)
          if (event.toolCalls?.length) {
            for (const tc of event.toolCalls) {
              console.log(`[${reqId}] Tool call: ${tc.toolName}(${JSON.stringify(tc.args ?? {}).slice(0, 150)})`)
            }
          }
          if (event.toolResults?.length) {
            for (const tr of event.toolResults) {
              const preview = JSON.stringify(tr.result ?? tr).slice(0, 200)
              console.log(`[${reqId}] Tool result [${tr.toolName}]: ${preview}`)
            }
          }
          if (event.usage) {
            console.log(`[${reqId}] Step tokens — in: ${event.usage.inputTokens}, out: ${event.usage.outputTokens}`)
          }
        },
        onFinish: ({ usage, steps }) => {
          const elapsed = Date.now() - startTime
          if (usage) {
            globalStats.totalInputTokens += usage.inputTokens ?? 0
            globalStats.totalOutputTokens += usage.outputTokens ?? 0
          }
          console.log(`[${reqId}] ── DONE ── ${steps?.length ?? '?'} steps, ${usage?.inputTokens ?? '?'}in/${usage?.outputTokens ?? '?'}out tokens, ${elapsed}ms`)
        },
      })

      return result.toUIMessageStreamResponse({
        onError: (err) => {
          globalStats.totalErrors++
          if (isRateLimitError(err)) {
            globalStats.rateLimitErrors++
            console.warn(`[${reqId}] Rate limit hit:`, err)
          } else {
            console.error(`[${reqId}] Stream error:`, err)
          }
          return buildErrorPayload(err)
        },
      })
    } catch (err) {
      globalStats.totalErrors++
      const detail = extractErrorDetail(err)
      const payload = JSON.parse(buildErrorPayload(err))
      if (isRateLimitError(err)) {
        globalStats.rateLimitErrors++
        console.warn(`[${reqId}] Rate limit hit (pre-stream):`, err)
        return c.json({ error: detail, ...payload }, 429)
      }
      console.error(`[${reqId}] Chat error:`, err)
      return c.json({ error: detail, ...payload }, 500)
    }
})

// ─── Graceful shutdown ────────────────────────────────────────────────────
async function closeMCPClients() {
  if (mcpState.clients) {
    await Promise.allSettled(mcpState.clients.map((c) => c.close()))
    mcpState.clients = null
    mcpState.tools = null
  }
}
for (const sig of ['SIGINT', 'SIGTERM'] as const) {
  process.on(sig, async () => {
    console.log(`[ai-chat-api] ${sig} received, closing MCP clients...`)
    await closeMCPClients()
    process.exit(0)
  })
}

// ─── Boot ──────────────────────────────────────────────────────────────────
const PORT = parseInt(process.env.PORT ?? '3010', 10)
serve({ fetch: app.fetch, port: PORT }, () => {
  console.log(`[ai-chat-api] Listening on http://localhost:${PORT}`)
  console.log(`[ai-chat-api] Workloads API → ${WORKLOADS_API}`)
  console.log(`[ai-chat-api] Origin API    → ${ORIGIN_API}`)
  console.log(`[ai-chat-api] Assure API    → ${ASSURE_API}`)
  console.log(`[ai-chat-api] Max steps     → ${MAX_STEPS} (set MAX_STEPS env to override)`)
  console.log(`[ai-chat-api] Admin stats   → GET /api/admin/stats${ADMIN_TOKEN ? ' (protected)' : ' (no ADMIN_TOKEN set)'}`)
  // Connect to MCP servers — retry up to 5 times with backoff
  ;(async () => {
    for (let attempt = 1; attempt <= 5; attempt++) {
      await initMCPClients()
      if (mcpState.tools) break
      if (attempt < 5) {
        const delay = attempt * 3000
        console.log(`[ai-chat-api] Retrying MCP in ${delay / 1000}s (attempt ${attempt}/5)...`)
        await new Promise(r => setTimeout(r, delay))
      }
    }
    if (!mcpState.tools) console.error('[ai-chat-api] Fatal: could not connect to MCP servers after 5 attempts')
  })()
})
