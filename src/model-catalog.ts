import type { CreditLedger } from './utils/credit-ledger.js';
import { explicitRequirements } from './utils/routing-input.js';
import type { CircuitBreakerState, LLMRequest, ModelCapabilities } from './types.js';
import { NoRouteError } from './errors.js';
import { isValidInputTokenCount } from './utils/input-token-count.js';
import { copyWithFields } from './utils/request-scope.js';
import { cloudflareOutputLimits } from './providers/cloudflare-output-limits.js';
import { cloudflareReasoningEffortCapability } from './providers/cloudflare-reasoning.js';
import { cloudflareStructuredOutputFormat } from './providers/cloudflare-structured-output.js';

export type ProviderName = 'openai' | 'anthropic' | 'cloudflare' | 'cerebras' | 'groq' | 'nvidia';
export type ModelLifecycle = 'active' | 'compatibility' | 'retired';
export type ModelRecommendationUseCase =
  | 'COST_EFFECTIVE'
  | 'HIGH_PERFORMANCE'
  | 'BALANCED'
  | 'TOOL_CALLING'
  | 'LONG_CONTEXT'
  | 'VISION'
  | 'RESEARCH';

export type ModelWorkloadClass =
  | 'summary'
  | 'planning'
  | 'code_draft'
  | 'long_context'
  | 'tool_loop'
  | 'vision'
  | 'research'
  | 'cost_effective'
  | 'balanced'
  | 'high_performance';

export type ModelPreferenceMap = Partial<
  Record<ModelRecommendationUseCase | ModelWorkloadClass, Partial<Record<ProviderName, string>>>
>;

export interface ModelCatalogEntry {
  provider: ProviderName;
  model: string;
  lifecycle: ModelLifecycle;
  useCases: ModelRecommendationUseCase[];
  capabilities: ModelCapabilities;
  speedScore: number;
  qualityScore: number;
  costScore: number;
  /**
   * Served only when a request names this model. Recommendations and automatic
   * routing skip it (for example, a model the adapter cannot yet use for every
   * request shape that routing might send it).
   */
  explicitOnly?: boolean;
}

type SelectionHealthEntry = {
  healthy?: boolean;
  circuitBreaker?: CircuitBreakerState | null;
};

export interface ModelSelectionContext {
  request?: Partial<LLMRequest>;
  providerHealth?: Partial<Record<ProviderName, SelectionHealthEntry>>;
  ledger?: Pick<CreditLedger, 'getDepletionEstimate' | 'utilizationPct'>;
  modelPreferences?: ModelPreferenceMap;
}

const WORKLOAD_USE_CASES: Record<ModelWorkloadClass, ModelRecommendationUseCase> = {
  summary: 'COST_EFFECTIVE',
  planning: 'BALANCED',
  code_draft: 'HIGH_PERFORMANCE',
  long_context: 'LONG_CONTEXT',
  tool_loop: 'TOOL_CALLING',
  vision: 'VISION',
  research: 'RESEARCH',
  cost_effective: 'COST_EFFECTIVE',
  balanced: 'BALANCED',
  high_performance: 'HIGH_PERFORMANCE',
};

const USE_CASES = new Set<ModelRecommendationUseCase>([
  'COST_EFFECTIVE',
  'HIGH_PERFORMANCE',
  'BALANCED',
  'TOOL_CALLING',
  'LONG_CONTEXT',
  'VISION',
  'RESEARCH',
]);

export const PROVIDER_FALLBACK_ORDER: ProviderName[] = [
  'cloudflare',
  'cerebras',
  'groq',
  'nvidia',
  'anthropic',
  'openai',
];

// Quality score scale (1–7):
//   7 = True frontier        (Claude Opus 4.6, top-tier proprietary)
//   6 = Near-frontier MoE    (gpt-oss-120b ≈ o4-mini, kimi-k2.6/k2.7, deepseek-v4-pro, full GLM-4.7)
//   5 = Strong large/MoE     (llama-3.3-70b, qwen3-30b-a3b, qwen2.5-coder-32b, glm-4.7-flash)
//   4 = Capable mid          (llama-4-scout, gpt-oss-20b, haiku-class)
//   3 = Capable small        (mistral-small-24b, llama 8B class)
//   2 = Limited small        (llama 3B class)
//   1 = Toy                  (<2B params)
// Speed/cost also 1–5 (5=fastest/cheapest). Scores inform rankModels() weighted selection.
function entry(
  provider: ProviderName,
  model: string,
  lifecycle: ModelLifecycle,
  useCases: ModelRecommendationUseCase[],
  capabilities: ModelCapabilities,
  scores: { speed: number; quality: number; cost: number },
  options: { explicitOnly?: boolean } = {},
): ModelCatalogEntry {
  const reasoningEffort = provider === 'cloudflare' ? cloudflareReasoningEffortCapability(model) : undefined;
  return {
    provider,
    model,
    lifecycle,
    useCases,
    capabilities: provider === 'cloudflare'
      ? {
        ...capabilities,
        ...(reasoningEffort ? { reasoningEffort } : {}),
        ...cloudflareOutputLimits(model),
        supportsStructuredOutput: !!cloudflareStructuredOutputFormat(model),
      }
      : capabilities,
    speedScore: scores.speed,
    qualityScore: scores.quality,
    costScore: scores.cost,
    ...(options.explicitOnly ? { explicitOnly: true } : {}),
  };
}

export const MODEL_CATALOG: readonly ModelCatalogEntry[] = [
  entry('openai', 'gpt-6-astra', 'active', ['HIGH_PERFORMANCE', 'TOOL_CALLING', 'LONG_CONTEXT', 'VISION'], {
    maxContextLength: 1050000,
    supportsStreaming: true,
    supportsTools: true,
    toolCalling: true,
    supportsVision: true,
    supportsBatching: false,
    inputTokenCost: 0.01,
    outputTokenCost: 0.05,
    description: 'GPT-6 Astra — OpenAI\'s flagship reasoning model; prompts over 272K tokens bill 2x input and 1.5x output'
  }, { speed: 3, quality: 7, cost: 1 }, { explicitOnly: true }),
  entry('openai', 'gpt-5.6-sol', 'active', ['HIGH_PERFORMANCE', 'TOOL_CALLING', 'LONG_CONTEXT', 'VISION'], {
    maxContextLength: 1050000,
    supportsStreaming: true,
    supportsTools: true,
    toolCalling: true,
    supportsVision: true,
    supportsBatching: false,
    inputTokenCost: 0.004,
    outputTokenCost: 0.02,
    description: 'GPT-5.6 Sol — reasoning model; promotional price stated through at least 2026-11-21; prompts over 272K tokens bill 2x input and 1.5x output'
  }, { speed: 3, quality: 7, cost: 2 }, { explicitOnly: true }),
  entry('openai', 'gpt-5.6-terra', 'active', ['BALANCED', 'TOOL_CALLING', 'LONG_CONTEXT', 'VISION'], {
    maxContextLength: 1050000,
    supportsStreaming: true,
    supportsTools: true,
    toolCalling: true,
    supportsVision: true,
    supportsBatching: false,
    inputTokenCost: 0.002,
    outputTokenCost: 0.012,
    description: 'GPT-5.6 Terra — mid-tier reasoning model; prompts over 272K tokens bill 2x input and 1.5x output'
  }, { speed: 4, quality: 6, cost: 3 }, { explicitOnly: true }),
  entry('openai', 'gpt-5.6-luna', 'active', ['COST_EFFECTIVE', 'BALANCED', 'TOOL_CALLING', 'LONG_CONTEXT', 'VISION'], {
    maxContextLength: 1050000,
    supportsStreaming: true,
    supportsTools: true,
    toolCalling: true,
    supportsVision: true,
    supportsBatching: false,
    inputTokenCost: 0.0002,
    outputTokenCost: 0.0012,
    description: 'GPT-5.6 Luna — low-cost reasoning model; prompts over 272K tokens bill 2x input and 1.5x output'
  }, { speed: 5, quality: 5, cost: 5 }, { explicitOnly: true }),
  entry('openai', 'gpt-5.5', 'active', ['HIGH_PERFORMANCE', 'TOOL_CALLING'], {
    maxContextLength: 1050000,
    supportsStreaming: true,
    supportsTools: true,
    toolCalling: true,
    supportsVision: true,
    supportsBatching: false,
    inputTokenCost: 0.005,
    outputTokenCost: 0.03,
    description: 'GPT-5.5 (alias of gpt-5.5-2026-04-23) — reasoning model; prompts over 272K tokens bill 2x input and 1.5x output'
  }, { speed: 3, quality: 6, cost: 1 }, { explicitOnly: true }),
  entry('openai', 'gpt-4o', 'retired', ['HIGH_PERFORMANCE', 'TOOL_CALLING'], {
    maxContextLength: 128000,
    supportsStreaming: true,
    supportsTools: true,
    supportsVision: true,
    supportsBatching: false,
    inputTokenCost: 0.005,
    outputTokenCost: 0.015,
    description: 'GPT-4o. Marked retired here only to keep it out of routing (the OpenAI adapter does not accept it); OpenAI has announced no shutdown for the gpt-4o alias, only for dated snapshots'
  }, { speed: 4, quality: 5, cost: 2 }),
  entry('openai', 'gpt-4o-mini', 'active', ['COST_EFFECTIVE', 'BALANCED', 'TOOL_CALLING', 'VISION', 'LONG_CONTEXT', 'HIGH_PERFORMANCE'], {
    maxContextLength: 128000,
    supportsStreaming: true,
    supportsTools: true,
    supportsVision: true,
    supportsBatching: false,
    inputTokenCost: 0.00015,
    outputTokenCost: 0.0006,
    description: 'GPT-4o mini (deprecated 2027-01-14, when OpenAI shuts it down; replacement gpt-6-luna)'
  }, { speed: 5, quality: 4, cost: 5 }),
  entry('openai', 'gpt-4-turbo', 'retired', ['HIGH_PERFORMANCE', 'LONG_CONTEXT'], {
    maxContextLength: 128000,
    supportsStreaming: true,
    supportsTools: true,
    supportsBatching: false,
    inputTokenCost: 0.01,
    outputTokenCost: 0.03,
    description: 'GPT-4 Turbo (deprecated 2026-10-23, when OpenAI shuts it down; replacement gpt-5.6-sol)'
  }, { speed: 3, quality: 4, cost: 2 }),
  entry('openai', 'gpt-4', 'retired', ['HIGH_PERFORMANCE'], {
    maxContextLength: 8192,
    supportsStreaming: true,
    supportsTools: true,
    supportsBatching: false,
    inputTokenCost: 0.03,
    outputTokenCost: 0.06,
    description: 'GPT-4 (deprecated 2026-10-23, when OpenAI shuts it down; replacement gpt-5.6-sol)'
  }, { speed: 2, quality: 4, cost: 1 }),
  entry('openai', 'gpt-3.5-turbo', 'retired', ['COST_EFFECTIVE'], {
    maxContextLength: 16385,
    supportsStreaming: true,
    supportsTools: true,
    supportsBatching: false,
    inputTokenCost: 0.0005,
    outputTokenCost: 0.0015,
    description: 'GPT-3.5 Turbo (deprecated 2026-10-23, when OpenAI shuts it down; replacement gpt-5.6-terra)'
  }, { speed: 4, quality: 2, cost: 3 }),
  entry('openai', 'gpt-3.5-turbo-16k', 'retired', ['LONG_CONTEXT'], {
    maxContextLength: 16385,
    supportsStreaming: true,
    supportsTools: true,
    supportsBatching: false,
    inputTokenCost: 0.001,
    outputTokenCost: 0.002,
    description: 'GPT-3.5 Turbo 16k (no longer a valid OpenAI model ID; gpt-3.5-turbo-16k-0613 shut down 2024-09-13)'
  }, { speed: 3, quality: 2, cost: 3 }),

  entry('anthropic', 'claude-fable-5-1', 'active', ['HIGH_PERFORMANCE', 'LONG_CONTEXT', 'VISION', 'TOOL_CALLING'], {
    maxContextLength: 1000000,
    supportsStreaming: true,
    supportsTools: true,
    supportsVision: true,
    supportsBatching: false,
    supportsPromptCache: true,
    inputTokenCost: 0.01,
    outputTokenCost: 0.05,
    description: 'Claude Fable 5.1 — top tier for demanding reasoning and long-horizon agentic work; adaptive thinking always on'
  }, { speed: 2, quality: 7, cost: 1 }, { explicitOnly: true }),
  entry('anthropic', 'claude-opus-5-5', 'active', ['HIGH_PERFORMANCE', 'LONG_CONTEXT', 'VISION', 'TOOL_CALLING'], {
    maxContextLength: 1000000,
    supportsStreaming: true,
    supportsTools: true,
    supportsVision: true,
    supportsBatching: false,
    supportsPromptCache: true,
    inputTokenCost: 0.004,
    outputTokenCost: 0.02,
    description: 'Claude Opus 5.5 — Anthropic\'s recommended starting model; adaptive thinking always on'
  }, { speed: 3, quality: 7, cost: 2 }, { explicitOnly: true }),
  entry('anthropic', 'claude-sonnet-5-5', 'active', ['HIGH_PERFORMANCE', 'BALANCED', 'LONG_CONTEXT', 'VISION', 'TOOL_CALLING'], {
    maxContextLength: 1000000,
    supportsStreaming: true,
    supportsTools: true,
    supportsVision: true,
    supportsBatching: false,
    supportsPromptCache: true,
    inputTokenCost: 0.002,
    outputTokenCost: 0.01,
    description: 'Claude Sonnet 5.5 — balanced speed and intelligence'
  }, { speed: 4, quality: 6, cost: 4 }, { explicitOnly: true }),
  entry('anthropic', 'claude-haiku-5-5', 'active', ['COST_EFFECTIVE', 'BALANCED', 'TOOL_CALLING', 'VISION', 'LONG_CONTEXT'], {
    maxContextLength: 1000000,
    supportsStreaming: true,
    supportsTools: true,
    supportsVision: true,
    supportsBatching: false,
    supportsPromptCache: true,
    inputTokenCost: 0.0001,
    outputTokenCost: 0.0005,
    description: 'Claude Haiku 5.5 — fastest tier; prompts over 100K tokens bill at 5x these rates'
  }, { speed: 5, quality: 5, cost: 5 }, { explicitOnly: true }),
  entry('anthropic', 'claude-opus-4-6', 'active', ['HIGH_PERFORMANCE', 'LONG_CONTEXT', 'VISION', 'TOOL_CALLING'], {
    maxContextLength: 1000000,
    supportsStreaming: true,
    supportsTools: true,
    supportsVision: true,
    supportsBatching: false,
    inputTokenCost: 0.005,
    outputTokenCost: 0.025,
    description: 'Claude Opus 4.6 (legacy on the Claude API; retirement not sooner than 2027-02-05)'
  }, { speed: 2, quality: 7, cost: 1 }),
  entry('anthropic', 'claude-sonnet-4-6', 'active', ['HIGH_PERFORMANCE', 'LONG_CONTEXT', 'VISION', 'TOOL_CALLING', 'BALANCED'], {
    maxContextLength: 1000000,
    supportsStreaming: true,
    supportsTools: true,
    supportsVision: true,
    supportsBatching: false,
    inputTokenCost: 0.003,
    outputTokenCost: 0.015,
    description: 'Claude Sonnet 4.6 (legacy on the Claude API; retirement not sooner than 2027-02-17)'
  }, { speed: 3, quality: 6, cost: 3 }),
  entry('anthropic', 'claude-opus-4-20250514', 'retired', ['HIGH_PERFORMANCE', 'LONG_CONTEXT'], {
    maxContextLength: 200000,
    supportsStreaming: true,
    supportsTools: true,
    supportsBatching: false,
    inputTokenCost: 0.015,
    outputTokenCost: 0.075,
    description: 'Claude Opus 4 (retired on the Claude API 2026-06-15)'
  }, { speed: 2, quality: 7, cost: 1 }),
  entry('anthropic', 'claude-sonnet-4-20250514', 'retired', ['HIGH_PERFORMANCE', 'BALANCED', 'TOOL_CALLING', 'LONG_CONTEXT'], {
    maxContextLength: 200000,
    supportsStreaming: true,
    supportsTools: true,
    supportsBatching: false,
    inputTokenCost: 0.003,
    outputTokenCost: 0.015,
    description: 'Claude Sonnet 4 (retired on the Claude API 2026-06-15)'
  }, { speed: 3, quality: 4, cost: 3 }),
  entry('anthropic', 'claude-haiku-4-5-20251001', 'active', ['COST_EFFECTIVE', 'BALANCED', 'TOOL_CALLING', 'VISION', 'LONG_CONTEXT'], {
    maxContextLength: 200000,
    supportsStreaming: true,
    supportsTools: true,
    supportsVision: true,
    supportsBatching: false,
    inputTokenCost: 0.001,
    outputTokenCost: 0.005,
    description: 'Claude Haiku 4.5 (legacy on the Claude API; retirement not sooner than 2026-10-15, no notice yet)'
  }, { speed: 4, quality: 4, cost: 5 }),
  entry('anthropic', 'claude-3-7-sonnet-20250219', 'retired', ['HIGH_PERFORMANCE', 'LONG_CONTEXT'], {
    maxContextLength: 200000,
    supportsStreaming: true,
    supportsTools: true,
    supportsBatching: false,
    inputTokenCost: 0.003,
    outputTokenCost: 0.015,
    description: 'Claude 3.7 Sonnet (retired on the Claude API 2026-02-19)'
  }, { speed: 3, quality: 4, cost: 3 }),
  entry('anthropic', 'claude-3-5-sonnet-20241022', 'retired', ['BALANCED', 'LONG_CONTEXT'], {
    maxContextLength: 200000,
    supportsStreaming: true,
    supportsTools: true,
    supportsBatching: false,
    inputTokenCost: 0.003,
    outputTokenCost: 0.015,
    description: 'Claude 3.5 Sonnet (retired on the Claude API 2025-10-28)'
  }, { speed: 3, quality: 4, cost: 3 }),
  entry('anthropic', 'claude-3-5-haiku-20241022', 'retired', ['COST_EFFECTIVE', 'BALANCED'], {
    maxContextLength: 200000,
    supportsStreaming: true,
    supportsTools: true,
    supportsBatching: false,
    inputTokenCost: 0.0008,
    outputTokenCost: 0.004,
    description: 'Claude 3.5 Haiku (retired on the Claude API 2026-02-19)'
  }, { speed: 4, quality: 3, cost: 4 }),
  entry('anthropic', 'claude-3-opus-20240229', 'retired', ['HIGH_PERFORMANCE'], {
    maxContextLength: 200000,
    supportsStreaming: true,
    supportsTools: true,
    supportsBatching: false,
    inputTokenCost: 0.015,
    outputTokenCost: 0.075,
    description: 'Claude 3 Opus (retired on the Claude API 2026-01-05)'
  }, { speed: 2, quality: 4, cost: 1 }),
  entry('anthropic', 'claude-3-sonnet-20240229', 'retired', ['BALANCED'], {
    maxContextLength: 200000,
    supportsStreaming: true,
    supportsTools: true,
    supportsBatching: false,
    inputTokenCost: 0.003,
    outputTokenCost: 0.015,
    description: 'Claude 3 Sonnet (retired on the Claude API 2025-07-21)'
  }, { speed: 3, quality: 3, cost: 2 }),

  entry('cloudflare', '@cf/meta/llama-3.1-8b-instruct', 'retired', ['COST_EFFECTIVE'], {
    maxContextLength: 8192,
    supportsStreaming: true,
    supportsTools: false,
    supportsBatching: true,
    inputTokenCost: 0.000282,
    outputTokenCost: 0.000827,
    description: 'Workers AI Llama 3.1 8B (deprecated on Workers AI 2026-05-30; no longer in the model catalog)'
  }, { speed: 5, quality: 2, cost: 5 }),
  entry('cloudflare', '@cf/meta/llama-3.1-70b-instruct', 'retired', ['HIGH_PERFORMANCE'], {
    maxContextLength: 8192,
    supportsStreaming: true,
    supportsTools: false,
    supportsBatching: true,
    inputTokenCost: 0.0000005,
    outputTokenCost: 0.0000005,
    description: 'Workers AI Llama 3.1 70B (deprecated on Workers AI 2026-05-30; no longer in the model catalog)'
  }, { speed: 3, quality: 4, cost: 4 }),
  entry('cloudflare', '@cf/meta/llama-3-8b-instruct', 'retired', ['COST_EFFECTIVE'], {
    maxContextLength: 8192,
    supportsStreaming: true,
    supportsTools: false,
    supportsBatching: true,
    inputTokenCost: 0.000282,
    outputTokenCost: 0.000827,
    description: 'Workers AI Llama 3 8B (deprecated on Workers AI 2026-05-30; no longer in the model catalog)'
  }, { speed: 4, quality: 2, cost: 5 }),
  entry('cloudflare', '@cf/meta/llama-2-7b-chat-int8', 'retired', ['COST_EFFECTIVE'], {
    maxContextLength: 4096,
    supportsStreaming: true,
    supportsTools: false,
    supportsBatching: true,
    inputTokenCost: 0.00000005,
    outputTokenCost: 0.00000005,
    description: 'Workers AI Llama 2 7B (deprecated on Workers AI 2026-05-30; no longer in the model catalog)'
  }, { speed: 4, quality: 1, cost: 5 }),
  entry('cloudflare', '@cf/microsoft/phi-2', 'retired', ['COST_EFFECTIVE'], {
    maxContextLength: 2048,
    supportsStreaming: true,
    supportsTools: false,
    supportsBatching: true,
    inputTokenCost: 0.00000002,
    outputTokenCost: 0.00000002,
    description: 'Workers AI Phi-2 (deprecated on Workers AI 2026-05-30; no longer in the model catalog)'
  }, { speed: 4, quality: 1, cost: 5 }),
  entry('cloudflare', '@cf/mistral/mistral-7b-instruct-v0.1', 'retired', ['BALANCED'], {
    maxContextLength: 8192,
    supportsStreaming: true,
    supportsTools: false,
    supportsBatching: true,
    inputTokenCost: 0.00011,
    outputTokenCost: 0.00019,
    description: 'Workers AI Mistral 7B (deprecated on Workers AI 2026-05-30; no longer in the model catalog)'
  }, { speed: 4, quality: 2, cost: 5 }),
  entry('cloudflare', '@cf/openchat/openchat-3.5-0106', 'retired', ['BALANCED'], {
    maxContextLength: 8192,
    supportsStreaming: true,
    supportsTools: false,
    supportsBatching: true,
    inputTokenCost: 0.0000001,
    outputTokenCost: 0.0000001,
    description: 'Workers AI OpenChat 3.5 (deprecated on Workers AI 2025-10-01; no longer in the model catalog)'
  }, { speed: 4, quality: 2, cost: 5 }),
  entry('cloudflare', '@cf/openai/gpt-oss-120b', 'active', ['TOOL_CALLING', 'HIGH_PERFORMANCE'], {
    maxContextLength: 128000,
    supportsStreaming: true,
    supportsTools: true,
    toolCalling: true,
    supportsBatching: true,
    inputTokenCost: 0.00035,
    outputTokenCost: 0.00075,
    description: 'Workers AI GPT-OSS 120B — OpenAI open-weight 117B/5.1B-active MoE, near o4-mini class (not Phi-4)'
  }, { speed: 4, quality: 6, cost: 4 }),
  entry('cloudflare', '@cf/moonshotai/kimi-k2.6', 'active', ['HIGH_PERFORMANCE', 'TOOL_CALLING', 'LONG_CONTEXT', 'VISION', 'BALANCED'], {
    maxContextLength: 262144,
    supportsStreaming: true,
    supportsTools: true,
    toolCalling: true,
    supportsVision: true,
    supportsBatching: true,
    inputTokenCost: 0.00095,
    outputTokenCost: 0.004,
    description: 'Workers AI Kimi K2.6 — 1T/32B-active MoE, frontier-scale agent model; vision, 262K context, tool calling (Moonshot self-reported benchmarks)'
  }, { speed: 3, quality: 6, cost: 5 }),
  entry('cloudflare', '@cf/meta/llama-3.3-70b-instruct-fp8-fast', 'active', ['COST_EFFECTIVE', 'BALANCED', 'HIGH_PERFORMANCE', 'TOOL_CALLING'], {
    maxContextLength: 24000,
    supportsStreaming: true,
    supportsTools: true,
    toolCalling: true,
    supportsBatching: true,
    inputTokenCost: 0.000293,
    outputTokenCost: 0.002253,
    description: 'Workers AI Llama 3.3 70B FP8 Fast — primary COST_EFFECTIVE choice; fast FP8 inference, full tool calling'
  }, { speed: 5, quality: 5, cost: 5 }),
  entry('cloudflare', '@cf/openai/gpt-oss-20b', 'active', ['COST_EFFECTIVE', 'TOOL_CALLING'], {
    maxContextLength: 131072,
    supportsStreaming: true,
    supportsTools: true,
    toolCalling: true,
    supportsBatching: true,
    inputTokenCost: 0.0002,
    outputTokenCost: 0.0003,
    description: 'Workers AI GPT-OSS 20B — lightweight tool-calling model; cost-effective complement to gpt-oss-120b'
  }, { speed: 5, quality: 4, cost: 5 }),
  entry('cloudflare', '@cf/qwen/qwen2.5-coder-32b-instruct', 'active', ['COST_EFFECTIVE', 'BALANCED'], {
    maxContextLength: 32768,
    supportsStreaming: true,
    supportsTools: false,
    supportsBatching: true,
    inputTokenCost: 0.00066,
    outputTokenCost: 0.001,
    description: 'Workers AI Qwen 2.5 Coder 32B — purpose-built for code generation and completion'
  }, { speed: 4, quality: 5, cost: 5 }),
  entry('cloudflare', '@cf/mistralai/mistral-small-3.1-24b-instruct', 'active', ['BALANCED', 'TOOL_CALLING'], {
    maxContextLength: 131072,
    supportsStreaming: true,
    supportsTools: true,
    toolCalling: true,
    supportsVision: true,
    supportsBatching: true,
    inputTokenCost: 0.000351,
    outputTokenCost: 0.000555,
    description: 'Workers AI Mistral Small 3.1 24B — vision + tool calling; weakest of the active CF set'
  }, { speed: 4, quality: 3, cost: 5 }),
  entry('cloudflare', '@cf/qwen/qwen3-30b-a3b-fp8', 'active', ['BALANCED', 'HIGH_PERFORMANCE'], {
    maxContextLength: 32768,
    supportsStreaming: true,
    supportsTools: true,
    toolCalling: true,
    supportsBatching: false,
    inputTokenCost: 0.0000509,
    outputTokenCost: 0.000335,
    description: 'Workers AI Qwen3 30B FP8 — state-of-the-art Qwen3 for balanced/high-performance tasks'
  }, { speed: 4, quality: 5, cost: 5 }),
  entry('cloudflare', '@cf/qwen/qwen3.8-27b', 'active', ['BALANCED', 'HIGH_PERFORMANCE', 'TOOL_CALLING', 'LONG_CONTEXT', 'VISION'], {
    maxContextLength: 262144,
    supportsStreaming: true,
    supportsTools: true,
    toolCalling: true,
    supportsVision: true,
    supportsBatching: false,
    inputTokenCost: 0.00045,
    outputTokenCost: 0.0032,
    description: 'Workers AI Qwen 3.8 27B — vision-language model for reasoning and multi-turn function calling with 262K context'
  }, { speed: 4, quality: 5, cost: 3 }),
  entry('cloudflare', '@cf/meta/llama-3.2-1b-instruct', 'active', ['COST_EFFECTIVE'], {
    maxContextLength: 60000,
    supportsStreaming: true,
    supportsTools: false,
    supportsBatching: true,
    inputTokenCost: 0.000027,
    outputTokenCost: 0.000201,
    description: 'Workers AI Llama 3.2 1B — ultra-cheap tiny model for simple classification and summary'
  }, { speed: 5, quality: 2, cost: 5 }),
  entry('cloudflare', '@cf/meta/llama-3.2-3b-instruct', 'active', ['COST_EFFECTIVE'], {
    maxContextLength: 80000,
    supportsStreaming: true,
    supportsTools: false,
    supportsBatching: true,
    inputTokenCost: 0.0000509,
    outputTokenCost: 0.000335,
    description: 'Workers AI Llama 3.2 3B — cheap small model, step up from 1B'
  }, { speed: 5, quality: 3, cost: 5 }),
  entry('cloudflare', '@cf/meta/llama-3.1-8b-instruct-fp8', 'active', ['COST_EFFECTIVE'], {
    maxContextLength: 32000,
    supportsStreaming: true,
    supportsTools: false,
    supportsBatching: false,
    inputTokenCost: 0.000152,
    outputTokenCost: 0.000287,
    description: 'Workers AI Llama 3.1 8B FP8 — the listed Llama 3.1 8B variant after the 2026-05-30 deprecations'
  }, { speed: 5, quality: 3, cost: 5 }),
  entry('cloudflare', '@cf/ibm-granite/granite-4.0-h-micro', 'active', ['COST_EFFECTIVE'], {
    maxContextLength: 131000,
    supportsStreaming: true,
    supportsTools: true,
    toolCalling: true,
    supportsBatching: false,
    inputTokenCost: 0.000017,
    outputTokenCost: 0.000112,
    description: 'Workers AI IBM Granite 4.0 H Micro — very low cost small model with function calling'
  }, { speed: 5, quality: 3, cost: 5 }),
  entry('cloudflare', '@cf/aisingapore/gemma-sea-lion-v4-27b-it', 'active', [], {
    maxContextLength: 128000,
    supportsStreaming: true,
    supportsTools: false,
    supportsBatching: false,
    inputTokenCost: 0.000351,
    outputTokenCost: 0.000555,
    description: 'Workers AI SEA-LION v4 27B — Gemma-based model for Southeast Asian languages; explicit requests only'
  }, { speed: 4, quality: 4, cost: 4 }, { explicitOnly: true }),
  entry('cloudflare', '@cf/moonshotai/kimi-k2.7-code', 'active', ['BALANCED', 'TOOL_CALLING'], {
    maxContextLength: 262144,
    supportsVision: true,
    supportsStreaming: true,
    supportsTools: true,
    toolCalling: true,
    supportsBatching: false,
    inputTokenCost: 0.00095,
    outputTokenCost: 0.004,
    description: 'Workers AI Kimi K2.7 Code — K2.6 retuned for code, 30% fewer thinking tokens; SWE-bench 78.2 (Moonshot self-reported)'
  }, { speed: 3, quality: 6, cost: 5 }),
  entry('cloudflare', '@cf/zai-org/glm-4.7-flash', 'active', ['RESEARCH'], {
    maxContextLength: 131072,
    supportsStreaming: true,
    supportsTools: true,
    toolCalling: true,
    supportsBatching: true,
    inputTokenCost: 0.0000605,
    outputTokenCost: 0.0004,
    thinkingModel: true,
    description: 'Workers AI GLM-4.7-Flash — 30B/3B-active MoE CoT model; emits <think> reasoning traces, RESEARCH-only routing'
  }, { speed: 5, quality: 5, cost: 5 }),
  entry('cloudflare', 'deepseek/deepseek-v4-pro', 'active', ['HIGH_PERFORMANCE', 'BALANCED'], {
    maxContextLength: 131072,
    supportsStreaming: true,
    supportsTools: false,
    supportsBatching: true,
    inputTokenCost: 0.00174,
    outputTokenCost: 0.00348,
    description: 'DeepSeek V4 Pro via the AI Gateway unified catalog (served by Fireworks; not a Workers AI model). For Workers AI use @cf/deepseek-ai/deepseek-v4-pro-0813'
  }, { speed: 3, quality: 6, cost: 3 }),
  entry('cloudflare', '@cf/deepseek-ai/deepseek-v4-flash-0731', 'active', ['BALANCED', 'HIGH_PERFORMANCE', 'TOOL_CALLING', 'LONG_CONTEXT'], {
    maxContextLength: 1048576,
    supportsStreaming: true,
    supportsTools: true,
    toolCalling: true,
    supportsBatching: true,
    inputTokenCost: 0.00044,
    outputTokenCost: 0.00132,
    description: 'Workers AI DeepSeek V4 Flash 0731 — fast hosted reasoning and agentic model; 1M context and function calling'
  }, { speed: 4, quality: 6, cost: 4 }),
  // https://developers.cloudflare.com/workers-ai/models/deepseek-v4.1-flash-1017/ (checked 2026-11-08).
  // The page lists vision, but not the image input shape, so vision stays off until it is verified.
  entry('cloudflare', '@cf/deepseek-ai/deepseek-v4.1-flash-1017', 'active', ['BALANCED', 'HIGH_PERFORMANCE', 'TOOL_CALLING', 'LONG_CONTEXT'], {
    maxContextLength: 1048576,
    supportsStreaming: true,
    supportsTools: true,
    toolCalling: true,
    supportsBatching: true,
    inputTokenCost: 0.0003,
    outputTokenCost: 0.0012,
    description: 'Workers AI DeepSeek V4.1 Flash 1017 — hosted reasoning and agentic model; 1M context and function calling'
    // Cost score ties V4 Flash on purpose, though V4.1 is cheaper: a higher score would
    // move it ahead of Llama 3.3 70B Fast in BALANCED fallback, a second paid-only model
    // before one that works on Workers Free. Listed after V4 Flash, so ties keep V4 Flash first.
  }, { speed: 4, quality: 6, cost: 4 }),
  entry('cloudflare', '@cf/deepseek-ai/deepseek-v4-pro-0813', 'active', ['HIGH_PERFORMANCE', 'TOOL_CALLING', 'LONG_CONTEXT'], {
    maxContextLength: 1048576,
    supportsStreaming: true,
    supportsTools: true,
    toolCalling: true,
    supportsBatching: true,
    inputTokenCost: 0.00132,
    outputTokenCost: 0.00396,
    description: 'Workers AI DeepSeek V4 Pro 0813 — hosted long-horizon reasoning and agentic model; 1M context and function calling'
  }, { speed: 3, quality: 6, cost: 3 }),
  entry('cloudflare', '@cf/tinyllama/tinyllama-1.1b-chat-v1.0', 'retired', ['COST_EFFECTIVE'], {
    maxContextLength: 2048,
    supportsStreaming: true,
    supportsTools: false,
    supportsBatching: true,
    inputTokenCost: 0.00000001,
    outputTokenCost: 0.00000001,
    description: 'Workers AI TinyLlama (deprecated on Workers AI 2025-10-01; no longer in the model catalog)'
  }, { speed: 5, quality: 1, cost: 5 }),
  entry('cloudflare', '@cf/qwen/qwen1.5-0.5b-chat', 'retired', ['COST_EFFECTIVE'], {
    maxContextLength: 2048,
    supportsStreaming: true,
    supportsTools: false,
    supportsBatching: true,
    inputTokenCost: 0.00000001,
    outputTokenCost: 0.00000001,
    description: 'Workers AI Qwen 1.5 0.5B (deprecated on Workers AI 2025-10-01; no longer in the model catalog)'
  }, { speed: 5, quality: 1, cost: 5 }),
  entry('cloudflare', '@cf/qwen/qwen1.5-1.8b-chat', 'retired', ['COST_EFFECTIVE'], {
    maxContextLength: 4096,
    supportsStreaming: true,
    supportsTools: false,
    supportsBatching: true,
    inputTokenCost: 0.00000002,
    outputTokenCost: 0.00000002,
    description: 'Workers AI Qwen 1.5 1.8B (deprecated on Workers AI 2025-10-01; no longer in the model catalog)'
  }, { speed: 5, quality: 1, cost: 5 }),
  entry('cloudflare', '@cf/qwen/qwen1.5-14b-chat-awq', 'retired', ['BALANCED'], {
    maxContextLength: 8192,
    supportsStreaming: true,
    supportsTools: false,
    supportsBatching: true,
    inputTokenCost: 0.0000002,
    outputTokenCost: 0.0000002,
    description: 'Workers AI Qwen 1.5 14B (deprecated on Workers AI 2025-10-01; no longer in the model catalog)'
  }, { speed: 4, quality: 3, cost: 4 }),
  entry('cloudflare', '@cf/qwen/qwen1.5-7b-chat-awq', 'retired', ['BALANCED'], {
    maxContextLength: 8192,
    supportsStreaming: true,
    supportsTools: false,
    supportsBatching: true,
    inputTokenCost: 0.0000001,
    outputTokenCost: 0.0000001,
    description: 'Workers AI Qwen 1.5 7B (deprecated on Workers AI 2025-10-01; no longer in the model catalog)'
  }, { speed: 4, quality: 2, cost: 4 }),
  entry('cloudflare', '@cf/google/gemma-4-26b-a4b-it', 'active', ['COST_EFFECTIVE', 'VISION', 'TOOL_CALLING', 'LONG_CONTEXT'], {
    maxContextLength: 256000,
    supportsStreaming: true,
    supportsTools: true,
    toolCalling: true,
    supportsVision: true,
    supportsBatching: true,
    inputTokenCost: 0.0000001,
    outputTokenCost: 0.0000003,
    description: 'Workers AI Gemma 4 26B'
  }, { speed: 4, quality: 4, cost: 5 }),
  entry('cloudflare', '@cf/meta/llama-4-scout-17b-16e-instruct', 'active', ['HIGH_PERFORMANCE', 'VISION', 'TOOL_CALLING', 'LONG_CONTEXT'], {
    maxContextLength: 131000,
    supportsStreaming: true,
    supportsTools: true,
    toolCalling: true,
    supportsVision: true,
    supportsBatching: true,
    inputTokenCost: 0.00027,
    outputTokenCost: 0.00085,
    description: 'Workers AI Llama 4 Scout — 109B/17B-active MoE; multimodal + 10M ctx, capability ≈ Llama 3.3 70B dense'
  }, { speed: 4, quality: 4, cost: 4 }),
  entry('cloudflare', '@cf/meta/llama-3.2-11b-vision-instruct', 'active', ['VISION'], {
    maxContextLength: 128000,
    supportsStreaming: true,
    supportsTools: false,
    supportsVision: true,
    supportsBatching: true,
    inputTokenCost: 0.0000485,
    outputTokenCost: 0.000676,
    description: 'Workers AI Llama 3.2 Vision'
  }, { speed: 4, quality: 3, cost: 4 }),
  entry('cloudflare', '@cf/nvidia/nemotron-3-120b-a12b', 'active', ['HIGH_PERFORMANCE', 'TOOL_CALLING', 'LONG_CONTEXT'], {
    maxContextLength: 256000,
    supportsStreaming: true,
    supportsTools: true,
    toolCalling: true,
    supportsBatching: true,
    inputTokenCost: 0.0005,
    outputTokenCost: 0.0015,
    description: 'Workers AI NVIDIA Nemotron-3 120B — hybrid MoE, parallel function calling, 256K context'
  }, { speed: 3, quality: 5, cost: 5 }),
  entry('cloudflare', '@cf/deepseek-ai/deepseek-r1-distill-qwen-32b', 'active', ['RESEARCH'], {
    maxContextLength: 80000,
    supportsStreaming: true,
    supportsTools: false,
    supportsBatching: true,
    inputTokenCost: 0.000497,
    outputTokenCost: 0.004881,
    thinkingModel: true,
    description: 'Workers AI DeepSeek-R1-Distill-Qwen-32B — chain-of-thought reasoning model; outputs thinking traces'
  }, { speed: 3, quality: 5, cost: 5 }),
  entry('cloudflare', '@cf/qwen/qwq-32b', 'active', ['RESEARCH'], {
    maxContextLength: 24000,
    supportsStreaming: true,
    supportsTools: false,
    supportsBatching: true,
    inputTokenCost: 0.00066,
    outputTokenCost: 0.001,
    thinkingModel: true,
    description: 'Workers AI QwQ-32B — native thinking/reasoning model; outputs chain-of-thought traces'
  }, { speed: 4, quality: 5, cost: 5 }),
  // Third-party model via CF binding — requires external Anthropic billing through CF dashboard,
  // NOT a native CF Workers AI model. Excluded from standard routing tags (no HIGH_PERFORMANCE)
  // so auto-routing never selects it. Only reached by explicit model name request.
  entry('cloudflare', 'anthropic/claude-opus-4.8', 'active', ['LONG_CONTEXT'], {
    maxContextLength: 1000000,
    supportsStreaming: false,
    supportsTools: false,
    supportsBatching: false,
    inputTokenCost: 0.005,
    outputTokenCost: 0.025,
    description: 'Claude Opus 4.8 via the AI Gateway unified catalog (not a Workers AI model); 1M context. Anthropic lists Opus 4.8 as legacy'
  }, { speed: 2, quality: 7, cost: 3 }),
  entry('cloudflare', '@cf/zai-org/glm-5.2', 'active', ['HIGH_PERFORMANCE', 'TOOL_CALLING', 'LONG_CONTEXT'], {
    maxContextLength: 262144,
    supportsStreaming: true,
    supportsTools: true,
    toolCalling: true,
    supportsBatching: true,
    inputTokenCost: 0.0014,
    outputTokenCost: 0.0044,
    description: 'Workers AI GLM-5.2 — Z.ai flagship agentic coder; 262K ctx, direct-response (not CoT), function calling'
  }, { speed: 4, quality: 6, cost: 3 }),
  entry('cloudflare', '@cf/zai-org/glm-5.3', 'active', ['HIGH_PERFORMANCE', 'TOOL_CALLING', 'LONG_CONTEXT'], {
    maxContextLength: 1048576,
    supportsStreaming: true,
    supportsTools: true,
    toolCalling: true,
    supportsBatching: true,
    inputTokenCost: 0.0014,
    outputTokenCost: 0.0044,
    description: 'Workers AI GLM-5.3 — flagship agentic coding model; 1M context, reasoning, function calling, and structured output'
  }, { speed: 4, quality: 7, cost: 3 }),
  entry('cloudflare', '@cf/zai-org/glm-5.3-flash', 'active', ['COST_EFFECTIVE', 'BALANCED', 'HIGH_PERFORMANCE', 'TOOL_CALLING', 'LONG_CONTEXT', 'VISION'], {
    maxContextLength: 1048576,
    supportsStreaming: true,
    supportsTools: true,
    toolCalling: true,
    supportsVision: true,
    supportsBatching: true,
    inputTokenCost: 0.00015,
    outputTokenCost: 0.0005,
    description: 'Workers AI GLM-5.3 Flash — multimodal 320B/18B-active MoE; 1M context, reasoning, function calling, and vision'
  }, { speed: 5, quality: 6, cost: 5 }),
  entry('cloudflare', '@cf/moonshotai/kimi-k2.5', 'retired', ['HIGH_PERFORMANCE', 'TOOL_CALLING', 'LONG_CONTEXT', 'VISION'], {
    maxContextLength: 256000,
    supportsStreaming: true,
    supportsTools: true,
    toolCalling: true,
    supportsVision: true,
    supportsBatching: true,
    inputTokenCost: 0.0000006,
    outputTokenCost: 0.000003,
    description: 'Workers AI Kimi K2.5 — EOL 2026-05-30; predecessor to K2.6, 256K ctx, vision + tool calling'
  }, { speed: 3, quality: 5, cost: 4 }),
  entry('cloudflare', '@cf/google/gemma-3-12b-it', 'retired', ['COST_EFFECTIVE', 'VISION', 'LONG_CONTEXT'], {
    maxContextLength: 80000,
    supportsStreaming: true,
    supportsTools: false,
    supportsVision: true,
    supportsBatching: true,
    inputTokenCost: 0.00000035,
    outputTokenCost: 0.00000056,
    description: 'Workers AI Gemma 3 12B IT — EOL 2026-05-30; multimodal, 140+ languages, LoRA support'
  }, { speed: 4, quality: 3, cost: 4 }),

  entry('cerebras', 'llama-3.1-8b', 'compatibility', ['COST_EFFECTIVE', 'BALANCED'], {
    maxContextLength: 128000,
    supportsStreaming: true,
    supportsTools: false,
    supportsBatching: false,
    inputTokenCost: 0.0001,
    outputTokenCost: 0.0001,
    description: 'Cerebras Llama 3.1 8B (deprecated 2026-05-27)'
  }, { speed: 5, quality: 3, cost: 5 }),
  entry('cerebras', 'llama-3.3-70b', 'retired', ['HIGH_PERFORMANCE', 'BALANCED'], {
    maxContextLength: 128000,
    supportsStreaming: true,
    supportsTools: false,
    supportsBatching: false,
    inputTokenCost: 0.0006,
    outputTokenCost: 0.0006,
    description: 'Cerebras Llama 3.3 70B (retired)'
  }, { speed: 5, quality: 4, cost: 4 }),
  entry('cerebras', 'zai-glm-4.7', 'active', ['HIGH_PERFORMANCE', 'TOOL_CALLING', 'LONG_CONTEXT'], {
    maxContextLength: 131072,
    supportsStreaming: true,
    supportsTools: true,
    supportsBatching: false,
    supportsPromptCache: true,
    inputTokenCost: 0.00225,
    outputTokenCost: 0.00275,
    description: 'Cerebras ZAI-GLM 4.7 — full (non-flash) GLM-4.7; reasoning, tool calling, predicted outputs; patch task default'
  }, { speed: 4, quality: 6, cost: 2 }),
  entry('cerebras', 'qwen-3-235b-a22b-instruct-2507', 'compatibility', ['TOOL_CALLING', 'BALANCED', 'HIGH_PERFORMANCE', 'LONG_CONTEXT'], {
    maxContextLength: 131072,
    supportsStreaming: true,
    supportsTools: true,
    supportsBatching: false,
    supportsPromptCache: true,
    inputTokenCost: 0.0006,
    outputTokenCost: 0.0012,
    description: 'Cerebras Qwen 3 235B MoE (deprecated 2026-05-27)'
  }, { speed: 4, quality: 4, cost: 3 }),
  entry('cerebras', 'openai/gpt-oss-120b', 'active', ['TOOL_CALLING', 'BALANCED', 'HIGH_PERFORMANCE'], {
    maxContextLength: 128000,
    supportsStreaming: true,
    supportsTools: true,
    supportsBatching: false,
    supportsPromptCache: true,
    inputTokenCost: 0.00015,
    outputTokenCost: 0.0006,
    description: 'Cerebras GPT-OSS 120B — OpenAI open-weight 117B/5.1B-active MoE; tool calling, predicted outputs'
  }, { speed: 5, quality: 6, cost: 4 }),

  entry('groq', 'llama-3.3-70b-versatile', 'active', ['HIGH_PERFORMANCE', 'TOOL_CALLING', 'BALANCED'], {
    maxContextLength: 128000,
    supportsStreaming: true,
    supportsTools: true,
    supportsBatching: false,
    inputTokenCost: 0.00059,
    outputTokenCost: 0.00079,
    description: 'Groq Llama 3.3 70B Versatile'
  }, { speed: 5, quality: 4, cost: 4 }),
  entry('groq', 'llama-3.1-8b-instant', 'active', ['COST_EFFECTIVE', 'BALANCED'], {
    maxContextLength: 128000,
    supportsStreaming: true,
    supportsTools: false,
    supportsBatching: false,
    inputTokenCost: 0.00005,
    outputTokenCost: 0.00008,
    description: 'Groq Llama 3.1 8B Instant'
  }, { speed: 5, quality: 2, cost: 5 }),
  entry('groq', 'openai/gpt-oss-120b', 'active', ['TOOL_CALLING', 'BALANCED', 'HIGH_PERFORMANCE'], {
    maxContextLength: 128000,
    supportsStreaming: true,
    supportsTools: true,
    supportsBatching: false,
    inputTokenCost: 0.00015,
    outputTokenCost: 0.0006,
    // Groq-hosted gpt-oss runs built-in browser_search + code_interpreter
    // server-side (issue #69). The same model string on Cerebras does NOT —
    // this capability is what disambiguates the cross-provider catalog collision.
    supportsBuiltInTools: ['web_search', 'code_interpreter'],
    description: 'Groq GPT-OSS 120B'
  }, { speed: 5, quality: 4, cost: 4 }),
  // Groq Compound systems (issue #69): server-side agentic systems that route
  // between backing models and natively run all five built-in tools. Same
  // `/chat/completions` endpoint — no new HTTP path. Token costs are an estimate
  // (roll-up of Llama 4 Scout 17B / GPT-OSS 120B); built-in surcharges
  // (web_search $5/1k req, code_interpreter $0.18/hr, browser_automation
  // $0.08/hr) are billed separately and are NOT token-tracked here.
  //
  // Tagged RESEARCH-only — deliberately NOT TOOL_CALLING/HIGH_PERFORMANCE/etc.
  // despite supporting function tools. Compound autonomously runs web_search as
  // part of its routing, so any generic traffic that landed here risks
  // unpredictable per-search surcharges. Keeping them out of the generic
  // recommendation pools means they are only auto-selected when a caller asks
  // for RESEARCH explicitly (or pins the model, the intended path).
  //
  // costScore 1 (most expensive) on both reflects that surcharge-inflated
  // effective cost — and structurally keeps them below the generic groq lineup
  // in every non-RESEARCH pool, including LONG_CONTEXT where no groq model
  // carries a tag bonus and the slightly larger window would otherwise edge them
  // ahead. Full Compound outranks Mini for RESEARCH via its higher qualityScore.
  entry('groq', 'groq/compound', 'active', ['RESEARCH'], {
    maxContextLength: 131072,
    supportsStreaming: true,
    supportsTools: true,
    supportsBatching: false,
    inputTokenCost: 0.00015,
    outputTokenCost: 0.0006,
    supportsBuiltInTools: ['web_search', 'visit_website', 'browser_automation', 'code_interpreter', 'wolfram_alpha'],
    supportsVision: false,
    description: 'Groq Compound — agentic system routing Llama 4 Scout (17B) / GPT-OSS 120B by query complexity; runs all five built-in tools server-side. Token cost estimated; built-in tool surcharges billed separately, not token-tracked.'
  }, { speed: 4, quality: 5, cost: 1 }),
  entry('groq', 'groq/compound-mini', 'active', ['RESEARCH'], {
    maxContextLength: 131072,
    supportsStreaming: true,
    supportsTools: true,
    supportsBatching: false,
    inputTokenCost: 0.0001,
    outputTokenCost: 0.0004,
    supportsBuiltInTools: ['web_search', 'visit_website', 'browser_automation', 'code_interpreter', 'wolfram_alpha'],
    supportsVision: false,
    description: 'Groq Compound Mini — lower-latency single-pass variant of Compound; same five built-in tools. Token cost estimated; built-in tool surcharges billed separately, not token-tracked.'
  }, { speed: 5, quality: 4, cost: 1 }),

  // NVIDIA NIM — costs are zero placeholders (dev-tier credit-based; production
  // pricing varies by model). Update inputTokenCost/outputTokenCost via CreditLedger.
  entry('nvidia', 'meta/llama-3.3-70b-instruct', 'active', ['HIGH_PERFORMANCE', 'TOOL_CALLING', 'BALANCED', 'LONG_CONTEXT'], {
    maxContextLength: 128000,
    supportsStreaming: true,
    supportsTools: true,
    supportsBatching: false,
    inputTokenCost: 0,
    outputTokenCost: 0,
    description: 'Meta Llama 3.3 70B Instruct on NVIDIA NIM'
  }, { speed: 3, quality: 4, cost: 3 }),
  entry('nvidia', 'meta/llama-4-maverick-17b-128e-instruct', 'active', ['HIGH_PERFORMANCE', 'TOOL_CALLING', 'LONG_CONTEXT'], {
    maxContextLength: 1048576,
    supportsStreaming: true,
    supportsTools: true,
    supportsBatching: false,
    inputTokenCost: 0,
    outputTokenCost: 0,
    description: 'Meta Llama 4 Maverick 17B 128E MoE Instruct on NVIDIA NIM'
  }, { speed: 4, quality: 5, cost: 3 }),
  entry('nvidia', 'nvidia/llama-3.1-nemotron-70b-instruct', 'active', ['HIGH_PERFORMANCE', 'TOOL_CALLING', 'BALANCED'], {
    maxContextLength: 128000,
    supportsStreaming: true,
    supportsTools: true,
    supportsBatching: false,
    inputTokenCost: 0,
    outputTokenCost: 0,
    description: 'NVIDIA Llama 3.1 Nemotron 70B Instruct — NVIDIA-optimized accuracy'
  }, { speed: 3, quality: 5, cost: 3 }),
  entry('nvidia', 'nvidia/llama-3.3-nemotron-super-49b-v1', 'active', ['BALANCED', 'TOOL_CALLING', 'HIGH_PERFORMANCE'], {
    maxContextLength: 128000,
    supportsStreaming: true,
    supportsTools: true,
    supportsBatching: false,
    inputTokenCost: 0,
    outputTokenCost: 0,
    description: 'NVIDIA Llama 3.3 Nemotron Super 49B v1 — efficiency-optimized'
  }, { speed: 4, quality: 4, cost: 3 }),
  entry('nvidia', 'deepseek-ai/deepseek-v4-flash', 'active', ['COST_EFFECTIVE', 'BALANCED'], {
    maxContextLength: 65536,
    supportsStreaming: true,
    supportsTools: false,
    supportsBatching: false,
    inputTokenCost: 0,
    outputTokenCost: 0,
    description: 'DeepSeek V4 Flash on NVIDIA NIM'
  }, { speed: 5, quality: 3, cost: 4 }),
  entry('nvidia', 'meta/llama-3.1-70b-instruct', 'active', ['HIGH_PERFORMANCE', 'TOOL_CALLING', 'BALANCED'], {
    maxContextLength: 128000,
    supportsStreaming: true,
    supportsTools: true,
    supportsBatching: false,
    inputTokenCost: 0,
    outputTokenCost: 0,
    description: 'Meta Llama 3.1 70B Instruct on NVIDIA NIM'
  }, { speed: 3, quality: 4, cost: 3 }),
  entry('nvidia', 'nvidia/llama-3.1-nemotron-ultra-253b-v1', 'active', ['HIGH_PERFORMANCE', 'LONG_CONTEXT'], {
    maxContextLength: 128000,
    supportsStreaming: true,
    supportsTools: true,
    supportsBatching: false,
    inputTokenCost: 0,
    outputTokenCost: 0,
    description: 'NVIDIA Llama 3.1 Nemotron Ultra 253B v1 — maximum quality'
  }, { speed: 1, quality: 5, cost: 3 }),
  entry('nvidia', 'mistralai/mistral-large-2-instruct', 'active', ['HIGH_PERFORMANCE', 'TOOL_CALLING', 'BALANCED'], {
    maxContextLength: 131072,
    supportsStreaming: true,
    supportsTools: true,
    supportsBatching: false,
    inputTokenCost: 0,
    outputTokenCost: 0,
    description: 'Mistral Large 2 Instruct on NVIDIA NIM'
  }, { speed: 3, quality: 4, cost: 3 }),
  entry('nvidia', 'deepseek-ai/deepseek-v4-pro', 'active', ['HIGH_PERFORMANCE', 'BALANCED'], {
    maxContextLength: 65536,
    supportsStreaming: true,
    supportsTools: false,
    supportsBatching: false,
    inputTokenCost: 0,
    outputTokenCost: 0,
    description: 'DeepSeek V4 Pro on NVIDIA NIM'
  }, { speed: 2, quality: 5, cost: 3 }),
] as const;

function isStructuredRequest(request: Partial<LLMRequest> | undefined): boolean {
  const type = request?.response_format?.type;
  return request?.routingRequirements?.structuredOutput === true || type === 'json_object' || type === 'json_schema';
}

function usesTools(request: Partial<LLMRequest> | undefined): boolean {
  if (!request) return false;
  return (request.builtInTools?.length ?? 0) > 0 || usesFunctionTools(request);
}

function usesFunctionTools(request: Partial<LLMRequest>): boolean {
  return request.routingRequirements?.toolCalling === true || (request.tools?.length ?? 0) > 0 || (request.messages ?? []).some(message =>
    (message.toolCalls?.length ?? 0) > 0 || (message.toolResults?.length ?? 0) > 0
  );
}

function usesVision(request: Partial<LLMRequest> | undefined): boolean {
  return request?.routingRequirements?.vision === true || (request?.images?.length ?? 0) > 0;
}

function stringLength(value: unknown): number {
  return typeof value === 'string' ? value.length : 0;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null;
}

/** Sum `measure` over `items` when it is an array of objects; anything else counts as zero. */
function sumOver(items: unknown, measure: (item: Record<string, unknown>) => number): number {
  if (!Array.isArray(items)) return 0;
  return items.reduce((sum: number, item) => sum + (isRecord(item) ? measure(item) : 0), 0);
}

/**
 * Characters of the text and thinking blocks in provider-native content. Tool-use
 * blocks carry the same input as the message's `toolCalls`, which are counted
 * instead (no serialisation needed). Redacted thinking is encrypted, so its length
 * says little about tokens; it is left out rather than risk overcounting.
 */
function providerTextLength(message: Record<string, unknown>): number {
  const providerContent = message.providerContent;
  return isRecord(providerContent)
    ? sumOver(providerContent.blocks, block => stringLength(block.text) + stringLength(block.thinking))
    : 0;
}

/**
 * Characters a message sends: its text (or, when larger, the text and thinking of its
 * provider-native content, which replaces the text for its own provider), tool-call
 * arguments and tool results. Malformed values count as zero.
 */
function messageLength(message: Record<string, unknown>): number {
  const toolCalls = sumOver(message.toolCalls, call =>
    isRecord(call.function) ? stringLength(call.function.arguments) : 0);
  const toolResults = sumOver(message.toolResults, result =>
    stringLength(result.output) + stringLength(result.error));
  return Math.max(stringLength(message.content), providerTextLength(message)) + toolCalls + toolResults;
}

/** Everything the messages send, for context-window checks. */
function totalMessageLength(request: Partial<LLMRequest> | undefined): number {
  return sumOver(request?.messages, messageLength);
}

/**
 * Input size for routing. Returns `LLMRequest.inputTokenCount` when it is a valid
 * count (the caller's own count, which can include tool definitions). Otherwise a
 * rough estimate: characters of the messages (text, tool-call arguments, tool
 * results and errors, provider-native content) and system prompt, divided by four;
 * tool definitions and images are not counted.
 */
export function estimateRequestInputTokens(request: Partial<LLMRequest> | undefined): number {
  // A caller-supplied count replaces the estimate. An unusable value is ignored
  // here, so catalog helpers don't throw; the factory rejects it on entry.
  if (isValidInputTokenCount(request?.inputTokenCount)) return request.inputTokenCount;
  return estimateInputFromContent(request);
}

function estimateInputFromContent(request: Partial<LLMRequest> | undefined): number {
  const charCount = totalMessageLength(request) + stringLength(request?.systemPrompt);
  return Math.max(1, Math.ceil(charCount / 4));
}

/**
 * Whether a model's context window can hold an estimated input (from
 * `estimateRequestInputTokens`). Callers pass the input alone, because providers differ
 * on whether `maxTokens` must also fit, except `contextWindowPinCheck:
 * 'input-and-output'`, which adds the output limit.
 */
export function fitsContextWindow(entry: ModelCatalogEntry, estimatedInputTokens: number): boolean {
  return estimatedInputTokens <= entry.capabilities.maxContextLength;
}

function providerRank(provider: ProviderName): number {
  const index = PROVIDER_FALLBACK_ORDER.indexOf(provider);
  return index >= 0 ? index : PROVIDER_FALLBACK_ORDER.length;
}

function scoreUseCase(entry: ModelCatalogEntry, useCase: ModelRecommendationUseCase): number {
  const weights = {
    COST_EFFECTIVE: { cost: 6, speed: 3, quality: 1 },
    HIGH_PERFORMANCE: { cost: 1, speed: 2, quality: 7 },
    BALANCED: { cost: 4, speed: 3, quality: 4 },
    TOOL_CALLING: { cost: 2, speed: 3, quality: 5 },
    LONG_CONTEXT: { cost: 2, speed: 2, quality: 4 },
    VISION: { cost: 2, speed: 2, quality: 4 },
    // Research favours model quality strongly over cost/speed — the workload is
    // authoritative-source gathering, where a better backing model and richer
    // built-in-tool routing matter more than latency. Quality-dominant so full
    // Compound ranks above Compound Mini for the same RESEARCH request.
    RESEARCH: { cost: 1, speed: 2, quality: 6 },
  } as const;

  const weight = weights[useCase];
  let score =
    entry.costScore * weight.cost +
    entry.speedScore * weight.speed +
    entry.qualityScore * weight.quality;

  if (entry.useCases.includes(useCase)) {
    score += 10;
  }

  if (useCase === 'LONG_CONTEXT') {
    score += entry.capabilities.maxContextLength / 20_000;
  }

  return score;
}

function scoreHealth(entry: ModelCatalogEntry, context: ModelSelectionContext): number {
  const providerHealth = context.providerHealth?.[entry.provider];
  if (!providerHealth) return 0;

  let score = providerHealth.healthy === false ? -15 : 5;
  const breakerState = providerHealth.circuitBreaker?.state;

  if (breakerState === 'OPEN') return Number.NEGATIVE_INFINITY;
  if (breakerState === 'DEGRADED') score -= 35;
  if (breakerState === 'RECOVERING') score -= 15;

  const primaryTrafficPct = providerHealth.circuitBreaker?.primaryTrafficPct;
  if (primaryTrafficPct !== undefined && primaryTrafficPct < 1) {
    score -= (1 - primaryTrafficPct) * 20;
  }

  return score;
}

function scoreLedger(entry: ModelCatalogEntry, context: ModelSelectionContext): number {
  if (!context.ledger) return 0;

  let score = 0;
  const providerUtilization = context.ledger.utilizationPct(entry.provider);
  score -= providerUtilization * 35;

  const estimate = context.ledger.getDepletionEstimate(entry.provider);
  if (estimate?.daysRemaining !== null && estimate?.daysRemaining !== undefined) {
    if (estimate.daysRemaining <= 1) score -= 50;
    else if (estimate.daysRemaining <= 3) score -= 30;
    else if (estimate.daysRemaining <= 7) score -= 15;
  }

  return score;
}

/** Explicit canonical capabilities and named built-ins must survive fallback. */
export function satisfiesRoutingRequirements(
  entry: ModelCatalogEntry | undefined, request: Partial<LLMRequest>,
): boolean {
  const capabilities = entry?.capabilities;
  const required = explicitRequirements(request);
  if (required.vision && !capabilities?.supportsVision) return false;
  // A structured output requirement without a format uses tool support as a proxy.
  // Explicit formats have provider-specific native and emulated paths.
  if ((required.toolCalling || required.structuredOutput) && !capabilities?.supportsTools) return false;
  return (request.builtInTools ?? []).every(tool => capabilities?.supportsBuiltInTools?.includes(tool.type));
}

/** Names an explicit requirement that a catalog model can't meet. Unknown models pass. */
export function unmetPinRequirement(entry: ModelCatalogEntry | undefined, request: Partial<LLMRequest>): string | undefined {
  if (!entry) return undefined;
  const required = explicitRequirements(request);
  if (required.vision && !entry.capabilities.supportsVision) return 'vision';
  if (entry.capabilities.supportsTools) return undefined;
  return required.toolCalling ? 'toolCalling' : required.structuredOutput ? 'structuredOutput' : undefined;
}

function isCompatible(entry: ModelCatalogEntry, context: ModelSelectionContext, useCase?: ModelRecommendationUseCase): boolean {
  const request = context.request;

  if (entry.lifecycle === 'retired') return false;
  if (entry.explicitOnly) return false;

  // Thinking/reasoning models output chain-of-thought traces rather than direct
  // responses. Exclude them from every pool except RESEARCH, where the caller
  // explicitly handles raw reasoning output.
  if (entry.capabilities.thinkingModel && useCase !== 'RESEARCH') return false;

  if (!request) return true;

  if (!satisfiesRoutingRequirements(entry, request)) return false;
  // Filtering by a Compound-only tool must not silently opt the caller into
  // Compound surcharges. Explicit pins are handled before catalog ranking.
  if (request.builtInTools?.length && useCase !== 'RESEARCH' && entry.provider === 'groq'
    && entry.model.startsWith('groq/compound')) return false;
  if (usesVision(request) && !entry.capabilities.supportsVision) return false;
  if (usesTools(request) && !entry.capabilities.supportsTools) return false;

  if (isStructuredRequest(request) && !entry.capabilities.supportsTools && entry.provider === 'cloudflare') {
    return false;
  }

  // The Cloudflare adapter rejects json_schema on models without native support
  // unless the caller allows prompt emulation, so don't plan those models.
  if (
    entry.provider === 'cloudflare' &&
    request.response_format?.type === 'json_schema' &&
    !entry.capabilities.supportsStructuredOutput &&
    request.allowStructuredOutputEmulation !== true
  ) {
    return false;
  }

  return true;
}

export function inferUseCaseFromRequest(request: Partial<LLMRequest>): ModelRecommendationUseCase {
  if (usesVision(request)) return 'VISION';
  if (usesTools(request) || isStructuredRequest(request)) return 'TOOL_CALLING';

  // Preserve the roughly 20k-character threshold, expressed in input tokens.
  // A supplied count controls fit and cost, independently of workload (see #136).
  return estimateInputFromContent(request) >= 5_000 ? 'LONG_CONTEXT' : 'BALANCED';
}

export function rankModels(
  useCase: ModelRecommendationUseCase,
  availableProviders: string[],
  context: ModelSelectionContext = {},
): ModelCatalogEntry[] {
  const allowedProviders = new Set(availableProviders as ProviderName[]);
  const precedencePenalty = useCase === 'COST_EFFECTIVE' ? 2 : 0.01;

  return MODEL_CATALOG
    .filter(entry => allowedProviders.has(entry.provider))
    .filter(entry => isCompatible(entry, context, useCase))
    .map(entry => ({
      entry,
      score:
        scoreUseCase(entry, useCase) +
        scoreHealth(entry, context) +
        scoreLedger(entry, context) -
        providerRank(entry.provider) * precedencePenalty,
    }))
    .filter(result => Number.isFinite(result.score))
    .sort((a, b) => b.score - a.score)
    .map(result => result.entry);
}

export function getRecommendedModel(
  useCase: ModelRecommendationUseCase,
  availableProviders: string[],
  context: ModelSelectionContext = {},
): string {
  let ranked = rankModels(useCase, availableProviders, context);
  if (ranked.length === 0 && (context.request?.builtInTools?.length || context.request?.routingRequirements)) {
    // Always name a model when one exists, as before these fields were ranked.
    const plain = copyWithFields(context.request, { builtInTools: undefined, routingRequirements: undefined });
    ranked = rankModels(useCase, availableProviders, { ...context, request: plain });
  }

  if (ranked.length === 0) {
    throw new Error('No available providers configured');
  }

  return ranked[0].model;
}

export function normalizeModelWorkload(
  workload: ModelRecommendationUseCase | ModelWorkloadClass
): ModelRecommendationUseCase {
  const upper = workload.toUpperCase() as ModelRecommendationUseCase;
  if (USE_CASES.has(upper)) {
    return upper;
  }

  const normalized = workload.toLowerCase() as ModelWorkloadClass;
  const useCase = Object.hasOwn(WORKLOAD_USE_CASES, normalized) ? WORKLOAD_USE_CASES[normalized] : undefined;
  if (!useCase) {
    throw new Error(`Unknown model workload class: ${workload}`);
  }

  return useCase;
}

function getPreferredModelForWorkload(
  workload: ModelRecommendationUseCase | ModelWorkloadClass,
  useCase: ModelRecommendationUseCase,
  availableProviders: string[],
  context: ModelSelectionContext,
): string | undefined {
  const preferences = context.modelPreferences;
  if (!preferences) return undefined;

  const workloadPrefs = preferences[workload];
  const useCasePrefs = preferences[useCase];
  for (const provider of availableProviders as ProviderName[]) {
    const preferred = workloadPrefs?.[provider] ?? useCasePrefs?.[provider];
    if (preferred) return preferred;
  }

  return undefined;
}

export function getRecommendedModelForWorkload(
  workload: ModelRecommendationUseCase | ModelWorkloadClass,
  availableProviders: string[],
  context: ModelSelectionContext = {},
): string {
  const useCase = normalizeModelWorkload(workload);
  const preferred = getPreferredModelForWorkload(workload, useCase, availableProviders, context);
  return preferred ?? getRecommendedModel(useCase, availableProviders, context);
}

export function getProviderDefaultModelForWorkload(
  provider: ProviderName,
  workload: ModelRecommendationUseCase | ModelWorkloadClass,
  context: Omit<ModelSelectionContext, 'request'> = {},
): string {
  return getRecommendedModelForWorkload(workload, [provider], context);
}

export function getProviderDefaultModel(
  provider: ProviderName,
  request: Partial<LLMRequest> = {},
  context: Omit<ModelSelectionContext, 'request'> = {},
): string {
  const ranked = rankModels(inferUseCaseFromRequest(request), [provider], { ...context, request });
  if (ranked.length > 0) return ranked[0].model;
  // No model here meets the built-in tools or explicit requirements. Name the plain
  // default, as before they were ranked, so the adapter can ignore or reject them.
  const plain = copyWithFields(request, { builtInTools: undefined, routingRequirements: undefined });
  return getRecommendedModel(inferUseCaseFromRequest(plain), [provider], { ...context, request: plain });
}

/**
 * Model strings this package previously published that are not valid vendor IDs,
 * mapped to the real ID (#112). Kept so 1.x callers using them still reach the vendor.
 */
export const MODEL_ID_CORRECTIONS: Readonly<Record<string, string>> = {
  'claude-opus-4-6-20250618': 'claude-opus-4-6',
  'claude-sonnet-4-6-20250618': 'claude-sonnet-4-6',
  'claude-opus-4-20250618': 'claude-opus-4-20250514',
};

/** The vendor wire ID for `model`, correcting known invalid IDs this package used to publish. */
export function resolveModelId(model: string): string {
  return MODEL_ID_CORRECTIONS[model] ?? model;
}

export function getCatalogEntry(model: string): ModelCatalogEntry | undefined {
  const id = resolveModelId(model);
  return MODEL_CATALOG.find(entry => entry.model === id);
}

export function getProviderForCatalogModel(model: string): ProviderName | null {
  const entry = getCatalogEntry(model);
  return entry?.provider ?? null;
}

/**
 * All providers that serve this exact model string, ordered by
 * `PROVIDER_FALLBACK_ORDER`. Some model strings are hosted by more than one
 * provider (e.g. `openai/gpt-oss-120b` runs on both Cerebras and Groq); the
 * singular `getProviderForCatalogModel` returns only the first catalog match,
 * which hides the collision. Routing uses this plural form to choose a
 * configured / capability-matching provider deterministically.
 */
export function getProvidersForCatalogModel(model: string): ProviderName[] {
  const id = resolveModelId(model);
  const providers = MODEL_CATALOG
    .filter(entry => entry.model === id)
    .map(entry => entry.provider);
  const unique = [...new Set(providers)];
  return unique.sort(
    (a, b) => PROVIDER_FALLBACK_ORDER.indexOf(a) - PROVIDER_FALLBACK_ORDER.indexOf(b),
  );
}

/**
 * Whether a specific (model, provider) pair advertises a given built-in tool,
 * or any built-in tool when `tool` is omitted. Used to steer a built-in-tools
 * request to the capable provider when a model string is hosted by several.
 */
export function modelSupportsBuiltInTools(
  model: string,
  provider: ProviderName,
  tool?: string,
): boolean {
  const id = resolveModelId(model);
  const entry = MODEL_CATALOG.find(e => e.model === id && e.provider === provider);
  const supported = entry?.capabilities.supportsBuiltInTools;
  if (!supported || supported.length === 0) return false;
  // `tool` is an open-ended string (request- or response-side identifier);
  // widen the typed array rather than narrowing the argument.
  return tool === undefined ? true : (supported as readonly string[]).includes(tool);
}

export interface UseCaseDecision {
  useCase: ModelRecommendationUseCase;
  useCaseSource: 'hint' | 'inferred' | 'cost_override';
  /** Caller-supplied label, including for rejected hints. Cleaned and cut to 128 characters. */
  routingHintSource?: string;
  routingHintRejected?: 'unknown_workload' | 'incompatible' | 'low_confidence' | 'invalid_confidence'
    /** A preferred or fallback provider's own default model was used instead of the ranking. */
    | 'provider_default';
}

const MAX_HINT_SOURCE_LENGTH = 128;

/**
 * Resolve once for ranking and inspection. A typed workload supersedes legacy
 * metadata. `metadata.useCase` keeps its original contract: only use-case names
 * count, they are always honored, and the confidence floor doesn't apply.
 */
export function resolveRequestUseCase(
  request: Partial<LLMRequest>,
  policy: { costOptimization?: boolean; routingHintMinConfidence?: number } = {},
): UseCaseDecision {
  const inferred = inferUseCaseFromRequest(request);
  const fallback: UseCaseDecision = policy.costOptimization && inferred === 'BALANCED'
    ? { useCase: 'COST_EFFECTIVE', useCaseSource: 'cost_override' }
    : { useCase: inferred, useCaseSource: 'inferred' };
  const hint = request.routing;
  const label = typeof hint?.source === 'string' ? {
    routingHintSource: hint.source.slice(0, MAX_HINT_SOURCE_LENGTH).replace(/[\u0000-\u001f\u007f-\u009f\u2028\u2029]/g, ' '),
  } : {};
  const rejected = (routingHintRejected: NonNullable<UseCaseDecision['routingHintRejected']>) =>
    ({ ...fallback, ...label, routingHintRejected });
  const workload = hint?.workload;
  if (workload === undefined) {
    const legacy = request.metadata?.useCase;
    if (legacy === undefined) return fallback;
    const useCase = typeof legacy === 'string' ? legacy.toUpperCase() as ModelRecommendationUseCase : undefined;
    return useCase && USE_CASES.has(useCase)
      ? { useCase, useCaseSource: 'hint', ...label } : rejected('unknown_workload');
  }
  if (typeof workload !== 'string') return rejected('unknown_workload');
  let useCase: ModelRecommendationUseCase;
  try {
    useCase = normalizeModelWorkload(workload as ModelWorkloadClass | ModelRecommendationUseCase);
  } catch {
    return rejected('unknown_workload');
  }
  const confidence = hint?.confidence;
  if (confidence !== undefined && (!Number.isFinite(confidence) || confidence < 0 || confidence > 1)) {
    return rejected('invalid_confidence');
  }
  if ((confidence ?? 0) < (policy.routingHintMinConfidence ?? 0)) return rejected('low_confidence');
  // Compound is a RESEARCH route with provider-hosted tools. Preserve that
  // explicit opt-in, while ordinary functions and JSON still require TOOL_CALLING.
  const builtInResearch = useCase === 'RESEARCH' && inferred === 'TOOL_CALLING'
    && (request.builtInTools?.length ?? 0) > 0 && !usesFunctionTools(request) && !isStructuredRequest(request);
  if (!builtInResearch && (inferred === 'VISION' || inferred === 'TOOL_CALLING') && useCase !== inferred) {
    return rejected('incompatible');
  }
  return { useCase, useCaseSource: 'hint', ...label };
}

/** Pre-flight routing snapshot, including the classification used for ranking. */
export interface RoutingInfo extends Omit<UseCaseDecision, 'useCaseSource'> {
  /** How `useCase` was chosen. Always set by this package; optional so hand-built values stay valid. */
  useCaseSource?: UseCaseDecision['useCaseSource'];
  /** Provider that would serve the request */
  provider: ProviderName;
  /** Model string that would be selected */
  model: string;
  /** Full catalog entry for the selected model, or undefined if not in catalog */
  catalogEntry: ModelCatalogEntry | undefined;
  /**
   * Heuristic input token estimate (~4 chars/token for English text), or
   * `LLMRequest.inputTokenCount` when the caller set a valid one.
   */
  estimatedInputTokens: number;
  /** True if the request has tools attached or tool history in messages */
  requiresTools: boolean;
  /** True if the request has image inputs */
  requiresVision: boolean;
  /** True if request.stream is set */
  requestsStreaming: boolean;
  /** Catalog lifecycle of the target model */
  modelLifecycle: ModelLifecycle | 'unknown';
  /**
   * Human-readable deprecation warning if the target model is not on active
   * lifecycle, or if its catalog description contains a deprecation date.
   * Undefined when the model is active with no known end-of-life date.
   */
  deprecationWarning: string | undefined;
}

function deprecationNotice(entry: ModelCatalogEntry): string | undefined {
  if (entry.lifecycle === 'active') {
    // Some active-lifecycle entries carry a near-term deprecation date in their
    // description (e.g. "deprecated 2026-05-27"). Surface it as a warning.
    const dateMatch = entry.capabilities.description.match(/deprecated\s+([\d]{4}-[\d]{2}-[\d]{2})/i);
    return dateMatch ? `${entry.model} deprecates ${dateMatch[1]} — plan migration` : undefined;
  }
  const dateMatch = entry.capabilities.description.match(/deprecated\s+([\d]{4}-[\d]{2}-[\d]{2})/i);
  if (dateMatch) return `${entry.model} deprecates ${dateMatch[1]} — plan migration`;
  if (entry.lifecycle === 'retired') return `${entry.model} is retired — update your model configuration`;
  return `${entry.model} is in compatibility mode — prefer an active model for new deployments`;
}

/**
 * Return a routing snapshot for a request without dispatching it.
 *
 * @param request - The request to analyse (may be partial; model optional).
 * @param availableProviders - Providers to consider. Defaults to the full
 *   fallback order. Pass the list of actually-configured providers for an
 *   accurate recommendation.
 * @param context - Optional health and ledger context for ranking.
 */
export function getRoutingInfo(
  request: Partial<LLMRequest>,
  availableProviders: ProviderName[] = [...PROVIDER_FALLBACK_ORDER],
  context: ModelSelectionContext = {}
): RoutingInfo {
  return resolveRoutingInfo(request, availableProviders, context, false);
}

/**
 * Strict variant for the client preflight: throws NoRouteError instead of
 * describing a provider outside `availableProviders`. Internal; the public
 * catalog helper above keeps its non-throwing contract.
 */
export function getExecutableRoutingInfo(
  request: Partial<LLMRequest>,
  availableProviders: ProviderName[],
  context: ModelSelectionContext = {},
  decision: UseCaseDecision = resolveRequestUseCase(request),
): RoutingInfo {
  return resolveRoutingInfo(request, availableProviders, context, true, decision);
}

function resolveRoutingInfo(
  request: Partial<LLMRequest>,
  availableProviders: ProviderName[],
  context: ModelSelectionContext,
  strict: boolean,
  decision: UseCaseDecision = resolveRequestUseCase(request),
): RoutingInfo {
  if (strict && availableProviders.length === 0) throw new NoRouteError();
  const requiresTools = usesTools(request);
  const requiresVision = usesVision(request);
  const requestsStreaming = request.stream === true;
  const { useCase } = decision;

  const estimatedInputTokens = estimateRequestInputTokens(request);

  // When a specific model is pinned, report on that model rather than recommending.
  if (request.model) {
    // Report the vendor wire ID, so previously published invalid IDs resolve like the real ones.
    const model = resolveModelId(request.model);
    const hosts = getProvidersForCatalogModel(model);
    const provider = hosts.find(host => availableProviders.includes(host)
      && (request.builtInTools ?? []).every(tool => modelSupportsBuiltInTools(model, host, tool.type)))
      ?? (hosts.length === 0 ? availableProviders[0] : undefined);
    if (!provider && strict) throw new NoRouteError(`No configured provider serves model '${model}' with its requested built-in tools`);
    // Compatibility: describe the catalog host when no configured host matches.
    const entry = provider
      ? MODEL_CATALOG.find(candidate => candidate.model === model && candidate.provider === provider)
      : getCatalogEntry(model);
    const reported = (provider ?? entry?.provider ?? getProviderForCatalogModel(model)
      ?? availableProviders[0] ?? 'anthropic') as ProviderName;
    return {
      ...decision,
      provider: reported,
      model,
      catalogEntry: entry,
      estimatedInputTokens,
      requiresTools,
      requiresVision,
      requestsStreaming,
      modelLifecycle: entry?.lifecycle ?? 'unknown',
      deprecationWarning: entry ? deprecationNotice(entry) : undefined,
    };
  }

  const ranked = rankModels(useCase, availableProviders, { ...context, request });
  const best = ranked[0];

  if (!best) {
    return {
      ...decision,
      provider: availableProviders[0] ?? ('anthropic' as ProviderName),
      model: '',
      catalogEntry: undefined,
      estimatedInputTokens,
      requiresTools,
      requiresVision,
      requestsStreaming,
      modelLifecycle: 'unknown',
      deprecationWarning: undefined,
    };
  }

  return {
    ...decision,
    provider: best.provider,
    model: best.model,
    catalogEntry: best,
    estimatedInputTokens,
    requiresTools,
    requiresVision,
    requestsStreaming,
    modelLifecycle: best.lifecycle,
    deprecationWarning: deprecationNotice(best),
  };
}

function activeModelsFor(useCase: ModelRecommendationUseCase): string[] {
  return rankModels(useCase, PROVIDER_FALLBACK_ORDER)
    .filter(entry => entry.lifecycle === 'active')
    .map(entry => entry.model);
}

export const MODEL_RECOMMENDATIONS = {
  COST_EFFECTIVE: activeModelsFor('COST_EFFECTIVE'),
  HIGH_PERFORMANCE: activeModelsFor('HIGH_PERFORMANCE'),
  BALANCED: activeModelsFor('BALANCED'),
  TOOL_CALLING: activeModelsFor('TOOL_CALLING'),
  LONG_CONTEXT: activeModelsFor('LONG_CONTEXT'),
  VISION: activeModelsFor('VISION'),
  RESEARCH: activeModelsFor('RESEARCH'),
} as const;
