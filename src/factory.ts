/**
 * LLM Provider Factory
 * Creates and manages LLM provider instances with intelligent fallback logic
 */

import type {
  LLMProvider,
  LLMConfig,
  LLMRequest,
  LLMResponse,
  AnalyzeImageInput,
  ClassifyOptions,
  ClassifyResult,
  ProviderConfig,
  OpenAIConfig,
  AnthropicConfig,
  CloudflareConfig,
  CerebrasConfig,
  GroqConfig,
  NvidiaConfig,
  FallbackRule,
  ProviderMetrics,
  CircuitBreakerState,
  ProviderBalance,
  QuotaHook,
  QuotaCheckInput,
  QuotaRecordInput,
  ToolExecutor,
  ToolLoopOptions,
  ToolLoopState,
  ResponseCacheAdapter,
  CacheObservability,
  ProviderAttemptResult
} from './types.js';
import type { ContextWindowSwitch, FallbackHop, FallbackReport, ManagedTextStream, StreamCompletion, TokenUsage } from './types.js';
import { lengthCauseFor } from './utils/reasoning.js';
import type { CostProvenance, TokenProvenance } from './types.js';

import type { Logger } from './utils/logger.js';
import { noopLogger } from './utils/logger.js';
import type {
  ObservabilityHooks,
  ImageAnalysisAttemptEvent,
  ImageAnalysisMetadata,
  SanitizedTelemetryError,
} from './utils/hooks.js';
import { guardHooks, noopHooks, warnOnceHookErrors } from './utils/hooks.js';
import { OpenAIProvider } from './providers/openai.js';
import { AnthropicProvider } from './providers/anthropic.js';
import { CloudflareProvider } from './providers/cloudflare.js';
import { CerebrasProvider } from './providers/cerebras.js';
import { GroqProvider } from './providers/groq.js';
import { NvidiaProvider } from './providers/nvidia.js';
import { CostTracker } from './utils/cost-tracker.js';
import type { ProviderCostBreakdownEntry } from './utils/cost-tracker.js';
import { getStreamFinishReason, getStreamUsage, type StreamFinishReason } from './utils/stream-usage.js';
import { deriveResponseCacheKey, isCachedResponse, snapshotCacheableRequest } from './utils/response-cache.js';
import { copyWithFields, materializeAccessors, snapshotCache, snapshotRequest } from './utils/request-scope.js';
import { hasAbandonedCall, onAbandonedCall, requestSignal, throwIfAborted, waitUnlessAborted } from './utils/abort.js';
import { assertMaxConcurrentCalls } from './utils/concurrency.js';
import type { CreditLedger } from './utils/credit-ledger.js';
import { ResilienceContext, defaultResilienceContext } from './utils/resilience-context.js';
import {
  MODEL_CATALOG,
  PROVIDER_FALLBACK_ORDER,
  estimateRequestInputTokens,
  fitsContextWindow,
  getCatalogEntry,
  getProviderDefaultModel,
  getProviderForCatalogModel,
  getProvidersForCatalogModel,
  modelSupportsBuiltInTools,
  inferUseCaseFromRequest,
  resolveRequestUseCase,
  satisfiesRoutingRequirements,
  unmetPinRequirement,
  type UseCaseDecision,
  rankModels,
  getExecutableRoutingInfo as describeRouting,
  resolveModelId,
  type RoutingInfo,
  type ModelCatalogEntry,
  type ProviderName,
  type ModelRecommendationUseCase,
} from './model-catalog.js';
import { copyRouting, copyRoutingRequirements, explicitRequirements, hasExplicitRequirements } from './utils/routing-input.js';
import { assertContextWindowPinCheck, largerOwnModel, requestedOutputTokens, resolveOutputTokens } from './utils/context-window.js';
import { assertCloudflareDefaultMaxTokens } from './providers/cloudflare-output-limits.js';
import {
  addToInputTokenCount,
  assertInputTokenCount,
  inputTokenCountSource,
  isValidInputTokenCount,
  carryInputTokenCountMark,
  markInputTokenCountPartlyEstimated,
} from './utils/input-token-count.js';
import {
  RequestAbortedError,
  TimeoutError,
  LLMProviderError,
  ConfigurationError,
  NoRouteError,
  ContextWindowExceededError,
  ReasoningEffortUnsupportedError,
  CircuitBreakerOpenError,
  AuthenticationError,
  RateLimitError,
  QuotaExceededError,
  QuotaDeniedError,
  SchemaDriftError,
  ToolLoopAbortedError,
  ToolLoopLimitError,
} from './errors.js';

export interface ProviderFactoryConfig {
  openai?: OpenAIConfig;
  anthropic?: AnthropicConfig;
  cloudflare?: CloudflareConfig;
  cerebras?: CerebrasConfig;
  groq?: GroqConfig;
  nvidia?: NvidiaConfig;
  preferredProvider?: 'openai' | 'anthropic' | 'cloudflare' | 'cerebras' | 'groq' | 'nvidia' | 'auto';
  defaultProvider?: 'openai' | 'anthropic' | 'cloudflare' | 'cerebras' | 'groq' | 'nvidia' | 'auto';
  /**
   * Opt in to skipping providers whose planned model's context window can't hold the
   * request's estimated input, when an available provider's model can (default false).
   * Skips are recorded as `CONTEXT_WINDOW` in `fallback.failedAttempts`. This avoids
   * calls that would fail on overflow; a skipped provider can't then absorb a transient
   * failure of the provider that fits. A caller's own `fallbackRules` entry can bring a
   * skipped provider back, except one `contextWindowPinCheck` skipped, which comes back
   * only with a different `fallbackModel`.
   */
  contextWindowRouting?: boolean;
  /**
   * Opt in to switching a provider whose planned model's context window can't hold the
   * request's estimated input to the highest-ranked model of its own that can hold
   * the input plus `maxTokens`, when it has one (default false). The new model must
   * be active, pass the same compatibility checks, and suit the use case the planned
   * model was chosen for or be tagged `LONG_CONTEXT`. A pinned model is never
   * switched. It works with or without `contextWindowRouting`; with both, the switch
   * comes first, so a provider that switched is no longer skipped, except that no
   * switch is made when a provider that can be relied on right now has a fitting
   * planned model with at least twice the switch target's window. A switch is
   * reported as `contextWindowSwitch` on the response or stream completion. A
   * switched model may cost more per token.
   */
  contextWindowModelSwitch?: boolean;
  /**
   * Opt in to checking a pinned model (`request.model`) against its catalog context
   * window before any call (default false). When the request's input (the caller's
   * `inputTokenCount`, else the estimate) doesn't fit, the request throws
   * `ContextWindowExceededError` if `allowFallback` is false or no other provider with a
   * planned model that holds the input can be called. Otherwise the pinned provider,
   * and every other provider whose planned model is too small, is skipped as
   * `CONTEXT_WINDOW`, and the request falls back to one that fits; if that one fails,
   * its error is thrown rather than falling through to a smaller model. One of your
   * `fallbackRules` can bring a too-small provider back, but the pinned provider only
   * with a different `fallbackModel`. Models outside
   * the catalog aren't checked. Independent of `contextWindowRouting`, which never
   * skips a pinned model.
   *
   * `true` counts the input only. `'input-and-output'` also counts the output limit in
   * effect, for the pinned model and, when that is too small, for every provider the
   * request may go to instead (not when the pinned model fits but its call fails): the
   * request's `maxTokens`, else `CloudflareConfig.defaultMaxTokens` (Workers AI), else
   * the model's documented default. With `contextWindowModelSwitch`, a fallback
   * provider then switches to a larger model when its planned one can't hold both. Any
   * other string throws `ConfigurationError`. Use it where the window is shared by input and
   * output, as Workers AI documents.
   */
  contextWindowPinCheck?: boolean | 'input-and-output';
  fallbackRules?: FallbackRule[];
  costOptimization?: boolean;
  /** Minimum routing hint confidence in [0, 1]. Unscored hints count as zero. */
  routingHintMinConfidence?: number;
  enableCircuitBreaker?: boolean;
  enableRetries?: boolean;
  /** Opt into independent health, exhaustion, cost analytics and reset effects. */
  stateScope?: 'global' | 'client';
  resilienceContext?: ResilienceContext;
  ledger?: CreditLedger;
  quotaHook?: QuotaHook;
  quotaFailPolicy?: 'closed' | 'open';
  defaultVisionModel?: string;
  logger?: Logger;
  hooks?: ObservabilityHooks;
  responseCache?: ResponseCacheAdapter;
  responseCacheDefaultTtl?: number;
  /** Separate applications, credentials, and routing-policy revisions in shared stores. */
  responseCacheNamespace?: string;
}

export interface CostAnalytics {
  breakdown?: Record<string, ProviderCostBreakdownEntry>;
  total?: number;
  recommendations?: string[];
  message?: string;
}

export interface ProviderHealthEntry {
  healthy: boolean;
  metrics?: ProviderMetrics;
  circuitBreaker?: CircuitBreakerState | null;
  models?: string[];
  capabilities?: {
    streaming: boolean;
    tools: boolean;
    batching: boolean;
  };
  error?: string;
}

interface FallbackDecision {
  shouldFallback: boolean;
  fallbackProvider?: string;
  fallbackModel?: string;
}

function assertRoutingHintMinConfidence(value: number | undefined): void {
  if (value !== undefined && (!Number.isFinite(value) || value < 0 || value > 1)) {
    throw new ConfigurationError('factory', 'routingHintMinConfidence must be between 0 and 1');
  }
}

/** Checked before any provider is built: a bad value would otherwise only drop that provider. */
function assertProviderConcurrency(config: Partial<ProviderFactoryConfig>): void {
  for (const name of ['openai', 'anthropic', 'cloudflare', 'cerebras', 'groq', 'nvidia'] as const) {
    assertMaxConcurrentCalls(config[name]?.maxConcurrentCalls, name);
  }
}

interface ProviderSelectionPlan {
  chain: string[];
  providerModels: Map<string, string>;
  decision: UseCaseDecision;
  /** The provider serving `request.model`, when one is configured. */
  pinnedProvider: string | undefined;
  /** Providers planned with their own structural default model instead of the ranking. */
  inferredPlans: Set<string>;
  /** Providers to skip with CONTEXT_WINDOW: their planned model can't hold the input. */
  contextSkips: Set<string>;
  /** The pinned provider, when contextWindowPinCheck skipped it (also in contextSkips). */
  pinContextSkip?: string;
  /** Details for ContextWindowExceededError if the pin skip leaves nothing to call. */
  pinOverflow?: PinOverflow;
  /** Providers whose planned model contextWindowModelSwitch replaced. */
  modelSwitches: Map<string, ContextWindowSwitch>;
}

interface ImageAnalysisTotals {
  attempts: number;
  totalLatencyMs: number;
  inputTokens: number;
  outputTokens: number;
  totalTokens: number;
  providerReportedCostUsd: number;
  catalogEstimatedCostUsd: number;
  unknownCostAttempts: number;
  finalProvider?: string;
  finalModel?: string;
}

interface ImageAnalysisContext {
  requestId?: string;
  metadata?: ImageAnalysisMetadata;
  imageCount: number;
  decodedImageBytes: number;
  startedAt: number;
  totals: ImageAnalysisTotals;
}

const SENSITIVE_METADATA_KEY = /(?:prompt|image|base64|bytes|secret|credential|password|authorization|api[_-]?key|access[_-]?token|refresh[_-]?token)/i;

function sanitizeImageMetadata(metadata?: Record<string, unknown>): ImageAnalysisMetadata | undefined {
  if (!metadata) return undefined;
  const sanitized: ImageAnalysisMetadata = {};
  for (const [key, value] of Object.entries(metadata)) {
    if (SENSITIVE_METADATA_KEY.test(key)) continue;
    if (value === null || typeof value === 'number' || typeof value === 'boolean') {
      sanitized[key] = value;
    } else if (typeof value === 'string') {
      sanitized[key] = value.slice(0, 256);
    }
  }
  return Object.keys(sanitized).length > 0 ? sanitized : undefined;
}

function decodedBase64Bytes(data?: string): number {
  if (!data) return 0;
  const encoded = (data.includes(',') ? data.slice(data.indexOf(',') + 1) : data).replace(/\s/g, '');
  if (!encoded || !/^[A-Za-z0-9+/]*={0,2}$/.test(encoded)) return 0;
  const padding = encoded.endsWith('==') ? 2 : encoded.endsWith('=') ? 1 : 0;
  return Math.max(0, Math.floor(encoded.length * 3 / 4) - padding);
}

function sanitizedError(error: Error): SanitizedTelemetryError {
  const rawCode = (error as Error & { code?: unknown }).code;
  const code = typeof rawCode === 'string'
    ? rawCode.replace(/[^A-Z0-9_-]/gi, '_').slice(0, 64).toUpperCase()
    : 'UNKNOWN_ERROR';
  let category: SanitizedTelemetryError['category'] = 'unknown';
  if (error instanceof AuthenticationError) category = 'authentication';
  else if (error instanceof RateLimitError) category = 'rate_limit';
  else if (error instanceof QuotaExceededError) category = 'quota';
  else if (code === 'TIMEOUT') category = 'timeout';
  else if (error instanceof CircuitBreakerOpenError) category = 'circuit_breaker';
  else if (error instanceof SchemaDriftError) category = 'schema_drift';
  else if (code === 'INVALID_REQUEST' || code === 'MODEL_NOT_FOUND' || code === 'TOKEN_LIMIT') category = 'invalid_request';
  else if (error instanceof ConfigurationError) category = 'configuration';
  else if (error instanceof LLMProviderError) category = 'provider';
  return { code, category };
}

function inferredCostProvenance(cost: number, explicit?: CostProvenance): CostProvenance {
  if (explicit) return explicit;
  return Number.isFinite(cost) && cost > 0 ? 'catalog_estimate' : 'unknown';
}

function imageCostProvenance(
  provider: string,
  cost: number,
  explicit?: CostProvenance
): CostProvenance {
  const provenance = inferredCostProvenance(cost, explicit);
  // Workers AI does not expose a billable image-unit value. A text-token
  // catalog estimate is not a complete image-analysis charge.
  if (provider === 'cloudflare' && provenance !== 'provider_reported') return 'unknown';
  return provenance;
}

function recordImageAttempt(
  context: ImageAnalysisContext,
  hooks: ObservabilityHooks,
  event: Omit<ImageAnalysisAttemptEvent, 'operation' | 'requestId' | 'metadata' | 'attempt' | 'imageCount' | 'decodedImageBytes' | 'timestamp'>
): void {
  const attempt = ++context.totals.attempts;
  context.totals.totalLatencyMs += event.latencyMs;
  context.totals.inputTokens += event.inputTokens;
  context.totals.outputTokens += event.outputTokens;
  context.totals.totalTokens += event.totalTokens;
  if (event.costProvenance === 'provider_reported' && event.costUsd !== null) {
    context.totals.providerReportedCostUsd += event.costUsd;
  } else if (event.costProvenance === 'catalog_estimate' && event.costUsd !== null) {
    context.totals.catalogEstimatedCostUsd += event.costUsd;
  } else {
    context.totals.unknownCostAttempts++;
  }
  context.totals.finalProvider = event.provider;
  context.totals.finalModel = event.model;
  try {
    hooks.onImageAnalysisAttempt?.({
      operation: 'analyze_image',
      requestId: context.requestId,
      metadata: context.metadata,
      attempt,
      imageCount: context.imageCount,
      decodedImageBytes: context.decodedImageBytes,
      timestamp: Date.now(),
      ...event,
    });
  } catch {
    // Telemetry must never affect inference.
  }
}

function mergeCacheObservability(
  ...entries: Array<CacheObservability | undefined>
): CacheObservability | undefined {
  const merged: CacheObservability = {};

  for (const entry of entries) {
    if (!entry) continue;
    if (entry.providerPrefix) {
      merged.providerPrefix = { ...merged.providerPrefix, ...entry.providerPrefix };
    }
    if (entry.aiGateway) {
      merged.aiGateway = { ...merged.aiGateway, ...entry.aiGateway };
    }
    if (entry.factory) {
      merged.factory = { ...merged.factory, ...entry.factory };
    }
  }

  return Object.keys(merged).length > 0 ? merged : undefined;
}

function responseCacheMetadata(response: LLMResponse, cache: CacheObservability | undefined): LLMResponse {
  if (!cache) return response;
  return {
    ...response,
    cache,
    metadata: {
      ...response.metadata,
      cache
    }
  };
}

function cacheObservabilityForResponse(
  request: LLMRequest,
  response: LLMResponse
): CacheObservability | undefined {
  const usage = response.usage;
  const hasProviderCacheUsage =
    usage.cachedInputTokens !== undefined ||
    usage.cacheReadInputTokens !== undefined ||
    usage.cacheWriteInputTokens !== undefined ||
    usage.cacheCreationInputTokens !== undefined;
  const providerCacheRequested =
    request.cache?.strategy === 'provider-prefix' ||
    request.cache?.strategy === 'both';
  const aiGatewayRequested =
    request.cache?.strategy === 'response' ||
    request.cache?.strategy === 'both' ||
    request.gatewayMetadata?.cacheKey !== undefined ||
    request.gatewayMetadata?.cacheTtl !== undefined;

  const cache: CacheObservability = {};

  if (providerCacheRequested || hasProviderCacheUsage) {
    cache.providerPrefix = {
      requested: providerCacheRequested,
      strategy: request.cache?.strategy,
      sessionId: request.cache?.sessionId,
      cachedInputTokens: usage.cachedInputTokens,
      cacheReadInputTokens: usage.cacheReadInputTokens,
      cacheWriteInputTokens: usage.cacheWriteInputTokens,
      cacheCreationInputTokens: usage.cacheCreationInputTokens,
      hit: (usage.cachedInputTokens ?? 0) > 0 || (usage.cacheReadInputTokens ?? 0) > 0,
      write: (usage.cacheWriteInputTokens ?? usage.cacheCreationInputTokens ?? 0) > 0,
    };
  }

  if (aiGatewayRequested || response.cache?.aiGateway) {
    cache.aiGateway = {
      requested: aiGatewayRequested,
      cacheKey: request.gatewayMetadata?.cacheKey,
      cacheTtl: request.gatewayMetadata?.cacheTtl,
      ...response.cache?.aiGateway,
    };
  }

  return Object.keys(cache).length > 0 ? cache : undefined;
}

function warnCacheFailure(logger: Logger, message: string): void {
  try {
    logger.warn(`[LLMProviderFactory] ${message}`);
  } catch { /* Logging must not alter dispatch or reject a background write. */ }
}

// Snapshot the caller's scope before any await. Quota admission, cache identity,
// telemetry and every tool turn must see the same tenant and cache policy.
function copyRequest(request: LLMRequest, changes: Partial<LLMRequest> = {}): LLMRequest {
  const result = copyWithFields(request, {
    ...('tenantId' in changes ? {} : { tenantId: request.tenantId }),
    ...('cache' in changes ? {} : { cache: snapshotCache(request.cache) }),
    routing: copyRouting(request.routing),
    routingRequirements: copyRoutingRequirements(request.routingRequirements),
    ...('inputTokenCount' in request ? { inputTokenCount: request.inputTokenCount } : {}),
    ...changes,
  });
  carryInputTokenCountMark(request, result);
  return result;
}

/**
 * The request as ranked. A pin already settles which model gets the built-in tools,
 * so they don't limit which providers may stand in for it when it fails.
 */
function rankingRequest(request: LLMRequest): LLMRequest {
  return request.model && request.builtInTools?.length ? copyRequest(request, { builtInTools: undefined }) : request;
}

/** Removes the count from a copy, without exposing a getter on the caller's class. */
function dropInputTokenCount(request: LLMRequest): void {
  delete request.inputTokenCount;
  if ('inputTokenCount' in request) {
    Object.defineProperty(request, 'inputTokenCount', { value: undefined, enumerable: true, configurable: true, writable: true });
  }
}

/**
 * Quota checks, hooks, cache keys and planning all see the vendor wire ID, so a
 * previously published invalid ID is checked and recorded under the same model (#112).
 */
function withResolvedModel(request: LLMRequest): LLMRequest {
  const model = request.model;
  const resolved = copyRequest(request, model ? { model: resolveModelId(model) } : {});
  // Check the same value used by routing, before the cache or any provider.
  assertInputTokenCount(resolved.inputTokenCount);
  return resolved;
}

/**
 * `reasoning.strict` with an effort is enforced only by the Cloudflare provider;
 * any other provider would drop or reinterpret the level, so it can't be a fallback.
 */
function isStrictReasoning(request: LLMRequest): boolean {
  return request.reasoning?.strict === true && request.reasoning.effort !== undefined;
}

const STRICT_REASONING_PROVIDERS: ReadonlySet<string> = new Set(['cloudflare']);

/** ContextWindowExceededError details for a pinned model contextWindowPinCheck skipped. */
type PinOverflow = Omit<ConstructorParameters<typeof ContextWindowExceededError>[0], 'reason'>;

/**
 * Error for a chain that ended without any provider being called, naming why each
 * planned provider was skipped. With `allowFallback: false` this is a NoRouteError,
 * as `getRoutingInfo` throws when every planned provider is skipped. When
 * contextWindowPinCheck skipped the pinned model and nothing else could be called
 * (the other providers were unavailable), it is ContextWindowExceededError.
 */
function noProviderAttemptedError(
  request: LLMRequest,
  failedAttempts: FallbackHop[],
  label: string,
  plan?: Pick<ProviderSelectionPlan, 'pinOverflow' | 'pinContextSkip' | 'contextSkips'>
): Error {
  if (plan?.pinOverflow && plan.pinContextSkip && plan.contextSkips.has(plan.pinContextSkip)) {
    return new ContextWindowExceededError({ ...plan.pinOverflow, reason: 'no-other-provider' });
  }
  const reasons = failedAttempts.map(hop => `${hop.provider}: ${hop.errorCode}`).join(', ');
  if (request.allowFallback === false) {
    return new NoRouteError(
      reasons
        ? `${request.model ? 'Pinned' : 'First planned'} provider was skipped (${reasons}), and allowFallback is false`
        : 'No configured provider can serve this request, and allowFallback is false'
    );
  }
  return new LLMProviderError(
    reasons ? `${label} (${reasons})` : label,
    'ALL_PROVIDERS_FAILED',
    'factory',
    false
  );
}

/**
 * Describe a substitution when the serving provider was not the first one planned.
 * `requestedModel` is captured at plan time, before fallback rules can rewrite the
 * provider's model.
 */
function fallbackReport(
  requestedProvider: string | undefined,
  requestedModel: string | undefined,
  failedAttempts: FallbackHop[]
): FallbackReport | undefined {
  if (!requestedProvider || failedAttempts.length === 0) return undefined;
  return {
    requestedProvider,
    ...(requestedModel ? { requestedModel } : {}),
    failedAttempts: failedAttempts.map(hop => ({ ...hop })),
  };
}

/**
 * The contextWindowModelSwitch switch for the serving provider, when the model sent is
 * still the switched one (a caller's fallback rule may have set another).
 */
function switchFor(
  switches: Map<string, ContextWindowSwitch>,
  providerName: string,
  model: string | undefined
): ContextWindowSwitch | undefined {
  const switched = switches.get(providerName);
  return switched && switched.to === model ? { ...switched } : undefined;
}

export class LLMProviderFactory {
  private providers: Map<string, LLMProvider> = new Map();
  private config: ProviderFactoryConfig;
  private costTracker: CostTracker;
  /** Per tool-loop turn, the estimated cost of its abandoned calls. */
  private abandonedSpend = new WeakMap<LLMRequest, { cost: number }>();
  private fallbackRules: FallbackRule[];
  private logger: Logger;
  /** False while the built-in default fallback rules are in use. */
  private fallbackRulesAreUserSupplied = false;
  private hooks: ObservabilityHooks;
  private resilienceContext: ResilienceContext;

  constructor(config: ProviderFactoryConfig) {
    // Checked before any provider is built: an invalid value would otherwise only drop
    // Workers AI and send its traffic to the other providers.
    assertCloudflareDefaultMaxTokens(config.cloudflare?.defaultMaxTokens);
    assertRoutingHintMinConfidence(config.routingHintMinConfidence);
    assertContextWindowPinCheck(config.contextWindowPinCheck);
    assertProviderConcurrency(config);
    this.config = config;
    this.logger = config.logger ?? noopLogger;
    this.hooks = guardHooks(config.hooks ?? noopHooks,
      warnOnceHookErrors((message, error) => this.logger.warn(message, error), 'LLMProviderFactory'));
    this.resilienceContext = config.resilienceContext
      ?? (config.stateScope === 'client' ? new ResilienceContext(this.logger) : defaultResilienceContext);
    this.costTracker = config.ledger
      ? new CostTracker({}, config.ledger, this.logger)
      : this.resilienceContext.costTracker;
    this.fallbackRules = config.fallbackRules || this.getDefaultFallbackRules();
    this.fallbackRulesAreUserSupplied = Boolean(config.fallbackRules);

    this.initializeProviders();
  }

  /**
   * Initialize all configured providers
   */
  private initializeProviders(): void {
    const providerEntries: Array<[string, new (config: ProviderConfig) => LLMProvider]> = [
      ['openai', OpenAIProvider],
      ['anthropic', AnthropicProvider],
      ['cloudflare', CloudflareProvider],
      ['cerebras', CerebrasProvider],
      ['groq', GroqProvider],
      ['nvidia', NvidiaProvider],
    ];

    for (const [name, ProviderClass] of providerEntries) {
      const providerConfig = this.config[name as keyof ProviderFactoryConfig] as ProviderConfig | undefined;
      if (!providerConfig) continue;

      try {
        const retryConfig: Partial<ProviderConfig> =
          this.config.enableRetries === false && providerConfig.maxRetries === undefined
            ? { maxRetries: 0 }
            : {};
        const provider = new ProviderClass({
          ...providerConfig,
          ...retryConfig,
          logger: this.logger,
          hooks: this.hooks,
          resilienceContext: this.resilienceContext,
          // Per-provider setting wins; unset on both keeps the adapter breaker on.
          enableCircuitBreaker: providerConfig.enableCircuitBreaker ?? this.config.enableCircuitBreaker,
        });
        if (provider.validateConfig()) {
          this.providers.set(name, provider);
          this.logger.info(`[LLMProviderFactory] ${name} provider initialized`);
        }
      } catch (error) {
        this.logger.warn(`[LLMProviderFactory] Failed to initialize ${name} provider:`, (error as Error).message);
      }
    }

    if (this.providers.size === 0) {
      throw new ConfigurationError('factory', 'No valid providers configured');
    }
  }

  /**
   * Generate response with intelligent provider selection and fallback
   */
  async generateResponse(request: LLMRequest): Promise<LLMResponse> {
    return this.generateResponseInternal(request);
  }

  private async generateResponseInternal(
    request: LLMRequest,
    imageContext?: ImageAnalysisContext
  ): Promise<LLMResponse> {
    const abandonedSpend = this.abandonedSpend.get(request);
    request = withResolvedModel(request);
    const signal = requestSignal(request, 'factory');
    throwIfAborted(signal, 'factory');
    // Copy before the first await. Cacheability is judged on the original, where
    // getters and hidden fields are still visible. The signal isn't part of the identity.
    const snapshot = this.config.responseCache
      ? snapshotCacheableRequest('signal' in request ? copyRequest(request, { signal: undefined }) : request) : undefined;
    // Quota hooks get the caller's own metadata, never the copy made for hashing.
    request = snapshot
      ? copyRequest(snapshot, {
        ...('metadata' in snapshot ? { metadata: request.metadata } : {}),
        ...(signal ? { signal } : {}),
      })
      : snapshotRequest(request);
    // `metadata` stays live, so settle its routing hint before the first await.
    const decision = resolveRequestUseCase(rankingRequest(snapshot ?? request), this.config);
    const responseCacheKey = snapshot ? await deriveResponseCacheKey(
      snapshot, this.config.responseCacheNamespace ?? '', {
        providers: Object.entries({
          openai: this.config.openai, anthropic: this.config.anthropic,
          cloudflare: this.config.cloudflare, cerebras: this.config.cerebras,
          groq: this.config.groq, nvidia: this.config.nvidia,
        }).filter(([, config]) => config !== undefined).map(([name, config]) => {
          // Binding objects and callbacks are not JSON. Credentials and transport
          // options stay inside the hash so separate accounts/endpoints cannot collide.
          const { ai, logger, hooks, ...options } = config as Record<string, unknown>;
          return { name, options };
        }),
        preferredProvider: this.config.preferredProvider,
        defaultProvider: this.config.defaultProvider,
        costOptimization: this.config.costOptimization,
        // Older cache entries used a different classifier even without a hint.
        routingClassifierVersion: 2,
        // The hint reaches dispatch only through this. Its source and score would
        // otherwise split identical requests across entries.
        routingUseCase: decision.useCase,
        defaultVisionModel: this.config.defaultVisionModel,
        fallbackRules: this.fallbackRules,
        // Undefined when off, so keys for the default config are unchanged.
        contextWindowRouting: this.config.contextWindowRouting === true ? true : undefined,
        contextWindowModelSwitch: this.config.contextWindowModelSwitch === true ? true : undefined,
        contextWindowPinCheck: this.pinCheckMode(),
      }
    ) : undefined;

    if (this.config.responseCache && responseCacheKey === undefined) {
      // Explicit bypass strategies and non-hashable identities (e.g. a Date in
      // metadata, or no crypto.subtle) both skip the cache; make that visible.
      const explicit = request.cache?.strategy === 'off' || request.cache?.strategy === 'provider-prefix';
      try {
        this.hooks.onCache?.({
          requestId: request.requestId,
          tenantId: request.tenantId,
          layer: 'factory-response',
          status: 'bypass',
          cache: { factory: { status: 'bypass', ...(explicit ? {} : { error: 'Request identity is not cacheable' }) } },
          timestamp: Date.now(),
        });
      } catch { /* Telemetry cannot change request execution. */ }
    }

    if (this.config.responseCache && responseCacheKey !== undefined) {
      // Parser and adapter errors can quote the cache value, so report only the stage.
      let failure = 'storage error';
      try {
        const { responseCache } = this.config;
        const cached = await waitUnlessAborted(signal, 'factory', () => responseCache.get(responseCacheKey));
        if (cached !== null) {
          failure = 'invalid JSON';
          const parsed: unknown = JSON.parse(cached);
          failure = 'invalid entry';
          if (!isCachedResponse(parsed) || !this.providers.has(parsed.provider)) {
            throw new Error('Invalid cached response envelope');
          }
          failure = 'quota check error';
          // A cached completion does not authorize access for a denied tenant.
          await waitUnlessAborted(signal, 'factory',
            () => this.checkQuota(parsed.provider, this.providers.get(parsed.provider)!, request, parsed.model, 0));
          const cache = mergeCacheObservability(parsed.cache, {
            factory: { status: 'hit', key: responseCacheKey, usageKind: 'historical', currentChargeUsd: 0 }
          });
          const response = responseCacheMetadata(parsed, cache);
          this.hooks.onCache?.({
            provider: response.provider,
            model: response.model,
            requestId: request.requestId,
            tenantId: request.tenantId,
            layer: 'factory-response',
            status: 'hit',
            cache: response.cache!,
            timestamp: Date.now(),
          });
          return response;
        }
      } catch (err) {
        if (err instanceof QuotaDeniedError || err instanceof RequestAbortedError) throw err;
        this.hooks.onCache?.({
          requestId: request.requestId,
          tenantId: request.tenantId,
          layer: 'factory-response',
          status: 'error',
          cache: {
            factory: {
              status: 'error',
              key: responseCacheKey,
              error: `Response cache read failed: ${failure}`,
            }
          },
          timestamp: Date.now(),
        });
        warnCacheFailure(this.logger, `Response cache read failed: ${failure}, proceeding without cache`);
      }
    }

    const selectionPlan = this.buildProviderPlan(request, decision);
    const providerChain = selectionPlan.chain;
    const providerModels = selectionPlan.providerModels;
    const requestedModel = providerChain[0] ? providerModels.get(providerChain[0]) : undefined;
    let lastError: Error | null = null;
    let previousProvider: string | null = null;
    // A timed-out Workers AI call may still run when a later step is aborted.
    let abandonedCall = false;
    const failedAttempts: FallbackHop[] = [];
    const skip = (providerName: string, errorCode: string) => {
      failedAttempts.push({ provider: providerName, model: providerModels.get(providerName), errorCode });
    };

    for (let index = 0; index < providerChain.length; index++) {
      const providerName = providerChain[index];
      const attemptsBeforeProvider = imageContext?.totals.attempts ?? 0;
      let providerStartedAt: number | undefined;
      let sent: LLMRequest | undefined;

      try {
        const provider = this.providers.get(providerName);
        if (!provider) continue;

        // Check exhaustion registry
        if (this.resilienceContext.exhaustion.isExhausted(providerName)) {
          this.logger.warn(`[LLMProviderFactory] Provider ${providerName} is quota-exhausted, skipping`);
          skip(providerName, 'QUOTA_EXHAUSTED');
          continue;
        }

        // Check circuit breaker
        if (this.config.enableCircuitBreaker) {
          const breaker = this.resilienceContext.circuitBreakers.getBreaker(providerName);
          if (breaker.isOpen()) {
            this.logger.warn(`[LLMProviderFactory] Circuit breaker open for ${providerName}, skipping`);
            skip(providerName, 'CIRCUIT_BREAKER_OPEN');
            continue;
          }
        }

        if (this.config.ledger && this.isLedgerLimited(providerName)) {
          skip(providerName, 'LEDGER_LIMITED');
          continue;
        }

        if (selectionPlan.contextSkips.has(providerName)) {
          this.logger.debug(`[LLMProviderFactory] Planned model for ${providerName} can't hold the estimated input, skipping`);
          skip(providerName, 'CONTEXT_WINDOW');
          continue;
        }

        // Emit fallback event if this isn't the first provider attempted
        if (!imageContext && previousProvider && lastError) {
          this.hooks.onFallback?.({
            fromProvider: previousProvider,
            toProvider: providerName,
            requestId: request.requestId,
            reason: lastError.message,
            errorCode: (lastError as { code?: string }).code,
            timestamp: Date.now(),
          });
        }

        this.logger.debug(`[LLMProviderFactory] Trying provider: ${providerName}`);

        const providerRequest = sent = this.requestForProvider(request, providerName, providerModels);
        const model = providerRequest.model || provider.models[0] || 'unknown';
        await waitUnlessAborted(signal, 'factory', () => this.checkQuota(providerName, provider, providerRequest, model));

        if (!imageContext) {
          this.hooks.onRequestStart?.({
            provider: providerName,
            model,
            requestId: request.requestId,
            tenantId: request.tenantId,
            timestamp: Date.now(),
          });
        }

        const startTime = Date.now();
        providerStartedAt = startTime;
        const executionOptions = imageContext ? {
          onAttempt: (result: ProviderAttemptResult) => {
            const usage = result.response?.usage;
            const inputTokens = usage?.inputTokens ?? Math.max(1, Math.ceil(
              providerRequest.messages.reduce((sum, message) => sum + message.content.length, 0) / 4
            ));
            const outputTokens = usage?.outputTokens ?? 0;
            const totalTokens = usage?.totalTokens ?? inputTokens + outputTokens;
            const tokenProvenance: TokenProvenance = usage?.tokenProvenance
              ?? (usage ? 'provider_reported' : 'estimated');
            const rawCost = usage?.cost ?? 0;
            const costProvenance = usage
              ? imageCostProvenance(providerName, rawCost, usage.costProvenance)
              : 'unknown';
            recordImageAttempt(imageContext, this.hooks, {
              provider: providerName,
              model: result.response?.model ?? model,
              providerAttempt: result.attempt,
              outcome: result.outcome,
              latencyMs: result.durationMs,
              inputTokens,
              outputTokens,
              totalTokens,
              tokenProvenance,
              costUsd: costProvenance === 'unknown' ? null : rawCost,
              costProvenance,
              retry: result.attempt > 1,
              willRetry: result.willRetry,
              fallback: index > 0,
              fallbackFromProvider: index > 0 ? previousProvider ?? undefined : undefined,
              error: result.error ? sanitizedError(result.error) : undefined,
            });
          },
        } : undefined;
        this.recordAbandonedCalls(providerRequest, providerName, model, abandonedSpend);
        let response = executionOptions
          ? await provider.generateResponse(providerRequest, executionOptions)
          : await provider.generateResponse(providerRequest);
        const responseCostProvenance = inferredCostProvenance(
          response.usage.cost,
          response.usage.costProvenance
        );
        const lengthCause = response.lengthCause
          ?? lengthCauseFor(response.finishReason, response.message, response.reasoning, {
            thinkingModel: getCatalogEntry(response.model)?.capabilities.thinkingModel === true,
          });
        const fallback = fallbackReport(providerChain[0], requestedModel, failedAttempts);
        const contextWindowSwitch = switchFor(selectionPlan.modelSwitches, providerName, providerRequest.model);
        response = {
          ...response,
          usage: {
            ...response.usage,
            costProvenance: responseCostProvenance,
            tokenProvenance: response.usage.tokenProvenance ?? 'provider_reported',
          },
          ...(lengthCause ? { lengthCause } : {}),
          ...(fallback ? { fallback } : {}),
          ...(contextWindowSwitch ? { contextWindowSwitch } : {}),
        };
        if (imageContext && providerStartedAt !== undefined && imageContext.totals.attempts === attemptsBeforeProvider) {
          const usage = response.usage;
          const costProvenance = imageCostProvenance(providerName, usage.cost, usage.costProvenance);
          recordImageAttempt(imageContext, this.hooks, {
            provider: providerName,
            model: response.model,
            providerAttempt: 1,
            outcome: 'success',
            latencyMs: Date.now() - startTime,
            inputTokens: usage.inputTokens,
            outputTokens: usage.outputTokens,
            totalTokens: usage.totalTokens,
            tokenProvenance: usage.tokenProvenance ?? 'provider_reported',
            costUsd: costProvenance === 'unknown' ? null : usage.cost,
            costProvenance,
            retry: false,
            willRetry: false,
            fallback: index > 0,
            fallbackFromProvider: index > 0 ? previousProvider ?? undefined : undefined,
          });
        }
        const durationMs = Date.now() - startTime;
        const providerCache = cacheObservabilityForResponse(providerRequest, response);
        const factoryCache: CacheObservability | undefined = responseCacheKey !== undefined
          ? {
              factory: {
                status: 'miss',
                key: responseCacheKey,
                ttlSeconds: this.config.responseCacheDefaultTtl,
              }
            }
          : undefined;
        const cache = mergeCacheObservability(response.cache, providerCache, factoryCache);
        response = responseCacheMetadata(response, cache);

        if (!imageContext) {
          this.hooks.onRequestEnd?.({
            provider: providerName,
            model: response.model,
            requestId: request.requestId,
            tenantId: request.tenantId,
            durationMs,
            usage: response.usage,
            finishReason: response.finishReason,
            cache: response.cache,
            timestamp: Date.now(),
          });
        }

        if (response.cache?.providerPrefix) {
          this.hooks.onCache?.({
            provider: providerName,
            model: response.model,
            requestId: request.requestId,
            tenantId: request.tenantId,
            layer: 'provider-prefix',
            status: response.cache.providerPrefix.hit ? 'hit' : response.cache.providerPrefix.write ? 'write' : 'miss',
            cache: response.cache,
            timestamp: Date.now(),
          });
        }

        if (response.cache?.aiGateway?.status) {
          this.hooks.onCache?.({
            provider: providerName,
            model: response.model,
            requestId: request.requestId,
            tenantId: request.tenantId,
            layer: 'ai-gateway-response',
            status: response.cache.aiGateway.status,
            cache: response.cache,
            timestamp: Date.now(),
          });
        }

        if (factoryCache) {
          this.hooks.onCache?.({
            provider: providerName,
            model: response.model,
            requestId: request.requestId,
            tenantId: request.tenantId,
            layer: 'factory-response',
            status: 'miss',
            cache: response.cache!,
            timestamp: Date.now(),
          });
        }

        // Track spend whenever analytics or ledger accounting is configured.
        if (this.config.costOptimization || this.config.ledger) {
          this.costTracker.trackCost(providerName, response);
        }
        this.recordQuota(providerName, response, providerRequest);

        this.logger.debug(`[LLMProviderFactory] Successfully used provider: ${providerName}`);

        const catalogEntry = getCatalogEntry(response.model);
        if (catalogEntry && catalogEntry.lifecycle !== 'active') {
          const desc = catalogEntry.capabilities.description;
          const dateMatch = desc.match(/deprecated\s+([\d]{4}-[\d]{2}-[\d]{2})/i);
          const warning = dateMatch
            ? `${response.model} deprecates ${dateMatch[1]} — plan migration`
            : `${response.model} lifecycle is '${catalogEntry.lifecycle}' — prefer active models for new deployments`;
          response = { ...response, metadata: { ...response.metadata, llmProvidersDeprecationWarning: warning } };
        }

        // Never store an envelope the read path would reject (e.g. a reasoning report
        // echoing an unknown effort from an untyped caller); it would miss forever.
        if (this.config.responseCache && responseCacheKey !== undefined) {
          if (isCachedResponse(response as unknown)) {
            // A synchronous adapter/serialization failure must not trigger
            // fallback after a successful provider call.
            const onWriteError = () => warnCacheFailure(this.logger, 'Response cache write failed');
            try {
              // An untyped adapter may return nothing from a write that succeeded.
              Promise.resolve(this.config.responseCache.put(
                responseCacheKey,
                JSON.stringify(response),
                this.config.responseCacheDefaultTtl
              )).catch(onWriteError);
            } catch {
              onWriteError();
            }
          } else {
            const error = 'Response envelope is not cacheable';
            warnCacheFailure(this.logger, `${error}, skipping cache write`);
            try {
              this.hooks.onCache?.({
                provider: providerName,
                model: response.model,
                requestId: request.requestId,
                tenantId: request.tenantId,
                layer: 'factory-response',
                status: 'bypass',
                cache: { factory: { status: 'bypass', key: responseCacheKey, error } },
                timestamp: Date.now(),
              });
            } catch { /* Telemetry cannot change request execution. */ }
          }
        }

        return response;

      } catch (error) {
        const err = error as Error;
        abandonedCall ||= sent !== undefined && hasAbandonedCall(sent);
        if (err instanceof RequestAbortedError && abandonedCall) err.cancelled = false;
        if (imageContext && providerStartedAt !== undefined && imageContext.totals.attempts === attemptsBeforeProvider) {
          const latencyMs = Date.now() - providerStartedAt;
          const provider = this.providers.get(providerName);
          const providerRequest = provider
            ? this.requestForProvider(request, providerName, providerModels)
            : request;
          const model = providerRequest.model || provider?.models[0] || 'unknown';
          const inputTokens = Math.max(1, Math.ceil(
            providerRequest.messages.reduce((sum, message) => sum + message.content.length, 0) / 4
          ));
          recordImageAttempt(imageContext, this.hooks, {
            provider: providerName,
            model,
            providerAttempt: 1,
            outcome: 'error',
            latencyMs,
            inputTokens,
            outputTokens: 0,
            totalTokens: inputTokens,
            tokenProvenance: 'estimated',
            costUsd: null,
            costProvenance: 'unknown',
            retry: false,
            willRetry: false,
            fallback: index > 0,
            fallbackFromProvider: index > 0 ? previousProvider ?? undefined : undefined,
            error: sanitizedError(err),
          });
        }
        lastError = err;
        previousProvider = providerName;
        skip(providerName, (err as { code?: string }).code ?? 'ERROR');
        this.logger.warn(`[LLMProviderFactory] Provider ${providerName} failed:`, err.message);

        if (!imageContext) {
          this.hooks.onRequestError?.({
            provider: providerName,
            model: request.model || 'unknown',
            requestId: request.requestId,
            tenantId: request.tenantId,
            error: err,
            errorCode: (err as { code?: string }).code,
            attempt: 1,
            willRetry: request.allowFallback !== false && this.shouldFallback(err)
            && (!isStrictReasoning(request) || index + 1 < providerChain.length),
            timestamp: Date.now(),
          });
        }

        // Auto-mark quota-exhausted providers
        if (err instanceof QuotaExceededError && !(err instanceof QuotaDeniedError)) {
          this.resilienceContext.exhaustion.markExhausted(providerName);
          this.hooks.onQuotaExhausted?.({
            provider: providerName,
            resetAfterMs: this.resilienceContext.exhaustion.defaultResetMs,
            timestamp: Date.now(),
          });
        }

        // Schema drift — the upstream API silently changed shape. Surface
        // structured telemetry so oncall sees the drift before it cascades.
        if (!imageContext && err instanceof SchemaDriftError) {
          this.hooks.onSchemaDrift?.({
            provider: providerName,
            model: request.model,
            requestId: request.requestId,
            path: err.path,
            expected: err.expected,
            actual: err.actual,
            timestamp: Date.now(),
          });
        }

        const fallbackDecision = this.getFallbackDecision(error as Error, providerName);
        if (!fallbackDecision.shouldFallback || request.allowFallback === false) {
          throw error;
        }

        this.applyFallbackDecision(
          fallbackDecision,
          providerName,
          providerChain,
          index,
          providerModels,
          request,
          selectionPlan.contextSkips,
          selectionPlan.pinContextSkip
        );
      }
    }

    // All providers failed
    throw lastError || noProviderAttemptedError(request, failedAttempts, 'All providers failed', selectionPlan);
  }

  async generateResponseStream(request: LLMRequest): Promise<ReadableStream<string>> {
    return (await this.generateManagedResponseStream(request)).stream;
  }

  async generateManagedResponseStream(request: LLMRequest): Promise<ManagedTextStream> {
    request = snapshotRequest(withResolvedModel(request));
    const signal = requestSignal(request, 'factory');
    throwIfAborted(signal, 'factory');
    const planRequest = copyRequest(request, { stream: true });
    const selectionPlan = this.buildProviderPlan(planRequest);
    const providerChain = selectionPlan.chain;
    const providerModels = selectionPlan.providerModels;
    const requestedModel = providerChain[0] ? providerModels.get(providerChain[0]) : undefined;
    let lastError: Error | null = null;
    let previousProvider: string | null = null;
    // A timed-out Workers AI call may still run when a later step is aborted.
    let abandonedCall = false;
    const failedAttempts: FallbackHop[] = [];
    const skip = (providerName: string, errorCode: string) => {
      failedAttempts.push({ provider: providerName, model: providerModels.get(providerName), errorCode });
    };

    for (let index = 0; index < providerChain.length; index++) {
      const providerName = providerChain[index];
      try {
        const provider = this.providers.get(providerName);
        if (!provider) continue;
        if (!provider.supportsStreaming || !provider.streamResponse) { skip(providerName, 'STREAMING_UNSUPPORTED'); continue; }
        if (this.resilienceContext.exhaustion.isExhausted(providerName)) { skip(providerName, 'QUOTA_EXHAUSTED'); continue; }
        if (this.config.enableCircuitBreaker && this.resilienceContext.circuitBreakers.getBreaker(providerName).isOpen()) {
          skip(providerName, 'CIRCUIT_BREAKER_OPEN');
          continue;
        }
        if (this.config.ledger && this.isLedgerLimited(providerName)) { skip(providerName, 'LEDGER_LIMITED'); continue; }
        if (selectionPlan.contextSkips.has(providerName)) { skip(providerName, 'CONTEXT_WINDOW'); continue; }

        if (previousProvider && lastError) {
          this.hooks.onFallback?.({
            fromProvider: previousProvider,
            toProvider: providerName,
            requestId: request.requestId,
            reason: lastError.message,
            errorCode: (lastError as { code?: string }).code,
            timestamp: Date.now(),
          });
        }

        const providerRequest = this.requestForProvider(request, providerName, providerModels, { stream: true });
        const model = providerRequest.model || provider.models[0] || 'unknown';
        const estimatedCost = await waitUnlessAborted(signal, 'factory',
          () => this.checkQuota(providerName, provider, providerRequest, model));

        this.hooks.onRequestStart?.({
          provider: providerName,
          model,
          requestId: request.requestId,
          tenantId: request.tenantId,
          timestamp: Date.now(),
        });

        const startTime = Date.now();
        this.recordAbandonedCalls(providerRequest, providerName, model);
        const opened = await this.openStreamWithFirstChunk(provider, providerRequest, async usage => {
          if (usage) await this.settleStreamUsage(providerName, model, providerRequest, startTime, usage, 'error');
        });
        return this.buildFactoryStream(
          opened.reader,
          opened.firstChunk,
          opened.done,
          providerName,
          model,
          providerRequest,
          startTime,
          estimatedCost,
          opened.usage,
          opened.finishReason,
          fallbackReport(providerChain[0], requestedModel, failedAttempts),
          switchFor(selectionPlan.modelSwitches, providerName, providerRequest.model),
          abandonedCall
        );
      } catch (error) {
        const err = error as Error;
        if (err instanceof TimeoutError && err.cancelled === false) abandonedCall = true;
        if (err instanceof RequestAbortedError && abandonedCall) err.cancelled = false;
        lastError = err;
        previousProvider = providerName;
        skip(providerName, (err as { code?: string }).code ?? 'ERROR');

        if (err instanceof QuotaExceededError && !(err instanceof QuotaDeniedError)) {
          this.resilienceContext.exhaustion.markExhausted(providerName);
          try {
            this.hooks.onQuotaExhausted?.({
              provider: providerName, resetAfterMs: this.resilienceContext.exhaustion.defaultResetMs,
              timestamp: Date.now(),
            });
          } catch { /* Observers cannot change account exhaustion. */ }
        }

        this.hooks.onRequestError?.({
          provider: providerName,
          model: request.model || 'unknown',
          requestId: request.requestId,
          tenantId: request.tenantId,
          error: err,
          errorCode: (err as { code?: string }).code,
          attempt: 1,
          willRetry: request.allowFallback !== false && this.shouldFallback(err)
            && (!isStrictReasoning(request) || index + 1 < providerChain.length),
          timestamp: Date.now(),
        });

        const fallbackDecision = this.getFallbackDecision(err, providerName);
        if (!fallbackDecision.shouldFallback || request.allowFallback === false) {
          throw error;
        }

        this.applyFallbackDecision(fallbackDecision, providerName, providerChain, index, providerModels, request, selectionPlan.contextSkips, selectionPlan.pinContextSkip);
      }
    }

    throw lastError || noProviderAttemptedError(request, failedAttempts, 'All streaming providers failed', selectionPlan);
  }

  async generateResponseWithTools(
    request: LLMRequest,
    toolExecutor: ToolExecutor,
    opts: ToolLoopOptions = {}
  ): Promise<LLMResponse> {
    // Tenant and cache policy are fixed for the whole loop. Everything else, including
    // the starting messages' contents and the Gateway cache key, is read from the
    // caller's request at the start of each turn, so `onIteration` can still change it.
    const scope = { tenantId: request.tenantId, cache: snapshotCache(request.cache) };
    const maxIterations = opts.maxIterations ?? 10;
    let cumulativeCost = 0;
    let messages = [...request.messages];
    const callerMessageCount = messages.length;

    let lastResponseCost = 0;

    for (let iteration = 0; iteration <= maxIterations; iteration++) {
      if (opts.abortSignal?.aborted) {
        throw new ToolLoopAbortedError('factory');
      }

      // Pre-flight cost guard: use the previous iteration's cost as an
      // estimate for the next one.  This prevents obvious overshoots where
      // a single expensive response would blow past the cap.  The cap is
      // still soft (±1 iteration tolerance) because the actual cost is
      // only known after the response.
      if (opts.maxCostUSD !== undefined && iteration > 0) {
        const projectedCost = cumulativeCost + lastResponseCost;
        if (projectedCost > opts.maxCostUSD) {
          throw new ToolLoopLimitError(
            'factory',
            `Tool loop would exceed max cost ${opts.maxCostUSD} (projected ${projectedCost.toFixed(4)})`
          );
        }
      }

      // inputTokenCount covers the caller's original messages. Later iterations
      // append the assistant turn and tool results, so they send the caller's
      // count plus an estimate of only the appended messages.
      // A sum past the safe-integer range drops the count rather than throwing
      // after earlier iterations were billed.
      const iterationRequest = copyRequest(request, { ...scope, messages });
      if (iteration > 0 && iterationRequest.inputTokenCount !== undefined) {
        const appended = messages.slice(callerMessageCount);
        const count = addToInputTokenCount(iterationRequest.inputTokenCount, estimateRequestInputTokens({ messages: appended }));
        if (count === undefined) dropInputTokenCount(iterationRequest);
        else {
          iterationRequest.inputTokenCount = count;
          markInputTokenCountPartlyEstimated(iterationRequest);
        }
      }
      // The tools sent on this turn. The caller may change them while it is in flight.
      const sentTools = iterationRequest.tools;
      const allowedToolNames = sentTools ? new Set(sentTools.map(tool => tool.function.name)) : undefined;
      const abandoned = { cost: 0 };
      this.abandonedSpend.set(iterationRequest, abandoned);
      const response = await this.generateResponse(iterationRequest);
      lastResponseCost = response.usage.cost;
      cumulativeCost += lastResponseCost + abandoned.cost;

      if (opts.maxCostUSD !== undefined && cumulativeCost > opts.maxCostUSD) {
        throw new ToolLoopLimitError(
          'factory',
          `Tool loop exceeded max cost ${opts.maxCostUSD}`
        );
      }

      if (!response.toolCalls || response.toolCalls.length === 0) {
        return {
          ...response,
          metadata: {
            ...response.metadata,
            cumulativeCost,
            toolIterations: iteration
          }
        };
      }

      if (iteration >= maxIterations) {
        throw new ToolLoopLimitError('factory', `Tool loop exceeded ${maxIterations} iterations`);
      }

      const toolResults = [];
      for (const toolCall of response.toolCalls) {
        if (opts.abortSignal?.aborted) {
          throw new ToolLoopAbortedError('factory');
        }
        throwIfAborted(iterationRequest.signal, 'factory');

        if (allowedToolNames && !allowedToolNames.has(toolCall.function.name)) {
          toolResults.push({
            id: toolCall.id,
            output: '',
            error: `Model requested unavailable tool '${toolCall.function.name}'. Available tools: ${[...allowedToolNames].join(', ')}`
          });
          continue;
        }

        let parsedArguments: unknown;
        try {
          parsedArguments = JSON.parse(toolCall.function.arguments);
        } catch {
          parsedArguments = toolCall.function.arguments;
        }

        try {
          const output = await toolExecutor.execute(toolCall.function.name, parsedArguments);
          toolResults.push({
            id: toolCall.id,
            output: typeof output === 'string' ? output : JSON.stringify(output)
          });
        } catch (error) {
          // Never report a failure as an empty success: a thrown string, or any
          // object with a non-blank message (including cross-realm Errors), is
          // the error text; anything else gets a generic one.
          let raw = '';
          try {
            const message = typeof error === 'string'
              ? error
              : error !== null && typeof error === 'object' ? (error as { message?: unknown }).message : undefined;
            if (typeof message === 'string') raw = message;
          } catch {
            // A throwing message getter still yields a tool error, not a loop failure.
          }
          toolResults.push({
            id: toolCall.id,
            output: '',
            error: raw.trim() ? raw : `Tool '${toolCall.function.name}' failed without an error message`
          });
        }
      }

      messages = [
        ...messages,
        {
          role: 'assistant',
          content: response.message,
          toolCalls: response.toolCalls,
          ...(response.providerContent ? { providerContent: response.providerContent } : {})
        },
        {
          role: 'user',
          content: '',
          toolResults
        }
      ];

      const state: ToolLoopState = {
        iteration: iteration + 1,
        cumulativeCost,
        messageCount: messages.length,
        lastToolCalls: response.toolCalls
      };
      const iterSignal = await opts.onIteration?.(iteration + 1, state);
      if (iterSignal && typeof iterSignal === 'object' && iterSignal.abort) {
        throw new ToolLoopAbortedError(
          'factory',
          iterSignal.reason ?? 'aborted by onIteration callback'
        );
      }
    }

    throw new ToolLoopLimitError('factory', `Tool loop exceeded ${maxIterations} iterations`);
  }

  async classify<T = unknown>(
    input: string | LLMRequest,
    options: ClassifyOptions<T> = {}
  ): Promise<ClassifyResult<T>> {
    const parser = options.schema && typeof (options.schema as { parse?: unknown }).parse === 'function'
      ? (options.schema as { parse(data: unknown): T }).parse
      : undefined;
    const schemaDescription = options.schema && !parser
      ? `\nJSON schema:\n${JSON.stringify(options.schema)}`
      : '';
    const systemPrompt = options.systemPrompt ||
      `Classify the input and return only valid JSON.${schemaDescription}`;
    const request: LLMRequest = typeof input === 'string'
      ? {
          messages: [{ role: 'user', content: input }],
          model: options.model,
          temperature: options.temperature ?? 0,
          maxTokens: options.maxTokens,
          response_format: { type: 'json_object' },
          systemPrompt,
          seed: options.seed,
          ...(options.signal ? { signal: options.signal } : {})
        }
      : copyRequest(input, {
          model: options.model ?? input.model,
          temperature: options.temperature ?? input.temperature ?? 0,
          maxTokens: options.maxTokens ?? input.maxTokens,
          response_format: { type: 'json_object' },
          systemPrompt: options.systemPrompt ?? input.systemPrompt ?? systemPrompt,
          seed: options.seed ?? input.seed,
          ...(options.signal ? { signal: options.signal } : {})
        });
    // The caller's count can't include a system prompt classify supplies (it may
    // hold the whole JSON schema), so add an estimate of it. Replacing the
    // caller's own prompt still adds, which can only overcount.
    if (typeof input !== 'string' && request.inputTokenCount !== undefined && request.systemPrompt !== input.systemPrompt) {
      assertInputTokenCount(request.inputTokenCount);
      const count = addToInputTokenCount(request.inputTokenCount, Math.ceil((request.systemPrompt ?? '').length / 4));
      if (count === undefined) dropInputTokenCount(request);
      else {
        request.inputTokenCount = count;
        markInputTokenCountPartlyEstimated(request);
      }
    }

    const response = await this.generateResponse(request);
    const parsed = this.parseJsonResponse(response.message);
    const data = parser ? parser(parsed) : parsed as T;
    const confidenceValue = (parsed as Record<string, unknown>)[options.confidenceField ?? 'confidence'];

    return {
      data,
      confidence: typeof confidenceValue === 'number' ? confidenceValue : undefined,
      response
    };
  }

  async analyzeImage(input: AnalyzeImageInput): Promise<LLMResponse> {
    const context: ImageAnalysisContext = {
      requestId: input.requestId,
      metadata: sanitizeImageMetadata(input.metadata),
      imageCount: 1,
      decodedImageBytes: decodedBase64Bytes(input.image.data),
      startedAt: Date.now(),
      totals: {
        attempts: 0,
        totalLatencyMs: 0,
        inputTokens: 0,
        outputTokens: 0,
        totalTokens: 0,
        providerReportedCostUsd: 0,
        catalogEstimatedCostUsd: 0,
        unknownCostAttempts: 0,
      },
    };
    let response: LLMResponse | undefined;
    let terminalError: Error | undefined;
    try {
      response = await this.generateResponseInternal({
        messages: [{ role: 'user', content: input.prompt }],
        images: [input.image],
        model: input.model ?? this.getDefaultVisionModel(),
        systemPrompt: input.systemPrompt,
        temperature: input.temperature,
        maxTokens: input.maxTokens,
        response_format: input.response_format,
        tenantId: input.tenantId,
        requestId: input.requestId,
        metadata: input.metadata,
        ...(input.signal ? { signal: input.signal } : {})
      }, context);
      context.totals.finalProvider ??= response.provider;
      context.totals.finalModel ??= response.model;
      return response;
    } catch (error) {
      terminalError = error as Error;
      throw error;
    } finally {
      try {
        this.hooks.onImageAnalysisComplete?.({
          operation: 'analyze_image',
          requestId: context.requestId,
          metadata: context.metadata,
          outcome: terminalError ? 'error' : 'success',
          attempts: context.totals.attempts,
          totalLatencyMs: context.totals.totalLatencyMs,
          durationMs: Date.now() - context.startedAt,
          inputTokens: context.totals.inputTokens,
          outputTokens: context.totals.outputTokens,
          totalTokens: context.totals.totalTokens,
          imageCount: context.imageCount,
          decodedImageBytes: context.decodedImageBytes,
          providerReportedCostUsd: context.totals.providerReportedCostUsd,
          catalogEstimatedCostUsd: context.totals.catalogEstimatedCostUsd,
          unknownCostAttempts: context.totals.unknownCostAttempts,
          finalProvider: context.totals.finalProvider,
          finalModel: context.totals.finalModel,
          error: terminalError ? sanitizedError(terminalError) : undefined,
          timestamp: Date.now(),
        });
      } catch {
        // Telemetry must never affect inference.
      }
    }
  }

  async getProviderBalance(provider?: string): Promise<ProviderBalance | Record<string, ProviderBalance>> {
    if (provider) {
      const balance = await this.getSingleProviderBalance(provider);
      this.hooks.onProviderBalance?.({ provider, balance, timestamp: Date.now() });
      return balance;
    }

    const result: Record<string, ProviderBalance> = {};
    for (const providerName of this.providers.keys()) {
      const balance = await this.getSingleProviderBalance(providerName);
      result[providerName] = balance;
      this.hooks.onProviderBalance?.({ provider: providerName, balance, timestamp: Date.now() });
    }
    return result;
  }

  /**
   * Recommend a model dynamically from the declarative catalog.
   */
  getRecommendedModel(
    request: LLMRequest,
    useCase: ModelRecommendationUseCase = resolveRequestUseCase(request, this.config).useCase
  ): string {
    const ranked = rankModels(useCase, Array.from(this.providers.keys()), {
      request,
      providerHealth: this.getSelectionHealth(),
      ledger: this.config.ledger,
    });

    if (ranked.length > 0) {
      return ranked[0].model;
    }

    const fallbackProvider = PROVIDER_FALLBACK_ORDER.find(provider => this.providers.has(provider));
    if (!fallbackProvider) {
      throw new ConfigurationError('factory', 'No available providers configured');
    }

    return getProviderDefaultModel(fallbackProvider, request);
  }

  /** Use the execution planner and current admission checks for a preflight snapshot. */
  getRoutingInfo(request: LLMRequest): RoutingInfo {
    request = withResolvedModel(request);
    const plan = this.buildProviderPlan(request);
    // Preflight skips known schema failures. Dispatch still lets the adapter
    // produce StructuredOutputUnsupportedError and follows its fallback policy.
    const schemaSupported = (name: string): boolean => {
      if (name !== 'cloudflare' || request.response_format?.type !== 'json_schema') return true;
      if (request.stream) return false;
      const model = plan.providerModels.get(name);
      return request.allowStructuredOutputEmulation === true
        || MODEL_CATALOG.some(entry => entry.provider === name && entry.model === model && entry.capabilities.supportsStructuredOutput);
    };
    const selected = plan.chain.find(name => this.providers.has(name)
      && schemaSupported(name)
      && !plan.contextSkips.has(name)
      && !this.resilienceContext.exhaustion.isExhausted(name)
      && (!this.config.enableCircuitBreaker || !this.resilienceContext.circuitBreakers.getBreaker(name).isOpen())
      && (!this.config.ledger || !this.isLedgerLimited(name)));
    if (!selected) {
      if (plan.pinOverflow && plan.pinContextSkip) {
        throw new ContextWindowExceededError({ ...plan.pinOverflow, reason: 'no-other-provider' });
      }
      throw new NoRouteError();
    }
    const selectedRequest = this.requestForProvider(request, selected, plan.providerModels);
    // Report the classification that picked this model, not one that lost to a default.
    const inferred = inferUseCaseFromRequest(rankingRequest(request));
    let { decision } = plan;
    if (selected === plan.pinnedProvider) decision = resolveRequestUseCase(request, this.config);
    else if (plan.inferredPlans.has(selected) && decision.useCase !== inferred) {
      const { routingHintSource, useCaseSource } = decision;
      decision = {
        useCase: inferred, useCaseSource: 'inferred',
        ...(routingHintSource !== undefined ? { routingHintSource } : {}),
        ...(useCaseSource === 'hint' ? { routingHintRejected: 'provider_default' as const } : {}),
      };
    }
    return describeRouting(selectedRequest, [selected as ProviderName], {
      providerHealth: this.getSelectionHealth(), ledger: this.config.ledger,
    }, decision);
  }

  /**
   * Build provider chain and provider-specific default models from the catalog.
   */
  private buildProviderPlan(
    request: LLMRequest,
    decision = resolveRequestUseCase(rankingRequest(request), this.config)
  ): ProviderSelectionPlan {
    assertInputTokenCount(request.inputTokenCount);
    const chain: string[] = [];
    const providerModels = new Map<string, string>();
    const selectionHealth = this.getSelectionHealth();
    const ranking = rankingRequest(request);
    const { useCase } = decision;
    const rankedModels = rankModels(useCase, Array.from(this.providers.keys()), {
      request: ranking,
      providerHealth: selectionHealth,
      ledger: this.config.ledger,
    });
    const constrained = (ranking.builtInTools?.length ?? 0) > 0 || hasExplicitRequirements(request);
    const requiresVision = (request.images?.length ?? 0) > 0 || explicitRequirements(request).vision === true;
    // Capability only: an open breaker or a spent ledger is reported as such when the
    // provider is skipped, not as a missing capability.
    const capableModels = constrained ? rankModels(useCase, Array.from(this.providers.keys()), { request: ranking }) : [];
    const canUseProvider = (providerName: string): boolean => {
      if (constrained && !capableModels.some(entry => entry.provider === providerName)) return false;
      return !requiresVision || this.providerSupportsVision(providerName);
    };

    let pinnedProvider: string | undefined;
    // Use structural defaults unless explicit capabilities require a ranked model.
    const inferredPlans = new Set<string>();

    // If specific provider requested, try it first
    if (request.model) {
      const providerForModel = this.getProviderForModel(request.model, request);
      // A pin is never swapped for another model over a capability. Its adapter ignores
      // or rejects built-in tools it lacks; an explicit requirement fails here.
      const unmet = providerForModel && this.providers.has(providerForModel) ? unmetPinRequirement(
        MODEL_CATALOG.find(entry => entry.provider === providerForModel && entry.model === request.model), request,
      ) : undefined;
      if (unmet) throw new NoRouteError(`Pinned model '${request.model}' does not meet the '${unmet}' routing requirement`);
      if (providerForModel && this.providers.has(providerForModel)
        && (!request.images?.length || this.providerSupportsVision(providerForModel))) {
        pinnedProvider = providerForModel;
        chain.push(providerForModel);
        providerModels.set(providerForModel, request.model);
      } else if (request.allowFallback === false) {
        // A pin with fallback forbidden must never be served by something else.
        throw new NoRouteError(
          `No configured provider can serve pinned model '${request.model}', and allowFallback is false`
        );
      }
    }

    // Add default provider if different from model provider
    const defaultProvider = this.config.preferredProvider ?? this.config.defaultProvider ?? 'auto';
    if (defaultProvider !== 'auto' && !chain.includes(defaultProvider)) {
      if (this.providers.has(defaultProvider) && canUseProvider(defaultProvider)) {
        chain.push(defaultProvider);
        if (!request.model && !constrained) {
          providerModels.set(defaultProvider, getProviderDefaultModel(defaultProvider, request));
          inferredPlans.add(defaultProvider);
        }
      }
    }

    for (const candidate of rankedModels) {
      if (!canUseProvider(candidate.provider)) continue;
      if (!providerModels.has(candidate.provider)) {
        providerModels.set(candidate.provider, candidate.model);
      }
      if (!chain.includes(candidate.provider) && this.providers.has(candidate.provider)) {
        chain.push(candidate.provider);
      }
    }

    for (const provider of PROVIDER_FALLBACK_ORDER) {
      if (!this.providers.has(provider)) continue;
      if (!canUseProvider(provider)) continue;
      if (!chain.includes(provider)) {
        chain.push(provider);
      }
      if (!providerModels.has(provider)) {
        const capable = capableModels.find(entry => entry.provider === provider);
        providerModels.set(provider, capable?.model ?? getProviderDefaultModel(provider, ranking));
        if (!capable) inferredPlans.add(provider);
      }
    }

    if (constrained && chain.length === 0) throw new NoRouteError('No configured model meets the routing requirements');
    if (requiresVision && chain.length === 0) {
      throw new ConfigurationError('factory', 'No configured providers support image input');
    }

    if (isStrictReasoning(request)) {
      // Only providers that enforce strict reasoning may serve the request, first
      // hop included; anything else would drop or reinterpret the level.
      if (request.model) {
        // A pin must itself be servable by an enforcing provider; otherwise the plan
        // would substitute a default model and the strict guarantee would not hold.
        if (pinnedProvider === undefined) {
          throw new ReasoningEffortUnsupportedError(
            'factory',
            `reasoning.strict is enforced only on Cloudflare; no configured Cloudflare provider can serve pinned model '${request.model}'`
          );
        }
        if (!STRICT_REASONING_PROVIDERS.has(pinnedProvider)) {
          throw new ReasoningEffortUnsupportedError(
            'factory',
            `reasoning.strict is enforced only on Cloudflare; pinned model '${request.model}' is served by ${pinnedProvider}`
          );
        }
      }
      const enforcing = chain.filter(name => STRICT_REASONING_PROVIDERS.has(name));
      if (enforcing.length === 0) {
        throw new ReasoningEffortUnsupportedError(
          'factory',
          'reasoning.strict is enforced only on Cloudflare, and no Cloudflare provider is configured for this request'
        );
      }
      chain.splice(0, chain.length, ...enforcing);
    }

    // What contextWindowPinCheck compares with a window: the input, plus, with
    // 'input-and-output', the output limit in effect for that model.
    const pinCheck = request.messages !== undefined ? this.pinCheckMode() : undefined;
    const inputTokens = pinCheck !== undefined || this.config.contextWindowModelSwitch === true
      ? estimateRequestInputTokens(request)
      : 0; // not needed
    const outputFor = (entry: ModelCatalogEntry) =>
      resolveOutputTokens(entry, request, this.config.cloudflare?.defaultMaxTokens);
    const pinCheckTokens = (entry: ModelCatalogEntry): number =>
      inputTokens + (pinCheck === 'input-and-output' ? outputFor(entry).outputTokens : 0);
    const plannedEntry = (name: string) => {
      const model = providerModels.get(name);
      return MODEL_CATALOG.find(entry => entry.provider === name && entry.model === model);
    };
    // Models outside the catalog count as fitting.
    const plannedHolds = (name: string): boolean => {
      const entry = plannedEntry(name);
      return entry === undefined || fitsContextWindow(entry, pinCheckTokens(entry));
    };
    const pinTooSmall = pinCheck !== undefined && pinnedProvider !== undefined && !plannedHolds(pinnedProvider);

    // Larger models (opt-in, contextWindowModelSwitch: true). A provider whose planned
    // model can't hold the estimated input switches to the highest-ranked active model
    // of its own that can hold the input plus maxTokens (see largerOwnModel), ranked
    // for the use case its planned model was chosen for. Pinned models are never
    // switched, and models outside the catalog count as fitting. Runs before the skip
    // check below, so a provider that switched isn't skipped. With
    // contextWindowRouting on, no switch is made when a provider that can be relied on
    // right now, and that allowFallback: false doesn't trim away, already has a fitting
    // planned model with at least twice the target's window: the skip then sends the
    // request there instead. When contextWindowPinCheck: 'input-and-output' rejects the
    // pinned model, the other providers must hold the output too, so that decides
    // whether they switch, and to which model.
    const modelSwitches = new Map<string, ContextWindowSwitch>();
    if (this.config.contextWindowModelSwitch === true && request.messages !== undefined) {
      const countOutput = pinTooSmall && pinCheck === 'input-and-output';
      const heldTokens = (entry: ModelCatalogEntry): number => countOutput ? pinCheckTokens(entry) : inputTokens;
      const requiredTokens = (entry: ModelCatalogEntry): number =>
        countOutput ? pinCheckTokens(entry) : inputTokens + requestedOutputTokens(request.maxTokens);
      const inferredUseCase = inferUseCaseFromRequest(ranking);
      // Only providers that stay in the chain count (allowFallback: false keeps the
      // first alone), and each counts with its model as planned before any switch, so
      // the result doesn't depend on chain order.
      const remaining = request.allowFallback === false ? chain.slice(0, 1) : [...chain];
      const plannedBeforeSwitch = new Map(providerModels);
      const largestReliableWindow = (except: string): number => {
        let largest = 0;
        for (const other of remaining) {
          if (other === except || !this.isAvailableForContextRouting(other)) continue;
          const model = plannedBeforeSwitch.get(other);
          const entry = model ? MODEL_CATALOG.find(candidate => candidate.provider === other && candidate.model === model) : undefined;
          if (entry && fitsContextWindow(entry, heldTokens(entry))) {
            largest = Math.max(largest, entry.capabilities.maxContextLength);
          }
        }
        return largest;
      };
      for (const name of chain) {
        if (name === pinnedProvider) continue;
        const planned = providerModels.get(name);
        const entry = plannedEntry(name);
        if (planned === undefined || entry === undefined || fitsContextWindow(entry, heldTokens(entry))) continue;
        const plannedUseCase = inferredPlans.has(name) ? inferredUseCase : useCase;
        const ranked = rankModels(plannedUseCase, [name], { request: ranking });
        const larger = largerOwnModel(ranked, name, plannedUseCase, requiredTokens, request);
        if (!larger) continue;
        if (
          this.config.contextWindowRouting === true &&
          largestReliableWindow(name) >= 2 * larger.capabilities.maxContextLength
        ) continue;
        this.logger.debug(`[LLMProviderFactory] ${name}: planned model can't hold the request, planning ${larger.model}`);
        providerModels.set(name, larger.model);
        modelSwitches.set(name, { from: planned, to: larger.model });
      }
    }

    // Context windows (opt-in, contextWindowRouting: true). When a provider that can be
    // relied on right now has a planned model whose window holds the estimated input,
    // providers whose planned model can't are skipped at dispatch (recorded as
    // CONTEXT_WINDOW), so no call is spent on a model that would overflow. The chain
    // itself is not changed. A pinned model is never skipped (its provider
    // decides), and models outside the catalog count as fitting. Decided on the full
    // chain, after the strict-reasoning filter and before allowFallback: false trims it,
    // so a trimmed chain whose only provider can't hold the input ends in NoRouteError.
    const contextSkips = new Set<string>();
    if (this.config.contextWindowRouting === true && request.messages !== undefined) {
      const estimatedInputTokens = estimateRequestInputTokens(request);
      const fits = (name: string) => this.plannedModelFitsContext(name, providerModels.get(name), estimatedInputTokens);
      if (chain.some(name => fits(name) && this.isAvailableForContextRouting(name))) {
        for (const name of chain) {
          if (name !== pinnedProvider && !fits(name)) contextSkips.add(name);
        }
      }
    }

    // Pinned models (opt-in, contextWindowPinCheck). A pinned model in the catalog
    // whose window can't hold the input is never called. With allowFallback: false, or
    // when no other provider in the chain (after the strict-reasoning and vision
    // filters) has a planned model that holds the input, the request throws
    // ContextWindowExceededError. Otherwise its provider, and every other provider
    // whose planned model can't hold the input, is skipped as CONTEXT_WINDOW, and the
    // request falls back to one that fits; a caller's fallback rule revives the pin's
    // provider only with a different model. If no provider that fits can be called
    // (unavailable), dispatch throws the same error. With 'input-and-output', "hold
    // the input" means the input plus the output limit in effect for each model.
    let pinContextSkip: string | undefined;
    let pinOverflow: PinOverflow | undefined;
    if (pinTooSmall && pinnedProvider !== undefined) {
      const entry = plannedEntry(pinnedProvider);
      if (entry !== undefined) {
        const overflow: PinOverflow = {
          modelProvider: pinnedProvider,
          model: entry.model,
          contextWindow: entry.capabilities.maxContextLength,
          inputTokens,
          inputTokensSource: inputTokenCountSource(request),
          ...(pinCheck === 'input-and-output' ? outputFor(entry) : {}),
        };
        // Another provider counts only if its planned model can hold the input (models
        // outside the catalog count as fitting); otherwise the skip would just send the
        // oversized input to a model the caller didn't pin.
        const noOtherProvider = !chain.some(name =>
          name !== pinnedProvider && plannedHolds(name));
        if (request.allowFallback === false || noOtherProvider) {
          throw new ContextWindowExceededError({
            ...overflow,
            reason: request.allowFallback === false ? 'allowFallback-false' : 'no-other-provider',
          });
        }
        pinOverflow = overflow;
        this.logger.debug(`[LLMProviderFactory] Pinned model ${entry.model} can't hold the request's input, skipping ${pinnedProvider}`);
        contextSkips.add(pinnedProvider);
        pinContextSkip = pinnedProvider;
        // The request now goes only to providers whose planned model holds the input:
        // the others are skipped too, whatever contextWindowRouting says, so an
        // unavailable fitting provider can't hand the oversized input to a smaller
        // model. If none of the fitting ones can be called, dispatch throws
        // ContextWindowExceededError (see noProviderAttemptedError).
        for (const name of chain) {
          if (name !== pinnedProvider && !plannedHolds(name)) {
            contextSkips.add(name);
          }
        }
      }
    }

    if (request.allowFallback === false) {
      chain.splice(1);
    }

    return { chain, providerModels, decision, pinnedProvider, inferredPlans, contextSkips, pinContextSkip, pinOverflow, modelSwitches };
  }

  /**
   * Whether a provider can be relied on to serve a request right now, for deciding
   * whether providers with smaller models may be skipped: configured, not
   * quota-exhausted or ledger-limited, and with a fully closed circuit breaker. The
   * breaker is checked whatever `enableCircuitBreaker` says, because adapters use the
   * same breaker by default; a degraded or recovering breaker may still reject calls.
   * Erring towards "unavailable" only means nothing is skipped. Has no side effects.
   */
  private isAvailableForContextRouting(name: string): boolean {
    // Read breaker state without creating a breaker: one that doesn't exist yet is closed.
    const breakerState = this.resilienceContext.circuitBreakers.getAllStates()[name]?.state ?? 'CLOSED';
    return this.providers.has(name)
      && !this.resilienceContext.exhaustion.isExhausted(name)
      && breakerState === 'CLOSED'
      && (!this.config.ledger || !this.isLedgerLimited(name, false));
  }

  /** The active `contextWindowPinCheck` mode, or undefined when it is off. */
  private pinCheckMode(): true | 'input-and-output' | undefined {
    const mode = this.config.contextWindowPinCheck;
    return mode === true || mode === 'input-and-output' ? mode : undefined;
  }

  /** False only when the model is in the catalog for this provider and its window can't hold the input. */
  private plannedModelFitsContext(provider: string, model: string | undefined, estimatedInputTokens: number): boolean {
    const entry = model ? MODEL_CATALOG.find(candidate => candidate.provider === provider && candidate.model === model) : undefined;
    return entry === undefined || fitsContextWindow(entry, estimatedInputTokens);
  }

  /**
   * Get appropriate provider for a specific model
   */
  private getProviderForModel(model: string, request?: LLMRequest): string | null {
    // A model string may be hosted by more than one provider (e.g.
    // `openai/gpt-oss-120b` on both Cerebras and Groq). Resolve against the
    // full set rather than the first catalog match so the collision can't
    // silently misroute.
    const catalogProviders = getProvidersForCatalogModel(model);
    if (catalogProviders.length > 0) {
      // Prefer a configured provider; fall back to fallback-order otherwise.
      const configured = catalogProviders.filter(p => this.providers.has(p));
      const pool = configured.length > 0 ? configured : catalogProviders;

      // A built-in-tools request must land on a provider whose catalog entry
      // advertises them for this model — that's what steers a collided model
      // string (gpt-oss on Cerebras vs Groq) to the capable host. Plain
      // requests keep the prior fallback-order default (no regression).
      if ((request?.builtInTools?.length ?? 0) > 0) {
        const capable = pool.find(p => request!.builtInTools!.every(tool => modelSupportsBuiltInTools(model, p, tool.type)));
        if (capable) return capable;
      }

      return pool[0];
    }

    // OpenAI models
    if (model.startsWith('gpt-')) {
      return 'openai';
    }

    // Anthropic models
    if (model.includes('claude')) {
      return 'anthropic';
    }

    // Cloudflare models
    if (model.startsWith('@cf/')) {
      return 'cloudflare';
    }

    // Groq models. These are normally resolved via the catalog path above
    // (`llama-3.3-70b-versatile`, `openai/gpt-oss-120b`, `groq/compound`,
    // `groq/compound-mini` all have catalog entries). This heuristic is the
    // fallback for any future Groq model string not yet catalogued — the
    // `groq/` namespace is Groq-unique, so route it here rather than letting it
    // fall through to a substituted default on another provider.
    if (model.includes('-versatile') || model.includes('-instant')
        || model === 'openai/gpt-oss-120b' || model.startsWith('groq/')) {
      return 'groq';
    }

    // Cerebras models
    if (model.startsWith('llama-3.1-8b') || model.startsWith('llama-3.3-70b')
        || model.startsWith('zai-glm') || model.startsWith('qwen-3-235b')) {
      return 'cerebras';
    }

    return null;
  }

  /**
   * Check if we should fallback to another provider
   */
  private shouldFallback(error: Error): boolean {
    return this.getFallbackDecision(error).shouldFallback;
  }

  /**
   * Get fallback routing decision for an error.
   */
  private getFallbackDecision(error: Error, failedProvider?: string): FallbackDecision {
    if (error instanceof LLMProviderError && error.code === 'STREAM_SETTLEMENT_FAILED') return { shouldFallback: false };
    if (error instanceof QuotaDeniedError) return { shouldFallback: false };
    // The caller gave up on the request, not on this provider.
    if (error instanceof RequestAbortedError) return { shouldFallback: false };
    // A strict reasoning rejection must surface; no other provider can honour it.
    if (error instanceof ReasoningEffortUnsupportedError) return { shouldFallback: false };
    // Don't fallback for authentication errors
    if (error instanceof AuthenticationError) {
      return { shouldFallback: false };
    }

    // Don't fallback for configuration errors
    if (error instanceof ConfigurationError) {
      if (error.code === 'STRUCTURED_OUTPUT_UNSUPPORTED') {
        return { shouldFallback: true };
      }
      return { shouldFallback: false };
    }

    // Custom fallback rules can provide explicit provider/model routing.
    // A rule that points back at the provider that just failed can't choose the next one,
    // so a later matching rule gets to.
    const matching = this.fallbackRules.filter(rule => this.evaluateFallbackRule(rule, error));
    const rule = matching.find(candidate => candidate.fallbackProvider !== failedProvider) ?? matching[0];
    if (rule) {
      return {
        shouldFallback: true,
        fallbackProvider: rule.fallbackProvider,
        fallbackModel: rule.fallbackModel
      };
    }

    // Fallback for circuit breaker, rate limits, and server errors
    if (error instanceof CircuitBreakerOpenError ||
        error instanceof RateLimitError) {
      return { shouldFallback: true };
    }

    // Schema drift: provider's response shape changed. Retry won't help;
    // only another provider can. Defense against silent API deprecations.
    if (error instanceof SchemaDriftError) {
      return { shouldFallback: true };
    }

    if (error instanceof LLMProviderError) {
      if (error.code === 'SERVER_ERROR' ||
          error.code === 'NETWORK_ERROR' ||
          error.code === 'TIMEOUT' ||
          error.code === 'SCHEMA_DRIFT') {
        return { shouldFallback: true };
      }
    }

    return { shouldFallback: false };
  }

  /**
   * Evaluate a fallback rule against an error
   */
  private evaluateFallbackRule(rule: FallbackRule, error: Error): boolean {
    switch (rule.condition) {
      case 'error':
        return true; // Any error triggers fallback

      case 'rate_limit':
        return error instanceof RateLimitError;

      case 'cost':
        // Check if cost threshold exceeded
        if (rule.threshold && this.config.costOptimization) {
          const totalCost = this.costTracker.getTotalCost();
          return totalCost > rule.threshold;
        }
        return false;

      case 'latency':
        // Would need to track latency to implement this
        return false;

      default:
        return false;
    }
  }

  /**
   * Get default fallback rules
   */
  private getDefaultFallbackRules(): FallbackRule[] {
    return [
      {
        condition: 'rate_limit',
        fallbackProvider: 'cloudflare' // Fallback to Cloudflare for rate limits
      },
      {
        condition: 'cost',
        threshold: 10, // $10 threshold
        fallbackProvider: 'cloudflare' // Use cheaper provider when cost is high
      },
      {
        condition: 'error',
        fallbackProvider: 'anthropic' // General error fallback
      }
    ];
  }

  /**
   * Get provider instance by name
   */
  getProvider(name: string): LLMProvider | undefined {
    return this.providers.get(name);
  }

  /**
   * Get all available providers
   */
  getAvailableProviders(): string[] {
    return Array.from(this.providers.keys());
  }

  /**
   * Get provider health status
   */
  async getProviderHealth(): Promise<Record<string, ProviderHealthEntry>> {
    const health: Record<string, ProviderHealthEntry> = {};

    for (const [name, provider] of this.providers) {
      try {
        const isHealthy = await provider.healthCheck();
        const metrics = provider.getMetrics();
        const circuitState = this.config.enableCircuitBreaker
          ? this.resilienceContext.circuitBreakers.getBreaker(name).getState()
          : null;

        health[name] = {
          healthy: isHealthy,
          metrics,
          circuitBreaker: circuitState,
          models: provider.getModels(),
          capabilities: {
            streaming: provider.supportsStreaming,
            tools: provider.supportsTools,
            batching: provider.supportsBatching
          }
        };
      } catch (error) {
        health[name] = {
          healthy: false,
          error: (error as Error).message
        };
      }
    }

    return health;
  }

  /**
   * Get cost analytics
   */
  getCostAnalytics(): CostAnalytics {
    if (!this.config.costOptimization) {
      return { message: 'Cost optimization not enabled' };
    }

    return {
      breakdown: this.costTracker.getCostBreakdown(),
      total: this.costTracker.getTotalCost(),
      recommendations: this.getCostRecommendations()
    };
  }

  /**
   * Get cost optimization recommendations
   */
  private getCostRecommendations(): string[] {
    const breakdown = this.costTracker.getCostBreakdown();
    const recommendations: string[] = [];

    // Check for expensive providers
    const totalCost = this.costTracker.getTotalCost();
    for (const [provider, data] of Object.entries(breakdown)) {
      const percentage = (data.cost / totalCost) * 100;
      if (percentage > 60) {
        recommendations.push(
          `Consider reducing usage of ${provider} (${percentage.toFixed(1)}% of total cost)`
        );
      }
    }

    // Recommend Cloudflare for cost savings
    if (!this.providers.has('cloudflare')) {
      recommendations.push('Consider adding Cloudflare AI provider for significant cost savings');
    }

    return recommendations;
  }

  /**
   * Get latency histogram data for all providers
   */
  getLatencyHistogram(): Record<string, import('./utils/latency-histogram').LatencySummary> {
    return this.resilienceContext.latency.allSummaries();
  }

  /**
   * Get currently exhausted providers
   */
  getExhaustedProviders(): string[] {
    return this.resilienceContext.exhaustion.getExhaustedProviders();
  }

  /**
   * Reset all provider metrics, circuit breakers, exhaustion, and histograms
   */
  reset(): void {
    for (const [name, provider] of this.providers) {
      provider.resetMetrics();
      if (this.config.enableCircuitBreaker) {
        this.resilienceContext.circuitBreakers.reset(name);
      }
    }

    if (this.config.costOptimization || this.config.ledger) {
      this.costTracker.reset();
    }

    this.resilienceContext.exhaustion.reset();
    this.resilienceContext.latency.reset();
  }

  /**
   * Update factory configuration
   */
  updateConfig(config: Partial<ProviderFactoryConfig>): void {
    assertCloudflareDefaultMaxTokens(config.cloudflare?.defaultMaxTokens);
    assertRoutingHintMinConfidence(config.routingHintMinConfidence);
    assertContextWindowPinCheck(config.contextWindowPinCheck);
    assertProviderConcurrency(config);
    this.config = { ...this.config, ...config };

    if ('resilienceContext' in config || 'stateScope' in config) {
      this.resilienceContext = this.config.resilienceContext
        ?? (this.config.stateScope === 'client' ? new ResilienceContext(this.logger) : defaultResilienceContext);
    }
    if ('ledger' in config || 'resilienceContext' in config || 'stateScope' in config) {
      this.costTracker = this.config.ledger
        ? new CostTracker({}, this.config.ledger, this.logger)
        : this.resilienceContext.costTracker;
    }

    if (config.fallbackRules) {
      this.fallbackRules = config.fallbackRules;
      this.fallbackRulesAreUserSupplied = true;
    }

    // Re-initialize providers if configs changed
    if (
      config.openai ||
      config.anthropic ||
      config.cloudflare ||
      config.cerebras ||
      config.groq ||
      config.nvidia ||
      config.enableCircuitBreaker !== undefined ||
      config.stateScope !== undefined ||
      config.resilienceContext !== undefined ||
      config.enableRetries !== undefined
    ) {
      this.providers.clear();
      this.initializeProviders();
    }
  }

  private async openStreamWithFirstChunk(
    provider: LLMProvider,
    request: LLMRequest,
    onFailure?: (usage: TokenUsage | undefined) => Promise<void>
  ): Promise<{
    reader: ReadableStreamDefaultReader<string>;
    firstChunk?: string;
    done: boolean;
    usage?: Promise<LLMResponse['usage'] | undefined>;
    finishReason?: () => StreamFinishReason;
  }> {
    if (!provider.streamResponse) {
      throw new ConfigurationError(provider.name, 'Provider does not support streaming');
    }

    const stream = await provider.streamResponse(request);
    const usage = getStreamUsage(stream);
    const reader = stream.getReader();
    let first: ReadableStreamReadResult<string>;
    try {
      first = await reader.read();
    } catch (error) {
      await reader.cancel(error).catch(() => {});
      reader.releaseLock();
      // No output was delivered: charge only usage the provider actually reported.
      // Estimates (including adapter fallbacks such as Workers AI's) are not charges,
      // and the next provider in the chain records its own usage.
      const reportedUsage = await usage?.catch(() => undefined);
      if (reportedUsage && reportedUsage.tokenProvenance !== 'estimated') {
        const settled = (async () => {
          try { await onFailure?.(reportedUsage); }
          catch (settlementError) {
            // A ledger outage must not block failover for a request that produced nothing.
            this.logger.warn(`[LLMProviderFactory] Streaming usage settlement failed for ${provider.name}:`,
              (settlementError as Error).message);
          }
        })();
        // An aborted request doesn't wait for its usage to be recorded.
        if (error instanceof RequestAbortedError) throw error;
        await waitUnlessAborted(request.signal, provider.name, () => settled).catch((aborted: RequestAbortedError) => {
          if (error instanceof TimeoutError && error.cancelled === false) aborted.cancelled = false;
          throw aborted;
        });
      }
      throw error;
    }
    return {
      reader,
      firstChunk: first.value,
      done: first.done,
      usage,
      finishReason: getStreamFinishReason(stream)
    };
  }

  private buildFactoryStream(
    reader: ReadableStreamDefaultReader<string>,
    firstChunk: string | undefined,
    firstDone: boolean,
    providerName: string,
    model: string,
    request: LLMRequest,
    startTime: number,
    estimatedCost: number,
    streamUsage?: Promise<LLMResponse['usage'] | undefined>,
    readFinishReason?: () => StreamFinishReason,
    fallback?: FallbackReport,
    contextWindowSwitch?: ContextWindowSwitch,
    abandonedCall = false
  ): ManagedTextStream {
    let emittedChars = 0;
    let firstPending = !firstDone;
    let terminal: Promise<StreamCompletion> | undefined;
    let resolveCompletion!: (result: StreamCompletion) => void;
    let rejectCompletion!: (error: unknown) => void;
    const completion = new Promise<StreamCompletion>((resolve, reject) => {
      resolveCompletion = resolve;
      rejectCompletion = reject;
    });
    void completion.catch(() => {});
    // Settlement failure rejects `completion` only; delivered text is never errored
    // after the fact, matching the non-streaming path's logged quota writes.
    const finish = (outcome: StreamCompletion['outcome']): Promise<StreamCompletion> => {
      if (terminal) return terminal;
      request.signal?.removeEventListener('abort', onAbort);
      terminal = (async () => {
        // With no provider usage, the cost is the pre-call estimate, so report the
        // caller's input token count (which that estimate priced) when there is one.
        const countedInput = isValidInputTokenCount(request.inputTokenCount) ? request.inputTokenCount : 0;
        const usage = await streamUsage?.catch(() => undefined) ?? {
          inputTokens: countedInput, outputTokens: 0, totalTokens: countedInput, cost: estimatedCost,
          costProvenance: 'catalog_estimate' as const, tokenProvenance: 'estimated' as const,
        };
        const finishReason = readFinishReason?.();
        const result: StreamCompletion = {
          outcome, ...(finishReason ? { finishReason } : {}), emittedChars, usage, provider: providerName, model,
          ...(fallback ? { fallback } : {}),
          ...(contextWindowSwitch ? { contextWindowSwitch } : {}),
        };
        try {
          await this.settleStreamUsage(providerName, model, request, startTime, usage, outcome, finishReason);
          resolveCompletion(result);
        } catch (error) {
          this.logger.warn(`[LLMProviderFactory] Streaming usage settlement failed for ${providerName}:`,
            (error as Error).message);
          rejectCompletion(error);
        } finally {
          try { reader.releaseLock(); } catch { /* Cancellation may race a pending read. */ }
        }
        return result;
      })();
      return terminal;
    };
    // The reader waits for usage to be recorded, but no longer than the signal allows.
    const settle = async (outcome: StreamCompletion['outcome']): Promise<void> => {
      const settled = finish(outcome);
      await waitUnlessAborted(request.signal, providerName, () => settled).catch(() => {});
    };
    let output!: ReadableStreamDefaultController<string>;
    // Settle at once, even when nobody is reading: `completion` may be all that
    // keeps a Worker alive.
    const onAbort = () => {
      if (terminal) return;
      const { reason } = request.signal!;
      const error = new RequestAbortedError(providerName, { cancelled: providerName !== 'cloudflare' && !abandonedCall, reason });
      void finish('cancelled');
      void reader.cancel(error).catch(() => {});
      output.error(error);
    };
    const stream = new ReadableStream<string>({
      start: controller => {
        output = controller;
        if (request.signal?.aborted) onAbort();
        else request.signal?.addEventListener('abort', onAbort, { once: true });
      },
      pull: async controller => {
        try {
          if (terminal) return;
          const chunk = firstPending
            ? { done: false, value: firstChunk }
            : firstDone ? { done: true, value: undefined } : await reader.read();
          firstPending = false;
          if (terminal) return;
          if (chunk.done) {
            await settle('success');
            controller.close();
          } else if (chunk.value !== undefined) {
            emittedChars += chunk.value.length;
            controller.enqueue(chunk.value);
          }
        } catch (error) {
          if (terminal) { controller.error(error); return; }
          await reader.cancel(error).catch(() => {});
          try {
            await settle('error');
          } finally {
            try {
              this.hooks.onRequestError?.({
                provider: providerName, model, requestId: request.requestId, tenantId: request.tenantId,
                error: error as Error, errorCode: (error as { code?: string }).code,
                attempt: 1, willRetry: false, timestamp: Date.now(),
              });
            } catch { /* Telemetry cannot replay a partially delivered response. */ }
            controller.error(error);
          }
        }
      },
      cancel: async reason => {
        const cancelled = settle('cancelled');
        await reader.cancel(reason).catch(() => {});
        await cancelled;
      },
    }, { highWaterMark: 0 });
    return { stream, completion };
  }

  private async settleStreamUsage(
    provider: string, model: string, request: LLMRequest, startTime: number,
    usage: TokenUsage, outcome: StreamCompletion['outcome'], finishReason: StreamFinishReason = 'stop'
  ): Promise<void> {
    const response: LLMResponse = {
      message: '', usage, model, provider, responseTime: Date.now() - startTime,
    };
    if (this.config.costOptimization || this.config.ledger) this.costTracker.trackCost(provider, response);
    try {
      this.hooks.onRequestEnd?.({
        provider, model, requestId: request.requestId, tenantId: request.tenantId,
        durationMs: response.responseTime, usage, outcome, finishReason: outcome === 'success' ? finishReason : outcome,
        timestamp: Date.now(),
      });
    } catch { /* Terminal observers cannot replay a request. */ }
    if (this.config.quotaHook) await this.config.quotaHook.record({
      tenantId: request.tenantId, provider, model, actualCost: usage.cost,
      inputTokens: usage.inputTokens, outputTokens: usage.outputTokens, metadata: request.metadata,
    });
  }

  private async checkQuota(
    providerName: string,
    provider: LLMProvider,
    request: LLMRequest,
    model: string,
    costOverride?: number
  ): Promise<number> {
    const estimatedCost = costOverride ?? provider.estimateCost(request);
    if (!this.config.quotaHook) {
      return estimatedCost;
    }

    const input: QuotaCheckInput = {
      tenantId: request.tenantId,
      provider: providerName,
      model,
      estimatedCost,
      metadata: request.metadata
    };

    try {
      const result = await this.config.quotaHook.check(input);
      try {
        this.hooks.onQuotaCheck?.({ input, result, timestamp: Date.now() });
      } catch { /* Telemetry cannot change admission. */ }
      if (!result.allowed) {
        try {
          this.hooks.onQuotaDenied?.({ input, reason: result.reason, timestamp: Date.now() });
        } catch { /* Telemetry cannot turn a denial into fail-open admission. */ }
        throw new QuotaDeniedError(providerName, result.reason || 'Quota hook denied request');
      }
    } catch (error) {
      if (error instanceof QuotaDeniedError) {
        throw error;
      }

      if ((this.config.quotaFailPolicy ?? 'closed') === 'open') {
        this.logger.warn(`[LLMProviderFactory] Quota check failed open for ${providerName}:`, (error as Error).message);
        return estimatedCost;
      }

      const reason = (error as Error).message;
      try {
        this.hooks.onQuotaDenied?.({ input, reason, timestamp: Date.now() });
      } catch { /* Preserve the fail-closed policy. */ }
      throw new QuotaDeniedError(providerName, reason);
    }

    return estimatedCost;
  }

  /** Account for each call made for `request` that is given up on but may still be billed. */
  private recordAbandonedCalls(
    request: LLMRequest, provider: string, model: string, spend?: { cost: number }
  ): void {
    onAbandonedCall(request, usage => {
      if (spend) spend.cost += usage.cost;
      try {
        if (this.config.costOptimization || this.config.ledger) this.costTracker.recordAbandoned(provider, usage, model);
      } catch (error) {
        this.logger.warn(`[LLMProviderFactory] Could not record an abandoned call for ${provider}:`, (error as Error).message);
      }
      this.hooks.onAbandonedCall?.({
        provider, model, requestId: request.requestId, tenantId: request.tenantId, usage, timestamp: Date.now(),
      });
      this.recordQuotaInput({
        tenantId: request.tenantId, provider, model, actualCost: usage.cost,
        inputTokens: usage.inputTokens, outputTokens: usage.outputTokens, metadata: request.metadata,
        abandoned: true,
      });
    });
  }

  private recordQuota(providerName: string, response: LLMResponse, request: LLMRequest): void {
    this.recordQuotaInput({
      tenantId: request.tenantId,
      provider: providerName,
      model: response.model,
      actualCost: response.usage.cost,
      inputTokens: response.usage.inputTokens,
      outputTokens: response.usage.outputTokens,
      metadata: request.metadata
    });
  }

  private recordQuotaInput(input: QuotaRecordInput): void {
    if (!this.config.quotaHook) return;

    void this.config.quotaHook.record(input).catch(error => {
      this.logger.warn(`[LLMProviderFactory] Quota record failed for ${input.provider}:`, (error as Error).message);
    });
  }

  private parseJsonResponse(message: string): unknown {
    try {
      return JSON.parse(message);
    } catch {
      // Strip markdown fences (```json ... ``` or ``` ... ```) before
      // falling back to brace extraction so fenced JSON parses cleanly.
      const fenced = message.replace(/^```(?:json)?\s*\n?/m, '').replace(/\n?```\s*$/m, '');
      try {
        return JSON.parse(fenced);
      } catch {
        // Last resort: extract outermost braces.
        const start = fenced.indexOf('{');
        const end = fenced.lastIndexOf('}');
        if (start >= 0 && end > start) {
          return JSON.parse(fenced.slice(start, end + 1));
        }
      }
      throw new ConfigurationError('factory', 'Classification response was not valid JSON');
    }
  }

  private getDefaultVisionModel(): string | undefined {
    if (this.config.defaultVisionModel) return this.config.defaultVisionModel;
    const visionRequest: LLMRequest = {
      messages: [{ role: 'user', content: 'Describe this image.' }],
      images: [{}],
      maxTokens: 1
    };
    if (this.providers.has('anthropic')) {
      return getProviderDefaultModel('anthropic', visionRequest);
    }
    if (this.providers.has('openai')) {
      return getProviderDefaultModel('openai', visionRequest);
    }
    if (this.providers.has('cloudflare')) {
      return getProviderDefaultModel('cloudflare', visionRequest);
    }
    return undefined;
  }

  private providerSupportsVision(providerName: string): boolean {
    return this.providers.get(providerName)?.supportsVision === true;
  }

  private getSelectionHealth(): Partial<Record<'openai' | 'anthropic' | 'cloudflare' | 'cerebras' | 'groq' | 'nvidia', ProviderHealthEntry>> {
    const health: Partial<Record<'openai' | 'anthropic' | 'cloudflare' | 'cerebras' | 'groq' | 'nvidia', ProviderHealthEntry>> = {};

    for (const providerName of this.providers.keys()) {
      const metrics = this.providers.get(providerName)?.getMetrics();
      const circuitBreaker = this.config.enableCircuitBreaker
        ? this.resilienceContext.circuitBreakers.getBreaker(providerName).getState()
        : null;

      health[providerName as 'openai' | 'anthropic' | 'cloudflare' | 'cerebras' | 'groq' | 'nvidia'] = {
        healthy: circuitBreaker?.state !== 'OPEN',
        metrics,
        circuitBreaker,
      };
    }

    return health;
  }

  private async getSingleProviderBalance(providerName: string): Promise<ProviderBalance> {
    const ledgerBalance = this.getLedgerBalance(providerName);
    if (ledgerBalance) {
      return ledgerBalance;
    }

    const provider = this.providers.get(providerName);
    if (!provider) {
      return {
        provider: providerName,
        status: 'error',
        source: 'not_supported',
        message: `Provider '${providerName}' is not configured`
      };
    }

    if (provider.getProviderBalance) {
      return provider.getProviderBalance();
    }

    return {
      provider: providerName,
      status: 'unavailable',
      source: 'not_supported',
      message: `Provider '${providerName}' does not expose balance reporting`
    };
  }

  private getLedgerBalance(providerName: string): ProviderBalance | undefined {
    const acc = this.config.ledger?.getProviderAccumulator(providerName);
    if (!acc) return undefined;

    const rateLimits: ProviderBalance['rateLimits'] = {};
    for (const [dimension, window] of Object.entries(acc.rateLimits)) {
      rateLimits[dimension] = {
        limit: window.limit,
        used: window.used,
        remaining: Math.max(window.limit - window.used, 0)
      };
    }

    return {
      provider: providerName,
      status: 'available',
      source: 'ledger',
      currentSpend: acc.spend,
      monthlyBudget: acc.budget ?? undefined,
      remainingBudget: acc.budget === null ? undefined : acc.budget - acc.spend,
      usedTokens: acc.inputTokens + acc.outputTokens,
      requestCount: acc.requestCount,
      rateLimits
    };
  }

  private isLedgerLimited(providerName: string, log = true): boolean {
    if (!this.config.ledger) return false;

    for (const dimension of ['rpm', 'rpd', 'tpm', 'tpd'] as const) {
      const check = this.config.ledger.checkRateLimit(providerName, dimension);
      if (!check.allowed) {
        if (log) this.logger.warn(
          `[LLMProviderFactory] Rate limit (${dimension}) exceeded for ${providerName} (${check.used}/${check.limit}), skipping`
        );
        return true;
      }
    }

    return false;
  }

  private requestForProvider(
    request: LLMRequest,
    providerName: string,
    providerModels: Map<string, string>,
    changes: Partial<LLMRequest> = {}
  ): LLMRequest {
    const model = providerModels.get(providerName);
    // Quota admission, dispatch and adapter retries must all see the same values.
    return materializeAccessors(copyRequest(request, model ? { ...changes, model } : changes));
  }

  private applyFallbackDecision(
    decision: FallbackDecision,
    failedProvider: string,
    providerChain: string[],
    currentIndex: number,
    providerModels: Map<string, string>,
    request: LLMRequest,
    contextSkips: Set<string>,
    pinContextSkip?: string
  ): void {
    const targetProvider = decision.fallbackProvider;
    if (!targetProvider || targetProvider === failedProvider || !this.providers.has(targetProvider)) {
      return;
    }
    if (isStrictReasoning(request) && !STRICT_REASONING_PROVIDERS.has(targetProvider)) {
      return;
    }
    // contextWindowPinCheck skipped this provider because its pinned model can't hold
    // the input. Only a caller's own rule naming a different model (compared after ID
    // correction, as the adapters send it) may bring it back; anything else leaves the
    // plan untouched.
    if (
      targetProvider === pinContextSkip
      && contextSkips.has(targetProvider)
      && (
        !this.fallbackRulesAreUserSupplied
        || decision.fallbackModel === undefined
        || resolveModelId(decision.fallbackModel) === providerModels.get(targetProvider)
      )
    ) {
      return;
    }

    const ranking = rankingRequest(request);
    if (ranking.builtInTools?.length || hasExplicitRequirements(ranking)) {
      const model = decision.fallbackModel ?? providerModels.get(targetProvider);
      const entry = model && MODEL_CATALOG.find(candidate =>
        candidate.provider === targetProvider && candidate.model === resolveModelId(model));
      if (!satisfiesRoutingRequirements(entry || undefined, ranking)) return;
    }
    if (decision.fallbackModel) {
      providerModels.set(targetProvider, decision.fallbackModel);
    }
    // A caller's own fallback rule is explicit routing: its target is tried as it would
    // be without context-window routing. The built-in defaults (including a catch-all
    // error rule) don't override a skip.
    // If the target was skipped earlier in the chain, it hasn't been tried yet, so it is
    // queued again right after the failed provider. Its skip is cleared here, so this
    // happens at most once per provider.
    const reviveSkipped = this.fallbackRulesAreUserSupplied && contextSkips.delete(targetProvider);

    const nextIndex = currentIndex + 1;
    const firstIndex = providerChain.indexOf(targetProvider);
    if (firstIndex >= 0 && firstIndex <= currentIndex) {
      if (reviveSkipped) providerChain.splice(nextIndex, 0, targetProvider);
      return;
    }

    const existingIndex = providerChain.indexOf(targetProvider, nextIndex);
    if (existingIndex >= 0) {
      providerChain.splice(existingIndex, 1);
    }

    providerChain.splice(nextIndex, 0, targetProvider);
  }
}

/**
 * Create a provider factory with common configurations
 */
export function createLLMProviderFactory(config: ProviderFactoryConfig): LLMProviderFactory {
  return new LLMProviderFactory(config);
}

/**
 * Create a cost-optimized provider factory
 */
export function createCostOptimizedFactory(config: ProviderFactoryConfig): LLMProviderFactory {
  return new LLMProviderFactory({
    ...config,
    defaultProvider: 'auto',
    costOptimization: true,
    enableCircuitBreaker: true,
    enableRetries: true,
    fallbackRules: [
      { condition: 'cost', threshold: 5, fallbackProvider: 'cloudflare' },
      { condition: 'rate_limit', fallbackProvider: 'cloudflare' },
      { condition: 'error', fallbackProvider: 'anthropic' }
    ]
  });
}
