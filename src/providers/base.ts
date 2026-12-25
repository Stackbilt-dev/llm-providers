/**
 * Base Provider
 * Abstract base class for all LLM providers with common functionality
 */

import type {
  LLMProvider,
  LLMImageInput,
  LLMRequest,
  LLMResponse,
  ProviderConfig,
  ModelCapabilities,
  ProviderMetrics,
  ProviderExecutionOptions,
  ToolCall,
  TokenUsage
} from '../types.js';
import type { CfGatewayConfig } from '../types.js';
import type { Logger } from '../utils/logger.js';
import { noopLogger } from '../utils/logger.js';
import { guardHooks, warnOnceHookErrors } from '../utils/hooks.js';
import { RetryManager } from '../utils/retry.js';
import { CircuitBreaker } from '../utils/circuit-breaker.js';
import { CostTracker } from '../utils/cost-tracker.js';
import { createProviderStream, type ProviderStreamOptions } from '../utils/provider-stream.js';
import { defaultResilienceContext } from '../utils/resilience-context.js';
import { ConfigurationError, TimeoutError, InvalidRequestError, CfGatewayInvalidConfigError, RequestAbortedError, LLMErrorFactory } from '../errors.js';
import { hasAbandonedCall, noteAbandonedCall, requestSignal, runAbortable, throwIfAborted } from '../utils/abort.js';
import { assertInputTokenCount, isValidInputTokenCount } from '../utils/input-token-count.js';
import { ConcurrencyLimiter, assertMaxConcurrentCalls } from '../utils/concurrency.js';

/** Per-provider path suffix on the Cloudflare AI Gateway base URL. */
export type CfGatewayProviderSuffix =
  | 'openai/v1'
  | 'anthropic'
  | 'cerebras/v1'
  | 'groq/openai/v1'
  | 'nvidia-nim/v1';

export interface CfGatewayResolvedState {
  resolvedBaseUrl: string;
  cfGatewayActive: boolean;
}

/**
 * Resolve a provider base URL from explicit override / cfGateway / default.
 * Precedence: explicit `baseUrl` wins, including a manually configured Gateway URL. Else derive from
 * `cfGateway`; else fall back to `defaultBaseUrl`. Throws synchronously when
 * `cfGateway` is supplied with an empty `accountId` or `gatewayId`.
 */
export function resolveCfGateway(args: {
  provider: string;
  baseUrl?: string;
  cfGateway?: CfGatewayConfig;
  suffix: CfGatewayProviderSuffix;
  defaultBaseUrl: string;
}): CfGatewayResolvedState {
  const { provider, baseUrl, cfGateway, suffix, defaultBaseUrl } = args;

  if (baseUrl) {
    // Trust only the Gateway origin. A hostname in a path, query, or userinfo
    // must never opt an unrelated provider into receiving tenant metadata.
    let cfGatewayActive = false;
    try {
      const url = new URL(baseUrl);
      cfGatewayActive = url.protocol === 'https:' && url.host === 'gateway.ai.cloudflare.com'
        && !url.username && !url.password;
    } catch {
      // Preserve the existing fetch-time error for invalid explicit URLs.
    }
    return { resolvedBaseUrl: baseUrl, cfGatewayActive };
  }

  if (cfGateway) {
    if (!cfGateway.accountId) {
      throw new CfGatewayInvalidConfigError(provider, 'accountId');
    }
    if (!cfGateway.gatewayId) {
      throw new CfGatewayInvalidConfigError(provider, 'gatewayId');
    }
    return {
      resolvedBaseUrl: `https://gateway.ai.cloudflare.com/v1/${cfGateway.accountId}/${cfGateway.gatewayId}/${suffix}`,
      cfGatewayActive: true,
    };
  }

  return { resolvedBaseUrl: defaultBaseUrl, cfGatewayActive: false };
}

export abstract class BaseProvider implements LLMProvider {
  abstract name: string;
  abstract models: string[];
  abstract supportsStreaming: boolean;
  abstract supportsTools: boolean;
  abstract supportsBatching: boolean;
  abstract supportsVision?: boolean;

  protected config: ProviderConfig;
  /**
   * Bound to the actual HTTP endpoint in the constructor via {@link resolveCfGateway}.
   * updateConfig() changes options but does not change the adapter's endpoint.
   */
  protected cfGatewayActive = false;
  /** Whether aborting a call's signal is known to stop the call. False on Workers AI. */
  protected readonly abortStopsCall: boolean = true;
  protected logger: Logger;
  protected retryManager: RetryManager;
  protected circuitBreaker: CircuitBreaker;
  protected costTracker: CostTracker;
  protected metrics: ProviderMetrics;
  private limiter = new ConcurrencyLimiter(() => this.config.maxConcurrentCalls);
  /** Time each settled call spent waiting for a slot, by its response or error. */
  private queueTimes = new WeakMap<object, number>();

  constructor(config: ProviderConfig = {}) {
    assertMaxConcurrentCalls(config.maxConcurrentCalls, 'provider');
    this.config = {
      timeout: config.timeout ?? 30000,
      maxRetries: config.maxRetries ?? 3,
      retryDelay: config.retryDelay ?? 1000,
      ...config
    };

    this.logger = config.logger ?? noopLogger;
    this.guardConfigHooks();

    this.retryManager = new RetryManager({
      maxRetries: this.config.maxRetries,
      initialDelay: this.config.retryDelay
    }, this.logger);

    // Note: this.name is set by the subclass after super() returns.
    // The circuit breaker name is updated lazily on first use.
    this.circuitBreaker = new CircuitBreaker('pending', {}, this.logger);
    this.costTracker = new CostTracker({}, undefined, this.logger);

    this.metrics = {
      requestCount: 0,
      successCount: 0,
      errorCount: 0,
      averageLatency: 0,
      totalCost: 0,
      rateLimitHits: 0,
      lastUsed: 0
    };
  }

  /**
   * Abstract method that must be implemented by each provider
   */
  abstract generateResponse(request: LLMRequest): Promise<LLMResponse>;

  /**
   * Abstract method for configuration validation
   */
  abstract validateConfig(): boolean;

  /**
   * Abstract method to get available models
   */
  abstract getModels(): string[];

  /**
   * Abstract method to estimate cost
   */
  abstract estimateCost(request: LLMRequest): number;

  /**
   * Input tokens for `estimateCost`: `LLMRequest.inputTokenCount` when it is a
   * valid count, otherwise message characters divided by four.
   */
  protected estimateCostInputTokens(request: LLMRequest): number {
    if (isValidInputTokenCount(request.inputTokenCount)) return request.inputTokenCount;
    return request.messages.reduce((sum, msg) => sum + Math.ceil(msg.content.length / 4), 0);
  }

  /**
   * Abstract method for health check
   */
  abstract healthCheck(): Promise<boolean>;

  /**
   * Common HTTP request method with timeout and error handling
   */
  protected async makeRequest(
    url: string,
    options: RequestInit = {},
    timeoutMs?: number
  ): Promise<Response> {
    const timeout = timeoutMs || this.config.timeout || 30000;

    const controller = new AbortController();
    let timedOut = false;
    const timeoutId = setTimeout(() => { timedOut = true; controller.abort(); }, timeout);
    // A caller signal composes with, rather than replaces, the header timeout.
    const callerSignal = options.signal;
    const forwardAbort = () => controller.abort(callerSignal?.reason);
    if (callerSignal?.aborted) forwardAbort();
    else callerSignal?.addEventListener('abort', forwardAbort, { once: true });

    try {
      const response = await fetch(url, {
        ...options,
        // Custom metadata headers could otherwise follow a cross-origin redirect.
        // Workers rejects 'error' without a compatibility flag, so redirects are refused below.
        ...(this.cfGatewayActive ? { redirect: 'manual' as const } : {}),
        signal: controller.signal,
        headers: {
          'Content-Type': 'application/json',
          'User-Agent': 'ai-platform/llm-providers',
          ...options.headers
        }
      });

      // The caller's signal stays connected, so it can also stop a slow body.
      clearTimeout(timeoutId);
      // Browsers hide a manual redirect's status behind an 'opaqueredirect' response.
      if (this.cfGatewayActive && ((response.type as string) === 'opaqueredirect'
        || (response.status >= 300 && response.status < 400))) {
        void response.body?.cancel().catch(() => {});
        throw LLMErrorFactory.fromHttpResponse(this.name, response.status, undefined,
          'AI Gateway returned a redirect, which is not followed');
      }
      return response;
    } catch (error) {
      clearTimeout(timeoutId);
      callerSignal?.removeEventListener('abort', forwardAbort);

      if (timedOut || (!callerSignal?.aborted && error instanceof Error && error.name === 'AbortError')) {
        throw new TimeoutError(this.name, `Request timeout after ${timeout}ms`, true);
      }

      throw error;
    }
  }

  /**
   * Execute request with circuit breaker and retry logic
   */
  protected async executeWithResiliency<T>(
    operation: (signal?: AbortSignal) => Promise<T>,
    options?: ProviderExecutionOptions,
    request?: LLMRequest
  ): Promise<T> {
    const signal = request?.signal;
    throwIfAborted(signal, this.name);
    // `stopped` is about the call in flight; an earlier attempt may still be running.
    const aborted = (stopped: boolean) => new RequestAbortedError(this.name, {
      cancelled: stopped && !hasAbandonedCall(request!), reason: signal!.reason,
    });
    const attempt = signal
      ? async () => {
        try {
          return await runAbortable(signal, operation, () => aborted(this.abortStopsCall));
        } catch (error) {
          noteAbandonedCall(request!, error);
          throw error;
        }
      }
      : () => operation();
    const limited = this.config.maxConcurrentCalls !== undefined;
    let slot: (() => void) | undefined;
    let queueTime = 0;
    let attemptQueueTime = 0;
    const takeSlot = async () => {
      const queuedAt = Date.now();
      try {
        slot = await this.limiter.acquire(signal, () => aborted(true));
        if (signal?.aborted) throw aborted(true); // No call was made yet.
      } finally {
        attemptQueueTime = Date.now() - queuedAt;
        queueTime += attemptQueueTime;
      }
    };
    const freeSlot = () => { slot?.(); slot = undefined; };
    // One slot per attempt. The last one is kept until the breaker knows the outcome,
    // so the next call in line sees it.
    const run = !limited ? attempt : async () => {
      attemptQueueTime = 0;
      if (!slot) await takeSlot();
      return attempt();
    };
    const execute = () => this.retryManager.execute(run, 'provider request', result => {
      if (result.willRetry) freeSlot(); // The wait before a retry doesn't hold one.
      try {
        options?.onAttempt?.({
          attempt: result.attempt,
          outcome: result.outcome,
          durationMs: result.durationMs - attemptQueueTime,
          willRetry: result.willRetry,
          response: result.value as LLMResponse | undefined,
          error: result.error,
        });
      } catch {
        // Observability callbacks must not affect provider execution.
      }
      }, signal && {
        signal, error: () => aborted(true),
      });
    const guarded = () => this.config.enableCircuitBreaker === false
      ? execute() : this.getCircuitBreaker().execute(execute);
    if (!limited) return guarded();
    try {
      // Wait before asking the breaker for admission: it may open in the meantime.
      this.assertBreakerNotOpen();
      await takeSlot();
      const result = await guarded();
      this.noteQueueTime(result, queueTime);
      return result;
    } catch (error) {
      this.noteQueueTime(error, queueTime);
      throw error;
    } finally { freeSlot(); }
  }

  /** Checked before waiting for a slot, so an open breaker fails at once and doesn't delay a fallback. */
  private assertBreakerNotOpen(): void {
    if (this.config.enableCircuitBreaker === false) return;
    const breaker = this.getCircuitBreaker();
    if (breaker.primaryTrafficPct() <= 0) breaker.beginExecution(); // Throws its open error.
  }

  private noteQueueTime(settled: unknown, ms: number): void {
    if (settled !== null && typeof settled === 'object') this.queueTimes.set(settled, ms);
  }

  /** How long a call waited for a slot, given its response or error. Not provider latency. */
  protected queueTime(settled: unknown): number {
    return settled !== null && typeof settled === 'object' ? this.queueTimes.get(settled) ?? 0 : 0;
  }

  /** Streaming health settles on drain/error; cancellation is neutral. */
  protected createStream(options: ProviderStreamOptions): ReadableStream<string> {
    let execution: ReturnType<CircuitBreaker['beginExecution']> | undefined;
    let dispatched = false;
    let finished = false;
    let release: (() => void) | undefined;
    let startedAt = Date.now();
    return createProviderStream({
      ...options,
      cancelsCall: this.abortStopsCall,
      bodyTimeoutMs: options.bodyTimeoutMs ?? this.config.streamBodyTimeout,
      admit: this.config.maxConcurrentCalls === undefined ? undefined : async signal => {
        this.assertBreakerNotOpen();
        const slot = await this.limiter.acquire(signal);
        // The stream may have ended between getting the slot and this line.
        if (finished) slot();
        else release = slot;
        startedAt = Date.now();
      },
      open: async signal => {
        if (this.config.enableCircuitBreaker !== false) execution = this.getCircuitBreaker().beginExecution();
        dispatched = true;
        return options.open(signal);
      },
      onFinish: (result, error) => {
        finished = true;
        release?.();
        const outcome = error instanceof RequestAbortedError ? 'cancelled' : result;
        if (outcome === 'success') execution?.success();
        else if (outcome === 'error') execution?.failure(error);
        else execution?.cancel();
        if (dispatched && outcome !== 'cancelled') this.updateMetrics(Date.now() - startedAt,
          outcome === 'success', options.usage()?.cost ?? 0);
        options.onFinish?.(outcome, error);
      },
    });
  }

  /**
   * Update metrics after request
   */
  protected updateMetrics(
    responseTime: number,
    success: boolean,
    cost: number = 0
  ): void {
    const measuredLatency = Math.max(responseTime, 1);

    this.metrics.requestCount++;
    this.metrics.lastUsed = Date.now();

    if (success) {
      this.metrics.successCount++;
    } else {
      this.metrics.errorCount++;
    }

    // Update average latency
    const totalLatency = this.metrics.averageLatency * (this.metrics.requestCount - 1);
    this.metrics.averageLatency = (totalLatency + measuredLatency) / this.metrics.requestCount;

    this.metrics.totalCost += cost;

    // Record to latency histogram for percentile tracking
    (this.config.resilienceContext ?? defaultResilienceContext).latency.record(this.name, measuredLatency);
  }

  /**
   * Get provider metrics
   */
  getMetrics(): ProviderMetrics {
    return { ...this.metrics };
  }

  /**
   * Reset metrics
   */
  resetMetrics(): void {
    this.metrics = {
      requestCount: 0,
      successCount: 0,
      errorCount: 0,
      averageLatency: 0,
      totalCost: 0,
      rateLimitHits: 0,
      lastUsed: 0
    };
  }

  /**
   * Get provider health status
   */
  getHealth(): {
    healthy: boolean;
    circuitBreakerState: string;
    metrics: ProviderMetrics;
    lastError?: number;
  } {
    const circuitState = this.getCircuitBreaker().getState();
    const successRate = this.metrics.requestCount > 0
      ? this.metrics.successCount / this.metrics.requestCount
      : 1;

    return {
      healthy: circuitState.state === 'CLOSED' && successRate > 0.8,
      circuitBreakerState: circuitState.state,
      metrics: this.getMetrics(),
      lastError: circuitState.lastFailure
    };
  }

  /**
   * Update provider configuration
   */
  updateConfig(config: Partial<ProviderConfig>): void {
    assertMaxConcurrentCalls(config.maxConcurrentCalls, this.name);
    this.config = { ...this.config, ...config };
    this.limiter.startWaiting();
    if (config.hooks) this.guardConfigHooks();
  }

  /** Directly constructed adapters get the same hook isolation as the factory (#116). */
  private guardConfigHooks(): void {
    if (!this.config.hooks) return;
    this.config.hooks = guardHooks(this.config.hooks,
      warnOnceHookErrors((message, error) => this.logger.warn(message, error), () => this.name));
  }

  /**
   * Get current configuration (without sensitive data)
   */
  getConfig(): Omit<ProviderConfig, 'apiKey'> {
    const { apiKey, ...safeConfig } = this.config;
    return safeConfig;
  }

  /**
   * Factory planning and adapter execution share the injected account context.
   * Direct providers retain the global context unless one is supplied.
   */
  protected getCircuitBreaker(): CircuitBreaker {
    this.circuitBreaker = (this.config.resilienceContext ?? defaultResilienceContext).circuitBreakers.getBreaker(this.name);
    return this.circuitBreaker;
  }

  /**
   * Common model capability definitions
   */
  protected getModelCapabilities(): Record<string, ModelCapabilities> {
    // Override in subclasses to provide model-specific capabilities
    return {};
  }

  /**
   * Validate request before processing
   */
  protected validateRequest(request: LLMRequest): void {
    if (!request.messages || request.messages.length === 0) {
      throw new ConfigurationError(this.name, 'Request must contain at least one message');
    }

    if (request.maxTokens && request.maxTokens < 1) {
      throw new ConfigurationError(this.name, 'maxTokens must be greater than 0');
    }

    assertInputTokenCount(request.inputTokenCount, this.name);
    requestSignal(request, this.name);

    if (request.temperature && (request.temperature < 0 || request.temperature > 2)) {
      throw new ConfigurationError(this.name, 'temperature must be between 0 and 2');
    }

    if (request.toolChoice && request.toolChoice !== 'none' && !request.tools?.length) {
      throw new ConfigurationError(this.name, 'toolChoice requires at least one tool definition');
    }

    if (request.toolChoice && typeof request.toolChoice === 'object') {
      const selectedName = request.toolChoice.function.name;
      if (!request.tools?.some(tool => tool.function.name === selectedName)) {
        throw new ConfigurationError(
          this.name,
          `toolChoice references unknown tool '${selectedName}'`
        );
      }
    }

    // Validate model if specified
    if (request.model && !this.models.includes(request.model)) {
      throw new ConfigurationError(
        this.name,
        `Model '${request.model}' not supported. Available models: ${this.models.join(', ')}`
      );
    }

    if ((request.images?.length ?? 0) > 0 && this.supportsVision !== true) {
      throw new ConfigurationError(this.name, `${this.name} does not support image input`);
    }

    if (request.images) {
      for (const image of request.images) {
        this.validateImageInput(image);
      }
    }
  }

  protected estimateTextTokens(request: LLMRequest): number {
    return (
      (request.systemPrompt ? Math.ceil(request.systemPrompt.length / 4) : 0) +
      request.messages.reduce((sum, msg) => sum + Math.ceil(msg.content.length / 4), 0)
    );
  }

  protected validateImageInput(image: LLMImageInput): void {
    if (!image.data && !image.url) {
      throw new ConfigurationError(this.name, 'Image input must include data or url');
    }

    if (image.data && !image.mimeType) {
      throw new ConfigurationError(this.name, 'Base64 image input must include mimeType');
    }
  }

  protected withGatewayCacheStatus(response: LLMResponse, httpResponse: Response): LLMResponse {
    if (!this.cfGatewayActive) return response;
    const status = httpResponse.headers?.get('cf-aig-cache-status')?.trim().toUpperCase();
    if (status !== 'HIT' && status !== 'MISS') return response;
    return {
      ...response,
      metadata: { ...response.metadata, aiGatewayCacheStatus: status },
      cache: { ...response.cache, aiGateway: { ...response.cache?.aiGateway, status } },
    };
  }

  protected getAIGatewayHeaders(request?: LLMRequest): Record<string, string> {
    if (!this.cfGatewayActive || !request?.gatewayMetadata) {
      return {};
    }

    const headers = this.getCfGatewayHeaders(request);
    const metadata = {
      ...(request.gatewayMetadata.customMetadata ?? {}),
      ...(request.gatewayMetadata.requestId ? { requestId: request.gatewayMetadata.requestId } : {}),
      ...(request.requestId ? { llmRequestId: request.requestId } : {}),
      ...(request.tenantId ? { tenantId: request.tenantId } : {}),
    };

    if (Object.keys(metadata).length > 0) {
      headers['cf-aig-metadata'] = JSON.stringify(metadata);
    }

    return headers;
  }

  /**
   * Cache controls for the Gateway endpoint. Derived from `request.gatewayMetadata`; each header is
   * only present when its source field is defined.
   */
  protected getCfGatewayHeaders(request?: LLMRequest): Record<string, string> {
    if (!this.cfGatewayActive || !request?.gatewayMetadata) {
      return {};
    }

    const headers: Record<string, string> = {};
    const { cacheTtl, cacheKey, skipCache } = request.gatewayMetadata;

    if (typeof cacheTtl === 'number') {
      headers['cf-aig-cache-ttl'] = String(cacheTtl);
    }
    if (typeof cacheKey === 'string') {
      headers['cf-aig-cache-key'] = cacheKey;
    }
    if (typeof skipCache === 'boolean') {
      headers['cf-aig-skip-cache'] = String(skipCache);
    }

    return headers;
  }

  /**
   * Validate and sanitize tool calls returned by the provider.
   *
   * Ensures each tool call has the required fields (`id`, `type`, `function.name`,
   * `function.arguments`) and that their types are correct. Malformed entries are
   * dropped and logged rather than propagated to the caller.
   *
   * Returns `undefined` when the input is empty or all entries are invalid, so the
   * result can be assigned directly to `response.toolCalls`.
   */
  protected validateToolCalls(toolCalls: ToolCall[] | undefined): ToolCall[] | undefined {
    if (!toolCalls || toolCalls.length === 0) {
      return undefined;
    }

    const valid: ToolCall[] = [];

    for (let i = 0; i < toolCalls.length; i++) {
      const tc = toolCalls[i];

      // Must be an object
      if (tc == null || typeof tc !== 'object') {
        this.logger.warn(`[${this.name}] Dropping tool_call[${i}]: not an object`);
        continue;
      }

      // id — must be a non-empty string
      if (typeof tc.id !== 'string' || tc.id.length === 0) {
        this.logger.warn(`[${this.name}] Dropping tool_call[${i}]: missing or empty id`);
        continue;
      }

      // type — must be 'function'
      if (tc.type !== 'function') {
        this.logger.warn(`[${this.name}] Dropping tool_call[${i}]: invalid type "${String(tc.type)}"`);
        continue;
      }

      // function — must be an object with name and arguments
      if (tc.function == null || typeof tc.function !== 'object') {
        this.logger.warn(`[${this.name}] Dropping tool_call[${i}]: missing function object`);
        continue;
      }

      if (typeof tc.function.name !== 'string' || tc.function.name.length === 0) {
        this.logger.warn(`[${this.name}] Dropping tool_call[${i}]: missing or empty function.name`);
        continue;
      }

      if (typeof tc.function.arguments !== 'string') {
        this.logger.warn(`[${this.name}] Dropping tool_call[${i}]: function.arguments is not a string`);
        continue;
      }

      valid.push({
        id: tc.id,
        type: 'function',
        function: {
          name: tc.function.name,
          arguments: tc.function.arguments,
        },
      });
    }

    return valid.length > 0 ? valid : undefined;
  }

  /**
   * Calculate token usage cost
   */
  protected calculateCost(
    inputTokens: number,
    outputTokens: number,
    model: string
  ): number {
    const capabilities = this.getModelCapabilities()[model];
    if (!capabilities) return 0;

    const inputCost = (inputTokens / 1000) * capabilities.inputTokenCost;
    const outputCost = (outputTokens / 1000) * capabilities.outputTokenCost;

    return inputCost + outputCost;
  }

  protected parseOpenAICompatibleStreamUsage(
    rawUsage: unknown,
    model: string
  ): TokenUsage | undefined {
    if (!rawUsage || typeof rawUsage !== 'object' || Array.isArray(rawUsage)) return undefined;

    const usage = rawUsage as Record<string, unknown>;
    const inputTokens = usage['prompt_tokens'];
    const outputTokens = usage['completion_tokens'];
    const totalTokens = usage['total_tokens'];

    if (
      typeof inputTokens !== 'number' ||
      typeof outputTokens !== 'number' ||
      typeof totalTokens !== 'number'
    ) {
      return undefined;
    }

    const parsed: TokenUsage = {
      inputTokens,
      outputTokens,
      totalTokens,
      cost: this.calculateCost(inputTokens, outputTokens, model),
      costProvenance: this.calculateCost(inputTokens, outputTokens, model) > 0 ? 'catalog_estimate' : 'unknown',
      tokenProvenance: 'provider_reported',
    };

    const details = usage['prompt_tokens_details'];
    if (details && typeof details === 'object' && !Array.isArray(details)) {
      const cachedTokens = (details as Record<string, unknown>)['cached_tokens'];
      if (typeof cachedTokens === 'number') {
        parsed.cachedInputTokens = cachedTokens;
      }
    }

    return parsed;
  }

  /**
   * Common response formatting
   */
  protected buildResponse(
    content: string,
    usage: { inputTokens: number; outputTokens: number },
    model: string,
    responseTime: number,
    metadata?: Record<string, unknown>
  ): LLMResponse {
    const cost = this.calculateCost(usage.inputTokens, usage.outputTokens, model);

    return {
      message: content,
      content,
      usage: {
        inputTokens: usage.inputTokens,
        outputTokens: usage.outputTokens,
        totalTokens: usage.inputTokens + usage.outputTokens,
        cost,
        costProvenance: cost > 0 ? 'catalog_estimate' : 'unknown',
        tokenProvenance: 'provider_reported',
      },
      model,
      provider: this.name,
      responseTime,
      finishReason: 'stop',
      metadata
    };
  }

  /**
   * Log request/response for debugging
   */
  protected logRequest(request: LLMRequest, response?: LLMResponse, error?: Error): void {
    const logData = {
      provider: this.name,
      model: request.model,
      messageCount: request.messages.length,
      requestId: request.requestId,
      tenantId: request.tenantId,
      success: !error,
      responseTime: response?.responseTime,
      usage: response?.usage,
      error: error?.message
    };

    if (error) {
      this.logger.error(`[${this.name}] Request failed:`, logData);
    } else {
      this.logger.debug(`[${this.name}] Request completed:`, logData);
    }
  }
}
