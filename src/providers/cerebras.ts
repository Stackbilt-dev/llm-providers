/**
 * Cerebras Provider
 * Implementation for Cerebras fast inference models (OpenAI-compatible API)
 */

import type { LLMRequest, LLMResponse, CerebrasConfig, ModelCapabilities, ToolCall, TokenUsage, ProviderExecutionOptions } from '../types.js';
import { openAIToolResultContent } from '../utils/tool-results.js';
import { BaseProvider, resolveCfGateway } from './base.js';
import {
  RequestAbortedError,
  LLMErrorFactory,
  AuthenticationError,
  ConfigurationError,
  SchemaDriftError
} from '../errors.js';
import { getProviderDefaultModel } from '../model-catalog.js';
import { validateSchema, type SchemaField } from '../utils/schema-validator.js';
import { readChatFinishReason, readChatStreamEvent } from '../utils/provider-stream.js';
import { joinReasoning } from '../utils/reasoning.js';

// Cerebras serves the OpenAI /chat/completions contract. See groq.ts for the
// rationale on keeping each OpenAI-compat provider's schema as its own
// constant rather than a shared import.
const CEREBRAS_RESPONSE_SCHEMA: SchemaField[] = [
  { path: 'id', type: 'string' },
  { path: 'model', type: 'string' },
  {
    path: 'choices',
    type: 'array',
    items: {
      shape: [
        { path: 'message', type: 'object' },
        { path: 'message.content', type: 'string-or-null', optional: true },
        { path: 'message.reasoning', type: 'string-or-null', optional: true },
        { path: 'message.reasoning_content', type: 'string-or-null', optional: true },
        { path: 'message.thinking_content', type: 'string-or-null', optional: true },
        { path: 'finish_reason', type: 'string' },
        {
          path: 'message.tool_calls',
          type: 'array',
          optional: true,
          items: {
            discriminator: 'type',
            variants: {
              function: [
                { path: 'id', type: 'string' },
                { path: 'function.name', type: 'string' },
                { path: 'function.arguments', type: 'string' },
              ],
            },
          },
        },
      ],
    },
  },
  { path: 'usage', type: 'object' },
  { path: 'usage.prompt_tokens', type: 'number' },
  { path: 'usage.completion_tokens', type: 'number' },
  { path: 'usage.total_tokens', type: 'number' },
];

interface CerebrasMessage {
  role: 'system' | 'user' | 'assistant' | 'tool';
  content: string | null;
  tool_calls?: Array<{ id: string; type: 'function'; function: { name: string; arguments: string } }>;
  tool_call_id?: string;
}

interface CerebrasTool {
  type: 'function';
  function: {
    name: string;
    description: string;
    parameters: Record<string, unknown>;
  };
}

interface CerebrasRequest {
  model: string;
  messages: CerebrasMessage[];
  temperature?: number;
  max_tokens?: number;
  stream?: boolean;
  stream_options?: { include_usage?: boolean };
  tools?: CerebrasTool[];
  tool_choice?: NonNullable<LLMRequest['toolChoice']>;
  seed?: number;
  reasoning_effort?: 'low' | 'medium' | 'high' | 'none';
  reasoning_format?: 'parsed' | 'raw' | 'hidden';
  /** zai-glm-4.7 only: set false to preserve reasoning across turns for better cache hit rates. */
  clear_thinking?: boolean;
  /** Speculative decoding hint. Incompatible with tools. */
  prediction?: string;
  /** Provider-side prompt cache key (128-token blocks). */
  prompt_cache_key?: string;
  response_format?:
    | { type: 'json_object' }
    | { type: 'json_schema'; json_schema: { name: string; schema: Record<string, unknown>; strict?: boolean } };
}

interface CerebrasResponse {
  id: string;
  object: string;
  created: number;
  model: string;
  choices: Array<{
    index: number;
    message: {
      role: string;
      content?: string | null;
      reasoning?: string | null;
      reasoning_content?: string | null;
      thinking_content?: string | null;
      tool_calls?: Array<{
        id: string;
        type: 'function';
        function: { name: string; arguments: string };
      }>;
    };
    finish_reason: 'stop' | 'length' | 'content_filter' | 'tool_calls';
  }>;
  usage: {
    prompt_tokens: number;
    completion_tokens: number;
    total_tokens: number;
    /** Automatic prompt cache hit tokens (128-token blocks, 5m–1h TTL). */
    prompt_tokens_details?: {
      cached_tokens?: number;
    };
  };
  system_fingerprint?: string;
}

// Models that support tool calling
const TOOL_CAPABLE_MODELS = new Set([
  'zai-glm-4.7',
  'qwen-3-235b-a22b-instruct-2507',
  'openai/gpt-oss-120b',
]);

export class CerebrasProvider extends BaseProvider {
  name = 'cerebras';
  models = [
    'llama-3.1-8b',
    'llama-3.3-70b',
    'zai-glm-4.7',
    'qwen-3-235b-a22b-instruct-2507',
    'openai/gpt-oss-120b',
  ];
  supportsStreaming = true;
  supportsTools = true;
  supportsBatching = false;
  supportsVision = false;

  private apiKey: string;
  private baseUrl: string;

  constructor(config: CerebrasConfig) {
    super(config);

    if (!config.apiKey) {
      throw new AuthenticationError('cerebras', 'Cerebras API key is required');
    }

    this.apiKey = config.apiKey;
    const resolved = resolveCfGateway({
      provider: 'cerebras',
      baseUrl: config.baseUrl,
      cfGateway: config.cfGateway,
      suffix: 'cerebras/v1',
      defaultBaseUrl: 'https://api.cerebras.ai/v1',
    });
    this.baseUrl = resolved.resolvedBaseUrl;
    this.cfGatewayActive = resolved.cfGatewayActive;
  }

  async generateResponse(request: LLMRequest, options?: ProviderExecutionOptions): Promise<LLMResponse> {
    this.validateRequest(request);

    const startTime = Date.now();

    try {
      const response = await this.executeWithResiliency(async signal => {
        const cerebrasRequest = this.formatRequest(request);
        const httpResponse = await this.makeCerebrasRequest('/chat/completions', cerebrasRequest, 'POST', request, signal);

        if (!httpResponse.ok) {
          throw await LLMErrorFactory.fromFetchResponse('cerebras', httpResponse);
        }

        const data = await httpResponse.json() as unknown;
        validateSchema('cerebras', data, CEREBRAS_RESPONSE_SCHEMA);
        const formatted = this.formatResponse(data as CerebrasResponse, Date.now() - startTime);
        return this.withGatewayCacheStatus(formatted, httpResponse);
      }, options, request);

      this.updateMetrics(response.responseTime - this.queueTime(response), true, response.usage.cost);
      this.logRequest(request, response);

      return response;
    } catch (error) {
      if (error instanceof RequestAbortedError) throw error;
      const responseTime = Date.now() - startTime;
      this.updateMetrics(responseTime - this.queueTime(error), false);
      this.logRequest(request, undefined, error as Error);
      throw error;
    }
  }

  validateConfig(): boolean {
    return !!(this.apiKey && this.baseUrl);
  }

  getModels(): string[] {
    return [...this.models];
  }

  estimateCost(request: LLMRequest): number {
    const model = request.model || this.getDefaultModel(request);
    const capabilities = this.getModelCapabilities()[model];

    if (!capabilities) return 0;

    const inputTokens = this.estimateCostInputTokens(request);
    const outputTokens = request.maxTokens || 1000;

    return this.calculateCost(inputTokens, outputTokens, model);
  }

  async healthCheck(): Promise<boolean> {
    try {
      const response = await this.makeCerebrasRequest('/models', null, 'GET');
      return response.ok;
    } catch {
      return false;
    }
  }

  protected getModelCapabilities(): Record<string, ModelCapabilities> {
    return {
      'llama-3.1-8b': {
        maxContextLength: 128000,
        supportsStreaming: true,
        supportsTools: false,
        supportsBatching: false,
        inputTokenCost: 0.0001, // $0.10 per 1M tokens
        outputTokenCost: 0.0001, // $0.10 per 1M tokens
        description: 'Llama 3.1 8B - Fast inference on Cerebras'
      },
      'llama-3.3-70b': {
        maxContextLength: 128000,
        supportsStreaming: true,
        supportsTools: false,
        supportsBatching: false,
        inputTokenCost: 0.0006, // $0.60 per 1M tokens
        outputTokenCost: 0.0006, // $0.60 per 1M tokens
        description: 'Llama 3.3 70B - High-quality fast inference on Cerebras'
      },
      'zai-glm-4.7': {
        maxContextLength: 131072,
        supportsStreaming: true,
        supportsTools: true,
        supportsBatching: false,
        supportsPromptCache: true,
        inputTokenCost: 0.00225, // $2.25 per 1M tokens
        outputTokenCost: 0.00275, // $2.75 per 1M tokens
        description: 'ZAI-GLM 4.7 355B - Reasoning mode, tool calling, predicted outputs (Preview)'
      },
      'qwen-3-235b-a22b-instruct-2507': {
        maxContextLength: 131072,
        supportsStreaming: true,
        supportsTools: true,
        supportsBatching: false,
        supportsPromptCache: true,
        inputTokenCost: 0.0006, // $0.60 per 1M tokens
        outputTokenCost: 0.0012, // $1.20 per 1M tokens
        description: 'Qwen 3 235B MoE (22B active) - Tool calling, structured outputs (deprecated 2026-05-27)'
      },
      'openai/gpt-oss-120b': {
        maxContextLength: 128000,
        supportsStreaming: true,
        supportsTools: true,
        supportsBatching: false,
        supportsPromptCache: true,
        // Unverified estimate: Cerebras publishes no per-token prices (cerebras.ai/pricing, 2026-10-15).
        // Mirrored from Groq; treat as a placeholder, not a billed rate (#112).
        inputTokenCost: 0.00015,
        outputTokenCost: 0.0006,
        description: 'GPT-OSS 120B on Cerebras — tool calling, predicted outputs'
      }
    };
  }

  /**
   * Stream response support (OpenAI-compatible SSE format)
   */
  async streamResponse(request: LLMRequest): Promise<ReadableStream<string>> {
    this.validateRequest(request);
    const body = {
      ...this.formatRequest(request), stream: true,
      stream_options: { include_usage: true }
    };
    let finalUsage: TokenUsage | undefined;
    return this.createStream({
      provider: this.name,
      timeoutMs: this.config.timeout,
      signal: request.signal,
      open: async signal => {
        const response = await this.makeCerebrasRequest('/chat/completions', body, 'POST', request, signal);
        if (!response.ok) throw await LLMErrorFactory.fromFetchResponse(this.name, response);
        if (!response.body) throw new Error('No response body');
        return response.body;
      },
      event: value => {
        if (value && typeof value === 'object' && !Array.isArray(value)) {
          const usage = this.parseOpenAICompatibleStreamUsage((value as Record<string, unknown>).usage, body.model);
          if (usage) finalUsage = usage;
        }
        return { ...readChatStreamEvent(this.name, value), finishReason: readChatFinishReason(value) };
      },
      usage: () => finalUsage,
      onError: error => {
        if (error instanceof SchemaDriftError) this.config.hooks?.onSchemaDrift?.({
          provider: this.name, model: request.model, requestId: request.requestId,
          path: error.path, expected: error.expected, actual: error.actual, timestamp: Date.now(),
        });
      },
    });
  }

  private async makeCerebrasRequest(
    endpoint: string,
    body: CerebrasRequest | null,
    method: string = 'POST',
    request?: LLMRequest,
    signal?: AbortSignal
  ): Promise<Response> {
    const headers: Record<string, string> = {
      'Authorization': `Bearer ${this.apiKey}`,
      'Content-Type': 'application/json',
      ...this.getAIGatewayHeaders(request)
    };

    const options: RequestInit = {
      method,
      signal,
      headers
    };

    if (body && method !== 'GET') {
      options.body = JSON.stringify(body);
    }

    return this.makeRequest(`${this.baseUrl}${endpoint}`, options);
  }

  private formatRequest(request: LLMRequest): CerebrasRequest {
    const messages: CerebrasMessage[] = [];
    const model = request.model || this.getDefaultModel(request);
    const usesTools =
      (request.tools?.length ?? 0) > 0 ||
      request.messages.some(message =>
        (message.toolCalls?.length ?? 0) > 0 || (message.toolResults?.length ?? 0) > 0
      );
    const jsonMode = request.response_format?.type === 'json_object';
    const jsonInstruction = '\n\nYou must respond with valid JSON only. No markdown fences, no commentary, no text outside the JSON.';

    if (usesTools && !TOOL_CAPABLE_MODELS.has(model)) {
      throw new ConfigurationError(
        this.name,
        `Model '${model}' does not support tool calling on Cerebras`
      );
    }

    if (request.prediction && usesTools) {
      throw new ConfigurationError(
        this.name,
        'Predicted outputs are incompatible with tool use on Cerebras'
      );
    }

    if (request.systemPrompt) {
      messages.push({
        role: 'system',
        content: jsonMode ? request.systemPrompt + jsonInstruction : request.systemPrompt
      });
    } else if (jsonMode) {
      messages.push({
        role: 'system',
        content: jsonInstruction.trimStart()
      });
    }

    for (const message of request.messages) {
      if (message.role === 'system' && request.systemPrompt) {
        continue;
      }

      const msg: CerebrasMessage = {
        role: message.role,
        content: message.content
      };

      // Carry tool calls/results for multi-turn tool conversations
      if (message.toolCalls) {
        msg.tool_calls = message.toolCalls.map(tc => ({
          id: tc.id,
          type: 'function' as const,
          function: { name: tc.function.name, arguments: tc.function.arguments }
        }));
      }
      if (message.toolResults) {
        // Tool results come as separate messages in OpenAI format
        for (const tr of message.toolResults) {
          messages.push({ role: 'tool', content: openAIToolResultContent(tr), tool_call_id: tr.id });
        }
        continue; // Don't push the original message — tool results replace it
      }

      messages.push(msg);
    }

    const result: CerebrasRequest = {
      model,
      messages,
      temperature: request.temperature,
      max_tokens: request.maxTokens,
      stream: request.stream,
      seed: request.seed
    };

    // Add tools if provided. Unsupported tool models are rejected above.
    if (request.tools && request.tools.length > 0) {
      result.tools = request.tools.map(t => ({
        type: 'function',
        function: {
          name: t.function.name,
          description: t.function.description,
          parameters: t.function.parameters as Record<string, unknown>,
        }
      }));
      if (request.toolChoice) {
        result.tool_choice = request.toolChoice;
      }
    }

    // Forward reasoning params
    if (request.reasoning) {
      if (request.reasoning.effort !== undefined) result.reasoning_effort = request.reasoning.effort;
      if (request.reasoning.format !== undefined) result.reasoning_format = request.reasoning.format;
      if (request.reasoning.clearThinking !== undefined) result.clear_thinking = request.reasoning.clearThinking;
    }

    // Forward predicted outputs
    if (request.prediction) result.prediction = request.prediction;

    // Forward provider prompt cache key
    if (request.cache?.key) result.prompt_cache_key = request.cache.key;

    // Native json_schema forwarding (json_object uses system-prompt injection above)
    const rf = request.response_format;
    if (rf?.type === 'json_schema') {
      result.response_format = rf;
    }

    return result;
  }

  private formatResponse(
    data: CerebrasResponse,
    responseTime: number
  ): LLMResponse {
    const choice = data.choices[0];
    if (!choice) {
      throw new SchemaDriftError('cerebras', 'choices[0]', 'object', 'undefined');
    }

    const content = choice.message.content || '';
    const reasoning = joinReasoning([
      choice.message.thinking_content,
      choice.message.reasoning_content,
      choice.message.reasoning,
    ]);
    const usage: TokenUsage = {
      inputTokens: data.usage.prompt_tokens,
      outputTokens: data.usage.completion_tokens,
      totalTokens: data.usage.total_tokens,
      cost: this.calculateCost(
        data.usage.prompt_tokens,
        data.usage.completion_tokens,
        data.model
      ),
      costProvenance: 'catalog_estimate',
      tokenProvenance: 'provider_reported',
    };
    const cachedTokens = data.usage.prompt_tokens_details?.cached_tokens;
    if (typeof cachedTokens === 'number') {
      usage.cachedInputTokens = cachedTokens;
    }

    // Extract tool calls if present (validated at provider boundary).
    // See groq.ts for the rationale on filtering unknown `type` variants
    // before dereferencing `tc.function` — keeps forward-compat discriminator
    // skips from becoming bare TypeErrors.
    let toolCalls: ToolCall[] | undefined;
    const functionCalls = choice.message.tool_calls?.filter(tc => tc.type === 'function');
    if (functionCalls && functionCalls.length > 0) {
      const raw: ToolCall[] = functionCalls.map(tc => ({
        id: tc.id,
        type: 'function' as const,
        function: { name: tc.function.name, arguments: tc.function.arguments }
      }));
      toolCalls = this.validateToolCalls(raw);
    }

    return {
      id: data.id,
      reasoning,
      message: content,
      content,
      usage,
      model: data.model,
      provider: this.name,
      responseTime,
      finishReason: choice.finish_reason,
      toolCalls,
      metadata: {
        systemFingerprint: data.system_fingerprint,
        created: data.created,
        ...(reasoning ? { reasoning } : {})
      }
    };
  }

  private getDefaultModel(request: LLMRequest): string {
    return getProviderDefaultModel('cerebras', request);
  }
}
