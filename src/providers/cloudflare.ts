/**
 * Cloudflare AI Provider
 * Implementation for Cloudflare Workers AI with cost optimization
 */

import type {
  LLMRequest,
  LLMResponse,
  LLMImageInput,
  CloudflareConfig,
  CloudflareAIGatewayOptions,
  CacheObservability,
  ModelCapabilities,
  TokenUsage,
  ProviderExecutionOptions,
  ToolCall
} from '../types.js';
import { BaseProvider } from './base.js';
import {
  RequestAbortedError,
  ConfigurationError,
  InvalidRequestError,
  ReasoningEffortUnsupportedError,
  ModelNotFoundError,
  SchemaDriftError,
  StructuredOutputUnsupportedError,
  TimeoutError
} from '../errors.js';
import { mapWorkersAIError } from './cloudflare-errors.js';
import { estimateRequestInputTokens, getProviderDefaultModel } from '../model-catalog.js';
import { copyWithFields } from '../utils/request-scope.js';
import { cloudflareStructuredOutputFormat } from './cloudflare-structured-output.js';
import { validateSchema, type SchemaField } from '../utils/schema-validator.js';
import { anthropicFinishReason, readChatFinishReason, readChatStreamEvent } from '../utils/provider-stream.js';
import { extractThinkBlocks, joinReasoning, lengthCauseFor } from '../utils/reasoning.js';
import {
  assertCloudflareDefaultMaxTokens,
  cloudflareOutputLimits,
  SMALL_DEFAULT_MAX_TOKENS,
  LLAMA_VISION_RAW_MAX_TOKENS,
  LLAMA_VISION_RAW_MODELS,
} from './cloudflare-output-limits.js';
import { isValidInputTokenCount } from '../utils/input-token-count.js';
import { reportAbandonedCall } from '../utils/abort.js';
import {
  cloudflareReasoningEffortCapability,
  resolveCloudflareReasoningEffort,
  type ResolvedCloudflareReasoning,
} from './cloudflare-reasoning.js';

/**
 * Minimum structural fields the Cloudflare Workers AI parser reads.
 * All fields are optional because Workers AI returns different shapes
 * depending on the model and endpoint (chat/completion/vision).
 * Validates type correctness when a field IS present, without requiring
 * any particular shape.
 */
const CLOUDFLARE_RESPONSE_SCHEMA: SchemaField[] = [
  // Text-generation models may return structured/JSON-mode output as a native
  // JSON value here rather than a serialized string (notably Qwen Coder).
  { path: 'response', type: 'json-value', optional: true },
  { path: 'id', type: 'string', optional: true },
  { path: 'model', type: 'string', optional: true },
  { path: 'output_text', type: 'string', optional: true },
  {
    path: 'choices',
    type: 'array',
    optional: true,
    items: {
      shape: [
        { path: 'message', type: 'object' },
        { path: 'message.content', type: 'string-or-null', optional: true },
        { path: 'message.reasoning', type: 'string-or-null', optional: true },
        { path: 'message.reasoning_content', type: 'string-or-null', optional: true },
      ]
    }
  },
  { path: 'output', type: 'array', optional: true },
  // Anthropic-via-CF format: top-level content array and stop_reason
  { path: 'content', type: 'array', optional: true },
  { path: 'stop_reason', type: 'string', optional: true },
  { path: 'usage', type: 'object', optional: true },
];

interface CloudflareContentPart {
  type: 'text' | 'image_url';
  text?: string;
  image_url?: { url: string };
}

interface CloudflareMessage {
  role: 'system' | 'user' | 'assistant' | 'tool';
  content: string | null | CloudflareContentPart[];
  tool_calls?: ToolCall[];
  tool_call_id?: string;
}

interface CloudflareRequest {
  messages: CloudflareMessage[];
  temperature?: number;
  max_tokens?: number;
  stream?: boolean;
  tools?: LLMRequest['tools'];
  tool_choice?: LLMRequest['toolChoice'];
  /** LoRA adapter name or UUID (Workers AI fine-tune). Forwarded as-is to ai.run(). */
  lora?: string;
  top_p?: number;
  frequency_penalty?: number;
  /** Native reasoning level; values differ per model (see cloudflare-reasoning.ts). */
  reasoning_effort?: string;
  /** Chat-template flags (e.g. Nemotron's enable_thinking / low_effort). */
  chat_template_kwargs?: Record<string, boolean>;
  response_format?:
    | { type: 'json_schema'; json_schema: Record<string, unknown> }
    | { type: 'json_object' };
  /** Anthropic-format models served via the CF binding use a top-level system field. */
  system?: string;
}

interface CloudflareRunOptions {
  gateway?: CloudflareAIGatewayOptions;
  extraHeaders?: Record<string, string>;
  signal?: AbortSignal;
}

/** Workers AI returns various response shapes depending on the model. */
interface WorkersAIToolCall {
  id?: string;
  type?: string;
  function?: { name?: string; arguments?: string | Record<string, unknown> };
}

interface WorkersAIChoice {
  index?: number;
  message?: {
    role?: string;
    content?: string | null | Array<{ type?: string; text?: string }>;
    reasoning?: string | null;
    reasoning_content?: string | null;
    tool_calls?: WorkersAIToolCall[];
  };
  finish_reason?: string;
}

interface WorkersAIOutputItem {
  type?: string;
  text?: string;
  name?: string;
  call_id?: string;
  id?: string;
  arguments?: string | Record<string, unknown>;
  content?: Array<{ type?: string; text?: string }>;
}

interface WorkersAIUsage {
  prompt_tokens?: number;
  input_tokens?: number;
  completion_tokens?: number;
  output_tokens?: number;
  total_tokens?: number;
  cached_tokens?: number;
  prompt_tokens_details?: { cached_tokens?: number };
  input_tokens_details?: { cached_tokens?: number };
  completion_tokens_details?: { reasoning_tokens?: unknown };
  output_tokens_details?: { reasoning_tokens?: unknown };
}

type WorkersAIJsonValue =
  | string
  | number
  | boolean
  | null
  | WorkersAIJsonValue[]
  | { [key: string]: WorkersAIJsonValue };

interface WorkersAIResult {
  response?: WorkersAIJsonValue;
  id?: string;
  model?: string;
  choices?: WorkersAIChoice[];
  output?: WorkersAIOutputItem[];
  output_text?: string;
  usage?: WorkersAIUsage;
  result?: WorkersAIResult; // wrapped responses
  // Anthropic-via-CF format fields
  content?: Array<{ type?: string; text?: string }> | string;
  stop_reason?: string;
  type?: string;
  role?: string;
}

// Cloudflare-managed third-party models that use the Anthropic messages API format
// rather than the standard Workers AI chat format. These expect { messages, system?,
// max_tokens } and return { id, type, role, content[], stop_reason, usage }.
const ANTHROPIC_VIA_CF_MODELS = new Set([
  'anthropic/claude-opus-4.8',
]);

export class CloudflareProvider extends BaseProvider {
  name = 'cloudflare';
  models = [
    '@cf/meta/llama-3.1-8b-instruct',
    '@cf/meta/llama-3.1-70b-instruct',
    '@cf/meta/llama-3-8b-instruct',
    '@cf/meta/llama-2-7b-chat-int8',
    '@cf/microsoft/phi-2',
    '@cf/mistral/mistral-7b-instruct-v0.1',
    '@cf/openchat/openchat-3.5-0106',
    '@cf/openai/gpt-oss-120b',
    '@cf/moonshotai/kimi-k2.6',
    '@cf/zai-org/glm-4.7-flash',
    '@cf/zai-org/glm-5.2',
    '@cf/zai-org/glm-5.3',
    '@cf/zai-org/glm-5.3-flash',
    'deepseek/deepseek-v4-pro',
    '@cf/deepseek-ai/deepseek-v4-flash-0731',
    '@cf/deepseek-ai/deepseek-v4.1-flash-1017',
    '@cf/deepseek-ai/deepseek-v4-pro-0813',
    '@cf/tinyllama/tinyllama-1.1b-chat-v1.0',
    '@cf/qwen/qwen1.5-0.5b-chat',
    '@cf/qwen/qwen1.5-1.8b-chat',
    '@cf/qwen/qwen1.5-14b-chat-awq',
    '@cf/qwen/qwen1.5-7b-chat-awq',
    '@cf/google/gemma-4-26b-a4b-it',
    '@cf/meta/llama-3.3-70b-instruct-fp8-fast',
    '@cf/meta/llama-3.2-1b-instruct',
    '@cf/meta/llama-3.2-3b-instruct',
    '@cf/openai/gpt-oss-20b',
    '@cf/qwen/qwen2.5-coder-32b-instruct',
    '@cf/qwen/qwen3-30b-a3b-fp8',
    '@cf/qwen/qwen3.8-27b',
    '@cf/mistralai/mistral-small-3.1-24b-instruct',
    '@cf/moonshotai/kimi-k2.7-code',
    '@cf/meta/llama-4-scout-17b-16e-instruct',
    '@cf/meta/llama-3.2-11b-vision-instruct',
    '@cf/nvidia/nemotron-3-120b-a12b',
    '@cf/deepseek-ai/deepseek-r1-distill-qwen-32b',
    '@cf/qwen/qwq-32b',
    '@cf/meta/llama-3.1-8b-instruct-fp8',
    '@cf/ibm-granite/granite-4.0-h-micro',
    '@cf/aisingapore/gemma-sea-lion-v4-27b-it',
    'anthropic/claude-opus-4.8',
  ];
  supportsStreaming = true;
  supportsTools = true;
  supportsBatching = true;
  supportsVision = true;
  // The binding takes a signal, but Cloudflare doesn't document that it stops the run.
  protected readonly abortStopsCall = false;

  private ai: Ai;
  private accountId?: string;
  private gateway?: CloudflareAIGatewayOptions;
  private defaultMaxTokens?: number;
  /** Models already warned about a small default output limit. */
  private warnedSmallDefaultOutput = new Set<string>();

  constructor(config: CloudflareConfig) {
    super(config);

    if (!config.ai) {
      throw new ConfigurationError('cloudflare', 'Cloudflare AI binding is required');
    }

    this.ai = config.ai;
    this.accountId = config.accountId;
    this.gateway = config.gateway;
    assertCloudflareDefaultMaxTokens(config.defaultMaxTokens);
    this.defaultMaxTokens = config.defaultMaxTokens;
  }

  async generateResponse(request: LLMRequest, options?: ProviderExecutionOptions): Promise<LLMResponse> {
    this.validateRequest(request);

    const startTime = Date.now();

    try {
      const response = await this.executeWithResiliency(async signal => {
        const model = request.model || this.getRecommendedModel(request);

        if (!this.models.includes(model)) {
          throw new ModelNotFoundError('cloudflare', model);
        }

        // llama-3.2-11b vision requires the raw Workers AI binding format.
        // The chat/image_url path returns null content via the binding.
        if (LLAMA_VISION_RAW_MODELS.has(model) && (request.images?.length ?? 0) > 0) {
          this.resolveReasoningEffort(request, model);
          const result = await this.runLlamaVisionRaw(request, model, signal);
          return this.formatResponse(result as WorkersAIResult, model, request, Date.now() - startTime);
        }

        const cloudflareRequest = this.formatRequest(request, model);
        const result = await this.runModel(model, cloudflareRequest, request, { signal });

        return this.formatResponse(result as WorkersAIResult, model, request, Date.now() - startTime);
      }, options, request);

      this.updateMetrics(response.responseTime - this.queueTime(response), true, response.usage?.cost || 0);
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
    return !!(this.ai);
  }

  getModels(): string[] {
    return [...this.models];
  }

  estimateCost(request: LLMRequest): number {
    // Estimate metered Workers AI inference from the model catalog rates.
    const model = request.model || this.getRecommendedModel(request);
    const capabilities = this.getModelCapabilities()[model];

    if (!capabilities) return 0;

    const inputTokens = this.estimateCostInputTokens(request);
    const outputTokens = request.maxTokens || this.defaultMaxTokens || 1000;

    return this.calculateCost(inputTokens, outputTokens, model);
  }

  async healthCheck(): Promise<boolean> {
    try {
      const testRequest: CloudflareRequest = {
        messages: [{ role: 'user', content: 'Hi' }],
        max_tokens: 1
      };

      // eslint-disable-next-line @typescript-eslint/no-explicit-any -- Ai.run() requires branded model types
      await (this.ai as { run(model: string, input: unknown): Promise<unknown> }).run(
        this.getRecommendedModel({ messages: [{ role: 'user', content: 'Hi' }], maxTokens: 1 }),
        testRequest
      );
      return true;
    } catch {
      return false;
    }
  }

  protected getModelCapabilities(): Record<string, ModelCapabilities> {
    const capabilities = this.getBaseModelCapabilities();
    for (const [model, entry] of Object.entries(capabilities)) {
      const reasoningEffort = cloudflareReasoningEffortCapability(model);
      capabilities[model] = {
        ...entry,
        ...(reasoningEffort ? { reasoningEffort } : {}),
        ...cloudflareOutputLimits(model),
        supportsStructuredOutput: !!cloudflareStructuredOutputFormat(model),
      };
    }
    return capabilities;
  }

  private getBaseModelCapabilities(): Record<string, ModelCapabilities> {
    return {
      '@cf/meta/llama-3.1-8b-instruct': {
        maxContextLength: 8192,
        supportsStreaming: true,
        supportsTools: false,
        supportsBatching: true,
        inputTokenCost: 0.000282, // $0.282/MTok (Cloudflare pricing page, 2026-10-09)
        outputTokenCost: 0.000827, // $0.827/MTok
        description: 'LLaMA 3.1 8B - Fast and efficient'
      },
      '@cf/meta/llama-3.1-70b-instruct': {
        maxContextLength: 8192,
        supportsStreaming: true,
        supportsTools: false,
        supportsBatching: true,
        // Unverified: not on Cloudflare's pricing page as of 2026-10-09 (#112).
        inputTokenCost: 0.0000005,
        outputTokenCost: 0.0000005,
        description: 'LLaMA 3.1 70B - High performance'
      },
      '@cf/meta/llama-3-8b-instruct': {
        maxContextLength: 8192,
        supportsStreaming: true,
        supportsTools: false,
        supportsBatching: true,
        inputTokenCost: 0.000282, // $0.282/MTok (Cloudflare pricing page, 2026-10-09)
        outputTokenCost: 0.000827, // $0.827/MTok
        description: 'LLaMA 3 8B - Reliable performance'
      },
      '@cf/meta/llama-2-7b-chat-int8': {
        maxContextLength: 4096,
        supportsStreaming: true,
        supportsTools: false,
        supportsBatching: true,
        // Unverified: not on Cloudflare's pricing page as of 2026-10-09 (#112).
        inputTokenCost: 0.00000005,
        outputTokenCost: 0.00000005,
        description: 'LLaMA 2 7B - Quantized for speed'
      },
      '@cf/microsoft/phi-2': {
        maxContextLength: 2048,
        supportsStreaming: true,
        supportsTools: false,
        supportsBatching: true,
        // Unverified: not on Cloudflare's pricing page as of 2026-10-09 (#112).
        inputTokenCost: 0.00000002,
        outputTokenCost: 0.00000002,
        description: 'Phi-2 - Small but capable'
      },
      '@cf/mistral/mistral-7b-instruct-v0.1': {
        maxContextLength: 8192,
        supportsStreaming: true,
        supportsTools: false,
        supportsBatching: true,
        inputTokenCost: 0.00011, // $0.110/MTok (Cloudflare pricing page, 2026-10-09)
        outputTokenCost: 0.00019, // $0.190/MTok
        description: 'Mistral 7B - Balanced performance'
      },
      '@cf/openchat/openchat-3.5-0106': {
        maxContextLength: 8192,
        supportsStreaming: true,
        supportsTools: false,
        supportsBatching: true,
        // Unverified: not on Cloudflare's pricing page as of 2026-10-09 (#112).
        inputTokenCost: 0.0000001,
        outputTokenCost: 0.0000001,
        description: 'OpenChat 3.5 - Conversation optimized'
      },
      '@cf/openai/gpt-oss-120b': {
        maxContextLength: 128000,
        supportsStreaming: true,
        supportsTools: true,
        toolCalling: true,
        supportsBatching: true,
        inputTokenCost: 0.00035,  // $0.35/MTok; capability costs are per 1K tokens
        outputTokenCost: 0.00075, // $0.75/MTok
        description: 'GPT-OSS 120B - OpenAI-format tool calling on Workers AI'
      },
      '@cf/moonshotai/kimi-k2.6': {
        maxContextLength: 262144,
        supportsStreaming: true,
        supportsTools: true,
        toolCalling: true,
        supportsVision: true,
        supportsBatching: true,
        inputTokenCost: 0.00095,
        outputTokenCost: 0.004,
        description: 'Kimi K2.6 — multi-turn tools, vision, structured outputs, 262K context'
      },
      '@cf/zai-org/glm-4.7-flash': {
        maxContextLength: 131072,
        supportsStreaming: true,
        supportsTools: true,
        toolCalling: true,
        supportsBatching: true,
        inputTokenCost: 0.0000605,
        outputTokenCost: 0.0004,
        thinkingModel: true,
        description: 'GLM-4.7-Flash — chain-of-thought reasoning model; outputs thinking traces, not suitable for direct-response routing'
      },
      '@cf/zai-org/glm-5.2': {
        maxContextLength: 262144,
        supportsStreaming: true,
        supportsTools: true,
        toolCalling: true,
        supportsBatching: true,
        inputTokenCost: 0.0014,
        outputTokenCost: 0.0044,
        description: 'GLM-5.2 — Z.ai flagship agentic coder; 262K ctx, direct-response (not CoT), function calling'
      },
      '@cf/zai-org/glm-5.3': {
        maxContextLength: 1048576,
        supportsStreaming: true,
        supportsTools: true,
        toolCalling: true,
        supportsBatching: true,
        inputTokenCost: 0.0014,
        outputTokenCost: 0.0044,
        description: 'GLM-5.3 — Z.ai flagship agentic coding model; 1M context, reasoning, function calling, and structured output'
      },
      '@cf/zai-org/glm-5.3-flash': {
        maxContextLength: 1048576,
        supportsStreaming: true,
        supportsTools: true,
        toolCalling: true,
        supportsVision: true,
        supportsBatching: true,
        inputTokenCost: 0.00015,
        outputTokenCost: 0.0005,
        description: 'GLM-5.3 Flash — multimodal 320B/18B-active MoE; 1M context, reasoning, function calling, and vision'
      },
      'deepseek/deepseek-v4-pro': {
        maxContextLength: 131072,
        supportsStreaming: true,
        supportsTools: false,
        supportsBatching: true,
        inputTokenCost: 0.00174,
        outputTokenCost: 0.00348,
        description: 'DeepSeek V4 Pro via the AI Gateway unified catalog (served by Fireworks; not a Workers AI model)'
      },
      '@cf/deepseek-ai/deepseek-v4-flash-0731': {
        maxContextLength: 1048576,
        supportsStreaming: true,
        supportsTools: true,
        toolCalling: true,
        supportsBatching: true,
        inputTokenCost: 0.00044,
        outputTokenCost: 0.00132,
        description: 'DeepSeek V4 Flash 0731 — fast Cloudflare-hosted reasoning and agentic model with 1.31M context'
      },
      '@cf/deepseek-ai/deepseek-v4.1-flash-1017': {
        maxContextLength: 1048576,
        supportsStreaming: true,
        supportsTools: true,
        toolCalling: true,
        supportsBatching: true,
        inputTokenCost: 0.0003,
        outputTokenCost: 0.0012,
        description: 'DeepSeek V4.1 Flash 1017 — Cloudflare-hosted reasoning and agentic model with 1M context'
      },
      '@cf/deepseek-ai/deepseek-v4-pro-0813': {
        maxContextLength: 1048576,
        supportsStreaming: true,
        supportsTools: true,
        toolCalling: true,
        supportsBatching: true,
        inputTokenCost: 0.00132,
        outputTokenCost: 0.00396,
        description: 'DeepSeek V4 Pro 0813 — Cloudflare-hosted long-horizon reasoning and agentic model with 1M context'
      },
      '@cf/tinyllama/tinyllama-1.1b-chat-v1.0': {
        maxContextLength: 2048,
        supportsStreaming: true,
        supportsTools: false,
        supportsBatching: true,
        inputTokenCost: 0.00000001,
        outputTokenCost: 0.00000001,
        description: 'TinyLlama - Ultra fast and lightweight'
      },
      '@cf/qwen/qwen1.5-0.5b-chat': {
        maxContextLength: 2048,
        supportsStreaming: true,
        supportsTools: false,
        supportsBatching: true,
        inputTokenCost: 0.00000001,
        outputTokenCost: 0.00000001,
        description: 'Qwen 1.5 0.5B - Compact and efficient'
      },
      '@cf/qwen/qwen1.5-1.8b-chat': {
        maxContextLength: 4096,
        supportsStreaming: true,
        supportsTools: false,
        supportsBatching: true,
        inputTokenCost: 0.00000002,
        outputTokenCost: 0.00000002,
        description: 'Qwen 1.5 1.8B - Good balance'
      },
      '@cf/qwen/qwen1.5-14b-chat-awq': {
        maxContextLength: 8192,
        supportsStreaming: true,
        supportsTools: false,
        supportsBatching: true,
        inputTokenCost: 0.0000002,
        outputTokenCost: 0.0000002,
        description: 'Qwen 1.5 14B - High capability'
      },
      '@cf/qwen/qwen1.5-7b-chat-awq': {
        maxContextLength: 8192,
        supportsStreaming: true,
        supportsTools: false,
        supportsBatching: true,
        inputTokenCost: 0.0000001,
        outputTokenCost: 0.0000001,
        description: 'Qwen 1.5 7B - Optimized performance'
      },
      '@cf/google/gemma-4-26b-a4b-it': {
        maxContextLength: 256000,
        supportsStreaming: true,
        supportsTools: true,
        toolCalling: true,
        supportsVision: true,
        supportsBatching: true,
        inputTokenCost: 0.0000001,
        outputTokenCost: 0.0000003,
        description: 'Gemma 4 26B — vision + tools + reasoning, 256K context'
      },
      '@cf/meta/llama-4-scout-17b-16e-instruct': {
        maxContextLength: 131000,
        supportsStreaming: true,
        supportsTools: true,
        toolCalling: true,
        supportsVision: true,
        supportsBatching: true,
        inputTokenCost: 0.00027,
        outputTokenCost: 0.00085,
        description: 'Llama 4 Scout 17B — natively multimodal, tool calling'
      },
      '@cf/meta/llama-3.2-11b-vision-instruct': {
        maxContextLength: 128000,
        supportsStreaming: true,
        supportsTools: false,
        supportsVision: true,
        supportsBatching: true,
        inputTokenCost: 0.0000485,
        outputTokenCost: 0.000676,
        description: 'Llama 3.2 11B Vision — image understanding'
      },
      '@cf/meta/llama-3.3-70b-instruct-fp8-fast': {
        maxContextLength: 24000,
        supportsStreaming: true,
        supportsTools: true,
        toolCalling: true,
        supportsBatching: true,
        inputTokenCost: 0.000293,
        outputTokenCost: 0.002253,
        description: 'Llama 3.3 70B FP8 Fast — best quality/cost on Workers AI, primary COST_EFFECTIVE choice'
      },
      '@cf/openai/gpt-oss-20b': {
        maxContextLength: 131072,
        supportsStreaming: true,
        supportsTools: true,
        toolCalling: true,
        supportsBatching: true,
        inputTokenCost: 0.0002,
        outputTokenCost: 0.0003,
        description: 'GPT-OSS 20B — lightweight tool-calling model'
      },
      '@cf/qwen/qwen2.5-coder-32b-instruct': {
        maxContextLength: 32768,
        supportsStreaming: true,
        supportsTools: false,
        supportsBatching: true,
        inputTokenCost: 0.00066,
        outputTokenCost: 0.001,
        description: 'Qwen 2.5 Coder 32B — purpose-built for code generation'
      },
      '@cf/mistralai/mistral-small-3.1-24b-instruct': {
        maxContextLength: 131072,
        supportsStreaming: true,
        supportsTools: true,
        toolCalling: true,
        supportsVision: true,
        supportsBatching: true,
        inputTokenCost: 0.000351,
        outputTokenCost: 0.000555,
        description: 'Mistral Small 3.1 24B — vision + tool-calling, strong balanced model'
      },
      '@cf/qwen/qwen3-30b-a3b-fp8': {
        maxContextLength: 32768,
        supportsStreaming: true,
        supportsTools: true,
        toolCalling: true,
        supportsBatching: false,
        inputTokenCost: 0.0000509,
        outputTokenCost: 0.000335,
        description: 'Qwen3 30B FP8 — state-of-the-art Qwen3 generation'
      },
      '@cf/qwen/qwen3.8-27b': {
        maxContextLength: 262144,
        supportsStreaming: true,
        supportsTools: true,
        toolCalling: true,
        supportsVision: true,
        supportsBatching: false,
        inputTokenCost: 0.00045,
        outputTokenCost: 0.0032,
        description: 'Qwen 3.8 27B — vision-language model for reasoning and multi-turn function calling with 262K context'
      },
      '@cf/meta/llama-3.2-1b-instruct': {
        maxContextLength: 60000,
        supportsStreaming: true,
        supportsTools: false,
        supportsBatching: true,
        inputTokenCost: 0.000027,
        outputTokenCost: 0.000201,
        description: 'Llama 3.2 1B — ultra-cheap tiny model'
      },
      '@cf/meta/llama-3.2-3b-instruct': {
        maxContextLength: 80000,
        supportsStreaming: true,
        supportsTools: false,
        supportsBatching: true,
        inputTokenCost: 0.0000509,
        outputTokenCost: 0.000335,
        description: 'Llama 3.2 3B — cheap small model'
      },
      '@cf/moonshotai/kimi-k2.7-code': {
        maxContextLength: 262144,
        supportsVision: true,
        supportsStreaming: true,
        supportsTools: true,
        toolCalling: true,
        supportsBatching: false,
        inputTokenCost: 0.00095,
        outputTokenCost: 0.004,
        description: 'Kimi K2.7 Code — code-focused variant of Kimi K2.6'
      },
      '@cf/nvidia/nemotron-3-120b-a12b': {
        maxContextLength: 256000,
        supportsStreaming: true,
        supportsTools: true,
        toolCalling: true,
        supportsBatching: true,
        inputTokenCost: 0.0005,
        outputTokenCost: 0.0015,
        description: 'NVIDIA Nemotron-3 120B — hybrid MoE, parallel function calling, 256K context, multi-agent focus'
      },
      '@cf/deepseek-ai/deepseek-r1-distill-qwen-32b': {
        maxContextLength: 80000,
        supportsStreaming: true,
        supportsTools: false,
        supportsBatching: true,
        inputTokenCost: 0.000497,
        outputTokenCost: 0.004881,
        thinkingModel: true,
        description: 'DeepSeek-R1-Distill-Qwen-32B — chain-of-thought reasoning model distilled from DeepSeek-R1; outputs thinking traces'
      },
      '@cf/qwen/qwq-32b': {
        maxContextLength: 24000,
        supportsStreaming: true,
        supportsTools: false,
        supportsBatching: true,
        inputTokenCost: 0.00066,
        outputTokenCost: 0.001,
        thinkingModel: true,
        description: 'QwQ-32B — native thinking/reasoning model; outputs chain-of-thought traces; competes with o1-mini on hard reasoning tasks'
      },
      '@cf/meta/llama-3.1-8b-instruct-fp8': {
        maxContextLength: 32000,
        supportsStreaming: true,
        supportsTools: false,
        supportsBatching: false,
        inputTokenCost: 0.000152,
        outputTokenCost: 0.000287,
        description: 'Workers AI Llama 3.1 8B FP8 — the listed Llama 3.1 8B variant after the 2026-05-30 deprecations'
      },
      '@cf/ibm-granite/granite-4.0-h-micro': {
        maxContextLength: 131000,
        supportsStreaming: true,
        supportsTools: true,
        toolCalling: true,
        supportsBatching: false,
        inputTokenCost: 0.000017,
        outputTokenCost: 0.000112,
        description: 'Workers AI IBM Granite 4.0 H Micro — very low cost small model with function calling'
      },
      '@cf/aisingapore/gemma-sea-lion-v4-27b-it': {
        maxContextLength: 128000,
        supportsStreaming: true,
        supportsTools: false,
        supportsBatching: false,
        inputTokenCost: 0.000351,
        outputTokenCost: 0.000555,
        description: 'Workers AI SEA-LION v4 27B — Gemma-based model for Southeast Asian languages; explicit requests only'
      },
      'anthropic/claude-opus-4.8': {
        maxContextLength: 1000000,
        supportsStreaming: false,
        supportsTools: false,
        supportsBatching: false,
        inputTokenCost: 0.005,
        outputTokenCost: 0.025,
        description: 'Cloudflare-managed Anthropic Claude Opus 4.8 — 1M context frontier model; billing via Cloudflare dashboard'
      },
    };
  }

  private async runLlamaVisionRaw(request: LLMRequest, model: string, signal?: AbortSignal): Promise<WorkersAIResult> {
    const responseFormat = request.response_format;
    if (responseFormat?.type === 'json_schema' && request.stream) {
      throw new StructuredOutputUnsupportedError(this.name, 'Cloudflare Workers AI JSON Schema mode does not support streaming');
    }
    const schemaInstruction = this.structuredOutputInstruction(responseFormat, model, request.allowStructuredOutputEmulation === true);
    if (request.images!.length > 1) {
      throw new ConfigurationError(
        this.name,
        `${model} supports exactly one image via the raw binding format — ${request.images!.length} were provided.`
      );
    }

    const image = request.images![0];

    let imageBytes: number[];
    if (image.data) {
      imageBytes = Array.from(Uint8Array.from(atob(image.data), c => c.charCodeAt(0)));
    } else if (image.url?.startsWith('data:')) {
      const b64 = image.url.split(',')[1] ?? '';
      imageBytes = Array.from(Uint8Array.from(atob(b64), c => c.charCodeAt(0)));
    } else {
      throw new ConfigurationError(
        this.name,
        `${model} requires base64 image data or a data: URL — HTTP URLs are not supported.`
      );
    }

    const systemPrefix = request.systemPrompt ? `${request.systemPrompt}\n\n` : '';
    let lastUserText = '';
    for (let i = request.messages.length - 1; i >= 0; i--) {
      if (request.messages[i].role === 'user') {
        const raw = request.messages[i].content;
        lastUserText = typeof raw === 'string'
          ? raw
          : Array.isArray(raw)
            ? (raw as Array<{ type?: string; text?: string }>)
                .filter(p => p.type === 'text')
                .map(p => p.text ?? '')
                .join(' ')
            : '';
        break;
      }
    }

    return this.runModel(model, {
      image: imageBytes,
      prompt: `${systemPrefix}${lastUserText}${schemaInstruction}`,
      max_tokens: request.maxTokens ?? this.defaultMaxTokens ?? LLAMA_VISION_RAW_MAX_TOKENS
    }, request, { signal }) as Promise<WorkersAIResult>;
  }

  private runModel(
    model: string,
    input: unknown,
    request: LLMRequest,
    executionOptions: { enforceTimeout?: boolean; signal?: AbortSignal } = {}
  ): Promise<unknown> {
    const runOptions = this.buildRunOptions(request, executionOptions.signal);
    const ai = this.ai as {
      run(model: string, input: unknown, options?: CloudflareRunOptions): Promise<unknown>;
    };

    // Typed here, so the retry policy and the circuit breaker see the typed error too.
    let running = true;
    const operation = (async () => {
      try {
        return await (runOptions ? ai.run(model, input, runOptions) : ai.run(model, input));
      } catch (error) {
        throw mapWorkersAIError(error, model);
      } finally {
        running = false;
      }
    })();
    // The stream lifecycle has its own deadlines, and reports its own abandoned calls.
    if (executionOptions.enforceTimeout === false) return operation;

    // Giving up abandons the wait, not the call: without a caller signal nothing asks the
    // binding to stop, and with one Cloudflare doesn't document that it does.
    const abandon = () => {
      if (!running) return;
      running = false;
      this.recordAbandonedCall(request);
    };
    const { signal } = executionOptions;
    signal?.addEventListener('abort', abandon, { once: true });

    const timeoutMs = this.config.timeout;
    const maxTimeout = 2_147_483_647;
    const pending: Promise<unknown>[] = [operation];
    let timer: ReturnType<typeof setTimeout> | undefined;
    if (timeoutMs !== undefined && Number.isFinite(timeoutMs) && timeoutMs > 0 && timeoutMs <= maxTimeout) {
      pending.push(new Promise<never>((_, reject) => {
        timer = setTimeout(() => {
          abandon();
          reject(new TimeoutError(this.name, `Request timeout after ${timeoutMs}ms`, false));
        }, timeoutMs);
      }));
    }
    return Promise.race(pending).finally(() => {
      if (timer !== undefined) clearTimeout(timer);
      signal?.removeEventListener('abort', abandon);
    });
  }

  /**
   * Count a call that was given up on but may still run and be billed. Nothing reports
   * its usage, so it is estimated from what was sent. That is more than `estimateCost`
   * counts: this figure is recorded as spend, not only compared before a call.
   * `counted` is any cost the metrics already include for this call.
   */
  private recordAbandonedCall(request: LLMRequest, counted = 0): void {
    try {
      const model = request.model || this.getRecommendedModel(request);
      const inputTokens = this.estimateSentInputTokens(request);
      const outputTokens = this.estimateOutputLimit(request, model);
      const cost = this.calculateCost(inputTokens, outputTokens, model);
      this.metrics.totalCost += cost - counted;
      reportAbandonedCall(request, {
        inputTokens, outputTokens, totalTokens: inputTokens + outputTokens, cost,
        costProvenance: 'catalog_estimate', tokenProvenance: 'estimated',
      });
    } catch (error) {
      // Accounting must not replace the timeout or abort the caller is owed.
      this.logger.warn('[CloudflareProvider] Could not record an abandoned call:', (error as Error).message);
    }
  }

  /** The caller's count, or the text of the messages, system prompt and tools at four characters per token. */
  private estimateSentInputTokens(request: LLMRequest): number {
    const tokens = estimateRequestInputTokens(request);
    if (isValidInputTokenCount(request.inputTokenCount) || !request.tools?.length) return tokens;
    return tokens + Math.ceil(JSON.stringify(request.tools).length / 4);
  }

  /** The output limit the call ran with, or 1000 for a model that documents no default. */
  private estimateOutputLimit(request: LLMRequest, model: string): number {
    const visionRaw = LLAMA_VISION_RAW_MODELS.has(model) && (request.images?.length ?? 0) > 0;
    return request.maxTokens || this.defaultMaxTokens
      || (visionRaw ? LLAMA_VISION_RAW_MAX_TOKENS : this.getModelCapabilities()[model]?.defaultMaxTokens) || 1000;
  }

  private buildRunOptions(request: LLMRequest, signal?: AbortSignal): CloudflareRunOptions | undefined {
    const options: CloudflareRunOptions = {};
    const cacheStrategy = request.cache?.strategy;

    if (
      request.cache?.sessionId &&
      (cacheStrategy === 'provider-prefix' || cacheStrategy === 'both')
    ) {
      options.extraHeaders = { 'x-session-affinity': request.cache.sessionId };
    }

    const gateway = this.buildGatewayOptions(request);
    if (gateway) {
      options.gateway = gateway;
    }

    if (signal) options.signal = signal;

    return Object.keys(options).length > 0 ? options : undefined;
  }

  private buildGatewayOptions(request: LLMRequest): CloudflareAIGatewayOptions | undefined {
    if (!this.gateway) {
      return undefined;
    }

    const metadata: CloudflareAIGatewayOptions['metadata'] = {
      ...(this.gateway.metadata ?? {}),
      ...(request.gatewayMetadata?.customMetadata ?? {}),
      ...(request.gatewayMetadata?.requestId ? { requestId: request.gatewayMetadata.requestId } : {}),
      ...(request.requestId ? { llmRequestId: request.requestId } : {}),
      ...(request.tenantId ? { tenantId: request.tenantId } : {}),
    };

    return {
      ...this.gateway,
      ...(request.gatewayMetadata?.cacheKey ? { cacheKey: request.gatewayMetadata.cacheKey } : {}),
      ...(typeof request.gatewayMetadata?.cacheTtl === 'number' ? { cacheTtl: request.gatewayMetadata.cacheTtl } : {}),
      ...(Object.keys(metadata).length > 0 ? { metadata } : {}),
    };
  }

  /**
   * Resolve `reasoning.effort` for a model. With `reasoning.strict`, a level that
   * cannot be sent exactly is rejected instead of being mapped or dropped.
   */
  private resolveReasoningEffort(request: LLMRequest, model: string): ResolvedCloudflareReasoning | undefined {
    const resolved = resolveCloudflareReasoningEffort(model, request.reasoning?.effort);
    if (resolved && request.reasoning?.strict && !resolved.report.exact) {
      const { requested, applied } = resolved.report;
      throw new ReasoningEffortUnsupportedError(
        this.name,
        applied === null
          ? `Model '${model}' does not accept reasoning effort '${requested}' on Workers AI`
          : `Model '${model}' has no exact reasoning effort '${requested}' on Workers AI (nearest: '${applied}')`
      );
    }
    return resolved;
  }

  private formatRequest(request: LLMRequest, model: string, streaming = request.stream === true): CloudflareRequest {
    const reasoningEffort = this.resolveReasoningEffort(request, model);
    // Anthropic-via-CF models use a different wire format: system is a top-level
    // field, messages must not contain a system role, and tool calling is not
    // yet verified. Route these through a dedicated formatter.
    if (ANTHROPIC_VIA_CF_MODELS.has(model)) {
      return this.formatAnthropicViaCloudflareRequest(request, model, streaming);
    }

    const capabilities = this.getModelCapabilities()[model];
    const usesTools =
      (request.tools?.length ?? 0) > 0 ||
      request.messages.some(message =>
        (message.toolCalls?.length ?? 0) > 0 || (message.toolResults?.length ?? 0) > 0
      );

    if (usesTools && !capabilities?.supportsTools) {
      throw new ConfigurationError(
        this.name,
        `Model '${model}' does not support tool calling on Cloudflare Workers AI`
      );
    }

    const hasImages = (request.images?.length ?? 0) > 0;
    if (hasImages && !capabilities?.supportsVision) {
      throw new ConfigurationError(
        this.name,
        `Model '${model}' does not support image input. Use a vision-capable model like @cf/zai-org/glm-5.3-flash, @cf/qwen/qwen3.8-27b, or @cf/google/gemma-4-26b-a4b-it.`
      );
    }

    const messages: CloudflareMessage[] = [];
    const responseFormat = request.response_format;
    const jsonMode = responseFormat?.type === 'json_object';
    const jsonSchema = responseFormat?.type === 'json_schema';
    const nativeFormat = cloudflareStructuredOutputFormat(model);
    const supportsNativeJsonSchema = nativeFormat !== undefined;
    const allowEmulation = request.allowStructuredOutputEmulation === true;
    if (jsonSchema && !supportsNativeJsonSchema && !allowEmulation) {
      throw new StructuredOutputUnsupportedError(
        this.name,
        `Model '${model}' does not support native JSON Schema output; set allowStructuredOutputEmulation=true to allow prompt emulation.`
      );
    }
    const nativeJsonSchema = responseFormat && responseFormat.type === 'json_schema' && supportsNativeJsonSchema
      ? (nativeFormat === 'wrapped' ? responseFormat.json_schema : responseFormat.json_schema.schema)
      : undefined;
    if (jsonSchema && streaming) {
      throw new StructuredOutputUnsupportedError(
        this.name,
        'Cloudflare Workers AI JSON Schema mode does not support streaming'
      );
    }
    const emulateSchema = jsonSchema && !supportsNativeJsonSchema && allowEmulation;
    const jsonInstruction = jsonMode || emulateSchema
      ? this.structuredOutputInstruction(responseFormat, model, allowEmulation)
      : '';

    // Add system prompt if provided
    if (request.systemPrompt) {
      messages.push({
        role: 'system',
        content: jsonMode || emulateSchema ? request.systemPrompt + jsonInstruction : request.systemPrompt
      });
    } else if (jsonMode || emulateSchema) {
      messages.push({
        role: 'system',
        content: jsonInstruction.trimStart()
      });
    }

    // Workers AI's binding has rejected OpenAI-style continuation messages in
    // production (error 5006) even when the same model accepts the first tool
    // turn. Keep continuation history in Cloudflare's documented traditional
    // function-calling form: JSON string assistant selections followed by a
    // plain user message containing JSON tool results.
    const toolNamesById = new Map<string, string>();
    for (const message of request.messages) {
      for (const toolCall of message.toolCalls ?? []) {
        toolNamesById.set(toolCall.id, toolCall.function.name);
      }
    }

    // Convert messages
    for (const message of request.messages) {
      if (message.role === 'system' && request.systemPrompt) {
        continue;
      }

      if (message.toolCalls && message.toolCalls.length > 0) {
        const selectedTools = message.toolCalls.map(toolCall => {
          let argumentsValue: unknown = toolCall.function.arguments;
          try {
            argumentsValue = JSON.parse(toolCall.function.arguments);
          } catch {
            // Preserve malformed/raw arguments so the model can repair them.
          }
          return {
            id: toolCall.id,
            name: toolCall.function.name,
            arguments: argumentsValue
          };
        });
        messages.push({
          role: 'assistant',
          content: JSON.stringify(selectedTools)
        });
        if (!message.toolResults?.length) {
          continue;
        }
      }

      if (message.toolResults && message.toolResults.length > 0) {
        const toolOutputs = message.toolResults.map(toolResult => ({
          id: toolResult.id,
          name: toolNamesById.get(toolResult.id) ?? 'unknown',
          output: toolResult.output,
          ...(toolResult.error ? { error: toolResult.error } : {})
        }));
        const rawPrefix = message.content.trim();
        const prefix = toolOutputs.some(toolOutput => toolOutput.output === rawPrefix)
          ? ''
          : rawPrefix;
        messages.push({
          role: 'user',
          content: `${prefix ? `${prefix}\n\n` : ''}Tool results (JSON):\n${JSON.stringify(toolOutputs)}`
        });
        continue;
      }

      const cloudflareMessage: CloudflareMessage = {
        role: message.role as CloudflareMessage['role'],
        content: message.content
      };

      messages.push(cloudflareMessage);
    }

    if (hasImages) {
      this.attachImagesToLastUserMessage(messages, request.images!, model);
    }

    const cloudflareRequest: CloudflareRequest = {
      messages,
      temperature: request.temperature,
      max_tokens: this.outputTokenLimit(request, model),
      stream: streaming,
      ...(nativeJsonSchema
        ? { response_format: { type: 'json_schema', json_schema: nativeJsonSchema } }
        : {})
    };

    if (request.lora !== undefined) {
      cloudflareRequest.lora = request.lora;
    }

    if (request.topP !== undefined) {
      cloudflareRequest.top_p = request.topP;
    }

    if (request.frequencyPenalty !== undefined) {
      cloudflareRequest.frequency_penalty = request.frequencyPenalty;
    }

    if (reasoningEffort?.input?.reasoning_effort !== undefined) {
      cloudflareRequest.reasoning_effort = reasoningEffort.input.reasoning_effort;
    }
    if (reasoningEffort?.input?.chat_template_kwargs) {
      cloudflareRequest.chat_template_kwargs = { ...reasoningEffort.input.chat_template_kwargs };
    }

    if (request.tools && request.tools.length > 0) {
      cloudflareRequest.tools = request.tools.map(tool => ({
        type: tool.type,
        function: tool.function
      }));

      if (request.toolChoice) {
        cloudflareRequest.tool_choice = request.toolChoice;
      }
    }

    return cloudflareRequest;
  }

  private formatAnthropicViaCloudflareRequest(request: LLMRequest, model: string, streaming: boolean): CloudflareRequest {
    const capabilities = this.getModelCapabilities()[model];

    if ((request.tools?.length ?? 0) > 0) {
      throw new ConfigurationError(
        this.name,
        `Tool calling for '${model}' via the Cloudflare binding has not been verified — ` +
        `use the direct Anthropic provider for tool-enabled requests.`
      );
    }

    if ((request.images?.length ?? 0) > 0 && !capabilities?.supportsVision) {
      throw new ConfigurationError(
        this.name,
        `'${model}' vision support via the Cloudflare binding has not been verified.`
      );
    }

    const responseFormat = request.response_format;
    const allowEmulation = request.allowStructuredOutputEmulation === true;
    if (responseFormat?.type === 'json_schema' && streaming) {
      throw new StructuredOutputUnsupportedError(this.name, 'Cloudflare Workers AI JSON Schema mode does not support streaming');
    }
    if (responseFormat?.type === 'json_schema' && !allowEmulation) {
      throw new StructuredOutputUnsupportedError(
        this.name,
        `Model '${model}' does not support native JSON Schema output; set allowStructuredOutputEmulation=true to allow prompt emulation.`
      );
    }
    const schemaInstruction = this.structuredOutputInstruction(responseFormat, model, allowEmulation);

    // Anthropic format: system is a top-level field, not a role in messages.
    const messages: CloudflareMessage[] = request.messages
      .filter(m => m.role !== 'system')
      .map(m => ({
        role: m.role as CloudflareMessage['role'],
        content: m.content,
      }));

    const cfRequest: CloudflareRequest = {
      messages,
      max_tokens: this.outputTokenLimit(request, model),
    };

    const systemParts: string[] = [];
    const systemMessage = request.messages.find(m => m.role === 'system');
    if (systemMessage) systemParts.push(systemMessage.content as string);
    if (request.systemPrompt) systemParts.push(request.systemPrompt);
    if (systemParts.length > 0 || schemaInstruction) {
      cfRequest.system = `${systemParts.join('\n\n')}${schemaInstruction}`.trim();
    }

    // Claude 4.7 and later (including Opus 4.8) return a 400 for non-default
    // temperature or top_p, so sampling parameters are not forwarded.

    return cfRequest;
  }

  /**
   * `max_tokens` for a chat request: the request's `maxTokens`, else the configured
   * `defaultMaxTokens`, else none (Workers AI then applies the model's own default).
   * In that last case, warns once per model when the documented default is small.
   */
  private outputTokenLimit(request: LLMRequest, model: string): number | undefined {
    if (request.maxTokens !== undefined) return request.maxTokens;
    if (this.defaultMaxTokens !== undefined) return this.defaultMaxTokens;
    const modelDefault = this.getModelCapabilities()[model]?.defaultMaxTokens;
    if (modelDefault !== undefined && modelDefault <= SMALL_DEFAULT_MAX_TOKENS && !this.warnedSmallDefaultOutput.has(model)) {
      this.warnedSmallDefaultOutput.add(model);
      this.logger.warn(
        `[CloudflareProvider] No maxTokens set; Workers AI's default output limit for ${model} is ${modelDefault} tokens, `
        + `so longer answers are cut off (reported as finishReason 'length' when Workers AI reports usage). `
        + `Set maxTokens on the request or defaultMaxTokens in the Cloudflare config.`
      );
    }
    return undefined;
  }

  private structuredOutputInstruction(
    responseFormat: LLMRequest['response_format'],
    model: string,
    allowSchemaEmulation: boolean
  ): string {
    if (responseFormat?.type === 'json_object') {
      return '\n\nYou must respond with valid JSON only. No markdown fences, no commentary, no text outside the JSON.';
    }
    if (responseFormat?.type === 'json_schema' && allowSchemaEmulation) {
      return `\n\nYou must respond with valid JSON only matching this JSON Schema. No markdown fences, no commentary, no text outside the JSON.\n${JSON.stringify(responseFormat.json_schema.schema)}`;
    }
    if (responseFormat?.type === 'json_schema' && !allowSchemaEmulation) {
      throw new StructuredOutputUnsupportedError(this.name, `Model '${model}' does not support native JSON Schema output.`);
    }
    return '';
  }

  private attachImagesToLastUserMessage(
    messages: CloudflareMessage[],
    images: NonNullable<LLMRequest['images']>,
    model: string
  ): void {
    const lastUserIndex = (() => {
      for (let i = messages.length - 1; i >= 0; i--) {
        if (messages[i].role === 'user') return i;
      }
      return -1;
    })();

    if (lastUserIndex === -1) {
      throw new ConfigurationError(
        this.name,
        `Vision request must include at least one user message (model: ${model})`
      );
    }

    const existing = messages[lastUserIndex].content;
    const text = typeof existing === 'string' ? existing : '';

    const parts: CloudflareContentPart[] = [{ type: 'text', text }];
    for (const image of images) {
      const url = this.buildImageDataUrl(image, model);
      parts.push({ type: 'image_url', image_url: { url } });
    }

    messages[lastUserIndex].content = parts;
  }

  private buildImageDataUrl(image: LLMImageInput, model: string): string {
    if (image.data) {
      const mime = image.mimeType ?? 'image/jpeg';
      return `data:${mime};base64,${image.data}`;
    }
    if (image.url?.startsWith('data:')) {
      return image.url;
    }
    throw new ConfigurationError(
      this.name,
      `Cloudflare vision models (${model}) require base64 image data or a data: URL. HTTP image URLs are not supported — fetch the image and pass bytes in image.data.`
    );
  }

  private formatResponse(
    result: WorkersAIResult,
    model: string,
    request: LLMRequest,
    responseTime: number
  ): LLMResponse {
    const payload = this.unwrapResult(result);
    // Only validate when the payload is an object — some models return a raw
    // string which is handled by extractText as a valid response shape.
    if (payload !== null && typeof payload === 'object' && !Array.isArray(payload)) {
      validateSchema('cloudflare', payload, CLOUDFLARE_RESPONSE_SCHEMA);
    }
    const extraction = this.extractResponseContent(result);
    const content = extraction.message;
    const toolCalls = this.extractToolCalls(result);
    const usage = this.extractUsage(result, model, request, content);
    const cache = this.extractCacheObservability(result, request, usage);
    const finishReason = this.withInferredLength(this.extractFinishReason(result, toolCalls), result, toolCalls, usage, model, request);
    const lengthCause = lengthCauseFor(finishReason, content, extraction.reasoning, {
      thinkingModel: this.getModelCapabilities()[model]?.thinkingModel === true,
    });
    const reasoningEffort = resolveCloudflareReasoningEffort(model, request.reasoning?.effort)?.report;

    const response: LLMResponse = {
      id: payload?.id,
      reasoning: extraction.reasoning,
      message: content,
      content,
      usage,
      model: payload?.model || model,
      provider: this.name,
      responseTime,
      finishReason,
      ...(lengthCause ? { lengthCause } : {}),
      ...(reasoningEffort ? { reasoningEffort } : {}),
      cache,
      metadata: {
        cloudflareAI: true,
        accountId: this.accountId,
        ...(extraction.reasoning ? { reasoning: extraction.reasoning } : {}),
        ...(cache ? { cache } : {})
      }
    };

    if (toolCalls.length > 0) {
      response.toolCalls = this.validateToolCalls(toolCalls);
    }

    return response;
  }

  private extractResponseContent(result: WorkersAIResult): { message: string; reasoning?: string } {
    const payload = this.unwrapResult(result);
    const text = this.extractText(result);
    const thinkExtraction = extractThinkBlocks(text);
    const nativeReasoning = joinReasoning([
      payload?.choices?.[0]?.message?.reasoning,
      payload?.choices?.[0]?.message?.reasoning_content,
      thinkExtraction.reasoning,
    ]);

    return {
      message: thinkExtraction.message,
      reasoning: nativeReasoning,
    };
  }

  private extractText(result: WorkersAIResult): string {
    const payload = this.unwrapResult(result);

    if (typeof payload === 'string') {
      return payload;
    }

    if (payload && payload.response !== undefined) {
      // Workers AI returns plain strings for normal text, but Qwen and other
      // structured-output paths can return the generated JSON already parsed.
      // Validation above guarantees non-string values are JSON-safe.
      return typeof payload.response === 'string'
        ? payload.response
        : JSON.stringify(payload.response);
    }

    const chatContent = payload?.choices?.[0]?.message?.content;
    if (typeof chatContent === 'string') {
      return chatContent;
    }

    const reasoningContent = payload?.choices?.[0]?.message?.reasoning_content;
    if (typeof reasoningContent === 'string' && reasoningContent.length > 0) {
      return '';
    }

    if (chatContent === null) {
      return '';
    }

    // Anthropic-via-CF format: top-level content array (e.g. anthropic/claude-opus-4.8)
    if (Array.isArray(payload?.content)) {
      return (payload.content as Array<{ type?: string; text?: string }>)
        .filter(p => p?.type === 'text' && typeof p.text === 'string')
        .map(p => p.text ?? '')
        .join('');
    }
    if (typeof payload?.content === 'string') {
      return payload.content;
    }

    if (Array.isArray(chatContent)) {
      return chatContent
        .map((part: { type?: string; text?: string }) => (typeof part?.text === 'string' ? part.text : ''))
        .join('');
    }

    if (typeof payload?.output_text === 'string') {
      return payload.output_text;
    }

    if (Array.isArray(payload?.output)) {
      return payload.output
        .flatMap((item: WorkersAIOutputItem) => {
          if (item?.type === 'message' && Array.isArray(item.content)) {
            return item.content
              .map((part: { type?: string; text?: string }) =>
                part?.type === 'output_text' || part?.type === 'text' ? part.text ?? '' : ''
              )
              .filter(Boolean);
          }

          if ((item?.type === 'output_text' || item?.type === 'text') && typeof item.text === 'string') {
            return [item.text];
          }

          return [];
        })
        .join('');
    }

    return JSON.stringify(payload ?? '');
  }

  private extractToolCalls(result: WorkersAIResult): ToolCall[] {
    const payload = this.unwrapResult(result);
    const choiceToolCalls = payload?.choices?.[0]?.message?.tool_calls;
    if (Array.isArray(choiceToolCalls) && choiceToolCalls.length > 0) {
      return choiceToolCalls.map((toolCall: WorkersAIToolCall, index: number) => ({
        id: toolCall.id || `call_${index}`,
        type: 'function' as const,
        function: {
          name: toolCall.function?.name || 'unknown',
          arguments: this.stringifyArguments(toolCall.function?.arguments)
        }
      }));
    }

    if (Array.isArray(payload?.output)) {
      return payload.output
        .filter((item: WorkersAIOutputItem) => item?.type === 'function_call' && item.name)
        .map((item: WorkersAIOutputItem, index: number) => ({
          id: item.call_id || item.id || `call_${index}`,
          type: 'function' as const,
          function: {
            name: item.name!,
            arguments: this.stringifyArguments(item.arguments)
          }
        }));
    }

    return [];
  }

  private extractCacheObservability(
    result: WorkersAIResult,
    request: LLMRequest,
    usage: TokenUsage
  ): CacheObservability | undefined {
    const cache: CacheObservability = {};
    const providerCacheRequested =
      request.cache?.strategy === 'provider-prefix' ||
      request.cache?.strategy === 'both';
    const aiGatewayRequested =
      request.cache?.strategy === 'response' ||
      request.cache?.strategy === 'both' ||
      request.gatewayMetadata?.cacheKey !== undefined ||
      request.gatewayMetadata?.cacheTtl !== undefined;

    if (
      providerCacheRequested ||
      usage.cachedInputTokens !== undefined ||
      usage.cacheReadInputTokens !== undefined ||
      usage.cacheWriteInputTokens !== undefined ||
      usage.cacheCreationInputTokens !== undefined
    ) {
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

    const gatewayStatus = this.extractAIGatewayCacheStatus(result);
    if (aiGatewayRequested || gatewayStatus !== undefined) {
      cache.aiGateway = {
        requested: aiGatewayRequested,
        status: gatewayStatus,
        cacheKey: request.gatewayMetadata?.cacheKey,
        cacheTtl: request.gatewayMetadata?.cacheTtl,
      };
    }

    return Object.keys(cache).length > 0 ? cache : undefined;
  }

  private extractAIGatewayCacheStatus(result: WorkersAIResult): string | undefined {
    const payload = this.unwrapResult(result) as Record<string, unknown> | undefined;
    const metadata = payload?.metadata as Record<string, unknown> | undefined;
    const gateway = payload?.gateway as Record<string, unknown> | undefined;
    const headers = payload?.headers as Record<string, unknown> | undefined;
    const candidates = [
      payload?.['cf-aig-cache-status'],
      payload?.cf_aig_cache_status,
      payload?.cfAigCacheStatus,
      metadata?.['cf-aig-cache-status'],
      metadata?.cf_aig_cache_status,
      metadata?.cfAigCacheStatus,
      gateway?.cache_status,
      gateway?.cacheStatus,
      headers?.['cf-aig-cache-status'],
    ];

    const status = candidates.find((candidate): candidate is string => typeof candidate === 'string');
    return status?.toUpperCase();
  }

  private extractUsage(
    result: WorkersAIResult,
    model: string,
    request: LLMRequest,
    content: string | number
  ): TokenUsage {
    const payload = this.unwrapResult(result);
    const usage = payload?.usage;
    const inputTokens = usage?.prompt_tokens ?? usage?.input_tokens;
    const outputTokens = usage?.completion_tokens ?? usage?.output_tokens;
    const totalTokens = usage?.total_tokens;

    if (
      typeof inputTokens === 'number' ||
      typeof outputTokens === 'number' ||
      typeof totalTokens === 'number'
    ) {
      const normalizedInputTokens =
        typeof inputTokens === 'number'
          ? inputTokens
          : Math.max((totalTokens ?? 0) - (outputTokens ?? 0), 0);
      const normalizedOutputTokens =
        typeof outputTokens === 'number'
          ? outputTokens
          : Math.max((totalTokens ?? 0) - normalizedInputTokens, 0);
      const normalizedTotalTokens =
        typeof totalTokens === 'number'
          ? totalTokens
          : normalizedInputTokens + normalizedOutputTokens;

      const normalizedUsage: TokenUsage = {
        inputTokens: normalizedInputTokens,
        outputTokens: normalizedOutputTokens,
        totalTokens: normalizedTotalTokens,
        cost: this.calculateCost(normalizedInputTokens, normalizedOutputTokens, model),
        costProvenance: 'catalog_estimate',
        tokenProvenance: 'provider_reported',
      };

      const cachedInputTokens = this.extractCachedInputTokens(usage);
      if (typeof cachedInputTokens === 'number') {
        normalizedUsage.cachedInputTokens = cachedInputTokens;
      }

      const reasoningTokens =
        usage?.completion_tokens_details?.reasoning_tokens ?? usage?.output_tokens_details?.reasoning_tokens;
      if (typeof reasoningTokens === 'number' && Number.isFinite(reasoningTokens) && reasoningTokens >= 0) {
        normalizedUsage.reasoningTokens = reasoningTokens;
      }

      return normalizedUsage;
    }

    // No usage from Workers AI: use the caller's input token count when set, so the
    // input side of the recorded cost matches the pre-call estimate (estimateCost).
    // Output differs: estimateCost prices maxTokens (or 1000), this the response.
    const estimatedInputTokens = isValidInputTokenCount(request.inputTokenCount)
      ? request.inputTokenCount
      : (request.systemPrompt ? Math.ceil(request.systemPrompt.length / 4) : 0) +
        request.messages.reduce((sum, message) => sum + Math.ceil(message.content.length / 4), 0);
    const estimatedOutputTokens = Math.ceil((typeof content === 'number' ? content : content.length) / 4);

    return {
      inputTokens: estimatedInputTokens,
      outputTokens: estimatedOutputTokens,
      totalTokens: estimatedInputTokens + estimatedOutputTokens,
      cost: this.calculateCost(estimatedInputTokens, estimatedOutputTokens, model),
      costProvenance: 'catalog_estimate',
      tokenProvenance: 'estimated',
    };
  }

  private extractCachedInputTokens(usage: WorkersAIUsage | undefined): number | undefined {
    if (!usage) {
      return undefined;
    }

    const cachedTokens =
      usage.prompt_tokens_details?.cached_tokens ??
      usage.input_tokens_details?.cached_tokens ??
      usage.cached_tokens;

    return typeof cachedTokens === 'number' ? cachedTokens : undefined;
  }

  /**
   * Many Workers AI models (Llama, Mistral, Granite, QwQ, ...) return no finish reason
   * at all, so a cut-off answer would read as 'stop'. When the provider reported its
   * output tokens and they reached the limit in effect (the request's `maxTokens`,
   * else the configured `defaultMaxTokens`, else the 512 sent on the Llama 3.2 Vision
   * image path, else the model's documented default), report 'length'. An answer
   * ending at exactly the limit is reported as 'length' too.
   */
  private withInferredLength(
    reason: 'stop' | 'length' | 'tool_calls' | 'content_filter',
    result: WorkersAIResult,
    toolCalls: ToolCall[],
    usage: TokenUsage,
    model: string,
    request: LLMRequest
  ): 'stop' | 'length' | 'tool_calls' | 'content_filter' {
    if (reason !== 'stop' || toolCalls.length > 0 || usage.tokenProvenance !== 'provider_reported') return reason;
    const payload = this.unwrapResult(result);
    if (typeof payload?.choices?.[0]?.finish_reason === 'string' || typeof payload?.stop_reason === 'string') return reason;
    // A legacy top-level tool_calls array (not read as tool calls here) also means the
    // model stopped to call a tool, not that it ran out of tokens.
    const legacyToolCalls = (payload as { tool_calls?: unknown } | undefined)?.tool_calls;
    if (Array.isArray(legacyToolCalls) && legacyToolCalls.length > 0) return reason;
    const visionRaw = LLAMA_VISION_RAW_MODELS.has(model) && (request.images?.length ?? 0) > 0;
    const limit = request.maxTokens ?? this.defaultMaxTokens
      ?? (visionRaw ? LLAMA_VISION_RAW_MAX_TOKENS : this.getModelCapabilities()[model]?.defaultMaxTokens);
    return typeof limit === 'number' && limit > 0 && usage.outputTokens >= limit ? 'length' : reason;
  }

  private extractFinishReason(
    result: WorkersAIResult,
    toolCalls: ToolCall[]
  ): 'stop' | 'length' | 'tool_calls' | 'content_filter' {
    const payload = this.unwrapResult(result);
    const finishReason = payload?.choices?.[0]?.finish_reason;
    if (
      finishReason === 'stop' ||
      finishReason === 'length' ||
      finishReason === 'tool_calls' ||
      finishReason === 'content_filter'
    ) {
      return finishReason;
    }

    // Anthropic-via-CF format: stop_reason field
    const stopReason = anthropicFinishReason(payload?.stop_reason);
    if (stopReason) return stopReason;

    if (toolCalls.length > 0) {
      return 'tool_calls';
    }

    return 'stop';
  }

  private stringifyArguments(argumentsValue: unknown): string {
    if (typeof argumentsValue === 'string') {
      return argumentsValue;
    }

    return JSON.stringify(argumentsValue ?? {});
  }

  private unwrapResult(result: WorkersAIResult): WorkersAIResult | undefined {
    if (result && typeof result === 'object' && 'result' in result && result.result) {
      return result.result;
    }

    return result;
  }

  /**
   * Stream response support
   */
  async streamResponse(request: LLMRequest): Promise<ReadableStream<string>> {
    this.validateRequest(request);

    const model = request.model || this.getRecommendedModel(request);
    const cloudflareRequest = this.formatRequest(copyWithFields(request, { stream: true }), model, true);
    let finalUsage: TokenUsage | undefined;
    let streamedChars = 0;
    let sawToolCalls = false;
    let unknownReason = false;
    return this.createStream({
      provider: this.name,
      timeoutMs: this.config.timeout,
      signal: request.signal,
      // Only a request with its own signal passes one to the binding, whose support for
      // it is undocumented; other calls stay as they were.
      open: signal => this.runModel(model, cloudflareRequest, request, {
        enforceTimeout: false, signal: request.signal ? signal : undefined,
      }),
      event: value => {
        let text: string | undefined;
        let finishReason: LLMResponse['finishReason'];
        if (typeof value === 'string') text = value;
        else if (value && typeof value === 'object' && !Array.isArray(value)) {
          const chunk = value as WorkersAIResult;
          text = readChatStreamEvent(this.name, chunk).text;
          if (text === undefined && (chunk.response !== undefined || chunk.content !== undefined
            || chunk.output_text !== undefined || chunk.output !== undefined
            || chunk.choices?.[0]?.message !== undefined)) text = this.extractText(chunk);
          if (chunk.usage) finalUsage = this.extractUsage(chunk, model, request, streamedChars);
          const payload = this.unwrapResult(chunk) as {
            choices?: Array<{ finish_reason?: unknown; delta?: { tool_calls?: unknown[] }; message?: { tool_calls?: unknown[] } }>;
            output?: Array<{ type?: string } | null>; tool_calls?: unknown[]; stop_reason?: unknown;
          };
          const choice = payload.choices?.[0];
          finishReason = readChatFinishReason(payload) ?? anthropicFinishReason(payload.stop_reason);
          if (!finishReason && (typeof choice?.finish_reason === 'string' || typeof payload.stop_reason === 'string')) {
            unknownReason = true;
          }
          if (payload.tool_calls?.length || choice?.delta?.tool_calls?.length || choice?.message?.tool_calls?.length
            || (Array.isArray(payload.output) && payload.output.some(item => item?.type === 'function_call'))) {
            sawToolCalls = true;
          }
        }
        if (text) streamedChars += text.length;
        return { text, finishReason };
      },
      // As in withInferredLength: many models never say that they were cut off.
      inferFinishReason: () => {
        const limit = request.maxTokens ?? this.defaultMaxTokens ?? this.getModelCapabilities()[model]?.defaultMaxTokens;
        return !sawToolCalls && !unknownReason && finalUsage?.tokenProvenance === 'provider_reported'
          && typeof limit === 'number' && limit > 0 && finalUsage.outputTokens >= limit ? 'length' : undefined;
      },
      usage: () => finalUsage ?? this.extractUsage({}, model, request, streamedChars),
      mapError: error => mapWorkersAIError(error, model),
      onFinish: (outcome, error) => {
        const abandoned = (error instanceof TimeoutError || error instanceof RequestAbortedError) && error.cancelled === false;
        // Once there is output or reported usage, the stream's own usage is what gets recorded.
        if (!abandoned || streamedChars > 0 || finalUsage?.tokenProvenance === 'provider_reported') return;
        this.recordAbandonedCall(request, outcome === 'error'
          ? this.extractUsage({}, model, request, streamedChars).cost : 0);
      },
      onError: error => {
        if (error instanceof SchemaDriftError) this.config.hooks?.onSchemaDrift?.({
          provider: this.name, model: request.model, requestId: request.requestId,
          path: error.path, expected: error.expected, actual: error.actual, timestamp: Date.now(),
        });
      },
    });
  }

  /**
   * Batch processing support
   */
  async processBatch(requests: LLMRequest[]): Promise<LLMResponse[]> {
    // Process requests concurrently but with rate limiting
    const batchSize = 5; // Process 5 at a time to avoid overwhelming
    const responses: LLMResponse[] = [];

    for (let i = 0; i < requests.length; i += batchSize) {
      const batch = requests.slice(i, i + batchSize);

      const batchPromises = batch.map(async (request) => {
        try {
          return await this.generateResponse(request);
        } catch (error) {
          // Return error response for failed requests
          return {
            message: '',
            usage: { inputTokens: 0, outputTokens: 0, totalTokens: 0, cost: 0 },
            model: request.model || this.getRecommendedModel(request),
            provider: this.name,
            responseTime: 0,
            metadata: { error: (error as Error).message }
          };
        }
      });

      const batchResults = await Promise.all(batchPromises);
      responses.push(...batchResults);
    }

    return responses;
  }

  /**
   * Get recommended model for cost optimization
   */
  getRecommendedModel(request: LLMRequest): string {
    return getProviderDefaultModel('cloudflare', request);
  }

  /**
   * Cost optimization features
   */
  async generateWithCostOptimization(request: LLMRequest): Promise<LLMResponse> {
    // Automatically select the most cost-effective model
    const optimizedRequest = copyWithFields(request, {
      model: request.model || this.getRecommendedModel(request)
    });

    return this.generateResponse(optimizedRequest);
  }
}
