import type {
  BuiltInTool,
  CacheHints,
  GatewayMetadata,
  LLMImageInput,
  LLMMessage,
  LLMRequest,
  LLMResponse,
  TokenUsage,
  Tool,
  ToolCall,
  ToolResult,
  ProviderContent,
} from './types.js';
import { copyRouting, copyRoutingRequirements, explicitRequirements } from './utils/routing-input.js';
import { copyProviderContent } from './utils/provider-content.js';
import { copyKnownFields, snapshotCache } from './utils/request-scope.js';
import type { ModelRecommendationUseCase, ProviderName } from './model-catalog.js';

export interface CanonicalMessage {
  role: 'user' | 'assistant' | 'system';
  content: string;
  timestamp?: string;
  toolCalls?: ToolCall[];
  toolResults?: ToolResult[];
  /** Provider-native assistant content to replay unchanged; see `LLMMessage.providerContent`. */
  providerContent?: ProviderContent;
}

export interface CanonicalMediaPart {
  type: 'image';
  data?: string;
  url?: string;
  mimeType?: string;
}

export type CanonicalTool = Tool;

export type CanonicalToolMode =
  | 'auto'
  | 'none'
  | 'required'
  | { toolName: string };

export interface CanonicalOutputFormat {
  kind: 'text' | 'json_object' | 'json_schema';
  schemaName?: string;
  schema?: Record<string, unknown>;
  strict?: boolean;
}

export interface CanonicalSamplingOptions {
  temperature?: number;
  maxTokens?: number;
  seed?: number;
}

export interface CanonicalRequirements {
  toolCalling?: boolean;
  structuredOutput?: boolean;
  vision?: boolean;
  longContext?: boolean;
  builtInTools?: boolean;
}

export interface CanonicalProviderOptions {
  cloudflare?: {
    lora?: string;
    topP?: number;
    frequencyPenalty?: number;
    allowStructuredOutputEmulation?: boolean;
  };
  cerebras?: {
    reasoning?: LLMRequest['reasoning'];
    prediction?: string;
  };
  groq?: Record<string, unknown>;
  nvidia?: Record<string, unknown>;
  openai?: Record<string, unknown>;
  anthropic?: Record<string, unknown>;
}

export interface CanonicalRequestMetadata {
  requestId?: string;
  tenantId?: string;
  gateway?: GatewayMetadata;
  cache?: CacheHints;
  custom?: Record<string, unknown>;
}

export interface CanonicalLLMRequest {
  messages: CanonicalMessage[];
  system?: string;
  model?: string;
  stream?: boolean;
  sampling?: CanonicalSamplingOptions;
  /**
   * See `LLMRequest.inputTokenCount`. Copied as-is by `normalizeLLMRequest` and
   * `canonicalToLLMRequest`, without validation: the factory and providers reject a
   * value that isn't a positive safe integer, and catalog helpers ignore it.
   */
  inputTokenCount?: number;
  routing?: LLMRequest['routing'];
  tools?: CanonicalTool[];
  toolMode?: CanonicalToolMode;
  builtInTools?: BuiltInTool[];
  output?: CanonicalOutputFormat;
  media?: CanonicalMediaPart[];
  workload?: ModelRecommendationUseCase;
  requirements?: CanonicalRequirements;
  providerOptions?: CanonicalProviderOptions;
  metadata?: CanonicalRequestMetadata;
  /** See `LLMRequest.signal`. */
  signal?: AbortSignal;
}

export interface CanonicalFallbackHop {
  provider: ProviderName;
  model?: string;
  reason?: string;
}

export interface CanonicalDegradation {
  capability: string;
  action: 'stripped' | 'downgraded' | 'emulated' | 'failed';
  reason: string;
}

export interface CanonicalRoutingMetadata {
  selectedProvider: ProviderName;
  selectedModel: string;
  selectionReason?: string;
  fallbackChain?: CanonicalFallbackHop[];
  degradations?: CanonicalDegradation[];
}

export interface CanonicalResponseError {
  class: string;
  provider?: ProviderName;
  retryable?: boolean;
  message: string;
}

export interface CanonicalLLMResponse {
  id?: string;
  reasoning?: string;
  message: string;
  model: string;
  provider: ProviderName;
  finishReason?: 'stop' | 'length' | 'tool_calls' | 'content_filter' | 'error';
  toolCalls?: ToolCall[];
  /** See `LLMResponse.providerContent`. */
  providerContent?: ProviderContent;
  usage: TokenUsage;
  responseTime: number;
  routing?: CanonicalRoutingMetadata;
  error?: CanonicalResponseError;
  metadata?: Record<string, unknown>;
}

const MODEL_USE_CASES = new Set<string>([
  'COST_EFFECTIVE',
  'HIGH_PERFORMANCE',
  'BALANCED',
  'TOOL_CALLING',
  'LONG_CONTEXT',
  'VISION',
  'RESEARCH',
]);

export function normalizeLLMRequest(request: LLMRequest | CanonicalLLMRequest): CanonicalLLMRequest {
  if (isCanonicalLLMRequest(request)) {
    return normalizeCanonicalRequest(request);
  }
  return normalizeLegacyRequest(request);
}

/** Explicit legacy boundary; nested metadata is always caller custom metadata. */
export function normalizeLegacyRequest(request: LLMRequest): CanonicalLLMRequest {
  const legacyMetadata = copyCustomMetadata(request.metadata);
  const systemMessages = request.messages.filter(message => message.role === 'system');
  const output = normalizeOutputFormat(request.response_format);
  const media = request.images?.map(imageToMediaPart);
  const providerOptions = normalizeProviderOptions(request);
  const workload = normalizeWorkload(legacyMetadata?.useCase);
  const requirements = normalizeRequirements(request, output, media, workload);

  const canonical: CanonicalLLMRequest = {
    messages: request.messages
      .filter(message => message.role !== 'system')
      .map(copyMessage),
    system: request.systemPrompt ?? (systemMessages.length ? systemMessages.map(message => message.content).join('\n\n') : undefined),
    model: request.model,
    stream: request.stream,
    sampling: {
      temperature: request.temperature,
      maxTokens: request.maxTokens,
      seed: request.seed,
    },
    tools: request.tools?.map(copyTool),
    toolMode: normalizeToolMode(request.toolChoice),
    builtInTools: request.builtInTools?.map(copyBuiltInTool),
    output,
    media,
    workload,
    requirements,
    providerOptions,
    metadata: {
      requestId: request.requestId,
      tenantId: request.tenantId,
      gateway: request.gatewayMetadata,
      cache: snapshotCache(request.cache),
      custom: legacyMetadata,
    },
  };
  // Set only when present, so existing canonical requests keep their shape.
  if (request.inputTokenCount !== undefined) canonical.inputTokenCount = request.inputTokenCount;
  const routing = copyRouting(request.routing);
  if (routing) canonical.routing = routing;
  if (request.signal !== undefined) canonical.signal = request.signal;
  return canonical;
}

export function canonicalToLLMRequest(request: CanonicalLLMRequest): LLMRequest {
  const metadata = request.metadata;
  const customMetadata = copyCustomMetadata(metadata?.custom) ?? {};
  if (request.workload && customMetadata.useCase === undefined) {
    customMetadata.useCase = request.workload;
  }

  const legacy: LLMRequest = {
    messages: request.messages.map(copyMessage),
    model: request.model,
    stream: request.stream,
    systemPrompt: request.system,
    temperature: request.sampling?.temperature,
    maxTokens: request.sampling?.maxTokens,
    seed: request.sampling?.seed,
    tools: request.tools?.map(copyTool),
    builtInTools: request.builtInTools?.map(copyBuiltInTool),
    toolChoice: canonicalToolModeToLegacy(request.toolMode),
    response_format: canonicalOutputToLegacy(request.output),
    images: request.media?.map(mediaPartToImage),
    tenantId: metadata?.tenantId,
    requestId: metadata?.requestId,
    gatewayMetadata: metadata?.gateway,
    cache: snapshotCache(metadata?.cache),
    metadata: Object.keys(customMetadata).length > 0 ? customMetadata : undefined,
  };
  if (request.inputTokenCount !== undefined) legacy.inputTokenCount = request.inputTokenCount;

  const cloudflare = request.providerOptions?.cloudflare;
  if (cloudflare) {
    legacy.lora = cloudflare.lora;
    legacy.topP = cloudflare.topP;
    legacy.frequencyPenalty = cloudflare.frequencyPenalty;
    legacy.allowStructuredOutputEmulation = cloudflare.allowStructuredOutputEmulation;
  }

  const cerebras = request.providerOptions?.cerebras;
  if (cerebras) {
    legacy.reasoning = cerebras.reasoning;
    legacy.prediction = cerebras.prediction;
  }

  const requirements = explicitRequirements({ ...legacy, routingRequirements: copyRoutingRequirements(request.requirements) });
  if (Object.keys(requirements).length > 0) legacy.routingRequirements = requirements;
  const routing = copyRouting(request.routing);
  if (routing) legacy.routing = routing;
  if (request.signal !== undefined) legacy.signal = request.signal;
  return legacy;
}

export function normalizeLLMResponse(
  response: LLMResponse,
  options: {
    routing?: CanonicalRoutingMetadata;
    error?: CanonicalResponseError;
  } = {}
): CanonicalLLMResponse {
  return {
    id: response.id,
    reasoning: response.reasoning,
    message: response.message,
    model: response.model,
    provider: response.provider as ProviderName,
    finishReason: response.finishReason,
    toolCalls: response.toolCalls,
    ...(response.providerContent ? { providerContent: copyProviderContent(response.providerContent) } : {}),
    usage: response.usage,
    responseTime: response.responseTime,
    routing: options.routing ?? {
      selectedProvider: response.provider as ProviderName,
      selectedModel: response.model,
      ...(response.fallback ? {
        fallbackChain: response.fallback.failedAttempts.map(hop => ({
          provider: hop.provider as ProviderName,
          ...(hop.model ? { model: hop.model } : {}),
          ...(hop.errorCode ? { reason: hop.errorCode } : {}),
        })),
      } : {}),
    },
    error: options.error,
    metadata: response.metadata,
  };
}

function isCanonicalLLMRequest(request: LLMRequest | CanonicalLLMRequest): request is CanonicalLLMRequest {
  return (
    'sampling' in request ||
    'output' in request ||
    'media' in request ||
    'providerOptions' in request ||
    'requirements' in request ||
    'workload' in request ||
    'system' in request ||
    'toolMode' in request
  );
}

const CANONICAL_FIELDS = [
  'messages', 'system', 'model', 'stream', 'sampling', 'inputTokenCount', 'routing', 'tools', 'toolMode',
  'builtInTools', 'output', 'media', 'workload', 'requirements', 'providerOptions', 'metadata', 'signal',
] as const satisfies ReadonlyArray<keyof CanonicalLLMRequest>;

/** Explicit canonical boundary, including messages + metadata-only requests. */
export function normalizeCanonicalRequest(request: CanonicalLLMRequest): CanonicalLLMRequest {
  const { metadata, routing, requirements, ...fields } = copyKnownFields(request, CANONICAL_FIELDS);
  return {
    ...fields,
    ...(routing ? { routing: copyRouting(routing) } : {}),
    messages: fields.messages.map(copyMessage),
    sampling: fields.sampling ? copyKnownFields(fields.sampling, ['temperature', 'maxTokens', 'seed']) : undefined,
    tools: fields.tools?.map(copyTool),
    ...(fields.toolMode && typeof fields.toolMode === 'object' ? { toolMode: copyKnownFields(fields.toolMode, ['toolName']) } : {}),
    builtInTools: fields.builtInTools?.map(copyBuiltInTool),
    output: fields.output ? copyKnownFields(fields.output, ['kind', 'schemaName', 'schema', 'strict']) : { kind: 'text' },
    media: fields.media?.map(part => copyKnownFields(part, ['type', 'data', 'url', 'mimeType'])),
    requirements: requirements ? {
      ...copyRoutingRequirements(requirements),
      longContext: requirements.longContext,
      builtInTools: requirements.builtInTools,
    } : undefined,
    providerOptions: copyProviderOptions(fields.providerOptions),
    metadata: metadata ? copyMetadata(metadata) : undefined,
  };
}

function copyMetadata(metadata: NonNullable<CanonicalLLMRequest['metadata']>): NonNullable<CanonicalLLMRequest['metadata']> {
  const copy = copyKnownFields(metadata, ['requestId', 'tenantId', 'gateway', 'cache', 'custom']);
  return {
    ...copy,
    ...('cache' in copy ? { cache: snapshotCache(copy.cache) } : {}),
    custom: copyCustomMetadata(copy.custom),
  };
}

function normalizeOutputFormat(format: LLMRequest['response_format'] | undefined): CanonicalOutputFormat {
  if (!format) {
    return { kind: 'text' };
  }

  if (format.type === 'json_schema') {
    return {
      kind: 'json_schema',
      schemaName: format.json_schema.name,
      schema: format.json_schema.schema,
      strict: format.json_schema.strict,
    };
  }

  return { kind: format.type };
}

function canonicalOutputToLegacy(output: CanonicalOutputFormat | undefined): LLMRequest['response_format'] {
  if (!output || output.kind === 'text') {
    return output?.kind === 'text' ? { type: 'text' } : undefined;
  }

  if (output.kind === 'json_schema') {
    return {
      type: 'json_schema',
      json_schema: {
        name: output.schemaName ?? 'response',
        schema: output.schema ?? {},
        strict: output.strict,
      },
    };
  }

  return { type: output.kind };
}

function normalizeToolMode(toolChoice: LLMRequest['toolChoice'] | undefined): CanonicalToolMode | undefined {
  if (!toolChoice) return undefined;
  if (toolChoice === 'auto' || toolChoice === 'none' || toolChoice === 'required') return toolChoice;
  return { toolName: toolChoice.function.name };
}

function canonicalToolModeToLegacy(toolMode: CanonicalToolMode | undefined): LLMRequest['toolChoice'] {
  if (!toolMode) return undefined;
  if (toolMode === 'auto' || toolMode === 'none' || toolMode === 'required') return toolMode;
  return { type: 'function', function: { name: toolMode.toolName } };
}

function normalizeProviderOptions(request: LLMRequest): CanonicalProviderOptions | undefined {
  const cloudflare: NonNullable<CanonicalProviderOptions['cloudflare']> = {};
  if (request.lora !== undefined) cloudflare.lora = request.lora;
  if (request.topP !== undefined) cloudflare.topP = request.topP;
  if (request.frequencyPenalty !== undefined) cloudflare.frequencyPenalty = request.frequencyPenalty;
  if (request.allowStructuredOutputEmulation !== undefined) cloudflare.allowStructuredOutputEmulation = request.allowStructuredOutputEmulation;

  const cerebras: NonNullable<CanonicalProviderOptions['cerebras']> = {};
  if (request.reasoning !== undefined) cerebras.reasoning = request.reasoning;
  if (request.prediction !== undefined) cerebras.prediction = request.prediction;

  const providerOptions: CanonicalProviderOptions = {};
  if (Object.keys(cloudflare).length > 0) providerOptions.cloudflare = cloudflare;
  if (Object.keys(cerebras).length > 0) providerOptions.cerebras = cerebras;

  return Object.keys(providerOptions).length > 0 ? providerOptions : undefined;
}

function normalizeRequirements(
  request: LLMRequest,
  output: CanonicalOutputFormat,
  media: CanonicalMediaPart[] | undefined,
  workload: ModelRecommendationUseCase | undefined
): CanonicalRequirements | undefined {
  const requirements: CanonicalRequirements = copyRoutingRequirements(request.routingRequirements) ?? {};
  const hasToolProtocol =
    (request.tools?.length ?? 0) > 0 ||
    request.messages.some(message =>
      (message.toolCalls?.length ?? 0) > 0 || (message.toolResults?.length ?? 0) > 0
    );

  if (hasToolProtocol) requirements.toolCalling = true;
  if (output.kind !== 'text') requirements.structuredOutput = true;
  if ((media?.length ?? 0) > 0) requirements.vision = true;
  if ((request.builtInTools?.length ?? 0) > 0) requirements.builtInTools = true;
  if (workload === 'LONG_CONTEXT') requirements.longContext = true;

  return Object.keys(requirements).length > 0 ? requirements : undefined;
}

function normalizeWorkload(value: unknown): ModelRecommendationUseCase | undefined {
  if (typeof value !== 'string') return undefined;
  const normalized = value.toUpperCase();
  return MODEL_USE_CASES.has(normalized)
    ? normalized as ModelRecommendationUseCase
    : undefined;
}

function copyMessage(message: LLMMessage | CanonicalMessage): CanonicalMessage {
  return {
    role: message.role,
    content: message.content,
    timestamp: message.timestamp,
    toolCalls: message.toolCalls?.map(copyToolCall),
    toolResults: message.toolResults?.map(copyToolResult),
    ...(message.providerContent ? { providerContent: copyProviderContent(message.providerContent) } : {}),
  };
}

function copyTool(tool: Tool): Tool {
  return {
    type: tool.type,
    function: {
      name: tool.function.name,
      description: tool.function.description,
      // Hidden entries in a schema are library markers. Direct requests leave them out too.
      parameters: {
        type: tool.function.parameters.type,
        properties: { ...tool.function.parameters.properties },
        required: tool.function.parameters.required
          ? [...tool.function.parameters.required]
          : undefined,
      },
    },
  };
}

function copyToolCall(toolCall: ToolCall): ToolCall {
  return {
    id: toolCall.id,
    type: toolCall.type,
    function: copyKnownFields(toolCall.function, ['name', 'arguments']),
  };
}

function copyToolResult(toolResult: ToolResult): ToolResult {
  return copyKnownFields(toolResult, ['id', 'output', 'error']);
}

function copyBuiltInTool(tool: BuiltInTool): BuiltInTool {
  return copyKnownFields(tool, ['type']);
}

function imageToMediaPart(image: LLMImageInput): CanonicalMediaPart {
  return {
    type: 'image',
    data: image.data,
    url: image.url,
    mimeType: image.mimeType,
  };
}

function mediaPartToImage(part: CanonicalMediaPart): LLMImageInput {
  return {
    data: part.data,
    url: part.url,
    mimeType: part.mimeType,
  };
}

function copyRecord(value: Record<string, unknown> | undefined): Record<string, unknown> | undefined {
  return value ? { ...value } : undefined;
}

// `useCase` is the only custom field this package reads, so keep it from a getter or
// hidden property too. Copying other hidden values would run unrelated getters, and
// keeping them hidden would make the request uncacheable.
function copyCustomMetadata(custom: Record<string, unknown> | undefined): Record<string, unknown> | undefined {
  const copy = copyRecord(custom);
  if (custom && copy && !Object.hasOwn(copy, 'useCase')) {
    const { useCase } = custom;
    if (useCase !== undefined) copy.useCase = useCase;
  }
  return copy;
}

function copyProviderOptions(options: CanonicalProviderOptions | undefined): CanonicalProviderOptions | undefined {
  if (!options) return undefined;
  return {
    cloudflare: options.cloudflare
      ? copyKnownFields(options.cloudflare, ['lora', 'topP', 'frequencyPenalty', 'allowStructuredOutputEmulation'])
      : undefined,
    cerebras: options.cerebras ? copyKnownFields(options.cerebras, ['reasoning', 'prediction']) : undefined,
    groq: copyRecord(options.groq),
    nvidia: copyRecord(options.nvidia),
    openai: copyRecord(options.openai),
    anthropic: copyRecord(options.anthropic),
  };
}
