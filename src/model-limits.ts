import { estimateRequestInputTokens, resolveModelId, MODEL_CATALOG } from './model-catalog.js';
import type { ProviderName } from './model-catalog.js';
import type { LLMRequest } from './types.js';
import { resolveOutputTokens } from './utils/context-window.js';
import type { OutputTokensSource } from './utils/context-window.js';
import { inputTokenCountSource } from './utils/input-token-count.js';

export interface CheckModelLimitsOptions {
  /**
   * The provider that will serve the model. Set it for a model several providers
   * host, since their windows can differ; otherwise the first catalog entry is used.
   */
  provider?: ProviderName;
  /** Your `CloudflareConfig.defaultMaxTokens`, if set. Used only for Workers AI models. */
  defaultMaxTokens?: number;
}

/** How a request's size compares with a model's context window. See `checkModelLimits`. */
export interface ModelLimitsCheck {
  provider: ProviderName;
  /** The catalog model, after any correction of an outdated model ID. */
  model: string;
  /** The model's context window in tokens, from the catalog. */
  contextWindow: number;
  /** `LLMRequest.inputTokenCount` when valid, else the package's estimate. */
  inputTokens: number;
  inputTokensSource: 'caller' | 'mixed' | 'estimate';
  /** The output limit that applies to the request; 0 when none is known. */
  outputTokens: number;
  outputTokensSource: OutputTokensSource;
  /** `inputTokens + outputTokens`. */
  totalTokens: number;
  /** Whether `totalTokens` is within the context window. */
  fits: boolean;
  /**
   * The part of the window the input leaves free, never negative: the largest
   * `maxTokens` that still fits. A provider may set a lower maximum of its own.
   */
  availableOutputTokens: number;
}

/**
 * Compares a request's input plus its output limit with a model's context window,
 * without calling anything. Use it to size a prompt or `maxTokens` before a call.
 * Without `inputTokenCount` the input is an estimate from the text of the messages and
 * system prompt; tool definitions and images aren't counted.
 *
 * Takes a legacy request: convert a canonical one with `canonicalToLLMRequest` first.
 * Returns undefined for a model (or provider and model) that isn't in the catalog.
 * Checks `model`, not `request.model`. Never throws for an unusable
 * `inputTokenCount`; like the other catalog helpers, it uses the estimate instead.
 */
export function checkModelLimits(
  model: string,
  request: Partial<LLMRequest>,
  options: CheckModelLimitsOptions = {}
): ModelLimitsCheck | undefined {
  const id = resolveModelId(model);
  const entry = MODEL_CATALOG.find(candidate =>
    candidate.model === id && (options.provider === undefined || candidate.provider === options.provider));
  if (!entry) return undefined;

  const contextWindow = entry.capabilities.maxContextLength;
  const inputTokens = estimateRequestInputTokens(request);
  const output = resolveOutputTokens(entry, request, options.defaultMaxTokens);
  const totalTokens = inputTokens + output.outputTokens;
  return {
    provider: entry.provider,
    model: entry.model,
    contextWindow,
    inputTokens,
    inputTokensSource: inputTokenCountSource(request),
    ...output,
    totalTokens,
    fits: totalTokens <= contextWindow,
    availableOutputTokens: Math.max(0, contextWindow - inputTokens),
  };
}
