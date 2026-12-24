import { ConfigurationError } from '../errors.js';
import type { ModelCatalogEntry, ModelRecommendationUseCase } from '../model-catalog.js';
import { cloudflareReasoningEffortCapability } from '../providers/cloudflare-reasoning.js';
import { LLAMA_VISION_RAW_MAX_TOKENS, LLAMA_VISION_RAW_MODELS } from '../providers/cloudflare-output-limits.js';
import type { LLMRequest } from '../types.js';

/**
 * For `contextWindowModelSwitch`: the highest-ranked model of `provider` whose context
 * window holds `requiredTokens`, a number or a function of the model (the estimated
 * input plus the output to reserve), or undefined if it has none.
 *
 * `ranked` should be `rankModels` for the provider, with the request and the use case
 * its planned model was chosen for, so every candidate already passed the request's
 * compatibility checks: vision, tools, structured output, and no retired,
 * thinking-only or explicit-only models. A candidate must also:
 * - be `active` (not a deprecated `compatibility` model);
 * - suit the use case or be tagged `LONG_CONTEXT`, so a plain request isn't moved
 *   onto, say, a research-only model;
 * - for a `reasoning.strict` request, accept the requested effort exactly, which only
 *   Cloudflare models can.
 */
export function largerOwnModel(
  ranked: readonly ModelCatalogEntry[],
  provider: string,
  useCase: ModelRecommendationUseCase,
  requiredTokens: number | ((entry: ModelCatalogEntry) => number),
  request: Pick<LLMRequest, 'reasoning'>,
): ModelCatalogEntry | undefined {
  const strictEffort = request.reasoning?.strict === true ? request.reasoning.effort : undefined;
  return ranked.find(entry =>
    entry.provider === provider
    && entry.lifecycle === 'active'
    && (typeof requiredTokens === 'number' ? requiredTokens : requiredTokens(entry)) <= entry.capabilities.maxContextLength
    && (entry.useCases.includes(useCase) || entry.useCases.includes('LONG_CONTEXT'))
    && (strictEffort === undefined
      || (entry.provider === 'cloudflare' && (cloudflareReasoningEffortCapability(entry.model)?.exact.includes(strictEffort) ?? false)))
  );
}

/** Output tokens a switch target must also hold: a valid `maxTokens`, else none. */
export function requestedOutputTokens(maxTokens: unknown): number {
  return typeof maxTokens === 'number' && Number.isSafeInteger(maxTokens) && maxTokens > 0 ? maxTokens : 0;
}

/**
 * Where an output limit came from: the request's `maxTokens`; the configured
 * `CloudflareConfig.defaultMaxTokens`; the 512 the Cloudflare adapter sends for images
 * on Llama 3.2 Vision; the model's documented default in the catalog; or `'none'` when
 * no limit is known (counted as 0).
 */
export type OutputTokensSource = 'request' | 'configured-default' | 'adapter-default' | 'model-default' | 'none';

/** What to count for a `maxTokens` value: rounded up if fractional, and 0 if not a positive number. */
function countedMaxTokens(value: unknown): number {
  const parsed = typeof value === 'string' && value.trim() !== '' ? Number(value) : value;
  return typeof parsed === 'number' && Number.isFinite(parsed) && parsed > 0 ? Math.ceil(parsed) : 0;
}

/**
 * The output limit in effect for a request on a catalog model, in the order the
 * Cloudflare adapter applies them. `maxTokens` isn't validated before it is sent, so
 * values the types don't allow (a fraction, numeric text) are counted rather than
 * ignored. `null` counts as unset.
 */
export function resolveOutputTokens(
  entry: Pick<ModelCatalogEntry, 'provider' | 'model' | 'capabilities'>,
  request: Pick<LLMRequest, 'maxTokens' | 'images'>,
  cloudflareDefault: unknown,
): { outputTokens: number; outputTokensSource: OutputTokensSource } {
  const maxTokens: unknown = request.maxTokens;
  if (maxTokens !== undefined && maxTokens !== null) {
    const counted = countedMaxTokens(maxTokens);
    return { outputTokens: counted, outputTokensSource: counted > 0 ? 'request' : 'none' };
  }
  if (entry.provider === 'cloudflare') {
    const configured = requestedOutputTokens(cloudflareDefault);
    if (configured > 0) return { outputTokens: configured, outputTokensSource: 'configured-default' };
    if (LLAMA_VISION_RAW_MODELS.has(entry.model) && (request.images?.length ?? 0) > 0) {
      return { outputTokens: LLAMA_VISION_RAW_MAX_TOKENS, outputTokensSource: 'adapter-default' };
    }
  }
  const documented = entry.capabilities.defaultMaxTokens;
  return documented !== undefined
    ? { outputTokens: documented, outputTokensSource: 'model-default' }
    : { outputTokens: 0, outputTokensSource: 'none' };
}

/**
 * Rejects a misspelt `contextWindowPinCheck` mode, which would otherwise silently turn
 * the check off.
 */
export function assertContextWindowPinCheck(value: unknown): void {
  if (typeof value === 'string' && value !== 'input-and-output') {
    throw new ConfigurationError('factory', "contextWindowPinCheck must be true, false or 'input-and-output'");
  }
}
