import {
  CapacityExceededError, InvalidRequestError, LLMProviderError, ModelNotFoundError, QuotaExceededError, TimeoutError,
} from '../errors.js';

/**
 * Codes from https://developers.cloudflare.com/workers-ai/platform/errors/ (checked
 * 2026-12-23). The binding throws an Error whose message starts with the code, as in
 * "3040: Capacity temporarily exceeded". Codes that need no special handling, such as
 * account restrictions (403), are left out and keep the binding's own error.
 */
function typedError(code: string, message: string, model: string): LLMProviderError | undefined {
  switch (code) {
    case '3040': // Out of capacity
      return new CapacityExceededError('cloudflare', message);
    case '3036': // Daily free allocation used up
      return new QuotaExceededError('cloudflare', message);
    case '3007': // Timeout
      return new TimeoutError('cloudflare', message);
    case '3003': // Incomplete request
    case '3006': // Request too large
    case '5004': // Invalid data
    case '5005': // LoRA unsupported
      return new InvalidRequestError('cloudflare', message);
    case '3042': // Invalid model ID
    case '5007': // No such model
    case '5028': { // Model deprecated
      const error = new ModelNotFoundError('cloudflare', model);
      error.message += ` (${message})`;
      return error;
    }
    default:
      return undefined;
  }
}

/** Turn an error thrown by the Workers AI binding into a typed one, where it is recognised. */
export function mapWorkersAIError(error: unknown, model: string): unknown {
  if (!(error instanceof Error) || error instanceof LLMProviderError) return error;
  const code = /^(?:\w*Error: )?(\d{4}): /.exec(error.message)?.[1];
  // Schema validation failures say "Bad input: ...", with or without a code.
  const typed = (code !== undefined ? typedError(code, error.message, model) : undefined)
    ?? (error.message.includes('Bad input') ? new InvalidRequestError('cloudflare', error.message) : undefined);
  if (!typed) return error;
  Object.defineProperty(typed, 'cause', { value: error, configurable: true, writable: true });
  return typed;
}
