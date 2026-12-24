import { describe, expect, it, vi } from 'vitest';
import {
  CapacityExceededError, InvalidRequestError, LLMProviderError, LLMProviderFactory, ModelNotFoundError,
  QuotaExceededError, RateLimitError, TimeoutError,
} from '../index.js';
import { ResilienceContext } from '../utils/resilience-context.js';

const model = '@cf/openai/gpt-oss-120b';
const request = { model, messages: [{ role: 'user' as const, content: 'hello' }] };
const ok = { response: 'hi', usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 } };
const caught = (promise: Promise<unknown>) => promise.then(() => { throw new Error('expected a rejection'); }, error => error);

/** Shaped as workerd's ai-api.ts builds it: `<internalCode>: <description>`. */
function bindingError(message: string) {
  const error = new Error(message);
  error.name = 'AiError';
  return error;
}
function setup(run: (...args: any[]) => unknown, config: Record<string, unknown> = {}) {
  const resilienceContext = new ResilienceContext();
  const llm = new LLMProviderFactory({
    cloudflare: { ai: { run } as unknown as Ai, maxRetries: 0, retryDelay: 1, ...config }, resilienceContext,
  });
  const failures = () => resilienceContext.circuitBreakers.getBreaker('cloudflare').getState().consecutiveFailures;
  return { llm, failures };
}

describe('Workers AI binding errors', () => {
  it.each([
    ['3040', CapacityExceededError, 'RATE_LIMIT', true, 1],
    ['3036', QuotaExceededError, 'QUOTA_EXCEEDED', false, 0],
    ['3007', TimeoutError, 'TIMEOUT', true, 1],
    ['3003', InvalidRequestError, 'INVALID_REQUEST', false, 0],
    ['3006', InvalidRequestError, 'INVALID_REQUEST', false, 0],
    ['5004', InvalidRequestError, 'INVALID_REQUEST', false, 0],
    ['5005', InvalidRequestError, 'INVALID_REQUEST', false, 0],
    ['3042', ModelNotFoundError, 'MODEL_NOT_FOUND', false, 0],
    ['5007', ModelNotFoundError, 'MODEL_NOT_FOUND', false, 0],
    ['5028', ModelNotFoundError, 'MODEL_NOT_FOUND', false, 0],
  ] as const)('types code %s, streaming or not', async (code, type, errorCode, retryable, breakerFailures) => {
    for (const streaming of [false, true]) {
      const original = bindingError(`${code}: details here`);
      const { llm, failures } = setup(async () => { throw original; });
      const error = await caught(streaming ? llm.generateManagedResponseStream(request) : llm.generateResponse(request));
      expect(error).toBeInstanceOf(type);
      expect(error).toMatchObject({ code: errorCode, retryable, provider: 'cloudflare', cause: original });
      expect(error.message).toContain('details here');
      expect(failures()).toBe(breakerFailures);
    }
  });

  it.each(['5018: not allowed', '9999: new', 'internal server error', 'took 3040: tokens', '30401: other'])(
    'leaves "%s" as thrown', async message => {
      const original = bindingError(message);
      expect(await caught(setup(async () => { throw original; }).llm.generateResponse(request))).toBe(original);
    });

  it('reads the code behind an error-name prefix, and types an uncoded or unknown-coded bad input', async () => {
    const type = async (message: string) => caught(setup(async () => { throw bindingError(message); }).llm.generateResponse(request));
    expect(await type('AiError: 3040: busy')).toBeInstanceOf(CapacityExceededError);
    expect(await type('Bad input: x')).toBeInstanceOf(InvalidRequestError);
    expect(await type('5006: Error: Bad input: x')).toBeInstanceOf(InvalidRequestError);
  });

  it('keeps a typed error thrown by a wrapped binding', async () => {
    const original = new LLMProviderError('3040: mine', 'CUSTOM', 'cloudflare');
    expect(await caught(setup(async () => { throw original; }).llm.generateResponse(request))).toBe(original);
  });

  it('retries out of capacity', async () => {
    vi.useFakeTimers();
    try {
      const run = vi.fn().mockRejectedValueOnce(bindingError('3040: busy')).mockResolvedValue(ok);
      const response = setup(run, { maxRetries: 1 }).llm.generateResponse(request);
      await vi.runAllTimersAsync();
      expect((await response).message).toBe('hi');
      expect(run).toHaveBeenCalledTimes(2);
    } finally { vi.useRealTimers(); }
  });

  it('is still a RateLimitError for existing handling', () => {
    const error = new CapacityExceededError('cloudflare');
    expect(error).toBeInstanceOf(RateLimitError);
    expect(error).toMatchObject({ name: 'CapacityExceededError', code: 'RATE_LIMIT', statusCode: 429, rateLimited: true });
  });

  it('stops calling Workers AI once the daily allocation is used up', async () => {
    const run = vi.fn(async () => { throw bindingError('3036: used up'); });
    const { llm } = setup(run);
    await caught(llm.generateResponse(request));
    expect(llm.getExhaustedProviders()).toContain('cloudflare');
    expect(await caught(llm.generateResponse({ ...request, allowFallback: false }))).toMatchObject({ code: 'NO_ROUTE' });
    expect(run).toHaveBeenCalledTimes(1);
  });
});
