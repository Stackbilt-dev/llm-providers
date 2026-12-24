import { afterEach, describe, expect, it, vi } from 'vitest';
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

  describe('with other providers configured', () => {
    afterEach(() => { vi.unstubAllGlobals(); });
    const order = async (message: string, streaming: boolean, options: Record<string, unknown> = {}, extra = {}) => {
      const calls: string[] = [];
      vi.stubGlobal('fetch', async (url: string) => {
        calls.push(/anthropic|groq|cerebras/.exec(String(url))![0]);
        return Response.json({ error: { message: 'down' } }, { status: 503 });
      });
      const other = { apiKey: 'k', maxRetries: 0 };
      const llm = new LLMProviderFactory({
        cloudflare: { ai: { run: async () => { calls.push('cloudflare'); throw bindingError(message); } } as unknown as Ai, maxRetries: 0 },
        anthropic: other, groq: other, cerebras: other, resilienceContext: new ResilienceContext(), ...options,
      });
      await caught(streaming ? llm.generateManagedResponseStream({ ...request, ...extra }) : llm.generateResponse({ ...request, ...extra }));
      return calls;
    };

    it.each([false, true])('falls back to Anthropic first by default (streaming=%s)', async streaming => {
      for (const code of ['3040', '3007', '3036']) {
        expect((await order(`${code}: x`, streaming)).slice(0, 2)).toEqual(['cloudflare', 'anthropic']);
      }
    });

    it.each([false, true])('falls back without rules, unless the request forbids it (streaming=%s)', async streaming => {
      expect((await order('3040: x', streaming, { fallbackRules: [] })).length).toBeGreaterThan(1);
      expect(await order('3040: x', streaming, { fallbackRules: [] }, { allowFallback: false })).toEqual(['cloudflare']);
      expect(await order('3006: x', streaming, { fallbackRules: [] })).toEqual(['cloudflare']);
    });
  });

  it('retries capacity errors without streaming only', async () => {
    const run = vi.fn(async () => { throw bindingError('3040: busy'); });
    await caught(setup(run, { maxRetries: 3 }).llm.generateManagedResponseStream(request));
    expect(run).toHaveBeenCalledTimes(1);
  });

  it('types an error raised after a stream opened, for the circuit breaker too', async () => {
    const { llm, failures } = setup(async () => new ReadableStream({
      pull(controller) { controller.error(bindingError('3006: too large')); },
    }));
    expect(await caught(llm.generateManagedResponseStream(request))).toBeInstanceOf(InvalidRequestError);
    expect(failures()).toBe(0);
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
    expect(await caught(llm.generateResponse(request))).toMatchObject({
      code: 'ALL_PROVIDERS_FAILED', message: expect.stringContaining('cloudflare: QUOTA_EXHAUSTED'),
    });
    expect(run).toHaveBeenCalledTimes(1);
  });
});
