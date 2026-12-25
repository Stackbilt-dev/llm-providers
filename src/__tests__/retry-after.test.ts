import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { CircuitBreakerOpenError, LLMErrorFactory, LLMProviderFactory, RateLimitError, RetryManager } from '../index.js';
import { CloudflareProvider } from '../providers/cloudflare.js';
import { GroqProvider } from '../providers/groq.js';
import type { LLMRequest } from '../types.js';

const messages: LLMRequest['messages'] = [{ role: 'user', content: 'hello' }];
const GROQ = 'openai/gpt-oss-120b';
const NOW = Date.UTC(2026, 11, 24, 12, 0, 0);
const limited = (retryAfter?: string, status = 429) => new Response('{"error":{"message":"slow down"}}', {
  status, headers: { 'content-type': 'application/json', ...(retryAfter === undefined ? {} : { 'retry-after': retryAfter }) },
});
const settle = async (promise: Promise<unknown>) => {
  const result = promise.then(value => ({ value }), error => ({ error }));
  await vi.runAllTimersAsync();
  return result as Promise<{ value?: any; error?: any }>;
};

describe('retryAfterSec', () => {
  beforeEach(() => { vi.useFakeTimers({ now: NOW }); vi.spyOn(Math, 'random').mockReturnValue(0); });
  afterEach(() => { vi.useRealTimers(); vi.restoreAllMocks(); vi.unstubAllGlobals(); });

  it.each([
    ['7', 7], [' 0 ', 0], ['1.5', 1.5],
    ['Thu, 24 Dec 2026 12:00:30 GMT', 30], ['Thu, 24 Dec 2026 11:00:00 GMT', 0],
    ['', undefined], ['-5', undefined], ['soon', undefined], ['1e3', undefined], ['2027', 2027], [undefined, undefined],
  ])('reads Retry-After %o as %o', async (header, seconds) => {
    expect((await LLMErrorFactory.fromFetchResponse('groq', limited(header))).retryAfterSec).toBe(seconds);
  });

  it('is read for any failed response, such as a 503', async () => {
    expect(await LLMErrorFactory.fromFetchResponse('groq', limited('3', 503))).toMatchObject({ code: 'SERVER_ERROR', retryAfterSec: 3 });
  });

  const attempts = async (responses: Response[], maxRetries = 1) => {
    const start = Date.now();
    const times: number[] = [];
    vi.stubGlobal('fetch', vi.fn(async () => { times.push(Date.now() - start); return responses.shift()!; }));
    const groq = new GroqProvider({ apiKey: 'k', maxRetries, enableCircuitBreaker: false });
    return { ...(await settle(groq.generateResponse({ messages, model: GROQ }))), times };
  };

  it('waits as long as asked, but no less than the usual backoff', async () => {
    expect((await attempts([limited('12'), limited()])).times).toEqual([0, 12_000]);
    expect((await attempts([limited('0'), limited()])).times[1]).toBe((await attempts([limited(), limited()])).times[1]);
    expect((await attempts([limited('30'), limited()])).times).toHaveLength(2);
  });

  it('does not retry when asked to wait over 30 seconds, and says how long', async () => {
    const { times, error } = await attempts([limited('31')], 3);
    expect(times).toEqual([0]);
    expect(error).toBeInstanceOf(RateLimitError);
    expect(error.retryAfterSec).toBe(31);
  });

  it('falls back at once when asked to wait too long', async () => {
    vi.stubGlobal('fetch', vi.fn(async (url: string) => String(url).includes('groq') ? limited('600') : new Response('{}', { status: 400 })));
    const llm = new LLMProviderFactory({ groq: { apiKey: 'k' }, cerebras: { apiKey: 'k' }, stateScope: 'client' });
    await settle(llm.generateResponse({ messages, model: 'llama-3.3-70b-versatile' }));
    expect(vi.mocked(fetch).mock.calls.map(([url]) => String(url).includes('groq'))).toEqual([true, false]);
    expect(Date.now()).toBe(NOW);
  });

  it('stays unset for Workers AI, which keeps its usual backoff', async () => {
    const run = vi.fn(async () => { throw new Error('3040: Capacity temporarily exceeded, please try again.'); });
    const cf = new CloudflareProvider({ ai: { run } as unknown as Ai, maxRetries: 3 });
    const { error } = await settle(cf.generateResponse({ messages, model: '@cf/openai/gpt-oss-120b' }));
    expect(error).toMatchObject({ name: 'CapacityExceededError' });
    expect(error.retryAfterSec).toBeUndefined();
    expect(run).toHaveBeenCalledTimes(4);
    expect(Date.now() - NOW).toBe(6_000);
  });

  it("ignores a circuit breaker's own estimate, as before", async () => {
    const fn = vi.fn(async () => { throw new CircuitBreakerOpenError('groq', 60, 3); });
    await settle(new RetryManager({ maxRetries: 1, initialDelay: 10 }).execute(fn));
    expect(fn).toHaveBeenCalledTimes(2);
  });
});
