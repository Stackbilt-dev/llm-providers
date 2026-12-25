import { afterEach, describe, expect, it, vi } from 'vitest';
import { ConfigurationError, LLMProviderFactory, LLMProviders, RequestAbortedError } from '../index.js';
import { CloudflareProvider } from '../providers/cloudflare.js';
import { GroqProvider } from '../providers/groq.js';
import type { CloudflareConfig, LLMRequest } from '../types.js';
import { ConcurrencyLimiter } from '../utils/concurrency.js';

const CF = '@cf/openai/gpt-oss-120b';
const messages: LLMRequest['messages'] = [{ role: 'user', content: 'hello' }];
const request = { model: CF, messages, maxTokens: 10 };
const answer = { response: 'hi', usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 } };
const never = () => new Promise<never>(() => {});
const caught = (promise: Promise<unknown>) => promise.then(() => { throw new Error('expected a rejection'); }, error => error);
const later = (ms = 5) => new Promise(resolve => setTimeout(resolve, ms));
const sse = () => new ReadableStream<Uint8Array>({
  start(controller) { controller.enqueue(new TextEncoder().encode('data: {"response":"hi"}\n\n')); },
});

/** A binding whose calls finish when told to. */
function manual() {
  const calls: Array<(value?: unknown) => void> = [];
  const run = vi.fn((..._args: unknown[]) => new Promise(resolve => { calls.push((value = answer) => resolve(value)); }));
  return { run, calls };
}
const options = (run: unknown, config: Partial<CloudflareConfig> = {}): CloudflareConfig => ({
  ai: { run } as unknown as Ai, maxRetries: 0, enableCircuitBreaker: false, maxConcurrentCalls: 1, ...config,
});
const provider = (run: unknown, config: Partial<CloudflareConfig> = {}) => new CloudflareProvider(options(run, config));

describe('maxConcurrentCalls', () => {
  afterEach(() => { vi.unstubAllGlobals(); });

  it('runs up to the limit and starts the rest in order', async () => {
    const { run, calls } = manual();
    const cf = provider(run, { maxConcurrentCalls: 2 });
    const all = Promise.all(['a', 'b', 'c', 'd'].map(content =>
      cf.generateResponse({ ...request, messages: [{ role: 'user', content }] })));
    await later();
    expect(run).toHaveBeenCalledTimes(2);
    calls[1]();
    await later();
    expect(run).toHaveBeenCalledTimes(3);
    expect(JSON.stringify(run.mock.calls[2])).toContain('"content":"c"');
    calls[0](); calls[2]();
    await later();
    calls[3]();
    expect(await all).toHaveLength(4);
  });

  it('has no limit by default, and counts each client separately', async () => {
    const { run } = manual();
    const open = provider(run, { maxConcurrentCalls: undefined });
    for (let i = 0; i < 5; i++) void open.generateResponse(request);
    await later();
    expect(run).toHaveBeenCalledTimes(5);
    void provider(run).generateResponse(request);
    void provider(run).generateResponse(request);
    await later();
    expect(run).toHaveBeenCalledTimes(7);
  });

  it('frees the slot after a failure or a timeout, and does not count the wait towards the timeout', async () => {
    const run = vi.fn().mockRejectedValueOnce(new Error('boom')).mockImplementationOnce(never)
      .mockImplementation(async () => { await later(20); return answer; });
    const cf = provider(run, { timeout: 40 });
    const [failed, timedOut, ...rest] = await Promise.allSettled(Array.from({ length: 5 }, () => cf.generateResponse(request)));
    expect(failed).toMatchObject({ status: 'rejected' });
    expect(timedOut).toMatchObject({ status: 'rejected', reason: { code: 'TIMEOUT' } });
    expect(rest.map(result => result.status)).toEqual(['fulfilled', 'fulfilled', 'fulfilled']);
  });

  it('does not hold a slot between retries', async () => {
    const run = vi.fn().mockRejectedValueOnce(new Error('3040: Capacity temporarily exceeded')).mockResolvedValue(answer);
    const cf = provider(run, { maxRetries: 1, retryDelay: 1 });
    const order: string[] = [];
    await Promise.all([
      cf.generateResponse(request).then(() => order.push('retried')),
      cf.generateResponse(request).then(() => order.push('other')),
    ]);
    expect(order).toEqual(['other', 'retried']);
  });

  it('ends a wait when the signal aborts: no call, no recorded cost, no lost slot', async () => {
    const { run, calls } = manual();
    const record = vi.fn(async () => {});
    const llm = new LLMProviderFactory({
      cloudflare: options(run), stateScope: 'client', quotaHook: { check: async () => ({ allowed: true }), record },
    });
    const first = llm.generateResponse(request);
    await later();
    const controller = new AbortController();
    const waiting = [
      caught(llm.generateResponse({ ...request, signal: controller.signal })),
      caught(llm.generateManagedResponseStream({ ...request, signal: controller.signal })),
    ];
    await later();
    controller.abort('stop');
    for (const error of await Promise.all(waiting)) {
      expect(error).toBeInstanceOf(RequestAbortedError);
      expect(error).toMatchObject({ cancelled: true, reason: 'stop' });
    }
    expect(run).toHaveBeenCalledTimes(1);
    expect(record).not.toHaveBeenCalled();
    calls[0]();
    await first;
    const next = llm.generateResponse(request);
    await later();
    calls[1]();
    await next;
  });

  it('counts a stream until it ends or is cancelled, and starts its deadline after the wait', async () => {
    const run = vi.fn(async (_model: string, input: { stream?: boolean }) => input.stream ? sse() : answer);
    const cf = provider(run, { timeout: 30 });
    const reader = (await cf.streamResponse(request)).getReader();
    expect((await reader.read()).value).toBe('hi');
    const second = (await cf.streamResponse(request)).getReader();
    const read = second.read();
    const third = cf.generateResponse(request);
    await later(60);
    expect(run).toHaveBeenCalledTimes(1);
    await reader.cancel();
    expect((await read).value).toBe('hi');
    expect(run).toHaveBeenCalledTimes(2);
    await second.cancel();
    expect((await third).message).toBe('hi');
  });

  it('gives up its place when a waiting stream is cancelled', async () => {
    const { run, calls } = manual();
    const cf = provider(run);
    const first = cf.generateResponse(request);
    const reader = (await cf.streamResponse(request)).getReader();
    void reader.read();
    await later();
    await reader.cancel();
    calls[0]();
    await first;
    const next = cf.generateResponse(request);
    await later();
    calls[1]();
    await next;
    expect(run).toHaveBeenCalledTimes(2);
  });

  it('applies to HTTP providers', async () => {
    const replies: Array<() => void> = [];
    const fetchMock = vi.fn(() => new Promise<Response>(resolve => replies.push(() => resolve(new Response('{}', { status: 400 })))));
    vi.stubGlobal('fetch', fetchMock);
    const groq = new GroqProvider({ apiKey: 'k', maxRetries: 0, enableCircuitBreaker: false, maxConcurrentCalls: 1 });
    const calls = [1, 2].map(() => caught(groq.generateResponse({ messages, model: 'openai/gpt-oss-120b' })));
    await later();
    expect(fetchMock).toHaveBeenCalledTimes(1);
    replies[0]();
    await calls[0];
    await later();
    expect(fetchMock).toHaveBeenCalledTimes(2);
    replies[1]();
    await calls[1];
  });

  it('starts waiting calls when updateConfig raises the limit', async () => {
    const { run } = manual();
    const cf = provider(run);
    for (let i = 0; i < 3; i++) void cf.generateResponse(request);
    await later();
    expect(run).toHaveBeenCalledTimes(1);
    cf.updateConfig({ maxConcurrentCalls: 3 });
    await later();
    expect(run).toHaveBeenCalledTimes(3);
  });

  it.each([0, -1, 1.5, NaN, Infinity, '2', null])('rejects %s', value => {
    const bad = { maxConcurrentCalls: value as unknown as number };
    const good = { groq: { apiKey: 'k' } };
    expect(() => provider(never, bad)).toThrow(ConfigurationError);
    expect(() => provider(never).updateConfig(bad)).toThrow(ConfigurationError);
    expect(() => new LLMProviders({ ...good, cloudflare: options(never, bad) })).toThrow(/maxConcurrentCalls/);
    expect(() => new LLMProviderFactory(good).updateConfig({ groq: { apiKey: 'k', ...bad } })).toThrow(/maxConcurrentCalls/);
  });
});

describe('ConcurrencyLimiter', () => {
  it('ignores a second release and rejects an aborted signal', async () => {
    const limiter = new ConcurrencyLimiter(() => 1);
    const release = await limiter.acquire();
    release(); release();
    await limiter.acquire();
    let started = false;
    void limiter.acquire().then(() => { started = true; });
    await later();
    expect(started).toBe(false);
    expect(await caught(limiter.acquire(AbortSignal.abort('x')))).toBe('x');
  });
});
