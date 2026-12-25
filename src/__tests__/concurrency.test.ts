import { afterEach, describe, expect, it, vi } from 'vitest';
import { ConfigurationError, LLMProviderFactory, LLMProviders, RequestAbortedError } from '../index.js';
import { CloudflareProvider } from '../providers/cloudflare.js';
import { GroqProvider } from '../providers/groq.js';
import type { CloudflareConfig, LLMRequest } from '../types.js';
import { ConcurrencyLimiter } from '../utils/concurrency.js';
import { ResilienceContext } from '../utils/resilience-context.js';

const CF = '@cf/openai/gpt-oss-120b';
const messages: LLMRequest['messages'] = [{ role: 'user', content: 'hello' }];
const request = { model: CF, messages, maxTokens: 10 };
const answer = { response: 'hi', usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 } };
const never = () => new Promise<never>(() => {});
const caught = (promise: Promise<unknown>) => promise.then(() => { throw new Error('expected a rejection'); }, error => error);
const later = (ms = 5) => new Promise(resolve => setTimeout(resolve, ms));
const sse = (end = false) => new ReadableStream<Uint8Array>({
  start(controller) {
    controller.enqueue(new TextEncoder().encode('data: {"response":"hi"}\n\n'));
    if (end) controller.close();
  },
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
  afterEach(() => { vi.unstubAllGlobals(); vi.restoreAllMocks(); });

  it('stops sending waiting calls once the circuit breaker opens', async () => {
    vi.spyOn(Math, 'random').mockReturnValue(0); // Admit every call until the breaker is fully open.
    const run = vi.fn(async () => { await later(1); throw new Error('boom'); });
    const cf = provider(run, { enableCircuitBreaker: true, resilienceContext: new ResilienceContext() });
    const errors = await Promise.all(Array.from({ length: 20 }, () => caught(cf.generateResponse(request))));
    expect(run).toHaveBeenCalledTimes(5);
    expect(errors.filter(error => error.code === 'CIRCUIT_BREAKER_OPEN')).toHaveLength(15);
    expect(cf.getHealth().circuitBreakerState).toBe('OPEN');
  });

  it('does not queue behind a running call when the breaker is already open', async () => {
    const { run, calls } = manual();
    const resilienceContext = new ResilienceContext();
    const cf = provider(run, { enableCircuitBreaker: true, resilienceContext });
    const first = cf.generateResponse(request);
    await later();
    resilienceContext.circuitBreakers.getBreaker('cloudflare').forceOpen();
    expect(await caught(cf.generateResponse(request))).toMatchObject({ code: 'CIRCUIT_BREAKER_OPEN' });
    const reader = (await cf.streamResponse(request)).getReader();
    expect(await caught(reader.read())).toMatchObject({ code: 'CIRCUIT_BREAKER_OPEN' });
    calls[0]();
    await first;
    expect(run).toHaveBeenCalledTimes(1);
  });

  it('gives the slot back when the breaker rejects a call whose turn has come', async () => {
    const { run, calls } = manual();
    const resilienceContext = new ResilienceContext();
    const breaker = resilienceContext.circuitBreakers.getBreaker('cloudflare');
    const cf = provider(run, { enableCircuitBreaker: true, resilienceContext });
    const first = cf.generateResponse(request);
    const second = caught(cf.generateResponse(request));
    await later();
    breaker.forceOpen();
    vi.spyOn(Math, 'random').mockReturnValue(0.99); // Turned away even if the breaker is only degraded.
    calls[0]();
    await first;
    expect(await second).toMatchObject({ code: 'CIRCUIT_BREAKER_OPEN' });
    breaker.reset();
    const next = cf.generateResponse(request);
    await later();
    calls.at(-1)!();
    expect((await next).message).toBe('hi');
  });

  it.each(['success', 'failure', 'stream'])('leaves the wait out of latency metrics: %s', async kind => {
    let count = 0;
    const run = vi.fn(async () => {
      if (++count === 1) { await later(150); return answer; }
      if (kind === 'failure') throw new Error('boom');
      return kind === 'stream' ? sse(true) : answer;
    });
    const cf = provider(run, { resilienceContext: new ResilienceContext() });
    const durations: number[] = [];
    const first = cf.generateResponse(request).then(() => cf.resetMetrics());
    const second = kind === 'stream'
      ? cf.streamResponse(request).then(async stream => { for await (const _ of stream as unknown as AsyncIterable<string>); })
      : cf.generateResponse(request, { onAttempt: result => { durations.push(result.durationMs); } })
        .then(response => { expect(response.responseTime).toBeGreaterThan(100); }, () => {});
    await Promise.all([first, second]);
    expect(cf.getMetrics().requestCount).toBe(1);
    expect(cf.getMetrics().averageLatency).toBeLessThan(75);
    for (const duration of durations) expect(duration).toBeLessThan(75);
    expect(durations).toHaveLength(kind === 'stream' ? 0 : 1);
  });

  it('leaves a retry\'s wait out of its attempt duration', async () => {
    const run = vi.fn().mockRejectedValueOnce(new Error('3040: Capacity temporarily exceeded'))
      .mockImplementationOnce(async () => { await later(150); return answer; }).mockResolvedValue(answer);
    const cf = provider(run, { maxRetries: 1, retryDelay: 1 });
    vi.spyOn(cf['retryManager'] as unknown as { calculateDelay(): number }, 'calculateDelay').mockReturnValue(1);
    const durations: number[] = [];
    await Promise.all([
      cf.generateResponse(request, { onAttempt: result => { durations.push(result.durationMs); } }),
      cf.generateResponse(request),
    ]);
    expect(durations).toHaveLength(2);
    expect(durations[1]).toBeLessThan(75);
  });

  it('makes no call when aborted just after its turn comes', async () => {
    const { run } = manual();
    const cf = provider(run);
    void cf.generateResponse(request);
    const controller = new AbortController();
    const second = caught(cf.generateResponse({ ...request, signal: controller.signal }));
    await later();
    cf.updateConfig({ maxConcurrentCalls: 2 }); // Gives the second call its slot.
    controller.abort('stop');
    expect(await second).toMatchObject({ code: 'REQUEST_ABORTED', cancelled: true });
    void cf.generateResponse(request);
    await later();
    expect(run).toHaveBeenCalledTimes(2); // The first and the last: the slot was given back.
  });

  it('gives the slot back when a stream is cancelled just after its turn comes', async () => {
    const { run } = manual();
    const cf = provider(run);
    void cf.generateResponse(request);
    const reader = (await cf.streamResponse(request)).getReader();
    void reader.read();
    await later();
    cf.updateConfig({ maxConcurrentCalls: 2 });
    await reader.cancel();
    void cf.generateResponse(request);
    await later();
    expect(run).toHaveBeenCalledTimes(2);
  });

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
  it('holds a timer only while a call waits', async () => {
    vi.useFakeTimers();
    try {
      const limiter = new ConcurrencyLimiter(() => 1);
      const release = await limiter.acquire();
      expect(vi.getTimerCount()).toBe(0);
      const controller = new AbortController();
      const aborted = caught(limiter.acquire(controller.signal));
      const next = limiter.acquire();
      expect(vi.getTimerCount()).toBe(2);
      controller.abort('stop');
      await aborted;
      expect(vi.getTimerCount()).toBe(1);
      release();
      await next;
      expect(vi.getTimerCount()).toBe(0);
    } finally { vi.useRealTimers(); }
  });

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
