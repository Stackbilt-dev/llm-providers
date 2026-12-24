import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  ConfigurationError, LLMProviderFactory, RequestAbortedError, TimeoutError,
  normalizeCanonicalRequest, normalizeLLMRequest, canonicalToLLMRequest,
} from '../index.js';
import { CloudflareProvider } from '../providers/cloudflare.js';
import { GroqProvider } from '../providers/groq.js';
import type { LLMRequest } from '../types.js';
import { ResilienceContext } from '../utils/resilience-context.js';

const CF = '@cf/openai/gpt-oss-120b';
const messages: LLMRequest['messages'] = [{ role: 'user', content: 'hello' }];
const never = () => new Promise<never>(() => {});
const caught = (promise: Promise<unknown>) => promise.then(() => { throw new Error('expected a rejection'); }, error => error);
const tick = () => new Promise(resolve => setTimeout(resolve, 5));

/** Counts the listeners left on a signal. */
function tracked() {
  const controller = new AbortController();
  const { signal } = controller;
  let listeners = 0;
  const add = signal.addEventListener.bind(signal);
  const remove = signal.removeEventListener.bind(signal);
  signal.addEventListener = ((...args: Parameters<typeof add>) => { listeners++; add(...args); }) as typeof signal.addEventListener;
  signal.removeEventListener = ((...args: Parameters<typeof remove>) => { listeners--; remove(...args); }) as typeof signal.removeEventListener;
  return { controller, signal, count: () => listeners };
}

function cloudflare(run: (...args: any[]) => unknown, config: Record<string, unknown> = {}) {
  return new LLMProviderFactory({
    cloudflare: { ai: { run } as unknown as Ai, maxRetries: 0, ...config },
    stateScope: 'client',
  });
}
const ok = { response: 'hi', usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 } };
const sse = (hold: boolean) => new ReadableStream<Uint8Array>({
  start(controller) {
    controller.enqueue(new TextEncoder().encode('data: {"response":"hi"}\n\n'));
    if (!hold) { controller.enqueue(new TextEncoder().encode('data: [DONE]\n\n')); controller.close(); }
  },
});

describe('LLMRequest.signal', () => {
  const fetchMock = vi.fn();
  beforeEach(() => { fetchMock.mockReset(); vi.stubGlobal('fetch', fetchMock); });
  afterEach(() => { vi.unstubAllGlobals(); });

  it('makes no call when already aborted', async () => {
    const run = vi.fn();
    const llm = cloudflare(run);
    const reason = new Error('gone');
    const request = { model: CF, messages, signal: AbortSignal.abort(reason) };
    for (const error of [
      await caught(llm.generateResponse(request)),
      await caught(llm.generateManagedResponseStream(request)),
      await caught(llm.generateResponseWithTools(request, { execute: vi.fn() })),
      await caught(new CloudflareProvider({ ai: { run } as unknown as Ai }).generateResponse(request)),
    ]) {
      expect(error).toBeInstanceOf(RequestAbortedError);
      expect(error).toMatchObject({ code: 'REQUEST_ABORTED', cancelled: true, reason });
    }
    expect(run).not.toHaveBeenCalled();
  });

  it.each([{ signal: {} }, { signal: 'x' }])('rejects an unusable signal before any call: %o', async bad => {
    const run = vi.fn();
    const request = { model: CF, messages, ...bad } as unknown as LLMRequest;
    expect(await caught(cloudflare(run).generateResponse(request))).toBeInstanceOf(ConfigurationError);
    expect(await caught(new CloudflareProvider({ ai: { run } as unknown as Ai }).generateResponse(request)))
      .toBeInstanceOf(ConfigurationError);
    expect(run).not.toHaveBeenCalled();
  });

  it('ends a hanging Workers AI call, passes the abort on and says it may still run', async () => {
    let passed: AbortSignal | undefined;
    const { controller, signal, count } = tracked();
    const llm = cloudflare((_model, _input, options) => { passed = options.signal; return never(); });
    const error = caught(llm.generateResponse({ model: CF, messages, signal }));
    await tick();
    expect(passed!.aborted).toBe(false);
    controller.abort('stop');
    expect(await error).toMatchObject({ code: 'REQUEST_ABORTED', cancelled: false, reason: 'stop', provider: 'cloudflare' });
    expect(passed!.aborted).toBe(true);
    expect(count()).toBe(0);
  });

  it('leaves no listener after success, and passes no signal unless asked', async () => {
    const { signal, count } = tracked();
    const run = vi.fn(async (..._args: any[]) => ok);
    const llm = cloudflare(run);
    await llm.generateResponse({ model: CF, messages, signal });
    expect(count()).toBe(0);
    expect(JSON.stringify(run.mock.calls[0][1])).not.toContain('signal');
    await llm.generateResponse({ model: CF, messages });
    expect(run.mock.calls[1][2]?.signal).toBeUndefined();
  });

  it('aborts the HTTP request, without retry, fallback or a health penalty', async () => {
    let sent: AbortSignal | undefined;
    fetchMock.mockImplementation((_url, init) => { sent = init.signal; return new Promise((_, reject) => {
      init.signal.addEventListener('abort', () => reject(init.signal.reason));
    }); });
    const run = vi.fn(async () => ok);
    const onRequestError = vi.fn();
    const llm = new LLMProviderFactory({
      groq: { apiKey: 'k' }, cloudflare: { ai: { run } as unknown as Ai }, stateScope: 'client', hooks: { onRequestError },
      fallbackRules: [{ condition: 'error', fallbackProvider: 'cloudflare' }],
    });
    const controller = new AbortController();
    const error = caught(llm.generateResponse({ model: 'openai/gpt-oss-120b', messages, signal: controller.signal }));
    await tick();
    controller.abort();
    expect(await error).toMatchObject({ code: 'REQUEST_ABORTED', cancelled: true, provider: 'groq' });
    expect(sent!.aborted).toBe(true);
    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(run).not.toHaveBeenCalled();
    expect(onRequestError).toHaveBeenCalledWith(expect.objectContaining({ errorCode: 'REQUEST_ABORTED', willRetry: false }));
    const health = llm.getProvider('groq')!.getMetrics();
    expect(health.errorCount).toBe(0);
  });

  it('aborts a response body that is still downloading', async () => {
    let sent: AbortSignal | undefined;
    fetchMock.mockImplementation(async (_url, init) => {
      sent = init.signal;
      return new Response(new ReadableStream(), { headers: { 'content-type': 'application/json' } });
    });
    const controller = new AbortController();
    const provider = new GroqProvider({ apiKey: 'k', maxRetries: 0 });
    const error = caught(provider.generateResponse({ model: 'openai/gpt-oss-120b', messages, signal: controller.signal }));
    await tick();
    controller.abort();
    expect(await error).toMatchObject({ code: 'REQUEST_ABORTED', cancelled: true });
    expect(sent!.aborted).toBe(true);
  });

  it('ends a wait between retries', async () => {
    const run = vi.fn(async () => { throw new TimeoutError('cloudflare'); });
    const controller = new AbortController();
    const llm = cloudflare(run, { maxRetries: 3, retryDelay: 60_000 });
    const error = caught(llm.generateResponse({ model: CF, messages, signal: controller.signal }));
    await tick();
    controller.abort();
    expect(await error).toMatchObject({ code: 'REQUEST_ABORTED', cancelled: true });
    expect(run).toHaveBeenCalledTimes(1);
  });

  it('ends a hanging quota check and a hanging cache lookup', async () => {
    const run = vi.fn(async () => ok);
    for (const config of [
      { quotaHook: { check: never, record: async () => {} } },
      { responseCache: { get: never, put: async () => {} }, responseCacheNamespace: 'n' },
    ]) {
      const llm = new LLMProviderFactory({ cloudflare: { ai: { run } as unknown as Ai }, stateScope: 'client', ...config });
      const controller = new AbortController();
      const error = caught(llm.generateResponse({ model: CF, messages, signal: controller.signal }));
      await tick();
      controller.abort();
      expect(await error).toMatchObject({ code: 'REQUEST_ABORTED', cancelled: true });
    }
    expect(run).not.toHaveBeenCalled();
  });

  it('is not part of the response cache key', async () => {
    const store = new Map<string, string>();
    const run = vi.fn(async () => ok);
    const llm = new LLMProviderFactory({
      cloudflare: { ai: { run } as unknown as Ai }, stateScope: 'client', responseCacheNamespace: 'n',
      responseCache: { get: async key => store.get(key) ?? null, put: async (key, value) => { store.set(key, value); } },
    });
    await llm.generateResponse({ model: CF, messages });
    await llm.generateResponse({ model: CF, messages, signal: new AbortController().signal });
    await llm.generateResponse({ model: CF, messages, signal: null } as unknown as LLMRequest);
    expect(run).toHaveBeenCalledTimes(1);
    expect(store.size).toBe(1);
  });

  it('works with AbortSignal.timeout as a whole-request deadline', async () => {
    const error = await caught(cloudflare(never).generateResponse({ model: CF, messages, signal: AbortSignal.timeout(10) }));
    expect(error).toBeInstanceOf(RequestAbortedError);
    expect(error.reason.name).toBe('TimeoutError');
  });

  it('ends a stream that has not opened', async () => {
    let passed: AbortSignal | undefined;
    const controller = new AbortController();
    const llm = cloudflare((_model, _input, options) => { passed = options.signal; return never(); });
    const error = caught(llm.generateManagedResponseStream({ model: CF, messages, signal: controller.signal }));
    await tick();
    controller.abort();
    expect(await error).toMatchObject({ code: 'REQUEST_ABORTED', cancelled: false });
    expect(passed!.aborted).toBe(true);
  });

  it('ends a started stream and settles it as cancelled, even when nobody is reading', async () => {
    const { controller, signal, count } = tracked();
    const llm = cloudflare(async () => sse(true));
    const { stream, completion } = await llm.generateManagedResponseStream({ model: CF, messages, signal });
    const reader = stream.getReader();
    expect((await reader.read()).value).toBe('hi');
    controller.abort('bye');
    expect(await completion).toMatchObject({ outcome: 'cancelled', emittedChars: 2 });
    expect(await caught(reader.read())).toMatchObject({ code: 'REQUEST_ABORTED', cancelled: false, reason: 'bye' });
    expect(count()).toBe(0);
    expect(llm.getProvider('cloudflare')!.getMetrics().errorCount).toBe(0);
  });

  it('leaves a finished stream alone', async () => {
    const { controller, signal, count } = tracked();
    const { stream, completion } = await cloudflare(async () => sse(false))
      .generateManagedResponseStream({ model: CF, messages, signal });
    let text = '';
    for await (const chunk of stream as unknown as AsyncIterable<string>) text += chunk;
    expect(text).toBe('hi');
    expect((await completion).outcome).toBe('success');
    expect(count()).toBe(0);
    controller.abort();
  });

  it('stops a tool loop before the next tool', async () => {
    const controller = new AbortController();
    const call = (id: string) => ({ id, type: 'function', function: { name: 'f', arguments: '{}' } });
    const run = vi.fn(async () => ({
      choices: [{ message: { role: 'assistant', content: null, tool_calls: [call('a'), call('b')] }, finish_reason: 'tool_calls' }],
      usage: ok.usage,
    }));
    const execute = vi.fn(async () => { controller.abort(); return 'done'; });
    const error = await caught(cloudflare(run).generateResponseWithTools({
      model: CF, messages, signal: controller.signal,
      tools: [{ type: 'function', function: { name: 'f', description: '', parameters: { type: 'object' } } }],
    }, { execute }));
    expect(error).toBeInstanceOf(RequestAbortedError);
    expect(execute).toHaveBeenCalledTimes(1);
    expect(run).toHaveBeenCalledTimes(1);
  });

  it('reaches classify and analyzeImage', async () => {
    const signal = AbortSignal.abort();
    const run = vi.fn();
    const llm = cloudflare(run);
    const image = { data: 'aGk=', mimeType: 'image/png' };
    for (const error of [
      await caught(llm.classify('x', { model: CF, signal })),
      await caught(llm.classify({ model: CF, messages }, { signal })),
      await caught(llm.classify({ model: CF, messages, signal })),
      await caught(llm.analyzeImage({ image, prompt: 'x', signal })),
    ]) expect(error).toBeInstanceOf(RequestAbortedError);
    expect(run).not.toHaveBeenCalled();
  });

  it('survives canonical conversion', () => {
    const { signal } = new AbortController();
    const canonical = normalizeLLMRequest({ messages, signal });
    expect(canonical.signal).toBe(signal);
    expect(normalizeCanonicalRequest(canonical).signal).toBe(signal);
    expect(canonicalToLLMRequest(canonical).signal).toBe(signal);
    expect('signal' in normalizeLLMRequest({ messages })).toBe(false);
  });
});

describe('every HTTP provider honours the signal', () => {
  afterEach(() => { vi.unstubAllGlobals(); });
  const providers = [
    ['openai', 'gpt-4o-mini'], ['anthropic', 'claude-haiku-4-5-20251001'], ['groq', 'openai/gpt-oss-120b'],
    ['cerebras', 'zai-glm-4.7'], ['nvidia', 'nvidia/llama-3.1-nemotron-70b-instruct'],
  ];

  it.each(providers.flatMap(([name, model]) => [[name, model, false], [name, model, true]] as const))(
    '%s %s streaming=%s', async (name, model, streaming) => {
      let sent: AbortSignal | undefined;
      vi.stubGlobal('fetch', (_url: string, init: RequestInit) => { sent = init.signal!; return never(); });
      const provider = new LLMProviderFactory({ [name]: { apiKey: 'k' }, stateScope: 'client' }).getProvider(name)!;
      const controller = new AbortController();
      const request = { model, messages, signal: controller.signal };
      const error = caught(streaming
        ? provider.streamResponse!(request).then(stream => stream.getReader().read())
        : provider.generateResponse(request));
      await tick();
      controller.abort();
      expect(await error).toMatchObject({ code: 'REQUEST_ABORTED', cancelled: true, provider: name });
      expect(sent!.aborted).toBe(true);
    });
});

describe('an aborted request and provider state', () => {
  afterEach(() => { vi.unstubAllGlobals(); });

  it.each([false, true])('leaves the circuit breaker closed (streaming=%s)', async streaming => {
    const run = vi.fn(never);
    const resilienceContext = new ResilienceContext();
    const llm = new LLMProviderFactory({ cloudflare: { ai: { run } as unknown as Ai, maxRetries: 0 }, resilienceContext });
    for (let i = 0; i < 6; i++) {
      const request = { model: CF, messages, signal: AbortSignal.timeout(2) };
      expect(await caught(streaming ? llm.generateManagedResponseStream(request) : llm.generateResponse(request)))
        .toMatchObject({ code: 'REQUEST_ABORTED' });
    }
    expect(run).toHaveBeenCalledTimes(6);
    expect(resilienceContext.circuitBreakers.getBreaker('cloudflare').getState())
      .toMatchObject({ state: 'CLOSED', consecutiveFailures: 0 });
  });

  it('reports an earlier timed-out Workers AI attempt when aborted before a retry', async () => {
    const llm = cloudflare(never, { timeout: 5, maxRetries: 2, retryDelay: 60_000 });
    expect(await caught(llm.generateResponse({ model: CF, messages, signal: AbortSignal.timeout(60) })))
      .toMatchObject({ code: 'REQUEST_ABORTED', cancelled: false });
  });

  it.each([false, true])('reports it after falling back over HTTP (streaming=%s)', async streaming => {
    vi.stubGlobal('fetch', never);
    const llm = new LLMProviderFactory({
      cloudflare: { ai: { run: never } as unknown as Ai, timeout: 5, maxRetries: 0 }, groq: { apiKey: 'k' }, stateScope: 'client',
    });
    const request = { model: CF, messages, signal: AbortSignal.timeout(60) };
    expect(await caught(streaming ? llm.generateManagedResponseStream(request) : llm.generateResponse(request)))
      .toMatchObject({ code: 'REQUEST_ABORTED', cancelled: false, provider: 'groq' });
  });

  it('says nothing is running when Workers AI itself reported the timeout', async () => {
    vi.stubGlobal('fetch', async () => new Response(new ReadableStream({
      start(controller) { controller.enqueue(new TextEncoder().encode('data: {"choices":[{"delta":{"content":"hi"}}]}\n\n')); },
    })));
    const run = async () => { throw new TimeoutError('cloudflare'); };
    const llm = new LLMProviderFactory({
      cloudflare: { ai: { run } as unknown as Ai, maxRetries: 0 }, groq: { apiKey: 'k' }, stateScope: 'client',
    });
    const controller = new AbortController();
    const { stream } = await llm.generateManagedResponseStream({ model: CF, messages, signal: controller.signal });
    controller.abort();
    expect(await caught(stream.getReader().read())).toMatchObject({ cancelled: true, provider: 'groq' });
  });

  it('reports it for a started fallback stream', async () => {
    vi.stubGlobal('fetch', async () => new Response(new ReadableStream({
      start(controller) { controller.enqueue(new TextEncoder().encode('data: {"choices":[{"delta":{"content":"hi"}}]}\n\n')); },
    })));
    const llm = new LLMProviderFactory({
      cloudflare: { ai: { run: never } as unknown as Ai, timeout: 5, maxRetries: 0 }, groq: { apiKey: 'k' }, stateScope: 'client',
    });
    const controller = new AbortController();
    const { stream } = await llm.generateManagedResponseStream({ model: CF, messages, signal: controller.signal });
    controller.abort();
    expect(await caught(stream.getReader().read())).toMatchObject({ code: 'REQUEST_ABORTED', cancelled: false, provider: 'groq' });
  });
});

describe('usage recording that never finishes', () => {
  afterEach(() => { vi.unstubAllGlobals(); });
  const quotaHook = () => ({ check: async () => ({ allowed: true }), record: vi.fn(never) });

  it("doesn't hold up an abort before output", async () => {
    vi.stubGlobal('fetch', async () => new Response(new ReadableStream({
      start(controller) {
        controller.enqueue(new TextEncoder().encode('data: {"type":"message_start","message":{"usage":{"input_tokens":5}}}\n\n'));
      },
    })));
    const hook = quotaHook();
    const llm = new LLMProviderFactory({ anthropic: { apiKey: 'k' }, quotaHook: hook, stateScope: 'client' });
    expect(await caught(llm.generateManagedResponseStream({
      model: 'claude-haiku-4-5-20251001', messages, signal: AbortSignal.timeout(30),
    }))).toMatchObject({ code: 'REQUEST_ABORTED' });
    expect(hook.record).toHaveBeenCalledTimes(1);
  });

  it('still reports an abandoned Workers AI call', async () => {
    const llm = new LLMProviderFactory({
      cloudflare: { ai: { run: async () => new ReadableStream({
        start(controller) {
          controller.enqueue(new TextEncoder().encode('data: {"usage":{"prompt_tokens":5,"completion_tokens":0,"total_tokens":5}}\n\n'));
        },
      }) } as unknown as Ai, streamBodyTimeout: 10 },
      quotaHook: quotaHook(), stateScope: 'client',
    });
    expect(await caught(llm.generateManagedResponseStream({ model: CF, messages, signal: AbortSignal.timeout(80) })))
      .toMatchObject({ code: 'REQUEST_ABORTED', cancelled: false });
  });

  it('closes a finished stream normally when the signal aborts', async () => {
    const hook = quotaHook();
    const llm = new LLMProviderFactory({
      cloudflare: { ai: { run: async () => sse(false) } as unknown as Ai }, quotaHook: hook, stateScope: 'client',
    });
    const { stream } = await llm.generateManagedResponseStream({ model: CF, messages, signal: AbortSignal.timeout(50) });
    const reader = stream.getReader();
    expect((await reader.read()).value).toBe('hi');
    expect((await reader.read()).done).toBe(true);
    expect(hook.record).toHaveBeenCalledTimes(1);
  });
});

describe('TimeoutError.cancelled', () => {
  afterEach(() => { vi.unstubAllGlobals(); });

  it('is false on Workers AI, true over HTTP and unset when the provider timed out', async () => {
    expect(await caught(cloudflare(never, { timeout: 5 }).generateResponse({ model: CF, messages, allowFallback: false })))
      .toMatchObject({ code: 'TIMEOUT', cancelled: false });
    vi.stubGlobal('fetch', (_url: string, init: RequestInit) => new Promise((_, reject) => {
      init.signal!.addEventListener('abort', () => reject(new DOMException('aborted', 'AbortError')));
    }));
    expect(await caught(new GroqProvider({ apiKey: 'k', maxRetries: 0, timeout: 5 })
      .generateResponse({ model: 'openai/gpt-oss-120b', messages }))).toMatchObject({ code: 'TIMEOUT', cancelled: true });
    expect(new TimeoutError('groq').cancelled).toBeUndefined();
  });

  it('asks the binding to stop a timed-out attempt when the request has a signal', async () => {
    let passed: AbortSignal | undefined;
    const llm = cloudflare((_model, _input, options) => { passed = options.signal; return never(); }, { timeout: 5 });
    const { signal } = new AbortController();
    expect(await caught(llm.generateResponse({ model: CF, messages, signal }))).toMatchObject({ code: 'TIMEOUT' });
    expect(passed!.aborted).toBe(true);
  });
});
