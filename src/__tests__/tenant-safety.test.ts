import { beforeEach, describe, expect, it, vi } from 'vitest';
import { LLMProviderFactory } from '../factory';
import { QuotaDeniedError, QuotaExceededError } from '../index';
import { CloudflareProvider } from '../providers/cloudflare';
import { AnthropicProvider } from '../providers/anthropic';
import { defaultCircuitBreakerManager } from '../utils/circuit-breaker';
import { defaultExhaustionRegistry } from '../utils/exhaustion';
import { deriveResponseCacheKey } from '../utils/response-cache';
import type { LLMRequest, LLMResponse } from '../types';

const request: LLMRequest = {
  messages: [{ role: 'user', content: 'Private prompt' }],
  model: '@cf/meta/llama-3.1-8b-instruct', tenantId: 'tenant-a',
};
const response: LLMResponse = {
  message: 'fresh answer', model: request.model!, provider: 'cloudflare', responseTime: 1,
  usage: { inputTokens: 10, outputTokens: 2, totalTokens: 12, cost: 0.001 },
};

function setup(extra: Partial<ConstructorParameters<typeof LLMProviderFactory>[0]> = {}) {
  const entries = new Map<string, string>();
  const cache = {
    get: vi.fn(async (key: string) => entries.get(key) ?? null),
    put: vi.fn(async (key: string, value: string) => { entries.set(key, value); }),
  };
  const factory = new LLMProviderFactory({
    cloudflare: { ai: { run: vi.fn() } as unknown as Ai },
    responseCache: cache, ...extra,
  });
  return { factory, cache };
}

beforeEach(() => {
  vi.restoreAllMocks();
  defaultCircuitBreakerManager.resetAll();
  defaultExhaustionRegistry.reset();
  vi.spyOn(CloudflareProvider.prototype, 'generateResponse').mockResolvedValue(response);
});

describe('response cache isolation', () => {
  it('keeps the original receiver of a class getter backed by a private field', async () => {
    vi.mocked(CloudflareProvider.prototype.generateResponse).mockRestore();
    const run = vi.fn().mockResolvedValue({ response: 'answer' });
    const { factory, cache } = setup({ cloudflare: { ai: { run } as unknown as Ai, maxRetries: 0 } });
    class Input {
      model = request.model;
      messages = request.messages;
      #secret = 'private instructions';
      get systemPrompt() { return this.#secret; }
    }
    expect((await factory.generateResponse(new Input())).message).toBe('answer');
    expect(run.mock.calls[0][1].messages[0]).toMatchObject({ role: 'system', content: 'private instructions' });
    expect(cache.get).not.toHaveBeenCalled();
    expect(cache.put).not.toHaveBeenCalled();
  });

  it('reads an own messages getter against the original WeakMap key', async () => {
    vi.mocked(CloudflareProvider.prototype.generateResponse).mockRestore();
    const run = vi.fn().mockResolvedValue({ response: 'answer' });
    const { factory, cache } = setup({ cloudflare: { ai: { run } as unknown as Ai, maxRetries: 0 } });
    const messages = new WeakMap<object, LLMRequest['messages']>();
    const input = { model: request.model, get messages() { return messages.get(this)!; } };
    messages.set(input, request.messages);
    expect((await factory.generateResponse(input)).message).toBe('answer');
    expect(run.mock.calls[0][1].messages).toContainEqual({ role: 'user', content: 'Private prompt' });
    expect(cache.get).not.toHaveBeenCalled();
    expect(cache.put).not.toHaveBeenCalled();
  });

  it('bypasses the factory cache for accessor-backed Gateway routing metadata', async () => {
    vi.mocked(CloudflareProvider.prototype.generateResponse).mockRestore();
    const run = vi.fn().mockResolvedValue({ response: 'answer' });
    const { factory, cache } = setup({
      cloudflare: { ai: { run } as unknown as Ai, gateway: { id: 'test' }, maxRetries: 0 },
    });
    let reads = 0;
    const gatewayMetadata = { get customMetadata() { return { route: reads++ ? 'b' : 'a' }; } };
    await factory.generateResponse({ ...request, gatewayMetadata });
    expect(cache.get).not.toHaveBeenCalled();
    expect(cache.put).not.toHaveBeenCalled();
    expect(run.mock.calls[0][2].gateway.metadata.route).toBe('a');
    expect(reads).toBe(1);
  });

  it('uses the same tenant for the key, quota admission and cache hooks', async () => {
    const check = vi.fn().mockResolvedValue({ allowed: true });
    const onCache = vi.fn();
    const { factory } = setup({ quotaHook: { check, record: vi.fn(async () => {}) }, hooks: { onCache } });
    await factory.generateResponse(request);
    check.mockImplementation(async ({ tenantId }) => ({ allowed: tenantId === 'tenant-b' }));
    onCache.mockClear();
    let reads = 0;
    const changing = {
      ...request,
      get tenantId() { return reads++ ? 'tenant-b' : 'tenant-a'; },
    };
    await expect(factory.generateResponse(changing)).rejects.toBeInstanceOf(QuotaDeniedError);
    expect(reads).toBe(1);
    expect(check).toHaveBeenLastCalledWith(expect.objectContaining({ tenantId: 'tenant-a', estimatedCost: 0 }));
    expect(onCache).not.toHaveBeenCalled();
    expect(CloudflareProvider.prototype.generateResponse).toHaveBeenCalledTimes(1);
  });

  it('snapshots the tenant and cache strategy before the first tool turn', async () => {
    const { factory, cache } = setup();
    const generate = vi.mocked(CloudflareProvider.prototype.generateResponse);
    generate.mockResolvedValueOnce({ ...response, toolCalls: [
      { type: 'function', id: '1', function: { name: 'lookup', arguments: '{}' } },
    ] });
    let tenants = 0, caches = 0, strategies = 0;
    const input = {
      ...request,
      get tenantId() { return tenants++ ? 'b' : 'a'; },
      get cache() {
        caches++;
        return { get strategy() { return strategies++ ? 'response' as const : 'off' as const; } };
      },
    };
    await factory.generateResponseWithTools(input, { execute: vi.fn().mockResolvedValue('ok') });
    expect(generate.mock.calls.map(([r]) => [r.tenantId, r.cache?.strategy])).toEqual([['a', 'off'], ['a', 'off']]);
    expect([tenants, caches, strategies]).toEqual([1, 1, 1]);
    expect(cache.get).not.toHaveBeenCalled();
    expect(cache.put).not.toHaveBeenCalled();
  });

  it('applies request changes between tool turns but keeps the tenant and cache policy', async () => {
    const { factory, cache } = setup();
    const generate = vi.mocked(CloudflareProvider.prototype.generateResponse);
    generate.mockResolvedValueOnce({ ...response, toolCalls: [
      { type: 'function', id: '1', function: { name: 'lookup', arguments: '{}' } },
    ] });
    const input: LLMRequest = {
      ...request, model: '@cf/meta/llama-3.3-70b-instruct-fp8-fast', cache: { strategy: 'off' }, toolChoice: 'required',
      tools: [{ type: 'function', function: { name: 'lookup', description: 'd', parameters: { type: 'object', properties: {} } } }],
    };
    await factory.generateResponseWithTools(input, { execute: vi.fn().mockResolvedValue('ok') }, {
      onIteration: () => {
        Object.assign(input, { toolChoice: 'auto', maxTokens: 9, systemPrompt: 'next', tenantId: 'b', cache: { strategy: 'response' } });
      },
    });
    expect(generate.mock.calls.map(([r]) => [r.toolChoice, r.maxTokens, r.systemPrompt, r.tenantId, r.cache?.strategy])).toEqual([
      ['required', undefined, undefined, 'tenant-a', 'off'],
      ['auto', 9, 'next', 'tenant-a', 'off'],
    ]);
    expect(cache.get).not.toHaveBeenCalled();
  });

  it.each(['direct', 'tools', 'classify'] as const)('sends the getter values that quota admitted on %s requests', async mode => {
    vi.mocked(CloudflareProvider.prototype.generateResponse).mockRestore();
    const run = vi.fn().mockResolvedValue({ response: '{}' });
    let maxTokens = 10, content = 'before';
    const { factory } = setup({
      cloudflare: { ai: { run } as unknown as Ai, maxRetries: 0 },
      quotaHook: { check: vi.fn(async () => { maxTokens = 4000; content = 'after'; return { allowed: true }; }), record: vi.fn(async () => {}) },
    });
    const input: LLMRequest = {
      model: request.model,
      get maxTokens() { return maxTokens; },
      get messages() { return [{ role: 'user' as const, content }]; },
    };
    if (mode === 'direct') await factory.generateResponse(input);
    else if (mode === 'tools') await factory.generateResponseWithTools(input, vi.fn());
    else await factory.classify(input);
    expect(run.mock.calls[0][1].max_tokens).toBe(10);
    expect(run.mock.calls[0][1].messages).toContainEqual({ role: 'user', content: 'before' });
  });

  it('repeats the same getter values when an adapter retries', async () => {
    let reads = 0;
    const model = 'openai/gpt-oss-120b';
    const fetchMock = vi.fn()
      .mockResolvedValueOnce(new Response('{"error":{"message":"x"}}', { status: 500 }))
      .mockResolvedValueOnce(new Response(JSON.stringify({
        id: 'x', object: 'chat.completion', created: 1, model,
        choices: [{ index: 0, message: { role: 'assistant', content: 'ok' }, finish_reason: 'stop' }],
        usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 },
      }), { headers: { 'content-type': 'application/json' } }));
    vi.stubGlobal('fetch', fetchMock);
    try {
      const factory = new LLMProviderFactory({ groq: { apiKey: 'fake', maxRetries: 1, retryDelay: 1 }, stateScope: 'client' });
      await factory.generateResponse({ model, messages: request.messages, get systemPrompt() { return `s${reads++}`; } });
    } finally {
      vi.unstubAllGlobals();
    }
    const sent = fetchMock.mock.calls.map(([, init]) => JSON.parse(init.body).messages[0].content);
    expect(sent).toHaveLength(2);
    expect(sent[0]).toBe(sent[1]);
  });

  it('ignores an unrelated getter that throws', async () => {
    const { factory } = setup();
    class Input {
      model = request.model;
      messages = request.messages;
      get debug(): string { throw new Error('unavailable'); }
    }
    expect((await factory.generateResponse(new Input())).message).toBe('fresh answer');
  });

  it('sends the values a proxy get trap returns, not its raw target', async () => {
    const { factory } = setup();
    const redacted = [{ role: 'user' as const, content: 'REDACTED' }];
    const target = Object.defineProperty({ ...request }, 'systemPrompt', { get: () => 'raw system', enumerable: true, configurable: true });
    const input = new Proxy(target, {
      get(source, key) {
        if (key === 'messages') return redacted;
        if (key === 'systemPrompt') return 'clean system';
        return Reflect.get(source, key);
      },
    });
    await factory.generateResponse(input);
    await factory.generateResponseWithTools(input, vi.fn());
    for (const [sent] of vi.mocked(CloudflareProvider.prototype.generateResponse).mock.calls) {
      expect(sent.messages).toEqual(redacted);
      expect(sent.systemPrompt).toBe('clean system');
    }
  });

  it('drops an overflowing token count without re-reading a private class getter', async () => {
    const { factory } = setup();
    vi.mocked(CloudflareProvider.prototype.generateResponse).mockResolvedValue({ ...response, message: '{}' });
    class Input {
      model = request.model;
      messages = request.messages;
      #count = Number.MAX_SAFE_INTEGER;
      get inputTokenCount() { return this.#count; }
    }
    await factory.classify(new Input());
    expect(vi.mocked(CloudflareProvider.prototype.generateResponse).mock.calls[0][0].inputTokenCount).toBeUndefined();
  });

  it('keeps hidden system prompts on dispatch and never aliases them', async () => {
    const { factory } = setup();
    const generate = vi.mocked(CloudflareProvider.prototype.generateResponse);
    for (const value of ['alpha', 'beta']) {
      const input = Object.defineProperty({ ...request }, 'systemPrompt', { value });
      await factory.generateResponse(input);
    }
    expect(generate.mock.calls.map(([r]) => r.systemPrompt)).toEqual(['alpha', 'beta']);
  });

  it.each(['~standard', '~kind'])('caches schemas carrying a hidden %s marker, keyed on their JSON', async marker => {
    const { factory, cache } = setup();
    const schema = (type: string) => Object.defineProperty(
      { type: 'object', properties: { a: Object.defineProperty({ type }, marker, { value: () => type }) } },
      marker, { value: { vendor: 'lib', validate: () => true } },
    );
    const input = (type: string): LLMRequest => ({
      ...request,
      tools: [{ type: 'function', function: { name: 'f', description: 'd', parameters: schema(type) } }],
      response_format: { type: 'json_schema', json_schema: { name: 's', schema: schema(type) } },
    });
    await factory.generateResponse(input('string'));
    await factory.generateResponse(input('string'));
    expect(CloudflareProvider.prototype.generateResponse).toHaveBeenCalledTimes(1);
    await factory.generateResponse(input('number'));
    expect(CloudflareProvider.prototype.generateResponse).toHaveBeenCalledTimes(2);
    expect(new Set(cache.get.mock.calls.map(([key]) => key)).size).toBe(2);
  });

  it('still bypasses schemas whose JSON can change, and hidden fields elsewhere', async () => {
    const tool = (parameters: object): Partial<LLMRequest> => ({
      tools: [{ type: 'function', function: { name: 'f', description: 'd', parameters: parameters as never } }],
    });
    for (const change of [
      tool(Object.defineProperty({ type: 'object' }, 'toJSON', { value: () => ({ type: 'string' }) })),
      tool({ get type() { return 'object'; } }),
      { metadata: Object.defineProperty({}, '~standard', { value: 1 }) },
      { metadata: { request: { tools: [{ function: { parameters: Object.defineProperty({}, 'x', { value: 1 }) } }] } } },
    ]) expect(await deriveResponseCacheKey({ ...request, ...change }, 'app', {})).toBeUndefined();
  });

  it.each([
    ['storage error', () => Promise.reject(new Error('private 429'))],
    ['invalid JSON', async () => 'private'],
    ['invalid entry', async () => '{"private":1}'],
  ] as const)('reports %s without the stored text', async (stage, get) => {
    const onCache = vi.fn();
    const warn = vi.fn();
    const { factory, cache } = setup({ hooks: { onCache }, logger: { debug: vi.fn(), info: vi.fn(), warn, error: vi.fn() } });
    cache.get.mockImplementation(get);
    expect((await factory.generateResponse(request)).message).toBe('fresh answer');
    expect(onCache).toHaveBeenCalledWith(expect.objectContaining({
      status: 'error', cache: { factory: expect.objectContaining({ error: `Response cache read failed: ${stage}` }) },
    }));
    expect(JSON.stringify([onCache.mock.calls, warn.mock.calls])).not.toContain('private');
  });

  it('accepts an adapter whose put returns nothing', async () => {
    const warn = vi.fn();
    const { factory, cache } = setup({ logger: { debug: vi.fn(), info: vi.fn(), warn, error: vi.fn() } });
    cache.put.mockImplementation((() => undefined) as never);
    expect((await factory.generateResponse(request)).message).toBe('fresh answer');
    expect(warn).not.toHaveBeenCalled();
  });

  it('does not cache messages whose contents are hidden from JSON', async () => {
    const { factory, cache } = setup();
    const message = Object.defineProperty({ ...request.messages[0] }, 'content', { value: 'hidden', enumerable: false });
    await factory.generateResponse({ ...request, messages: [message] });
    expect(cache.get).not.toHaveBeenCalled();
    expect(cache.put).not.toHaveBeenCalled();
  });

  it.each([
    { tenantId: 'tenant-b' }, { systemPrompt: 'new system' },
    { tools: [{ type: 'function', function: { name: 'tool', description: 'desc', parameters: { type: 'object', properties: {} } } }] },
    { builtInTools: [{ type: 'web_search' }] }, { images: [{ data: 'abc', mimeType: 'image/png' }] },
    { response_format: { type: 'json_object' } }, { seed: 1 }, { lora: 'adapter' },
    { reasoning: { effort: 'high' } }, { metadata: { useCase: 'code_draft' } },
    { topP: 0.5 }, { frequencyPenalty: 1 }, { prediction: 'prediction' },
    { toolChoice: 'required' }, { temperature: 0 }, { maxTokens: 10 },
    { cache: { key: 'explicit' } }, { gatewayMetadata: { customMetadata: { route: 'alternate' } } },
  ] as Partial<LLMRequest>[])('separates semantic input %j', async change => {
    expect(await deriveResponseCacheKey({ ...request, ...change }, 'app', {}))
      .not.toBe(await deriveResponseCacheKey(request, 'app', {}));
  });

  it('uses stable, opaque keys while excluding tracing identity', async () => {
    const first = await deriveResponseCacheKey({ ...request, metadata: { a: 1, b: 2 } }, 'app', {});
    const second = await deriveResponseCacheKey({
      ...request, requestId: 'another-call', gatewayMetadata: { requestId: 'trace' },
      metadata: { b: 2, a: 1 },
    }, 'app', {});
    expect(first).toBe(second);
    expect(first).toMatch(/^llmp:v3:[a-f0-9]{64}$/);
    expect(first).not.toContain('Private prompt');
  });

  it('scopes explicit keys by tenant, namespace, and routing policy', async () => {
    const input = { ...request, cache: { key: 'shared' } };
    const key = await deriveResponseCacheKey(input, 'app', { provider: 'a' });
    for (const candidate of [
      deriveResponseCacheKey({ ...input, tenantId: 'b' }, 'app', { provider: 'a' }),
      deriveResponseCacheKey(input, 'another-app', { provider: 'a' }),
      deriveResponseCacheKey(input, 'app', { provider: 'b' }),
    ]) expect(await candidate).not.toBe(key);
  });

  it.each(['off', 'provider-prefix'] as const)('bypasses reads and writes for %s', async strategy => {
    const { factory, cache } = setup();
    await factory.generateResponse({ ...request, cache: { strategy } });
    expect(cache.get).not.toHaveBeenCalled();
    expect(cache.put).not.toHaveBeenCalled();
  });

  it.each([undefined, 'response', 'both'] as const)('caches for strategy %s and marks historical usage', async strategy => {
    const { factory } = setup();
    const input = { ...request, cache: { strategy } };
    await factory.generateResponse(input);
    const hit = await factory.generateResponse(input);
    expect(CloudflareProvider.prototype.generateResponse).toHaveBeenCalledTimes(1);
    expect(hit.cache?.factory).toMatchObject({ status: 'hit', usageKind: 'historical', currentChargeUsd: 0 });
  });

  it('does not reuse another tenant or system prompt completion', async () => {
    const { factory } = setup();
    await factory.generateResponse(request);
    await factory.generateResponse({ ...request, tenantId: 'b' });
    await factory.generateResponse({ ...request, systemPrompt: 'new instructions' });
    expect(CloudflareProvider.prototype.generateResponse).toHaveBeenCalledTimes(3);
  });

  it.each(['direct', 'tools', 'classify'] as const)('scopes non-enumerable tenants on %s requests', async mode => {
    const { factory, cache } = setup();
    vi.mocked(CloudflareProvider.prototype.generateResponse).mockResolvedValue({ ...response, message: '{}' });
    for (const tenantId of ['a', 'b']) {
      const input = Object.defineProperty({ ...request, cache: { key: 'shared' } }, 'tenantId', {
        value: tenantId, enumerable: false,
      });
      if (mode === 'direct') await factory.generateResponse(input);
      else if (mode === 'tools') await factory.generateResponseWithTools(input, vi.fn());
      else await factory.classify(input);
    }
    expect(CloudflareProvider.prototype.generateResponse).toHaveBeenCalledTimes(2);
    expect(new Set(cache.get.mock.calls.map(([key]) => key)).size).toBe(2);
  });

  it('keeps inherited tenant and cache controls through model ID correction', async () => {
    const { factory, cache } = setup({ anthropic: { apiKey: 'test' } });
    const generate = vi.spyOn(AnthropicProvider.prototype, 'generateResponse').mockResolvedValue({
      ...response, provider: 'anthropic', model: 'claude-opus-4-6',
    });
    class Input {
      model = 'claude-opus-4-6-20250618';
      messages = request.messages;
      get tenantId() { return 'private-tenant'; }
      get cache() { return { strategy: 'off' as const }; }
    }
    await factory.generateResponse(new Input());
    expect(cache.get).not.toHaveBeenCalled();
    expect(cache.put).not.toHaveBeenCalled();
    expect(generate).toHaveBeenCalledWith(expect.objectContaining({
      model: 'claude-opus-4-6', tenantId: 'private-tenant',
    }));
  });

  it('separates factory namespaces and transport/account options', async () => {
    const { factory, cache } = setup({ responseCacheNamespace: 'app-a' });
    await factory.generateResponse(request);
    for (const extra of [
      { responseCacheNamespace: 'app-b' },
      { cloudflare: { ai: {} as Ai, accountId: 'different' } },
      { cloudflare: { ai: {} as Ai, baseUrl: 'https://another.example' } },
    ]) {
      const other = setup({ responseCacheNamespace: 'app-a', ...extra, responseCache: cache });
      await other.factory.generateResponse(request);
    }
    expect(CloudflareProvider.prototype.generateResponse).toHaveBeenCalledTimes(4);
    expect(new Set(cache.get.mock.calls.map(([key]) => key)).size).toBe(4);
  });

  it.each([null, {}, { ...response, usage: { cost: 0 } }, { ...response, toolCalls: [{}] }])(
    'bypasses corrupt envelopes %j', async value => {
      const { factory, cache } = setup();
      cache.get.mockResolvedValue(JSON.stringify(value));
      expect((await factory.generateResponse(request)).message).toBe('fresh answer');
      expect(CloudflareProvider.prototype.generateResponse).toHaveBeenCalledTimes(1);
    }
  );

  it.each([BigInt(1), NaN, new Date(), () => 1])('bypasses non-JSON metadata %s', async value => {
    const { factory, cache } = setup();
    await factory.generateResponse({ ...request, metadata: { value } });
    expect(cache.get).not.toHaveBeenCalled();
    expect(cache.put).not.toHaveBeenCalled();
  });

  it('bypasses circular metadata safely', async () => {
    const { factory, cache } = setup();
    const metadata: Record<string, unknown> = {};
    metadata.self = metadata;
    await factory.generateResponse({ ...request, metadata });
    expect(cache.get).not.toHaveBeenCalled();
    expect(cache.put).not.toHaveBeenCalled();
  });

  it.each(['get', 'put', 'sync put'] as const)('keeps %s errors private and returns fresh output', async failure => {
    const warn = vi.fn(() => { throw new Error('logger unavailable'); });
    const onCache = vi.fn();
    const { factory, cache } = setup({
      hooks: { onCache },
      logger: { warn, info: vi.fn(), debug: vi.fn(), error: vi.fn() },
    });
    const error = new Error('Private prompt');
    if (failure === 'get') cache.get.mockRejectedValueOnce(error);
    if (failure === 'put') cache.put.mockRejectedValueOnce(error);
    if (failure === 'sync put') cache.put.mockImplementationOnce(() => { throw error; });
    expect((await factory.generateResponse(request)).message).toBe('fresh answer');
    expect(CloudflareProvider.prototype.generateResponse).toHaveBeenCalledTimes(1);
    expect(warn).toHaveBeenCalled();
    expect(JSON.stringify([warn.mock.calls, onCache.mock.calls])).not.toContain('Private prompt');
  });

  it('reports a bypass event when the request identity is not cacheable', async () => {
    const onCache = vi.fn();
    const { factory } = setup({ hooks: { onCache } });
    await factory.generateResponse({ ...request, metadata: { at: new Date(0) } });
    expect(onCache).toHaveBeenCalledWith(expect.objectContaining({
      layer: 'factory-response', status: 'bypass',
      cache: { factory: expect.objectContaining({ status: 'bypass', error: expect.any(String) }) },
    }));
  });
});

describe('local quota denial', () => {
  it.each(['response', 'stream', 'image'] as const)('terminates %s without fallback or poisoning tenants', async mode => {
    const quotaHook = {
      check: vi.fn(async ({ tenantId }: { tenantId?: string }) => ({ allowed: tenantId !== 'tenant-a', reason: 'denied' })),
      record: vi.fn(async () => {}),
    };
    const { factory } = setup({
      responseCache: undefined, quotaHook, openai: { apiKey: 'fake' },
      fallbackRules: [{ condition: 'error', fallbackProvider: 'openai' }],
    });
    const operation = mode === 'stream' ? factory.generateResponseStream(request)
      : mode === 'image' ? factory.analyzeImage({
        image: { data: 'aGVsbG8=', mimeType: 'image/png' }, prompt: 'read',
        tenantId: request.tenantId, model: '@cf/meta/llama-3.2-11b-vision-instruct',
      }) : factory.generateResponse(request);
    await expect(operation).rejects.toBeInstanceOf(QuotaDeniedError);
    expect(quotaHook.check).toHaveBeenCalledTimes(1);
    expect(CloudflareProvider.prototype.generateResponse).not.toHaveBeenCalled();
    expect(defaultExhaustionRegistry.getExhaustedProviders()).toEqual([]);
    await expect(factory.generateResponse({ ...request, tenantId: 'tenant-b' })).resolves.toMatchObject(response);
  });

  it('gates cached access with zero estimated new spend', async () => {
    const quotaHook = { check: vi.fn().mockResolvedValue({ allowed: true }), record: vi.fn(async () => {}) };
    const { factory } = setup({ quotaHook });
    await factory.generateResponse(request);
    quotaHook.check.mockResolvedValue({ allowed: false });
    await expect(factory.generateResponse(request)).rejects.toBeInstanceOf(QuotaDeniedError);
    expect(quotaHook.check).toHaveBeenLastCalledWith(expect.objectContaining({ estimatedCost: 0 }));
    expect(CloudflareProvider.prototype.generateResponse).toHaveBeenCalledTimes(1);
    expect(quotaHook.record).toHaveBeenCalledTimes(1);
    expect(defaultExhaustionRegistry.isExhausted('cloudflare')).toBe(false);
  });

  it.each(['closed', 'open'] as const)('honors fail-%s on quota service errors', async quotaFailPolicy => {
    const { factory } = setup({ quotaFailPolicy, quotaHook: {
      check: vi.fn().mockRejectedValue(new Error('service unavailable')), record: vi.fn(async () => {}),
    } });
    const operation = factory.generateResponse(request);
    if (quotaFailPolicy === 'closed') await expect(operation).rejects.toBeInstanceOf(QuotaDeniedError);
    else await expect(operation).resolves.toMatchObject(response);
    expect(defaultExhaustionRegistry.isExhausted('cloudflare')).toBe(false);
  });

  it.each(['onQuotaCheck', 'onQuotaDenied'] as const)('cannot fail open on a throwing %s observer', async hook => {
    const { factory } = setup({ quotaFailPolicy: 'open',
      hooks: { [hook]: () => { throw new Error('observer failed'); } },
      quotaHook: { check: vi.fn().mockResolvedValue({ allowed: false }), record: vi.fn(async () => {}) },
    });
    await expect(factory.generateResponse(request)).rejects.toBeInstanceOf(QuotaDeniedError);
    expect(CloudflareProvider.prototype.generateResponse).not.toHaveBeenCalled();
    expect(defaultExhaustionRegistry.isExhausted('cloudflare')).toBe(false);
  });

  it('preserves provider exhaustion for vendor quota errors', async () => {
    const { factory } = setup({ responseCache: undefined });
    vi.mocked(CloudflareProvider.prototype.generateResponse).mockRejectedValue(new QuotaExceededError('cloudflare'));
    await expect(factory.generateResponse(request)).rejects.toBeInstanceOf(QuotaExceededError);
    expect(defaultExhaustionRegistry.isExhausted('cloudflare')).toBe(true);
  });
});
