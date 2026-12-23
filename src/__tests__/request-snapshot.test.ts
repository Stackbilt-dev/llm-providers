import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { LLMProviderFactory } from '../factory';
import { canonicalToLLMRequest, normalizeCanonicalRequest, normalizeLLMRequest } from '../canonical';
import type { CanonicalLLMRequest } from '../canonical';
import { defaultCircuitBreakerManager } from '../utils/circuit-breaker';
import { defaultExhaustionRegistry } from '../utils/exhaustion';
import type { LLMRequest } from '../types';

const claude = 'claude-haiku-4-5-20251001';

beforeEach(() => {
  defaultCircuitBreakerManager.resetAll();
  defaultExhaustionRegistry.reset();
});
afterEach(() => { vi.unstubAllGlobals(); vi.restoreAllMocks(); });

/** The same object with every field moved to a class getter, or made non-enumerable. */
function viaGetters<T extends object>(source: T): T {
  class Input {}
  for (const [key, value] of Object.entries(source)) Object.defineProperty(Input.prototype, key, { get: () => value });
  return new Input() as T;
}
function viaHidden<T extends object>(source: T): T {
  return Object.defineProperties({}, Object.fromEntries(
    Object.entries(source).map(([key, value]) => [key, { value }]))) as T;
}

describe('canonical requests keep getter and hidden fields (#187)', () => {
  const full = (wrap: <T extends object>(value: T) => T): CanonicalLLMRequest => wrap({
    messages: [wrap({
      role: 'assistant' as const, content: 'hi',
      toolCalls: [wrap({ id: '1', type: 'function' as const, function: wrap({ name: 'f', arguments: '{}' }) })],
      toolResults: [wrap({ id: '1', output: 'ok', error: 'e' })],
    })],
    system: 'be brief', model: claude, stream: true, inputTokenCount: 9, workload: 'BALANCED' as const,
    sampling: wrap({ temperature: 0.5, maxTokens: 7, seed: 3 }),
    routing: wrap({ workload: 'BALANCED' as const, source: 's', confidence: 1 }),
    tools: [wrap({ type: 'function' as const, function: wrap({ name: 'f', description: 'd', parameters: wrap({ type: 'object' as const, properties: { a: {} }, required: ['a'] }) }) })],
    toolMode: 'required' as const,
    builtInTools: [wrap({ type: 'web_search' as const })],
    output: wrap({ kind: 'json_schema' as const, schemaName: 'n', schema: { type: 'object' }, strict: true }),
    media: [wrap({ type: 'image' as const, data: 'abc', mimeType: 'image/png' })],
    requirements: wrap({ vision: true, longContext: true, builtInTools: true }),
    providerOptions: wrap({
      cloudflare: wrap({ lora: 'l', topP: 0.1, frequencyPenalty: 1, allowStructuredOutputEmulation: true }),
      cerebras: wrap({ reasoning: { effort: 'low' as const }, prediction: 'p' }),
    }),
    metadata: wrap({ requestId: 'r', tenantId: 't', custom: { a: 1 } }),
  });
  const plain = full(value => value);

  it.each([['class getter', viaGetters], ['non-enumerable', viaHidden]] as const)('normalizes %s requests like plain ones', (_shape, wrap) => {
    expect(normalizeCanonicalRequest(full(wrap))).toEqual(normalizeCanonicalRequest(plain));
    expect(normalizeLLMRequest(full(wrap))).toEqual(normalizeLLMRequest(plain));
    expect(canonicalToLLMRequest(normalizeCanonicalRequest(full(wrap)))).toEqual(canonicalToLLMRequest(normalizeCanonicalRequest(plain)));
  });

  it('reads each field once and does not run unrelated getters', () => {
    const reads: Record<string, number> = {};
    class Input {
      get messages() { reads.messages = (reads.messages ?? 0) + 1; return [{ role: 'user' as const, content: 'x' }]; }
      get system() { reads.system = (reads.system ?? 0) + 1; return 's'; }
      get debug(): string { throw new Error('unavailable'); }
    }
    expect(normalizeCanonicalRequest(new Input()).system).toBe('s');
    expect(reads).toEqual({ messages: 1, system: 1 });
  });

  it('keeps an explicit undefined, omits absent fields, and drops prototype keys', () => {
    const input = Object.assign(JSON.parse('{"__proto__":{"model":"evil"},"constructor":1,"prototype":2,"extra":3}'), {
      messages: [], system: undefined,
    }) as CanonicalLLMRequest;
    const result = normalizeCanonicalRequest(input);
    expect(Object.getPrototypeOf(result)).toBe(Object.prototype);
    expect('system' in result).toBe(true);
    expect(result.model).toBeUndefined();
    for (const key of ['model', 'stream', '__proto__', 'constructor', 'prototype']) expect(Object.hasOwn(result, key)).toBe(false);
    expect(result).toHaveProperty('extra', 3);
  });
});

describe('edits after the call starts do not change what is sent (#187)', () => {
  const base = (): LLMRequest => ({
    model: claude,
    messages: [{ role: 'user', content: 'original' }],
    tools: [{ type: 'function', function: { name: 'f', description: 'd', parameters: { type: 'object', properties: { a: { type: 'string' } } } } }],
    gatewayMetadata: { cacheKey: 'key-original', customMetadata: { route: 'original' } },
  });
  const edits: Record<string, (request: LLMRequest) => void> = {
    'added message': r => { r.messages.push({ role: 'user', content: 'late' }); },
    'rewritten message': r => { r.messages[0].content = 'late'; },
    'rewritten tool schema': r => { (r.tools![0].function.parameters.properties.a as { type: string }).type = 'late'; },
    'Gateway cache key': r => { r.gatewayMetadata!.cacheKey = 'key-late'; },
    'Gateway metadata': r => { r.gatewayMetadata!.customMetadata!.route = 'late'; },
    'replaced fields': r => { Object.assign(r, { systemPrompt: 'late', gatewayMetadata: { cacheKey: 'key-late' } }); },
  };

  function answer(init: RequestInit) {
    if (!JSON.parse(init.body as string).stream) {
      return new Response(JSON.stringify({
        id: 'x', type: 'message', role: 'assistant', model: claude, stop_reason: 'end_turn', stop_sequence: null,
        content: [{ type: 'text', text: 'hi' }], usage: { input_tokens: 1, output_tokens: 1 },
      }), { headers: { 'content-type': 'application/json' } });
    }
    const event = (data: object & { type: string }) => `event: ${data.type}\ndata: ${JSON.stringify(data)}\n\n`;
    return new Response([
      event({ type: 'message_start', message: { id: 'x', type: 'message', role: 'assistant', model: claude, content: [], usage: { input_tokens: 1, output_tokens: 1 } } }),
      event({ type: 'content_block_start', index: 0, content_block: { type: 'text', text: '' } }),
      event({ type: 'content_block_delta', index: 0, delta: { type: 'text_delta', text: 'hi' } }),
      event({ type: 'content_block_stop', index: 0 }),
      event({ type: 'message_delta', delta: { stop_reason: 'end_turn' }, usage: { output_tokens: 1 } }),
      event({ type: 'message_stop' }),
    ].join(''), { headers: { 'content-type': 'text/event-stream' } });
  }

  function setup(cached: boolean, fetchImpl: (init: RequestInit) => Response = answer) {
    const sent: string[] = [];
    vi.stubGlobal('fetch', vi.fn(async (_url: string, init: RequestInit) => {
      sent.push(JSON.stringify([Object.fromEntries(new Headers(init.headers)), init.body]));
      return fetchImpl(init);
    }));
    const entries = new Map<string, string>();
    const factory = new LLMProviderFactory({
      anthropic: { apiKey: 'fake', maxRetries: 1, retryDelay: 1, cfGateway: { accountId: 'a', gatewayId: 'g' } },
      quotaHook: { check: async () => { await new Promise(resolve => setTimeout(resolve, 1)); return { allowed: true }; }, record: async () => {} },
      ...(cached ? { responseCache: {
        get: async (key: string) => entries.get(key) ?? null,
        put: async (key: string, value: string) => { entries.set(key, value); },
      } } : {}),
    });
    return { factory, sent };
  }

  async function call(factory: LLMProviderFactory, request: LLMRequest, streaming: boolean) {
    if (!streaming) return void await factory.generateResponse(request);
    const reader = (await factory.generateResponseStream(request)).getReader();
    while (!(await reader.read()).done);
  }

  const matrix = Object.keys(edits).flatMap(edit =>
    [false, true].flatMap(cached => [false, true].map(streaming => ({ edit, cached, streaming }))));

  it.each(matrix)('$edit (response cache: $cached, streaming: $streaming)', async ({ edit, cached, streaming }) => {
    const { factory, sent } = setup(cached);
    const input = base();
    const pending = call(factory, input, streaming);
    edits[edit](input);
    await pending;
    expect(sent).toHaveLength(1);
    expect(sent[0]).toContain('key-original');
    expect(sent[0]).toContain('original');
    expect(sent[0]).not.toContain('late');
  });

  it.each([['class getter', viaGetters], ['non-enumerable', viaHidden]] as const)('covers %s requests that bypass the response cache', async (_shape, wrap) => {
    for (const streaming of [false, true]) {
      const { factory, sent } = setup(true);
      const source = base();
      const message = source.messages[0];
      let content = 'original';
      source.messages[0] = { role: 'user', get content() { return content; } };
      const pending = call(factory, wrap(source), streaming);
      content = 'late';
      source.gatewayMetadata!.cacheKey = 'key-late';
      source.messages.push({ ...message, content: 'late' });
      await pending;
      expect(sent[0]).toContain('key-original');
      expect(sent[0]).not.toContain('late');
    }
  });

  it('sends the original request again on a retry', async () => {
    const input = base();
    let calls = 0;
    const { factory, sent } = setup(false, init => {
      if (calls++) return answer(init);
      edits['rewritten message'](input);
      edits['Gateway cache key'](input);
      return new Response('{"error":{"message":"x"}}', { status: 500 });
    });
    await factory.generateResponse(input);
    expect(sent).toHaveLength(2);
    expect(sent[1]).toBe(sent[0]);
  });

  it('keeps the starting messages fixed for a whole tool loop', async () => {
    const input = base();
    let calls = 0;
    const { factory, sent } = setup(false, init => calls++ ? answer(init) : new Response(JSON.stringify({
      id: 'x', type: 'message', role: 'assistant', model: claude, stop_reason: 'tool_use', stop_sequence: null,
      content: [{ type: 'tool_use', id: 't1', name: 'f', input: {} }], usage: { input_tokens: 1, output_tokens: 1 },
    }), { headers: { 'content-type': 'application/json' } }));
    await factory.generateResponseWithTools(input, { execute: async () => { edits['rewritten message'](input); return 'ok'; } });
    expect(sent).toHaveLength(2);
    expect(sent[1]).toContain('original');
    expect(sent[1]).not.toContain('late');
  });

  it('leaves the caller\'s request alone and passes through values it cannot copy', async () => {
    const check = vi.fn(async (_input: { metadata?: Record<string, unknown> }) => ({ allowed: true }));
    vi.stubGlobal('fetch', vi.fn(async (_url: string, init: RequestInit) => answer(init)));
    const factory = new LLMProviderFactory({ anthropic: { apiKey: 'fake' }, quotaHook: { check, record: async () => {} } });
    const circular: Record<string, unknown> = {};
    circular.self = circular;
    const at = new Date(0);
    const input = { ...base(), metadata: { at, circular, fn: () => 1, get broken(): string { throw new Error('unavailable'); } } };
    Object.freeze(input.messages);
    await factory.generateResponse(input);
    const metadata = check.mock.calls[0][0].metadata!;
    expect(metadata.at).toBe(at);
    expect(metadata.circular).toBe(circular);
    expect(input.messages).toEqual(base().messages);
  });
});
