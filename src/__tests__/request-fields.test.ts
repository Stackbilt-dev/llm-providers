import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { LLMProviderFactory } from '../factory';
import { AnthropicProvider } from '../providers/anthropic';
import { CloudflareProvider } from '../providers/cloudflare';
import { NvidiaProvider } from '../providers/nvidia';
import { defaultCircuitBreakerManager } from '../utils/circuit-breaker';
import { defaultExhaustionRegistry } from '../utils/exhaustion';
import { getProviderDefaultModel, getRecommendedModel } from '../model-catalog';
import { snapshotCacheableRequest } from '../utils/response-cache';
import { inputTokenCountSource, markInputTokenCountPartlyEstimated } from '../utils/input-token-count';
import type { LLMRequest } from '../types';

const cfModel = '@cf/meta/llama-3.1-8b-instruct';
const claude = 'claude-haiku-4-5-20251001';
const messages: LLMRequest['messages'] = [{ role: 'user', content: 'hello' }];

/** The same request with its fields where an object spread can't see them. */
const shapes: Record<string, (model: string) => LLMRequest> = {
  'class getter': model => {
    class Input {
      #system = 'be brief';
      get model() { return model; }
      get messages() { return messages; }
      get systemPrompt() { return this.#system; }
      get maxTokens() { return 7; }
    }
    return new Input();
  },
  'non-enumerable': model => Object.defineProperties({}, {
    model: { value: model }, messages: { value: messages },
    systemPrompt: { value: 'be brief' }, maxTokens: { value: 7 },
  }) as LLMRequest,
};
const cases = Object.keys(shapes);

async function drain(stream: ReadableStream<string>) {
  const reader = stream.getReader();
  while (!(await reader.read()).done);
}

function sse(text: string) {
  return new Response(text).body!;
}

function cloudflareAi() {
  return vi.fn(async (_model: string, body: { stream?: boolean }) => body.stream
    ? sse('data: {"response":"hi"}\n\ndata: [DONE]\n\n')
    : { response: 'hi' });
}

function claudeFetch() {
  return vi.fn(async () => new Response(JSON.stringify({
    id: 'x', type: 'message', role: 'assistant', model: claude, stop_reason: 'end_turn', stop_sequence: null,
    content: [{ type: 'text', text: 'hi' }], usage: { input_tokens: 1, output_tokens: 1 },
  }), { headers: { 'content-type': 'application/json' } }));
}

beforeEach(() => {
  defaultCircuitBreakerManager.resetAll();
  defaultExhaustionRegistry.reset();
});
afterEach(() => { vi.unstubAllGlobals(); vi.restoreAllMocks(); });

describe('hidden and getter request fields (#181)', () => {
  it.each(cases)('streams the same %s fields the factory sends without streaming', async shape => {
    const run = cloudflareAi();
    const factory = new LLMProviderFactory({ cloudflare: { ai: { run } as unknown as Ai, maxRetries: 0 } });
    await factory.generateResponse(shapes[shape](cfModel));
    await drain(await factory.generateResponseStream(shapes[shape](cfModel)));
    const [plain, streamed] = run.mock.calls.map(([, body]) => body);
    expect(plain).toMatchObject({ messages: [{ role: 'system', content: 'be brief' }, ...messages], max_tokens: 7 });
    expect(streamed).toEqual({ ...plain, stream: true });
  });

  it.each(cases)('streams %s fields from the Cloudflare provider directly', async shape => {
    const run = cloudflareAi();
    const provider = new CloudflareProvider({ ai: { run } as unknown as Ai, maxRetries: 0 });
    await provider.generateResponse(shapes[shape](cfModel));
    await drain(await provider.streamResponse(shapes[shape](cfModel)));
    await provider.generateWithCostOptimization(shapes[shape](cfModel));
    const [plain, streamed, optimized] = run.mock.calls.map(([, body]) => body);
    expect(streamed).toEqual({ ...plain, stream: true });
    expect(optimized).toEqual(plain);
  });

  it.each(cases)('accepts %s messages on Anthropic, directly and as a fallback', async shape => {
    const fetchMock = claudeFetch();
    vi.stubGlobal('fetch', fetchMock);
    await new AnthropicProvider({ apiKey: 'fake', maxRetries: 0 }).generateResponse(shapes[shape](claude));

    const factory = new LLMProviderFactory({
      cloudflare: { ai: { run: vi.fn().mockRejectedValue(new Error('503 unavailable')) } as unknown as Ai, maxRetries: 0 },
      anthropic: { apiKey: 'fake', maxRetries: 0 },
    });
    const response = await factory.generateResponse(shapes[shape](cfModel));
    expect(response.provider).toBe('anthropic');
    const bodies = fetchMock.mock.calls.map(call => JSON.parse((call as unknown as [string, RequestInit])[1].body as string));
    expect(bodies).toHaveLength(2);
    for (const body of bodies) {
      expect(body).toMatchObject({ messages: [{ role: 'user' }], max_tokens: 7 });
      expect(JSON.stringify(body.system)).toContain('be brief');
    }
  });
});

describe('edits made during a response cache lookup (#181)', () => {
  function setup() {
    const run = cloudflareAi();
    const entries = new Map<string, string>();
    const factory = new LLMProviderFactory({
      cloudflare: { ai: { run } as unknown as Ai, maxRetries: 0 },
      responseCache: {
        get: async key => entries.get(key) ?? null,
        put: async (key, value) => { entries.set(key, value); },
      },
    });
    return { factory, run, entries };
  }
  const build = (): LLMRequest => ({
    model: '@cf/meta/llama-3.3-70b-instruct-fp8-fast',
    messages: [{ role: 'user', content: 'original' }],
    tools: [{ type: 'function', function: { name: 'f', description: 'd', parameters: { type: 'object', properties: {} } } }],
    gatewayMetadata: { customMetadata: { route: 'a' } },
  });

  it.each<[string, (request: LLMRequest) => void]>([
    ['an added message', r => { r.messages.push({ role: 'user', content: 'late' }); }],
    ['a rewritten message', r => { r.messages[0].content = 'late'; }],
    ['a rewritten tool', r => { r.tools![0].function.description = 'late'; }],
  ])('dispatches what was hashed despite %s', async (_name, edit) => {
    const { factory, run, entries } = setup();
    const input = build();
    const pending = factory.generateResponse(input);
    edit(input);
    await pending;
    expect(JSON.stringify(run.mock.calls[0])).not.toContain('late');

    await factory.generateResponse(build());
    expect(run).toHaveBeenCalledTimes(1);
    await factory.generateResponse(input);
    expect(run).toHaveBeenCalledTimes(2);
    expect(JSON.stringify(run.mock.calls[1])).toContain('late');
    expect(entries.size).toBe(2);
  });

  it('copies nested data, including gateway metadata, without changing its JSON', () => {
    const input = { ...build(), metadata: JSON.parse('{"__proto__":{"x":1},"list":[1,{"y":null}]}') };
    const snapshot = snapshotCacheableRequest(input)!;
    expect(JSON.stringify(snapshot)).toBe(JSON.stringify(input));
    expect(Object.getPrototypeOf(snapshot.metadata)).toBe(Object.prototype);
    expect(snapshot.messages[0]).not.toBe(input.messages[0]);
    expect(snapshot.gatewayMetadata!.customMetadata).not.toBe(input.gatewayMetadata!.customMetadata);
  });

  it('keeps the partly estimated token count mark', () => {
    const input = { ...build(), inputTokenCount: 5 };
    markInputTokenCountPartlyEstimated(input);
    expect(inputTokenCountSource(snapshotCacheableRequest(input)!)).toBe('mixed');
  });
});

describe('default model selection with unmet built-in tools (#181)', () => {
  const tools: LLMRequest['tools'] = [{ type: 'function', function: { name: 'f', description: 'd', parameters: { type: 'object', properties: {} } } }];
  const plain: LLMRequest = { messages, tools, builtInTools: [{ type: 'web_search' }] };
  class Input {
    get messages() { return messages; }
    get tools() { return tools; }
    get builtInTools() { return plain.builtInTools; }
  }
  const hidden = () => Object.defineProperties({}, {
    messages: { value: messages }, tools: { value: tools }, builtInTools: { value: plain.builtInTools },
  }) as LLMRequest;

  it.each([['class getter', () => new Input()], ['non-enumerable', hidden]] as const)('picks the plain model for %s fields', async (_shape, build) => {
    // Without the tools, NVIDIA defaults to a model that rejects them.
    const expected = getProviderDefaultModel('nvidia', plain);
    expect(expected).not.toBe(getProviderDefaultModel('nvidia', { messages }));
    expect(getProviderDefaultModel('nvidia', build())).toBe(expected);
    expect(getRecommendedModel('BALANCED', ['nvidia'], { request: build() }))
      .toBe(getRecommendedModel('BALANCED', ['nvidia'], { request: plain }));

    const fetchMock = vi.fn(async () => new Response(JSON.stringify({
      id: 'x', object: 'chat.completion', created: 1, model: expected,
      choices: [{ index: 0, message: { role: 'assistant', content: 'hi' }, finish_reason: 'stop' }],
      usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 },
    }), { headers: { 'content-type': 'application/json' } }));
    vi.stubGlobal('fetch', fetchMock);
    await new NvidiaProvider({ apiKey: 'fake', maxRetries: 0 }).generateResponse(build());
    const [, init] = fetchMock.mock.calls[0] as unknown as [string, RequestInit];
    expect(JSON.parse(init.body as string)).toMatchObject({ model: expected, tools: [{ function: { name: 'f' } }] });
  });
});
