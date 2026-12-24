/**
 * #136 need 2: checking a request's input plus its output limit against a model's
 * context window, with `checkModelLimits` and with
 * `contextWindowPinCheck: 'input-and-output'`.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  canonicalToLLMRequest, checkModelLimits, ConfigurationError, ContextWindowExceededError, getCatalogEntry, LLMProviders,
  MODEL_CATALOG, NoRouteError,
} from '../index';
import type { CanonicalLLMRequest, OutputTokensSource } from '../index';
import type { ProviderFactoryConfig } from '../factory';
import { defaultCircuitBreakerManager } from '../utils/circuit-breaker';
import { defaultExhaustionRegistry } from '../utils/exhaustion';
import type { LLMRequest, Tool } from '../types';

const VISION = '@cf/meta/llama-3.2-11b-vision-instruct'; // 128,000-token window
const images = [{ data: 'AAAA', mimeType: 'image/png' }];
const LLAMA = '@cf/meta/llama-3.3-70b-instruct-fp8-fast'; // 24,000-token window, 256 output tokens by default
const messages: LLMRequest['messages'] = [{ role: 'user', content: 'Summarise the attached document.' }];

const pinned = (inputTokenCount: number, extra: Partial<LLMRequest> = {}): LLMRequest =>
  ({ model: LLAMA, messages, inputTokenCount, ...extra });

function httpResponse(init?: RequestInit) {
  const model = JSON.parse(String(init?.body ?? '{}')).model ?? 'unknown';
  return new Response(JSON.stringify({
    id: 'http-1', object: 'chat.completion', created: 1, model,
    choices: [{ index: 0, message: { role: 'assistant', content: 'from http' }, finish_reason: 'stop' }],
    usage: { prompt_tokens: 3, completion_tokens: 2, total_tokens: 5 },
  }), { status: 200, headers: { 'Content-Type': 'application/json' } });
}

function setup(config: Partial<ProviderFactoryConfig> = {}, defaultMaxTokens?: number) {
  const run = vi.fn().mockResolvedValue({ response: 'from cloudflare', usage: { prompt_tokens: 3, completion_tokens: 2, total_tokens: 5 } });
  const fetchMock = vi.fn().mockImplementation(async (_url: string, init?: RequestInit) => httpResponse(init));
  vi.stubGlobal('fetch', fetchMock);
  const llm = new LLMProviders({
    cloudflare: { ai: { run } as unknown as Ai, maxRetries: 0, ...(defaultMaxTokens ? { defaultMaxTokens } : {}) },
    preferredProvider: 'cloudflare',
    stateScope: 'client',
    contextWindowPinCheck: 'input-and-output',
    ...config,
  });
  return { llm, run, fetchMock };
}

async function caught(promise: Promise<unknown>): Promise<unknown> {
  try { await promise; } catch (error) { return error; }
  throw new Error('expected a rejection');
}

beforeEach(() => {
  defaultCircuitBreakerManager.resetAll();
  defaultExhaustionRegistry.reset();
  for (const method of ['log', 'warn', 'error'] as const) vi.spyOn(console, method).mockImplementation(() => {});
});

afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

describe('checkModelLimits', () => {
  it('adds the input count and maxTokens, and fits at exactly the window', () => {
    expect(checkModelLimits(LLAMA, { messages, inputTokenCount: 20_000, maxTokens: 4_000 })).toEqual({
      provider: 'cloudflare', model: LLAMA, contextWindow: 24_000,
      inputTokens: 20_000, inputTokensSource: 'caller',
      outputTokens: 4_000, outputTokensSource: 'request',
      totalTokens: 24_000, fits: true, availableOutputTokens: 4_000,
    });
    expect(checkModelLimits(LLAMA, { messages, inputTokenCount: 20_000, maxTokens: 4_001 }))
      .toMatchObject({ totalTokens: 24_001, fits: false, availableOutputTokens: 4_000 });
  });

  it('estimates the input from messages and system prompt without a count, or with an unusable one', () => {
    const request = { messages: [{ role: 'user' as const, content: 'x'.repeat(400) }], systemPrompt: 'y'.repeat(40), maxTokens: 10 };
    expect(checkModelLimits(LLAMA, request)).toMatchObject({ inputTokens: 110, inputTokensSource: 'estimate', totalTokens: 120 });
    expect(checkModelLimits(LLAMA, { ...request, inputTokenCount: -1 })).toMatchObject({ inputTokens: 110, inputTokensSource: 'estimate' });
  });

  it('without maxTokens uses the configured default, then the documented one, then none', () => {
    const request = { messages, inputTokenCount: 100 };
    expect(checkModelLimits(LLAMA, request, { defaultMaxTokens: 2_000 })).toMatchObject({ outputTokens: 2_000, outputTokensSource: 'configured-default' });
    expect(checkModelLimits(LLAMA, request)).toMatchObject({ outputTokens: 256, outputTokensSource: 'model-default' });
    expect(checkModelLimits('@cf/zai-org/glm-5.3', request)).toMatchObject({ outputTokens: 0, outputTokensSource: 'none', totalTokens: 100 });
    expect(checkModelLimits(LLAMA, { ...request, maxTokens: 50 }, { defaultMaxTokens: 2_000 })).toMatchObject({ outputTokens: 50, outputTokensSource: 'request' });
  });

  it('ignores the Workers AI default for other providers', () => {
    expect(checkModelLimits('openai/gpt-oss-120b', { messages }, { provider: 'groq', defaultMaxTokens: 2_000 }))
      .toMatchObject({ provider: 'groq', outputTokensSource: 'none' });
  });

  it.each([0, -5, Number.NaN, Infinity, 'lots', ''])('counts a maxTokens that is no positive number (%s) as no output', value => {
    const maxTokens = value as number;
    expect(checkModelLimits(LLAMA, { messages, maxTokens })).toMatchObject({ outputTokens: 0, outputTokensSource: 'none' });
  });

  it.each([[1.5, 2], ['8000', 8_000]])('counts maxTokens %s, which would be sent, as %s', (value, outputTokens) => {
    expect(checkModelLimits(LLAMA, { messages, maxTokens: value as number })).toMatchObject({ outputTokens, outputTokensSource: 'request' });
  });

  it('treats a null maxTokens as unset', () => {
    expect(checkModelLimits(LLAMA, { messages, maxTokens: null as unknown as number })).toMatchObject({ outputTokens: 256, outputTokensSource: 'model-default' });
  });

  it('counts the 512 sent for images on Llama 3.2 Vision, unless a limit is set', () => {
    const source: OutputTokensSource = 'adapter-default';
    expect(checkModelLimits(VISION, { messages, images })).toMatchObject({ outputTokens: 512, outputTokensSource: source });
    expect(checkModelLimits(VISION, { messages })).toMatchObject({ outputTokens: 256, outputTokensSource: 'model-default' });
    expect(checkModelLimits(VISION, { messages, images }, { defaultMaxTokens: 900 })).toMatchObject({ outputTokens: 900 });
    expect(checkModelLimits(VISION, { messages, images, maxTokens: 50 })).toMatchObject({ outputTokens: 50 });
  });

  it('counts the system prompt and output limit of a canonical request converted with canonicalToLLMRequest', () => {
    const canonical: CanonicalLLMRequest = {
      messages: [{ role: 'user', content: 'Hi' }], system: 'x'.repeat(80_000), sampling: { maxTokens: 8_000 },
    };
    expect(checkModelLimits(LLAMA, canonicalToLLMRequest(canonical)))
      .toMatchObject({ inputTokens: 20_001, outputTokens: 8_000, outputTokensSource: 'request', fits: false });
  });

  it('never reports a negative number of available output tokens', () => {
    expect(checkModelLimits(LLAMA, { messages, inputTokenCount: 30_000 })).toMatchObject({ fits: false, availableOutputTokens: 0 });
  });

  it('checks the chosen host of a shared model, and returns undefined outside the catalog', () => {
    for (const provider of ['cerebras', 'groq'] as const) {
      const entry = MODEL_CATALOG.find(e => e.provider === provider && e.model === 'openai/gpt-oss-120b')!;
      expect(checkModelLimits('openai/gpt-oss-120b', { messages }, { provider }))
        .toMatchObject({ provider, contextWindow: entry.capabilities.maxContextLength });
    }
    expect(checkModelLimits(LLAMA, { messages }, { provider: 'groq' })).toBeUndefined();
    expect(checkModelLimits('@cf/unknown/model', { messages })).toBeUndefined();
  });

  it('checks the model argument, not request.model', () => {
    expect(checkModelLimits(LLAMA, { model: '@cf/zai-org/glm-5.3', messages })?.contextWindow).toBe(24_000);
  });
});

describe("contextWindowPinCheck: 'input-and-output'", () => {
  it('rejects input plus maxTokens over the window before any call, with the numbers', async () => {
    const { llm, run } = setup();
    const error = await caught(llm.generateResponse(pinned(20_000, { maxTokens: 4_001 })));
    expect(error).toBeInstanceOf(ContextWindowExceededError);
    expect(error).toBeInstanceOf(NoRouteError);
    expect(error).toMatchObject({
      code: 'NO_ROUTE', model: LLAMA, contextWindow: 24_000, inputTokens: 20_000, inputTokensSource: 'caller',
      outputTokens: 4_001, outputTokensSource: 'request', reason: 'no-other-provider',
    });
    expect((error as Error).message).toContain('20000 input tokens plus up to 4001 output tokens');
    expect(run).not.toHaveBeenCalled();
  });

  it('sends a request that fills the window exactly', async () => {
    const { llm, run } = setup();
    await llm.generateResponse(pinned(20_000, { maxTokens: 4_000 }));
    expect(run).toHaveBeenCalledTimes(1);
  });

  it('true still counts the input only, and its error has no output fields', async () => {
    const { llm, run } = setup({ contextWindowPinCheck: true });
    await llm.generateResponse(pinned(20_000, { maxTokens: 10_000 }));
    expect(run).toHaveBeenCalledTimes(1);
    const error = await caught(llm.generateResponse(pinned(24_001, { maxTokens: 10_000 })));
    expect(error).toBeInstanceOf(ContextWindowExceededError);
    expect((error as ContextWindowExceededError).outputTokens).toBeUndefined();
    expect((error as ContextWindowExceededError).outputTokensSource).toBeUndefined();
    expect((error as Error).message).not.toContain('output tokens');
  });

  it("without maxTokens counts the model's documented default", async () => {
    const { llm, run } = setup();
    await llm.generateResponse(pinned(23_744));
    expect(run).toHaveBeenCalledTimes(1);
    expect(await caught(llm.generateResponse(pinned(23_745)))).toMatchObject({ outputTokens: 256, outputTokensSource: 'model-default' });
    expect(run).toHaveBeenCalledTimes(1);
  });

  it('without maxTokens counts the configured Workers AI default, also after updateConfig', async () => {
    const { llm, run } = setup({}, 5_000);
    expect(await caught(llm.generateResponse(pinned(20_000)))).toMatchObject({ outputTokens: 5_000, outputTokensSource: 'configured-default' });
    llm.updateConfig({ cloudflare: { ai: { run } as unknown as Ai, maxRetries: 0, defaultMaxTokens: 1_000 } });
    await llm.generateResponse(pinned(20_000));
    expect(run).toHaveBeenCalledTimes(1);
  });

  it('falls back to a provider that holds input and output, reporting the skip', async () => {
    const { llm, run, fetchMock } = setup({ nvidia: { apiKey: 'test', maxRetries: 0 } });
    const response = await llm.generateResponse(pinned(20_000, { maxTokens: 10_000 }));
    expect(response.provider).toBe('nvidia');
    expect(response.fallback?.failedAttempts).toEqual([expect.objectContaining({ provider: 'cloudflare', errorCode: 'CONTEXT_WINDOW' })]);
    expect(run).not.toHaveBeenCalled();
    expect(fetchMock).toHaveBeenCalledTimes(1);
  });

  it("doesn't fall back to a provider that holds the input but not the output", async () => {
    const window = getCatalogEntry('deepseek-ai/deepseek-v4-flash')!.capabilities.maxContextLength;
    const { llm, run, fetchMock } = setup({ nvidia: { apiKey: 'test', maxRetries: 0 } });
    const error = await caught(llm.generateResponse(pinned(window - 10_000, { maxTokens: 10_001 })));
    expect(error).toMatchObject({ name: 'ContextWindowExceededError', reason: 'no-other-provider' });
    expect(run).not.toHaveBeenCalled();
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it('with allowFallback: false rejects even when another provider fits', async () => {
    const { llm, fetchMock } = setup({ nvidia: { apiKey: 'test', maxRetries: 0 } });
    expect(await caught(llm.generateResponse(pinned(20_000, { maxTokens: 10_000, allowFallback: false }))))
      .toMatchObject({ name: 'ContextWindowExceededError', reason: 'allowFallback-false' });
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it('applies to streams, classify and getRoutingInfo', async () => {
    const { llm, run } = setup();
    const request = pinned(20_000, { maxTokens: 4_001 });
    await expect(llm.generateManagedResponseStream({ ...request, stream: true })).rejects.toBeInstanceOf(ContextWindowExceededError);
    await expect(llm.classify(request)).rejects.toBeInstanceOf(ContextWindowExceededError);
    expect(() => llm.getRoutingInfo(request)).toThrow(ContextWindowExceededError);
    expect(run).not.toHaveBeenCalled();
  });

  it('checks each tool-loop turn, stopping when the output no longer fits', async () => {
    const tool: Tool = { type: 'function', function: { name: 'lookup', description: 'Look up', parameters: { type: 'object', properties: {} } } };
    const { llm, run } = setup();
    run.mockResolvedValue({
      choices: [{ index: 0, finish_reason: 'tool_calls', message: { role: 'assistant', content: null,
        tool_calls: [{ id: 'call-1', type: 'function', function: { name: 'lookup', arguments: '{}' } }] } }],
      usage: { prompt_tokens: 3, completion_tokens: 2, total_tokens: 5 },
    });
    const error = await caught(llm.generateResponseWithTools(
      pinned(20_000, { maxTokens: 3_500, tools: [tool] }), { execute: async () => 'x'.repeat(4_000) },
    ));
    expect(error).toMatchObject({ name: 'ContextWindowExceededError', inputTokensSource: 'mixed', outputTokens: 3_500 });
    expect(run).toHaveBeenCalledTimes(1);
  });

  it("leaves unpinned requests and models outside the catalog unchecked", async () => {
    const { llm, run } = setup();
    await llm.generateResponse({ messages, inputTokenCount: 5_000_000, maxTokens: 10 });
    expect(run).toHaveBeenCalledTimes(1);
    // Rejected by the adapter as unknown, not by the window check.
    const error = await caught(llm.generateResponse(pinned(5_000_000, { model: '@cf/unknown/model', maxTokens: 10 })));
    expect(error).not.toBeInstanceOf(ContextWindowExceededError);
  });

  it('counts the 512 that analyzeImage sends when no limit is set', async () => {
    const { llm, run } = setup();
    const request = { model: VISION, messages: [{ role: 'user' as const, content: 'Describe it.' }], images };
    await llm.generateResponse({ ...request, inputTokenCount: 127_488 });
    expect(run.mock.calls[0][1]).toMatchObject({ max_tokens: 512 });
    expect(await caught(llm.generateResponse({ ...request, inputTokenCount: 127_489 })))
      .toMatchObject({ name: 'ContextWindowExceededError', outputTokens: 512, outputTokensSource: 'adapter-default' });
    expect(run).toHaveBeenCalledTimes(1);
  });

  describe('with contextWindowModelSwitch', () => {
    const FLASH = 'deepseek-ai/deepseek-v4-flash';
    const window = getCatalogEntry(FLASH)!.capabilities.maxContextLength;
    const both = { nvidia: { apiKey: 'test', maxRetries: 0 }, contextWindowModelSwitch: true };

    it('switches a fallback provider that holds the input but not the output', async () => {
      const { llm, run } = setup(both);
      const response = await llm.generateResponse(pinned(window - 1_000, { maxTokens: 1_001 }));
      expect(response.provider).toBe('nvidia');
      expect(response.contextWindowSwitch?.from).toBe(FLASH);
      expect(getCatalogEntry(response.contextWindowSwitch!.to)!.capabilities.maxContextLength).toBeGreaterThan(window);
      expect(run).not.toHaveBeenCalled();
    });

    it('leaves the fallback model alone when it holds both', async () => {
      const { llm } = setup(both);
      const response = await llm.generateResponse(pinned(window - 1_000, { maxTokens: 1_000 }));
      expect(response).toMatchObject({ provider: 'nvidia', model: FLASH });
      expect(response.contextWindowSwitch).toBeUndefined();
    });

    it("serves a Groq pin at every size up to the larger Cerebras model", async () => {
      const { llm } = setup({
        cloudflare: undefined, preferredProvider: 'groq', contextWindowModelSwitch: true,
        groq: { apiKey: 'test', maxRetries: 0 }, cerebras: { apiKey: 'test', maxRetries: 0 },
      });
      for (const count of [127_000, 127_999, 128_001, 129_000]) {
        const response = await llm.generateResponse(pinned(count, { model: 'llama-3.3-70b-versatile', maxTokens: 2_000 }));
        expect(response).toMatchObject({ provider: 'cerebras', model: 'zai-glm-4.7' });
      }
    });

    it('picks fallback models by input alone when the pin check is true or the request is unpinned', async () => {
      const inputOnly = setup({ ...both, contextWindowPinCheck: true }).llm;
      expect(await inputOnly.generateResponse(pinned(window - 1_000, { maxTokens: 1_001 }))).toMatchObject({ model: FLASH });
      const { llm } = setup({ ...both, cloudflare: undefined, preferredProvider: 'nvidia' });
      expect(await llm.generateResponse({ messages, inputTokenCount: window - 1_000, maxTokens: 1_001 })).toMatchObject({ model: FLASH });
    });
  });

  it('rejects a misspelt mode in the constructor and updateConfig', () => {
    const misspelt = { contextWindowPinCheck: 'input_and_output' as 'input-and-output' };
    expect(() => setup(misspelt)).toThrow(ConfigurationError);
    const { llm } = setup();
    expect(() => llm.updateConfig(misspelt)).toThrow("contextWindowPinCheck must be true, false or 'input-and-output'");
    for (const contextWindowPinCheck of [undefined, true, false] as const) expect(() => setup({ contextWindowPinCheck })).not.toThrow();
  });

  it('has its own response cache key', async () => {
    const keys = new Set<string>();
    for (const contextWindowPinCheck of [undefined, true, 'input-and-output'] as const) {
      const cache = { get: vi.fn().mockResolvedValue(null), put: vi.fn().mockResolvedValue(undefined) };
      await setup({ contextWindowPinCheck, responseCache: cache }).llm.generateResponse(pinned(10));
      keys.add(cache.get.mock.calls[0][0]);
    }
    expect(keys.size).toBe(3);
  });
});
