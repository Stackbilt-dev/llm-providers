import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { CostTracker, CreditLedger, LLMProviderFactory, ToolLoopLimitError } from '../index.js';
import type { AbandonedCallEvent, ProviderFactoryConfig } from '../index.js';
import { CloudflareProvider } from '../providers/cloudflare.js';
import type { LLMRequest, QuotaRecordInput } from '../types.js';

const CF = '@cf/openai/gpt-oss-120b';
const GROQ = 'llama-3.3-70b-versatile';
const messages: LLMRequest['messages'] = [{ role: 'user', content: 'hello wd' }]; // 2 tokens
const request = { model: CF, messages, maxTokens: 100, tenantId: 't', requestId: 'r' };
const never = () => new Promise<never>(() => {});
const caught = (promise: Promise<unknown>) => promise.then(() => { throw new Error('expected a rejection'); }, error => error);
const later = (ms = 5) => new Promise(resolve => setTimeout(resolve, ms));
const answer = { response: 'hi', usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 } };
const estimate = (req: LLMRequest = request, config = {}) =>
  new CloudflareProvider({ ai: { run: never } as unknown as Ai, ...config }).estimateCost(req);
/** A Workers AI stream that sends `frames` and then stays open. */
const open = (...frames: unknown[]) => new ReadableStream<Uint8Array>({
  start(controller) {
    for (const frame of frames) controller.enqueue(new TextEncoder().encode(`data: ${JSON.stringify(frame)}\n\n`));
  },
});

/** The breaker is off: after a failure it turns away a random share of calls. */
function setup(run: (...args: any[]) => unknown, cloudflare: Record<string, unknown> = {}, config: Partial<ProviderFactoryConfig> = {}) {
  const records: QuotaRecordInput[] = [];
  const events: AbandonedCallEvent[] = [];
  const ledger = new CreditLedger({ budgets: [{ provider: 'cloudflare', monthlyBudget: 100 }] });
  const llm = new LLMProviderFactory({
    cloudflare: { ai: { run } as unknown as Ai, maxRetries: 0, timeout: 20, enableCircuitBreaker: false, ...cloudflare },
    stateScope: 'client', costOptimization: true, ledger,
    quotaHook: { check: async () => ({ allowed: true }), record: async input => { records.push(input); } },
    hooks: { onAbandonedCall: event => { events.push(event); } },
    ...config,
  });
  const costs = () => {
    const analytics = llm.getCostAnalytics();
    return 'breakdown' in analytics ? analytics.breakdown : {};
  };
  return { llm, records, events, ledger, costs };
}

describe('abandoned Workers AI calls', () => {
  const fetchMock = vi.fn();
  beforeEach(() => { fetchMock.mockReset(); vi.stubGlobal('fetch', fetchMock); });
  afterEach(() => { vi.unstubAllGlobals(); });

  it('records a timed-out call everywhere, marked as an estimate', async () => {
    const { llm, records, events, ledger, costs } = setup(never);
    expect(await caught(llm.generateResponse(request))).toMatchObject({ code: 'TIMEOUT', cancelled: false });
    const cost = estimate();
    expect(cost).toBeGreaterThan(0);
    expect(records).toEqual([{
      tenantId: 't', provider: 'cloudflare', model: CF, actualCost: cost,
      inputTokens: 2, outputTokens: 100, metadata: undefined, abandoned: true,
    }]);
    expect(events).toEqual([{
      provider: 'cloudflare', model: CF, requestId: 'r', tenantId: 't', timestamp: expect.any(Number),
      usage: {
        inputTokens: 2, outputTokens: 100, totalTokens: 102, cost,
        costProvenance: 'catalog_estimate', tokenProvenance: 'estimated',
      },
    }]);
    expect(costs().cloudflare).toMatchObject({ totalCost: cost, requestCount: 1, abandonedRequests: 1, abandonedCost: cost });
    expect(ledger.getProviderAccumulator('cloudflare')).toMatchObject({ spend: cost, requestCount: 1 });
  });

  it('prices the default output limit when the request sets none', async () => {
    const { llm, records } = setup(never, { defaultMaxTokens: 300 });
    await caught(llm.generateResponse({ model: CF, messages }));
    expect(records).toMatchObject([{ outputTokens: 300, actualCost: estimate({ model: CF, messages }, { defaultMaxTokens: 300 }) }]);
  });

  it('counts the system prompt, tools and tool results that were sent', async () => {
    const tools: LLMRequest['tools'] = [{ type: 'function', function: { name: 'f', description: 'd'.repeat(8_000), parameters: {} } }];
    const history: LLMRequest['messages'] = [
      ...messages,
      { role: 'assistant', content: '', toolCalls: [{ id: '1', type: 'function', function: { name: 'f', arguments: 'a'.repeat(40) } }] },
      { role: 'user', content: '', toolResults: [{ id: '1', output: 'o'.repeat(4_000) }] },
    ];
    const full = { ...request, messages: history, systemPrompt: 's'.repeat(40_000), tools };
    const { llm, records } = setup(never);
    await caught(llm.generateResponse(full));
    const inputTokens = 2 + 10 + 1_000 + 10_000 + Math.ceil(JSON.stringify(tools).length / 4);
    expect(records).toMatchObject([{ inputTokens, outputTokens: 100 }]);
    // Priced for those tokens; `estimateCost` prices a caller's count the same way.
    expect(records[0].actualCost).toBeCloseTo(estimate({ ...request, inputTokenCount: inputTokens }), 12);

    // The caller's own count is used as it is.
    await caught(llm.generateResponse({ ...full, inputTokenCount: 12_345 }));
    expect(records[1]).toMatchObject({ inputTokens: 12_345 });
  });

  it.each([
    ['@cf/qwen/qwen3-30b-a3b-fp8', 2000],
    [CF, 256],
    ['@cf/zai-org/glm-5.2', 1000], // No documented default.
  ])('uses the documented default output limit of %s: %i', async (model, outputTokens) => {
    const { llm, records } = setup(never);
    await caught(llm.generateResponse({ model, messages }));
    await caught(llm.generateManagedResponseStream({ model, messages }));
    const actualCost = estimate({ model, messages, maxTokens: outputTokens });
    expect(records).toMatchObject([{ outputTokens, actualCost }, { outputTokens, actualCost }]);
  });

  it.each([20, undefined])('records an aborted call once, and nothing for its late answer (timeout %s)', async timeout => {
    const { llm, records } = setup(async () => { await later(10); return answer; }, { timeout });
    const controller = new AbortController();
    const error = caught(llm.generateResponse({ ...request, signal: controller.signal }));
    await later(2);
    controller.abort();
    expect(await error).toMatchObject({ code: 'REQUEST_ABORTED', cancelled: false });
    await later(40);
    expect(records).toMatchObject([{ abandoned: true }]);
  });

  it('records each attempt that times out, with or without a signal, and then the answer', async () => {
    for (const signal of [undefined, new AbortController().signal]) {
      const run = vi.fn().mockImplementationOnce(never).mockImplementationOnce(never).mockResolvedValue(answer);
      const { llm, records, costs } = setup(run, { maxRetries: 2, retryDelay: 1 });
      vi.spyOn(Math, 'random').mockReturnValue(0);
      const response = await llm.generateResponse({ ...request, ...(signal ? { signal } : {}) });
      expect(records.map(record => record.abandoned)).toEqual([true, true, undefined]);
      expect(costs().cloudflare).toMatchObject({ requestCount: 3, abandonedRequests: 2 });
      expect(costs().cloudflare.totalCost).toBeCloseTo(2 * estimate() + response.usage.cost, 12);
      vi.restoreAllMocks();
    }
  }, 20_000);

  it('charges Workers AI, not the fallback provider, and records before the fallback runs', async () => {
    const { llm, records, costs } = setup(never, {}, { groq: { apiKey: 'k', maxRetries: 0 } });
    let before = 0;
    fetchMock.mockImplementation(async () => {
      before = records.length;
      return new Response(JSON.stringify({
        id: '1', object: 'chat.completion', created: 1, model: GROQ,
        choices: [{ index: 0, message: { role: 'assistant', content: 'hi' }, finish_reason: 'stop' }],
        usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 },
      }));
    });
    expect((await llm.generateResponse(request)).provider).toBe('groq');
    expect(before).toBe(1);
    expect(records.map(({ provider, abandoned }) => [provider, abandoned])).toEqual([['cloudflare', true], ['groq', undefined]]);
    expect(costs().groq).not.toHaveProperty('abandonedCost');
  });

  it('records nothing when no call may still be running', async () => {
    // HTTP calls are really stopped.
    fetchMock.mockImplementation((_url, init: RequestInit) => new Promise((_, reject) => {
      init.signal!.addEventListener('abort', () => reject(new DOMException('aborted', 'AbortError')));
    }));
    const http = setup(never, {}, { cloudflare: undefined, groq: { apiKey: 'k', maxRetries: 0, timeout: 10 } });
    expect(await caught(http.llm.generateResponse({ model: GROQ, messages }))).toMatchObject({ code: 'TIMEOUT', cancelled: true });
    expect(http.records).toEqual([]);

    // Workers AI answered, or failed by itself, including with its own timeout.
    for (const failure of [new Error('boom'), new Error('3007: Request timeout')]) {
      const failed = setup(async () => { throw failure; });
      await caught(failed.llm.generateResponse(request));
      await caught(failed.llm.generateManagedResponseStream(request));
      expect(failed.records).toEqual([]);
    }

    // Aborted before the call was made.
    const run = vi.fn(never);
    const early = setup(run);
    await caught(early.llm.generateResponse({ ...request, signal: AbortSignal.abort() }));
    await caught(early.llm.generateManagedResponseStream({ ...request, signal: AbortSignal.abort() }));
    expect(run).not.toHaveBeenCalled();
    expect(early.records).toEqual([]);
  });

  it('records only the abandoned attempt when aborted between retries', async () => {
    const { llm, records } = setup(never, { maxRetries: 3 });
    const controller = new AbortController();
    const error = caught(llm.generateResponse({ ...request, signal: controller.signal }));
    await later(60); // The first attempt timed out; the second waits a second.
    controller.abort();
    expect(await error).toMatchObject({ code: 'REQUEST_ABORTED', cancelled: false });
    expect(records).toHaveLength(1);
  });

  describe('streams', () => {
    it('records a stream that times out while opening, or is aborted before output', async () => {
      const timedOut = setup(never);
      expect(await caught(timedOut.llm.generateManagedResponseStream(request))).toMatchObject({ code: 'TIMEOUT', cancelled: false });
      expect(timedOut.records).toMatchObject([{ actualCost: estimate(), abandoned: true }]);

      for (const run of [never, async () => open()]) {
        const { llm, records, events } = setup(run, { timeout: 0 });
        const controller = new AbortController();
        const error = caught(llm.generateManagedResponseStream({ ...request, signal: controller.signal }));
        await later();
        controller.abort();
        expect(await error).toMatchObject({ code: 'REQUEST_ABORTED', cancelled: false });
        expect(records).toMatchObject([{ actualCost: estimate(), abandoned: true }]);
        expect(events).toHaveLength(1);
      }
    });

    it('charges reported usage instead of the estimate', async () => {
      const { llm, records } = setup(async () => open({ usage: { prompt_tokens: 7, completion_tokens: 3 } }), { streamBodyTimeout: 20 });
      await caught(llm.generateManagedResponseStream(request));
      expect(records).toMatchObject([{ inputTokens: 7, outputTokens: 3 }]);
      expect(records[0]).not.toHaveProperty('abandoned');
    });

    it('settles a stream with output once, as before', async () => {
      const { llm, records, events } = setup(async () => open({ response: 'hi' }));
      const controller = new AbortController();
      const { completion } = await llm.generateManagedResponseStream({ ...request, signal: controller.signal });
      controller.abort();
      expect(await completion).toMatchObject({ outcome: 'cancelled' });
      expect(records).toHaveLength(1);
      expect(records[0]).not.toHaveProperty('abandoned');
      expect(events).toEqual([]);
    });
  });

  it('counts abandoned calls towards a tool loop cost cap', async () => {
    const config = { maxRetries: 1, retryDelay: 1 };
    const toolCall = { choices: [{ message: { content: '', tool_calls: [{ id: '1', type: 'function', function: { name: 'f', arguments: '{}' } }] }, finish_reason: 'tool_calls' }], usage: answer.usage };
    const tools: LLMRequest['tools'] = [{ type: 'function', function: { name: 'f', description: 'f', parameters: {} } }];
    const run = () => vi.fn().mockImplementationOnce(never).mockResolvedValueOnce(toolCall).mockResolvedValue(answer);
    const execute = vi.fn(async () => 'ok');

    const spent: number[] = [];
    const response = await setup(run(), config).llm.generateResponseWithTools({ ...request, tools }, { execute }, {
      onIteration: (_, state) => { spent.push(state.cumulativeCost); },
    });
    expect(spent[0]).toBeGreaterThan(estimate());
    expect(response.metadata?.cumulativeCost).toBeGreaterThan(spent[0]);
    expect(response.usage.cost).toBeLessThan(estimate());

    execute.mockClear();
    expect(await caught(setup(run(), config).llm.generateResponseWithTools({ ...request, tools }, { execute },
      { maxCostUSD: estimate() }))).toBeInstanceOf(ToolLoopLimitError);
    expect(execute).not.toHaveBeenCalled();
  }, 20_000);

  it('can push a request past a cost fallback rule', async () => {
    const firstFallback = async (threshold: number) => {
      const { llm } = setup(never, {}, {
        groq: { apiKey: 'k', maxRetries: 0 }, cerebras: { apiKey: 'k', maxRetries: 0 },
        fallbackRules: [{ condition: 'cost', threshold, fallbackProvider: 'groq' }],
      });
      fetchMock.mockReset().mockImplementation(async () => new Response('{}', { status: 400 }));
      await caught(llm.generateResponse(request));
      return String(fetchMock.mock.calls[0][0]);
    };
    expect(await firstFallback(estimate() / 2)).toContain('groq');
    expect(await firstFallback(estimate() * 2)).toContain('cerebras');
  });

  it('records an abandoned image analysis; its telemetry still says the cost is unknown', async () => {
    const attempts: unknown[] = [];
    const { llm, records } = setup(never, {}, { hooks: { onImageAnalysisAttempt: event => { attempts.push(event); } } });
    await caught(llm.analyzeImage({
      image: { data: 'aGk=', mimeType: 'image/png' }, prompt: 'what', model: '@cf/meta/llama-3.2-11b-vision-instruct',
    }));
    expect(records).toMatchObject([{ model: '@cf/meta/llama-3.2-11b-vision-instruct', outputTokens: 512, abandoned: true }]);
    expect(attempts).toMatchObject([{ costUsd: null, costProvenance: 'unknown' }]);
  });

  it('still throws the timeout when recording fails', async () => {
    for (const record of [() => { throw new Error('sync'); }, async () => { throw new Error('async'); }]) {
      const { llm } = setup(never, {}, { quotaHook: { check: async () => ({ allowed: true }), record } });
      expect(await caught(llm.generateResponse(request))).toMatchObject({ code: 'TIMEOUT', cancelled: false });
      expect(await caught(llm.generateManagedResponseStream(request))).toMatchObject({ code: 'TIMEOUT', cancelled: false });
    }
  });

  it("adds the estimate to a provider's own metrics", async () => {
    const provider = new CloudflareProvider({ ai: { run: never } as unknown as Ai, maxRetries: 0, timeout: 10, enableCircuitBreaker: false });
    await caught(provider.generateResponse(request));
    expect(provider.getMetrics().totalCost).toBeCloseTo(estimate(), 12);
    await caught((await provider.streamResponse(request)).getReader().read());
    expect(provider.getMetrics()).toMatchObject({ requestCount: 2, errorCount: 2 });
    expect(provider.getMetrics().totalCost).toBeCloseTo(2 * estimate(), 12);
  });
});

describe('CostTracker.recordAbandoned', () => {
  it('adds to the totals and keeps a separate count, until reset', () => {
    const tracker = new CostTracker();
    tracker.record('cloudflare', 1, 1, 1);
    expect(tracker.breakdown().cloudflare).not.toHaveProperty('abandonedCost');
    tracker.recordAbandoned('cloudflare', { inputTokens: 2, outputTokens: 3, totalTokens: 5, cost: 4 });
    expect(tracker.getCostBreakdown().cloudflare).toMatchObject({
      totalCost: 5, cost: 5, requestCount: 2, inputTokens: 3, outputTokens: 4, abandonedRequests: 1, abandonedCost: 4,
    });
    expect(tracker.drain().cloudflare.abandonedCost).toBe(4);
    expect(tracker.breakdown()).toEqual({});
  });
});
