import { afterEach, describe, expect, it, vi } from 'vitest';
import {
  LLMProviders, NoRouteError, StructuredOutputUnsupportedError, canonicalToLLMRequest, getGatewayRoutePlan, getRoutingInfo,
  ResilienceContext, rankModels, getProviderDefaultModel, getRecommendedModel,
  inferUseCaseFromRequest, normalizeCanonicalRequest, normalizeLegacyRequest,
  type LLMRequest, type RoutingInfo,
} from '../index';
import { AnthropicProvider } from '../providers/anthropic';
import { GroqProvider } from '../providers/groq';
import { OpenAIProvider } from '../providers/openai';

const request: LLMRequest = { messages: [{ role: 'user', content: 'Hello' }] };
const hint = { workload: 'code_draft', source: 'gate', confidence: 0.8 } as const;
const anthropic = { apiKey: 'fake', maxRetries: 0 };
const client = new LLMProviders({ anthropic, stateScope: 'client' });

afterEach(() => { vi.restoreAllMocks(); vi.unstubAllGlobals(); });

describe('routing hints', () => {
  it.each([
    ['summary', 'COST_EFFECTIVE'], ['code_draft', 'HIGH_PERFORMANCE'],
    ['planning', 'BALANCED'], ['research', 'RESEARCH'], ['LONG_CONTEXT', 'LONG_CONTEXT'],
    ['tool_loop', 'TOOL_CALLING'], ['VISION', 'VISION'],
  ] as const)('classifies %s consistently', (workload, useCase) => {
    const annotated = { ...request, routing: { workload, source: 'gate' } };
    const expected = { useCase, useCaseSource: 'hint', routingHintSource: 'gate' };
    expect(client.getRoutingInfo(annotated)).toMatchObject(expected);
    expect(getRoutingInfo(annotated)).toMatchObject(expected);
    expect(getGatewayRoutePlan(annotated).routing).toMatchObject(expected);
    expect(client.getRoutingInfo({ ...request, metadata: { useCase: useCase.toLowerCase() } }))
      .toMatchObject({ useCase, useCaseSource: 'hint' });
  });

  it('reports the ranked use case and dispatches the model it selected', async () => {
    const annotated = { ...request, routing: hint, metadata: { useCase: 'summary' } };
    const info = client.getRoutingInfo(annotated);
    expect(info).toMatchObject({ useCase: 'HIGH_PERFORMANCE', model: 'claude-opus-4-6' });
    expect(client.getRecommendedModel(annotated)).toBe(info.model);
    const send = vi.spyOn(AnthropicProvider.prototype, 'generateResponse').mockResolvedValue({
      provider: 'anthropic', model: info.model, message: 'ok', responseTime: 1,
      usage: { inputTokens: 1, outputTokens: 1, totalTokens: 2, cost: 0 },
    });
    await client.generateResponse(annotated);
    expect(send.mock.calls[0][0].model).toBe(info.model);
  });

  it('reports legacy and cost-optimized rankings without re-inferring them', () => {
    const optimized = new LLMProviders({ anthropic, costOptimization: true, stateScope: 'client' });
    expect(optimized.getRoutingInfo(request)).toMatchObject({ useCase: 'COST_EFFECTIVE', useCaseSource: 'cost_override' });
    expect(optimized.getRoutingInfo({ ...request, metadata: { useCase: 'ReSeArCh' } }))
      .toMatchObject({ useCase: 'RESEARCH', useCaseSource: 'hint' });
    expect(optimized.getRoutingInfo({ ...request, routing: { workload: 'planning' } }))
      .toMatchObject({ useCase: 'BALANCED', useCaseSource: 'hint' });
  });

  it.each(['reserch', '__proto__', 'constructor', false, null])('reports unknown workload %s', workload => {
    const expected = { useCase: 'BALANCED', useCaseSource: 'inferred', routingHintRejected: 'unknown_workload' };
    expect(client.getRoutingInfo({ ...request, metadata: { useCase: workload } })).toMatchObject(expected);
    expect(getRoutingInfo({ ...request, routing: { workload: workload as never, source: 'gate' } }))
      .toMatchObject({ ...expected, routingHintSource: 'gate' });
  });

  it('keeps the original metadata.useCase contract', () => {
    const tools: LLMRequest['tools'] = [{
      type: 'function', function: { name: 'lookup', description: 'lookup', parameters: { type: 'object', properties: {} } },
    }];
    const strict = new LLMProviders({ anthropic, routingHintMinConfidence: 0.9, stateScope: 'client' });
    for (const [useCase, model] of [['COST_EFFECTIVE', 'claude-haiku-4-5-20251001'], ['HIGH_PERFORMANCE', 'claude-opus-4-6']] as const) {
      for (const shape of [{ tools }, { response_format: { type: 'json_object' as const } }, { images: [{ data: 'YQ==', mimeType: 'image/png' }] }]) {
        const info = strict.getRoutingInfo({ ...request, ...shape, metadata: { useCase } });
        expect(info).toMatchObject({ useCase, model, useCaseSource: 'hint' });
        expect(info.routingHintRejected).toBeUndefined();
      }
    }
    // Workload class names were never accepted here.
    expect(client.getRoutingInfo({ ...request, metadata: { useCase: 'code_draft' } }))
      .toMatchObject({ useCase: 'BALANCED', model: 'claude-haiku-4-5-20251001', routingHintRejected: 'unknown_workload' });
    const groq = new LLMProviders({ groq: { apiKey: 'fake' }, stateScope: 'client' });
    expect(groq.getRoutingInfo({
      ...request, metadata: { useCase: 'RESEARCH' }, builtInTools: [{ type: 'visit_website' }], response_format: { type: 'json_object' },
    }).model).toBe('groq/compound');
  });

  it('reports the preferred provider default rather than a hint that did not pick the model', () => {
    const llm = new LLMProviders({ anthropic, preferredProvider: 'anthropic', costOptimization: true, stateScope: 'client' });
    expect(llm.getRoutingInfo({ ...request, routing: hint })).toMatchObject({
      model: 'claude-haiku-4-5-20251001', useCase: 'BALANCED', useCaseSource: 'inferred',
      routingHintRejected: 'provider_default', routingHintSource: hint.source,
    });
    const plain = llm.getRoutingInfo(request);
    expect(plain).toMatchObject({ useCase: 'BALANCED', useCaseSource: 'inferred' });
    expect(plain.routingHintRejected).toBeUndefined();
  });

  it('never swaps a pin that lacks a built-in tool', async () => {
    const llm = new LLMProviders({ anthropic, groq: { apiKey: 'fake', maxRetries: 0 }, stateScope: 'client' });
    const claude = vi.spyOn(AnthropicProvider.prototype, 'generateResponse').mockResolvedValue({
      provider: 'anthropic', model: 'claude-haiku-4-5-20251001', message: 'ok', responseTime: 1,
      usage: { inputTokens: 1, outputTokens: 1, totalTokens: 2, cost: 0 },
    });
    const fetchMock = vi.fn();
    vi.stubGlobal('fetch', fetchMock);
    const builtInTools: LLMRequest['builtInTools'] = [{ type: 'web_search' }];
    const served = await llm.generateResponse({ ...request, model: 'claude-haiku-4-5-20251001', builtInTools });
    expect(served).toMatchObject({ provider: 'anthropic', model: 'claude-haiku-4-5-20251001' });
    expect(claude.mock.calls[0][0].model).toBe('claude-haiku-4-5-20251001');
    for (const model of ['llama-3.3-70b-versatile', 'groq/compound-beta']) {
      await expect(llm.generateResponse({ ...request, model, builtInTools })).rejects.toThrow(/does not support built-in tools|not supported/);
    }
    expect(claude).toHaveBeenCalledTimes(1);
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it.each(['error', 'breaker', 'unconfigured'] as const)('keeps the fallback of a pin with built-in tools (%s)', async mode => {
    const resilienceContext = new ResilienceContext();
    const llm = new LLMProviders({
      ...(mode === 'unconfigured' ? {} : { anthropic }), openai: { apiKey: 'fake', maxRetries: 0 },
      enableCircuitBreaker: true, resilienceContext,
    });
    if (mode === 'breaker') resilienceContext.circuitBreakers.getBreaker('anthropic').forceOpen();
    vi.spyOn(AnthropicProvider.prototype, 'generateResponse').mockRejectedValue(new Error('server error'));
    const openai = vi.spyOn(OpenAIProvider.prototype, 'generateResponse').mockImplementation(async input => ({
      provider: 'openai', model: input.model!, message: 'ok', responseTime: 1,
      usage: { inputTokens: 1, outputTokens: 1, totalTokens: 2, cost: 0 },
    }));
    const served = await llm.generateResponse({
      ...request, model: 'claude-haiku-4-5-20251001', builtInTools: [{ type: 'web_search' }],
    });
    expect(served.model).toBe('gpt-4o-mini');
    expect(openai).toHaveBeenCalledTimes(1);
  });

  it('keys a pinned built-in request on the hint that ranks its fallbacks', async () => {
    const cache = { get: vi.fn(async (_key: string) => null), put: vi.fn(async () => {}) };
    const llm = new LLMProviders({ anthropic, responseCache: cache, stateScope: 'client' });
    vi.spyOn(AnthropicProvider.prototype, 'generateResponse').mockResolvedValue({
      provider: 'anthropic', model: 'test', message: 'ok', responseTime: 1,
      usage: { inputTokens: 1, outputTokens: 1, totalTokens: 2, cost: 0 },
    });
    for (const workload of ['summary', 'code_draft'] as const) {
      await llm.generateResponse({
        ...request, model: 'claude-haiku-4-5-20251001', builtInTools: [{ type: 'web_search' }], routing: { workload },
      });
    }
    expect(new Set(cache.get.mock.calls.map(([key]) => key)).size).toBe(2);
  });

  it('routes a canonical round trip like the original request', () => {
    const llm = new LLMProviders({ anthropic, openai: { apiKey: 'fake' }, preferredProvider: 'anthropic', stateScope: 'client' });
    const shapes: Partial<LLMRequest>[] = [
      { tools: [{ type: 'function', function: { name: 'f', description: 'd', parameters: { type: 'object', properties: {} } } }] },
      { response_format: { type: 'json_object' } }, { images: [{ data: 'YQ==', mimeType: 'image/png' }] },
    ];
    for (const shape of shapes) {
      const input: LLMRequest = { ...request, ...shape, metadata: { useCase: 'COST_EFFECTIVE' } };
      const legacy = canonicalToLLMRequest(normalizeLegacyRequest(input));
      expect(legacy.routingRequirements).toBeUndefined();
      expect(llm.getRoutingInfo(legacy)).toMatchObject({ model: 'claude-sonnet-4-6' });
      expect(llm.getRoutingInfo(legacy).model).toBe(llm.getRoutingInfo(input).model);
    }
  });

  it('keeps a custom fallback rule after a canonical round trip', async () => {
    const llm = new LLMProviders({
      anthropic, openai: { apiKey: 'fake', maxRetries: 0 }, stateScope: 'client',
      fallbackRules: [{ condition: 'error', fallbackProvider: 'openai', fallbackModel: 'gpt-custom-ft' }],
    });
    vi.spyOn(AnthropicProvider.prototype, 'generateResponse').mockRejectedValue(new Error('server error'));
    const openai = vi.spyOn(OpenAIProvider.prototype, 'generateResponse').mockImplementation(async input => ({
      provider: 'openai', model: input.model!, message: 'ok', responseTime: 1,
      usage: { inputTokens: 1, outputTokens: 1, totalTokens: 2, cost: 0 },
    }));
    await llm.generateResponse(canonicalToLLMRequest(normalizeLegacyRequest({
      ...request, model: 'claude-haiku-4-5-20251001',
      tools: [{ type: 'function', function: { name: 'f', description: 'd', parameters: { type: 'object', properties: {} } } }],
    })));
    expect(openai.mock.calls[0][0].model).toBe('gpt-custom-ft');
  });

  it.each([
    ['an explicit requirement', { routingRequirements: { toolCalling: true } }],
    ['a named built-in tool', { builtInTools: [{ type: 'web_search' }] }],
  ] as [string, Partial<LLMRequest>][])('ignores a fallback rule whose model may lack %s', async (_name, extra) => {
    const llm = new LLMProviders({
      groq: { apiKey: 'fake', maxRetries: 0 }, openai: { apiKey: 'fake', maxRetries: 0 },
      preferredProvider: 'groq', stateScope: 'client',
      fallbackRules: [{ condition: 'error', fallbackProvider: 'openai', fallbackModel: 'gpt-custom-ft' }],
    });
    const groq = vi.spyOn(GroqProvider.prototype, 'generateResponse').mockRejectedValue(new Error('server error'));
    const openai = vi.spyOn(OpenAIProvider.prototype, 'generateResponse').mockRejectedValue(new Error('server error'));
    await expect(llm.generateResponse({ ...request, ...extra })).rejects.toThrow('server error');
    expect(groq).toHaveBeenCalledTimes(1);
    expect(openai.mock.calls.map(([sent]) => sent.model)).toEqual(extra.builtInTools ? [] : ['gpt-4o-mini']);
  });

  it('keeps a model against the long-context rule with metadata.useCase', () => {
    const llm = new LLMProviders({ anthropic, openai: { apiKey: 'fake' }, stateScope: 'client' });
    const input: LLMRequest = { ...request, systemPrompt: 'x'.repeat(20_000) };
    expect(llm.getRoutingInfo(input)).toMatchObject({ useCase: 'LONG_CONTEXT', model: 'claude-sonnet-4-6' });
    expect(llm.getRoutingInfo({ ...input, metadata: { useCase: 'BALANCED' } }).model).toBe('gpt-4o-mini');
  });

  it('sends a pin outside the catalog despite an explicit requirement', () => {
    const llm = new LLMProviders({ openai: { apiKey: 'fake' }, stateScope: 'client' });
    expect(llm.getRoutingInfo({ ...request, model: 'gpt-custom-ft', routingRequirements: { toolCalling: true } }))
      .toMatchObject({ provider: 'openai', model: 'gpt-custom-ft' });
    // Also on a provider without vision: its adapter decides, not a substitute model.
    const groq = new LLMProviders({ groq: { apiKey: 'fake' }, anthropic, stateScope: 'client' });
    expect(groq.getRoutingInfo({ ...request, model: 'llama-9-versatile', routingRequirements: { vision: true } }))
      .toMatchObject({ provider: 'groq', model: 'llama-9-versatile' });
  });

  it('ranks only tool-capable Workers AI models for JSON output', () => {
    const ranked = rankModels('RESEARCH', ['cloudflare'], { request: { response_format: { type: 'json_object' } } });
    expect(ranked.length).toBeGreaterThan(0);
    expect(ranked.every(entry => entry.capabilities.supportsTools)).toBe(true);
  });

  it('fails a pin that lacks an explicit requirement, with or without fallback', () => {
    const llm = new LLMProviders({ anthropic, groq: { apiKey: 'fake' }, stateScope: 'client' });
    for (const allowFallback of [true, false]) {
      expect(() => llm.getRoutingInfo({
        ...request, model: 'llama-3.1-8b-instant', routingRequirements: { vision: true }, allowFallback,
      })).toThrow(/Pinned model 'llama-3.1-8b-instant' does not meet the 'vision'/);
    }
  });

  it('keeps direct providers and catalog helpers naming a model for unsupported built-in tools', async () => {
    const input: LLMRequest = { messages: request.messages, builtInTools: [{ type: 'visit_website' }] };
    expect(getProviderDefaultModel('anthropic', input)).toBe('claude-haiku-4-5-20251001');
    expect(getRecommendedModel('BALANCED', ['anthropic'], { request: input })).toBe('claude-haiku-4-5-20251001');
    expect(client.getRecommendedModel(input)).toBe('claude-haiku-4-5-20251001');
    const fetchMock = vi.fn();
    vi.stubGlobal('fetch', fetchMock);
    await expect(new GroqProvider({ apiKey: 'fake', maxRetries: 0 }).generateResponse(input))
      .rejects.toThrow(/Built-in tools require groq\/compound/);
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it('reports an open breaker, not a missing capability', async () => {
    const resilienceContext = new ResilienceContext();
    const llm = new LLMProviders({ anthropic, enableCircuitBreaker: true, resilienceContext });
    resilienceContext.circuitBreakers.getBreaker('anthropic').forceOpen();
    await expect(llm.generateResponse({ ...request, routingRequirements: { toolCalling: true } }))
      .rejects.toThrow(/CIRCUIT_BREAKER_OPEN/);
  });

  it('cleans and caps the hint source label', () => {
    const source = `a\nb${'x'.repeat(1_000)}`;
    const label = getRoutingInfo({ ...request, routing: { workload: 'summary', source } }).routingHintSource!;
    expect(label).toHaveLength(128);
    expect(label.startsWith('a bxx')).toBe(true);
  });

  it('shares a cache entry between hints that differ only in source or confidence', async () => {
    const cache = { get: vi.fn(async (_key: string) => null), put: vi.fn(async () => {}) };
    const llm = new LLMProviders({ anthropic, responseCache: cache, stateScope: 'client' });
    vi.spyOn(AnthropicProvider.prototype, 'generateResponse').mockResolvedValue({
      provider: 'anthropic', model: 'test', message: 'ok', responseTime: 1,
      usage: { inputTokens: 1, outputTokens: 1, totalTokens: 2, cost: 0 },
    });
    await llm.generateResponse({ ...request, routing: { workload: 'summary', source: 'a', confidence: 0.8 } });
    await llm.generateResponse({ ...request, routing: { workload: 'summary', source: 'b', confidence: 0.9 } });
    expect(new Set(cache.get.mock.calls.map(([key]) => key)).size).toBe(1);
  });

  it('accepts hand-built routing info without a use case source', () => {
    const { useCaseSource, ...legacy } = getRoutingInfo(request);
    const info: RoutingInfo = legacy;
    expect(info.useCaseSource).toBeUndefined();
  });

  it('copies hints across both canonical boundaries', () => {
    const canonical = normalizeLegacyRequest({ ...request, routing: hint });
    expect(canonical.routing).toEqual(hint);
    expect(canonical.routing).not.toBe(hint);
    const normalized = normalizeCanonicalRequest(canonical);
    expect(normalized.routing).not.toBe(canonical.routing);
    const legacy = canonicalToLLMRequest(normalized);
    expect(legacy.routing).toEqual(hint);
    expect(legacy.routing).not.toBe(normalized.routing);
  });

  it('checks the confidence floor and includes the policy and hint in response cache keys', async () => {
    const cache = { get: vi.fn(async (_key: string) => null), put: vi.fn(async () => {}) };
    const llm = new LLMProviders({ anthropic, routingHintMinConfidence: 0.8, responseCache: cache, stateScope: 'client' });
    const annotated = { ...request, routing: hint };
    vi.spyOn(AnthropicProvider.prototype, 'generateResponse').mockResolvedValue({
      provider: 'anthropic', model: 'test', message: 'ok', responseTime: 1,
      usage: { inputTokens: 1, outputTokens: 1, totalTokens: 2, cost: 0 },
    });
    expect(llm.getRoutingInfo(annotated).useCaseSource).toBe('hint');
    await llm.generateResponse(annotated);
    await llm.generateResponse({ ...request, routing: { ...hint, workload: 'summary' } });
    llm.updateConfig({ routingHintMinConfidence: 0.9 });
    expect(llm.getRoutingInfo(annotated)).toMatchObject({
      useCase: 'BALANCED', useCaseSource: 'inferred', routingHintRejected: 'low_confidence',
    });
    await llm.generateResponse(annotated);
    expect(new Set(cache.get.mock.calls.map(([key]) => key)).size).toBe(3);
    expect(() => llm.updateConfig({ routingHintMinConfidence: NaN })).toThrow(/routingHintMinConfidence/);
    expect(() => new LLMProviders({ anthropic, routingHintMinConfidence: 2 })).toThrow(/routingHintMinConfidence/);
    for (const confidence of [undefined, NaN, Infinity, -0.1, 1.1]) {
      expect(llm.getRoutingInfo({ ...request, routing: { ...hint, confidence } }).useCaseSource).toBe('inferred');
    }
  });

  it('classifies input only, including system content, independently of the fit override', () => {
    expect(inferUseCaseFromRequest({ ...request, maxTokens: 100_000 })).toBe('BALANCED');
    expect(inferUseCaseFromRequest({ ...request, inputTokenCount: 500_000 })).toBe('BALANCED');
    expect(inferUseCaseFromRequest({ systemPrompt: 'x'.repeat(4_999 * 4) })).toBe('BALANCED');
    expect(inferUseCaseFromRequest({ systemPrompt: 'x'.repeat(5_000 * 4), inputTokenCount: 1 })).toBe('LONG_CONTEXT');
    expect(inferUseCaseFromRequest({ ...request, systemPrompt: 'x'.repeat(20_000) })).toBe('LONG_CONTEXT');
  });

  it('preserves vision, tools and structured output over conflicting hints', () => {
    const image = client.getRoutingInfo({ ...request, images: [{ url: 'https://example.org/image' }], routing: hint });
    expect(image).toMatchObject({ useCase: 'VISION', routingHintRejected: 'incompatible', useCaseSource: 'inferred' });
    expect(image.catalogEntry?.capabilities.supportsVision).toBe(true);
    const tools = client.getRoutingInfo({ ...request, routing: { workload: 'RESEARCH' }, tools: [{
      type: 'function', function: { name: 'lookup', description: 'lookup', parameters: { type: 'object', properties: {} } },
    }] });
    expect(tools).toMatchObject({ useCase: 'TOOL_CALLING', routingHintRejected: 'incompatible' });
    expect(tools.catalogEntry?.capabilities.supportsTools).toBe(true);
    expect(client.getRoutingInfo({ ...request, response_format: { type: 'json_object' }, routing: hint }).useCase)
      .toBe('TOOL_CALLING');
  });

  it.each([
    { metadata: { useCase: 'RESEARCH' } },
    { routing: { workload: 'research' } },
    { routing: { workload: 'RESEARCH' } },
  ] as const)('routes unpinned built-in research through Compound with %j', async annotation => {
    const llm = new LLMProviders({
      groq: { apiKey: 'fake', maxRetries: 0 }, anthropic, preferredProvider: 'anthropic', stateScope: 'client',
    });
    const input: LLMRequest = { ...request, ...annotation, builtInTools: [{ type: 'web_search' }] };
    const expected = { model: 'groq/compound', useCase: 'RESEARCH', provider: 'groq', useCaseSource: 'hint' };
    expect(getRoutingInfo(input, ['groq'])).toMatchObject(expected);
    expect(llm.getRoutingInfo(input)).toMatchObject(expected);
    const fetchMock = vi.fn().mockResolvedValue(new Response(JSON.stringify({
      id: 'chatcmpl-1', object: 'chat.completion', created: 1, model: 'groq/compound',
      choices: [{ index: 0, message: { role: 'assistant', content: 'done' }, finish_reason: 'stop' }],
      usage: { prompt_tokens: 10, completion_tokens: 5, total_tokens: 15 },
    }), { headers: { 'content-type': 'application/json' } }));
    vi.stubGlobal('fetch', fetchMock);
    await llm.generateResponse(input);
    expect(JSON.parse(fetchMock.mock.calls[0][1].body)).toMatchObject({
      model: 'groq/compound', compound_custom: { tools: { enabled_tools: ['web_search'] } },
    });
  });

  it('ranks only models with every built-in tool and fails closed with no capable provider', async () => {
    const input: LLMRequest = { ...request, routing: hint, builtInTools: [{ type: 'web_search' }] };
    const llm = new LLMProviders({ groq: { apiKey: 'fake' }, stateScope: 'client' });
    expect(llm.getRoutingInfo(input)).toMatchObject({
      provider: 'groq', model: 'openai/gpt-oss-120b', useCase: 'TOOL_CALLING', routingHintRejected: 'incompatible',
    });
    expect(getGatewayRoutePlan(input, ['anthropic']).executable).toBe(false);
    const fetchMock = vi.fn();
    vi.stubGlobal('fetch', fetchMock);
    expect(() => client.getRoutingInfo(input)).toThrow(NoRouteError);
    await expect(client.generateResponse(input)).rejects.toThrow(NoRouteError);
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it('requires explicit opt-in for Compound-only tools and checks every requested tool', () => {
    const llm = new LLMProviders({ groq: { apiKey: 'fake' }, stateScope: 'client' });
    const input: LLMRequest = {
      ...request, builtInTools: [{ type: 'web_search' }, { type: 'visit_website' }],
    };
    expect(() => llm.getRoutingInfo(input)).toThrow(NoRouteError);
    expect(llm.getRoutingInfo({ ...input, model: 'groq/compound-mini' }).model).toBe('groq/compound-mini');
    expect(llm.getRoutingInfo({ ...input, routing: { workload: 'research' } }).model).toBe('groq/compound');
  });

  it.each(['vision', 'toolCalling', 'structuredOutput'] as const)('retains explicit canonical %s across routing boundaries', requirement => {
    const canonical = {
      ...request, requirements: { [requirement]: true }, routing: { workload: 'summary' as const },
    };
    const plan = getGatewayRoutePlan(canonical, ['anthropic', 'groq']);
    const expected = {
      useCase: requirement === 'vision' ? 'VISION' : 'TOOL_CALLING',
      useCaseSource: 'inferred', routingHintRejected: 'incompatible',
    };
    expect(plan.routing).toMatchObject(expected);
    expect(plan.executable).toBe(true);
    expect(plan.capabilities[requirement === 'vision' ? 'supportsVision' : 'supportsTools']).toBe(true);
    const legacy = canonicalToLLMRequest(canonical);
    expect(normalizeLegacyRequest(legacy).requirements).toMatchObject(canonical.requirements);
    expect(getRoutingInfo(legacy, ['anthropic', 'groq'])).toMatchObject(expected);
    const llm = new LLMProviders({ groq: { apiKey: 'fake' }, anthropic, stateScope: 'client' });
    expect(llm.getRoutingInfo(legacy)).toMatchObject({ ...expected, model: plan.selectedModel });
    if (requirement === 'vision') {
      expect(plan.routing.requiresVision).toBe(true);
      expect(getGatewayRoutePlan(canonical, ['groq']).executable).toBe(false);
    }
  });

  it.each([
    ['groq', 'llama-3.1-8b-instant'],
    ['cloudflare', '@cf/meta/llama-3.2-11b-vision-instruct'],
  ] as const)('rejects a %s pin without the no-format structured output capability', (provider, model) => {
    const plan = getGatewayRoutePlan({
      ...request, model, requirements: { structuredOutput: true }, routing: { workload: 'summary' },
    }, [provider]);
    expect(plan.executable).toBe(false);
    expect(plan.degradations).toContainEqual(expect.objectContaining({ capability: 'structuredOutput', action: 'failed' }));
    const llm = new LLMProviders({ groq: { apiKey: 'fake' }, cloudflare: { ai: {} as Ai }, stateScope: 'client' });
    expect(() => llm.getRoutingInfo({ ...plan.legacyRequest, allowFallback: false })).toThrow(NoRouteError);
  });

  it.each(['json_object', 'json_schema'] as const)('keeps an emulated Cloudflare vision pin with %s', type => {
    const model = '@cf/meta/llama-3.2-11b-vision-instruct';
    const plan = getGatewayRoutePlan({
      ...request, model, images: [{ data: 'YQ==', mimeType: 'image/png' }],
      routing: { workload: 'summary' }, allowStructuredOutputEmulation: true,
      response_format: type === 'json_object' ? { type } : { type, json_schema: { name: 'status', schema: { type: 'object' } } },
    }, ['cloudflare']);
    expect(plan.executable).toBe(true);
    expect(plan.degradations).toContainEqual(expect.objectContaining({ capability: 'structuredOutput', action: 'emulated' }));
    const llm = new LLMProviders({ cloudflare: { ai: {} as Ai }, stateScope: 'client' });
    for (const allowFallback of [true, false]) {
      expect(llm.getRoutingInfo({ ...plan.legacyRequest, allowFallback })).toMatchObject({
        model, provider: 'cloudflare', useCase: 'VISION', routingHintRejected: 'incompatible',
      });
    }
  });

  it.each(['hidden', 'getter'])('separates %s workloads before cache lookup', async shape => {
    const entries = new Map<string, string>();
    const llm = new LLMProviders({
      anthropic, stateScope: 'client',
      responseCache: {
        get: async key => entries.get(key) ?? null,
        put: async (key, value) => { entries.set(key, value); },
      },
    });
    const send = vi.spyOn(AnthropicProvider.prototype, 'generateResponse').mockImplementation(async input => ({
      provider: 'anthropic', model: input.model!, message: 'ok', responseTime: 1,
      usage: { inputTokens: 1, outputTokens: 1, totalTokens: 2, cost: 0 },
    }));
    for (const workload of ['research', 'summary'] as const) {
      const input = shape === 'hidden'
        ? Object.defineProperty({ ...request }, 'routing', { value: { workload } })
        : { ...request, routing: Object.defineProperty({}, 'workload', { get: () => workload }) };
      await llm.generateResponse(input);
    }
    expect(send.mock.calls.map(([input]) => input.model)).toEqual(['claude-opus-4-6', 'claude-haiku-4-5-20251001']);
    expect(entries.size).toBe(2);
  });

  it.each(['hidden', 'getter'])('enforces %s requirements even after a less constrained cache hit', async shape => {
    const entries = new Map<string, string>();
    const llm = new LLMProviders({
      cloudflare: { ai: { run: vi.fn().mockResolvedValue({ response: 'ok' }) } as unknown as Ai },
      stateScope: 'client',
      responseCache: {
        get: async key => entries.get(key) ?? null,
        put: async (key, value) => { entries.set(key, value); },
      },
    });
    const input = { ...request, model: '@cf/meta/llama-3.2-11b-vision-instruct', allowFallback: false };
    await llm.generateResponse(input);
    expect(entries.size).toBe(1);
    class Requirements { get structuredOutput() { return true; } }
    const requirements = shape === 'hidden'
      ? Object.defineProperty({}, 'structuredOutput', { value: true }) : new Requirements();
    const constrained = Object.defineProperty({ ...input }, 'routingRequirements', { value: requirements });
    expect(() => llm.getRoutingInfo(constrained)).toThrow(NoRouteError);
    await expect(llm.generateResponse(constrained)).rejects.toThrow(NoRouteError);
  });

  it('preserves accessor-backed routing across canonical, alias, tool and classify copies', async () => {
    class Hint {
      get workload() { return 'research' as const; }
      get confidence() { return 0.8; }
      get source() { return 'gate'; }
    }
    const input = Object.defineProperty({ ...request, model: 'claude-opus-4-6-20250618' }, 'routing', { value: new Hint() });
    const expected = { workload: 'research', confidence: 0.8, source: 'gate' };
    expect(client.getRoutingInfo(input)).toMatchObject({ model: 'claude-opus-4-6', useCase: 'RESEARCH' });
    expect(canonicalToLLMRequest(normalizeCanonicalRequest(normalizeLegacyRequest(input))).routing).toEqual(expected);
    const canonical = normalizeCanonicalRequest({
      ...request, routing: new Hint(), requirements: Object.defineProperty({}, 'vision', { value: true }),
    });
    expect(canonicalToLLMRequest(canonical).routingRequirements?.vision).toBe(true);
    expect(canonical.routing).toEqual(expected);
    const send = vi.spyOn(AnthropicProvider.prototype, 'generateResponse').mockResolvedValue({
      provider: 'anthropic', model: 'claude-opus-4-6', message: '{}', responseTime: 1,
      usage: { inputTokens: 1, outputTokens: 1, totalTokens: 2, cost: 0 },
    });
    await client.classify(input);
    await client.generateResponseWithTools(input, vi.fn());
    expect(send.mock.calls.map(([sent]) => sent.routing)).toEqual([expected, expected]);
  });

  it.each([false, true])('preflight excludes unsupported Cloudflare schema pins with stream=%s', async stream => {
    const run = vi.fn();
    const llm = new LLMProviders({ cloudflare: { ai: { run } as unknown as Ai }, stateScope: 'client' });
    const plan = getGatewayRoutePlan({
      ...request, model: '@cf/meta/llama-3.2-11b-vision-instruct', stream,
      media: [{ type: 'image', data: 'YQ==', mimeType: 'image/png' }],
      requirements: { structuredOutput: true, vision: true },
      output: { kind: 'json_schema', schema: { type: 'object' } },
      providerOptions: { cloudflare: { allowStructuredOutputEmulation: stream } },
    }, ['cloudflare']);
    const input = { ...plan.legacyRequest, allowFallback: false };
    expect(plan.executable).toBe(false);
    expect(() => llm.getRoutingInfo(input)).toThrow(NoRouteError);
    await expect(stream ? llm.generateResponseStream(input) : llm.generateResponse(input))
      .rejects.toThrow(StructuredOutputUnsupportedError);
    expect(run).not.toHaveBeenCalled();
  });

  it('keeps a built-in tool pin on the capable provider', () => {
    const llm = new LLMProviders({ groq: { apiKey: 'fake' }, cerebras: { apiKey: 'fake' } });
    const info = llm.getRoutingInfo({
      ...request, model: 'openai/gpt-oss-120b', builtInTools: [{ type: 'web_search' }], routing: hint,
    });
    expect(info).toMatchObject({ provider: 'groq', useCase: 'TOOL_CALLING', routingHintRejected: 'incompatible' });
  });

  it('still skips a preferred model too small for the input before dispatch', () => {
    const llm = new LLMProviders({
      groq: { apiKey: 'fake' }, anthropic, contextWindowRouting: true, preferredProvider: 'groq', stateScope: 'client',
    });
    const annotated = { ...request, routing: hint, inputTokenCount: 150_000 };
    expect(llm.getRoutingInfo(annotated)).toMatchObject({ provider: 'anthropic', useCase: 'HIGH_PERFORMANCE' });
    expect(() => llm.getRoutingInfo({ ...annotated, allowFallback: false })).toThrow(NoRouteError);
  });

  it('respects pins, fallback prohibition, strict reasoning and context checks', () => {
    const llm = new LLMProviders({ anthropic, contextWindowPinCheck: true, stateScope: 'client' });
    const pinned = { ...request, model: 'claude-haiku-4-5-20251001', routing: hint, allowFallback: false };
    expect(llm.getRoutingInfo(pinned)).toMatchObject({ model: pinned.model, useCase: 'HIGH_PERFORMANCE' });
    expect(() => llm.getRoutingInfo({ ...pinned, model: 'gpt-4o-mini' })).toThrow(/allowFallback/);
    expect(() => llm.getRoutingInfo({ ...pinned, inputTokenCount: 2_000_000 })).toThrow(/context/i);
    expect(() => llm.getRoutingInfo({ ...request, routing: hint, reasoning: { strict: true, effort: 'high' } }))
      .toThrow(/strict/);
  });
});
