/**
 * LLM Provider Factory Tests
 * Tests for the provider factory with mocked providers
 */

import { describe, it, expect, beforeEach, vi } from 'vitest';
import { LLMProviderFactory, createCostOptimizedFactory } from '../factory';
import { AuthenticationError, ServerError, StructuredOutputUnsupportedError } from '../errors';
import type { LLMRequest, LLMResponse } from '../types';
import { OpenAIProvider } from '../providers/openai';
import { CreditLedger } from '../utils/credit-ledger';
import { defaultCostTracker } from '../utils/cost-tracker';
import { defaultCircuitBreakerManager } from '../utils/circuit-breaker';
import { defaultExhaustionRegistry } from '../utils/exhaustion';
import { defaultLatencyHistogram } from '../utils/latency-histogram';
import { attachStreamUsage } from '../utils/stream-usage';

// Mock providers
const mockOpenAIProvider = {
  name: 'openai',
  models: ['gpt-4', 'gpt-3.5-turbo'],
  supportsStreaming: true,
  supportsTools: true,
  supportsBatching: true,
  supportsVision: true,
  generateResponse: vi.fn().mockResolvedValue({
    message: 'OpenAI response',
    usage: { inputTokens: 10, outputTokens: 20, totalTokens: 30, cost: 0.001 },
    model: 'gpt-3.5-turbo',
    provider: 'openai',
    responseTime: 1000
  } as LLMResponse),
  streamResponse: vi.fn(),
  getProviderBalance: vi.fn(),
  validateConfig: vi.fn().mockReturnValue(true),
  getModels: vi.fn().mockReturnValue(['gpt-4', 'gpt-3.5-turbo']),
  estimateCost: vi.fn().mockReturnValue(0.001),
  healthCheck: vi.fn().mockResolvedValue(true),
  getMetrics: vi.fn().mockReturnValue({
    requestCount: 1,
    successCount: 1,
    errorCount: 0,
    averageLatency: 1000,
    totalCost: 0.001,
    rateLimitHits: 0,
    lastUsed: Date.now()
  }),
  resetMetrics: vi.fn()
};

const mockAnthropicProvider = {
  name: 'anthropic',
  models: ['claude-haiku-4-5-20251001', 'claude-3-sonnet-20240229'],
  supportsStreaming: true,
  supportsTools: true,
  supportsBatching: false,
  supportsVision: true,
  generateResponse: vi.fn().mockResolvedValue({
    message: 'Anthropic response',
    usage: { inputTokens: 10, outputTokens: 20, totalTokens: 30, cost: 0.002 },
    model: 'claude-haiku-4-5-20251001',
    provider: 'anthropic',
    responseTime: 1200
  } as LLMResponse),
  streamResponse: vi.fn(),
  getProviderBalance: vi.fn(),
  validateConfig: vi.fn().mockReturnValue(true),
  getModels: vi.fn().mockReturnValue(['claude-haiku-4-5-20251001', 'claude-3-sonnet-20240229']),
  estimateCost: vi.fn().mockReturnValue(0.002),
  healthCheck: vi.fn().mockResolvedValue(true),
  getMetrics: vi.fn().mockReturnValue({
    requestCount: 1,
    successCount: 1,
    errorCount: 0,
    averageLatency: 1200,
    totalCost: 0.002,
    rateLimitHits: 0,
    lastUsed: Date.now()
  }),
  resetMetrics: vi.fn()
};

const mockCloudflareProvider = {
  name: 'cloudflare',
  models: ['@cf/meta/llama-3.1-8b-instruct'],
  supportsStreaming: true,
  supportsTools: false,
  supportsBatching: true,
  supportsVision: false,
  generateResponse: vi.fn().mockResolvedValue({
    message: 'Cloudflare response',
    usage: { inputTokens: 10, outputTokens: 20, totalTokens: 30, cost: 0.0001 },
    model: '@cf/meta/llama-3.1-8b-instruct',
    provider: 'cloudflare',
    responseTime: 800
  } as LLMResponse),
  streamResponse: vi.fn(),
  getProviderBalance: vi.fn(),
  validateConfig: vi.fn().mockReturnValue(true),
  getModels: vi.fn().mockReturnValue(['@cf/meta/llama-3.1-8b-instruct']),
  estimateCost: vi.fn().mockReturnValue(0.0001),
  healthCheck: vi.fn().mockResolvedValue(true),
  getMetrics: vi.fn().mockReturnValue({
    requestCount: 1,
    successCount: 1,
    errorCount: 0,
    averageLatency: 800,
    totalCost: 0.0001,
    rateLimitHits: 0,
    lastUsed: Date.now()
  }),
  resetMetrics: vi.fn()
};

// Mock the provider classes
vi.mock('../providers/openai', () => ({
  OpenAIProvider: vi.fn().mockImplementation(function () { return mockOpenAIProvider; })
}));

vi.mock('../providers/anthropic', () => ({
  AnthropicProvider: vi.fn().mockImplementation(function () { return mockAnthropicProvider; })
}));

vi.mock('../providers/cloudflare', () => ({
  CloudflareProvider: vi.fn().mockImplementation(function () { return mockCloudflareProvider; })
}));

describe('LLMProviderFactory', () => {
  let factory: LLMProviderFactory;
  
  const testRequest: LLMRequest = {
    messages: [{ role: 'user', content: 'Hello, world!' }],
    maxTokens: 100,
    temperature: 0.7
  };

  beforeEach(() => {
    vi.clearAllMocks();
    defaultCostTracker.reset();
    defaultCircuitBreakerManager.resetAll();
    defaultExhaustionRegistry.reset();
    defaultLatencyHistogram.reset();

    mockOpenAIProvider.generateResponse.mockReset().mockResolvedValue({
      message: 'OpenAI response',
      usage: { inputTokens: 10, outputTokens: 20, totalTokens: 30, cost: 0.001 },
      model: 'gpt-3.5-turbo',
      provider: 'openai',
      responseTime: 1000
    } as LLMResponse);
    mockOpenAIProvider.streamResponse.mockReset().mockResolvedValue(new ReadableStream<string>({
      start(controller) {
        controller.enqueue('OpenAI stream');
        controller.close();
      }
    }));
    mockOpenAIProvider.getProviderBalance.mockReset().mockResolvedValue({
      provider: 'openai',
      status: 'available',
      source: 'provider_api'
    });
    mockAnthropicProvider.generateResponse.mockReset().mockResolvedValue({
      message: 'Anthropic response',
      usage: { inputTokens: 10, outputTokens: 20, totalTokens: 30, cost: 0.002 },
      model: 'claude-haiku-4-5-20251001',
      provider: 'anthropic',
      responseTime: 1200
    } as LLMResponse);
    mockAnthropicProvider.streamResponse.mockReset().mockResolvedValue(new ReadableStream<string>({
      start(controller) {
        controller.enqueue('Anthropic stream');
        controller.close();
      }
    }));
    mockAnthropicProvider.getProviderBalance.mockReset().mockResolvedValue({
      provider: 'anthropic',
      status: 'available',
      source: 'provider_api'
    });
    mockCloudflareProvider.generateResponse.mockReset().mockResolvedValue({
      message: 'Cloudflare response',
      usage: { inputTokens: 10, outputTokens: 20, totalTokens: 30, cost: 0.0001 },
      model: '@cf/meta/llama-3.1-8b-instruct',
      provider: 'cloudflare',
      responseTime: 800
    } as LLMResponse);
    mockCloudflareProvider.streamResponse.mockReset().mockResolvedValue(new ReadableStream<string>({
      start(controller) {
        controller.enqueue('Cloudflare stream');
        controller.close();
      }
    }));
    mockCloudflareProvider.getProviderBalance.mockReset().mockResolvedValue({
      provider: 'cloudflare',
      status: 'unavailable',
      source: 'not_supported'
    });
    mockCloudflareProvider.supportsVision = false;

    factory = new LLMProviderFactory({
      openai: { apiKey: 'test-openai-key' },
      anthropic: { apiKey: 'test-anthropic-key' },
      cloudflare: { ai: {} as Ai },
      defaultProvider: 'auto',
      costOptimization: true,
      enableCircuitBreaker: true,
    });
  });

  describe('Provider Initialization', () => {
    it('should initialize all configured providers', () => {
      const availableProviders = factory.getAvailableProviders();
      expect(availableProviders).toContain('openai');
      expect(availableProviders).toContain('anthropic');
      expect(availableProviders).toContain('cloudflare');
    });

    it('should handle missing provider configurations gracefully', () => {
      const factoryWithMissing = new LLMProviderFactory({
        openai: { apiKey: 'test-key' }
        // Missing anthropic and cloudflare configs
      });
      
      const availableProviders = factoryWithMissing.getAvailableProviders();
      expect(availableProviders).toContain('openai');
      expect(availableProviders).not.toContain('anthropic');
      expect(availableProviders).not.toContain('cloudflare');
    });
  });

  it('falls back when Cloudflare rejects unsupported structured output', async () => {
    mockCloudflareProvider.generateResponse.mockRejectedValueOnce(
      new StructuredOutputUnsupportedError('cloudflare', 'JSON Schema is unsupported')
    );

    const response = await factory.generateResponse({
      messages: [{ role: 'user', content: 'Return JSON.' }],
      response_format: {
        type: 'json_schema',
        json_schema: { name: 'status', schema: { type: 'object' } }
      }
    });

    expect(response.provider).not.toBe('cloudflare');
    expect(mockAnthropicProvider.generateResponse).toHaveBeenCalled();
  });

  describe('Response Generation', () => {
    it('should generate response using available provider', async () => {
      const response = await factory.generateResponse(testRequest);
      
      expect(response).toBeDefined();
      expect(response.message).toBeTruthy();
      expect(response.provider).toBeOneOf(['openai', 'anthropic', 'cloudflare']);
      expect(response.usage).toBeDefined();
      expect(response.responseTime).toBeGreaterThan(0);
    });

    it('should use specific provider when model is specified', async () => {
      const requestWithModel: LLMRequest = {
        ...testRequest,
        model: 'gpt-3.5-turbo'
      };

      const response = await factory.generateResponse(requestWithModel);
      expect(mockOpenAIProvider.generateResponse).toHaveBeenCalled();
    });

    it('should fallback to other providers on failure', async () => {
      // Make OpenAI provider fail
      mockOpenAIProvider.generateResponse.mockRejectedValueOnce(
        new Error('OpenAI temporarily unavailable')
      );

      const response = await factory.generateResponse(testRequest);
      
      // Should fallback to another provider
      expect(response).toBeDefined();
      expect(response.provider).not.toBe('openai');
    });

    it('should skip fully open providers and continue down the chain', async () => {
      defaultCircuitBreakerManager.getBreaker('cloudflare').forceOpen();

      const response = await factory.generateResponse(testRequest);

      expect(mockCloudflareProvider.generateResponse).not.toHaveBeenCalled();
      expect(response.provider).not.toBe('cloudflare');
    });
  });

  describe('Cost Optimization', () => {
    it('should prefer cheaper providers when cost optimization is enabled', async () => {
      const response = await factory.generateResponse(testRequest);
      
      // Cloudflare should be preferred for cost optimization
      expect(response.provider).toBe('cloudflare');
    });

    it('should provide cost analytics', async () => {
      await factory.generateResponse(testRequest);

      const analytics = factory.getCostAnalytics();
      
      expect(analytics).toBeDefined();
      expect(analytics.breakdown).toBeDefined();
      expect(analytics.total).toBeCloseTo(0.0001);
      expect(analytics.breakdown.cloudflare).toMatchObject({
        cost: 0.0001,
        totalCost: 0.0001,
        requests: 1,
        requestCount: 1,
        inputTokens: 10,
        outputTokens: 20,
        tokens: { input: 10, output: 20 }
      });
      expect(analytics.breakdown.cloudflare.lastRecordedAt).toBeGreaterThan(0);
    });
  });

  describe('Health Monitoring', () => {
    it('should check provider health status', async () => {
      const health = await factory.getProviderHealth();
      
      expect(health).toBeDefined();
      expect(health.openai).toBeDefined();
      expect(health.anthropic).toBeDefined();
      expect(health.cloudflare).toBeDefined();
      
      expect(health.openai.healthy).toBe(true);
      expect(health.openai.models).toEqual(['gpt-4', 'gpt-3.5-turbo']);
      expect(health.openai.capabilities).toBeDefined();
    });

    it('should handle provider health check failures', async () => {
      mockOpenAIProvider.healthCheck.mockResolvedValueOnce(false);
      
      const health = await factory.getProviderHealth();
      expect(health.openai.healthy).toBe(false);
    });
  });

  describe('Provider Chain Building', () => {
    it('should build appropriate provider chain for model-specific requests', async () => {
      // Test Claude model request
      const claudeRequest: LLMRequest = {
        ...testRequest,
        model: 'claude-haiku-4-5-20251001'
      };

      await factory.generateResponse(claudeRequest);
      expect(mockAnthropicProvider.generateResponse).toHaveBeenCalled();
    });

    it('should build cost-optimized chain for auto mode', async () => {
      const autoRequest: LLMRequest = {
        ...testRequest
        // No specific model, should use auto selection
      };

      await factory.generateResponse(autoRequest);
      
      // Should prefer Cloudflare for cost optimization
      expect(mockCloudflareProvider.generateResponse).toHaveBeenCalled();
    });

    it('should demote degraded providers with critical burn rate when recommending a model', async () => {
      const ledger = new CreditLedger({
        budgets: [
          { provider: 'cloudflare', monthlyBudget: 1 },
          { provider: 'openai', monthlyBudget: 10 }
        ]
      });
      ledger.record('cloudflare', '@cf/google/gemma-4-26b-a4b-it', 0.95, 10_000, 4_000);

      const dynamicFactory = new LLMProviderFactory({
        openai: { apiKey: 'test-openai-key' },
        anthropic: { apiKey: 'test-anthropic-key' },
        cloudflare: { ai: {} as Ai },
        defaultProvider: 'auto',
        costOptimization: true,
        enableCircuitBreaker: true,
        ledger
      });

      const breaker = defaultCircuitBreakerManager.getBreaker('cloudflare');
      await expect(breaker.execute(async () => {
        throw new Error('degraded');
      })).rejects.toThrow('degraded');

      expect(dynamicFactory.getRecommendedModel(testRequest)).toBe('gpt-4o-mini');
    });

    it('should honor fallbackProvider as the next route when a rule matches', async () => {
      const ruleFactory = new LLMProviderFactory({
        openai: { apiKey: 'test-openai-key' },
        anthropic: { apiKey: 'test-anthropic-key' },
        cloudflare: { ai: {} as Ai },
        defaultProvider: 'openai',
        costOptimization: false,
        fallbackRules: [{ condition: 'error', fallbackProvider: 'anthropic' }]
      });

      mockOpenAIProvider.generateResponse.mockRejectedValueOnce(new Error('OpenAI down'));

      const response = await ruleFactory.generateResponse(testRequest);

      expect(response.provider).toBe('anthropic');
      expect(mockAnthropicProvider.generateResponse).toHaveBeenCalled();
      expect(mockCloudflareProvider.generateResponse).not.toHaveBeenCalled();
    });

    it('should apply fallbackModel when routing through a fallback rule', async () => {
      const ruleFactory = new LLMProviderFactory({
        openai: { apiKey: 'test-openai-key' },
        anthropic: { apiKey: 'test-anthropic-key' },
        defaultProvider: 'openai',
        costOptimization: false,
        fallbackRules: [{
          condition: 'error',
          fallbackProvider: 'anthropic',
          fallbackModel: 'claude-haiku-4-5-20251001'
        }]
      });

      mockOpenAIProvider.generateResponse.mockRejectedValueOnce(new Error('OpenAI down'));

      await ruleFactory.generateResponse({
        ...testRequest,
        model: 'gpt-4'
      });

      expect(mockAnthropicProvider.generateResponse).toHaveBeenCalledWith(
        expect.objectContaining({ model: 'claude-haiku-4-5-20251001' })
      );
    });
  });

  describe('Streaming, tools, classification, and vision', () => {
    async function readStream(stream: ReadableStream<string>): Promise<string> {
      const reader = stream.getReader();
      let output = '';
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        output += value;
      }
      return output;
    }

    it('should stream through the factory and fallback before the first chunk', async () => {
      const streamFactory = new LLMProviderFactory({
        openai: { apiKey: 'test-openai-key' },
        anthropic: { apiKey: 'test-anthropic-key' },
        defaultProvider: 'openai',
        costOptimization: false,
        fallbackRules: [{ condition: 'error', fallbackProvider: 'anthropic' }]
      });

      mockOpenAIProvider.streamResponse.mockRejectedValueOnce(new Error('stream start failed'));

      const stream = await streamFactory.generateResponseStream(testRequest);

      expect(await readStream(stream)).toBe('Anthropic stream');
      expect(mockOpenAIProvider.streamResponse).toHaveBeenCalled();
      expect(mockAnthropicProvider.streamResponse).toHaveBeenCalled();
    });

    it('records actual stream usage after the stream drains', async () => {
      const quotaHook = {
        check: vi.fn().mockResolvedValue({ allowed: true, remainingBudget: 1 }),
        record: vi.fn().mockResolvedValue(undefined)
      };
      const streamFactory = new LLMProviderFactory({
        openai: { apiKey: 'test-openai-key' },
        defaultProvider: 'openai',
        costOptimization: true,
        quotaHook
      });
      const usage: LLMResponse['usage'] = {
        inputTokens: 12,
        outputTokens: 34,
        totalTokens: 46,
        cost: 0.123
      };
      const providerStream = attachStreamUsage(new ReadableStream<string>({
        start(controller) {
          controller.enqueue('OpenAI stream');
          controller.close();
        }
      }), Promise.resolve(usage));

      mockOpenAIProvider.streamResponse.mockResolvedValueOnce(providerStream);

      const stream = await streamFactory.generateResponseStream({
        ...testRequest,
        tenantId: 'tenant-stream'
      });

      expect(await readStream(stream)).toBe('OpenAI stream');
      expect(quotaHook.record).toHaveBeenCalledWith(expect.objectContaining({
        tenantId: 'tenant-stream',
        provider: 'openai',
        actualCost: 0.123,
        inputTokens: 12,
        outputTokens: 34
      }));
      expect(streamFactory.getCostAnalytics().breakdown?.openai).toMatchObject({
        cost: 0.123,
        tokens: { input: 12, output: 34 }
      });
    });

    it('should call quota hooks before and after successful dispatch', async () => {
      const quotaHook = {
        check: vi.fn().mockResolvedValue({ allowed: true, remainingBudget: 1 }),
        record: vi.fn().mockResolvedValue(undefined)
      };
      const quotaFactory = new LLMProviderFactory({
        openai: { apiKey: 'test-openai-key' },
        defaultProvider: 'openai',
        costOptimization: false,
        quotaHook
      });

      await quotaFactory.generateResponse({ ...testRequest, tenantId: 'tenant-1' });

      expect(quotaHook.check).toHaveBeenCalledWith(expect.objectContaining({
        tenantId: 'tenant-1',
        provider: 'openai',
        model: 'gpt-4o-mini'
      }));
      expect(quotaHook.record).toHaveBeenCalledWith(expect.objectContaining({
        tenantId: 'tenant-1',
        provider: 'openai',
        actualCost: 0.001,
        inputTokens: 10,
        outputTokens: 20
      }));
    });

    it('should deny dispatch when quota hook rejects the request', async () => {
      const quotaFactory = new LLMProviderFactory({
        openai: { apiKey: 'test-openai-key' },
        defaultProvider: 'openai',
        costOptimization: false,
        quotaHook: {
          check: vi.fn().mockResolvedValue({ allowed: false, reason: 'budget exhausted' }),
          record: vi.fn()
        }
      });

      await expect(quotaFactory.generateResponse(testRequest)).rejects.toThrow('budget exhausted');
      expect(mockOpenAIProvider.generateResponse).not.toHaveBeenCalled();
    });

    it('should execute tool loops until the final response has no tool calls', async () => {
      const toolResponse: LLMResponse = {
        message: '',
        usage: { inputTokens: 5, outputTokens: 5, totalTokens: 10, cost: 0.001 },
        model: 'gpt-3.5-turbo',
        provider: 'openai',
        responseTime: 10,
        finishReason: 'tool_calls',
        toolCalls: [{
          id: 'call-1',
          type: 'function',
          function: { name: 'lookup', arguments: '{"id":42}' }
        }]
      };
      const finalResponse: LLMResponse = {
        message: 'done',
        usage: { inputTokens: 5, outputTokens: 5, totalTokens: 10, cost: 0.001 },
        model: 'gpt-3.5-turbo',
        provider: 'openai',
        responseTime: 10
      };
      mockOpenAIProvider.generateResponse
        .mockResolvedValueOnce(toolResponse)
        .mockResolvedValueOnce(finalResponse);

      const loopFactory = new LLMProviderFactory({
        openai: { apiKey: 'test-openai-key' },
        defaultProvider: 'openai',
        costOptimization: false
      });
      const executor = { execute: vi.fn().mockResolvedValue({ value: 42 }) };

      const response = await loopFactory.generateResponseWithTools(testRequest, executor);

      expect(response.message).toBe('done');
      expect(executor.execute).toHaveBeenCalledWith('lookup', { id: 42 });
      expect(mockOpenAIProvider.generateResponse).toHaveBeenLastCalledWith(
        expect.objectContaining({
          messages: expect.arrayContaining([
            expect.objectContaining({
              toolResults: [{ id: 'call-1', output: '{"value":42}' }]
            })
          ])
        })
      );
    });

    // ── generateResponseWithTools edge cases (#28) ───────────────────────

    function makeLoopFactory() {
      return new LLMProviderFactory({
        openai: { apiKey: 'test-openai-key' },
        defaultProvider: 'openai',
        costOptimization: false
      });
    }

    const toolCallResponse = (id = 'call-1'): LLMResponse => ({
      message: '',
      usage: { inputTokens: 5, outputTokens: 5, totalTokens: 10, cost: 0.5 },
      model: 'gpt-4',
      provider: 'openai',
      responseTime: 10,
      finishReason: 'tool_calls',
      toolCalls: [{ id, type: 'function', function: { name: 'noop', arguments: '{}' } }]
    });

    const finalResponse: LLMResponse = {
      message: 'done',
      usage: { inputTokens: 5, outputTokens: 5, totalTokens: 10, cost: 0.001 },
      model: 'gpt-4',
      provider: 'openai',
      responseTime: 10
    };

    it('throws ToolLoopLimitError when maxIterations is exceeded', async () => {
      const { ToolLoopLimitError } = await import('../errors');
      // Keep returning tool calls — never resolves naturally
      mockOpenAIProvider.generateResponse.mockResolvedValue(toolCallResponse());

      await expect(
        makeLoopFactory().generateResponseWithTools(
          testRequest,
          { execute: vi.fn().mockResolvedValue('ok') },
          { maxIterations: 2 }
        )
      ).rejects.toThrow(ToolLoopLimitError);
    });

    it('throws ToolLoopLimitError when cumulative cost exceeds maxCostUSD', async () => {
      const { ToolLoopLimitError } = await import('../errors');
      // Each tool-call response costs $0.50; cap at $0.60 → second iteration should abort
      mockOpenAIProvider.generateResponse
        .mockResolvedValueOnce(toolCallResponse('call-1'))
        .mockResolvedValueOnce(toolCallResponse('call-2'))
        .mockResolvedValue(finalResponse);

      await expect(
        makeLoopFactory().generateResponseWithTools(
          testRequest,
          { execute: vi.fn().mockResolvedValue('ok') },
          { maxCostUSD: 0.60 }
        )
      ).rejects.toThrow(ToolLoopLimitError);
    });

    it('aborts immediately when abortSignal is already aborted', async () => {
      const { ToolLoopAbortedError } = await import('../errors');
      const controller = new AbortController();
      controller.abort();

      await expect(
        makeLoopFactory().generateResponseWithTools(
          testRequest,
          { execute: vi.fn() },
          { abortSignal: controller.signal }
        )
      ).rejects.toThrow(ToolLoopAbortedError);

      expect(mockOpenAIProvider.generateResponse).not.toHaveBeenCalled();
    });

    it('records tool execution failure as a tool-result error without crashing the loop', async () => {
      mockOpenAIProvider.generateResponse
        .mockResolvedValueOnce(toolCallResponse())
        .mockResolvedValueOnce(finalResponse);

      const failingExecutor = { execute: vi.fn().mockRejectedValue(new Error('external service down')) };

      const response = await makeLoopFactory().generateResponseWithTools(testRequest, failingExecutor);

      expect(response.message).toBe('done');
      // The second generateResponse call should have received the tool error as a result
      const secondCallMessages = (mockOpenAIProvider.generateResponse.mock.calls[1][0] as LLMRequest).messages;
      const toolResultMsg = secondCallMessages.find(m => m.toolResults && m.toolResults.length > 0);
      expect(toolResultMsg?.toolResults?.[0]).toMatchObject({
        id: 'call-1',
        error: 'external service down'
      });
    });

    it('feeds hallucinated tool names back as errors without executing them', async () => {
      mockOpenAIProvider.generateResponse
        .mockResolvedValueOnce({
          ...toolCallResponse(),
          toolCalls: [{
            id: 'call-hallucinated',
            type: 'function',
            function: { name: 'apply_patch', arguments: '{}' }
          }]
        })
        .mockResolvedValueOnce(finalResponse);
      const executor = { execute: vi.fn() };

      await makeLoopFactory().generateResponseWithTools({
        ...testRequest,
        tools: [{
          type: 'function',
          function: {
            name: 'noop',
            description: 'A permitted no-op',
            parameters: { type: 'object', properties: {} }
          }
        }]
      }, executor);

      expect(executor.execute).not.toHaveBeenCalled();
      const secondCall = mockOpenAIProvider.generateResponse.mock.calls[1][0] as LLMRequest;
      expect(secondCall.messages.at(-1)?.toolResults?.[0]).toMatchObject({
        id: 'call-hallucinated',
        error: expect.stringContaining("unavailable tool 'apply_patch'")
      });
    });

    describe('checks tool calls against the tools sent on that turn (#189)', () => {
      const tool = (name: string): NonNullable<LLMRequest['tools']>[number] => ({
        type: 'function', function: { name, description: 'd', parameters: { type: 'object', properties: {} } },
      });
      const calls = (...names: string[]) => ({
        ...toolCallResponse(),
        toolCalls: names.map(name => ({ id: `call-${name}`, type: 'function' as const, function: { name, arguments: '{}' } })),
      });
      const resultsSentOnTurn = (turn: number) =>
        (mockOpenAIProvider.generateResponse.mock.calls[turn][0] as LLMRequest).messages.at(-1)?.toolResults;

      it.each<[string, (request: LLMRequest) => void]>([
        ['replaced', request => { request.tools = [tool('late')]; }],
        ['cleared', request => { request.tools = undefined; }],
        ['emptied in place', request => { request.tools!.length = 0; }],
        ['renamed in place', request => { request.tools![0].function.name = 'late'; }],
      ])('when tools are %s during the call', async (_name, edit) => {
        const request: LLMRequest = { ...testRequest, tools: [tool('offered')] };
        mockOpenAIProvider.generateResponse
          .mockImplementationOnce(async () => { edit(request); return calls('offered', 'late'); })
          .mockResolvedValueOnce(finalResponse);
        const execute = vi.fn().mockResolvedValue('ran');

        await makeLoopFactory().generateResponseWithTools(request, { execute });

        expect(execute.mock.calls.map(([name]) => name)).toEqual(['offered']);
        expect(resultsSentOnTurn(1)).toEqual([
          { id: 'call-offered', output: 'ran' },
          { id: 'call-late', output: '', error: "Model requested unavailable tool 'late'. Available tools: offered" },
        ]);
      });

      it('applies tools changed in onIteration to the next turn', async () => {
        const request: LLMRequest = { ...testRequest, tools: [tool('first')] };
        mockOpenAIProvider.generateResponse
          .mockResolvedValueOnce(calls('first'))
          .mockResolvedValueOnce(calls('first', 'second'))
          .mockResolvedValueOnce(finalResponse);
        const execute = vi.fn().mockResolvedValue('ran');

        await makeLoopFactory().generateResponseWithTools(request, { execute }, {
          onIteration: iteration => { if (iteration === 1) request.tools = [tool('second')]; },
        });

        expect(execute.mock.calls.map(([name]) => name)).toEqual(['first', 'second']);
        expect(resultsSentOnTurn(2)?.[0].error).toContain("unavailable tool 'first'");
      });
    });

    it('invokes onIteration callback with correct state on each iteration', async () => {
      mockOpenAIProvider.generateResponse
        .mockResolvedValueOnce(toolCallResponse())
        .mockResolvedValueOnce(finalResponse);

      const iterations: number[] = [];
      await makeLoopFactory().generateResponseWithTools(
        testRequest,
        { execute: vi.fn().mockResolvedValue('result') },
        { onIteration: (iter) => { iterations.push(iter); } }
      );

      expect(iterations).toEqual([1]);
    });

    it('should classify JSON responses and expose confidence', async () => {
      mockOpenAIProvider.generateResponse.mockResolvedValueOnce({
        message: '{"label":"recipe","confidence":0.92}',
        usage: { inputTokens: 5, outputTokens: 5, totalTokens: 10, cost: 0.001 },
        model: 'gpt-3.5-turbo',
        provider: 'openai',
        responseTime: 10
      } as LLMResponse);

      const classifyFactory = new LLMProviderFactory({
        openai: { apiKey: 'test-openai-key' },
        defaultProvider: 'openai',
        costOptimization: false
      });

      const result = await classifyFactory.classify<{ label: string; confidence: number }>('classify this');

      expect(result.data.label).toBe('recipe');
      expect(result.confidence).toBe(0.92);
    });

    it('should route image analysis to a vision-capable provider', async () => {
      const visionFactory = new LLMProviderFactory({
        anthropic: { apiKey: 'test-anthropic-key' },
        cloudflare: { ai: {} as Ai },
        costOptimization: false
      });

      await visionFactory.analyzeImage({
        image: { data: 'abc123', mimeType: 'image/jpeg' },
        prompt: 'Extract recipe text'
      });

      expect(mockAnthropicProvider.generateResponse).toHaveBeenCalledWith(
        expect.objectContaining({
          images: [{ data: 'abc123', mimeType: 'image/jpeg' }],
          // claude-sonnet-4-6 (quality:6) wins vision routing over haiku (quality:4) after score recalibration
          model: 'claude-sonnet-4-6'
        }),
        expect.objectContaining({ onAttempt: expect.any(Function) })
      );
      expect(mockCloudflareProvider.generateResponse).not.toHaveBeenCalled();
    });

    it('emits sanitized attempt and aggregate observability for image analysis', async () => {
      const onImageAnalysisAttempt = vi.fn();
      const onImageAnalysisComplete = vi.fn();
      mockOpenAIProvider.generateResponse.mockImplementationOnce(async (_request, options) => {
        const response = {
          message: 'Cookbook page',
          usage: { inputTokens: 12, outputTokens: 8, totalTokens: 20, cost: 0.003 },
          model: 'gpt-4o',
          provider: 'openai',
          responseTime: 4
        } as LLMResponse;
        options?.onAttempt?.({
          attempt: 1,
          outcome: 'success',
          durationMs: 4,
          willRetry: false,
          response,
        });
        return response;
      });
      const visionFactory = new LLMProviderFactory({
        openai: { apiKey: 'test-openai-key' },
        defaultProvider: 'openai',
        costOptimization: false,
        hooks: { onImageAnalysisAttempt, onImageAnalysisComplete },
      });

      const response = await visionFactory.analyzeImage({
        image: { data: 'AQIDBA==', mimeType: 'image/jpeg' },
        prompt: 'private cookbook prompt',
        model: 'gpt-4o',
        requestId: 'capture-1',
        metadata: { captureId: 'cap-1', pageNumber: 7, secret: 'drop-me', imageData: 'drop-me-too' },
      });

      expect(response.usage).toMatchObject({
        cost: 0.003,
        costProvenance: 'catalog_estimate',
        tokenProvenance: 'provider_reported',
      });
      expect(onImageAnalysisAttempt).toHaveBeenCalledWith(expect.objectContaining({
        operation: 'analyze_image',
        requestId: 'capture-1',
        metadata: { captureId: 'cap-1', pageNumber: 7 },
        provider: 'openai',
        model: 'gpt-4o',
        attempt: 1,
        providerAttempt: 1,
        outcome: 'success',
        inputTokens: 12,
        outputTokens: 8,
        totalTokens: 20,
        tokenProvenance: 'provider_reported',
        imageCount: 1,
        decodedImageBytes: 4,
        costUsd: 0.003,
        costProvenance: 'catalog_estimate',
      }));
      expect(onImageAnalysisComplete).toHaveBeenCalledWith(expect.objectContaining({
        outcome: 'success',
        attempts: 1,
        totalLatencyMs: 4,
        catalogEstimatedCostUsd: 0.003,
        unknownCostAttempts: 0,
        finalProvider: 'openai',
        finalModel: 'gpt-4o',
      }));
      expect(JSON.stringify(onImageAnalysisAttempt.mock.calls)).not.toContain('private cookbook prompt');
      expect(JSON.stringify(onImageAnalysisAttempt.mock.calls)).not.toContain('drop-me');
    });

    it('accounts for every retry and fallback in image aggregates', async () => {
      const attempts: unknown[] = [];
      const completed: unknown[] = [];
      const firstError = new ServerError('openai', 'raw payload must stay private');
      mockOpenAIProvider.generateResponse.mockImplementationOnce(async (_request, options) => {
        options?.onAttempt?.({ attempt: 1, outcome: 'error', durationMs: 3, willRetry: true, error: firstError });
        options?.onAttempt?.({ attempt: 2, outcome: 'error', durationMs: 5, willRetry: false, error: firstError });
        throw firstError;
      });
      mockAnthropicProvider.generateResponse.mockImplementationOnce(async (_request, options) => {
        const response = {
          message: 'fallback answer',
          usage: { inputTokens: 10, outputTokens: 6, totalTokens: 16, cost: 0.002 },
          model: 'claude-sonnet-4-6',
          provider: 'anthropic',
          responseTime: 7,
        } as LLMResponse;
        options?.onAttempt?.({ attempt: 1, outcome: 'success', durationMs: 7, willRetry: false, response });
        return response;
      });
      const visionFactory = new LLMProviderFactory({
        openai: { apiKey: 'test-openai-key' },
        anthropic: { apiKey: 'test-anthropic-key' },
        defaultProvider: 'openai',
        fallbackRules: [{ condition: 'error', fallbackProvider: 'anthropic' }],
        costOptimization: false,
        hooks: {
          onImageAnalysisAttempt: event => attempts.push(event),
          onImageAnalysisComplete: event => completed.push(event),
        },
      });

      await visionFactory.analyzeImage({
        image: { data: 'AQID', mimeType: 'image/jpeg' },
        prompt: 'do not emit this prompt',
        model: 'gpt-4o',
      });

      expect(attempts).toHaveLength(3);
      expect(attempts).toEqual([
        expect.objectContaining({ attempt: 1, provider: 'openai', providerAttempt: 1, retry: false, willRetry: true, fallback: false }),
        expect.objectContaining({ attempt: 2, provider: 'openai', providerAttempt: 2, retry: true, willRetry: false, fallback: false }),
        expect.objectContaining({ attempt: 3, provider: 'anthropic', providerAttempt: 1, fallback: true, fallbackFromProvider: 'openai' }),
      ]);
      expect(completed).toEqual([expect.objectContaining({
        outcome: 'success',
        attempts: 3,
        totalLatencyMs: 15,
        catalogEstimatedCostUsd: 0.002,
        unknownCostAttempts: 2,
        finalProvider: 'anthropic',
      })]);
      expect(JSON.stringify({ attempts, completed })).not.toContain('raw payload must stay private');
      expect(JSON.stringify({ attempts, completed })).not.toContain('do not emit this prompt');
    });

    it('keeps Cloudflare image cost explicitly unknown while recording decoded bytes', async () => {
      const onImageAnalysisAttempt = vi.fn();
      mockCloudflareProvider.supportsVision = true;
      mockCloudflareProvider.generateResponse.mockImplementationOnce(async (_request, options) => {
        const response = {
          message: 'page',
          usage: {
            inputTokens: 9,
            outputTokens: 3,
            totalTokens: 12,
            cost: 0.0001,
            costProvenance: 'catalog_estimate',
            tokenProvenance: 'estimated',
          },
          model: '@cf/meta/llama-3.2-11b-vision-instruct',
          provider: 'cloudflare',
          responseTime: 2,
        } as LLMResponse;
        options?.onAttempt?.({ attempt: 1, outcome: 'success', durationMs: 2, willRetry: false, response });
        return response;
      });
      const visionFactory = new LLMProviderFactory({
        cloudflare: { ai: {} as Ai },
        defaultProvider: 'cloudflare',
        costOptimization: false,
        hooks: { onImageAnalysisAttempt },
      });

      try {
        await visionFactory.analyzeImage({
          image: { data: 'AQIDBAU=', mimeType: 'image/jpeg' },
          prompt: 'extract',
          model: '@cf/meta/llama-3.2-11b-vision-instruct',
        });
      } finally {
        mockCloudflareProvider.supportsVision = false;
      }

      expect(onImageAnalysisAttempt).toHaveBeenCalledWith(expect.objectContaining({
        provider: 'cloudflare',
        decodedImageBytes: 5,
        tokenProvenance: 'estimated',
        costUsd: null,
        costProvenance: 'unknown',
      }));
    });

    it('emits only a sanitized terminal error for failed image analysis', async () => {
      const events: unknown[] = [];
      const authError = new AuthenticationError('openai', 'Bearer secret-value from raw response');
      mockOpenAIProvider.generateResponse.mockImplementationOnce(async (_request, options) => {
        options?.onAttempt?.({ attempt: 1, outcome: 'error', durationMs: 2, willRetry: false, error: authError });
        throw authError;
      });
      const visionFactory = new LLMProviderFactory({
        openai: { apiKey: 'test-openai-key' },
        defaultProvider: 'openai',
        costOptimization: false,
        hooks: {
          onImageAnalysisAttempt: event => events.push(event),
          onImageAnalysisComplete: event => events.push(event),
        },
      });

      await expect(visionFactory.analyzeImage({
        image: { data: 'c2VjcmV0LWltYWdl', mimeType: 'image/jpeg' },
        prompt: 'secret prompt',
        model: 'gpt-4o',
      })).rejects.toBe(authError);

      expect(events).toHaveLength(2);
      expect(events[0]).toEqual(expect.objectContaining({
        outcome: 'error',
        error: { code: 'AUTHENTICATION_ERROR', category: 'authentication' },
      }));
      expect(events[1]).toEqual(expect.objectContaining({
        outcome: 'error',
        error: { code: 'AUTHENTICATION_ERROR', category: 'authentication' },
      }));
      const serialized = JSON.stringify(events);
      expect(serialized).not.toContain('secret prompt');
      expect(serialized).not.toContain('secret-value');
      expect(serialized).not.toContain('c2VjcmV0LWltYWdl');
    });

    it('skips vision-incapable providers in the fallback chain', async () => {
      const visionFactory = new LLMProviderFactory({
        cerebras: { apiKey: 'test-cerebras-key' },
        groq: { apiKey: 'test-groq-key' },
        openai: { apiKey: 'test-openai-key' },
        defaultProvider: 'cerebras',
        costOptimization: false
      });

      await visionFactory.generateResponse({
        ...testRequest,
        images: [{ data: 'abc123', mimeType: 'image/jpeg' }]
      });

      expect(mockOpenAIProvider.generateResponse).toHaveBeenCalledWith(
        expect.objectContaining({
          images: [{ data: 'abc123', mimeType: 'image/jpeg' }]
        })
      );
    });

    it('throws when no configured provider supports image input', async () => {
      const visionFactory = new LLMProviderFactory({
        cerebras: { apiKey: 'test-cerebras-key' },
        groq: { apiKey: 'test-groq-key' },
        defaultProvider: 'cerebras',
        costOptimization: false
      });

      await expect(visionFactory.generateResponse({
        ...testRequest,
        images: [{ data: 'abc123', mimeType: 'image/jpeg' }]
      })).rejects.toThrow(/No configured providers support image input/);
    });
  });

  describe('Error Handling', () => {
    it('should handle all providers failing', async () => {
      // Make all providers fail
      mockOpenAIProvider.generateResponse.mockRejectedValue(new Error('OpenAI failed'));
      mockAnthropicProvider.generateResponse.mockRejectedValue(new Error('Anthropic failed'));
      mockCloudflareProvider.generateResponse.mockRejectedValue(new Error('Cloudflare failed'));

      await expect(factory.generateResponse(testRequest)).rejects.toThrow();
    });

    it('should not fallback for authentication errors', async () => {
      const authError = new AuthenticationError('openai', 'Authentication failed');

      mockOpenAIProvider.generateResponse.mockRejectedValueOnce(authError);

      await expect(factory.generateResponse({
        ...testRequest,
        model: 'gpt-3.5-turbo'
      })).rejects.toThrow('Authentication failed');
    });
  });

  describe('Configuration Updates', () => {
    it('should update configuration', () => {
      factory.updateConfig({
        defaultProvider: 'anthropic',
        costOptimization: false
      });

      // Configuration should be updated
      // (We'd need to expose config or test behavior changes)
      expect(() => factory.updateConfig({})).not.toThrow();
    });

    it('should reset metrics and circuit breakers', () => {
      factory.reset();
      
      expect(mockOpenAIProvider.resetMetrics).toHaveBeenCalled();
      expect(mockAnthropicProvider.resetMetrics).toHaveBeenCalled();
      expect(mockCloudflareProvider.resetMetrics).toHaveBeenCalled();
    });

    it('should pass maxRetries 0 to providers when factory retries are disabled', () => {
      new LLMProviderFactory({
        openai: { apiKey: 'test-key' },
        enableRetries: false
      });

      expect(OpenAIProvider).toHaveBeenCalledWith(
        expect.objectContaining({
          apiKey: 'test-key',
          maxRetries: 0
        })
      );
    });

    it('should preserve explicit provider maxRetries when factory retries are disabled', () => {
      new LLMProviderFactory({
        openai: { apiKey: 'test-key', maxRetries: 2 },
        enableRetries: false
      });

      expect(OpenAIProvider).toHaveBeenCalledWith(
        expect.objectContaining({
          apiKey: 'test-key',
          maxRetries: 2
        })
      );
    });
  });

  describe('CreditLedger integration', () => {
    it('should record successful factory calls into the provided ledger even without cost optimization', async () => {
      const ledger = new CreditLedger({
        budgets: [{
          provider: 'cloudflare',
          monthlyBudget: 1,
          rateLimits: { rpm: 10, rpd: 100, tpm: 1000, tpd: 10_000 }
        }]
      });

      const ledgerFactory = new LLMProviderFactory({
        cloudflare: { ai: {} as Ai },
        costOptimization: false,
        ledger
      });

      await ledgerFactory.generateResponse(testRequest);

      const accumulator = ledger.getProviderAccumulator('cloudflare');
      expect(accumulator).toMatchObject({
        spend: 0.0001,
        inputTokens: 10,
        outputTokens: 20,
        requestCount: 1
      });
      expect(accumulator!.rateLimits.rpm!.used).toBe(1);
      expect(accumulator!.rateLimits.rpd!.used).toBe(1);
      expect(accumulator!.rateLimits.tpm!.used).toBe(30);
      expect(accumulator!.rateLimits.tpd!.used).toBe(30);
    });

    it('should expose provider balance from the configured ledger', async () => {
      const ledger = new CreditLedger({
        budgets: [{
          provider: 'cloudflare',
          monthlyBudget: 1,
          rateLimits: { rpm: 10 }
        }]
      });
      const balanceFactory = new LLMProviderFactory({
        cloudflare: { ai: {} as Ai },
        ledger
      });

      await balanceFactory.generateResponse(testRequest);
      const balance = await balanceFactory.getProviderBalance('cloudflare');

      expect(balance).toMatchObject({
        provider: 'cloudflare',
        status: 'available',
        source: 'ledger',
        currentSpend: 0.0001,
        monthlyBudget: 1,
        requestCount: 1
      });
      expect((balance as { rateLimits: Record<string, { used: number }> }).rateLimits.rpm.used).toBe(1);
    });
  });
});

describe('Cost Optimized Factory', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    // Restore default mock implementations after previous tests may have set mockRejectedValue
    mockOpenAIProvider.generateResponse.mockResolvedValue({
      message: 'OpenAI response',
      usage: { inputTokens: 10, outputTokens: 20, totalTokens: 30, cost: 0.001 },
      model: 'gpt-3.5-turbo',
      provider: 'openai',
      responseTime: 1000
    } as LLMResponse);
    mockCloudflareProvider.generateResponse.mockResolvedValue({
      message: 'Cloudflare response',
      usage: { inputTokens: 10, outputTokens: 20, totalTokens: 30, cost: 0.0001 },
      model: '@cf/meta/llama-3.1-8b-instruct',
      provider: 'cloudflare',
      responseTime: 800
    } as LLMResponse);
  });

  it('should create cost-optimized factory with correct configuration', () => {
    const factory = createCostOptimizedFactory({
      openai: { apiKey: 'test-key' },
      cloudflare: { ai: {} as Ai }
    });

    expect(factory).toBeInstanceOf(LLMProviderFactory);
    // Cost optimization should be enabled by default
  });

  it('should prioritize cost-effective providers', async () => {
    const factory = createCostOptimizedFactory({
      openai: { apiKey: 'test-key' },
      cloudflare: { ai: {} as Ai }
    });

    const response = await factory.generateResponse({
      messages: [{ role: 'user', content: 'Test' }]
    });

    // Should successfully route to an available provider
    expect(['openai', 'cloudflare']).toContain(response.provider);
  });
});

describe('Response Cache Adapter', () => {
  const cacheRequest: LLMRequest = {
    messages: [{ role: 'user', content: 'What is 2+2?' }],
    maxTokens: 50,
    temperature: 0,
  };

  it('returns a cached response without calling the provider', async () => {
    const cacheEvents: string[] = [];
    const cachedResponse = {
      message: 'cached answer',
      usage: { inputTokens: 5, outputTokens: 5, totalTokens: 10, cost: 0 },
      model: 'gpt-3.5-turbo',
      provider: 'openai',
      responseTime: 1,
    };

    const cache = {
      get: vi.fn().mockResolvedValue(JSON.stringify(cachedResponse)),
      put: vi.fn().mockResolvedValue(undefined),
    };

    const cachedFactory = new LLMProviderFactory({
      openai: { apiKey: 'test-key' },
      responseCache: cache,
      hooks: {
        onCache: event => cacheEvents.push(`${event.layer}:${event.status}`),
      },
    });

    const response = await cachedFactory.generateResponse(cacheRequest);
    expect(response.message).toBe('cached answer');
    expect(response.cache?.factory).toMatchObject({ status: 'hit' });
    expect(response.metadata?.cache).toEqual(response.cache);
    expect(cacheEvents).toEqual(['factory-response:hit']);
    expect(mockOpenAIProvider.generateResponse).not.toHaveBeenCalled();
  });

  it('calls the provider on cache miss and writes the response', async () => {
    const cacheEvents: string[] = [];
    const cache = {
      get: vi.fn().mockResolvedValue(null),
      put: vi.fn().mockResolvedValue(undefined),
    };

    const cachedFactory = new LLMProviderFactory({
      openai: { apiKey: 'test-key' },
      responseCache: cache,
      responseCacheDefaultTtl: 3600,
      hooks: {
        onCache: event => cacheEvents.push(`${event.layer}:${event.status}`),
      },
    });

    mockOpenAIProvider.generateResponse.mockReset().mockResolvedValue({
      message: 'fresh answer',
      usage: { inputTokens: 5, outputTokens: 5, totalTokens: 10, cost: 0.001, cachedInputTokens: 2 },
      model: 'gpt-3.5-turbo',
      provider: 'openai',
      responseTime: 100,
    } as LLMResponse);

    const response = await cachedFactory.generateResponse(cacheRequest);
    expect(response.message).toBe('fresh answer');
    expect(response.cache?.providerPrefix).toMatchObject({ cachedInputTokens: 2, hit: true });
    expect(response.cache?.factory).toMatchObject({ status: 'miss', ttlSeconds: 3600 });
    expect(response.metadata?.cache).toEqual(response.cache);
    expect(cacheEvents).toEqual(['provider-prefix:hit', 'factory-response:miss']);
    expect(cache.get).toHaveBeenCalledOnce();
    // put is called async (fire-and-forget), so wait a tick
    await new Promise(r => setTimeout(r, 0));
    expect(cache.put).toHaveBeenCalledOnce();
    expect(cache.put).toHaveBeenCalledWith(
      expect.any(String),
      expect.stringContaining('fresh answer'),
      3600,
    );
  });

  it('proceeds normally when cache.get throws', async () => {
    const cache = {
      get: vi.fn().mockRejectedValue(new Error('KV unavailable')),
      put: vi.fn().mockResolvedValue(undefined),
    };

    const cachedFactory = new LLMProviderFactory({
      openai: { apiKey: 'test-key' },
      responseCache: cache,
    });

    mockOpenAIProvider.generateResponse.mockReset().mockResolvedValue({
      message: 'fallback answer',
      usage: { inputTokens: 5, outputTokens: 5, totalTokens: 10, cost: 0.001 },
      model: 'gpt-3.5-turbo',
      provider: 'openai',
      responseTime: 100,
    } as LLMResponse);

    const response = await cachedFactory.generateResponse(cacheRequest);
    expect(response.message).toBe('fallback answer');
    expect(mockOpenAIProvider.generateResponse).toHaveBeenCalled();
  });
});

// Custom matcher for vitest
expect.extend({
  toBeOneOf(received: any, expected: any[]) {
    const pass = expected.includes(received);
    return {
      pass,
      message: () => `expected ${received} to be one of ${expected.join(', ')}`
    };
  }
});
