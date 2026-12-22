// Runs inside workerd, without Node compatibility or a live AI account.
import { LLMProviderFactory } from '../src/index.ts';

function check(condition, message) {
  if (!condition) throw new Error(message);
}

export default {
  async test() {
    const entries = new Map();
    const events = [];
    let calls = 0;
    let reads = 0;
    let writes = 0;
    const ai = {
      async run() {
        return { response: 'answer-' + ++calls };
      },
    };
    const responseCache = {
      async get(key) {
        reads++;
        return entries.get(key) ?? null;
      },
      async put(key, value) {
        writes++;
        entries.set(key, value);
      },
    };
    const factory = responseCacheNamespace => new LLMProviderFactory({
      cloudflare: { ai, maxRetries: 0 },
      stateScope: 'client',
      responseCache,
      responseCacheNamespace,
      hooks: { onCache: event => events.push(event) },
    });
    const client = factory('app');
    const request = {
      model: '@cf/meta/llama-3.1-8b-instruct',
      messages: [{ role: 'user', content: 'private' }],
      maxTokens: 16,
      tenantId: 'a',
      cache: { strategy: 'response', key: 'shared' },
      metadata: { a: 1, b: 2 },
    };
    const first = await client.generateResponse(request);
    const key = first.cache?.factory?.key;
    check(/^llmp:v3:[a-f0-9]{64}$/.test(key) && entries.has(key), 'Expected a stored SHA-256 key');
    const hit = await client.generateResponse({
      ...request, requestId: 'new', metadata: { b: 2, a: 1 },
    });
    check(hit.message === 'answer-1' && calls === 1, 'Repeated request reached the provider');
    const report = hit.cache?.factory;
    check(report?.status === 'hit' && report.usageKind === 'historical' && report.currentChargeUsd === 0,
      'Cached usage counted as a new charge');

    const other = await client.generateResponse({ ...request, tenantId: 'b' });
    check(other.message === 'answer-2', 'Caller key crossed tenants');
    const app = await factory('other').generateResponse(request);
    check(app.message === 'answer-3', 'Caller key crossed application namespaces');
    const system = await client.generateResponse({ ...request, systemPrompt: 'different instructions' });
    check(system.message === 'answer-4' && entries.size === 4, 'System prompt collision');

    const before = { reads, writes };
    for (const strategy of ['off', 'provider-prefix']) {
      await client.generateResponse({ ...request, cache: { ...request.cache, strategy } });
    }
    check(reads === before.reads && writes === before.writes && calls === 6, 'Cache bypass failed');

    // V8 parser errors can include excerpts of the stored value.
    entries.set(key, 'private');
    const fresh = await client.generateResponse(request);
    check(fresh.message === 'answer-7' && events.some(e => e.status === 'error'), 'Corrupt cache hit');
    check(!JSON.stringify(events).includes('private'), 'Cache telemetry exposed private data');
  },
};
