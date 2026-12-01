// Checks the installed package on a Node version the dev tools don't support.
// Usage: node package-compat.mjs <expected Node major>
// Copy it into a project outside the repo that has the packed tarball
// installed, then run it there. It uses only Node built-ins and the package,
// and makes no network calls.
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import { LLMProviders, VERSION } from '@stackbilt/llm-providers';

const expectedMajor = process.argv[2];
assert.ok(expectedMajor, 'Pass the expected Node major version');
assert.equal(process.versions.node.split('.')[0], expectedMajor, 'Wrong Node version');

const require = createRequire(import.meta.url);
const cjs = require('@stackbilt/llm-providers');
assert.equal(typeof cjs.LLMProviders, 'function');
assert.equal(cjs.VERSION, VERSION);

const model = '@cf/meta/llama-3.3-70b-instruct-fp8-fast';
const request = { model, messages: [{ role: 'user', content: 'hello' }], maxTokens: 50 };
const usage = { prompt_tokens: 10, completion_tokens: 2, total_tokens: 12 };

globalThis.fetch = async () => { throw new Error('Unexpected network call'); };

// Workers AI response, served from the response cache the second time.
{
  let calls = 0;
  const store = new Map();
  const llm = new LLMProviders({
    cloudflare: { ai: { run: async () => { calls += 1; return { response: 'from workers ai', usage }; } } },
    responseCache: {
      get: async key => store.get(key) ?? null,
      put: async (key, value) => { store.set(key, value); },
    },
  });
  const first = await llm.generateResponse(request);
  assert.equal(first.provider, 'cloudflare');
  assert.equal(first.message, 'from workers ai');
  const second = await llm.generateResponse(request);
  assert.equal(second.message, 'from workers ai');
  assert.equal(calls, 1, 'The second response should come from the cache');
  assert.equal(store.size, 1);
}

// Workers AI streaming.
{
  const body = new TextEncoder().encode('data: {"response":"str"}\n\ndata: {"response":"eamed"}\n\ndata: [DONE]\n\n');
  const llm = new LLMProviders({
    cloudflare: {
      ai: {
        run: async () => new ReadableStream({
          start(controller) {
            controller.enqueue(body.slice(0, 13));
            controller.enqueue(body.slice(13));
            controller.close();
          },
        }),
      },
    },
  });
  let text = '';
  for await (const chunk of await llm.generateResponseStream({ ...request, stream: true })) text += chunk;
  assert.equal(text, 'streamed');
}

// Workers AI fails, so the request falls back to a fetch-based provider.
{
  let fetches = 0;
  globalThis.fetch = async () => {
    fetches += 1;
    return new Response(JSON.stringify({
      id: 'chatcmpl-compat',
      object: 'chat.completion',
      created: 1,
      model: 'gpt-4o-mini',
      choices: [{ index: 0, message: { role: 'assistant', content: 'from fallback' }, finish_reason: 'stop' }],
      usage,
    }), { status: 200, headers: { 'content-type': 'application/json' } });
  };
  const llm = new LLMProviders({
    defaultProvider: 'cloudflare',
    cloudflare: { ai: { run: async () => { throw new Error('500 internal error'); } }, maxRetries: 0 },
    openai: { apiKey: 'test-key', maxRetries: 0 },
  });
  const response = await llm.generateResponse({ messages: request.messages, maxTokens: 50 });
  assert.equal(response.provider, 'openai');
  assert.equal(response.message, 'from fallback');
  assert.equal(fetches, 1);
}

console.log(`package compatibility check passed on Node ${process.version}`);
