// Overlapping requests that share one client with a concurrency limit, inside workerd,
// which ends a request that waits without a timer or I/O of its own.
import { CloudflareProvider } from '../src/index.ts';

function check(condition, message) {
  if (!condition) throw new Error(message);
}

/** Stands in for Workers AI: a slow call over a service binding, so it is tied to its request. */
export const model = {
  async fetch() {
    await scheduler.wait(100);
    return Response.json({ response: 'hello', usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 } });
  },
};

let shared;
let running = 0;
let most = 0;

export const app = {
  async fetch(request, env) {
    shared ??= new CloudflareProvider({
      ai: {
        async run(_model, { stream }) {
          most = Math.max(most, ++running);
          try {
            const answer = await (await env.MODEL.fetch('https://model.test/')).json();
            return stream ? new Response(`data: ${JSON.stringify(answer)}\n\ndata: [DONE]\n\n`).body : answer;
          } finally { running--; }
        },
      },
      maxRetries: 0, maxConcurrentCalls: 1,
    });
    const call = { model: '@cf/openai/gpt-oss-120b', messages: [{ role: 'user', content: 'hi' }] };
    if (new URL(request.url).pathname === '/most') return Response.json(most);
    if (new URL(request.url).pathname === '/stream') {
      let text = '';
      for await (const part of await shared.streamResponse(call)) text += part;
      return new Response(text);
    }
    return new Response((await shared.generateResponse(call)).message);
  },
};

export default {
  async test(_controller, env) {
    if (!env.APP) return; // Both services load this file; only one drives the test.
    const get = async path => {
      const response = await env.APP.fetch(`https://app.test${path}`);
      return `${response.status} ${await response.text()}`;
    };
    // The first request holds the only slot; the others wait for it across requests.
    for (const path of ['/', '/stream', '/', '/stream']) {
      const results = await Promise.allSettled(['/', path, path].map(get));
      check(results.every(result => result.value === '200 hello'),
        `${path}: ${results.map(result => result.value ?? result.reason).join(' | ')}`);
    }
    check(await get('/most') === '200 1', 'more than one call ran at once');
    console.log('Overlapping requests passed in workerd');
  },
};
