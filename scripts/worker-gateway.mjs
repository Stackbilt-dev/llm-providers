// Runs the HTTP adapters inside workerd, whose fetch rejects options Node accepts.
import {
  AnthropicProvider, CerebrasProvider, GroqProvider, LLMProviderFactory, NvidiaProvider, OpenAIProvider,
} from '../src/index.ts';

function check(condition, message) {
  if (!condition) throw new Error(message);
}

const hosts = async () => (await fetch('https://seen.test/')).json();
const messages = [{ role: 'user', content: 'hi' }];
const gateway = 'gateway.ai.cloudflare.com';
const config = gatewayId => ({ apiKey: 'fake', maxRetries: 0, cfGateway: { accountId: 'account', gatewayId } });

export default {
  async test() {
    for (const [Provider, model] of [
      [OpenAIProvider, 'gpt-4o-mini'],
      [AnthropicProvider, 'claude-haiku-4-5-20251001'],
      [GroqProvider, 'llama-3.3-70b-versatile'],
      [CerebrasProvider, 'zai-glm-4.7'],
      [NvidiaProvider, 'meta/llama-4-maverick-17b-128e-instruct'],
    ]) {
      const request = { model, messages, gatewayMetadata: { cacheKey: 'key' } };
      const provider = new Provider(config('gateway'));
      check((await provider.generateResponse(request)).message === 'hello', `${provider.name} response`);

      let text = '';
      const reader = (await provider.streamResponse(request)).getReader();
      for (let part; !(part = await reader.read()).done;) text += part.value;
      check(text === 'hello', `${provider.name} stream: ${text}`);
      check((await hosts()).every(host => host === gateway), `${provider.name} left the Gateway`);

      const error = await new Provider({ ...config('redirecting'), maxRetries: 2 })
        .generateResponse(request).then(() => undefined, reason => reason);
      check(error?.statusCode === 302 && error.retryable === false, `${provider.name} redirect: ${error}`);
      check((await hosts()).join() === gateway, `${provider.name} followed or retried a redirect`);
    }

    const llm = new LLMProviderFactory({
      openai: config('gateway'), anthropic: { apiKey: 'fake' }, stateScope: 'client',
    });
    const response = await llm.generateResponse({ model: 'gpt-4o-mini', messages });
    check(response.provider === 'openai', `Gateway request was served by ${response.provider}`);
    console.log('Gateway adapters passed in workerd');
  },
};
