// Stands in for the whole internet in worker-gateway.capnp; nothing leaves workerd.
const seen = [];

export default {
  async fetch(request) {
    const url = new URL(request.url);
    if (url.host === 'seen.test') return Response.json(seen.splice(0));
    seen.push(url.host);
    if (url.pathname.includes('/redirecting/')) {
      return new Response(null, { status: 302, headers: { location: 'https://elsewhere.test/' } });
    }
    const { model, stream } = await request.json();
    const anthropic = url.pathname.endsWith('/messages');
    if (stream) {
      const event = anthropic
        ? 'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"hello"}}\n\nevent: message_stop\ndata: {"type":"message_stop"}\n\n'
        : 'data: {"choices":[{"index":0,"delta":{"content":"hello"}}]}\n\ndata: [DONE]\n\n';
      return new Response(event, { headers: { 'content-type': 'text/event-stream' } });
    }
    return Response.json(anthropic
      ? { id: 'x', type: 'message', role: 'assistant', model, content: [{ type: 'text', text: 'hello' }],
        stop_reason: 'end_turn', stop_sequence: null, usage: { input_tokens: 1, output_tokens: 1 } }
      : { id: 'x', object: 'chat.completion', created: 1, model,
        choices: [{ index: 0, message: { role: 'assistant', content: 'hello' }, finish_reason: 'stop' }],
        usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 } });
  },
};
