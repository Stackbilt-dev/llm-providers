import type { LLMMessage } from './types.js';
import { estimateTextTokens, utf8Length } from './utils/token-estimate.js';

/** Result of `estimateTokens`. */
export interface TokenEstimate {
  /** The estimate. The real count can be higher or lower; see `estimateTokens`. */
  tokens: number;
  /**
   * The text's size in UTF-8 bytes. The tokenizers of the open-weight Workers AI models
   * use at most about one token per byte, so the text itself shouldn't need more. For
   * ordinary text it is several times the real count.
   */
  upperBound: number;
}

function* messageText(message: LLMMessage): Generator<string> {
  const blocks = message.providerContent?.blocks;
  const native: string[] = [];
  if (Array.isArray(blocks)) {
    for (const block of blocks) {
      if (typeof block?.text === 'string') native.push(block.text);
      if (typeof block?.thinking === 'string') native.push(block.thinking);
    }
  }
  // Provider-native content replaces `content` for its own provider only, so count the
  // longer of the two, as the package's context-window checks do.
  const content = typeof message.content === 'string' ? message.content : '';
  if (native.reduce((sum, text) => sum + text.length, 0) > content.length) yield* native;
  else yield content;
  for (const call of message.toolCalls ?? []) {
    yield call.function.name;
    yield call.function.arguments;
  }
  for (const result of message.toolResults ?? []) {
    yield result.output;
    if (result.error !== undefined) yield result.error;
  }
}

/**
 * Estimates the tokens in a text or a list of messages, without a tokenizer or a call.
 *
 * It is one estimate for all models, whose tokenizers differ: the real count is
 * usually within about 25% for English, code, JSON and Markdown, but can be more than
 * twice the estimate for other scripts on some models (measured figures are in the
 * README). Use `upperBound` where going over must not happen.
 *
 * For messages it counts text, tool calls and tool results. It leaves out the few
 * tokens per message a model's chat template adds, images, and anything outside the
 * messages, such as `systemPrompt` and `tools`.
 *
 * The package's own context-window checks and cost estimates use a simpler rule, four
 * characters per token. To have them use this estimate, pass it as `inputTokenCount`.
 */
export function estimateTokens(input: string | readonly LLMMessage[]): TokenEstimate {
  let tokens = 0;
  let upperBound = 0;
  const add = (text: unknown): void => {
    if (typeof text !== 'string') return;
    tokens += estimateTextTokens(text);
    upperBound += utf8Length(text);
  };
  if (typeof input === 'string') add(input);
  else for (const message of input) for (const text of messageText(message)) add(text);
  return { tokens: Math.min(Math.ceil(tokens), upperBound), upperBound };
}
