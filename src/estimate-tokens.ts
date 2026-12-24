import type { LLMMessage } from './types.js';
import { estimateTextTokens, utf8Length } from './utils/token-estimate.js';

/** Result of `estimateTokens`. */
export interface TokenEstimate {
  /** The estimate. The real count can be higher or lower; see `estimateTokens`. */
  tokens: number;
  /**
   * The text's size in UTF-8 bytes: a cautious ceiling, usually several times the real
   * count, but not a guarantee. In the ten tokenizers measured, only a few rare
   * characters that Qwen's rewrites into longer forms took more than one token per byte.
   */
  upperBound: number;
}

const EMPTY: TokenEstimate = { tokens: 0, upperBound: 0 };

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null;
}

/** Adds up the strings among `values`, unrounded; anything else counts as nothing. */
function measure(values: readonly unknown[]): TokenEstimate {
  const total = { ...EMPTY };
  for (const value of values) {
    if (typeof value !== 'string') continue;
    total.tokens += estimateTextTokens(value);
    total.upperBound += utf8Length(value);
  }
  return total;
}

function records(value: unknown): Array<Record<string, unknown>> {
  return Array.isArray(value) ? value.filter(isRecord) : [];
}

function measureMessage(message: Record<string, unknown>): TokenEstimate {
  const content = measure([message.content]);
  // Provider-native content replaces `content` for its own provider only, so take the
  // larger of the two. Redacted thinking is encrypted; its size says little about tokens.
  const native = measure(records(isRecord(message.providerContent) ? message.providerContent.blocks : undefined)
    .flatMap(block => [block.text, block.thinking]));
  const tools = measure([
    ...records(message.toolCalls).flatMap(call =>
      isRecord(call.function) ? [call.function.name, call.function.arguments] : []),
    ...records(message.toolResults).flatMap(result => [result.output, result.error]),
  ]);
  return {
    tokens: Math.max(content.tokens, native.tokens) + tools.tokens,
    upperBound: Math.max(content.upperBound, native.upperBound) + tools.upperBound,
  };
}

/**
 * Estimates the tokens in a text or a list of messages, without a tokenizer or a call.
 * `undefined` (such as an unset `systemPrompt`) and malformed values count as nothing.
 *
 * It is one estimate for all models, whose tokenizers differ: the real count is
 * usually within about 25% for English, code, JSON and Markdown, but can be twice the
 * estimate or more for other languages on some models. The README has the measured
 * figures and the languages they cover.
 *
 * For messages it counts text, tool calls and tool results. It leaves out the few
 * tokens per message a model's chat template adds, images, redacted thinking, and
 * anything outside the messages, such as `systemPrompt` and `tools`.
 *
 * The package's own context-window checks and cost estimates use a simpler rule, four
 * characters per token. To have them use this estimate, pass it as `inputTokenCount`,
 * which must be at least 1.
 */
export function estimateTokens(input: string | readonly LLMMessage[] | undefined): TokenEstimate {
  const total = { ...EMPTY };
  for (const part of typeof input === 'string' ? [measure([input])] : records(input).map(measureMessage)) {
    total.tokens += part.tokens;
    total.upperBound += part.upperBound;
  }
  return { tokens: Math.min(Math.ceil(total.tokens), total.upperBound), upperBound: total.upperBound };
}
