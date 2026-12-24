/**
 * Token estimates from text alone, with no tokenizer or dependency.
 *
 * The weights were set on Wikipedia prose, code, JSON and Markdown, against the
 * published tokenizers of ten open-weight models or model families in the Workers AI
 * catalog, and checked on separate text. See the README for the measured error.
 */

/** Average tokens per character outside ASCII and Latin letters, by code-unit range. */
const SCRIPT_WEIGHTS: ReadonlyArray<readonly [end: number, weight: number]> = [
  [0x0370, 0.8], // spacing modifiers and combining marks
  [0x0400, 0.45], // Greek
  [0x0530, 0.34], // Cyrillic
  [0x0590, 0.6], // Armenian
  [0x0600, 0.55], // Hebrew
  [0x0900, 0.45], // Arabic and neighbours
  [0x0e00, 0.75], // Indic scripts
  [0x0f00, 0.55], // Thai and Lao
  [0x1e00, 1], // other scripts
  [0x1f00, 0.4], // Latin Extended Additional (Vietnamese)
  [0x2000, 1], // Greek Extended
  [0x2070, 0.8], // general punctuation
  [0x3000, 1], // symbols
  [0x3400, 0.7], // CJK punctuation and kana
  [0xa000, 0.8], // CJK ideographs
  [0xac00, 1], // other scripts
  [0xd7b0, 0.85], // Hangul
  [0x10000, 1], // surrogates (emoji, rare characters), forms and private use
];

const LETTERS_PER_TOKEN = 5;
const CAPITALS_PER_TOKEN = 3;
const DIGITS_PER_TOKEN = 2;
const SYMBOLS_PER_TOKEN = 2;
const ACCENTED_LETTER = 0.25;

const LOWER = 1;
const UPPER = 2;
const DIGIT = 3;
const SPACE = 4;
const BREAK = 5;
const SYMBOL = 6;
const OTHER = 7;

function classify(code: number): number {
  if (code >= 0x61 && code <= 0x7a) return LOWER;
  if (code >= 0x41 && code <= 0x5a) return UPPER;
  if (code >= 0x30 && code <= 0x39) return DIGIT;
  if (code === 0x20) return SPACE;
  if (code === 0x0a || code === 0x0d || code === 0x09) return BREAK;
  if (code < 0x80) return SYMBOL;
  if (code >= 0xc0 && code < 0x250) return LOWER; // accented Latin, either case
  return OTHER;
}

function scriptWeight(code: number): number {
  for (const [end, weight] of SCRIPT_WEIGHTS) if (code < end) return weight;
  return 1;
}

/**
 * Estimated tokens in a text, unrounded. Reads each character once. Words, numbers,
 * runs of symbols and line breaks count by length with a minimum of one token; a
 * single space is part of the next word; other scripts count per character.
 */
export function estimateTextTokens(text: string): number {
  let tokens = 0;
  let index = 0;
  while (index < text.length) {
    const start = index;
    const code = text.charCodeAt(index++);
    const kind = classify(code);
    if (kind === OTHER) {
      tokens += scriptWeight(code);
      continue;
    }
    if (kind === LOWER || kind === UPPER) {
      // A word ends where a capital follows a lower-case letter, as in camelCase.
      let capitals = kind === UPPER ? 1 : 0;
      let accented = code >= 0x80 ? 1 : 0;
      let seenLower = kind === LOWER;
      for (; index < text.length; index++) {
        const next = text.charCodeAt(index);
        const nextKind = classify(next);
        if (nextKind > UPPER || (nextKind === UPPER && seenLower)) break;
        if (nextKind === LOWER) seenLower = true;
        else capitals++;
        if (next >= 0x80) accented++;
      }
      const length = index - start;
      tokens += Math.max(1, length / (capitals > 1 ? CAPITALS_PER_TOKEN : LETTERS_PER_TOKEN)) + accented * ACCENTED_LETTER;
      continue;
    }
    while (index < text.length && classify(text.charCodeAt(index)) === kind) index++;
    const length = index - start;
    if (kind === DIGIT) tokens += Math.max(1, length / DIGITS_PER_TOKEN);
    else if (kind === SYMBOL) tokens += Math.max(1, length / SYMBOLS_PER_TOKEN);
    else if (kind === BREAK || length > 1) tokens += 1;
  }
  return tokens;
}

/** Bytes of a string in UTF-8. An unpaired surrogate counts as the three bytes of U+FFFD. */
export function utf8Length(text: string): number {
  let bytes = 0;
  for (let index = 0; index < text.length; index++) {
    const code = text.charCodeAt(index);
    if (code < 0x80) bytes += 1;
    else if (code < 0x800) bytes += 2;
    else if (code >= 0xd800 && code < 0xdc00 && index + 1 < text.length
      && text.charCodeAt(index + 1) >= 0xdc00 && text.charCodeAt(index + 1) < 0xe000) {
      bytes += 4;
      index++;
    } else bytes += 3;
  }
  return bytes;
}
