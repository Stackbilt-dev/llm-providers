/**
 * Token estimates from text alone, with no tokenizer or dependency.
 *
 * The weights were set on Wikipedia prose, code, JSON and Markdown, against the
 * published tokenizers of ten open-weight models from eight families in the Workers AI
 * catalog, and checked on separate text. See the README for the measured error.
 */

/**
 * Average tokens per character outside ASCII and Latin letters, by code-unit range.
 * Every `end` is a multiple of 16. Ranges marked "not measured" are guesses.
 */
const SCRIPT_WEIGHTS: ReadonlyArray<readonly [end: number, weight: number]> = [
  [0x0370, 0.8], // spacing modifiers and combining marks: not measured
  [0x0400, 0.45], // Greek
  [0x0530, 0.34], // Cyrillic
  [0x0590, 1.1], // Armenian
  [0x0600, 0.55], // Hebrew
  [0x0900, 0.45], // Arabic script (Urdu runs higher than Arabic); Syriac, Thaana, N'Ko, Samaritan and Arabic Extended not measured
  [0x0980, 0.75], // Devanagari
  [0x0a00, 1.05], // Bengali
  [0x0b80, 1.1], // Gurmukhi, Gujarati, Odia: not measured
  [0x0c00, 1.15], // Tamil
  [0x0c80, 1.6], // Telugu
  [0x0d00, 1.5], // Kannada: not measured
  [0x0e00, 1.4], // Malayalam; Sinhala not measured
  [0x0f00, 0.55], // Thai; Lao not measured
  [0x10a0, 1.7], // Tibetan, Burmese: not measured
  [0x1100, 1.1], // Georgian
  [0x1e00, 1.7], // Ethiopic, Khmer and others: not measured
  [0x1f00, 0.4], // Latin Extended Additional (Vietnamese)
  [0x2000, 1], // Greek Extended: not measured
  [0x2070, 0.8], // general punctuation
  [0x3000, 1], // symbols
  [0x3400, 0.7], // CJK punctuation and kana
  [0x4e00, 2], // rare CJK ideographs
  [0xa000, 0.8], // CJK ideographs
  [0xac00, 1.7], // Yi and others: not measured
  [0xd7b0, 0.85], // Hangul
  [0x10000, 1], // surrogates (emoji, rare characters), forms and private use
];

/** `SCRIPT_WEIGHTS` as one entry per 16 code units, so a lookup takes the same time for every script. */
const WEIGHT_BY_BLOCK = new Float64Array(0x1000);
{
  let block = 0;
  for (const [end, weight] of SCRIPT_WEIGHTS) while (block < end >> 4) WEIGHT_BY_BLOCK[block++] = weight;
}

const LETTERS_PER_TOKEN = 5;
const CAPITALS_PER_TOKEN = 3;
const DIGITS_PER_TOKEN = 2;
const SYMBOLS_PER_TOKEN = 2;
const ACCENTED_LETTER = 0.25;
// Long runs only; a normal indent or paragraph break stays one token.
const BREAKS_PER_TOKEN = 6;
const SPACES_PER_TOKEN = 32;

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

/**
 * Estimated tokens in a text, unrounded. Reads each character once. Words, numbers,
 * and runs of symbols, line breaks or spaces count by length with a minimum of one
 * token; a single space is part of the next word; other scripts count per character.
 */
export function estimateTextTokens(text: string): number {
  let tokens = 0;
  let index = 0;
  while (index < text.length) {
    const start = index;
    const code = text.charCodeAt(index++);
    const kind = classify(code);
    if (kind === OTHER) {
      tokens += WEIGHT_BY_BLOCK[code >> 4]!;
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
    else if (kind === BREAK) tokens += Math.max(1, length / BREAKS_PER_TOKEN);
    else if (length > 1) tokens += Math.max(1, length / SPACES_PER_TOKEN);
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
