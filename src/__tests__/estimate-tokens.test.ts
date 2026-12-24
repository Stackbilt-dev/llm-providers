/**
 * #136 need 3: estimateTokens. The samples' real token counts were recorded from the
 * published tokenizers of gpt-oss 20B, GLM-4.7 Flash, GLM-5, DeepSeek V3.1, Qwen3 30B,
 * Mistral Small 3.1, Granite 4.0 H Micro, Llama 3.3 70B, Llama 4 Scout and Gemma 3 27B
 * (without special tokens): the lowest and highest of the ten.
 */
import { describe, expect, it } from 'vitest';
import { checkModelLimits, estimateTokens } from '../index';
import type { LLMMessage, TokenEstimate } from '../index';
import { utf8Length } from '../utils/token-estimate';

// [name, text, lowest real count, highest real count, our estimate]
const SAMPLES: Array<[string, string, number, number, number]> = [
  ["English","The innkeeper wiped the counter and lowered her voice. Three nights ago a rider came through from the north, asking about the old mill and paying in coins nobody here had seen before. She kept one, just in case someone came looking.",48,48,51],
  ["Dialogue","\"Roll for initiative,\" said Mira. Bob got 17 (14 + 3); Ana got 9. The ogre has 59 HP, AC 11, and hits for 2d8+4. \"I'm not - I can't - go in there!\"",56,64,54],
  ["JSON","{\"id\":\"npc-14\",\"name\":\"Toblen Stonehill\",\"hp\":22,\"alive\":true,\"links\":[\"loc-3\",\"fac-7\"],\"notes\":\"Owes 12 gp to the smith.\"}",44,53,46],
  ["TypeScript","export function clampLevel(value: number, max = 20): number {\n  if (!Number.isInteger(value)) throw new Error('level must be an integer');\n  return Math.min(Math.max(value, 1), max);\n}\n",47,59,59],
  ["German","Der Wirt wischte die Theke ab und senkte die Stimme. Vor drei Nächten kam ein Reiter aus dem Norden, fragte nach der alten Mühle und bezahlte mit Münzen, die hier noch niemand gesehen hatte.",47,58,43],
  ["Russian","Трактирщица вытерла стойку и понизила голос. Три ночи назад с севера приехал всадник, спрашивал о старой мельнице и платил монетами, которых здесь никто раньше не видел.",47,82,52],
  ["Japanese","宿屋の主人はカウンターを拭き、声をひそめた。三日前の夜、北から来た旅人が古い水車小屋のことを尋ね、誰も見たことのない硬貨で支払っていった。",44,83,51],
  ["Chinese","客栈老板擦了擦柜台，压低了声音。三天前的夜里，一个从北方来的骑手打听那座旧磨坊，付的钱币这里没人见过。",33,69,42],
  ["Korean","여관 주인은 카운터를 닦고 목소리를 낮췄다. 사흘 전 밤, 북쪽에서 온 기수가 오래된 방앗간에 대해 물었고, 아무도 본 적 없는 동전으로 값을 치렀다.",48,83,54],
  ["French","L'aubergiste essuya le comptoir et baissa la voix. Un cavalier était passé trois nuits plus tôt.",26,29,24],
  ["Vietnamese","Chủ quán lau quầy và hạ giọng. Ba đêm trước, một người cưỡi ngựa đã đến từ phương bắc.",24,44,39],
  ["Greek","Ο πανδοχέας σκούπισε τον πάγκο και χαμήλωσε τη φωνή του. Πριν από τρεις νύχτες ήρθε ένας καβαλάρης από τον βορρά.",47,99,44],
  ["Armenian","Ջուրը հոսում է լեռներից դեպի գյուղ։ Մարդիկ ապրում են գետի մոտ։",23,114,58],
  ["Hebrew","בעל הפונדק ניגב את הדלפק והנמיך את קולו. לפני שלושה לילות הגיע רוכב מהצפון.",33,74,36],
  ["Arabic","مسح صاحب النزل المنضدة وخفض صوته. قبل ثلاث ليال جاء فارس من الشمال.",21,47,26],
  ["Hindi","पानी पहाड़ों से गाँव की ओर बहता है। लोग नदी के पास रहते हैं और खेती करते हैं।",21,77,45],
  ["Bengali","পাহাড় থেকে গ্রামের দিকে জল বয়ে যায়। মানুষ নদীর কাছে বাস করে।",17,76,54],
  ["Tamil","மலையிலிருந்து கிராமத்திற்கு தண்ணீர் பாய்கிறது. மக்கள் ஆற்றின் அருகே வாழ்கிறார்கள்.",19,107,86],
  ["Telugu","కొండల నుండి గ్రామానికి నీరు ప్రవహిస్తుంది. ప్రజలు నది దగ్గర నివసిస్తారు.",23,126,102],
  ["Malayalam","മലയിൽ നിന്ന് ഗ്രാമത്തിലേക്ക് വെള്ളം ഒഴുകുന്നു. ആളുകൾ നദിയുടെ അടുത്ത് താമസിക്കുന്നു.",23,135,105],
  ["Thai","น้ำไหลจากภูเขาไปยังหมู่บ้าน ผู้คนอาศัยอยู่ใกล้แม่น้ำ",17,53,29],
  ["Georgian","წყალი მთებიდან სოფლისკენ მიედინება. ხალხი მდინარესთან ცხოვრობს.",22,118,63],
  ["Emoji","🎲🐉🗡️🔥🏰🧙🍺💰🌙🐺",11,43,21],
];

describe('estimateTokens', () => {
  it.each(SAMPLES)('is near the real count for %s', (_name, text, lowest, highest, estimate) => {
    const { tokens, upperBound } = estimateTokens(text);
    expect(tokens).toBe(estimate); // so that any change of a weight shows up
    expect(tokens).toBeGreaterThanOrEqual(Math.floor(lowest * 0.9));
    expect(tokens).toBeLessThanOrEqual(Math.ceil(highest * 1.1));
    expect(upperBound).toBeGreaterThanOrEqual(highest);
  });

  it('is closer than four characters per token where that rule is far off', () => {
    for (const name of ['Dialogue', 'JSON', 'Japanese', 'Chinese', 'Korean']) {
      const [, text, lowest, highest] = SAMPLES.find(sample => sample[0] === name)!;
      const middle = (lowest + highest) / 2;
      expect(Math.abs(estimateTokens(text).tokens - middle)).toBeLessThan(Math.abs(text.length / 4 - middle));
    }
  });

  it('gives the UTF-8 size as the upper bound', () => {
    const encoder = new TextEncoder();
    for (const text of ['', 'abc', 'é', '宿屋', '🎲🐉', 'a\ud800b', '\udc00', '\ud800', '\ud83c\ud83c\udfb2']) {
      expect(utf8Length(text)).toBe(encoder.encode(text).length);
      expect(estimateTokens(text).upperBound).toBe(encoder.encode(text).length);
    }
  });

  it('never estimates more than the upper bound, or nothing for some text', () => {
    let seed = 1;
    const next = (limit: number) => { seed = (seed * 48271) % 2147483647; return seed % limit; };
    for (let round = 0; round < 500; round++) {
      const text = Array.from({ length: 1 + next(12) }, () => String.fromCodePoint(next(3) ? 32 + next(95) : 32 + next(0xd7a0))).join('');
      const { tokens, upperBound } = estimateTokens(text);
      expect(tokens).toBeLessThanOrEqual(upperBound);
      if (text.trim() !== '') expect(tokens).toBeGreaterThan(0);
    }
  });

  it('returns zero for empty input', () => {
    const none: TokenEstimate = { tokens: 0, upperBound: 0 };
    expect(estimateTokens('')).toEqual(none);
    expect(estimateTokens([])).toEqual(none);
  });

  it('adds up the text of messages, tool calls and tool results', () => {
    const messages: LLMMessage[] = [
      { role: 'user', content: 'Who runs the inn?' },
      { role: 'assistant', content: '', toolCalls: [{ id: 'c1', type: 'function', function: { name: 'lookup', arguments: '{"place":"inn"}' } }] },
      { role: 'user', content: '', toolResults: [{ id: 'c1', output: 'Toblen Stonehill', error: 'stale record' }] },
    ];
    const parts = ['Who runs the inn?', 'lookup', '{"place":"inn"}', 'Toblen Stonehill', 'stale record'];
    expect(estimateTokens(messages).upperBound).toBe(parts.join('').length);
    const separately = parts.reduce((sum, part) => sum + estimateTokens(part).tokens, 0);
    expect(estimateTokens(messages).tokens).toBeLessThanOrEqual(separately);
    expect(estimateTokens(messages).tokens).toBeGreaterThan(separately - parts.length);
  });

  it('counts provider-native content instead of the text when it is longer', () => {
    const native = { provider: 'anthropic', blocks: [{ type: 'thinking', thinking: 'x'.repeat(50) }, { type: 'text', text: 'Hello' }] };
    expect(estimateTokens([{ role: 'assistant', content: 'Hello', providerContent: native }]).upperBound).toBe(55);
    expect(estimateTokens([{ role: 'assistant', content: 'y'.repeat(60), providerContent: native }]).upperBound).toBe(60);
  });

  it('takes the larger of text and native content in bytes, not characters', () => {
    const native = { provider: 'anthropic', blocks: [{ type: 'text', text: '宿'.repeat(99) }] };
    expect(estimateTokens([{ role: 'assistant', content: 'a'.repeat(100), providerContent: native }]).upperBound).toBe(297);
  });

  it('counts malformed or missing values as nothing instead of throwing', () => {
    const none = { tokens: 0, upperBound: 0 };
    expect(estimateTokens(undefined)).toEqual(none);
    for (const message of [
      null, 'text', {}, { content: null }, { content: 5 }, { toolCalls: [{}] }, { toolCalls: [null] }, { toolCalls: 'x' },
      { toolResults: {} }, { toolResults: [{ output: { a: 1 } }] }, { providerContent: null }, { providerContent: { blocks: [null, 3] } },
    ]) {
      expect(estimateTokens([message] as unknown as LLMMessage[])).toEqual(none);
      expect(estimateTokens([message, { role: 'user', content: 'ok' }] as unknown as LLMMessage[])).toEqual(estimateTokens('ok'));
    }
  });

  it('keeps a normal indent or paragraph break at one token, and counts long runs by length', () => {
    for (const gap of ['\n\n', '\n\t\t', '    ', '        ']) {
      expect(estimateTokens(`a${gap}b`).tokens).toBe(3);
    }
    // Real counts of 1,000: line feeds 32-250, tabs 32-125, spaces 5-33.
    expect(estimateTokens('\n'.repeat(1_000)).tokens).toBe(167);
    expect(estimateTokens('\t'.repeat(1_000)).tokens).toBe(167);
    expect(estimateTokens(' '.repeat(1_000)).tokens).toBe(32);
  });

  it('feeds the limits check through inputTokenCount', () => {
    const messages: LLMMessage[] = [{ role: 'user', content: '宿屋の主人はカウンターを拭いた。'.repeat(2_000) }]; // 32,000 characters
    const model = '@cf/meta/llama-3.3-70b-instruct-fp8-fast';
    expect(checkModelLimits(model, { messages, maxTokens: 4_000 })?.fits).toBe(true); // 8,000 at four characters per token
    expect(checkModelLimits(model, { messages, maxTokens: 4_000, inputTokenCount: estimateTokens(messages).tokens })?.fits).toBe(false);
  });
});
