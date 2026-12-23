import type { CacheHints, LLMRequest } from '../types.js';
import { carryInputTokenCountMark } from './input-token-count.js';

// Copy data fields as writable values, read through the source so a proxy's
// `get` trap (e.g. redaction) still applies. Keep accessors lazy and visible to
// the cache bypass check. They must run on the original receiver (e.g. a private
// field or a WeakMap keyed by the input). Never read an explicitly replaced
// field, such as tenantId.
export function copyWithFields<T extends object>(source: T, fields: Partial<T>): T {
  const copy = Object.create(Object.getPrototypeOf(source), Object.getOwnPropertyDescriptors(fields));
  const seen = new Set(Reflect.ownKeys(fields));
  for (let obj: object | null = source; obj && obj !== Object.prototype; obj = Object.getPrototypeOf(obj)) {
    for (const key of Reflect.ownKeys(obj)) {
      if (seen.has(key)) continue;
      seen.add(key);
      const descriptor = Object.getOwnPropertyDescriptor(obj, key);
      if (!descriptor || (obj !== source && !descriptor.get)) continue;
      const { enumerable } = descriptor;
      Object.defineProperty(copy, key, descriptor.get
        ? { get: () => Reflect.get(source, key), enumerable, configurable: true }
        : { value: Reflect.get(source, key), enumerable, configurable: true, writable: true });
    }
  }
  return copy;
}

/** Replace a copy's lazy accessors with their current values, each read once. */
export function materializeAccessors<T extends object>(copy: T): T {
  for (const key of Reflect.ownKeys(copy)) {
    const descriptor = Object.getOwnPropertyDescriptor(copy, key);
    if (!descriptor?.get) continue;
    let value: unknown;
    try {
      value = descriptor.get.call(copy);
    } catch {
      continue; // An unrelated getter may throw. A field that is used throws there.
    }
    Object.defineProperty(copy, key, { value, enumerable: descriptor.enumerable, configurable: true, writable: true });
  }
  return copy;
}

export function snapshotCache(cache?: CacheHints): CacheHints | undefined {
  if (!cache) return undefined;
  // Reads hidden and inherited hints too, without adding keys that aren't set.
  const { strategy, key, ttl, sessionId, cacheablePrefix } = cache;
  return Object.fromEntries(
    Object.entries({ strategy, key, ttl, sessionId, cacheablePrefix }).filter(([, value]) => value !== undefined),
  );
}

const PROTOTYPE_KEYS = ['__proto__', 'constructor', 'prototype'];

/**
 * A plain, editable copy. Each known field is read once, whether it is a plain
 * property, an accessor (own or on a class) or hidden. A field the source doesn't
 * have stays absent; an explicit `undefined` stays. Other enumerable own fields are
 * copied as a spread would, except the prototype keys.
 */
export function copyKnownFields<T extends object>(source: T, keys: ReadonlyArray<string & keyof T>): T {
  const known: Record<PropertyKey, unknown> = {};
  for (const key of keys) if (key in source) known[key] = source[key];
  const fields: Record<PropertyKey, unknown> = {};
  for (const key of Reflect.ownKeys(source)) {
    if (typeof key === 'string' && PROTOTYPE_KEYS.includes(key)) continue;
    if (!Object.getOwnPropertyDescriptor(source, key)?.enumerable) continue;
    // Known fields only hold their place in the key order here.
    fields[key] = (keys as readonly PropertyKey[]).includes(key) ? undefined : Reflect.get(source, key);
  }
  return { ...fields, ...known } as T;
}

/**
 * A plain copy of an open record, such as caller metadata. Enumerable own values are
 * copied as a spread would. Hidden values and class getters stay readable but hidden,
 * so the copy doesn't put them into JSON or logs.
 */
export function copyOpenRecord(source: Record<string, unknown>): Record<string, unknown> {
  const copy = { ...source };
  const seen = new Set(Reflect.ownKeys(copy));
  for (let obj: object | null = source; obj && obj !== Object.prototype; obj = Object.getPrototypeOf(obj)) {
    for (const key of Reflect.ownKeys(obj)) {
      if (seen.has(key)) continue;
      seen.add(key);
      // `__proto__` is an inherited getter on another realm's Object.prototype.
      if (obj !== source && (key === '__proto__' || !Object.getOwnPropertyDescriptor(obj, key)?.get)) continue;
      try {
        Object.defineProperty(copy, key, { value: Reflect.get(source, key), enumerable: false, configurable: true, writable: true });
      } catch { /* A spread never ran this getter, so its failure must not matter. */ }
    }
  }
  return copy;
}

type Copy = (value: unknown) => unknown;
const same: Copy = value => value;
const list = (copy: Copy): Copy => value => Array.isArray(value) ? Array.from(value, copy) : value;

// Copy an object, replacing the named fields with copies read once. Everything else
// on it stays as it was: unknown data by reference, unknown getters unread. So an
// app object that a caller attached to a message is neither walked nor cloned.
function fields(copiers: Record<string, Copy>): Copy {
  return value => {
    if (value === null || typeof value !== 'object' || Array.isArray(value)) return value;
    const source = value as Record<string, unknown>;
    const copies: Record<string, unknown> = {};
    for (const [key, copy] of Object.entries(copiers)) {
      try {
        if (key in source) copies[key] = copy(source[key]);
      } catch { /* A getter may throw. If the field is used, it throws there. */ }
    }
    return copyWithFields(source, copies);
  };
}

// Copy JSON-like data the provider receives whole, such as a schema. Hidden values
// (library markers), functions and class instances are kept by reference.
function copyJson(value: unknown, seen = new Map<object, unknown>()): unknown {
  if (value === null || typeof value !== 'object') return value;
  if (seen.has(value)) return seen.get(value);
  if (Array.isArray(value)) {
    const items: unknown[] = [];
    seen.set(value, items);
    for (const item of value) items.push(copyJson(item, seen));
    return items;
  }
  const prototype = Object.getPrototypeOf(value);
  if (prototype !== Object.prototype && prototype !== null) return value;
  const copy = Object.create(prototype) as object;
  seen.set(value, copy);
  for (const key of Reflect.ownKeys(value)) {
    const descriptor = Object.getOwnPropertyDescriptor(value, key);
    if (!descriptor) continue;
    // defineProperty, so a schema property named `__proto__` stays data.
    Object.defineProperty(copy, key, descriptor.enumerable
      ? { value: copyJson(Reflect.get(value, key), seen), enumerable: true, configurable: true, writable: true }
      : { ...descriptor, configurable: true });
  }
  return copy;
}
const json: Copy = value => copyJson(value);
// Providers spread this record, so a class instance is sent as its enumerable values.
const spreadJson: Copy = value => value !== null && typeof value === 'object' ? copyJson({ ...value }) : value;

const copyFunctionName = fields({ type: same, function: fields({ name: same }) });
const copyMessage = fields({
  role: same,
  content: same,
  toolCalls: list(fields({ id: same, type: same, function: fields({ name: same, arguments: same }) })),
  toolResults: list(fields({ id: same, output: same, error: same })),
  providerContent: fields({ provider: same, blocks: json }),
});
const copyRequestFields = fields({
  messages: list(copyMessage),
  images: list(fields({ data: same, url: same, mimeType: same })),
  tools: list(fields({ type: same, function: fields({ name: same, description: same, parameters: json }) })),
  builtInTools: list(fields({ type: same })),
  toolChoice: copyFunctionName,
  response_format: fields({ type: same, json_schema: fields({ name: same, schema: json, strict: same }) }),
  reasoning: fields({ effort: same, strict: same, format: same, clearThinking: same }),
  gatewayMetadata: fields({ requestId: same, cacheKey: same, cacheTtl: same, skipCache: same, customMetadata: spreadJson }),
});

/**
 * Fix everything a request sends, so edits the caller makes after the call starts
 * (during a quota check, a cache lookup or a retry) can't reach a provider or part
 * the content from its Gateway cache key. `metadata` is never sent. It stays the caller's
 * own object, since quota hooks may call its methods or write to it.
 */
export function snapshotRequest(request: LLMRequest): LLMRequest {
  const snapshot = materializeAccessors(copyRequestFields(request) as LLMRequest);
  carryInputTokenCountMark(request, snapshot);
  return snapshot;
}
