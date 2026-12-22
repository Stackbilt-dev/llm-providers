import type { CacheHints } from '../types.js';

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

export function snapshotCache(cache?: CacheHints): CacheHints | undefined {
  if (!cache) return undefined;
  const { strategy, key, ttl, sessionId, cacheablePrefix } = cache;
  return { strategy, key, ttl, sessionId, cacheablePrefix };
}
