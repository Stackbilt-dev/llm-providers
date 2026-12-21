import type { CacheHints } from '../types.js';

// Preserve hidden fields and prototypes without invoking getters on the fields
// we replace. A spread would read a tenant getter twice, or drop it entirely.
export function copyWithFields<T extends object>(source: T, fields: Partial<T>): T {
  return Object.create(Object.getPrototypeOf(source), {
    ...Object.getOwnPropertyDescriptors(source),
    ...Object.getOwnPropertyDescriptors(fields),
  });
}

export function snapshotCache(cache?: CacheHints): CacheHints | undefined {
  if (!cache) return undefined;
  const { strategy, key, ttl, sessionId, cacheablePrefix } = cache;
  return { strategy, key, ttl, sessionId, cacheablePrefix };
}
