import { carryInputTokenCountMark } from './input-token-count.js';
import { isValidProviderContent } from './provider-content.js';
import type { LLMRequest, LLMResponse } from '../types.js';

// Hidden fields can affect dispatch while disappearing from JSON. Getters can
// return different values after the cache lookup. Skip such identities.
// Inside a JSON Schema, hidden properties are only library markers (Zod 4 adds
// `~standard`, TypeBox 1 `~kind`). Providers receive its JSON, which omits them.
function hasOpaqueFields(value: object, inSchema = false): boolean {
  const prototype = Object.getPrototypeOf(value);
  const array = Array.isArray(value);
  if (array && prototype !== Array.prototype) return true;
  if (!array && prototype !== Object.prototype && prototype !== null) return true;
  return Reflect.ownKeys(value).some(key => {
    if (typeof key === 'symbol') return true;
    if (array && key === 'length') return false;
    const descriptor = Object.getOwnPropertyDescriptor(value, key);
    if (inSchema && descriptor && !descriptor.enumerable && key !== 'toJSON') return false;
    return !descriptor?.enumerable || !('value' in descriptor);
  });
}

const SCHEMA_PATH = /^\.request(\.tools\.\d+\.function\.parameters|\.response_format\.json_schema\.schema)$/;

// Reject values JSON would silently omit/coerce, rather than aliasing requests.
// `path` is null inside a JSON Schema.
function stableJson(value: unknown, path: string | null = '', ancestors = new Set<object>()): string {
  if (value === null) return 'null';
  if (typeof value === 'string' || typeof value === 'boolean') return JSON.stringify(value);
  if (typeof value === 'number' && Number.isFinite(value)) return JSON.stringify(value);
  if (typeof value !== 'object' || ancestors.has(value)) throw new Error('Non-JSON cache identity');
  if (path !== null && SCHEMA_PATH.test(path)) path = null;
  if (hasOpaqueFields(value, path === null)) throw new Error('Non-JSON cache identity');
  const child = (key: string | number) => path === null ? null : `${path}.${key}`;
  ancestors.add(value);
  try {
    if (Array.isArray(value)) {
      return '[' + Array.from(value, (item, index) => stableJson(item, child(index), ancestors)).join(',') + ']';
    }
    const record = value as Record<string, unknown>;
    return '{' + Object.keys(record).filter(key => record[key] !== undefined).sort()
      .map(key => JSON.stringify(key) + ':' + stableJson(record[key], child(key), ancestors)).join(',') + '}';
  } finally {
    ancestors.delete(value);
  }
}

// Copy plain data, reading each field once. Hidden schema markers are left out,
// as in the provider's JSON. Throws where `stableJson` would find opaque fields.
function clonePlain(value: unknown, path: string | null, ancestors = new Set<object>()): unknown {
  if (value === null || typeof value !== 'object') return value;
  if (path !== null && SCHEMA_PATH.test(path)) path = null;
  if (ancestors.has(value) || hasOpaqueFields(value, path === null)) throw new Error('Non-JSON cache identity');
  const child = (key: string | number) => path === null ? null : `${path}.${key}`;
  ancestors.add(value);
  try {
    return Array.isArray(value)
      ? Array.from(value, (item, index) => clonePlain(item, child(index), ancestors))
      // fromEntries defines keys, so an own `__proto__` key stays data.
      : Object.fromEntries(Object.entries(value).map(([key, item]) => [key, clonePlain(item, child(key), ancestors)]));
  } finally {
    ancestors.delete(value);
  }
}

/**
 * A deep copy of a cacheable request. Hash it and dispatch it, so an edit the caller
 * makes while the lookup is pending can't store an answer under another request's key.
 * Undefined when the request opts out of the cache or can't be cached.
 */
export function snapshotCacheableRequest(request: LLMRequest): LLMRequest | undefined {
  if (request.cache?.strategy === 'off' || request.cache?.strategy === 'provider-prefix') return undefined;
  try {
    const snapshot = clonePlain(request, '.request') as LLMRequest;
    carryInputTokenCountMark(request, snapshot);
    return snapshot;
  } catch {
    return undefined;
  }
}

export async function deriveResponseCacheKey(
  request: LLMRequest,
  namespace: string,
  routing: unknown
): Promise<string | undefined> {
  if (request.cache?.strategy === 'off' || request.cache?.strategy === 'provider-prefix') return undefined;
  try {
    if (hasOpaqueFields(request)) return undefined;
    // The caller passes the resolved use case in `routing`, so the raw hint (with its
    // label and score) stays out of the identity.
    const { requestId, gatewayMetadata, cache, tenantId, routing: _hint, ...semanticRequest } = request;
    if (gatewayMetadata && hasOpaqueFields(gatewayMetadata)) return undefined;
    // Custom gateway metadata may influence routing; exclude only tracing/cache controls.
    const identity = stableJson({
      // v3 (1.25.0): entries from earlier versions lack providerContent, so they
      // are not reused.
      // Hash the tenant independently. Old entries may have lost a tenant
      // getter in the spread and landed in the anonymous namespace.
      version: 3, namespace, routing, tenantId: tenantId ?? null, request: semanticRequest,
      callerKey: cache?.key ?? null,
      gatewayCustomMetadata: gatewayMetadata?.customMetadata ?? null,
    });
    const digest = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(identity));
    return 'llmp:v3:' + Array.from(new Uint8Array(digest))
      .map(byte => byte.toString(16).padStart(2, '0')).join('');
  } catch {
    return undefined;
  }
}

const EFFORT_LEVELS = ['none', 'low', 'medium', 'high'];

function isPlainObject(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === 'object' && !Array.isArray(value);
}

function isOptionalString(value: unknown): boolean {
  return value === undefined || typeof value === 'string';
}

function isReasoningEffortReport(value: unknown): boolean {
  if (!isPlainObject(value)) return false;
  return typeof value.requested === 'string' && EFFORT_LEVELS.includes(value.requested)
    && (value.applied === null || typeof value.applied === 'string')
    && typeof value.exact === 'boolean';
}

function isFallbackReport(value: unknown): boolean {
  if (!isPlainObject(value)) return false;
  return typeof value.requestedProvider === 'string' && isOptionalString(value.requestedModel)
    && Array.isArray(value.failedAttempts)
    && value.failedAttempts.every(hop => isPlainObject(hop) && typeof hop.provider === 'string'
      && isOptionalString(hop.model) && isOptionalString(hop.errorCode));
}

function isContextWindowSwitch(value: unknown): boolean {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return false;
  const report = value as Record<string, unknown>;
  return typeof report.from === 'string' && typeof report.to === 'string';
}

export function isCachedResponse(value: unknown): value is LLMResponse {
  if (!value || typeof value !== 'object') return false;
  const response = value as Partial<LLMResponse>;
  const usage = response.usage;
  return typeof response.message === 'string' && typeof response.model === 'string'
    && (response.lengthCause === undefined || response.lengthCause === 'reasoning' || response.lengthCause === 'answer')
    && (response.reasoningEffort === undefined || isReasoningEffortReport(response.reasoningEffort))
    && (response.fallback === undefined || isFallbackReport(response.fallback))
    && (response.providerContent === undefined || isValidProviderContent(response.providerContent))
    && (response.contextWindowSwitch === undefined || isContextWindowSwitch(response.contextWindowSwitch))
    && [response.id, response.reasoning, response.content]
      .every(field => field === undefined || typeof field === 'string')
    && [response.metadata, response.cache]
      .every(field => field === undefined || (field !== null && typeof field === 'object' && !Array.isArray(field)))
    && (response.finishReason === undefined || ['stop', 'length', 'tool_calls', 'content_filter'].includes(response.finishReason))
    && typeof response.provider === 'string' && typeof response.responseTime === 'number'
    && Number.isFinite(response.responseTime) && response.responseTime >= 0
    && !!usage && typeof usage === 'object'
    && [usage.inputTokens, usage.outputTokens, usage.totalTokens, usage.cost]
      .every(number => typeof number === 'number' && Number.isFinite(number) && number >= 0)
    && (response.toolCalls === undefined || (Array.isArray(response.toolCalls)
      && response.toolCalls.every(call => call && typeof call.id === 'string'
        && call.type === 'function' && call.function && typeof call.function.name === 'string'
        && typeof call.function.arguments === 'string')));
}
