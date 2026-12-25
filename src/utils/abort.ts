import { ConfigurationError, RequestAbortedError, TimeoutError } from '../errors.js';
import type { TokenUsage } from '../types.js';

/** The request's `signal`, checked so an unusable value fails before any call. */
export function requestSignal(request: { signal?: unknown }, provider: string): AbortSignal | undefined {
  const signal = request.signal;
  if (signal === undefined || signal === null) return undefined;
  // Duck-typed: a signal may come from another realm or a polyfill.
  const candidate = signal as Partial<AbortSignal>;
  if (typeof signal !== 'object' || typeof candidate.aborted !== 'boolean'
    || typeof candidate.addEventListener !== 'function' || typeof candidate.removeEventListener !== 'function') {
    throw new ConfigurationError(provider, 'signal must be an AbortSignal');
  }
  return signal as AbortSignal;
}

const abandonedCalls = new WeakSet<object>();

/** Remember that an attempt at this request timed out without its call being stopped. */
export function noteAbandonedCall(request: object, error: unknown): void {
  if (error instanceof TimeoutError && error.cancelled === false) abandonedCalls.add(request);
}

export function hasAbandonedCall(request: object): boolean {
  return abandonedCalls.has(request);
}

const abandonedCallListeners = new WeakMap<object, (usage: TokenUsage) => void>();

/** Hear about each call made for this request object that is given up on but may still run and be billed. */
export function onAbandonedCall(request: object, listener: (usage: TokenUsage) => void): void {
  abandonedCallListeners.set(request, listener);
}

/** Report one such call, with its estimated usage. */
export function reportAbandonedCall(request: object, usage: TokenUsage): void {
  abandonedCallListeners.get(request)?.(usage);
}

export function throwIfAborted(signal: AbortSignal | undefined, provider: string): void {
  if (signal?.aborted) throw new RequestAbortedError(provider, { cancelled: true, reason: signal.reason });
}

/**
 * Wait for `operation`, or reject as soon as the signal aborts. The operation is not
 * stopped: use this only around work that isn't a provider call.
 */
export function waitUnlessAborted<T>(signal: AbortSignal | undefined, provider: string, operation: () => Promise<T>): Promise<T> {
  if (!signal) return operation();
  return runAbortable(signal, operation, () => new RequestAbortedError(provider, { cancelled: true, reason: signal.reason }));
}

/**
 * Run `operation` with its own signal, which aborts with the caller's signal and when
 * the operation fails, so a call that timed out isn't left running. Leaves no listener
 * on the caller's signal, which may outlive many requests.
 */
export async function runAbortable<T>(
  signal: AbortSignal,
  operation: (signal: AbortSignal) => Promise<T>,
  error: () => Error
): Promise<T> {
  if (signal.aborted) throw error();
  const controller = new AbortController();
  let onAbort: (() => void) | undefined;
  try {
    return await new Promise<T>((resolve, reject) => {
      onAbort = () => {
        reject(error());
        controller.abort(signal.reason);
      };
      signal.addEventListener('abort', onAbort, { once: true });
      (async () => operation(controller.signal))().then(resolve, failure => {
        reject(failure);
        controller.abort(failure);
      });
    });
  } finally {
    if (onAbort) signal.removeEventListener('abort', onAbort);
  }
}
