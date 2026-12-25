import { ConfigurationError } from '../errors.js';

/** Rejects a set but unusable `ProviderConfig.maxConcurrentCalls`. */
export function assertMaxConcurrentCalls(value: unknown, provider: string): void {
  if (value !== undefined && (typeof value !== 'number' || !Number.isSafeInteger(value) || value < 1)) {
    throw new ConfigurationError(provider, 'maxConcurrentCalls must be a positive safe integer');
  }
}

/** Limits how many calls run at once. Waiting calls start in the order they arrived. */
export class ConcurrencyLimiter {
  private active = 0;
  private waiting = new Set<() => void>();

  /** `limit` is read on each use, so it can change. Undefined means no limit. */
  constructor(private limit: () => number | undefined) {}

  /**
   * Take a slot, waiting for one if needed. Resolves to a function that gives it back,
   * which is safe to call twice. If `signal` aborts first, rejects with `error()` and
   * takes no slot.
   */
  acquire(signal?: AbortSignal, error?: () => unknown): Promise<() => void> {
    return new Promise((resolve, reject) => {
      let keepAlive: ReturnType<typeof setInterval> | undefined;
      const stopWaiting = () => {
        if (keepAlive !== undefined) clearInterval(keepAlive);
        signal?.removeEventListener('abort', onAbort);
        this.waiting.delete(start);
      };
      const start = () => {
        stopWaiting();
        this.active++;
        let held = true;
        resolve(() => {
          if (!held) return;
          held = false;
          this.active--;
          this.startWaiting();
        });
      };
      const onAbort = () => {
        stopWaiting();
        reject(error ? error() : signal!.reason);
      };
      if (signal?.aborted) { onAbort(); return; }
      signal?.addEventListener('abort', onAbort, { once: true });
      this.waiting.add(start);
      this.startWaiting();
      // Workers ends a request that has no timer or I/O of its own as hung, which would
      // happen when the slot is held by another request.
      if (this.waiting.has(start)) keepAlive = setInterval(() => {}, 10_000);
    });
  }

  /** Start as many waiting calls as fit. Call it after raising the limit. */
  startWaiting(): void {
    for (const start of this.waiting) {
      if (this.active >= (this.limit() ?? Infinity)) return;
      start();
    }
  }
}
