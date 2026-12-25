/**
 * Retry Utility
 * Exponential backoff retry logic for LLM provider requests
 */

import type { RetryConfig } from '../types.js';
import type { Logger } from './logger.js';
import { noopLogger } from './logger.js';
import { CircuitBreakerOpenError, LLMErrorFactory, LLMProviderError } from '../errors.js';
import { runAbortable } from './abort.js';

export interface RetryAttemptResult<T> {
  attempt: number;
  outcome: 'success' | 'error';
  durationMs: number;
  willRetry: boolean;
  value?: T;
  error?: Error;
}

export class RetryManager {
  private config: RetryConfig;
  private logger: Logger;

  constructor(config: Partial<RetryConfig> = {}, logger?: Logger) {
    this.config = {
      maxRetries: config.maxRetries ?? 3,
      initialDelay: config.initialDelay ?? 1000,
      maxDelay: config.maxDelay ?? 30000,
      backoffMultiplier: config.backoffMultiplier ?? 2,
      retryableErrors: config.retryableErrors ?? [
        'NETWORK_ERROR',
        'TIMEOUT',
        'SERVER_ERROR',
        'RATE_LIMIT',
        'CIRCUIT_BREAKER_OPEN'
      ]
    };
    this.logger = logger ?? noopLogger;
  }

  /**
   * Execute a function with retry logic
   */
  async execute<T>(
    fn: () => Promise<T>,
    context: string = 'operation',
    onAttempt?: (result: RetryAttemptResult<T>) => void,
    /** Ends a wait between attempts early, with `error()`. */
    abort?: { signal: AbortSignal; error(): Error }
  ): Promise<T> {
    let lastError: Error;
    let attempt = 0;

    while (attempt <= this.config.maxRetries) {
      const attemptNumber = attempt + 1;
      const startedAt = Date.now();
      try {
        const value = await fn();
        onAttempt?.({
          attempt: attemptNumber,
          outcome: 'success',
          durationMs: Date.now() - startedAt,
          willRetry: false,
          value,
        });
        return value;
      } catch (error) {
        lastError = error as Error;
        attempt++;

        // Check if we should retry this error
        const willRetry = this.shouldRetry(error as Error, attempt);
        onAttempt?.({
          attempt: attemptNumber,
          outcome: 'error',
          durationMs: Date.now() - startedAt,
          willRetry,
          error: lastError,
        });
        if (!willRetry) {
          throw error;
        }

        // Calculate delay for next attempt
        const delay = this.calculateDelay(attempt, error as Error);

        this.logger.warn(
          `[RetryManager] ${context} failed (attempt ${attempt}/${this.config.maxRetries + 1}): ${lastError.message}. Retrying in ${delay}ms...`
        );

        await (abort ? runAbortable(abort.signal, signal => this.delay(delay, signal), abort.error) : this.delay(delay));
      }
    }

    throw lastError!;
  }

  /**
   * Check if an error should be retried
   */
  private shouldRetry(error: Error, attempt: number): boolean {
    // Don't retry if we've exceeded max attempts
    if (attempt > this.config.maxRetries) {
      return false;
    }

    // Check if error is retryable
    if (!LLMErrorFactory.isRetryable(error)) {
      return false;
    }

    // Check if error code is in retryable list
    if (error instanceof LLMProviderError) {
      if (!this.config.retryableErrors.includes(error.code)) {
        return false;
      }
    }

    // The provider said to stay away for longer than we wait, so a retry would only fail.
    if (this.requestedDelay(error) > this.config.maxDelay) {
      return false;
    }

    return true;
  }

  /** The wait the provider asked for in ms, or 0. A local circuit breaker's estimate isn't one. */
  private requestedDelay(error: Error): number {
    return error instanceof LLMProviderError && !(error instanceof CircuitBreakerOpenError)
      ? (error.retryAfterSec ?? 0) * 1000 : 0;
  }

  /**
   * Calculate delay before next retry attempt
   */
  private calculateDelay(attempt: number, error: Error): number {
    return Math.max(this.backoffDelay(attempt, error), this.requestedDelay(error));
  }

  private backoffDelay(attempt: number, error: Error): number {
    // Use error-specific delay if available
    const errorDelay = LLMErrorFactory.getRetryDelay(error);
    if (errorDelay > 0) {
      return Math.min(errorDelay * attempt, this.config.maxDelay);
    }

    // Standard exponential backoff
    const delay = this.config.initialDelay * Math.pow(this.config.backoffMultiplier, attempt - 1);

    // Add jitter to prevent thundering herd
    const jitter = Math.random() * 0.1 * delay;

    return Math.min(delay + jitter, this.config.maxDelay);
  }

  /**
   * Promise-based delay
   */
  private delay(ms: number, signal?: AbortSignal): Promise<void> {
    return new Promise(resolve => {
      const timer = setTimeout(resolve, ms);
      signal?.addEventListener('abort', () => clearTimeout(timer), { once: true });
    });
  }

  /**
   * Update retry configuration
   */
  updateConfig(config: Partial<RetryConfig>): void {
    this.config = { ...this.config, ...config };
  }

  /**
   * Get current configuration
   */
  getConfig(): RetryConfig {
    return { ...this.config };
  }
}

/**
 * Default retry manager instance
 */
export const defaultRetryManager = new RetryManager();

/**
 * Retry decorator for async functions
 */
export function withRetry<T extends unknown[], R>(
  retryConfig?: Partial<RetryConfig>
) {
  return function (
    _target: object,
    propertyKey: string,
    descriptor: TypedPropertyDescriptor<(...args: T) => Promise<R>>
  ) {
    const originalMethod = descriptor.value!;
    const retryManager = new RetryManager(retryConfig);

    descriptor.value = async function (...args: T): Promise<R> {
      return retryManager.execute(
        () => originalMethod.apply(this, args),
        `${(this as object).constructor.name}.${propertyKey}`
      );
    };

    return descriptor;
  };
}

/**
 * Simple retry function for one-off operations
 */
export async function retry<T>(
  fn: () => Promise<T>,
  config?: Partial<RetryConfig>
): Promise<T> {
  const retryManager = new RetryManager(config);
  return retryManager.execute(fn);
}
