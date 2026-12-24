/**
 * Graduated Circuit Breaker
 * Routes traffic away from failing providers with confidence-weighted degradation.
 */

import type { CircuitBreakerConfig, CircuitBreakerState } from '../types.js';
import type { Logger } from './logger.js';
import { noopLogger } from './logger.js';
import { CircuitBreakerOpenError, LLMProviderError } from '../errors.js';

const DEFAULT_DEGRADATION_CURVE = [1.0, 0.9, 0.7, 0.4, 0.1];

type ResolvedCircuitBreakerConfig = {
  failureThreshold: number;
  resetTimeout: number;
  monitoringPeriod: number;
  minRequests: number;
  degradationCurve: number[];
};

export interface CircuitBreakerSnapshot {
  version: 1;
  name: string;
  config: CircuitBreakerConfig;
  state: {
    consecutiveFailures: number;
    totalFailures: number;
    totalSuccesses: number;
    totalRequests: number;
    lastFailureAt?: number;
    lastSuccessAt?: number;
    lastRequestAt?: number;
    lastDecayAt: number;
    windowStart: number;
  };
}

export interface CircuitBreakerManagerSnapshot {
  version: 1;
  defaultConfig: CircuitBreakerConfig;
  breakers: CircuitBreakerSnapshot[];
}

const DEFAULT_CONFIG: ResolvedCircuitBreakerConfig = {
  failureThreshold: DEFAULT_DEGRADATION_CURVE.length,
  resetTimeout: 60_000,
  monitoringPeriod: 300_000,
  minRequests: 3,
  degradationCurve: DEFAULT_DEGRADATION_CURVE
};

function clampTrafficPct(value: number): number {
  if (Number.isNaN(value)) return 0;
  return Math.min(1, Math.max(0, value));
}

function normalizeConfig(config: Partial<CircuitBreakerConfig>): ResolvedCircuitBreakerConfig {
  const degradationCurve = (config.degradationCurve?.length
    ? config.degradationCurve
    : DEFAULT_DEGRADATION_CURVE
  ).map(clampTrafficPct);

  return {
    failureThreshold: Math.max(1, config.failureThreshold ?? DEFAULT_CONFIG.failureThreshold),
    resetTimeout: config.resetTimeout ?? DEFAULT_CONFIG.resetTimeout,
    monitoringPeriod: config.monitoringPeriod ?? DEFAULT_CONFIG.monitoringPeriod,
    minRequests: config.minRequests ?? DEFAULT_CONFIG.minRequests,
    degradationCurve
  };
}

export class CircuitBreaker {
  private config: ResolvedCircuitBreakerConfig;
  private readonly logger: Logger;
  private consecutiveFailures = 0;
  private totalFailures = 0;
  private totalSuccesses = 0;
  private totalRequests = 0;
  private lastFailureAt?: number;
  private lastSuccessAt?: number;
  private lastRequestAt?: number;
  private lastDecayAt = 0;
  private windowStart = Date.now();

  constructor(
    readonly name: string,
    config: Partial<CircuitBreakerConfig> = {},
    logger?: Logger
  ) {
    this.config = normalizeConfig(config);
    this.logger = logger ?? noopLogger;
  }

  /**
   * Backwards-compatible execute alias.
   */
  async execute<T>(fn: () => Promise<T>): Promise<T> {
    return this.exec(fn);
  }

  /**
   * Execute the primary operation if the breaker allows traffic through.
   * Rejected requests throw CircuitBreakerOpenError so callers can route elsewhere.
   */
  async exec<T>(fn: () => Promise<T>): Promise<T> {
    const execution = this.beginExecution();
    try {
      const result = await fn();
      execution.success();
      return result;
    } catch (error) {
      execution.failure(error);
      throw error;
    }
  }

  /** Admit once, then settle when a streamed operation actually terminates. */
  beginExecution(): { success(): void; failure(error: unknown): void; cancel(): void } {
    const now = Date.now();
    this.syncState(now);

    const primaryPct = this.currentPrimaryTrafficPct();
    if (primaryPct <= 0) {
      throw this.buildOpenError(now);
    }

    if (primaryPct < 1 && Math.random() > primaryPct) {
      this.logger.info(
        `[CircuitBreaker] ${this.name}: degraded (${(primaryPct * 100).toFixed(0)}% primary), rejecting request for fallback`
      );
      throw new CircuitBreakerOpenError(this.name, 0, this.consecutiveFailures);
    }

    this.markTraffic(now);
    let settled = false;
    return {
      success: () => { if (!settled) { settled = true; this.onSuccess(); } },
      failure: error => {
        if (settled) return;
        settled = true;
        if (!(error instanceof LLMProviderError) || ![
          'AUTHENTICATION_ERROR', 'INVALID_REQUEST', 'CONTENT_FILTER', 'TOKEN_LIMIT',
          'MODEL_NOT_FOUND', 'CONFIGURATION_ERROR', 'STRUCTURED_OUTPUT_UNSUPPORTED',
          'QUOTA_DENIED', 'QUOTA_EXCEEDED',
          'TOOL_LOOP_ABORTED', 'TOOL_LOOP_LIMIT', 'REQUEST_ABORTED',
        ].includes(error.code)) this.onFailure();
      },
      cancel: () => { settled = true; },
    };
  }

  /**
   * Execute with graduated fallback. Degraded traffic is routed to the fallback
   * probabilistically, and primary failures immediately fail over.
   */
  async execWithFallback<T>(
    primary: () => Promise<T>,
    fallback: () => Promise<T>
  ): Promise<T> {
    let execution: ReturnType<CircuitBreaker['beginExecution']>;
    try { execution = this.beginExecution(); }
    catch (error) {
      if (error instanceof CircuitBreakerOpenError) return fallback();
      throw error;
    }
    try {
      const result = await primary();
      execution.success();
      return result;
    } catch (error) {
      execution.failure(error);
      this.logger.warn(
        `[CircuitBreaker] ${this.name}: primary failed (${this.consecutiveFailures} consecutive), trying fallback`
      );
      return fallback();
    }
  }

  /**
   * Current percentage of traffic that should be routed to the primary provider.
   */
  primaryTrafficPct(): number {
    this.syncState(Date.now());
    return this.currentPrimaryTrafficPct();
  }

  /**
   * Get current state and breaker statistics.
   */
  getState(): CircuitBreakerState {
    this.syncState(Date.now());
    return this.snapshot();
  }

  /**
   * Alias for stats-oriented call sites.
   */
  getStats(): CircuitBreakerState {
    return this.getState();
  }

  /**
   * Get current configuration.
   */
  getConfig(): CircuitBreakerConfig {
    return {
      ...this.config,
      degradationCurve: [...this.config.degradationCurve]
    };
  }

  /**
   * Serialize breaker state for persistence in Workers KV, D1, Redis, etc.
   */
  serialize(): string {
    this.syncState(Date.now());
    return JSON.stringify(this.persistenceSnapshot());
  }

  /**
   * Restore breaker state onto this instance.
   */
  restore(snapshot: CircuitBreakerSnapshot | string): void {
    const parsed = typeof snapshot === 'string'
      ? JSON.parse(snapshot) as CircuitBreakerSnapshot
      : snapshot;

    if (parsed.version !== 1) {
      throw new Error(`Unsupported CircuitBreaker snapshot version: ${String(parsed.version)}`);
    }

    this.config = normalizeConfig(parsed.config ?? {});
    this.consecutiveFailures = parsed.state.consecutiveFailures;
    this.totalFailures = parsed.state.totalFailures;
    this.totalSuccesses = parsed.state.totalSuccesses;
    this.totalRequests = parsed.state.totalRequests;
    this.lastFailureAt = parsed.state.lastFailureAt;
    this.lastSuccessAt = parsed.state.lastSuccessAt;
    this.lastRequestAt = parsed.state.lastRequestAt;
    this.lastDecayAt = parsed.state.lastDecayAt;
    this.windowStart = parsed.state.windowStart;
  }

  static deserialize(json: string, logger?: Logger): CircuitBreaker {
    const snapshot = JSON.parse(json) as CircuitBreakerSnapshot;
    if (snapshot.version !== 1) {
      throw new Error(`Unsupported CircuitBreaker snapshot version: ${String(snapshot.version)}`);
    }

    const breaker = new CircuitBreaker(snapshot.name, snapshot.config, logger);
    breaker.restore(snapshot);
    return breaker;
  }

  /**
   * Manual reset for testing and operator intervention.
   */
  reset(): void {
    this.consecutiveFailures = 0;
    this.totalFailures = 0;
    this.totalSuccesses = 0;
    this.totalRequests = 0;
    this.lastFailureAt = undefined;
    this.lastSuccessAt = undefined;
    this.lastRequestAt = undefined;
    this.lastDecayAt = 0;
    this.windowStart = Date.now();
    this.logger.info(`[CircuitBreaker] ${this.name}: circuit breaker reset`);
  }

  /**
   * Force the breaker into the fully open state.
   */
  forceOpen(): void {
    const now = Date.now();
    this.consecutiveFailures = this.config.failureThreshold;
    this.lastFailureAt = now;
    this.lastRequestAt = now;
    this.lastDecayAt = now;
    this.logger.info(`[CircuitBreaker] ${this.name}: circuit breaker force opened`);
  }

  isOpen(): boolean {
    return this.getState().state === 'OPEN';
  }

  isClosed(): boolean {
    return this.getState().state === 'CLOSED';
  }

  /**
   * Deprecated alias retained for compatibility with the prior state machine.
   */
  isHalfOpen(): boolean {
    return this.isRecovering();
  }

  isDegraded(): boolean {
    return this.getState().state === 'DEGRADED';
  }

  isRecovering(): boolean {
    return this.getState().state === 'RECOVERING';
  }

  getHealth(): {
    state: CircuitBreakerState['state'];
    failures: number;
    consecutiveFailures: number;
    failureThreshold: number;
    primaryTrafficPct: number;
    healthy: boolean;
    lastFailure?: number;
    lastSuccess?: number;
    nextAttempt?: number;
    totalFailures: number;
    totalSuccesses: number;
    totalRequests: number;
  } {
    const state = this.getState();

    return {
      state: state.state,
      failures: state.failures,
      consecutiveFailures: state.consecutiveFailures,
      failureThreshold: this.config.failureThreshold,
      primaryTrafficPct: state.primaryTrafficPct,
      healthy: state.state === 'CLOSED',
      lastFailure: state.lastFailure,
      lastSuccess: state.lastSuccess,
      nextAttempt: state.nextAttempt,
      totalFailures: state.totalFailures,
      totalSuccesses: state.totalSuccesses,
      totalRequests: state.totalRequests
    };
  }

  private snapshot(now: number = Date.now()): CircuitBreakerState {
    return {
      state: this.currentState(),
      failures: this.consecutiveFailures,
      consecutiveFailures: this.consecutiveFailures,
      primaryTrafficPct: this.currentPrimaryTrafficPct(),
      totalFailures: this.totalFailures,
      totalSuccesses: this.totalSuccesses,
      totalRequests: this.totalRequests,
      lastFailure: this.lastFailureAt,
      lastSuccess: this.lastSuccessAt,
      lastRequest: this.lastRequestAt,
      nextAttempt: this.retryAt(now)
    };
  }

  private persistenceSnapshot(): CircuitBreakerSnapshot {
    return {
      version: 1,
      name: this.name,
      config: this.getConfig(),
      state: {
        consecutiveFailures: this.consecutiveFailures,
        totalFailures: this.totalFailures,
        totalSuccesses: this.totalSuccesses,
        totalRequests: this.totalRequests,
        lastFailureAt: this.lastFailureAt,
        lastSuccessAt: this.lastSuccessAt,
        lastRequestAt: this.lastRequestAt,
        lastDecayAt: this.lastDecayAt,
        windowStart: this.windowStart,
      },
    };
  }

  private currentState(): CircuitBreakerState['state'] {
    const primaryPct = this.currentPrimaryTrafficPct();
    if (primaryPct >= 1) return 'CLOSED';
    if (primaryPct <= 0) return 'OPEN';
    if ((this.lastSuccessAt ?? 0) > (this.lastFailureAt ?? 0)) return 'RECOVERING';
    return 'DEGRADED';
  }

  private currentPrimaryTrafficPct(): number {
    if (this.consecutiveFailures >= this.config.failureThreshold) {
      return 0;
    }

    if (this.consecutiveFailures < this.config.degradationCurve.length) {
      return this.config.degradationCurve[this.consecutiveFailures];
    }

    if (this.config.degradationCurve.length === 0) {
      return this.consecutiveFailures === 0 ? 1 : 0;
    }

    return this.config.degradationCurve[this.config.degradationCurve.length - 1];
  }

  private buildOpenError(now: number): CircuitBreakerOpenError {
    return new CircuitBreakerOpenError(
      this.name,
      this.retryAfterSec(now),
      this.consecutiveFailures
    );
  }

  private retryAfterSec(now: number): number {
    if (this.consecutiveFailures === 0 || this.lastDecayAt === 0) {
      return 0;
    }

    return Math.max(
      0,
      Math.ceil((this.config.resetTimeout - (now - this.lastDecayAt)) / 1000)
    );
  }

  private retryAt(now: number): number | undefined {
    if (this.consecutiveFailures === 0 || this.lastDecayAt === 0) {
      return undefined;
    }
    return Math.max(now, this.lastDecayAt + this.config.resetTimeout);
  }

  private syncState(now: number): void {
    this.maybeDecayFailures(now);
    this.maybeRotateWindow(now);
  }

  private markTraffic(now: number): void {
    this.lastRequestAt = now;
    this.lastDecayAt = now;
  }

  private onSuccess(): void {
    this.totalRequests++;
    this.totalSuccesses++;
    this.lastSuccessAt = Date.now();

    if (this.consecutiveFailures > 0) {
      this.consecutiveFailures--;
      this.logger.info(
        `[CircuitBreaker] ${this.name}: success -> recovering (${this.consecutiveFailures} failures, ${(this.currentPrimaryTrafficPct() * 100).toFixed(0)}% primary)`
      );
    }
  }

  private onFailure(): void {
    this.totalRequests++;
    this.totalFailures++;
    this.consecutiveFailures++;
    this.lastFailureAt = Date.now();

    const primaryPct = this.currentPrimaryTrafficPct();
    if (primaryPct <= 0) {
      this.logger.warn(
        `[CircuitBreaker] ${this.name}: OPEN (${this.consecutiveFailures} consecutive failures)`
      );
      return;
    }

    if (primaryPct < 1) {
      this.logger.info(
        `[CircuitBreaker] ${this.name}: degraded -> ${(primaryPct * 100).toFixed(0)}% primary (${this.consecutiveFailures} failures)`
      );
    }
  }

  private maybeDecayFailures(now: number): void {
    if (this.consecutiveFailures === 0 || this.lastDecayAt === 0) {
      return;
    }

    const elapsed = now - this.lastDecayAt;
    if (elapsed < this.config.resetTimeout) {
      return;
    }

    const steps = Math.floor(elapsed / this.config.resetTimeout);
    const before = this.consecutiveFailures;
    this.consecutiveFailures = Math.max(0, this.consecutiveFailures - steps);
    this.lastDecayAt += steps * this.config.resetTimeout;

    if (before !== this.consecutiveFailures) {
      this.logger.info(
        `[CircuitBreaker] ${this.name}: time-decay ${before} -> ${this.consecutiveFailures} failures (${(this.currentPrimaryTrafficPct() * 100).toFixed(0)}% primary)`
      );
    }
  }

  private maybeRotateWindow(now: number): void {
    if (now - this.windowStart >= this.config.monitoringPeriod) {
      this.windowStart = now;
    }
  }
}

/**
 * Circuit breaker manager for multiple providers.
 */
export class CircuitBreakerManager {
  private breakers: Map<string, CircuitBreaker> = new Map();
  private defaultConfig: CircuitBreakerConfig;
  private logger: Logger;

  constructor(defaultConfig?: Partial<CircuitBreakerConfig>, logger?: Logger) {
    this.logger = logger ?? noopLogger;
    this.defaultConfig = {
      failureThreshold: defaultConfig?.failureThreshold ?? DEFAULT_CONFIG.failureThreshold,
      resetTimeout: defaultConfig?.resetTimeout ?? DEFAULT_CONFIG.resetTimeout,
      monitoringPeriod: defaultConfig?.monitoringPeriod ?? DEFAULT_CONFIG.monitoringPeriod,
      minRequests: defaultConfig?.minRequests ?? DEFAULT_CONFIG.minRequests,
      degradationCurve: defaultConfig?.degradationCurve
        ? [...defaultConfig.degradationCurve]
        : [...DEFAULT_DEGRADATION_CURVE]
    };
  }

  getBreaker(name: string, config?: Partial<CircuitBreakerConfig>): CircuitBreaker {
    if (!this.breakers.has(name)) {
      const breakerConfig: Partial<CircuitBreakerConfig> = {
        ...this.defaultConfig,
        ...config,
        degradationCurve: config?.degradationCurve
          ? [...config.degradationCurve]
          : [...(this.defaultConfig.degradationCurve ?? DEFAULT_DEGRADATION_CURVE)]
      };
      this.breakers.set(name, new CircuitBreaker(name, breakerConfig, this.logger));
    }

    return this.breakers.get(name)!;
  }

  async execute<T>(
    name: string,
    fn: () => Promise<T>,
    config?: Partial<CircuitBreakerConfig>
  ): Promise<T> {
    return this.getBreaker(name, config).execute(fn);
  }

  async execWithFallback<T>(
    name: string,
    primary: () => Promise<T>,
    fallback: () => Promise<T>,
    config?: Partial<CircuitBreakerConfig>
  ): Promise<T> {
    return this.getBreaker(name, config).execWithFallback(primary, fallback);
  }

  getAllStates(): Record<string, CircuitBreakerState> {
    const states: Record<string, CircuitBreakerState> = {};

    for (const [name, breaker] of this.breakers) {
      states[name] = breaker.getState();
    }

    return states;
  }

  getHealthStatus(): Record<string, ReturnType<CircuitBreaker['getHealth']>> {
    const health: Record<string, ReturnType<CircuitBreaker['getHealth']>> = {};

    for (const [name, breaker] of this.breakers) {
      health[name] = breaker.getHealth();
    }

    return health;
  }

  /**
   * Snapshot all managed breakers for external persistence.
   */
  snapshot(): CircuitBreakerManagerSnapshot {
    return {
      version: 1,
      defaultConfig: {
        ...this.defaultConfig,
        degradationCurve: [...(this.defaultConfig.degradationCurve ?? DEFAULT_DEGRADATION_CURVE)]
      },
      breakers: Array.from(this.breakers.values()).map(
        breaker => JSON.parse(breaker.serialize()) as CircuitBreakerSnapshot
      )
    };
  }

  /**
   * Serialize all managed breaker state for Workers KV, D1, Redis, etc.
   */
  serialize(): string {
    return JSON.stringify(this.snapshot());
  }

  /**
   * Restore all managed breaker state onto this manager.
   */
  restore(snapshot: CircuitBreakerManagerSnapshot | string): void {
    const parsed = typeof snapshot === 'string'
      ? JSON.parse(snapshot) as CircuitBreakerManagerSnapshot
      : snapshot;

    if (parsed.version !== 1) {
      throw new Error(`Unsupported CircuitBreakerManager snapshot version: ${String(parsed.version)}`);
    }

    const restoredConfig = normalizeConfig(parsed.defaultConfig ?? {});
    this.defaultConfig = {
      ...restoredConfig,
      degradationCurve: [...restoredConfig.degradationCurve]
    };
    this.breakers.clear();
    for (const breakerSnapshot of parsed.breakers) {
      const breaker = new CircuitBreaker(breakerSnapshot.name, breakerSnapshot.config, this.logger);
      breaker.restore(breakerSnapshot);
      this.breakers.set(breaker.name, breaker);
    }
  }

  static deserialize(json: string, logger?: Logger): CircuitBreakerManager {
    const snapshot = JSON.parse(json) as CircuitBreakerManagerSnapshot;
    if (snapshot.version !== 1) {
      throw new Error(`Unsupported CircuitBreakerManager snapshot version: ${String(snapshot.version)}`);
    }

    const manager = new CircuitBreakerManager(snapshot.defaultConfig, logger);
    manager.restore(snapshot);
    return manager;
  }

  resetAll(): void {
    for (const breaker of this.breakers.values()) {
      breaker.reset();
    }
  }

  reset(name: string): void {
    this.breakers.get(name)?.reset();
  }
}

/**
 * Default circuit breaker manager instance.
 */
export const defaultCircuitBreakerManager = new CircuitBreakerManager();
