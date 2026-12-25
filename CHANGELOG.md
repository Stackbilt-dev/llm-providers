# Changelog

All notable changes to `@stackbilt/llm-providers` are documented here.
Format follows [Keep a Changelog](https://keepachangelog.com/). Versions use [Semantic Versioning](https://semver.org/).

## [Unreleased]

Upgrade notes:
- **Recorded Workers AI spend can go up.** Calls that time out or are aborted while running now count, at an estimated cost, in cost analytics, `CreditLedger` budgets and rate limits, and a tool loop's `maxCostUSD`. Limits can be reached sooner. The figure is an estimate and can be too high or too low; the README says what it covers.
- **Routing and tool loops can change as a result.** One timeout can trigger a `cost` fallback rule or lower Workers AI's ranking when a `CreditLedger` is used. A tool loop can throw `ToolLoopLimitError` after a turn whose retry succeeded, because the timed-out attempts count towards `maxCostUSD`.
- **`quotaHook.record` is now called for these calls too,** with `abandoned: true`. It can be called several times for one request, once per attempt, and for requests that fail. Ignore records with `abandoned` to keep the old totals.
- **Retries on HTTP providers now follow `Retry-After`.** When an error response has that header, a retry waits at least that long, up to 30 seconds each time, so a rate-limited call can take longer to fail or fall back. If it asks for more than 30 seconds, the call isn't retried. Before, the header was ignored. Workers AI calls are unaffected.

### Added
- `maxConcurrentCalls` on a provider's config caps how many calls the client makes to it at once (#136). Further calls wait their turn, in order, and `signal` ends the wait. Off by default. In a Worker, create the client inside the request when you use it; the README says why.
- `retryAfterSec` on provider errors is the wait an HTTP provider asked for in `Retry-After` (#136). It is never set on errors from Workers AI itself, whose binding doesn't expose response headers.
- The cost of abandoned Workers AI calls is recorded (#136). A call given up on after its `timeout` or an abort may still run and be billed, but nothing was recorded for it before. Cost breakdowns show these calls separately as `abandonedRequests` and `abandonedCost`, and the new `onAbandonedCall` hook reports each one. HTTP providers are unaffected, because their requests are aborted.

## [1.31.0] — 2026-12-24

Upgrade notes:
- A `contextWindowPinCheck` string other than `'input-and-output'`, such as `'true'`, now throws `ConfigurationError` from `new LLMProviders(...)` and `updateConfig`. Before, any string was ignored and left the check off. TypeScript already rejected these values.
- The option's type is now `boolean | 'input-and-output'`, so TypeScript code that reads it back from `ProviderFactoryConfig` as a `boolean` no longer compiles; code that only sets it is fine.
- Nothing else changes unless you use the new features.

### Added
- `estimateTokens(text | messages)` estimates tokens without a tokenizer or a call, and gives a cautious upper bound (#136). It is much closer than four characters per token for JSON and non-Latin scripts; the README has the measured error and the languages covered. Context-window checks and cost estimates are unchanged; pass the result as `inputTokenCount` to have them use it.
- `checkModelLimits(model, request, options?)` compares a request's input plus its output limit with a model's context window, without a call (#136). It returns both counts and where they came from, whether they fit, and the largest `maxTokens` that would.
- `contextWindowPinCheck: 'input-and-output'` rejects a pinned request before any call when its input plus output limit is over the model's context window, or sends it to a provider that holds both (#136). `true` still counts the input only, and the option is still off by default. In this mode `ContextWindowExceededError` also carries `outputTokens` and `outputTokensSource`, and with `contextWindowModelSwitch` a fallback provider switches to a larger model when its planned one can't hold both. Any other string throws `ConfigurationError`; before, strings were ignored and left the check off.

## [1.30.0] — 2026-12-24

Upgrade notes (details below):
- **Some failed Workers AI requests can now go to your other providers, even with `fallbackRules: []`.** A request that finds Workers AI out of capacity, or that Workers AI times out, falls back. Once the daily free allocation is used up, requests in the next five minutes go elsewhere; with `fallbackRules: []`, the request that hit the limit still fails. Set `allowFallback: false` on requests that must stay on Workers AI.
- **With only Workers AI configured, a used-up daily allocation fails differently.** The first request throws `QuotaExceededError`. For the next five minutes, requests fail without calling Workers AI, with code `ALL_PROVIDERS_FAILED`, or `NO_ROUTE` with `allowFallback: false`.
- **Out-of-capacity errors and Workers AI's own timeouts are retried first** on non-streaming calls. A capacity error can take about 6 seconds longer with the default three retries. A timeout can take much longer, because each retry can time out again. Lower `maxRetries` to limit this.
- **Custom `fallbackRules` can pick a different provider** when the first matching rule names the provider that just failed.
- **`finishReason` is `'stop'` less often.** Anthropic answers cut off by the context window now report `'length'`, and refusals `'content_filter'`. For completed streams, `onRequestEnd` can now report `'length'`, `'tool_calls'` or `'content_filter'` instead of always `'stop'`. Check code and dashboards that test for `'stop'`.
- **Workers AI errors have new types and codes.** Code that matches the binding's plain `Error`s by name should check the typed errors instead, or read `cause`.

### Added
- `LLMRequest.signal`, an `AbortSignal` that cancels a request or puts a deadline on all of it: quota checks, cache lookups, provider calls, retry waits, fallbacks and streams (#136). It also works on canonical requests, `classify` options and `analyzeImage` input. The request fails with the new `RequestAbortedError` (code `REQUEST_ABORTED`), without a retry or fallback and without counting against the provider's circuit breaker or metrics. An abort still calls `onRequestError`, with `errorCode: 'REQUEST_ABORTED'`, unless the stream has started output, so leave that code out of error alerts. Requests without a signal behave as before.
  - `RequestAbortedError.cancelled` says whether the call in flight was stopped. It is `false` when a Workers AI call, including an earlier attempt that timed out, may still be running: the signal is passed to `env.AI.run()`, but Cloudflare doesn't document that it stops the run or its billing.
  - Another provider is tried only after every attempt at the first has failed. Lower `timeout` and `maxRetries` so that they fit inside the deadline, or a provider that hangs is never replaced.
- `TimeoutError.cancelled`, set when this package enforced the deadline: `true` for HTTP providers, `false` for Workers AI, where the call may still be running.
- `StreamCompletion.finishReason` says why a streamed answer stopped, so one cut off at the token limit (`'length'`) can be told from a complete one (#136). On Workers AI models that report no reason, `'length'` is inferred when the reported output reached the limit, as for non-streaming calls. The field is absent when the provider reported no reason, or one with no equivalent here.
- `CapacityExceededError`, a `RateLimitError` (code `RATE_LIMIT`) thrown when Workers AI is out of capacity for a model, as opposed to a rate limit of your own (#136).

### Fixed
- For streams, `onRequestEnd` reports the provider's finish reason (#136). Before, every completed stream was reported as `'stop'`, including cut-off ones. It is still `'stop'` when `StreamCompletion.finishReason` would be absent.
- Anthropic answers cut off by the context window (`model_context_window_exceeded`) report `finishReason: 'length'`, and refusals (`refusal`) report `'content_filter'`, streaming or not (#136). Before, both were reported as `'stop'`.
- Errors thrown by the Workers AI binding are typed by their documented code (#136). Before, callers got them as plain `Error`s, apart from "Bad input", and the retry policy and circuit breaker saw plain `Error`s for all of them. The original is kept as `cause`. Other codes, including account restrictions, are unchanged.
  - Out of capacity (3040) throws `CapacityExceededError` and Workers AI's own timeout (3007) throws `TimeoutError`. Non-streaming calls now retry both before any fallback, like the same errors from other providers. With the default three retries, a capacity error can take about 6 seconds longer to fall back, and a timeout much longer, because each retry can time out again; set `maxRetries` lower to change that. Streams are not retried, as before.
  - **With `fallbackRules: []`, these two errors now fall back to your other providers**, as rate limits and timeouts from other providers already do. Before, they were thrown. Set `allowFallback: false` on a request to keep it on Workers AI.
  - Daily free allocation used up (3036) throws `QuotaExceededError`, so the factory skips Workers AI for five minutes at a time instead of calling it again on each request. In that time requests go to your other providers, also with `fallbackRules: []`. If no other provider can serve a request in that time, it throws an `LLMProviderError` with code `ALL_PROVIDERS_FAILED` that names `cloudflare: QUOTA_EXHAUSTED`, or `NoRouteError` with `allowFallback: false`.
  - An invalid or deprecated model (3042, 5007, 5028) throws `ModelNotFoundError`. A request that is incomplete, too large, or has bad data or an unsupported LoRA (3003, 3006, 5004, 5005) throws `InvalidRequestError`.
  - Requests rejected with these codes for an invalid request or model, or with "Bad input", no longer count against the circuit breaker, as for other providers. Before, a few bad requests could make a healthy Workers AI provider be skipped.
- When the first matching fallback rule names the provider that just failed, the next matching rule now picks the fallback (#136). Before, that rule had no effect and later rules were ignored. With the built-in rules, a Workers AI capacity error falls back to Anthropic first, when configured, as before this release.

## [1.29.1] — 2026-12-23

### Fixed
- Request fields that an object spread can't see (class getters and non-enumerable properties) of an `LLMRequest` are no longer dropped in these places (#181).
  - Streaming sends them. Before, a `systemPrompt` or `maxTokens` supplied that way was silently left out of streamed requests, both through the factory and from the Cloudflare provider directly. The Cloudflare provider's `generateWithCostOptimization` had the same problem.
  - Anthropic accepts them. Before, `messages` supplied that way failed validation with "Request must contain at least one message", also when Anthropic was the fallback.
  - Default model selection sees them. Before, an unpinned request to a provider called directly, or `getProviderDefaultModel`, could pick a different model when no model there met the request's built-in tools or `routingRequirements`. On NVIDIA that could fail a request with tools.
- With a response cache configured, a cacheable request is copied when the call starts, and the copy is both hashed and sent (#181). Before, editing `messages`, `tools` or other nested fields while the lookup was pending could send the edited request but store its answer under the original request's key. Cache keys are unchanged.
- Edits made to a request after a factory call starts no longer change what is sent (#187). Messages, tools, images, response format, reasoning options and `gatewayMetadata` are copied before the first `await`, for streaming and non-streaming calls, with or without a response cache, and for retries and fallbacks. The copy takes CPU time on every call and every tool-loop turn: a few milliseconds with dozens of flat tool schemas, and tens of milliseconds with hundreds of KB of nested ones. Before, an edit during an async quota check could send new content under the original `gatewayMetadata.cacheKey`, or the original content under a new key.
  - `metadata` is not copied, because providers never receive it. Quota hooks get the caller's own object, so they can call its methods and write to it, as in 1.29.0. Its `useCase` is read before the first `await`.
  - Each `generateResponseWithTools` turn is copied when that turn starts, so edits made between turns still apply to the next one, as before.
  - Not copied: class instances, hidden values and objects from another JavaScript realm inside a tool or response schema. Providers called directly, without the factory, still read the caller's request again on a retry.
- Canonical requests keep fields supplied by class getters or non-enumerable properties, such as `system`, `model` and `sampling` (#187). Before, `normalizeCanonicalRequest` and `normalizeLLMRequest` silently dropped them. Fields the request doesn't have stay absent, and own `__proto__`, `constructor` and `prototype` keys are no longer copied from the request or its typed nested objects, including `metadata`. In `metadata.custom`, only `useCase` is kept this way, because it affects routing. Other getter and hidden values there, and in provider options other than `cloudflare` and `cerebras`, are still left out. Non-enumerable entries in a tool schema's `properties` are still left out, as they are from direct requests.
- `generateResponseWithTools` checks each turn's tool calls against the tools sent on that turn (#189). Before, it read `request.tools` again after the response arrived. Replacing, clearing or editing `tools` during the call could reject a tool that was offered, or run one that wasn't. Changes made in `onIteration` still apply to the next turn. A turn sent without `tools` doesn't restrict tool names, even if `tools` is set during the call.

## [1.29.0] — 2026-12-22

Upgrade notes (details below):
- **Model, provider and cost can change for unpinned requests.** Long-context inference now counts system text and ignores `maxTokens`. With OpenAI and Anthropic configured, a short message with a 20,000-character system prompt moves from `gpt-4o-mini` to `claude-sonnet-4-6`, about 20 times the input price. With `costOptimization` on, Cerebras alone rises about 22 times and Groq alone about 12 times. Set `model` to keep a model (see Changed).
- **Built-in tools can change the provider, even with Workers AI configured.** Unpinned requests that name built-in tools now go only to models that support them. With all six providers configured, a `web_search` request moves from Workers AI to Groq. With only Workers AI, it now throws `NoRouteError`.
- **More `NoRouteError`s.** Unpinned requests whose built-in tools or explicit canonical requirements no configured model meets now throw instead of dropping the requirement (see Changed).
- **Response cache entries miss once** after upgrading.

### Added
- Typed `routing.workload` on legacy and canonical requests, optional `source` and `confidence`, and a factory `routingHintMinConfidence` floor (#146). Client preflight reports the use case that picked the model, including legacy `metadata.useCase` and cost optimization, with `useCaseSource`, `routingHintSource` and `routingHintRejected`. Vision, tools and structured output take precedence over conflicting `routing.workload` hints. `metadata.useCase` behaves as before.
- Workers AI output limits (#136). `ModelCapabilities` gains optional `defaultMaxTokens` (the provider's documented default output limit when a request sets no `maxTokens`) and `outputTokensParameter` (`'max_tokens'` or `'max_completion_tokens'`). They are set for every active `@cf/` Workers AI model (not the AI Gateway entries), in the catalog and the adapter's capabilities, from each model's API schema (checked 2026-11-10).
  - 13 models default to 256 output tokens, Qwen3 30B and SEA-LION to 2,000; the Kimi, Qwen3.8, GLM, DeepSeek V4, Gemma 4 and Nemotron schemas state no default. No schema states a maximum output.
  - New opt-in `CloudflareConfig.defaultMaxTokens`, sent as `max_tokens` when a request sets no `maxTokens` (a request's value always wins). It is also used for pre-call cost estimates and on the Llama 3.2 Vision image path in place of 512. Unset, nothing sent changes.
  - When a request sets no `maxTokens` and the model's documented default is 1,024 tokens or fewer, the Cloudflare adapter logs one warning per model per provider instance (`updateConfig({ cloudflare })` makes a new one).
  - Where a schema marks `max_tokens` deprecated in favour of `max_completion_tokens`, the adapter still sends `max_tokens`.
  - An invalid `defaultMaxTokens` throws `ConfigurationError` from `new LLMProviders(...)` and `updateConfig`, rather than only dropping Workers AI. Workload inference ignores output limits. `contextWindowModelSwitch` counts only the request's `maxTokens` toward output.
- `contextWindowPinCheck` factory option, off by default (#136). It checks a pinned catalog model against its context window before any call, using `inputTokenCount` when set, else the estimate (input only, as for `contextWindowRouting`).
  - When nothing else may serve the request (`allowFallback: false`, or no other provider with a planned model that holds the input can be called: none left in the plan, as in a Workers-AI-only setup, the others' planned models too small, or every provider that fits unavailable), a pin too small for the input throws the new `ContextWindowExceededError`, with `modelProvider`, `model`, `contextWindow`, `inputTokens`, `inputTokensSource` (`'caller'`, `'mixed'` or `'estimate'`) and `reason` (`'allowFallback-false'` or `'no-other-provider'`). It is a `NoRouteError` (code `NO_ROUTE`), and its message never includes the prompt.
  - Otherwise the pinned provider is skipped as `CONTEXT_WINDOW` in `fallback.failedAttempts`, and so is every other provider whose planned model can't hold the input, so the request goes only to a provider that fits (a caller's own `fallbackRules` entry can still bring a skipped one back). If that provider then fails, for example with a 503 or 429, the request fails with its error instead of falling through to a smaller model. A caller's `fallbackRules` entry brings the provider back only with a different `fallbackModel` (compared after model-ID correction), so the pinned model is never called; that model is sent unchecked.
  - Because the check runs before any call, a caller's `fallbackRules` entry that would have brought the pinned provider back on a larger model after another provider overflowed no longer gets the chance; name that model as the pin, or turn the option off, if you relied on that recovery.
  - In `generateResponseWithTools` each turn is checked; a turn's count is `'mixed'` when it adds the package's estimate of the appended messages to your count. With fallback allowed, a turn that outgrows the pin moves to another provider partway through the loop.
  - Pinned models outside the catalog and unpinned requests aren't checked. It applies on the response, streaming and tool-loop paths and to the client `getRoutingInfo`, and is part of the response cache key when on.
- `contextWindowModelSwitch` factory option, off by default (#136). When it's on and a provider's planned model can't hold the request's estimated input (or `inputTokenCount`), the provider switches to its highest-ranked catalog model that can hold the input plus `maxTokens`, instead of being skipped or overflowing.
  - The model must be `active`, pass the same compatibility checks, suit the use case the planned model was chosen for or be tagged `LONG_CONTEXT`, and for `reasoning.strict` accept the effort exactly.
  - Pinned models, planned models outside the catalog and providers with no model that fits are left alone.
  - It works with or without `contextWindowRouting`. With both, the switch comes first, so a provider that switched isn't skipped. The exception: no switch is made when another provider that can be relied on right now, and that `allowFallback: false` doesn't remove, already has a fitting planned model (as planned before any switch) with at least twice the target's window.
  - It applies on the response, streaming and tool-loop paths. A switch is reported as the new `contextWindowSwitch: { from, to }` field on `LLMResponse` and `StreamCompletion` (type `ContextWindowSwitch`), and the client `getRoutingInfo` reports the switched model.
  - The option contributes to the response cache key only when enabled.
  - Today it changes Workers AI only for `RESEARCH` requests. It changes NVIDIA and Cerebras plans for plain requests; on Cerebras the target, `zai-glm-4.7`, costs about 15 times as much per input token.
- `inputTokenCount` on `LLMRequest` and `CanonicalLLMRequest`: the caller's own count of the request's input tokens (#136). When set, it replaces the characters ÷ 4 estimate for `contextWindowRouting`, `getRoutingInfo`, `getGatewayRoutePlan` and pre-call cost estimates, and `estimateRequestInputTokens` returns it. The count leaves workload inference unchanged. With `contextWindowModelSwitch` enabled, it can trigger a larger model. The cost estimates are each provider's `estimateCost`, and so the `estimatedCost` passed to `quotaHook.check`, plus `CostTracker.calculateRequestCost`. It is never sent to a provider. Where the provider reports no usage, the estimated usage uses it too: a Workers AI response without usage reports it as `inputTokens` and prices it, and a stream without usage reports it as `inputTokens` alongside the pre-call cost. One count is used for every provider in the fallback chain. A value that isn't a positive safe integer throws `ConfigurationError` from the factory's response, streaming, tool-loop, `classify` and `getRoutingInfo` methods (before the response cache or any provider) and from a provider called directly; catalog helpers, route plans, `getRecommendedModel` and cost estimates ignore it and use the estimate. In `generateResponseWithTools`, calls after the first use the count plus an estimate of the messages the loop has appended, and `classify` adds an estimate of any system prompt it supplies.

### Changed
- `LONG_CONTEXT` inference now uses the estimated input content, including system and provider-native text, at 5,000 tokens (#146). Large `maxTokens` alone no longer triggers it. Built-in tools now count toward `TOOL_CALLING`, with explicit `RESEARCH` still accepted for built-ins alone. The factory checks each named built-in and preserves canonical vision, function-tool and structured-output requirements through `routingRequirements`. The factory response cache includes a classifier revision and the resolved use case in its keys, so previously cached entries miss once.
  - **This can change the default model, the provider and the cost of unpinned requests.** A short message with 20,000 or more characters of system prompt now counts as long context. With OpenAI and Anthropic configured it moves from `gpt-4o-mini` to `claude-sonnet-4-6`, about 20 times the input price. On Cerebras alone it moves from `gpt-oss-120b` to `zai-glm-4.7`, about 15 times. On Anthropic alone it moves from Haiku to Sonnet, about 3 times. A short prompt with `maxTokens` of 4,000 or more moves the other way, to the cheaper model. With `costOptimization` on, Cerebras alone moves from `llama-3.1-8b` to `zai-glm-4.7`, about 22 times, and Groq alone from `llama-3.1-8b-instant` to `llama-3.3-70b-versatile`, about 12 times. When Workers AI is configured, this rule leaves its first choice the same unless another provider is preferred. To keep a model, set `model`, or set `metadata.useCase` (for example `BALANCED`) when no preferred provider is configured.
  - An unpinned request whose built-in tools or explicit canonical requirements no configured model meets now throws `NoRouteError`, and so does a pinned catalog model that lacks an explicit canonical requirement. Before, the requirement was dropped. Requirements already implied by a request's tools, images or output format don't count as explicit. A pinned model is still never replaced because it lacks a built-in tool, and its fallbacks are unchanged.
  - Client `getRoutingInfo` now skips Workers AI for a `json_schema` request it would reject (streaming, or a model without native support), and reports the provider that dispatch falls back to.

### Fixed
- Groq, OpenAI and Cerebras now accept `null` in `message.reasoning` and `message.reasoning_content` on non-streaming chat completions (#138). Cerebras also accepts `null` in `message.thinking_content`. The adapters ignore null fields and preserve text from other reasoning fields.
- Workers AI responses from models that report no finish reason (Llama, Mistral, Granite, QwQ and others) said `finishReason: 'stop'` even when the answer was cut off. When such a model reports its output tokens and they reach the limit in effect (the request's `maxTokens`, `CloudflareConfig.defaultMaxTokens`, the 512 sent on the Llama 3.2 Vision image path, or the model's documented default), the response now says `'length'`, with `lengthCause` (#136). An answer ending at exactly the limit is reported the same way; reported finish reasons, tool calls and responses without usage are unchanged.
- HTTP adapters now send Gateway headers only to the default HTTPS origin at `gateway.ai.cloudflare.com` and refuse Gateway redirects with a non-retryable error (#85). A redirect is never followed, so those headers can't reach another host. The same provider isn't retried, but the factory can still fall back to another one. Non-streaming responses expose a recognized `cf-aig-cache-status` as `HIT` or `MISS` in `metadata.aiGatewayCacheStatus` and `cache.aiGateway.status`.
- The factory captures `tenantId` and cache hints once per operation, including across tool turns (#108). In a tool loop, other request fields changed between turns still take effect, except `messages`, which is copied when the loop starts. Within one call, the factory works on its own shallow copy, so a hook that reassigns a top-level field of the caller's request no longer changes what a fallback provider receives. Edits inside nested values such as `messages` still do. Cache lookup and quota checks use the same tenant even for getters and non-enumerable properties. Class instances, and requests with other hidden or accessor-backed fields, now bypass the response cache. Hidden properties inside tool parameters and output schemas, such as those Zod 4 and TypeBox 1 add, don't. A getter or hidden property nested inside a provider's config (such as `cloudflare.gateway`) turns the response cache off for that factory. The hashed input has changed, so existing entries miss once after upgrade even though the `llmp:v3:` prefix stays the same.
- Response cache errors no longer include raw parser or adapter messages in factory cache hooks or logs. Read errors name the failed stage instead: `storage error`, `invalid JSON` or `invalid entry`. Quota denials are still thrown, not reported as cache errors. Synchronous write errors no longer turn a successful response into a failed provider attempt.

## [1.28.0] — 2026-11-09

Upgrade note: Cloudflare `json_schema` requests used to drop the schema silently. Models with native support now enforce it; on other Cloudflare models a direct `CloudflareProvider` call throws `StructuredOutputUnsupportedError` unless you set `allowStructuredOutputEmulation: true`, and the factory falls back to another provider. Streaming `json_schema` requests on Cloudflare always throw (see Changed).

### Added
- Native JSON Schema output on Cloudflare Workers AI (#127, #129). Models on Cloudflare's JSON mode list get the schema as `response_format.json_schema`; `@cf/zai-org/glm-5.3` and `@cf/zai-org/glm-5.3-flash` get `{ name, schema, strict? }`.
- `StructuredOutputUnsupportedError` (code `STRUCTURED_OUTPUT_UNSUPPORTED`, a `ConfigurationError`), thrown before any Workers AI call when a Cloudflare model can't serve a `json_schema` request. The factory falls back on it, even with `fallbackRules: []`, unless `allowFallback: false`, and it doesn't count against the circuit breaker.
- `ModelCapabilities.supportsStructuredOutput`, set for Cloudflare models in `getModelCapabilities()` and the catalog.
- Route plan fields: `GatewayRouteCapabilityReport.supportsStructuredOutput` and `GatewayRouteRequirements.structuredOutputKind` and `allowStructuredOutputEmulation` (all optional).
- `allowStructuredOutputEmulation` on `LLMRequest`, or `providerOptions.cloudflare.allowStructuredOutputEmulation` on a canonical request, to allow prompt-only JSON Schema emulation on Cloudflare models without native support. Emulation doesn't enforce the schema.

### Changed
- Cloudflare `json_schema` requests used to drop the schema silently. Direct `CloudflareProvider` calls on models without native support now throw `StructuredOutputUnsupportedError` unless emulation is allowed, and streaming `json_schema` requests always throw (#129).
- For an unpinned `json_schema` request, model selection now picks only Cloudflare models with native support, unless emulation is allowed (#129). This applies to factory routing, `rankModels`, `getRecommendedModel`, `getProviderDefaultModel` and unpinned `CloudflareProvider` calls, which now pick a native model such as `@cf/zai-org/glm-5.3-flash` instead of throwing.
- `getGatewayRoutePlan` for Cloudflare now reports `json_object` as `emulated` on every model, and a `json_schema` request a model can't serve as `failed` with `executable: false` (or `emulated` when emulation is allowed, except for streaming requests, which are always `failed`). Other providers' plans leave `supportsStructuredOutput` unset (#129).

## [1.27.0] — 2026-11-08

Upgrade note: non-streaming Workers AI binding calls with no `timeout` set now stop after 30 seconds per attempt; before, they had no limit (see Fixed). With the default `maxRetries` of 3, a slow call can run up to four times, and a timed-out call isn't cancelled, so each attempt may be billed. For long generations, such as high reasoning effort, raise `timeout`, set `timeout: 0` to disable the deadline, lower `maxRetries`, or stream.

### Added
- `contextWindowRouting` factory option, off by default (#113, #136, #147). When it's on and a provider that can be relied on right now has a planned model whose context window can hold the request's estimated input, the factory skips providers whose planned model can't. "Relied on" means not quota-exhausted or ledger-limited, with a fully closed circuit breaker. Skips are recorded as `errorCode: 'CONTEXT_WINDOW'` in `fallback.failedAttempts`. This saves the failed, possibly billed call that an overflow costs before it falls back.
  - It applies on the response, streaming and tool-loop paths.
  - Trade-off: a skipped provider can't absorb a transient failure of the provider that fits.
  - With `allowFallback: false` and no pinned model, a skipped first provider throws `NoRouteError`.
  - Pinned models and providers chosen by your own `fallbackRules` are never skipped (a rule target skipped earlier in the chain is tried after the provider that failed); the built-in default rules don't override a skip.
  - Only the input is checked, not `maxTokens`.
  - The option is part of the response cache key when on, so default cache keys don't change.
  - With it on, the client `llm.getRoutingInfo` reports the first provider that wouldn't be skipped.

### Changed
- The input estimate (characters ÷ 4) now counts tool-call arguments, tool results and errors, and provider-native text and thinking, as well as message text and the system prompt (#147). So `RoutingInfo.estimatedInputTokens` and the `getGatewayRoutePlan` context-length warning are higher for tool-loop requests. Malformed fields inside a message (non-string content, tool calls, tool results or provider-native content) count as zero in the estimate and in use-case inference, which used to throw on them. A `messages` value that isn't an array, or a `null` message, still throws in catalog `getRoutingInfo`, as before.

### Fixed
- Cloudflare Workers AI non-streaming binding calls now honor the provider timeout (#132). Calls with no timeout set are now cut off at 30 seconds per attempt and retried; a timed-out call is abandoned rather than cancelled, so it may keep running and be billed, and repeated timeouts count toward the circuit breaker. A timeout remains retryable and can trigger provider fallback.

## [1.26.0] — 2026-11-08

### Added
- Workers AI model `@cf/deepseek-ai/deepseek-v4.1-flash-1017` (DeepSeek V4.1 Flash, #112, #144): 1,048,576-token context, tools, streaming and reasoning effort none / low / high, at $0.30 / $1.20 per million input / output tokens; exported as `MODELS.CF_DEEPSEEK_V4_1_FLASH`. Like DeepSeek V4, it needs a Workers Paid plan or AI Gateway credits. Default model choices don't change; it ranks right after DeepSeek V4 Flash (fourth among Cloudflare long-context models). Cloudflare lists vision for it, but image input isn't enabled until the request shape is verified.

## [1.25.0] — 2026-11-06

Upgrade note: response cache keys change from `llmp:v2:` to `llmp:v3:`, so the factory response cache starts cold after upgrading (see Changed).

### Fixed
- Anthropic tool loops (#124, #142). Multi-turn tool use through the Anthropic provider, including `generateResponseWithTools()`, was rejected by the Messages API on every Claude model:
  - `tool_result` blocks now send `tool_use_id`; they sent `id`.
  - A failed tool's error message is now sent as the result's `content` with `is_error: true`, after any partial output; it was sent as empty content.
  - When an assistant turn with tool calls is rebuilt from `content` and `toolCalls`, its text is kept before the `tool_use` blocks; it was dropped. Whitespace-only text is still left out.
- Groq, Cerebras and NVIDIA now send a failed tool's error to the model, as `{ "output", "error" }` JSON in the tool message (the format the OpenAI provider already used); they sent only the output, so a failure reached the model as an empty success.
- `generateResponseWithTools()` no longer reports a failed tool as an empty success when the tool throws something other than an `Error` with a message: a thrown string, or any object with a non-blank `message` (including an `Error` from another realm), is sent as the error text, and anything else as `Tool '<name>' failed without an error message`.

### Added
- `LLMResponse.providerContent` and `LLMMessage.providerContent` (#124, #142), type `ProviderContent` (`{ provider, blocks }`). An Anthropic response that calls tools carries the turn's content blocks (thinking with signatures, `redacted_thinking`, text, `tool_use`) in order, and the Anthropic provider sends them back unchanged when they are set on an assistant message. Anthropic requires this for the thinking blocks of a tool-use turn, and Claude 5.x models think by default. `generateResponseWithTools()` copies the field for you; other providers ignore it. It is set only on responses that call tools, and not when a `tool_use` block fails validation, when a `thinking` block has no signature, or on JSON-prefill responses; those turns are rebuilt from `content` and `toolCalls`.
  - When set on a message, it is sent instead of `content` and `toolCalls`; an edit made only to `content` is not sent, and the provider logs a warning when `content` differs from the replayed text, including when it is blank.
  - Before the call, content with no blocks, a user-turn block type (`tool_result`, `image`, `document`, `search_result`), a `tool_use` block without an id, name or input, a `thinking` block without a signature or string `thinking` text, a `redacted_thinking` block without data, or a `text` block without string `text` throws `ConfigurationError`, which isn't recorded in the provider's metrics or circuit breaker (the factory still logs it, fires `onRequestError` and reports the failed attempt). A turn whose `tool_use` ids differ from the message's `toolCalls` is rebuilt; the shape is checked first, so malformed content throws even then.
  - The factory response cache applies the same checks and treats a failing entry as a miss.
  - Canonical normalization deep-copies the field as JSON and throws `ConfigurationError` for blocks with a BigInt or a circular reference.
- The Anthropic response schema recognizes `redacted_thinking` blocks and the thinking `signature`.

### Changed
- Response cache keys now start with `llmp:v3:` (were `llmp:v2:`) (#142), so entries written by 1.24.x or earlier, which lack `providerContent`, are not reused; the factory response cache starts cold after upgrading.

## [1.24.1] — 2026-11-06

### Fixed
- Workers AI responses with `null` in `message.reasoning` or `message.reasoning_content` no longer fail schema validation with `SchemaDriftError` (#130, #134). Both fields now accept a string or `null`; other types are still rejected, and `null` reasoning is reported as no reasoning.

## [1.24.0] — 2026-11-06

### Added
- Workers AI reasoning control (#135; first part of #136). `reasoning.effort` is now sent to Workers AI reasoning models, mapped per model from each model's Cloudflare docs page (checked 2026-11-06): gpt-oss 20B/120B, GLM-5.3, GLM-5.3 Flash, GLM-5.2, DeepSeek V4 Flash/Pro, Kimi K2.6 and Qwen 3.8 27B through `reasoning_effort`, and Nemotron 3 120B through `chat_template_kwargs`. Values a model doesn't document, and aliases that would mean the model's maximum (GLM-5.3 and GLM-5.3 Flash map `none` and `medium` to `max`), are never forwarded. Nemotron's medium and high send normal reasoning (`enable_thinking: true`) explicitly, since its page does not say which mode is the default.
  - `LLMResponse.reasoningEffort` reports `{ requested, applied, exact }`.
  - `reasoning.strict: true` throws `ReasoningEffortUnsupportedError` (new, extends `InvalidRequestError`) before the call when the level can't be sent exactly. A strict request with an effort is served only by Cloudflare: one pinned to another provider's model, pinned to a model no configured Cloudflare provider can serve, or made with no Cloudflare provider configured, is rejected before any call (a strict pin is never replaced by a default model), and the factory never falls back on the error or fails over to another provider, even under the default any-error fallback rule. An unpinned strict request uses the default Workers AI model, which may not take the level exactly; pin a model with `strict`.
  - `ModelCapabilities.reasoningEffort` (`{ exact, source, verifiedAt }`) appears in the catalog and in the Cloudflare provider's capabilities.
- `TokenUsage.reasoningTokens`, from Workers AI `completion_tokens_details.reasoning_tokens` / `output_tokens_details.reasoning_tokens` when reported.
- `LLMResponse.lengthCause` (`'reasoning' | 'answer'`) on `finishReason: 'length'`, to tell a budget spent on reasoning from a truncated answer. Set by the Cloudflare provider and by the factory for every provider. Handles think blocks whose opening tag comes from the chat template (QwQ, R1-Distill).
- `LLMRequest.allowFallback: false` (#128): the factory tries only the first planned provider (the pinned model's provider) and rethrows its error, overriding `fallbackRules` and built-in fallback. It throws `NoRouteError` when no configured provider can serve the pinned model, or when the pinned provider is skipped (quota-exhausted, circuit-open, ledger-limited), naming the skip.
- `LLMResponse.fallback` and `StreamCompletion.fallback` (#128): `{ requestedProvider, requestedModel, failedAttempts }` when a provider other than the first one planned served the request, including when the planned provider was skipped as quota-exhausted, circuit-open or ledger-limited. `requestedModel` is captured before fallback rules run, and cache hits return the stored report. `normalizeLLMResponse()` copies the attempts into `routing.fallbackChain`.
- `StreamCompletion.provider` and `StreamCompletion.model` (#133): the provider that served a managed stream and the model requested from it. Stream completions do not report `reasoningEffort`; the level sent is the same as for `generateResponse()`.
- Exported error class `ReasoningEffortUnsupportedError`; exported types `ReasoningEffortLevel`, `ReasoningEffortCapability`, `ReasoningEffortReport`, `FallbackHop`, `FallbackReport`.

### Changed
- Requests that set `reasoning.effort` and are served by one of the mapped Workers AI models now send a reasoning parameter; until now the field was silently dropped on Cloudflare. Output length, latency and cost can change for those calls. Remove `reasoning` to keep the previous behavior.
- When every planned provider was skipped and none could be called, the `ALL_PROVIDERS_FAILED` error message now lists each skip, for example `All providers failed (cloudflare: QUOTA_EXHAUSTED)`. The error code is unchanged.
- Factory response-cache entries with malformed `fallback`, `reasoningEffort` or `lengthCause` fields are treated as a miss, and the factory no longer writes entries its own read path would reject; a skipped write emits an `onCache` `bypass` event.

### Documentation
- `fallbackRules: []` was not a complete opt-out: server errors, network errors, timeouts and schema drift fall back regardless of rules. The README now says so and documents `allowFallback: false`.

## [1.23.0] — 2026-10-15

### Added
- Current vendor models, checked against primary docs on 2026-10-15 (#112, phase 2):
  - Workers AI: `@cf/meta/llama-3.1-8b-instruct-fp8`, `@cf/ibm-granite/granite-4.0-h-micro`, `@cf/aisingapore/gemma-sea-lion-v4-27b-it`.
  - OpenAI: `gpt-6-astra`, `gpt-5.6-sol`, `gpt-5.6-terra`, `gpt-5.6-luna`, `gpt-5.5`.
  - Anthropic: `claude-fable-5-1`, `claude-opus-5-5`, `claude-sonnet-5-5`, `claude-haiku-5-5`.
- `ModelCatalogEntry.explicitOnly` (optional): the model is served when a request names it, but recommendations and automatic routing skip it. The new OpenAI and Anthropic models and SEA-LION are explicit-only, so OpenAI and Anthropic defaults do not change in this release.
- `MODELS` constants for the new models and for current Workers AI models (`CF_GLM_5_3`, `CF_GLM_5_3_FLASH`, `CF_KIMI_K2_6`, `CF_DEEPSEEK_V4_PRO`, `CF_DEEPSEEK_V4_FLASH`, `CF_GPT_OSS_120B`, `CF_GPT_OSS_20B`, `CF_GEMMA_4_26B`, `CF_QWEN_3_8_27B`, `CF_LLAMA_3_3_70B_FAST`, `CF_LLAMA_3_1_8B_FP8`, `CF_GRANITE_4_MICRO`).

### Changed
- The package is documented as a Cloudflare-first router. A test requires a Workers AI model to rank first for every use case when all providers are configured and healthy (no health, ledger or request context).
- Workers AI models that Cloudflare deprecated are now `retired` in the catalog and are no longer auto-routed: Llama 3.1 8B / 70B, Llama 3 8B, Llama 2 7B int8, Phi-2 and Mistral 7B v0.1 (2026-05-30), OpenChat 3.5, TinyLlama and the four Qwen 1.5 models (2025-10-01). The adapter still accepts them by name. Their `MODELS` constants are marked `@deprecated`.
- `gpt-4`, `gpt-4-turbo` and `gpt-3.5-turbo` (OpenAI shutdown 2026-10-23) and the invalid `gpt-3.5-turbo-16k` are `retired` in the catalog and no longer auto-routed. The adapter still accepts them by name.
- `gpt-4o-mini` stays the OpenAI default. `getRoutingInfo()` reports its 2027-01-14 shutdown in `deprecationWarning`; response metadata does not, because the model is still `active`.
- Claude Opus 4.6, Sonnet 4.6 and Haiku 4.5 stay the Anthropic defaults; their descriptions note that Anthropic lists them as legacy.
- Routing changes from the corrected data:
  - Cloudflare long-context requests (and `getProviderDefaultModel('cloudflare', ...)` for long requests) now pick `@cf/zai-org/glm-5.3-flash` instead of `@cf/deepseek-ai/deepseek-v4-flash-0731`, because DeepSeek V4 Flash's context window was corrected from 1.31M to 1.05M tokens and long-context scoring weighs context size.
  - `@cf/meta/llama-3.1-8b-instruct-fp8` and `@cf/ibm-granite/granite-4.0-h-micro` join the recommendation lists and fallback pools; neither ranks first for any use case.
  - OpenAI's fallback pool shrinks to `gpt-4o-mini` now that `gpt-4`, `gpt-4-turbo` and `gpt-3.5-turbo` are retired.
- OpenAI responses that name a dated snapshot are now priced by their alias. This includes the default `gpt-4o-mini`, whose responses name `gpt-4o-mini-2024-07-18` and were recorded at $0 cost in 1.22; ledgers, budgets and cost tracking will now show real spend for it.
- `@cf/qwen/qwen2.5-coder-32b-instruct` requests that include tools now throw a `ConfigurationError` before any call, because the catalog no longer claims function calling for it (see Fixed).
- OpenAI requests to reasoning models (GPT-5 and later, o-series) send `max_completion_tokens` instead of `max_tokens` and omit `temperature`. `max_completion_tokens` also covers reasoning tokens, so a small `maxTokens` can leave no room for the answer. Only requests that name one of these models are affected.
- Anthropic requests to Claude 5.x models omit `temperature` (non-default values return 400) and default to `max_tokens: 16000` when the request sets none, because these models think by default and thinking counts against `max_tokens`. Preflight cost estimates use the same default.
- Anthropic forced tool choice (`toolChoice: 'required'` or a named function) on Fable 5.1, Opus 5.5 and Sonnet 5.5 now throws a `ConfigurationError` before any API call; those models return 400 for it. Use `toolChoice: 'auto'`. Haiku 5.5 and earlier models still accept it.

### Fixed
- Anthropic JSON mode no longer sends an assistant prefill to Claude Opus 4.6, Sonnet 4.6 or the 5.x models, which reject prefill with a 400. This affected the 1.22 default for JSON requests (`claude-sonnet-4-6`). These models rely on the JSON system instruction; Haiku 4.5 still uses the prefill.
- Streaming JSON mode on models that are prefilled (Haiku 4.5) now restores the opening `{` on the first text chunk, as non-streaming responses already did.
- OpenAI cost was $0 when a response named a dated snapshot (for example `gpt-4o-mini-2024-07-18` or `gpt-5.5-2026-04-23`); IDs with a date suffix are now priced by their alias. Snapshot IDs without a date suffix (for example `gpt-3.5-turbo-0125`) are still not priced. Prompts over 272K tokens on the new 1M-context models are billed at 2x input and 1.5x output.
- Claude Opus 4.8 through the AI Gateway unified catalog no longer receives `temperature` or `top_p`, which Claude 4.7 and later reject.
- Workers AI context windows: Llama 3.3 70B FP8 Fast 24,000 (was 131,072), Llama 3.2 1B 60,000, Llama 3.2 3B 80,000, Qwen3 30B 32,768, Kimi K2.6 and K2.7 Code 262,144, DeepSeek V4 Flash 1,048,576 (was 1,310,720). Kimi K2.7 Code supports vision.
- `@cf/qwen/qwen2.5-coder-32b-instruct` no longer claims function calling; Cloudflare's model page does not list it.
- `deepseek/deepseek-v4-pro` and `anthropic/claude-opus-4.8` are priced from the AI Gateway unified catalog ($1.74/$3.48 and $5/$25 per million tokens) instead of $0, and `deepseek/deepseek-v4-pro` has a 131,072-token context.
- Anthropic cache reads use per-model rates (Fable 5.1 2.5%, Opus 5.5 and Sonnet 5.5 5% of input), and Haiku 5.5 prompts over 100K tokens, cache included, are billed at the 5x long-prompt rate.

### Known limitations
- Claude 5.x thinking blocks are not passed back with tool results, which Anthropic requires for multi-turn tool use. This is why the 5.x models are explicit-only. The adapter also sends `tool_result` blocks without `tool_use_id`, which likely breaks multi-turn tool use on every Claude model (#124).
- `gpt-6-luna` and `gpt-6.1-sol` are not supported yet (tool-calling restrictions on Chat Completions).
- The 16,000-token `max_tokens` default for Claude 5.x does not change the 30-second default `timeout`. It times the wait for response headers, which for a non-streaming request arrive when the response is complete. Long thinking responses from Fable 5.1 or Opus 5.5 can exceed it, and a timeout is retried (`maxRetries`, default 3), so one request can take about two minutes before fallback and each attempt may be billed. Set a larger `timeout` on the Anthropic provider config or use streaming.

## [1.22.1] — 2026-10-15

### Fixed
- Vendor model IDs and prices (#112, phase 1), checked against primary vendor docs on 2026-10-15:
  - Anthropic 4.6 models use their real dateless IDs (`claude-opus-4-6`, `claude-sonnet-4-6`), and Claude Opus 4 uses `claude-opus-4-20250514`. The invalid `-20250618` IDs earlier releases published are still accepted: adapters, catalog lookups, routing preflight, gateway plans, the factory (quota checks, hooks, cache keys) and `CreditLedger` spend and per-model budgets all translate them to the real ID. `MODELS.CLAUDE_OPUS_4_6`, `CLAUDE_SONNET_4_6` and `CLAUDE_OPUS_4` now hold the real IDs. Because `MODELS` is `as const`, their literal TypeScript types change; code that pins the old literal strings, or compares persisted values against `MODELS.*`, needs updating. The old values never worked against the Anthropic API.
  - Claude Opus 4.6 is priced at $5/$25 per million tokens (was $15/$75). Opus 4.6 and Sonnet 4.6 report their 1M-token context window (was 200K). Claude 3.5 Haiku is priced at $0.80/$4 (was $0.25/$1.25).
  - Anthropic usage cost now includes prompt-cache reads (0.1x input) and writes (1.25x for 5-minute, 2x for 1-hour). Streaming usage takes the latest cumulative counts from `message_delta` as well as `message_start`.
  - Claude models retired on the Claude API (Opus 4, Sonnet 4, 3.7 Sonnet, 3.5 Sonnet/Haiku, 3 Opus/Sonnet) are marked retired and no longer chosen by routing. Explicit requests still pass through.
  - Workers AI prices for Llama 3.1 8B and Llama 3 8B ($0.282/$0.827 per million) and Mistral 7B v0.1 ($0.110/$0.190) replace placeholders that were up to 8,270x too low. Workers AI models not on Cloudflare's pricing page are labelled unverified.
  - `gpt-4`, `gpt-4-turbo` and `gpt-3.5-turbo` carry OpenAI's 2026-10-23 shutdown date. The unsupported "gpt-4o retired 2026-04-03" claim is removed.
  - Cerebras prices are labelled unverified placeholders, since Cerebras publishes no per-token prices.

## [1.22.0] — 2026-10-15

### Added
- Managed streaming: `generateManagedResponseStream()` exposes terminal outcome, emitted character count and settled usage. Its completion promise can be passed to `ctx.waitUntil()`.
- Client-local resilience state (#111, compatible phase): use `stateScope: 'client'` or share an explicit `ResilienceContext` across clients and direct adapters.
- Explicit `normalizeCanonicalRequest()` and `normalizeLegacyRequest()` boundaries preserve identity without inferring an ambiguous request shape (#113, first phase).
- `llm.getRoutingInfo(request)` / `LLMProviderFactory.getRoutingInfo(request)` (new): a preflight snapshot from the client's own dispatch planner and admission state. Shared model IDs resolve against configured hosts. Throws the new `NoRouteError` (code `NO_ROUTE`, a `ConfigurationError`) when no configured provider can serve the request.
- Exported types `ManagedTextStream` and `StreamCompletion`; `RequestEndEvent.outcome` (`'success' | 'error' | 'cancelled'`).
- `responseCacheNamespace` factory option to separate factory response-cache keys per application or policy revision.
- Per-provider `enableCircuitBreaker` on `ProviderConfig`; `stateScope` and `resilienceContext` on `fromEnv` overrides.
- `CircuitBreaker.beginExecution()` for callers that settle an execution later (used by streaming health).
- `CacheObservability.factory.usageKind` (`'historical'` on hits) and `currentChargeUsd` (0 on hits).
- `streamBodyTimeout` provider option: opt-in total deadline for a streaming response, including its body.
- `GatewayRoutePlan.executable` (optional field, always set by `getGatewayRoutePlan()`).
- Factory `onCache` emits a `bypass` event when the response cache is skipped, including when a request identity cannot be hashed (for example a `Date` in `metadata`).

### Changed
- Factory response-cache keys are now versioned (v2), so entries written by 1.21 are not reused after upgrading. `cache.strategy: 'off'` and `'provider-prefix'` now also bypass the factory response cache.
- Legacy request normalization joins every system message with blank lines (previously only the first was kept) unless `systemPrompt` is set.
- Local quota-hook denials throw `QuotaDeniedError`, a subclass of `QuotaExceededError` with the same `QUOTA_EXCEEDED` code, so existing checks keep matching. Denials no longer mark the provider exhausted or trigger fallback.
- Catalog `getRoutingInfo()` prefers a configured host for shared model IDs, but still returns a result (the catalog host) when no configured provider matches.
- Streaming `onRequestEnd` is no longer success-only. Once output has started it fires on success, error and cancellation, with `outcome` and `finishReason` set to `'error'` or `'cancelled'` for failures, including plain `generateResponseStream()` calls. A provider that fails before any output emits `onRequestEnd` (`outcome: 'error'`) only if it reported real usage; otherwise only `onRequestError` fires. With fallback, one logical request can therefore produce one `onRequestEnd` per failed provider that reported usage, plus one for the provider that served it. Filter on `outcome === 'success'` to count successes, and use `onRequestError` to count failures.
- Factory streams are now demand-driven. 1.21 read the whole upstream stream as soon as it opened, so cost, quota and `onRequestEnd` were recorded even if the caller never read it. A stream that is dropped without being read to the end or cancelled is now never settled or accounted. Read it to completion or call `cancel()`, and use `generateManagedResponseStream()` with `ctx.waitUntil(completion)` where accounting must complete.
- An explicit factory `enableCircuitBreaker: false` now also turns off the adapters' own breakers (1.21 left them running). A per-provider `enableCircuitBreaker` takes precedence over the factory value; leaving both unset keeps 1.21 behavior.
- Breakers no longer count caller or account errors as provider-health failures: authentication, invalid request, model not found, token limit, content policy, configuration, quota, and tool-loop abort/limit errors.

### Documentation
- Updated public API reference, cache-layer policy, gateway diagnostic limitations, managed stream accounting and client-state/retry semantics. Clarified that KV snapshots and ledger monetary budgets do not provide atomic admission.
- Added [the issue sweep checkpoint](docs/maintenance/issue-sweep.md) with implementation/remaining scope, validation evidence, release implications and GitHub progress-comment links. Historical issue exports are labeled separately.

### Fixed
- Lifecycle hooks cannot replay requests (#116): the factory and directly constructed adapters now route every hook through a guard, so a throwing or rejecting `onRequestEnd` (or any other hook) no longer triggers fallback to a second provider after a successful vendor call, usage/quota recording still runs, and async hooks cannot raise unhandled rejections. Each failing hook method is logged once through the configured `logger`.
- `composeHooks` contains async rejections and now calls each handler with its implementation as `this`. Class-method handlers previously ran with `this` undefined and failed silently; they now run. Handlers are still captured when composing.
- Adapters built by the factory (for example from `getProvider()`) and adapters given `hooks` now hold a guarded view of the caller's hooks object rather than the object itself. It exposes the same methods, resolved at call time, forwards writes, deletes and the prototype to the caller's object, and cannot itself be frozen (freeze the caller's object instead).
- Streaming transport/lifecycle (#110): all adapters share incremental byte SSE framing, honor downstream demand and cancellation, settle partial usage on error, and apply a body deadline. HTTP cancellation aborts pending fetches. Factory accounting is awaited and exposed on every terminal path; streaming health now updates breakers at completion.
- Breaker policy (#111): disabled breakers bypass adapter execution; rejected calls cannot indefinitely postpone recovery; caller, authentication, local policy and account-quota errors do not degrade provider service health.
- Tenant-safe factory response caching (#108): versioned SHA-256 identities include semantic inputs, tenant, namespace, provider options, and routing policy. Cache bypass strategies are honored, invalid entries are ignored, and hits identify historical usage and check current quota policy.
- Local quota denial (#109, first patch): `QuotaDeniedError` terminates regular, streaming, and image requests without exhausting a provider or applying fallback rules. Atomic spend reservations remain future work.
- Published JavaScript sourcemaps (#94) embed original TypeScript source via `inlineSources`.

## [1.21.0] — 2026-09-01

### Added
- **Cloudflare Workers AI August model refresh** — added hosted model support for `@cf/zai-org/glm-5.3`, `@cf/zai-org/glm-5.3-flash`, `@cf/deepseek-ai/deepseek-v4-flash-0731`, `@cf/deepseek-ai/deepseek-v4-pro-0813`, and `@cf/qwen/qwen3.8-27b`. The existing unified-catalog `deepseek/deepseek-v4-pro` entry remains available.
- **Provider-agnostic tool constraints** — `LLMRequest.toolChoice` now supports `'auto'`, `'none'`, `'required'`, and a specific named function. Required mode survives canonical request conversion; OpenAI-compatible providers and Workers AI receive the standard wire value, while Anthropic receives its native `any`/named-tool representation. Invalid named constraints fail before inference.

### Changed
- **Cloudflare model routing metadata** — added current context windows, token pricing, streaming/tool/batch flags, vision support for GLM-5.3 Flash and Qwen 3.8 27B, and routing scores for the new hosted models.
- **Vision-model guidance** — Cloudflare image-input errors now recommend the newly supported GLM-5.3 Flash and Qwen 3.8 27B models.

### Fixed
- **Cloudflare native multi-turn tool loops (#106)** — Workers AI continuation history is serialized as string-only assistant selections and user tool-result messages, avoiding binding error 5006 from OpenAI-style `content: null`, `tool_calls`, and `tool_call_id` history. `generateResponseWithTools()` now works through the Cloudflare binding without downstream continuation workarounds.
- **Hallucinated tool execution** — managed loops no longer invoke tool names outside the supplied schema; the unavailable-tool error is returned to the model so it can recover on the next turn.
- **Workers AI pricing audit (#102)** — corrected metered rates for 16 existing models and documented the catalog contract as USD per 1,000 tokens. The values are converted into the library's established units so cost estimates do not introduce a second 1000× scaling error.

## [1.20.1] — 2026-08-30

### Fixed
- **Cloudflare Qwen structured responses (#104)** — `CloudflareProvider` now accepts recursively validated native JSON values in Workers AI's `response` field and serializes object/array output to normalized text. This fixes schema-drift failures from `@cf/qwen/qwen2.5-coder-32b-instruct` when JSON output is returned as an object instead of a string.

## [1.20.0] — 2026-08-25

### Added
- **Image-analysis COGS observability** — `ObservabilityHooks.onImageAnalysisAttempt` emits one sanitized event for every physical provider attempt, including retries and fallbacks. `onImageAnalysisComplete` emits the terminal aggregate. Events include resolved provider/model, token and cost provenance, decoded image bytes, latency, retry/fallback state, and sanitized error classification.
- **Usage provenance** — `TokenUsage.costProvenance` distinguishes provider-reported charges, catalog estimates, and unknown cost; `tokenProvenance` distinguishes provider counts from local estimates.

### Changed
- **Worker-safe root import** — `LatencyHistogram` is now a dependency-free TypeScript implementation. Importing `@stackbilt/llm-providers` no longer eagerly resolves `@stackbilt/wasm-core` or a WASM binary.

## [1.19.0] — 2026-06-23

### Added
- **First-class `cfGateway` config (#97)** — All five HTTP providers (`OpenAIConfig`, `AnthropicConfig`, `CerebrasConfig`, `GroqConfig`, `NvidiaConfig`) accept `cfGateway?: { accountId, gatewayId }`.
  - When set (and no explicit `baseUrl` override), the provider derives its base URL as `https://gateway.ai.cloudflare.com/v1/{accountId}/{gatewayId}/{suffix}` — suffixes: `openai/v1`, `anthropic`, `cerebras/v1`, `groq/openai/v1`, `nvidia-nim/v1`.
  - `cf-aig-cache-ttl`, `cf-aig-cache-key`, and `cf-aig-skip-cache` headers are injected per-call from `LLMRequest.gatewayMetadata` (each header only when its field is set).
  - An explicit `baseUrl` always wins and suppresses gateway header injection.
  - Empty `accountId` or `gatewayId` throws `CfGatewayInvalidConfigError` (`CF_GATEWAY_INVALID_CONFIG`) synchronously in the constructor.
- **`GatewayMetadata.skipCache?: boolean`** — new field; maps to `cf-aig-skip-cache` when `cfGateway` is active.
- **`CfGatewayConfig`** — exported type for the `cfGateway` option shape.

## [1.18.0] — 2026-06-19

### Added
- **Reasoning response contract (#95)** — `LLMResponse.reasoning?: string` and `CanonicalLLMResponse.reasoning?: string` carry provider-exposed thinking traces separately from `message`. Cloudflare, Cerebras, Anthropic, Groq, and OpenAI-compatible providers now extract reasoning into this field rather than discarding it or bleeding it into `message`. Shared `extractThinkBlocks()` / `joinReasoning()` helpers in `utils/reasoning.ts` handle `<think>...</think>` block extraction and multi-field joins. The `reasoning_content → message` fallback in the Cloudflare provider (which caused glm-5.2 reasoning traces to appear as message content) is fixed.
- **Cache observability contract (#83)** — `LLMResponse.cache` and `ObservabilityHooks.onCache` expose normalized provider-prefix, AI Gateway response-cache, and factory response-cache state without forcing consumers to parse provider-specific payloads. `RequestEndEvent.cache` carries the same shape for request lifecycle logging.
- **Cold/warm cache canary guidance** — README now documents separate Workers AI prefix-cache and AI Gateway exact-response-cache canaries, including stable-prefix prompt structure for coding-agent workloads.

## [1.17.2] — 2026-06-17

### Fixed
- **`@cf/zai-org/glm-5.2` added to Cloudflare provider allowlist** — model was in `model-catalog.ts` but missing from the `cloudflare.ts` provider `models[]` array and `getModelCapabilities()`, causing `ModelNotFoundError` on every call. 262K ctx, tool calling, $0.0014/$0.0044 per MT input/output.

## [1.17.1] — 2026-06-17

Remove `anthropic/claude-opus-4.8` from standard routing tags.

### Fixed
- **`anthropic/claude-opus-4.8` removed from `HIGH_PERFORMANCE` use case** — this is a CF-managed third-party model requiring external Anthropic billing via the Cloudflare dashboard, not a native Workers AI model. Removing `HIGH_PERFORMANCE` prevents it from winning auto-routing and being invoked unexpectedly. The model remains catalogued and reachable by explicit model name. `HIGH_PERFORMANCE` on `cloudflare` now correctly routes to `@cf/openai/gpt-oss-120b` (quality:6, native, free inference tier).

## [1.17.0] — 2026-06-17

Quality score scale extended and recalibrated; new CF Workers AI models added.

### Added
- **`@cf/zai-org/glm-5.2`** (active) — Z.ai flagship agentic coding model; 262K context, direct-response (not CoT), function calling. `HIGH_PERFORMANCE`, `TOOL_CALLING`, `LONG_CONTEXT`. Quality 6, speed 4, cost 3 ($1.40/$4.40 per 1M)
- **`@cf/moonshotai/kimi-k2.5`** (retired, EOL 2026-05-30) — predecessor to K2.6; 256K ctx, vision + tool calling. Catalogued for reference; excluded from routing
- **`@cf/google/gemma-3-12b-it`** (retired, EOL 2026-05-30) — Google 12B multimodal, 140+ languages. Catalogued for reference; excluded from routing

### Changed
- **Quality score scale extended from 1–5 to 1–7** — added documented tiers: 7 = true frontier, 6 = near-frontier MoE, 5 = strong large/MoE. Previous max-5 scale had no headroom to rank near-frontier MoE models above strong 70B dense models. A scale comment block is included in `model-catalog.ts` for future contributors
- **Anthropic models recalibrated**: `claude-opus-4.6`, `claude-opus-4`, `anthropic/claude-opus-4.8` (CF): 5 → 7; `claude-sonnet-4-6`: 5 → 6
- **CF models recalibrated**: `@cf/openai/gpt-oss-120b`: 5 → 6 (description corrected — this is OpenAI open-weight 117B/5.1B-active MoE ≈ o4-mini, not Phi-4); `kimi-k2.6`: 5 → 6; `kimi-k2.7-code`: 5 → 6; `deepseek-v4-pro`: 5 → 6; `glm-4.7-flash`: 4 → 5; `llama-4-scout`: 5 → 4; `mistral-small-3.1-24b`: 4 → 3
- **Cerebras models recalibrated**: `zai-glm-4.7` (full GLM-4.7): 5 → 6; `openai/gpt-oss-120b`: 4 → 6 (was inconsistent with CF entry for same model)
- **Routing effect**: `gpt-oss-120b` now correctly outscores `llama-3.3-70b` for `HIGH_PERFORMANCE` and `TOOL_CALLING` tasks where quality weight is dominant

### Fixed
- `@cf/openai/gpt-oss-120b` description was misleading (implied Phi-4). Now correctly documents it as OpenAI's open-weight 117B/5.1B-active MoE

## [1.16.0] — 2026-06-13

Full Cloudflare Workers AI model integration: 4 new models, Anthropic-via-CF response format, `thinkingModel` routing guard.

### Added
- **`@cf/nvidia/nemotron-3-120b-a12b`** — NVIDIA hybrid MoE 120B, 256K context, parallel function calling; tagged `HIGH_PERFORMANCE`, `TOOL_CALLING`, `LONG_CONTEXT`
- **`@cf/deepseek-ai/deepseek-r1-distill-qwen-32b`** — DeepSeek-R1 distilled reasoning model, 80K context; tagged `RESEARCH`, `thinkingModel: true`
- **`@cf/qwen/qwq-32b`** — QwQ native thinking/reasoning model, 24K context; tagged `RESEARCH`, `thinkingModel: true`
- **`anthropic/claude-opus-4.8`** — Cloudflare-managed Anthropic Claude Opus 4.8, 1M context frontier model; tagged `HIGH_PERFORMANCE`, `LONG_CONTEXT`. Uses Anthropic message format via the CF binding (system as top-level field, Anthropic `content[]` + `stop_reason` response shape)
- **`ModelCapabilities.thinkingModel?: boolean`** — new optional flag on `ModelCapabilities` that marks models outputting chain-of-thought reasoning traces. Routers and routing consumers should filter these out for direct-response use cases
- **Thinking model routing guard** — `rankModels()` now filters any `thinkingModel: true` catalog entry out of all use-case pools except `RESEARCH`. This prevents reasoning models from winning `COST_EFFECTIVE`/`BALANCED`/`TOOL_CALLING` routes where callers expect clean direct responses
- **Anthropic-via-CF response normalizer** — `CloudflareProvider` now recognizes the Anthropic `content[]: [{type, text}]` response shape and `stop_reason` finish reason from Cloudflare-managed third-party models, normalizing them through the same `LLMResponse` contract as all other Workers AI models

### Fixed
- **`@cf/zai-org/glm-4.7-flash` catalog use cases** — demoted from `LONG_CONTEXT` to `RESEARCH` and marked `thinkingModel: true`, completing the fix started in v1.15.0. The model is now fully excluded from non-RESEARCH routing pools rather than just deprioritized

## [1.15.0] — 2026-06-12

Expand Cloudflare Workers AI model catalog with 8 new models and fix glm-4.7-flash misclassification.

### Added
- **8 new Cloudflare Workers AI models** in `model-catalog.ts` and `cloudflare.ts`:
  - `@cf/meta/llama-3.3-70b-instruct-fp8-fast` — primary `COST_EFFECTIVE`/`BALANCED`/`HIGH_PERFORMANCE`/`TOOL_CALLING` choice; fast FP8 inference with full tool calling
  - `@cf/openai/gpt-oss-20b` — `COST_EFFECTIVE`/`TOOL_CALLING`; OpenAI-compatible 20B model
  - `@cf/qwen/qwen2.5-coder-32b-instruct` — `COST_EFFECTIVE`/`BALANCED`/`TOOL_CALLING`; code-specialized 32B
  - `@cf/mistralai/mistral-small-3.1-24b-instruct` — `BALANCED`/`TOOL_CALLING`; vision-capable 24B
  - `@cf/qwen/qwen3-30b-a3b-fp8` — `BALANCED`/`HIGH_PERFORMANCE`; Qwen3 MoE 30B FP8
  - `@cf/meta/llama-3.2-1b-instruct` — `COST_EFFECTIVE`; ultra-fast 1B for simple classification
  - `@cf/meta/llama-3.2-3b-instruct` — `COST_EFFECTIVE`; 3B for lightweight tasks
  - `@cf/moonshotai/kimi-k2.7-code` — `BALANCED`/`TOOL_CALLING`; code-specialized Kimi K2

### Fixed
- **`@cf/zai-org/glm-4.7-flash` misclassification** (issue #93) — demoted from `COST_EFFECTIVE` to `LONG_CONTEXT` only; this is a chain-of-thought/thinking model that outputs reasoning traces unsuitable for direct-response routing

## [1.14.5] — 2026-06-10

Patch error-classification fix for Cloudflare bad-input failures (issue #91).

### Fixed
- **Cloudflare `InvalidRequestError` wrapping** — `CloudflareProvider` now catches Workers AI `AiError: Bad input` responses (CF schema validation failures) and re-throws them as `InvalidRequestError` instead of propagating the raw `AiError`. This lets callers and gateways distinguish non-retryable bad-input failures from transient infrastructure errors without parsing raw message strings.

## [1.14.4] — 2026-06-10

Patch compatibility fix for Cloudflare local gateway streaming.

### Fixed
- **Cloudflare JSON-to-stream normalization** — `CloudflareProvider.streamResponse()` now normalizes non-streaming chat-completion JSON responses through the same parser used by `generateResponse()`. This supports local gateway shims that request JSON from Cloudflare and synthesize Claude/Codex client streams.

## [1.14.3] — 2026-06-10

Patch compatibility fix for Cloudflare reasoning model responses.

### Fixed
- **Cloudflare reasoning-only content** — `CloudflareProvider` now normalizes `choices[0].message.reasoning_content` when Cloudflare returns `message.content: null`, preventing Kimi/other reasoning models from surfacing as empty successful outputs when the response is truncated before final content.

## [1.14.2] — 2026-06-09

Workers AI catalog expansion for Cloudflare credit-backed gateway routing.

### Added
- **Cloudflare Kimi K2.6** — adds `@cf/moonshotai/kimi-k2.6` as an active Workers AI catalog entry with long context, tool calling, vision, and structured-agent workload metadata.
- **Cloudflare GLM-4.7-Flash** — adds `@cf/zai-org/glm-4.7-flash` as an active fast/balanced Workers AI catalog entry with long context and tool-calling metadata.
- **Cloudflare DeepSeek V4 Pro** — adds the dashboard model slug `deepseek/deepseek-v4-pro` as an active high-performance Workers AI catalog entry for reasoning and coding routes.

## [1.14.1] — 2026-06-07

Patch compatibility fix for Cerebras OpenAI-compatible tool-call responses.

### Fixed
- **Cerebras omitted tool-call content** — `CerebrasProvider` now accepts assistant tool-call responses that omit `message.content`, normalizing text content to an empty string while preserving valid `toolCalls`. This matches the tolerance already used for Groq and Cloudflare OpenAI-compatible adapters.

## [1.14.0] — 2026-06-07

Gateway route-planning surface from issue #87. Additive only.

### Added
- **Worker gateway route plan export** — `getGatewayRoutePlan()` packages canonical normalization, catalog routing, cache hints, capability checks, degradations, and warnings into one Worker-friendly object for use behind OpenAI-compatible, Ollama-style, or Anthropic-compatible API routers.
- **Route plan types** — `GatewayRoutePlan`, `GatewayRouteRequirements`, `GatewayRouteCapabilityReport`, and `GatewayRouteCachePlan` describe the route-plan shape (storage-agnostic; consumers map `plan.cache` onto their own KV/Cache API/D1/R2 implementation).
- **LoRA degradation reporting** — when a request carries `lora` and routing selects a non-Cloudflare provider, the plan reports a `stripped` degradation and warns that Cloudflare adapter ids are forwarded to Workers AI without validation.
- **Route plan tests** — `src/__tests__/gateway-routing.test.ts` covers canonical→plan mapping, cache-hint handling, LoRA-on/off-Cloudflare paths, and built-in tool capability mismatches.

## [1.13.1] — 2026-06-06

Patch fix for Groq tool-call-only responses from issue #86.

### Fixed
- **Groq omitted tool-call content** — `GroqProvider` now accepts assistant responses that omit `message.content` when `message.tool_calls` is present, normalizing the assistant text to empty string while preserving `finishReason: "tool_calls"` and populated `toolCalls`.

## [1.13.0] — 2026-06-06

Cloudflare Workers AI cache binding support from issue #84. Additive only.

### Added
- **Cloudflare Workers AI cache run options** — `CloudflareProvider` now translates `CacheHints.sessionId` into Workers AI binding `extraHeaders['x-session-affinity']` for `provider-prefix` / `both` cache strategies, including streaming and raw vision calls.
- **Cloudflare AI Gateway binding config** — `CloudflareConfig.gateway` exposes typed Workers AI binding Gateway options and merges request cache metadata (`GatewayMetadata.cacheKey`, `cacheTtl`, and custom metadata) into the third `env.AI.run()` argument.
- **Workers AI cached token usage** — Cloudflare usage parsing now normalizes cached input token counts into `TokenUsage.cachedInputTokens` when Workers AI returns them.

## [1.12.0] — 2026-06-05

Canonical provider contract hardening from issue #81 / PR #82. Additive only.

### Added
- **Canonical request/response contract exports** — new `CanonicalLLMRequest`, `CanonicalLLMResponse`, and related canonical types provide a provider-neutral boundary for gateways and coding-agent orchestrators.
- **Canonical normalizers** — `normalizeLLMRequest()` maps compatibility `LLMRequest` fields such as `response_format`, `toolChoice`, `images`, `lora`, `topP`, `frequencyPenalty`, `reasoning`, and `prediction` into the canonical shape; `canonicalToLLMRequest()` converts canonical requests back into existing adapter input while providers migrate internally.
- **Canonical response routing metadata helper** — `normalizeLLMResponse()` returns a stable response shape with selected provider/model, fallback chain, capability degradation, normalized error, and provider-extra metadata slots.
- **Canonical contract tests** — one canonical fixture now exercises OpenAI-compatible, Anthropic-compatible, Groq/Cerebras, NVIDIA, and Cloudflare adapter preparation paths without live API calls.
- **Gateway boundary documentation** — README now documents `client protocol -> gateway adapter -> CanonicalLLMRequest -> llm-providers -> vendor API`.

## [1.11.0] — 2026-05-31

Reliability and gateway-routing hardening. Additive APIs plus bug fixes from issues #61, #62, #63, #64, #65, and #67.

### Added
- **Generated `VERSION` export** — `VERSION` now comes from `src/version.ts`, generated by `scripts/sync-version.mjs` from `package.json#version`. Build, test, watch, coverage, prepare, and prepublish paths run the sync step, and package smoke verifies installed CJS and ESM consumers see the published version.
- **Streaming usage reconciliation** — streaming responses now attach final token usage metadata and the factory records it to cost tracking, quota hooks, and request-end hooks after the stream drains. OpenAI, Groq, Cerebras, and NVIDIA request `stream_options.include_usage`; Anthropic parses `message_start` / `message_delta`; Cloudflare uses Workers AI usage when present and falls back to non-zero estimates from streamed content.
- **Reliability state persistence** — `CircuitBreaker`, `CircuitBreakerManager`, and `ExhaustionRegistry` now expose snapshot/serialize/restore/deserialize APIs for KV, D1, Redis, Durable Objects, or other external stores. README shows a Cloudflare Workers KV pattern for circuit breaker, exhaustion, and `CreditLedger` state.
- **Workload-aware model defaults** — `ModelWorkloadClass`, `ModelPreferenceMap`, `normalizeModelWorkload()`, `getRecommendedModelForWorkload()`, and `getProviderDefaultModelForWorkload()` let gateways request provider-tuned defaults for workload classes such as `summary`, `planning`, `code_draft`, `long_context`, and `tool_loop`.
- **Provider-agnostic cache write metric** — `TokenUsage.cacheWriteInputTokens` aliases Anthropic `cache_creation_input_tokens` so gateways can report cache writes without provider-specific parsing.

### Fixed
- **Vision requests on non-vision providers** — Cerebras, Groq, and NVIDIA now explicitly advertise `supportsVision = false`; the base provider rejects image inputs when `supportsVision !== true`; the factory skips vision-incapable providers and throws when no configured provider supports images.
- **Anthropic URL images** — Anthropic URL image inputs now throw `ConfigurationError` instead of being converted to lossy placeholder text. Callers should send base64 image bytes or route URL-based vision to an OpenAI-compatible provider.

## [1.10.0] — 2026-05-29

Groq built-in tools (issue #69). Additive only.

### Added
- **`LLMRequest.builtInTools`** — optional `Array<{ type: BuiltInToolType }>` requesting server-side tools (web search, code interpreter, etc.). Normalized identifiers: `web_search`, `visit_website`, `browser_automation`, `code_interpreter`, `wolfram_alpha`. Ignored by providers/models that don't advertise `supportsBuiltInTools`.
- **`BuiltInTool`, `BuiltInToolType`, `BuiltInToolResult` types** — exported from package root. `BuiltInToolResult` mirrors Groq's `executed_tools[]` (`{ type, name?, arguments?, results: [{ title, url, content, score }] }`); `type` is provider-native and open-ended.
- **`ModelCapabilities.supportsBuiltInTools`** — per-model list of built-in tools a (model, provider) pair advertises; drives capability-aware routing and boundary gating.
- **`modelSupportsBuiltInTools(model, provider, tool?)`** — catalog accessor; the single source of truth for built-in-tool gating.
- **`groq/compound` + `groq/compound-mini` catalog entries** — Groq Compound systems (all five built-in tools), tagged `RESEARCH`-only so they stay out of generic recommendation pools (selecting a Compound model can incur per-search surcharges). `MODELS.GROQ_COMPOUND` / `MODELS.GROQ_COMPOUND_MINI` exported.
- **`RESEARCH` `ModelRecommendationUseCase`** — new use case with `scoreUseCase` weights and a `MODEL_RECOMMENDATIONS.RESEARCH` list; honored by `factory.resolveUseCase()` via `metadata.useCase`. Not inferred from request shape (opt-in only).
- **Capability-aware built-in-tools routing** — `openai/gpt-oss-120b` is hosted by both Cerebras and Groq; a `builtInTools` request is steered to Groq (the capable host) while plain requests keep the prior default. Resolves the catalog collision via `getProvidersForCatalogModel`.
- **Groq built-in-tools request fork + boundary gating** — Compound systems send tools on `compound_custom.tools.enabled_tools` (identifiers verbatim); `openai/gpt-oss-120b` sends OpenAI-style `tools: [{ type }]` with `web_search` → `browser_search` translation, merged alongside function tools. Unsupported `(model, tool)` pairs throw `ConfigurationError` naming the capable models.
- **Groq built-in tool result parsing** — `message.executed_tools[]` is parsed into `LLMResponse.metadata.builtInToolResults` (`Array<{ type, name?, arguments?, results: [{ title, url, content, score }] }>`). Only executions carrying a non-empty `search_results.results` surface; non-search runs (e.g. `code_interpreter`) are omitted, and the field is absent when no search ran. The model's internal reasoning surfaces on `metadata.reasoning` when present. `GROQ_RESPONSE_SCHEMA` extended with an optional, shallow `executed_tools` entry (validates `type` only — citation sub-fields are intentionally unguarded to avoid false `SchemaDriftError` fallback on a single sampled shape).

### Notes
- Built-in tool surcharges are billed by the provider and are **not** attributed per-call in `TokenUsage`; use `CreditLedger` for accounting.
- Streaming with `builtInTools` runs the search server-side but emits content deltas only — structured `metadata.builtInToolResults` / `metadata.reasoning` are available on non-streaming `generateResponse` only.

## [1.9.0] — 2026-05-22

### Added
- **`getRoutingInfo(request, providers?, context?)`** — pre-flight routing snapshot for gateways and agent orchestrators. Call once at ingress to get `{ useCase, provider, model, catalogEntry, estimatedInputTokens, requiresTools, requiresVision, requestsStreaming, modelLifecycle, deprecationWarning }` without dispatching the request. Export from package root.
- **`RoutingInfo` type** — interface for the above snapshot.
- **`metadata.useCase` passthrough** — set `request.metadata.useCase` to a `ModelRecommendationUseCase` value (e.g. `'TOOL_CALLING'`) and the factory's `resolveUseCase()` will honor it directly, bypassing inference. Pair with `getRoutingInfo()` to classify once at the gateway layer and let the catalog engine drive dispatch from there.
- **`ToolLoopAbortSignal` type** — `{ abort: true; reason?: string }`. Return this from the `onIteration` callback in `generateResponseWithTools` to stop the tool loop immediately and throw `ToolLoopAbortedError`. Void-returning callbacks are unaffected.
- **Response deprecation annotation** — `generateResponse()` attaches `metadata.llmProvidersDeprecationWarning` to any response whose model is on `compatibility` or `retired` lifecycle, or whose catalog description contains a deprecation date. Cerebras models deprecating 2026-05-27 will surface warnings on every response starting now.

### Fixed
- **`VERSION` constant** — was hardcoded `'0.1.0'` since v1.0.0; corrected to track the actual package version (`'1.9.0'`).

## [1.8.0] — 2026-05-22

### Added
- **NVIDIA NIM provider** — `NvidiaProvider` adds nine NVIDIA-hosted models behind the same `LLMProvider` interface: `meta/llama-3.3-70b-instruct`, `meta/llama-4-maverick-17b-128e-instruct` (1M context), `nvidia/llama-3.1-nemotron-70b-instruct`, `nvidia/llama-3.3-nemotron-super-49b-v1`, `nvidia/llama-3.1-nemotron-ultra-253b-v1`, `meta/llama-3.1-70b-instruct`, `mistralai/mistral-large-2-instruct`, `deepseek-ai/deepseek-v4-flash`, and `deepseek-ai/deepseek-v4-pro`.
- **`NvidiaConfig` type** — provider config interface exported from package root; identical shape to `GroqConfig` / `CerebrasConfig` (just `apiKey` + base `ProviderConfig` fields).
- **NVIDIA in `ProviderFactoryConfig`** — `nvidia?: NvidiaConfig` added; re-init on `updateConfig({ nvidia })` wired.
- **NVIDIA in `LLMProviders.fromEnv()`** — detects `NVIDIA_API_KEY` (`nvapi-…` prefix) automatically; included in the missing-key error message.
- **NVIDIA catalog entries** — nine entries in `MODEL_CATALOG` with lifecycle, use-case tags, and capability metadata. All `inputTokenCost`/`outputTokenCost` values are `0` — NIM dev-tier is credit-based and production pricing varies by deployment; use `CreditLedger` for budget accounting.
- **NVIDIA in `PROVIDER_FALLBACK_ORDER`** — inserted after Groq, before Anthropic.
- **`MODELS.NVIDIA_*` constants** — nine constants covering all catalog models.
- **Tool calling on NVIDIA NIM** — verified live: Meta Llama 3.1/3.3, Llama 4 Maverick, all Nemotron instruct models, and Mistral Large 2 confirmed tool-capable. DeepSeek V4 Flash/Pro marked `supportsTools: false` pending verification (returned 502 during probe; add to `TOOL_CAPABLE_MODELS` once confirmed).
- **NVIDIA schema drift detection** — `NVIDIA_RESPONSE_SCHEMA` validated on every response. Handles NVIDIA-specific response differences: `tool_calls` always present as `[]` when unused (not absent); `prompt_tokens_details` may be `null`.
- **NVIDIA golden fixture** — `src/__tests__/fixtures/response-shapes/nvidia.json` committed.
- **NVIDIA test suite** — 21 tests covering constructor, generateResponse, streaming, tool call extraction, empty `tool_calls: []` handling, null `prompt_tokens_details` handling, health check, and balance reporting.

## [1.7.0] — 2026-05-22

### Added
- **Cerebras reasoning forwarding** — `LLMRequest.reasoning.effort`, `reasoning.format`, and `reasoning.clearThinking` are translated to `reasoning_effort`, `reasoning_format`, and `clear_thinking` on Cerebras requests. `clearThinking: false` preserves GLM-4.7 reasoning state across turns, improving prompt cache hit rates in agentic loops.
- **Cerebras predicted outputs** — `LLMRequest.prediction` forwards to the Cerebras `prediction` field (`gpt-oss-120b`, `zai-glm-4.7`). Combining `prediction` with `tools` throws `ConfigurationError` at the boundary before any network call.
- **Cerebras `json_schema` structured outputs** — `response_format: { type: 'json_schema', json_schema: { name, schema, strict? } }` is forwarded natively to the Cerebras API. The existing `json_object` system-prompt-injection path is unchanged.
- **Cerebras prompt cache key forwarding** — `LLMRequest.cache.key` is forwarded as `prompt_cache_key` to Cerebras (128-token block caching, 5m–1h TTL).
- **`LLMRequest.reasoning` field** — provider-agnostic reasoning controls: `effort` (`low` | `medium` | `high` | `none`), `format` (`parsed` | `raw` | `hidden`), `clearThinking` (boolean). Currently translated only by Cerebras; other providers ignore the field.
- **`LLMRequest.prediction` field** — provider-agnostic predicted output hint for speculative decoding. Currently forwarded only by Cerebras.
- **`response_format` json_schema union** — `LLMRequest.response_format` now accepts `{ type: 'json_schema'; json_schema: { name, schema, strict? } }` in addition to the existing `json_object` / `text` variants.
- **`supportsPromptCache` on Cerebras catalog entries** — flagged on `gpt-oss-120b`, `zai-glm-4.7`, and `qwen-3-235b-a22b-instruct-2507`.

### Deprecated
- **Cerebras `llama-3.1-8b`** — moved to `compatibility` lifecycle. Cerebras end-of-life: 2026-05-27. Migrate to `openai/gpt-oss-120b` (best perf/cost) or `zai-glm-4.7` (reasoning/tools).
- **Cerebras `qwen-3-235b-a22b-instruct-2507`** — moved to `compatibility` lifecycle. Cerebras end-of-life: 2026-05-27. Migrate to `openai/gpt-oss-120b` or `zai-glm-4.7`.

### Retired
- **Cerebras `llama-3.3-70b`** — moved to `retired` lifecycle; model is no longer listed in Cerebras API. The string remains in `CerebrasProvider.models` for backward compatibility (additive-only policy) but the model catalog will not route new traffic to it.

### Fixed
- **Cerebras `zai-glm-4.7` context length** — corrected from `131000` to `131072` in both `getModelCapabilities()` and the model catalog.

## [1.6.5] — 2026-05-15

### Fixed
- **Published package ESM import resolution** — runtime source imports now use explicit `.js` relative specifiers so Node ESM consumers can resolve package internals after install. This fixes `ERR_MODULE_NOT_FOUND` failures when importing `@stackbilt/llm-providers` from installed tarballs.

### Added
- **Tarball consumer smoke test in CI and publish gates** — new `npm run test:package` packs the module, installs it into a clean temp project, and verifies both `require('@stackbilt/llm-providers')` and `import` entrypoints. This prevents regressions where tests pass in-repo but the published artifact is not installable.

## [1.6.2] — 2026-05-07

### Deprecated
- **`ImageProvider`, `ImageProviderConfig`, `IMAGE_MODELS`** — marked `@deprecated`. img-forge is the org's canonical image generation service; `ImageProvider` is a frozen snapshot of img-forge internals and will not track new models or providers. Use the img-forge API or MCP tools for image generation. Exports are retained for backward compatibility and will be removed in the next major version. `normalizeAiResponse` is not yet deprecated (under audit).

## [1.6.1] — 2026-05-06

### Added
- **Cerebras `openai/gpt-oss-120b`** — added to `CerebrasProvider.models`, `TOOL_CAPABLE_MODELS`, and the model catalog with `HIGH_PERFORMANCE | TOOL_CALLING | BALANCED` tiers, 128k context, and tool support

## [1.6.0] — 2026-04-27

### Added
- **SSE streaming schema validation (#41)** — all four providers (`AnthropicProvider`, `OpenAIProvider`, `GroqProvider`, `CerebrasProvider`) now surface malformed SSE frames as `SchemaDriftError` and fire `onSchemaDrift` instead of swallowing silently. Anthropic additionally validates `content_block_delta` event shape and `delta.text` type; future tool-streaming delta types are skipped via forward-compat discriminator. 26 new streaming tests via `describe.each`.
- **Schema drift canary (#39 Part 2)** — `src/utils/schema-canary.ts` ships three exported utilities:
  - `extractShape(obj)` — walks a raw response and returns a flat `path → JSON-type` map
  - `compareShapes(golden, live)` — diffs two shape maps into `{ added, removed, changed }`
  - `runCanaryCheck(provider, golden, liveResponse)` — one-shot canary returning a `CanaryReport`
  - Golden fixtures committed under `src/__tests__/fixtures/response-shapes/` for all five providers
  - All exports available at package root
- **Cache-aware routing (#52)** — provider-agnostic cache hints on `LLMRequest`:
  - New `CacheHints` type with `strategy`, `key`, `ttl`, `sessionId`, `cacheablePrefix` fields
  - `LLMRequest.cache?: CacheHints` — no-op for callers that don't set it
  - Anthropic: `strategy: 'provider-prefix' | 'both'` wraps the system prompt as a content-block array with `cache_control: { type: 'ephemeral' }` and marks the last tool definition as a breakpoint when `cacheablePrefix` is `'auto'` or `'tools'`
  - OpenAI, Groq, Cerebras: automatic caching with no request-side translation needed
  - Cloudflare: platform-level prefix caching via Workers AI binding
- **Cached token usage reporting (#52)** — all providers now extract provider-specific cached token counts into normalized `TokenUsage` fields:
  - `cachedInputTokens` — Groq, Cerebras, OpenAI automatic cache hits (`prompt_tokens_details.cached_tokens`)
  - `cacheReadInputTokens` — Anthropic `cache_read_input_tokens`
  - `cacheCreationInputTokens` — Anthropic `cache_creation_input_tokens`
  - `supportsPromptCache` flag added to `ModelCapabilities` and populated for all Anthropic models
- **Cloudflare LoRA / fine-tune forwarding (#51)** — `LLMRequest.lora?: string` is forwarded to the Workers AI binding, enabling adapter-based fine-tunes without wrapper code.
- **Factory-level streaming with fallback (#26)** — `LLMProviderFactory.generateResponseStream()` and `LLMProviders.generateResponseStream()` use the same provider-selection, circuit-breaker, and exhaustion-registry path as `generateResponse()`. Pre-stream HTTP errors fall over to the next provider before emitting the first chunk.
- **Tool-use loop helper (#28)** — `generateResponseWithTools(request, executor, opts?)` owns the `generateResponse → parse → execute → append → repeat` loop. Ships with `ToolLoopLimitError` (max iterations / cost cap) and `ToolLoopAbortedError` (AbortSignal). `ToolLoopOptions` supports `maxIterations`, `maxCostUSD`, `onIteration`, `abortSignal`.
- **Cloudflare AI Gateway metadata forwarding (#29)** — `GatewayMetadata` on `LLMRequest` (via `BaseProvider.getAIGatewayHeaders`) forwards `cf-aig-cache-key`, `cf-aig-cache-ttl`, and `cf-aig-metadata` headers only when `baseUrl` matches the Cloudflare AI Gateway pattern. Non-Gateway base URLs are unaffected.

### Fixed
- **`stop_sequence` schema drift false positive** — the Anthropic response schema declared `stop_sequence` as `type: 'string'` but the real API always returns `null` when no stop sequence triggers, causing `SchemaDriftError` on every normal response. Changed to `type: 'string-or-null'`. The `AnthropicResponse` internal interface and `formatResponse` null guard updated to match.
- **`AnthropicProvider.getProviderBalance()` invalid endpoint** — was calling `GET /v1/organizations/cost_report`, which is not a valid Anthropic API endpoint, returning HTTP errors in production. Now returns `status: 'unavailable', source: 'not_supported'` with a message directing users to the Admin API (like `GroqProvider` already did). (#25)
- **Inline `import('../types').TokenUsage` annotations** — cleaned up in `groq.ts`, `cerebras.ts`, `anthropic.ts`, and `openai.ts`; `TokenUsage` now lives in the existing `import type` block in each file.

## [1.5.1] — 2026-04-27

### Fixed
- **`analyzeImage()` silent empty response on Cloudflare** — `@cf/meta/llama-3.2-11b-vision-instruct` via the Workers AI binding requires a raw `{ image: number[], prompt, max_tokens }` input shape, not the OpenAI-compatible `messages/image_url` format. The chat path returns `choices[0].message.content === null` via the binding, causing `extractText()` to silently return `""`. The provider now detects this model and dispatches to the raw binding format, mapping the result's `{ response: string }` back through the existing normalisation path. Other vision models (`@cf/google/gemma-4-26b-a4b-it`, `@cf/meta/llama-4-scout-17b-16e-instruct`) continue using the chat format unchanged. Fixes #53.

## [1.5.0] — 2026-04-23

Bundles the unreleased 1.4.0 scope (model retirements, drift test) with envelope validation, env auto-discovery, and the declarative catalog into a single minor release. 1.4.0 was tagged in `package.json` but never published to npm; consumers upgrading from 1.3.0 receive all of the following.

### Added
- **Declarative model catalog** — new `src/model-catalog.ts` introduces a semantic catalog for provider/model metadata, recommendation use cases, lifecycle status, and runtime scoring.
- **Catalog tests** — coverage for retired-model exclusion, provider-health-aware ranking, and request-shape use-case inference.
- **Runtime recommendation API** — `LLMProviders#getRecommendedModel(request, useCase?)` exposes the same routing logic the factory uses internally.
- **Schema drift envelope validation** — `OpenAIProvider`, `GroqProvider`, and `CerebrasProvider` now validate `/chat/completions` response envelopes at the provider boundary, throwing `SchemaDriftError` on mismatch to route through the factory fallback chain and fire `onSchemaDrift` instead of corrupting downstream consumers silently. Anthropic envelope validation added in the same scope. Per-provider schema constants (not shared) — correlated drift across providers is a signal worth detecting.
- **`LLMProviders.fromEnv()` static factory** — auto-discovers providers from Cloudflare Workers `env` bindings (`AI`, `GROQ_API_KEY`, `CEREBRAS_API_KEY`, `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`) without manual wiring.
- **Model drift test** (`src/__tests__/model-drift.test.ts`) — asserts every provider's `models[]` array is symmetrically covered by its capabilities map. Prevents future retirement drift where a model is removed from one list but not the other. Runs across all 5 providers.

### Changed
- **Factory routing** — `LLMProviderFactory` now selects provider/model pairs from the model catalog instead of relying only on hardcoded provider ordering.
- **Health-aware dispatch** — recommendation and auto-routing now consider circuit-breaker state, including degraded and recovering providers, not just fully open breakers.
- **Budget-aware dispatch** — when a `CreditLedger` is attached, selection can demote providers under high utilization or near projected depletion.
- **Provider defaults** — OpenAI, Anthropic, Cloudflare, Cerebras, and Groq now resolve default models through the shared catalog instead of separate hardcoded fallbacks.
- **Cloudflare model recommendation** — `CloudflareProvider.getRecommendedModel()` now prefers modern active baselines such as Gemma 4 and GPT-OSS instead of legacy TinyLlama/Qwen heuristics.
- **Public recommendation exports** — `MODEL_RECOMMENDATIONS` and `getRecommendedModel()` now exclude retired recommendation targets such as `gpt-4o`, while preserving deprecated constants for compatibility.

### Deprecated
- **`MODELS.CLAUDE_3_HAIKU`** (`claude-3-haiku-20240307`) — Anthropic retired 2026-04-19. Migrate to `MODELS.CLAUDE_HAIKU_4_5` or `MODELS.CLAUDE_3_5_HAIKU`. Export retained; callers get a compile-time `@deprecated` warning.
- **`MODELS.GPT_4O`** (`gpt-4o`) — retired by OpenAI on 2026-04-03. Migrate to `MODELS.GPT_4O_MINI` or a current GPT-4 successor. Export retained; callers get a compile-time `@deprecated` warning.

### Removed
- `claude-3-haiku-20240307` — dropped from `AnthropicProvider.models[]` and its capabilities/pricing table. Calls to this ID will fail at Anthropic's cutoff; keeping it advertised would mislead consumers. Arbitrary-string passthrough on request inputs is unchanged.
- `gpt-4o` — dropped from `OpenAIProvider.models[]` and its capabilities/pricing table.
- `gpt-4-turbo-preview` — dead alias dropped from `OpenAIProvider.models[]` (no corresponding capabilities entry; caught by the new drift test).

## [1.3.0] — 2026-04-16

### Added
- **Cloudflare Workers AI vision support** — `CloudflareProvider` now accepts `request.images` and routes to vision-capable models. Previously image data was silently dropped on the CF path.
- **Three new CF vision models**:
  - `@cf/google/gemma-4-26b-a4b-it` — 256K context, vision + function calling + reasoning
  - `@cf/meta/llama-4-scout-17b-16e-instruct` — natively multimodal, tool calling
  - `@cf/meta/llama-3.2-11b-vision-instruct` — image understanding
- **`CloudflareProvider.supportsVision = true`** — factory's `analyzeImage` now dispatches to CF when configured.
- **Factory default vision fallback** — `getDefaultVisionModel()` falls back to `@cf/google/gemma-4-26b-a4b-it` when neither Anthropic nor OpenAI is configured, enabling CF-only deployments to use `analyzeImage()`.

### Changed
- Images are passed to CF using the OpenAI-compatible `image_url` content-part shape (base64 data URIs). HTTP image URLs throw a helpful `ConfigurationError` — fetch the image and pass bytes in `image.data`.
- Attempting `request.images` on a non-vision CF model throws a `ConfigurationError` naming the vision-capable alternatives.

## [1.2.0] — 2026-04-01

### Added
- **Structured Logger** — `Logger` interface with `noopLogger` (silent default) and `consoleLogger` (opt-in). All components accept an optional `logger` via config. Zero `console.*` calls in production code.
- **Rate limit enforcement** — `LLMProviderFactory` now checks `CreditLedger.checkRateLimit(rpm/rpd)` before dispatching to each provider, skipping exceeded providers.
- **Claude 4.6 models** — `claude-opus-4-6-20250618`, `claude-sonnet-4-6-20250618` added to Anthropic provider.
- **Claude Haiku 4.5** — `claude-haiku-4-5-20251001` added.
- **Claude 3.7 Sonnet** — `claude-3-7-sonnet-20250219` added (replaces incorrect `claude-sonnet-3.7` ID).
- **`CostAnalytics`** and **`ProviderHealthEntry`** — typed return values for `getCostAnalytics()` and `getProviderHealth()`.

### Fixed
- **30+ `any` types eliminated** — all provider interfaces, tool call types, Workers AI response shapes, error bodies, cost analytics returns, and decorator signatures fully typed. Three boundary casts for Cloudflare `Ai.run()` retained with explicit eslint-disable.
- **Data leak removed** — `console.log` at `anthropic.ts:492` that dumped full tool call payloads into worker logs.
- **Anthropic JSON mode** — only prepends `{` if the response doesn't already start with one, preventing `{{...}` corruption.
- **OpenAI `supportsBatching`** — set to `false` (was `true` but `processBatch()` is a sequential loop).
- **Default model** — OpenAI default changed from deprecated `gpt-3.5-turbo` to `gpt-4o-mini`.
- **Default fallback chain** — now includes all 5 configured providers (was hardcoded to cloudflare/anthropic/openai, excluding Cerebras and Groq).
- **Anthropic healthCheck** — switched from real API call (burned tokens) to lightweight OPTIONS reachability check.
- **`TokenUsage.cost`** — made required (was optional, causing NaN accumulation in cost tracker).
- **Circuit breaker test isolation** — `defaultCircuitBreakerManager.resetAll()` in all test `beforeEach` blocks to prevent cross-test state leaks.

### Changed
- **Logging default** — library is now silent by default (`noopLogger`). Pass `consoleLogger` or a custom `Logger` to enable output.
- **Model catalog** — updated to current-gen models; removed stale/incorrect model IDs and TBD pricing.

## [1.1.0] — 2026-04-01

### Added
- **ImageProvider** — multi-provider image generation (Cloudflare Workers AI + Google Gemini). Extracted from img-forge production codebase.
- **5 built-in image models**: `sdxl-lightning` (fast/draft), `flux-klein` (balanced), `flux-dev` (high quality), `gemini-flash-image` (text-capable), `gemini-flash-image-preview` (latest).
- **`IMAGE_MODELS`** registry with full config: dimensions, steps, guidance, negative prompt support, seed support.
- **`normalizeAiResponse()`** — handles all Workers AI return types (ArrayBuffer, ReadableStream, objects with `.image`, base64 strings).
- **`getImageModel()`** — lookup helper for model configs.
- Custom model configs via `ImageProviderConfig.models` — extend or override the built-in registry.

## [1.0.0] — 2026-04-01

First stable release. Production-tested in AEGIS cognitive kernel since v1.72.0.

### Added
- **`LLMProviders.fromEnv()`** — auto-discovers available providers from environment variables. One-line setup for multi-provider configurations.
- **`response_format`** — unified structured output support (`{ type: 'json_object' }`) across all providers that support it.
- **CreditLedger** — per-provider monthly budget tracking with threshold alerts (80%/90%/95%), burn rate calculation, and depletion projection.
- **Burn rate analytics** — `burnRate()` returns current spend velocity and projected depletion date per provider.
- **Cerebras provider** — ZAI-GLM 4.7 (355B reasoning) and Qwen 3 235B (MoE) via OpenAI-compatible API with tool calling support.
- **Groq provider** — fast inference via OpenAI-compatible API.
- **Cloudflare provider** — Workers AI integration with GPT-OSS 120B tool calling support.
- **OpenAI provider** — GPT-4o and compatible models.
- **Anthropic provider** — Claude models via Messages API.
- **Graduated circuit breaker** — half-open probe state, configurable failure thresholds, automatic recovery.
- **CostTracker** — per-provider cost aggregation with `breakdown()`, `total()`, and `drain()` for periodic reporting.
- **RetryManager** — exponential backoff with jitter, configurable `shouldRetry` callback, max attempts.
- **Rich error model** — 12 typed error classes (RateLimitError, QuotaExceededError, AuthenticationError, etc.) with `retryable` flag.
- **Model constants** — `MODELS` object with all supported model identifiers.
- **Model recommendations** — `getRecommendedModel()` for use-case-based model selection (cost-effective, high-performance, balanced, tool-calling, long-context).
- **npm provenance** — all published versions include cryptographic provenance attestation linking to the exact GitHub commit.
- **CI workflows** — typecheck + test suite on Node 18/20/22 for every PR.
- **SECURITY.md** — vulnerability reporting policy and supply chain security documentation.

### Security
- **Zero runtime dependencies.** Published tarball contains only compiled code and license.
- **CI-only publishing** with OIDC-based npm authentication and provenance signing.
- Automated `npm audit` on every CI run.
