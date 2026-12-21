# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is `fess-llm-gemini`, a Fess plugin that integrates Google Gemini as both an LLM backend for
Fess's RAG (Retrieval-Augmented Generation) features and an embedding provider for content-chunk
RAG. It implements `AbstractLlmClient` (`GeminiLlmClient`) and `AbstractEmbeddingClient`
(`GeminiEmbeddingClient`) from the core Fess project.

## Build Commands

```bash
# Build (requires fess-parent to be installed first)
mvn clean package

# Run tests
mvn test

# Run a single test
mvn test -Dtest=GeminiLlmClientTest

# Run a single test method
mvn test -Dtest=GeminiLlmClientTest#testChat

# Install fess-parent (required before first build)
cd ../fess-parent && mvn install -Dgpg.skip=true
```

Java 21 is required.

## Architecture

### Two client classes
The plugin has two production classes, each implementing a different core abstraction and
reading a different config prefix through a different config channel (see
[Configuration Properties](#configuration-properties)):

- `GeminiLlmClient` extends `AbstractLlmClient` (from `fess` core), prefix `rag.llm.gemini.*`. It provides:
  - `chat()` - synchronous Gemini API call via `generateContent`
  - `streamChat()` - streaming via `streamGenerateContent` with manual JSON brace-depth parsing
  - `checkAvailabilityNow()` - health check via `GET /models`
  - `buildRequestBody()` - converts Fess's `LlmMessage` list to Gemini's format (system messages go to `systemInstruction`, assistant role maps to `model`)
  - `applyDefaultParams()` - sets per-prompt-type defaults (temperature, maxTokens, thinkingBudget) for: intent, evaluation, unclear, noresults, docnotfound, direct, faq, answer, summary, searchsummary, queryregeneration
- `GeminiEmbeddingClient` extends `AbstractEmbeddingClient` (from `fess` core), prefix
  `content_chunker.embedding.gemini.*`. Calls Gemini's `POST /models/{model}:batchEmbedContents`
  endpoint for `embedDocuments()`/`embedQuery()`, splitting inputs larger than 100 texts into
  sequential sub-batches. `embedQuery()` additionally runs its texts through `toPlainQuery()`,
  which removes Fess/Lucene query syntax; `embedDocuments()` sends text verbatim. This is a
  separate axis from `task_type` — see "Query normalization" in `README.md`, and
  [Query normalization](#query-normalization) below for why it is safe.

### Query normalization

`GeminiEmbeddingClient#toPlainQuery` removes Fess/Lucene query syntax from the texts
`embedQuery()` sends: a leading `+`/`-`, `field:` prefixes, `^2`/`~1` markers, `"()[]{}*?\`,
`&&`/`||`, and the `AND`/`OR`/`NOT`/`TO` keywords, then collapses the whitespace left behind.

The reason is that on the RAG path the string is not typed by a user. Core embeds the query the
LLM's intent step produced, and this plugin's own `intentDetectionPrompt` in `fess_llm++.xml`
instructs that step to emit exactly this syntax (`use + prefix`, `OR grouping`, quotation marks,
`title:"term"^2`). Embedded verbatim, the operators become terms in the vector, and the chunks
chosen for the answer prompt are ranked against that vector.

**Why the blast radius is bounded.** In fess 15.8.0 exactly two call sites reach `embedQuery`:

- `SemanticChunkSearcher#search` calls it only after its own `isPlainQuery(query)` returned true.
  Everything `toPlainQuery` removes is something `SemanticChunkSearcher.QUERY_SYNTAX_PATTERN`
  already rejects, so for this caller the method is the **identity** and the semantic branch
  embeds byte-for-byte what it embedded before. `toPlainQuery` returns the original instance
  when nothing matched, so this is exact rather than approximate.
- `DefaultChatContentFetcher#resolveQueryVector` calls it with whatever the intent step produced.
  This is the only call site whose behaviour changes, and it is the one that needs it.

A query made only of operators would normalize to the empty string; Gemini rejects a blank
`parts[].text`, so the original is embedded instead — degrading to the previous behaviour beats
failing the chat. `GeminiEmbeddingClientQueryTest` pins both the identity invariant and this
fallback.

The sibling `fess-llm-openai` carries the same normalization (its PR #25); `embedDocuments()`
in both plugins deliberately does not, because document text is prose whose punctuation is
content.

### DI Configuration
`src/main/resources/fess_llm++.xml` is a LastaDi component definition that wires `GeminiLlmClient` as a bean with all prompt templates injected via property setters. The `++` suffix means it auto-loads as a Fess plugin component. `GeminiEmbeddingClient` has no such XML wiring: core resolves it by component name (`geminiEmbeddingClient`) or via `EmbeddingClientManager`'s registration fallback.

### Configuration Properties

The two classes use two different config channels — they are not interchangeable:

- `GeminiLlmClient`: `rag.llm.gemini.*` (and `rag.chat.*`), read via
  `ComponentUtil.getFessConfig().getOrDefault(...)` and the inherited
  `AbstractLlmClient#getConfigInt(...)`, both ultimately backed by `getOrDefault` —
  `fess_config.properties` (LastaFlute `ObjectiveConfig`, loaded once at container boot) plus
  the `-Dfess.config.*` JVM override.
- `GeminiEmbeddingClient`: `content_chunker.embedding.gemini.*`, read via the inherited
  `AbstractEmbeddingClient#getConfigString(...)` and `#getConfigInt(...)`, both ultimately backed
  by `ComponentUtil.getFessConfig().getSystemProperty(...)` — `conf/system.properties` (or
  `-Dfess.system.<key>`), visible under System Info > Config Info > App Properties (secret values
  such as `api.key` are masked there). This matches how Fess core routes every
  `content_chunker.*` key. Most properties are re-read live on every call; `timeout` and
  `availability.check.interval` are the exceptions — both are consumed exactly once, in
  `AbstractEmbeddingClient#init()` / `#startAvailabilityCheck()` (`GeminiEmbeddingClient` does not
  override `init()`), so changing either requires a restart.

A value for a `content_chunker.embedding.gemini.*` key placed in `fess_config.properties` (or a
`rag.llm.gemini.*` key placed in `conf/system.properties`) is silently ignored.

Two keys read by `GeminiLlmClient` are deliberately not of the `rag.llm.gemini.*` shape:

- `getLlmType()` reads `rag.llm.name` via `getSystemProperty` — the `conf/system.properties`
  channel `GeminiEmbeddingClient` uses, not the LLM client's own. This is the key that selects
  the plugin, so it cannot live behind the plugin's own prefix.
- `isRagChatEnabled()` reads `rag.chat.enabled`, a core Fess key carrying no
  `rag.llm.gemini.` prefix.

Base-class keys (`max.concurrent.requests`, `concurrency.wait.timeout`, the
`<promptType>.temperature` / `.max.tokens` / `.thinking.budget` triple) are composed from
`getConfigPrefix()` in `AbstractLlmClient`, so they do carry this plugin's prefix even though
`GeminiLlmClient` never names them.

### Test Infrastructure
Tests use `UnitFessTestCase` (extends `WebContainerTestCase` from utflute-lastaflute) with `test_app.xml` for DI container setup. HTTP calls are mocked via OkHttp's `MockWebServer`. The ADC tests (`AdcTokenProviderTest`, `VertexAiUrlTest`) are plain JUnit 5 classes without the DI container; `GeminiLlmClientAdcTest` uses the container like the rest. `GeminiLlmClientTest` creates a `TestableGeminiLlmClient` inner subclass that overrides config methods to point at the mock server; `GeminiEmbeddingClientTest` does the same with `TestableGeminiEmbeddingClient`.

A second seam covers the real (non-overridden) config-read methods on `GeminiEmbeddingClient`: `GeminiEmbeddingClientConfigChannelTest`, plus several `test_get*_notConfigured`/`test_getDimension_*`/`test_getRetryBaseDelayMs_nonNumericValue_returnsDefault` methods in `GeminiEmbeddingClientTest`, construct a plain `new GeminiEmbeddingClient()` (no subclass) and inject values directly into the `systemProperties` component via `ComponentUtil.getSystemProperties().setProperty(...)`/`.remove(...)`, restoring in a `finally` block. That component is a JVM-lifetime singleton shared across test classes (registered as `org.codelibs.fess.unit.TestSystemProperties` in `test_app.xml`), so both test classes override `isUseOneTimeContainer()` to get a fresh container per test method instead of relying on `finally`-only cleanup.

### Logging keys

`streamChat` emits a single `[LLM:GEMINI] Stream completed.` INFO line per call carrying:
`chunkCount`, `objectCount`, `firstChunkMs`, `elapsedTime`, `finishReason`,
`promptTokens`, `candidatesTokens`, `thoughtsTokens`, `totalTokens`.

When `finishReason` is anything other than `STOP` / `FINISH_REASON_UNSPECIFIED`,
both `chat()` and `streamChat()` emit an extra WARN line so truncation
(`MAX_TOKENS`) and content blocking (`SAFETY`, `RECITATION`,
`PROHIBITED_CONTENT`, `BLOCKLIST`, `SPII`, `IMAGE_SAFETY`,
`MALFORMED_FUNCTION_CALL`, `OTHER`) can be alerted on without enabling DEBUG.

Enable `org.codelibs.fess.llm.gemini` at DEBUG level to additionally log:
- the JSON request body sent to Gemini (`requestBody=`),
- HTTP status + `Content-Type` of the streaming response,
- each parsed JSON object from the stream (`streamObject#N json=`).

The completion line additionally records `responseId` for request
correlation and `cachedContentTokens` when context caching is in use.
WARN lines are also emitted for `promptFeedback.blockReason` (input
blocked) and for candidate `safetyRatings` whenever the response stops on
an abnormal `finishReason` such as `SAFETY` / `LANGUAGE` / `RECITATION` /
`PROHIBITED_CONTENT`.

### Auth & retries

Gemini API key is sent as the `x-goog-api-key` HTTP header (recommended by
Google), not via `?key=` query parameter — keys never appear in URL logs.

#### ADC / Vertex AI (`rag.llm.gemini.auth.type=adc`)

`GeminiLlmClient` only. `auth.type` is `api_key` (default, the original behaviour, unchanged) or `adc`;
every key below is read through `getConfigString(suffix, default)`, i.e. `fess_config.properties`:

| Key | Meaning |
|-----|---------|
| `rag.llm.gemini.auth.type` | `api_key` / `adc`; an unrecognized value is WARNed once and treated as `api_key` |
| `rag.llm.gemini.vertex.project` | project; else `GOOGLE_CLOUD_PROJECT`, else the credentials' project |
| `rag.llm.gemini.vertex.location` | default `global` (else `GOOGLE_CLOUD_LOCATION`) |
| `rag.llm.gemini.vertex.api.url` | optional base URL override including the version (default `https://<host>/v1`) |
| `rag.llm.gemini.adc.credentials.file` | credentials JSON path; else `GOOGLE_APPLICATION_CREDENTIALS`, the gcloud file, the metadata server |

The Vertex AI endpoint is `projects/{p}/locations/{l}/publishers/google/models/{m}:generateContent` /
`:streamGenerateContent?alt=sse` with `Authorization: Bearer`; request and response JSON are the same as the
Gemini API's, so `buildRequestBody`, the thinking logic and the stream parser are shared.

- `org.codelibs.fess.gemini.AdcTokenProvider` — credential discovery (service_account JWT-bearer grant,
  authorized_user refresh-token grant, metadata server), token cache, single-flight refresh. JDK + the plugin's
  HTTP client only: no Google SDK, no new dependency. `external_account` / `impersonated_service_account` are
  rejected on purpose. Nothing secret may reach a log or an exception message, and a parse failure of a
  credentials file is thrown **without its cause** (Jackson quotes the input).
- `org.codelibs.fess.gemini.VertexAiUrl` — host rules (`global`, `us`/`eu` `.rep.`, regional) and model-id to path
  mapping, mirroring google-genai's `_api_client.py` / `_transformers.t_model`. Pure functions.
- `GeminiAdcSupport` — the mode switch, URL building, header application. `GeminiLlmClient` calls it from
  `checkAvailabilityNow`, `buildApiUrl`, `prepareAuth` (early, so a failure still reaches `streamChat`'s
  callback), `applyAuth` (inside the retry lambda, so every attempt gets a current token) and, on `401`,
  drops the cached token.
- The availability check in `adc` mode is local: it never fetches a token or calls Vertex AI.
- `GeminiEmbeddingClient` is **not** ADC-aware: Vertex AI's embedding methods differ in shape (see the
  README), so it still needs `content_chunker.embedding.gemini.api.key`.
- Tests: `AdcTokenProviderTest`, `VertexAiUrlTest`, `GeminiLlmClientAdcTest` (local mock servers; no
  credentials needed).

Retries: HTTP `429`, `500`, `503`, `504` are retried, up to
`rag.llm.gemini.retry.max` *attempts* in total per call — the initial attempt
plus retries, not that many retries on top of it (default `10`, see
`getRetryMaxAttempts` / `executeWithRetry`) — with exponential backoff
starting at `rag.llm.gemini.retry.base.delay.ms` (default `2000`) and ±20%
jitter. Each single wait is then capped at `rag.llm.gemini.retry.max.delay.ms`
(default `60000`; a zero, negative or non-numeric value falls back to the default,
see `getRetryMaxDelayMs`). `GeminiLlmClient` does not read `Retry-After`, so the cap
bounds the backoff only. Streaming retries only the initial connect — once the
response body starts flowing, partial-stream errors propagate immediately.

**Worst-case retry budget:** at default settings (10 attempts, 2 s base, 60 s cap)
the sum of waits is `2 + 4 + 8 + 16 + 32 + 4 × 60 = 302 s ≈ 5 min` across the 9
retries before the 10th attempt (the 6th wait, `64 s`, is the first one clamped);
without the cap it was `2 + 4 + 8 + … + 512 = 1022 s ≈ 17 min`. These are waits only;
each attempt also takes up to `rag.llm.gemini.timeout`. The cap bounds one model call, and
a RAG chat makes several in sequence (intent, evaluation, answer). Tune
`retry.max` (or `retry.max.delay.ms`) down for tighter latency bounds.

### Model-aware thinking

`thinkingBudget` (integer, Gemini 2.x) and `thinkingLevel` (`MINIMAL`/`LOW`/
`MEDIUM`/`HIGH`, Gemini 3.x) are mutually exclusive on the wire — alternatives per
[Google's API documentation](https://ai.google.dev/docs). `usesThinkingLevel(model)`
decides which field is sent, defaulting (`auto`) to `isGemini3(model)` — a
config-free name-rule predicate (prefix match on `gemini-3-*` / `gemini-3.*`, or
exactly `gemini-3`, case-insensitive, blank-safe) that is only the *inference* the
configurable predicates fall back to, not itself a decision point. The client
translates the request-level `thinkingBudget` to whichever field
`usesThinkingLevel` selects:

- Gemini 2.x: `thinkingBudget` is sent as-is.
- Gemini 3.x: `thinkingBudget` is mapped to `thinkingLevel`. The `<=0`
  bucket is model-aware: it maps to `MINIMAL` only for ids the thinking-levels table
  at <https://ai.google.dev/gemini-api/docs/thinking> lists with `minimal`
  (`gemini-3-flash*`, `gemini-3.1-flash-lite*`, `gemini-3.5-flash-lite*`,
  `gemini-3.6-flash*`; `MINIMAL_THINKING_MODEL`), and to `LOW` for every other id
  (Gemini 3 / 3.1 Pro, `gemini-3.8-flash`, unlisted or newer ids) because `LOW` is
  listed for every Gemini 3 text model while `minimal` is not (the docs say it is
  "Not supported on Gemini 4 models or `gemini-3.8-flash`"). `<=4096` maps to `MEDIUM`, `>4096` to
  `HIGH`.

On `auto`, `isGemini3` matches only `gemini-3-*`, `gemini-3.*` and exactly
`gemini-3`, so a future `gemini-4*` id, or a Vertex/gateway route id such as
`publishers/google/models/gemini-3-flash`, falls through to the Gemini 2.x branch
of every decision below unless the corresponding property is forced. This is
**not** a compatible-endpoint story: Gemini's URL shape, `x-goog-api-key` header
and response parser are all vendor-specific, and `rag.llm.gemini.api.url` already
covers a Gemini-protocol gateway. What the overrides address is model-name churn.
The shape chosen here is one key per wire effect, *chained*:
`thinking.level.enabled` is the classification key, and the other two derive from
its resolved value when left on `auto`. One setting therefore classifies an
unrecognised id correctly end to end, while each effect stays independently
forceable for the cases where the derived answer is wrong. A single root
"is this a new-generation model" key could not express combinations such as "send
`thinkingLevel` but add no headroom"; naming the effects rather than the
generation also avoids a key name that ages against Gemini generations the way
`gemini3.enabled` would.

| Property | Overrides | `auto` resolves to |
|----------|-----------|--------------------|
| `rag.llm.gemini.thinking.level.enabled` | `usesThinkingLevel(model)` - send `thinkingLevel` instead of `thinkingBudget` | `isGemini3(model)` |
| `rag.llm.gemini.thinking.minimal.enabled` | `supportsMinimalThinking(model)` - allow `MINIMAL` as the lowest level | `usesThinkingLevel(model)` and the id is on the documented `minimal` list (`listsMinimalThinking`: case-insensitive, matched on the last `/` segment, blank-safe); an unlisted id gets `LOW`, not `MINIMAL` |
| `rag.llm.gemini.thinking.headroom.enabled` | `usesThinkingHeadroom(model)` - add `GEMINI3_THINKING_HEADROOM` to the per-prompt-type default `maxOutputTokens` (see [Default generation parameters](#default-generation-parameters)) | `usesThinkingLevel(model)` |

With all three keys unset the chained rows collapse back onto the name rule,
because `usesThinkingLevel(model)` is then exactly `isGemini3(model)` — the
chaining changes nothing on the default path and only takes effect once
`thinking.level.enabled` is forced.

Values are `auto` (default) / `true` / `false`, case-insensitive; a blank value is `auto`, and any
other unrecognized value degrades to `auto` with a WARN emitted once per key/value — never to
`false`, so a typo cannot silently disable a capability. Surrounding whitespace is a non-issue:
the config channel returns values already trimmed (`FessConfigImpl` ends in
`filterPropertyAsDefault` -> LastaFlute `filterPropertyTrimming` -> `String.trim()`, and the
`-Dfess.config.*` lookup sits upstream of it), and `getCapabilityOverride` trims again defensively
so the parsing does not depend on that. They are read with `getConfigString(suffix, default)`,
which goes through `getOrDefault` (`fess_config.properties` / `-Dfess.config.*`). Do **not** switch
this to `AbstractEmbeddingClient#getConfigString`, which reads `conf/system.properties` — a
different channel from every other `rag.llm.gemini.*` key. `GeminiLlmClientCapabilityConfigTest`
exists to catch exactly that regression.

`supportsMinimalThinking` names a different wire effect from `usesThinkingLevel` —
*which* level string is sent at a non-positive budget, not *whether* a level string
is sent — so it keeps its own key even though it derives from `usesThinkingLevel`
on `auto`: an operator who forces `thinking.level.enabled=true` for a Gemini 3 Pro
route id gets `LOW` from the derivation (the id is not on the `minimal` list), and can
force `MINIMAL` on or off from there; the same key lets an operator opt a newly
released model into `MINIMAL` once its docs list it. Note also that `LOW` has no bucket of its
own above zero (`<=4096` is `MEDIUM`, `>4096` is `HIGH`), so on a model that lists
`minimal` the only route to `LOW` is a non-positive budget with
`thinking.minimal.enabled=false`.

Because the derivation is chained, `thinking.level.enabled=true` on its own is the
correct way to classify an unrecognised Gemini 3 id: it also turns on the headroom
that prevents `MAX_TOKENS` truncation. Forcing all three keys blindly is the
mistake to avoid — `thinking.minimal.enabled=true` on a Pro route id sends
`MINIMAL`, a level Pro rejects.

### Default generation parameters

The default model (`rag.llm.gemini.model`) is `gemini-3.5-flash-lite`,
chosen as the most cost-effective Gemini option. Other Gemini 3.x models
(e.g. `gemini-3.1-flash-lite`, `gemini-3.6-flash`) are supported by setting the property
accordingly. `gemini-2.5-flash` is deprecated by Google and no longer selectable.

All prompt types default to `thinkingBudget=0`. The visible-output budgets are:
`intent=512, evaluation=256, queryregeneration=256, docnotfound=512,
unclear=512, noresults=512, direct=2048, faq=2048, summary=4096, searchsummary=4096, answer=8192`.

The per-step values are sized for non-English (e.g. Japanese) responses, where
1 char ≈ 1–2 tokens. `intent` and `docnotfound` are 512 instead of 256 because
the JSON reasoning field and the polite multi-bullet "document not found"
message can both exceed 256 visible tokens in Japanese.

Because Gemini 3.x always emits some thinking tokens (even at the lowest
`thinkingLevel` bucket — `MINIMAL` on models listing it, `LOW` otherwise — which
is the bucket `thinkingBudget=0` maps to), the default `maxOutputTokens` is
**headroom-aware**: when `usesThinkingHeadroom(model)` is true (on `auto` that
means whenever `usesThinkingLevel(model)` is true — by default, a Gemini 3.x
model id; separately forceable via `rag.llm.gemini.thinking.headroom.enabled`,
see [Model-aware thinking](#model-aware-thinking)),
an extra `GEMINI3_THINKING_HEADROOM` (1024 tokens) is added on top of each prompt
type's visible budget so responses do not truncate with
`finishReason=MAX_TOKENS`. When headroom is not needed, defaults are unchanged
because `thinkingBudget=0` actually disables thinking on the 2.x wire format.

Override per prompt type via `rag.llm.gemini.<type>.temperature`,
`rag.llm.gemini.<type>.thinking.budget` and `rag.llm.gemini.<type>.max.tokens` in
`fess_config.properties` (or `-Dfess.config....`). All three are read by the
**base** `AbstractLlmClient.applyPromptTypeParams` (not by `GeminiLlmClient`
itself) before `applyDefaultParams` runs, so an explicit value always wins over
the built-in default — in particular, an explicit `<type>.max.tokens` also
suppresses the `GEMINI3_THINKING_HEADROOM` addition above, since the headroom is
only added when this class computes the default itself.

## Coding Conventions

- Apache License 2.0 header on all Java files
- Code formatting enforced by `formatter-maven-plugin` (runs during build)
- License headers enforced by `license-maven-plugin`
- Use `final` on local variables and parameters
- Logger: Log4j2 with `[LLM:GEMINI]` prefix for debug messages
- Error handling: wrap in `LlmException` with error codes from `resolveErrorCode()`
