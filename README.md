Gemini LLM Plugin for Fess
==========================

## Overview

This plugin provides Google Gemini integration for Fess's RAG (Retrieval-Augmented Generation) features. It enables Fess to use Google Gemini models for AI-powered search capabilities including intent detection, answer generation, document summarization, and FAQ handling.

## Requirements

- Fess 15.x or later
- Java 21 or later
- A Google Gemini API key, or Google Application Default Credentials for Vertex AI (see [Authentication with ADC / Vertex AI](#authentication-with-adc--vertex-ai))

## Installation

Install it from the Fess admin UI, under System > Plugin, or place the jar
manually:

1. Download `fess-llm-gemini-X.X.X.jar` from the
   [CodeLibs repository](https://maven.codelibs.org/release/org/codelibs/fess/fess-llm-gemini/)
   (15.7.0 and earlier are on
   [Maven Central](https://repo1.maven.org/maven2/org/codelibs/fess/fess-llm-gemini/)).
2. Copy it to `$FESS_HOME/app/WEB-INF/plugin` (`/usr/share/fess/app/WEB-INF/plugin`
   for a package install).
3. Restart Fess.

## Configuration

This plugin reads properties from two independent Fess configuration channels — they are not
interchangeable, and a value placed in the wrong file is silently ignored (no error, no log line):

- **`rag.llm.gemini.*` / `rag.chat.*`** (below) — LastaFlute `fess_config.properties`, loaded
  once at container boot; a change requires a restart.
- **`rag.llm.name`** (below), **`content_chunker.enabled`**, **`content_chunker.embedding.name`**,
  and **`content_chunker.embedding.gemini.*`** (see
  [Content Chunk Embedding](#content-chunk-embedding) below) — `conf/system.properties` (or a
  `-Dfess.system.<key>` JVM argument). Most of these are re-read live, without a restart; the
  exceptions are `content_chunker.embedding.gemini.timeout` and
  `content_chunker.embedding.gemini.availability.check.interval`, which are read once when the
  embedding client initializes and require a restart to pick up a change. Values are also visible
  under System Info > Config Info > App Properties in the admin UI; secret values such as
  `content_chunker.embedding.gemini.api.key` are masked there.

### Enabling the Plugin

| Property | Default | Description |
|----------|---------|-------------|
| `rag.llm.name` | - | Set to `gemini` to activate this plugin as Fess's RAG LLM backend. **A `conf/system.properties` key** (or `-Dfess.system.rag.llm.name=gemini`) — unlike every property in the table below, it is not read from `fess_config.properties`. |

### RAG Chat / LLM

Configure the following properties in `fess_config.properties`:

| Property | Default | Description |
|----------|---------|-------------|
| `rag.chat.enabled` | `false` | Enable RAG chat feature |
| `rag.llm.gemini.auth.type` | `api_key` | `api_key` sends the API key below to the Gemini API; `adc` uses Google Application Default Credentials against Vertex AI. See [Authentication with ADC / Vertex AI](#authentication-with-adc--vertex-ai) |
| `rag.llm.gemini.api.key` | - | Google Gemini API key (required when `auth.type` is `api_key`, ignored with `adc`) |
| `rag.llm.gemini.api.url` | `https://generativelanguage.googleapis.com/v1beta` | Gemini API endpoint URL (`api_key` mode only) |
| `rag.llm.gemini.vertex.project` | - | `adc` mode: Google Cloud project that serves and is billed for the requests. When blank: `GOOGLE_CLOUD_PROJECT`, then the project of the credentials |
| `rag.llm.gemini.vertex.location` | `global` | `adc` mode: Vertex AI location, e.g. `global`, `us-central1`, `asia-northeast1`. When blank: `GOOGLE_CLOUD_LOCATION`, then `global` |
| `rag.llm.gemini.vertex.api.url` | derived from the location | `adc` mode: base URL including the API version, e.g. `https://us-central1-aiplatform.googleapis.com/v1`. Only for a gateway or a private endpoint |
| `rag.llm.gemini.adc.credentials.file` | - | `adc` mode: path of a credentials JSON file. When blank, `GOOGLE_APPLICATION_CREDENTIALS` and the rest of the lookup order below apply |
| `rag.llm.gemini.model` | `gemini-3.5-flash-lite` | Model name (e.g., `gemini-3.1-flash-lite`, `gemini-3.6-flash`) |
| `rag.llm.gemini.timeout` | `60000` | HTTP request timeout in milliseconds |
| `rag.llm.gemini.availability.check.interval` | `60` | Interval (seconds) for checking API availability |
| `rag.llm.gemini.answer.context.max.chars` | `16000` | Maximum characters of retrieved context passed to the `answer` prompt |
| `rag.llm.gemini.summary.context.max.chars` | `16000` | Maximum characters of the document passed to the `summary` prompt |
| `rag.llm.gemini.faq.context.max.chars` | `10000` | Maximum characters of retrieved context passed to the `faq` prompt |
| `rag.llm.gemini.chat.evaluation.max.relevant.docs` | `3` | Maximum number of relevant documents for evaluation |
| `rag.llm.gemini.chat.evaluation.description.max.chars` | `500` | Maximum characters of each document description during evaluation |
| `rag.llm.gemini.history.max.chars` | `10000` | Maximum characters of conversation history |
| `rag.llm.gemini.history.assistant.max.chars` | `1000` | Maximum characters kept from each assistant turn |
| `rag.llm.gemini.history.assistant.summary.max.chars` | `1000` | Maximum characters kept from each assistant summary |
| `rag.llm.gemini.intent.history.max.messages` | `10` | Maximum history messages passed to the intent prompt |
| `rag.llm.gemini.intent.history.max.chars` | `5000` | Maximum history characters passed to the intent prompt |
| `rag.llm.gemini.<promptType>.temperature` | (built-in per-prompt-type default) | Overrides the built-in `temperature` default for this prompt type. Read by the base `AbstractLlmClient.applyPromptTypeParams`, like `.max.tokens` and `.thinking.budget` below. |
| `rag.llm.gemini.<promptType>.max.tokens` | (built-in per-prompt-type default; see [Extended Thinking](#extended-thinking)) | Overrides the built-in `maxOutputTokens` default for this prompt type. Setting it explicitly also skips the automatic thinking-headroom addition described below — the value you set is sent as-is. |
| `rag.llm.gemini.<promptType>.thinking.budget` | `0` | Overrides the built-in `thinkingBudget` default for this prompt type. See [Extended Thinking](#extended-thinking). |
| `rag.llm.gemini.thinking.level.enabled` | `auto` | Force whether `thinkingConfig.thinkingLevel` is sent instead of `thinkingConfig.thinkingBudget`. See [Extended Thinking](#extended-thinking). |
| `rag.llm.gemini.thinking.minimal.enabled` | `auto` | Force whether `MINIMAL` is a valid `thinkingLevel` for the resolved model. See [Extended Thinking](#extended-thinking). |
| `rag.llm.gemini.thinking.headroom.enabled` | `auto` | Force whether the extra thinking-token headroom is added to `maxOutputTokens`. See [Extended Thinking](#extended-thinking). |
| `rag.llm.gemini.retry.max` | `10` | Maximum HTTP attempts per call (the initial attempt plus retries) when the response status is `429`, `500`, `503` or `504`. When they run out, the error is `rate_limit` for `429` and `service_unavailable` otherwise. With the default delay and cap, the 9 waits between 10 attempts add up to about 5 minutes (302 s): lower it when an answer has to fail fast, as the AI summary does |
| `rag.llm.gemini.retry.base.delay.ms` | `2000` | Base delay (ms) for exponential backoff between attempts |
| `rag.llm.gemini.retry.max.delay.ms` | `60000` | Cap (ms) on each single wait between attempts, so a throttled endpoint cannot hold one model call for minutes per retry. A zero, negative or non-numeric value falls back to the default |
| `rag.llm.gemini.max.concurrent.requests` | `5` | Maximum concurrent in-flight requests to the API (read by the base `AbstractLlmClient`) |
| `rag.llm.gemini.concurrency.wait.timeout` | `30000` | Milliseconds a request waits for a concurrency slot before failing (read by the base `AbstractLlmClient`) |

`<promptType>` is one of: `intent`, `evaluation`, `unclear`, `noresults`, `docnotfound`,
`direct`, `faq`, `answer`, `summary`, `searchsummary`, `queryregeneration`. There is no
prompt-type-less form of these keys — `rag.llm.gemini.temperature` (without a `<promptType>`
segment) is read by nothing and is silently ignored.

The AI summary (`POST /api/v2/search/summary`) uses `rag.llm.gemini.searchsummary.*`; the chat's
document summarization uses `summary.*`.

`.context.max.chars` is the exception to that list: only the `answer`, `summary` and `faq` prompts
assemble a retrieved-context block, so only the three rows spelled out above are read. A
`rag.llm.gemini.intent.context.max.chars` (or any other prompt type) is read by nothing.

### Content Chunk Embedding

Fess's content-chunking RAG feature is turned on with `content_chunker.enabled=true` and pointed
at this plugin with `content_chunker.embedding.name=gemini` — both `conf/system.properties` keys,
like every property in the table below. Once enabled, the following properties configure
`GeminiEmbeddingClient`, which calls Gemini's `POST /models/{model}:batchEmbedContents` endpoint.

**Unlike the `rag.llm.gemini.*` properties above, every property in this table is configured in
`conf/system.properties`, not `fess_config.properties`** (equivalently, as a
`-Dfess.system.<key>` JVM argument). Fess core routes every `content_chunker.*` key through
`FessConfigImpl.getSystemProperty`, the same live-reloadable channel used across all
content-chunking providers, not the LastaFlute config-file channel loaded once at boot. `timeout`
and `availability.check.interval` are read once, when the client is initialized at startup, so
changing either requires a restart; every other property below is re-read on each call and takes
effect immediately. A value added to `fess_config.properties` for any key in this table is
silently ignored.

| Property | Default | Description |
|----------|---------|-------------|
| `content_chunker.embedding.gemini.api.key` | - | Google Gemini API key (required; the embedding client does not support `auth.type=adc`) |
| `content_chunker.embedding.gemini.api.url` | `https://generativelanguage.googleapis.com/v1beta` | Gemini API endpoint URL |
| `content_chunker.embedding.gemini.model` | `gemini-embedding-001` | Embedding model name |
| `content_chunker.embedding.gemini.document.task_type` | `RETRIEVAL_DOCUMENT` | Gemini `taskType` sent when embedding document/chunk texts. Set to an empty string to omit the field for models/API versions that don't support it. |
| `content_chunker.embedding.gemini.query.task_type` | `RETRIEVAL_QUERY` | Gemini `taskType` sent when embedding query texts. Set to an empty string to omit the field for models/API versions that don't support it. |
| `content_chunker.embedding.gemini.timeout` | `60000` | HTTP request timeout in milliseconds |
| `content_chunker.embedding.gemini.availability.check.interval` | `60` | Interval (seconds) for checking API availability |
| `content_chunker.embedding.gemini.retry.max` | `10` | Maximum HTTP retry attempts on `429` / `500` / `503` / `504` (no `502`, unlike the sibling Ollama client) |
| `content_chunker.embedding.gemini.retry.base.delay.ms` | `2000` | Base delay (ms) for exponential backoff between retries |

Also requires the shared `content_chunker.embedding.dimension` property (embedding vector
dimension, also a `conf/system.properties` value) to be set, independent of this plugin. Like
`GeminiLlmClient`, the API key is sent via the `x-goog-api-key` HTTP request header, not appended
to the URL.

#### Query normalization

`embedQuery()` strips Fess/Lucene query syntax — `+required` terms, `(a OR b)` groups,
`title:"x"^2` field boosts, quoted phrases — before embedding, because on the RAG path the string
it receives is a Fess query built by the LLM's intent step and those operators are markup rather
than words. This is separate from `task_type`, which still distinguishes the two calls at the API
level. `embedDocuments()` strips nothing: document text is prose whose punctuation is content.
A query left empty by the removals is embedded unchanged.

#### Batch size and token quotas

`embedDocuments` / `embedQuery` split their input into sequential sub-batches of at most 100
texts, because Gemini rejects any larger `batchEmbedContents` call. That cap counts *requests*,
not tokens, so a full sub-batch of large chunks can still exceed the project's tokens-per-minute
quota — and that `429` is not one a retry can outgrow, because every attempt re-sends the same
oversized batch. Measured against a free-tier key (~30,000 TPM): 100 chunks of 800 Japanese
characters is ~42,900 tokens and fails on all 10 attempts (~5 minutes of backoff), after which
core's per-document fallback re-sends the same chunks and fails identically, leaving the
document without vectors.

If embedding runs show sustained `429`s, lower `content_chunker.length.chunk_size` (also a
`conf/system.properties` key) so that 100 chunks fit inside the quota, or raise the quota.
Lowering `content_chunker.job.bulk_size` does not help on its own: it bounds how many
*documents* go into one call, not the chunk count of a single large document.

### Authentication

By default (`rag.llm.gemini.auth.type=api_key`) the plugin authenticates by sending the API key as the `x-goog-api-key` HTTP request header (Google's recommended method). Keys are never appended to the URL as `?key=…`, so they do not appear in URL access logs. Setting nothing changes nothing: this is the behavior of every earlier release.

For organizations that forbid API keys, see the next section.

> **Debug logging and the API key.** Raising the log level from Admin > General (either **Log
> Level** or **LLM Log Level**) does not log the key — the plugin's own DEBUG output, including
> the `[LLM:GEMINI] requestBody=` lines, never contains it. Starting Fess with
> `FESS_LOG_LEVEL=debug` does: that raises the *root* logger, which turns on Apache HttpClient's
> own request-header and wire logging, and `x-goog-api-key` is then written to `logs/fess.log`
> (and `logs/fess-chunk.log`, for the embedding client) in cleartext. Prefer the admin settings;
> if you do run whole-system debug, treat those logs as holding a live credential. With
> `auth.type=adc` the same applies to the `Authorization: Bearer` header of every request and to
> the form body sent to Google's token endpoint (for `authorized_user` credentials it carries the
> `client_secret` and `refresh_token`). The plugin itself never logs a token, a key or any part of
> a credentials file.

### Authentication with ADC / Vertex AI

Some organizations forbid creating Gemini API keys (the console answers "API keys are not allowed
by your organization's security policy"). Google's documented alternative is Application Default
Credentials (ADC), and the documented enterprise route for ADC is **Vertex AI**, so
`rag.llm.gemini.auth.type=adc` switches the chat client from the Gemini API
(`generativelanguage.googleapis.com`, API key) to the Vertex AI `generateContent` /
`streamGenerateContent` methods with an OAuth 2.0 bearer token. Request and response JSON are the
same, so prompts, thinking configuration and streaming behave as with an API key. (Google also
documents OAuth for the Gemini API itself, but only as a "testing environment" setup that needs a
custom OAuth client and a restricted scope, so it is not used here.)

```properties
# conf/system.properties
rag.llm.name=gemini

# fess_config.properties
rag.llm.gemini.auth.type=adc
rag.llm.gemini.vertex.project=my-project
rag.llm.gemini.vertex.location=global
rag.llm.gemini.model=gemini-3.5-flash-lite
```

Then give the Fess process credentials, **one** of:

| Where Fess runs | Credentials | Notes |
|-----------------|-------------|-------|
| Developer machine | `gcloud auth application-default login` as the OS user that runs Fess | writes `~/.config/gcloud/application_default_credentials.json` (`%APPDATA%\gcloud\...` on Windows, or under `CLOUDSDK_CONFIG`); an `authorized_user` file |
| Google Cloud (Compute Engine, GKE, Cloud Run) | the attached service account | nothing to configure; read from the metadata server (`GCE_METADATA_HOST` is honored). Preferred in production: no key file exists |
| Elsewhere, servers | a service account key file, referenced by `GOOGLE_APPLICATION_CREDENTIALS` or `rag.llm.gemini.adc.credentials.file` | a `service_account` JSON file |
| Docker | mount the file read-only into the container and set `GOOGLE_APPLICATION_CREDENTIALS` to its path inside the container | e.g. `-v /secure/sa.json:/run/secrets/sa.json:ro -e GOOGLE_APPLICATION_CREDENTIALS=/run/secrets/sa.json` |

The lookup order is Google's: the plugin setting `rag.llm.gemini.adc.credentials.file`, else
`GOOGLE_APPLICATION_CREDENTIALS`, else the `gcloud` file above, else the metadata server. A file that
is named but missing or unusable is an error; it is not skipped. Only `service_account` and
`authorized_user` files are understood. **`external_account` (Workload Identity Federation) and
`impersonated_service_account` files are rejected with a clear message.** That matters because an
organization that forbids API keys often also forbids service account keys
(`iam.disableServiceAccountKeyCreation`); there, use the attached service account on Google Cloud, or
`gcloud auth application-default login` for a person. The credentials are never entered into
Fess's settings screens, so no secret is stored in `fess_config.properties`.

What the Google side needs:

- The Vertex AI API (`aiplatform.googleapis.com`) enabled in `vertex.project`.
- The IAM role **Vertex AI User** (`roles/aiplatform.user`; `aiplatform.endpoints.predict`) for the
  identity, on that project.
- If the credentials file names a `quota_project_id`, the plugin sends it as `x-goog-user-project`
  like Google's own libraries do, and the identity needs `serviceusage.services.use` on it.

How the endpoint is built: `https://{host}/v1/projects/{project}/locations/{location}/publishers/google/models/{model}:generateContent`
(or `:streamGenerateContent?alt=sse`), where `{host}` is `aiplatform.googleapis.com` for `global`,
`aiplatform.us.rep.googleapis.com` / `aiplatform.eu.rep.googleapis.com` for `us` / `eu`, and
`{location}-aiplatform.googleapis.com` otherwise. A bare model id such as `gemini-3.5-flash-lite`
is the recommended form: it is placed under `publishers/google/models/`. A route id such as
`publishers/google/models/gemini-3-flash`, `<publisher>/<model>` or a full
`projects/.../locations/.../publishers/.../models/...` name is also accepted, but the plugin's
name rule for thinking settings does not parse route ids, so use
`rag.llm.gemini.thinking.level.enabled` for them exactly as described in
[Classifying an unrecognized model id](#classifying-an-unrecognized-model-id). Check that the model
you choose is served in the location you choose; some models, especially previews, are offered only
in `global`.

Behavior worth knowing:

- Tokens are fetched on the first request, cached until about five minutes before they expire and
  renewed by one thread at a time. They are attached to every attempt, so a call that retries for
  minutes does not keep sending an expired token. A `401` drops the cached token. If a renewal fails
  while the old token is still valid, the old token is used.
- The availability check does not call Google. In `adc` mode it checks locally that credentials can be
  found and the project and location are usable; only when no credentials file exists does it ask the
  metadata server (a short timeout, not repeated for 30 seconds after a failure; failures are logged
  at DEBUG only). It does not need an API key. A missing or rejected credential therefore shows
  up as an `auth_error` on the first chat request, with a message that names the cause and carries no secret.
- The chat client runs in the Fess web application, so environment variables set for that process are
  enough. Content chunk embedding (below) is **not** covered by `auth.type`: it still needs an API key.

> **Not verified against the live service.** The implementation follows Google's documentation and
> Google's own client library, and its tests run against local mock servers for the token endpoint,
> the metadata server and the model endpoint. It has not been run against Google Cloud. Please report
> what you find.

### Extended Thinking

The plugin automatically translates a single request-level `thinkingBudget` (integer token allowance) to whatever shape the resolved model expects:

- **Gemini 2.x** (e.g. `gemini-2.5-flash`) – sent as `thinkingConfig.thinkingBudget` (integer).
- **Gemini 3.x** (e.g. `gemini-3.6-flash`, `gemini-3.5-flash-lite`, `gemini-3.1-pro-preview`) – sent as `thinkingConfig.thinkingLevel` with bucket mapping `<=0 → MINIMAL` (only for the models Google's [thinking-levels table](https://ai.google.dev/gemini-api/docs/thinking) lists with `minimal`: `gemini-3-flash*`, `gemini-3.1-flash-lite*`, `gemini-3.5-flash-lite*` and `gemini-3.6-flash*`) or `LOW` (every other id, e.g. Pro and `gemini-3.8-flash`, which do not list `minimal`), `<=4096 → MEDIUM`, `>4096 → HIGH`. `thinkingLevel` and `thinkingBudget` are alternatives per [Google's API documentation](https://ai.google.dev/docs).

Thinking parts (response parts marked `thought: true`) are automatically filtered out before the visible response is delivered. Override per prompt type via `rag.llm.gemini.<type>.thinking.budget`, `rag.llm.gemini.<type>.temperature` and `rag.llm.gemini.<type>.max.tokens` (the visible-output cap; setting `<type>.max.tokens` explicitly also skips the thinking-headroom addition below).

The built-in per-prompt-type visible-output budgets (the `maxOutputTokens` default, before any
headroom) are:

| Prompt type | Visible-output default |
|-------------|------------------------|
| `evaluation`, `queryregeneration` | 256 |
| `intent`, `unclear`, `noresults`, `docnotfound` | 512 |
| `direct`, `faq` | 2048 |
| `summary`, `searchsummary` | 4096 |
| `answer` | 8192 |

They are sized for non-English (e.g. Japanese) responses, where 1 character ≈ 1–2 tokens.

Because Gemini 3.x models always spend some tokens on thinking — even at the lowest `thinkingLevel` bucket — the plugin adds an extra 1024 tokens of thinking headroom on top of each prompt type's visible-output budget by default, so responses do not truncate with `finishReason=MAX_TOKENS`. So a Gemini 3.x `answer` request defaults to `maxOutputTokens=9216`, a Gemini 2.x one to `8192`.

Which of the three behaviours above applies to a given model id is normally inferred from the name (`gemini-3-*`, `gemini-3.*`, or exactly `gemini-3`); each can also be forced explicitly:

| Property | Overrides | `auto` resolves to |
|----------|-----------|--------------------|
| `rag.llm.gemini.thinking.level.enabled` | Send `thinkingConfig.thinkingLevel` instead of `thinkingConfig.thinkingBudget` | the model id is Gemini 3 |
| `rag.llm.gemini.thinking.minimal.enabled` | Allow `MINIMAL` as the lowest `thinkingLevel` (otherwise `LOW`) | `thinking.level.enabled` resolved to true **and** the model id is one the thinking-levels docs list with `minimal` (see above); any other id gets `LOW` |
| `rag.llm.gemini.thinking.headroom.enabled` | Add the 1024-token thinking headroom to the per-prompt-type default `maxOutputTokens` | `thinking.level.enabled` resolved to true |

Both halves of the name rule are matched case-insensitively, so `GEMINI-3-FLASH` classifies exactly as `gemini-3-flash` does; the `minimal` list is matched against the last `/`-separated segment of the id, so `publishers/google/models/gemini-3-flash` is treated like `gemini-3-flash`. With every key left at `auto` the chained rows above are exactly the name rule too, since `thinking.level.enabled` then resolves to "the model id is Gemini 3".

Each takes `auto` (the default), `true` or `false`, case-insensitively; a blank value is treated as `auto`, and any other unrecognized value also falls back to `auto` (logging a one-time warning per key/value) rather than `false`, so a typo cannot silently disable a capability. Surrounding whitespace never matters — the config channel returns values already trimmed, and the plugin trims again defensively — so `...enabled=true ` reads as `true`. See [Classifying an unrecognized model id](#classifying-an-unrecognized-model-id) for when and how to use them.

`thinking.level.enabled` is the classification key: set it, and the other two follow it on `auto`.
Forcing it to `true` on a model id the name rule does not recognise therefore also turns the
thinking headroom on (so the reply is not truncated) and picks that id's lowest thinking level —
`MINIMAL` when the id is on the documented `minimal` list, `LOW` otherwise, which is what Gemini 3 Pro and `gemini-3.8-flash` accept. Set
`thinking.headroom.enabled` or `thinking.minimal.enabled` explicitly only when you need to
override that derived answer; each remains independently forceable to `true` or `false`.

A model whose docs list `minimal` but which is not in the plugin's list yet (a newer Flash id, say) is sent `LOW` on `auto`, because `LOW` is accepted by every text model in the table while `minimal` is not. Set `thinking.minimal.enabled=true` to send `MINIMAL` for the configured model. Conversely, `thinking.minimal.enabled=false` is the way to reach `LOW` on a model that does list `minimal`: `LOW` has no bucket of its own for a positive `thinkingBudget` (`<=4096` maps to `MEDIUM`, `>4096` to `HIGH`).

### Classifying an unrecognized model id

`isGemini3` only recognises ids that start with `gemini-3-` or `gemini-3.`, or that equal `gemini-3` exactly (case-insensitively). A future `gemini-4*` id, or a Vertex/gateway route id such as `publishers/google/models/gemini-3-flash`, does not match, so `usesThinkingLevel`, `supportsMinimalThinking` and `usesThinkingHeadroom` all fall back to their Gemini 2.x behaviour unless overridden. Classify such an id with `thinking.level.enabled` — for example, a Gemini-3-generation Flash model reached through a gateway route id the name rule cannot parse:

```properties
rag.llm.gemini.api.url=https://my-gemini-gateway.example.com/v1beta
rag.llm.gemini.model=publishers/google/models/gemini-3-flash
rag.llm.gemini.thinking.level.enabled=true
```

That one line is enough: the headroom follows it, and the level chosen at a non-positive budget
still keys off the route id, so this Flash route gets `MINIMAL` while
`publishers/google/models/gemini-3-pro` — same single line — gets `LOW`, the level Pro accepts.
Add `thinking.headroom.enabled` or `thinking.minimal.enabled` only to override one of those.

Notes:

- The keys above live in `fess_config.properties` and are resolved through `getOrDefault`, the same channel as every other `rag.llm.gemini.*` property, so `-Dfess.config.rag.llm.gemini.<key>=<value>` also works as a JVM-level override. Restart Fess after changing any of them.
- Setting `thinking.headroom.enabled=false` for a model that actually needs the headroom means the 1024 tokens are never added, so the per-prompt-type `maxOutputTokens` budget ends up smaller than the model needs. What this codebase verifies is how the client *handles* a truncated reply, not what the live API returns: given a successful HTTP `200` whose body carries `finishReason=MAX_TOKENS`, the client delivers the partial text and logs a WARN rather than throwing. Since truncation is not signalled by an HTTP status, that WARN is the symptom to look for.
- Where to see it: the plugin logs a WARN on `org.codelibs.fess.llm.gemini` whenever a response ends on anything other than `STOP` or `FINISH_REASON_UNSPECIFIED` (both of which are treated as normal completions). Look for `[LLM:GEMINI] Chat finished abnormally. finishReason=MAX_TOKENS, ...` (non-streaming) or `[LLM:GEMINI] Stream finished abnormally. ... finishReason=MAX_TOKENS, ...` (streaming); both carry the `model=` that produced it. The streaming INFO line `[LLM:GEMINI] Stream completed.` additionally reports `candidatesTokens` and `thoughtsTokens`, which show how much of the budget the thinking spend consumed. No DEBUG level is needed for either WARN.
- This plugin's tests run entirely against a mock server, so no claim is made here about how the live Gemini API responds to an unexpected `thinkingLevel` / `thinkingBudget` field beyond the two fields being alternatives per Google's documentation, cited above.

## Features

- **Intent Detection** - Determines user intent (search, summary, FAQ, unclear) and generates Lucene queries
- **Answer Generation** - Generates answers based on search results with citation support
- **Document Summarization** - Summarizes specific documents
- **FAQ Handling** - Provides direct, concise answers to FAQ-type questions
- **Relevance Evaluation** - Identifies the most relevant documents for answer generation
- **Streaming Support** - Real-time response streaming via Server-Sent Events (`?alt=sse`)
- **Availability Checking** - Validates API availability at configurable intervals
- **Extended Thinking** - Model-aware thinking config: integer `thinkingBudget` for Gemini 2.x and bucketed `thinkingLevel` (`MINIMAL`/`LOW`/`MEDIUM`/`HIGH`) for Gemini 3.x, each behaviour independently overridable (see [Extended Thinking](#extended-thinking))

## Gemini API Endpoints Used

With an API key, supplied via the `x-goog-api-key` request header on every call (it is not appended to the URL):

- `GET /models` - Lists available models for availability checking
- `POST /models/{model}:generateContent` - Performs chat completion
- `POST /models/{model}:streamGenerateContent?alt=sse` - Performs streaming chat completion (Server-Sent Events)

With `auth.type=adc` (bearer token, see [Authentication with ADC / Vertex AI](#authentication-with-adc--vertex-ai)); there is no model listing call:

- `POST /v1/projects/{project}/locations/{location}/publishers/google/models/{model}:generateContent`
- `POST /v1/projects/{project}/locations/{location}/publishers/google/models/{model}:streamGenerateContent?alt=sse`

## Development

### Building from Source

```bash
mvn clean package
```

### Running Tests

```bash
mvn test
```

## License

Apache License 2.0
