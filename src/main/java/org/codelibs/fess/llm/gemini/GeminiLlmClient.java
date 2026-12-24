/*
 * Copyright 2012-2025 CodeLibs Project and the Others.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND,
 * either express or implied. See the License for the specific language
 * governing permissions and limitations under the License.
 */
package org.codelibs.fess.llm.gemini;

import java.io.BufferedReader;
import java.io.IOException;
import java.io.InputStreamReader;
import java.io.InterruptedIOException;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.concurrent.ThreadLocalRandom;
import java.util.function.BooleanSupplier;
import java.util.regex.Pattern;
import java.util.stream.Collectors;

import org.apache.hc.client5.http.ConnectTimeoutException;
import org.apache.hc.client5.http.classic.methods.HttpGet;
import org.apache.hc.client5.http.classic.methods.HttpPost;
import org.apache.hc.client5.http.classic.methods.HttpUriRequestBase;
import org.apache.hc.core5.http.ContentType;
import org.apache.hc.core5.http.ParseException;
import org.apache.hc.core5.http.io.entity.EntityUtils;
import org.apache.hc.core5.http.io.entity.StringEntity;
import org.apache.logging.log4j.LogManager;
import org.apache.logging.log4j.Logger;
import org.codelibs.core.lang.StringUtil;
import org.codelibs.fess.Constants;
import org.codelibs.fess.exception.FessSystemException;
import org.codelibs.fess.gemini.GeminiApiUrl;
import org.codelibs.fess.llm.AbstractLlmClient;
import org.codelibs.fess.llm.LlmChatRequest;
import org.codelibs.fess.llm.LlmChatResponse;
import org.codelibs.fess.llm.LlmException;
import org.codelibs.fess.llm.LlmMessage;
import org.codelibs.fess.llm.LlmStreamCallback;
import org.codelibs.fess.llm.LlmUsage;
import org.codelibs.fess.util.ComponentUtil;
import org.codelibs.fess.util.CredentialUrlUtil;

import tools.jackson.core.JacksonException;
import tools.jackson.databind.JsonNode;

/**
 * LLM client implementation for Google Gemini API.
 *
 * Google Gemini provides cloud-based LLM services including Gemini models.
 * This client supports both synchronous and streaming chat completions.
 *
 * @author FessProject
 * @see <a href="https://ai.google.dev/docs">Google AI for Developers</a>
 */
public class GeminiLlmClient extends AbstractLlmClient {

    private static final Logger logger = LogManager.getLogger(GeminiLlmClient.class);
    /** The name identifier for the Gemini LLM client. */
    protected static final String NAME = "gemini";

    /** Gemini role for model responses (equivalent to "assistant" in OpenAI). */
    protected static final String ROLE_MODEL = "model";

    /** Configuration property holding the API endpoint; named in the URL-rejection message. */
    private static final String API_URL_CONFIG_KEY = "rag.llm.gemini.api.url";

    /** Config key suffix forcing {@link #usesThinkingLevel(String)}. */
    private static final String CONFIG_THINKING_LEVEL_ENABLED = "thinking.level.enabled";
    /** Config key suffix forcing {@link #supportsMinimalThinking(String)}. */
    private static final String CONFIG_THINKING_MINIMAL_ENABLED = "thinking.minimal.enabled";
    /** Config key suffix forcing {@link #usesThinkingHeadroom(String)}. */
    private static final String CONFIG_THINKING_HEADROOM_ENABLED = "thinking.headroom.enabled";

    /**
     * Gemini 3 text model ids that Google's thinking-levels table lists with {@code minimal} among
     * their supported levels (optionally followed by a {@code -preview*}, {@code -latest} or
     * numeric revision suffix). Every other id, including a Flash model the table lists without
     * {@code minimal} such as {@code gemini-3.8-flash}, is sent {@code LOW}, which every listed
     * text model accepts. Source: https://ai.google.dev/gemini-api/docs/thinking
     */
    private static final Pattern MINIMAL_THINKING_MODEL = Pattern
            .compile("(gemini-3-flash|gemini-3\\.1-flash-lite|gemini-3\\.5-flash-lite|gemini-3\\.6-flash)(-preview.*|-latest|-\\d+)?");

    /**
     * Summary of a single streamChat invocation. Exposed for diagnostics, not part of the LLM SPI.
     */
    public static final class StreamSummary {
        /** Number of text chunks delivered to the callback. */
        public final int chunkCount;
        /** Number of complete JSON objects parsed from the stream. */
        public final int objectCount;
        /** Last observed {@code finishReason} value, or {@code null} if none was reported. */
        public final String finishReason;
        /** Last observed top-level {@code responseId} value, or {@code null} if none was reported. */
        public final String responseId;
        /** Last observed {@code promptTokenCount}, or {@code null} if absent. */
        public final Integer promptTokenCount;
        /** Last observed {@code cachedContentTokenCount}, or {@code null} if absent. */
        public final Integer cachedContentTokenCount;
        /** Last observed {@code candidatesTokenCount}, or {@code null} if absent. */
        public final Integer candidatesTokenCount;
        /** Last observed {@code thoughtsTokenCount}, or {@code null} if absent. */
        public final Integer thoughtsTokenCount;
        /** Last observed {@code totalTokenCount}, or {@code null} if absent. */
        public final Integer totalTokenCount;
        /** Milliseconds from request start to first text chunk. */
        public final long firstChunkMs;
        /** Total milliseconds from request start to stream end. */
        public final long elapsedMs;

        StreamSummary(final int chunkCount, final int objectCount, final String finishReason, final String responseId,
                final Integer promptTokenCount, final Integer cachedContentTokenCount, final Integer candidatesTokenCount,
                final Integer thoughtsTokenCount, final Integer totalTokenCount, final long firstChunkMs, final long elapsedMs) {
            this.chunkCount = chunkCount;
            this.objectCount = objectCount;
            this.finishReason = finishReason;
            this.responseId = responseId;
            this.promptTokenCount = promptTokenCount;
            this.cachedContentTokenCount = cachedContentTokenCount;
            this.candidatesTokenCount = candidatesTokenCount;
            this.thoughtsTokenCount = thoughtsTokenCount;
            this.totalTokenCount = totalTokenCount;
            this.firstChunkMs = firstChunkMs;
            this.elapsedMs = elapsedMs;
        }
    }

    /** The {@code auth.type=adc} (Vertex AI) half of this client. */
    private final GeminiAdcSupport adcSupport = new GeminiAdcSupport(this::getConfigString, this::getEnv, this::getHttpClient);

    /** Test hook; not thread-safe. Set once before invoking streamChat from a single thread. */
    private java.util.function.Consumer<StreamSummary> streamSummaryConsumer;

    /**
     * Test hook: receives the per-call {@link StreamSummary} right after the completion log line.
     *
     * @param consumer summary consumer; pass {@code null} to clear.
     */
    void setStreamSummaryConsumer(final java.util.function.Consumer<StreamSummary> consumer) {
        this.streamSummaryConsumer = consumer;
    }

    /**
     * Default constructor.
     */
    public GeminiLlmClient() {
        // Default constructor
    }

    @Override
    public String getName() {
        return NAME;
    }

    @Override
    protected boolean checkAvailabilityNow() {
        if (adcSupport.isAdcMode()) {
            return adcSupport.isAvailable();
        }
        final String apiUrl = getApiUrl();
        // Checked before the API key, because an operator who put credentials in the URL has
        // usually left the key unset; reporting only "apiKey is blank" would hide the real problem.
        if (reportUserInfoApiUrl(apiUrl)) {
            return false;
        }
        final String apiKey = getApiKey();
        if (StringUtil.isBlank(apiKey)) {
            if (logger.isDebugEnabled()) {
                logger.debug("[LLM:GEMINI] Gemini is not available. apiKey is blank");
            }
            return false;
        }
        if (StringUtil.isBlank(apiUrl)) {
            if (logger.isDebugEnabled()) {
                logger.debug("[LLM:GEMINI] Gemini is not available. apiUrl is blank");
            }
            return false;
        }
        final String maskedUrl = maskApiKeyInUrl(apiUrl);
        try {
            final String url = apiUrl + "/models";
            final HttpGet request = GeminiApiUrl.createGet(url, API_URL_CONFIG_KEY);
            request.addHeader("x-goog-api-key", apiKey);
            try (var response = getHttpClient().execute(request)) {
                final int statusCode = response.getCode();
                final boolean available = statusCode >= 200 && statusCode < 300;
                if (logger.isDebugEnabled()) {
                    logger.debug("[LLM:GEMINI] Gemini availability check. url={}, statusCode={}, available={}", maskedUrl, statusCode,
                            available);
                }
                return available;
            }
        } catch (final Exception e) {
            if (logger.isDebugEnabled()) {
                // The URI-rejection message no longer carries the URL at all; masking here as well
                // covers any other exception on this branch whose message may quote it.
                logger.debug("[LLM:GEMINI] Gemini is not available. url={}, error={}", maskedUrl, maskApiKeyInUrl(e.getMessage()));
            }
            return false;
        }
    }

    @Override
    public LlmChatResponse chat(final LlmChatRequest request) {
        requireNoUserInfoApiUrl();
        prepareAuth();
        final String model = getModelName(request);
        final String url = buildApiUrl(model, false);
        final Map<String, Object> requestBody = buildRequestBody(request);
        final long startTime = System.currentTimeMillis();

        if (logger.isDebugEnabled()) {
            logger.debug("[LLM:GEMINI] Sending chat request to Gemini. url={}, model={}, messageCount={}", maskApiKeyInUrl(url), model,
                    request.getMessages().size());
        }

        try {
            final String json = objectMapper.writeValueAsString(requestBody);
            if (logger.isDebugEnabled()) {
                logger.debug("[LLM:GEMINI] requestBody={}", json);
            }
            final HttpPost httpRequest = GeminiApiUrl.createPost(url, API_URL_CONFIG_KEY);
            httpRequest.setEntity(new StringEntity(json, ContentType.APPLICATION_JSON));

            return executeWithRetry("chat", () -> {
                applyAuth(httpRequest);
                try (var response = getHttpClient().execute(httpRequest)) {
                    final int statusCode = response.getCode();
                    if (statusCode < 200 || statusCode >= 300) {
                        String errorBody = "";
                        if (response.getEntity() != null) {
                            try {
                                errorBody = EntityUtils.toString(response.getEntity());
                            } catch (final IOException e) {
                                // ignore
                            }
                        }
                        logger.warn("[LLM:GEMINI] API error. url={}, statusCode={}, message={}, body={}", maskApiKeyInUrl(url), statusCode,
                                response.getReasonPhrase(), errorBody);
                        adcSupport.onResponseStatus(statusCode);
                        if (isRetryableStatus(statusCode)) {
                            throw new RetryableHttpException(statusCode, response.getReasonPhrase());
                        }
                        throw new LlmException("Gemini API error: " + statusCode + " " + response.getReasonPhrase(),
                                resolveErrorCode(statusCode));
                    }

                    final String responseBody = response.getEntity() != null ? EntityUtils.toString(response.getEntity()) : "";
                    if (logger.isDebugEnabled()) {
                        logger.debug("[LLM:GEMINI] responseBody={}", responseBody);
                    }
                    final JsonNode jsonNode = objectMapper.readTree(responseBody);

                    final LlmChatResponse chatResponse = new LlmChatResponse();
                    if (jsonNode.has("candidates") && jsonNode.get("candidates").isArray() && jsonNode.get("candidates").size() > 0) {
                        final JsonNode firstCandidate = jsonNode.get("candidates").get(0);
                        if (firstCandidate.has("content") && firstCandidate.get("content").has("parts")) {
                            final JsonNode parts = firstCandidate.get("content").get("parts");
                            if (parts.isArray()) {
                                final StringBuilder textContent = new StringBuilder();
                                for (int i = 0; i < parts.size(); i++) {
                                    final JsonNode part = parts.get(i);
                                    // Skip thinking parts
                                    if (part.has("thought") && part.get("thought").asBoolean(false)) {
                                        continue;
                                    }
                                    if (part.has("text")) {
                                        textContent.append(part.get("text").asText());
                                    }
                                }
                                if (textContent.length() > 0) {
                                    chatResponse.setContent(textContent.toString());
                                }
                            }
                        }
                        if (firstCandidate.has("finishReason") && !firstCandidate.get("finishReason").isNull()) {
                            chatResponse.setFinishReason(firstCandidate.get("finishReason").asText());
                        }
                    }
                    if (jsonNode.has("modelVersion")) {
                        chatResponse.setModel(jsonNode.get("modelVersion").asText());
                    } else {
                        chatResponse.setModel(model);
                    }
                    Integer cachedTokens = null;
                    if (jsonNode.has("usageMetadata")) {
                        final JsonNode usage = jsonNode.get("usageMetadata");
                        if (usage.has("promptTokenCount")) {
                            chatResponse.setPromptTokens(usage.get("promptTokenCount").asInt());
                        }
                        if (usage.has("cachedContentTokenCount")) {
                            cachedTokens = usage.get("cachedContentTokenCount").asInt();
                        }
                        if (usage.has("candidatesTokenCount")) {
                            chatResponse.setCompletionTokens(usage.get("candidatesTokenCount").asInt());
                        }
                        if (usage.has("totalTokenCount")) {
                            chatResponse.setTotalTokens(usage.get("totalTokenCount").asInt());
                        }
                    }
                    String responseId = null;
                    if (jsonNode.has("responseId") && !jsonNode.get("responseId").isNull()) {
                        responseId = jsonNode.get("responseId").asText();
                    }

                    logger.info(
                            "[LLM:GEMINI] Chat response received. model={}, responseId={}, promptTokens={}, cachedContentTokens={}, completionTokens={}, totalTokens={}, contentLength={}, elapsedTime={}ms",
                            chatResponse.getModel(), responseId, chatResponse.getPromptTokens(), cachedTokens,
                            chatResponse.getCompletionTokens(), chatResponse.getTotalTokens(),
                            chatResponse.getContent() != null ? chatResponse.getContent().length() : 0,
                            System.currentTimeMillis() - startTime);
                    if (isAbnormalFinishReason(chatResponse.getFinishReason())) {
                        logger.warn("[LLM:GEMINI] Chat finished abnormally. finishReason={}, contentLength={}, model={}",
                                chatResponse.getFinishReason(), chatResponse.getContent() != null ? chatResponse.getContent().length() : 0,
                                chatResponse.getModel());
                    }
                    if (jsonNode.has("promptFeedback")) {
                        final JsonNode pf = jsonNode.get("promptFeedback");
                        if (pf.has("blockReason") && !pf.get("blockReason").isNull()) {
                            logger.warn("[LLM:GEMINI] Prompt blocked. blockReason={}, safetyRatings={}, model={}",
                                    pf.get("blockReason").asText(), stringifySafetyRatings(pf), chatResponse.getModel());
                        }
                    }
                    if (isAbnormalFinishReason(chatResponse.getFinishReason()) && jsonNode.has("candidates")
                            && jsonNode.get("candidates").size() > 0) {
                        final JsonNode firstCandidate = jsonNode.get("candidates").get(0);
                        final String safetyDetail = stringifySafetyRatings(firstCandidate);
                        if (safetyDetail != null) {
                            logger.warn("[LLM:GEMINI] Candidate safety ratings. finishReason={}, safetyRatings={}, model={}",
                                    chatResponse.getFinishReason(), safetyDetail, chatResponse.getModel());
                        }
                    }

                    return chatResponse;
                }
            });
        } catch (final LlmException e) {
            throw e;
        } catch (final RetryableHttpException e) {
            // Defensive: executeWithRetry consumes RetryableHttpException, so this should never fire today.
            // Documents intent and protects future refactors.
            throw new LlmException("Gemini API retryable exhausted", LlmException.ERROR_CONNECTION, e);
        } catch (final Exception e) {
            logger.warn("[LLM:GEMINI] Failed to call Gemini API. url={}, error={}", maskApiKeyInUrl(url), e.getMessage(), e);
            throw new LlmException("Failed to call Gemini API", transportErrorCode(e), e);
        }
    }

    @Override
    public void streamChat(final LlmChatRequest request, final LlmStreamCallback callback) {
        try {
            requireNoUserInfoApiUrl();
            prepareAuth();
        } catch (final LlmException e) {
            // Mirrors the LlmException handling below: the callback owns the user-visible error.
            callback.onError(e);
            throw e;
        }
        final String model = getModelName(request);
        final String url = buildApiUrl(model, true);
        final Map<String, Object> requestBody = buildRequestBody(request);
        final long startTime = System.currentTimeMillis();

        if (logger.isDebugEnabled()) {
            logger.debug("[LLM:GEMINI] Starting streaming chat request to Gemini. url={}, model={}, messageCount={}", maskApiKeyInUrl(url),
                    model, request.getMessages().size());
        }

        try {
            final String json = objectMapper.writeValueAsString(requestBody);
            if (logger.isDebugEnabled()) {
                logger.debug("[LLM:GEMINI] requestBody={}", json);
            }
            final HttpPost httpRequest = GeminiApiUrl.createPost(url, API_URL_CONFIG_KEY);
            httpRequest.setEntity(new StringEntity(json, ContentType.APPLICATION_JSON));

            executeWithRetry("streamChat", () -> {
                applyAuth(httpRequest);
                try (var response = getHttpClient().execute(httpRequest)) {
                    final int statusCode = response.getCode();
                    if (logger.isDebugEnabled()) {
                        final var ctHeader = response.getFirstHeader("Content-Type");
                        logger.debug("[LLM:GEMINI] streamGenerateContent http response. statusCode={}, contentType={}", statusCode,
                                ctHeader != null ? ctHeader.getValue() : null);
                    }
                    if (statusCode < 200 || statusCode >= 300) {
                        String errorBody = "";
                        if (response.getEntity() != null) {
                            try {
                                errorBody = EntityUtils.toString(response.getEntity());
                            } catch (final IOException | ParseException e) {
                                // ignore
                            }
                        }
                        logger.warn("[LLM:GEMINI] Streaming API error. url={}, statusCode={}, message={}, body={}", maskApiKeyInUrl(url),
                                statusCode, response.getReasonPhrase(), errorBody);
                        adcSupport.onResponseStatus(statusCode);
                        if (isRetryableStatus(statusCode)) {
                            throw new RetryableHttpException(statusCode, response.getReasonPhrase());
                        }
                        throw new LlmException("Gemini API error: " + statusCode + " " + response.getReasonPhrase(),
                                resolveErrorCode(statusCode));
                    }

                    if (response.getEntity() == null) {
                        logger.warn("[LLM:GEMINI] Empty response from Gemini streaming API. url={}", maskApiKeyInUrl(url));
                        throw new LlmException("Empty response from Gemini");
                    }

                    int chunkCount = 0;
                    int objectCount = 0;
                    long firstChunkTime = 0;
                    String lastFinishReason = null;
                    String lastResponseId = null;
                    String lastBlockReason = null;
                    String lastSafetyRatings = null;
                    Integer promptTokenCount = null;
                    Integer cachedContentTokenCount = null;
                    Integer candidatesTokenCount = null;
                    Integer thoughtsTokenCount = null;
                    Integer totalTokenCount = null;
                    String lastModelVersion = null;
                    // Set by a finishReason or [DONE]; some compatible servers send only one of them.
                    boolean streamDone = false;
                    try (BufferedReader reader =
                            new BufferedReader(new InputStreamReader(response.getEntity().getContent(), StandardCharsets.UTF_8))) {
                        final StringBuilder jsonBuffer = new StringBuilder();
                        int braceDepth = 0;
                        boolean inString = false;

                        String line;
                        try {
                            while ((line = reader.readLine()) != null && !streamDone) {
                                if (StringUtil.isBlank(line)) {
                                    continue;
                                }
                                // SSE comment line, e.g. ": keepalive"
                                if (line.charAt(0) == ':') {
                                    continue;
                                }
                                // SSE terminator sometimes used by proxies / older deployments
                                final String trimmed = line.trim();
                                if ("data: [DONE]".equals(trimmed) || "[DONE]".equals(trimmed)) {
                                    streamDone = true;
                                    continue;
                                }

                                for (int ci = 0; ci < line.length() && !streamDone; ci++) {
                                    final char c = line.charAt(ci);

                                    if (braceDepth == 0) {
                                        // Outside JSON object - skip array-level delimiters
                                        if (c == '{') {
                                            braceDepth = 1;
                                            jsonBuffer.setLength(0);
                                            jsonBuffer.append(c);
                                        }
                                        continue;
                                    }

                                    // Inside JSON object
                                    jsonBuffer.append(c);

                                    if (inString) {
                                        if (c == '\\') {
                                            // Escape sequence - append next char(s) and skip
                                            ci++;
                                            if (ci < line.length()) {
                                                final char escaped = line.charAt(ci);
                                                jsonBuffer.append(escaped);
                                                if (escaped == 'u') {
                                                    // Unicode escape sequence - skip 4 hex digits
                                                    final int end = Math.min(ci + 4, line.length() - 1);
                                                    for (int ui = ci + 1; ui <= end; ui++) {
                                                        jsonBuffer.append(line.charAt(ui));
                                                    }
                                                    ci = end;
                                                }
                                            }
                                        } else if (c == '"') {
                                            inString = false;
                                        }
                                    } else {
                                        if (c == '"') {
                                            inString = true;
                                        } else if (c == '{') {
                                            braceDepth++;
                                        } else if (c == '}') {
                                            braceDepth--;
                                            if (braceDepth == 0) {
                                                // Complete JSON object accumulated
                                                final String jsonStr = jsonBuffer.toString();
                                                jsonBuffer.setLength(0);

                                                try {
                                                    final JsonNode jsonNode = objectMapper.readTree(jsonStr);
                                                    objectCount++;
                                                    if (logger.isDebugEnabled()) {
                                                        logger.debug("[LLM:GEMINI] streamObject#{} json={}", objectCount, jsonStr);
                                                    }
                                                    // A failure after HTTP 200 can only be reported inside the stream.
                                                    if (jsonNode.hasNonNull("error")) {
                                                        final JsonNode error = jsonNode.get("error");
                                                        // code is the HTTP status the failure stands for.
                                                        final int code = error.path("code").asInt(0);
                                                        logger.warn(
                                                                "[LLM:GEMINI] Stream error event. responseId={}, code={}, status={}, message={}",
                                                                lastResponseId, code, error.path("status").asText(""),
                                                                truncateForLog(error.path("message").asText("")));
                                                        // As when retries run out, a server error means the service is unavailable.
                                                        throw new LlmException("Gemini API stream error: " + code,
                                                                code != 429 && isRetryableStatus(code)
                                                                        ? LlmException.ERROR_SERVICE_UNAVAILABLE
                                                                        : resolveErrorCode(code));
                                                    }
                                                    if (jsonNode.has("responseId") && !jsonNode.get("responseId").isNull()) {
                                                        lastResponseId = jsonNode.get("responseId").asText();
                                                    }
                                                    if (jsonNode.hasNonNull("modelVersion")) {
                                                        lastModelVersion = jsonNode.get("modelVersion").asText();
                                                    }
                                                    if (jsonNode.has("promptFeedback")) {
                                                        final JsonNode pf = jsonNode.get("promptFeedback");
                                                        if (pf.has("blockReason") && !pf.get("blockReason").isNull()) {
                                                            lastBlockReason = pf.get("blockReason").asText();
                                                        }
                                                    }
                                                    if (jsonNode.has("usageMetadata")) {
                                                        final JsonNode usage = jsonNode.get("usageMetadata");
                                                        if (usage.has("promptTokenCount")) {
                                                            promptTokenCount = usage.get("promptTokenCount").asInt();
                                                        }
                                                        if (usage.has("cachedContentTokenCount")) {
                                                            cachedContentTokenCount = usage.get("cachedContentTokenCount").asInt();
                                                        }
                                                        if (usage.has("candidatesTokenCount")) {
                                                            candidatesTokenCount = usage.get("candidatesTokenCount").asInt();
                                                        }
                                                        if (usage.has("thoughtsTokenCount")) {
                                                            thoughtsTokenCount = usage.get("thoughtsTokenCount").asInt();
                                                        }
                                                        if (usage.has("totalTokenCount")) {
                                                            totalTokenCount = usage.get("totalTokenCount").asInt();
                                                        }
                                                    }

                                                    boolean done = false;
                                                    if (jsonNode.has("candidates") && jsonNode.get("candidates").isArray()
                                                            && jsonNode.get("candidates").size() > 0) {
                                                        final JsonNode firstCandidate = jsonNode.get("candidates").get(0);
                                                        final String safetyDetail = stringifySafetyRatings(firstCandidate);
                                                        if (safetyDetail != null) {
                                                            lastSafetyRatings = safetyDetail;
                                                        }
                                                        final String reason = extractFinishReason(firstCandidate);
                                                        if (reason != null) {
                                                            lastFinishReason = reason;
                                                            done = true;
                                                        }

                                                        if (firstCandidate.has("content") && firstCandidate.get("content").has("parts")) {
                                                            final JsonNode parts = firstCandidate.get("content").get("parts");
                                                            boolean textSent = false;
                                                            if (parts.isArray()) {
                                                                for (int pi = 0; pi < parts.size(); pi++) {
                                                                    final JsonNode part = parts.get(pi);
                                                                    // Skip thinking parts
                                                                    if (part.has("thought") && part.get("thought").asBoolean(false)) {
                                                                        continue;
                                                                    }
                                                                    if (part.has("text")) {
                                                                        callback.onChunk(part.get("text").asText(), done);
                                                                        if (chunkCount == 0) {
                                                                            firstChunkTime = System.currentTimeMillis() - startTime;
                                                                        }
                                                                        chunkCount++;
                                                                        textSent = true;
                                                                    }
                                                                }
                                                            }
                                                            if (done && !textSent) {
                                                                callback.onChunk("", true);
                                                            }
                                                        } else if (done) {
                                                            callback.onChunk("", true);
                                                        }

                                                        if (done) {
                                                            streamDone = true;
                                                        }
                                                    }
                                                } catch (final JacksonException e) {
                                                    logger.warn("[LLM:GEMINI] Failed to parse streaming response. json={}", jsonStr, e);
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        } catch (final IOException | RuntimeException e) {
                            // Closing the reader would otherwise read the rest of the answer to its end (HttpCore
                            // drains an unfinished entity to reuse the connection), so Gemini would keep generating
                            // an answer nobody reads.
                            httpRequest.cancel();
                            throw e;
                        }
                    }

                    // A blocked prompt has no candidate to carry a finishReason, so blockReason completes the reply too.
                    if (!streamDone && lastBlockReason == null) {
                        logger.warn(
                                "[LLM:GEMINI] Stream ended without finishReason or [DONE]. responseId={}, chunkCount={}, objectCount={}",
                                lastResponseId, chunkCount, objectCount);
                        throw new LlmException("Gemini API stream ended without finishReason or [DONE]",
                                LlmException.ERROR_INVALID_RESPONSE);
                    }

                    final long elapsed = System.currentTimeMillis() - startTime;
                    logger.info(
                            "[LLM:GEMINI] Stream completed. chunkCount={}, objectCount={}, firstChunkMs={}, elapsedTime={}ms, responseId={}, finishReason={}, promptTokens={}, cachedContentTokens={}, candidatesTokens={}, thoughtsTokens={}, totalTokens={}",
                            chunkCount, objectCount, firstChunkTime, elapsed, lastResponseId, lastFinishReason, promptTokenCount,
                            cachedContentTokenCount, candidatesTokenCount, thoughtsTokenCount, totalTokenCount);
                    if (isAbnormalFinishReason(lastFinishReason)) {
                        logger.warn(
                                "[LLM:GEMINI] Stream finished abnormally. responseId={}, finishReason={}, chunkCount={}, candidatesTokens={}, thoughtsTokens={}, model={}",
                                lastResponseId, lastFinishReason, chunkCount, candidatesTokenCount, thoughtsTokenCount, model);
                    }
                    if (lastBlockReason != null) {
                        logger.warn("[LLM:GEMINI] Stream prompt blocked. blockReason={}, model={}", lastBlockReason, model);
                    }
                    if (isAbnormalFinishReason(lastFinishReason) && lastSafetyRatings != null) {
                        logger.warn("[LLM:GEMINI] Stream candidate safety ratings. finishReason={}, safetyRatings={}, model={}",
                                lastFinishReason, lastSafetyRatings, model);
                    }
                    if (streamSummaryConsumer != null) {
                        streamSummaryConsumer.accept(new StreamSummary(chunkCount, objectCount, lastFinishReason, lastResponseId,
                                promptTokenCount, cachedContentTokenCount, candidatesTokenCount, thoughtsTokenCount, totalTokenCount,
                                firstChunkTime, elapsed));
                    }
                    // usageMetadata carries the running totals of the whole call; without this the caller would
                    // count the call but none of its tokens (the synchronous chat() reports them through its response).
                    callback.onUsage(new LlmUsage(promptTokenCount, candidatesTokenCount, totalTokenCount,
                            lastModelVersion != null ? lastModelVersion : model));
                    return null;
                }
            }, callback);
        } catch (final LlmException e) {
            callback.onError(e);
            throw e;
        } catch (final IOException e) {
            logger.warn("[LLM:GEMINI] Failed to stream from Gemini API. url={}, error={}", maskApiKeyInUrl(url), e.getMessage(), e);
            final LlmException llmException = new LlmException("Failed to stream from Gemini API", transportErrorCode(e), e);
            callback.onError(llmException);
            throw llmException;
        } catch (final ParseException e) {
            logger.warn("[LLM:GEMINI] Failed to stream from Gemini API. url={}, error={}", maskApiKeyInUrl(url), e.getMessage(), e);
            final LlmException llmException = new LlmException("Failed to stream from Gemini API", transportErrorCode(e), e);
            callback.onError(llmException);
            throw llmException;
        }
    }

    /**
     * Gets the model name from the request or config.
     *
     * @param request the chat request
     * @return the model name
     */
    protected String getModelName(final LlmChatRequest request) {
        String model = request.getModel();
        if (StringUtil.isBlank(model)) {
            model = getModel();
        }
        return model;
    }

    /**
     * Builds the API URL for the specified model.
     *
     * @param model the model name
     * @param stream whether this is a streaming request
     * @return the complete API URL
     */
    protected String buildApiUrl(final String model, final boolean stream) {
        if (adcSupport.isAdcMode()) {
            return adcSupport.buildUrl(model, stream);
        }
        final String apiUrl = getApiUrl();
        final String action = stream ? "streamGenerateContent" : "generateContent";
        final StringBuilder url = new StringBuilder().append(apiUrl).append("/models/").append(model).append(":").append(action);
        if (stream) {
            url.append("?alt=sse");
        }
        return url.toString();
    }

    /**
     * Resolves what the authentication mode needs before a request is built. A no-op with an API key;
     * with {@code rag.llm.gemini.auth.type=adc} it fails early, in a place where the failure still
     * reaches the stream callback, when the project or location is unusable.
     *
     * @throws LlmException when the Vertex AI project or location cannot be determined
     */
    protected void prepareAuth() {
        if (adcSupport.isAdcMode()) {
            adcSupport.prepare();
        }
    }

    /**
     * Authenticates one attempt of a request: the {@code x-goog-api-key} header with an API key, or
     * {@code Authorization: Bearer} with {@code rag.llm.gemini.auth.type=adc}. Runs for every attempt, so
     * a long retry sequence never sends an expired token.
     *
     * @param httpRequest the request about to be sent
     * @throws LlmException when no access token can be obtained
     */
    protected void applyAuth(final HttpUriRequestBase httpRequest) {
        if (adcSupport.isAdcMode()) {
            adcSupport.authenticate(httpRequest);
        } else {
            httpRequest.setHeader("x-goog-api-key", getApiKey());
        }
    }

    /**
     * Reads an environment variable; a seam so that tests need not touch the real environment.
     *
     * @param name the variable name
     * @return the value, or {@code null}
     */
    protected String getEnv(final String name) {
        return System.getenv(name);
    }

    /**
     * Builds the request body for the Gemini API.
     *
     * @param request the chat request
     * @return the request body as a map
     */
    protected Map<String, Object> buildRequestBody(final LlmChatRequest request) {
        final Map<String, Object> body = new HashMap<>();

        String systemMessage = null;
        final List<LlmMessage> conversationMessages = new ArrayList<>();
        for (final LlmMessage message : request.getMessages()) {
            if (LlmMessage.ROLE_SYSTEM.equals(message.getRole())) {
                if (systemMessage == null) {
                    systemMessage = message.getContent();
                } else {
                    systemMessage = systemMessage + "\n" + message.getContent();
                }
            } else {
                conversationMessages.add(message);
            }
        }

        if (systemMessage != null) {
            final Map<String, Object> systemInstruction = new HashMap<>();
            final List<Map<String, String>> systemParts = new ArrayList<>();
            final Map<String, String> textPart = new HashMap<>();
            textPart.put("text", systemMessage);
            systemParts.add(textPart);
            systemInstruction.put("parts", systemParts);
            body.put("systemInstruction", systemInstruction);
        }

        final List<Map<String, Object>> contents = conversationMessages.stream().map(this::convertMessage).collect(Collectors.toList());
        body.put("contents", contents);

        final Map<String, Object> generationConfig = new HashMap<>();
        if (request.getTemperature() != null) {
            generationConfig.put("temperature", request.getTemperature());
        }
        if (request.getMaxTokens() != null) {
            generationConfig.put("maxOutputTokens", request.getMaxTokens());
        }
        if (request.getThinkingBudget() != null) {
            final Map<String, Object> thinkingConfig = new HashMap<>();
            final String model = getModelName(request);
            if (usesThinkingLevel(model)) {
                thinkingConfig.put("thinkingLevel", budgetToThinkingLevel(request.getThinkingBudget(), model));
            } else {
                thinkingConfig.put("thinkingBudget", request.getThinkingBudget());
            }
            generationConfig.put("thinkingConfig", thinkingConfig);
        }
        if (!generationConfig.isEmpty()) {
            body.put("generationConfig", generationConfig);
        }

        return body;
    }

    /**
     * Converts an LlmMessage to a map for the Gemini API request.
     *
     * @param message the message to convert
     * @return the message as a map
     */
    protected Map<String, Object> convertMessage(final LlmMessage message) {
        final Map<String, Object> map = new HashMap<>();

        String role = message.getRole();
        if (LlmMessage.ROLE_ASSISTANT.equals(role)) {
            role = ROLE_MODEL;
        }
        map.put("role", role);

        final List<Map<String, String>> parts = new ArrayList<>();
        final Map<String, String> textPart = new HashMap<>();
        textPart.put("text", message.getContent());
        parts.add(textPart);
        map.put("parts", parts);

        return map;
    }

    /**
     * Reports a userinfo-bearing {@code api.url} and tells the caller to treat the client as
     * unavailable.
     *
     * <p>This is deliberately a fail-closed report rather than a thrown exception. The availability
     * check is reachable from {@code init()}, which LastaDi runs as a {@code postConstruct} while
     * assembling the container: an exception escaping it aborts the assembly and stops the server
     * from starting, turning one mistyped property into a total outage. Reporting the client
     * unavailable degrades exactly the feature that cannot work, which is all a userinfo-bearing
     * URL can ever do anyway - HttpClient rejects such a request URI unconditionally, so the
     * endpoint was already unreachable; only the diagnosis changes.
     *
     * <p>The ERROR is emitted on every check that finds the URL broken - once per availability
     * check interval with the periodic probe - so the problem stays visible for as long as it
     * lasts, including when it comes back after having been fixed. It names the setting and the
     * supported alternative but never any part of the URL.
     *
     * @param apiUrl the configured API URL (may be {@code null} or blank)
     * @return {@code true} when the URL carries userinfo and no request may be issued
     */
    protected boolean reportUserInfoApiUrl(final String apiUrl) {
        if (!CredentialUrlUtil.hasUserInfo(apiUrl)) {
            return false;
        }
        logger.error("[LLM:GEMINI] Gemini is not available. {}", GeminiApiUrl.userInfoRejectionMessage(API_URL_CONFIG_KEY));
        return true;
    }

    /**
     * Refuses a userinfo-bearing {@code api.url} before a request URI is built from it.
     *
     * <p>Throwing is safe here in a way it is not in the availability check: this runs only on an
     * explicit {@code chat}/{@code streamChat} call, never during container initialization. The
     * refusal replaces an opaque failure raised deep inside HttpClient whose surrounding log lines
     * render the configured URL through a mask that whitespace in the credential defeats.
     *
     * @throws LlmException if the configured API URL carries a userinfo component
     */
    protected void requireNoUserInfoApiUrl() {
        if (CredentialUrlUtil.hasUserInfo(getApiUrl())) {
            throw new LlmException(GeminiApiUrl.userInfoRejectionMessage(API_URL_CONFIG_KEY), LlmException.ERROR_CONNECTION);
        }
    }

    /**
     * Masks credentials embedded in a URL before it reaches the log.
     *
     * <p>{@code rag.llm.gemini.api.url} may carry a credential as a query parameter - Gemini
     * documents {@code ?key=...} as an alternative to the {@code x-goog-api-key} header - and that
     * is the only credential-in-URL form this method actually has to handle in practice: a
     * userinfo-bearing URL is refused up front by {@link #reportUserInfoApiUrl(String)} and
     * {@link #requireNoUserInfoApiUrl()}, so no call site reaches a log statement with one. The
     * userinfo rule in the shared masker is kept only as a backstop for any future path that logs a
     * URL without passing a refusal first; it must not be relied on, since its pattern cannot match
     * a credential containing whitespace. The shared
     * {@link CredentialUrlUtil#maskCredentialInUrl(String)} defines exactly which forms are masked, so
     * this client and the embedding client cannot drift apart.
     *
     * @param url the URL that may contain a credential (may be {@code null})
     * @return the URL with credential values replaced by {@code ***}, or {@code null} when input is null
     */
    protected String maskApiKeyInUrl(final String url) {
        return CredentialUrlUtil.maskCredentialInUrl(url);
    }

    /**
     * Gets the Gemini API key.
     *
     * @return the API key
     */
    protected String getApiKey() {
        return ComponentUtil.getFessConfig().getOrDefault("rag.llm.gemini.api.key", "");
    }

    /**
     * Gets the Gemini API URL.
     *
     * @return the API URL
     */
    protected String getApiUrl() {
        return ComponentUtil.getFessConfig().getOrDefault(API_URL_CONFIG_KEY, "https://generativelanguage.googleapis.com/v1beta");
    }

    @Override
    protected String getModel() {
        return ComponentUtil.getFessConfig().getOrDefault("rag.llm.gemini.model", "gemini-3.5-flash-lite");
    }

    @Override
    protected int getTimeout() {
        return getConfigInt("timeout", 60000);
    }

    @Override
    protected String getConfigPrefix() {
        return "rag.llm.gemini";
    }

    @Override
    protected void applyPromptTypeParams(final LlmChatRequest request, final String promptType) {
        super.applyPromptTypeParams(request, promptType);
        applyDefaultParams(request, promptType);
    }

    /**
     * Extra {@code maxOutputTokens} headroom added to Gemini 3 default budgets so the
     * mandatory thinking tokens (even the lowest {@code thinkingLevel} bucket still consumes
     * a few hundred tokens per response) do not crowd out the visible reply.
     *
     * <p>Gemini 2.x honours {@code thinkingBudget=0} as "thinking off" so the visible
     * budget alone is enough; Gemini 3.x always emits some thinking tokens even at the
     * lowest level, so the cap must cover both.
     */
    static final int GEMINI3_THINKING_HEADROOM = 1024;

    /**
     * Resolves the default {@code maxOutputTokens} for a prompt type, adding
     * {@link #GEMINI3_THINKING_HEADROOM} when the caller has determined the resolved model
     * needs it (see {@link #usesThinkingHeadroom(String)}) so the mandatory thinking spend
     * does not eat into the visible-output budget.
     *
     * @param visibleTokens the budget required for the actual visible response.
     * @param addHeadroom {@code true} when {@link #GEMINI3_THINKING_HEADROOM} should be added.
     * @return the resolved default {@code maxOutputTokens}.
     */
    static int defaultMaxTokens(final int visibleTokens, final boolean addHeadroom) {
        return addHeadroom ? visibleTokens + GEMINI3_THINKING_HEADROOM : visibleTokens;
    }

    /**
     * Applies default generation parameters for the Gemini API free tier.
     * Only sets defaults when user has not configured the parameter.
     *
     * <p>The {@code maxOutputTokens} default is headroom-aware: when {@link #usesThinkingHeadroom(String)}
     * says the resolved model needs it, the mandatory thinking token spend (even at the lowest
     * {@code thinkingLevel} bucket) is added on top of each prompt type's visible-output budget
     * so responses do not get truncated with {@code finishReason=MAX_TOKENS}. Otherwise defaults
     * are unchanged.
     *
     * @param request the LLM chat request
     * @param promptType the prompt type (e.g. "intent", "evaluation", "answer")
     */
    protected void applyDefaultParams(final LlmChatRequest request, final String promptType) {
        final boolean usesHeadroom = usesThinkingHeadroom(getModelName(request));
        switch (promptType) {
        case "intent":
            if (request.getTemperature() == null) {
                request.setTemperature(0.1);
            }
            if (request.getMaxTokens() == null) {
                // Intent JSON includes a query string with Fess query syntax plus a
                // reasoning field; in non-English locales (e.g. Japanese) reasoning
                // tokens can easily push the visible output above 256.
                request.setMaxTokens(defaultMaxTokens(512, usesHeadroom));
            }
            if (request.getThinkingBudget() == null) {
                request.setThinkingBudget(0);
            }
            break;
        case "evaluation":
            if (request.getTemperature() == null) {
                request.setTemperature(0.1);
            }
            if (request.getMaxTokens() == null) {
                // Tiny JSON: {"relevant_indexes":[..],"has_relevant":bool}
                request.setMaxTokens(defaultMaxTokens(256, usesHeadroom));
            }
            if (request.getThinkingBudget() == null) {
                request.setThinkingBudget(0);
            }
            break;
        case "unclear":
        case "noresults":
            if (request.getTemperature() == null) {
                request.setTemperature(0.7);
            }
            if (request.getMaxTokens() == null) {
                request.setMaxTokens(defaultMaxTokens(512, usesHeadroom));
            }
            if (request.getThinkingBudget() == null) {
                request.setThinkingBudget(0);
            }
            break;
        case "docnotfound":
            if (request.getTemperature() == null) {
                request.setTemperature(0.7);
            }
            if (request.getMaxTokens() == null) {
                // Polite multi-bullet message that re-prints the requested URL; sized
                // to match unclear/noresults so non-English (e.g. Japanese) responses
                // do not truncate.
                request.setMaxTokens(defaultMaxTokens(512, usesHeadroom));
            }
            if (request.getThinkingBudget() == null) {
                request.setThinkingBudget(0);
            }
            break;
        case "direct":
        case "faq":
            if (request.getTemperature() == null) {
                request.setTemperature(0.7);
            }
            if (request.getMaxTokens() == null) {
                request.setMaxTokens(defaultMaxTokens(2048, usesHeadroom));
            }
            if (request.getThinkingBudget() == null) {
                request.setThinkingBudget(0);
            }
            break;
        case "answer":
            if (request.getTemperature() == null) {
                request.setTemperature(0.5);
            }
            if (request.getMaxTokens() == null) {
                request.setMaxTokens(defaultMaxTokens(8192, usesHeadroom));
            }
            if (request.getThinkingBudget() == null) {
                request.setThinkingBudget(0);
            }
            break;
        case "summary":
        case "searchsummary":
            if (request.getTemperature() == null) {
                request.setTemperature(0.3);
            }
            if (request.getMaxTokens() == null) {
                request.setMaxTokens(defaultMaxTokens(4096, usesHeadroom));
            }
            if (request.getThinkingBudget() == null) {
                request.setThinkingBudget(0);
            }
            break;
        case "queryregeneration":
            if (request.getTemperature() == null) {
                request.setTemperature(0.3);
            }
            if (request.getMaxTokens() == null) {
                request.setMaxTokens(defaultMaxTokens(256, usesHeadroom));
            }
            if (request.getThinkingBudget() == null) {
                request.setThinkingBudget(0);
            }
            break;
        default:
            break;
        }
    }

    @Override
    protected int getAvailabilityCheckInterval() {
        return getConfigInt("availability.check.interval", 60);
    }

    @Override
    protected boolean isRagChatEnabled() {
        return Boolean.parseBoolean(ComponentUtil.getFessConfig().getOrDefault("rag.chat.enabled", "false"));
    }

    @Override
    protected String getLlmType() {
        return ComponentUtil.getFessConfig().getSystemProperty("rag.llm.name", "ollama");
    }

    @Override
    protected int getContextMaxChars(final String promptType) {
        final String key = "rag.llm.gemini." + promptType + ".context.max.chars";
        final String configValue = ComponentUtil.getFessConfig().getOrDefault(key, null);
        if (configValue != null) {
            final int value = Integer.parseInt(configValue);
            if (value > 0) {
                return value;
            }
            logger.warn("Invalid context max chars for promptType={}: {}. Using default.", promptType, value);
        }
        switch (promptType) {
        case "answer":
            return 16000;
        case "summary":
            return 16000;
        case "faq":
            return 10000;
        default:
            return 10000;
        }
    }

    @Override
    protected int getEvaluationMaxRelevantDocs() {
        return getConfigInt("chat.evaluation.max.relevant.docs", 3);
    }

    @Override
    protected int getEvaluationDescriptionMaxChars() {
        return getConfigInt("chat.evaluation.description.max.chars", 500);
    }

    @Override
    protected int getHistoryMaxChars() {
        return getConfigInt("history.max.chars", 10000);
    }

    @Override
    protected int getIntentHistoryMaxMessages() {
        return getConfigInt("intent.history.max.messages", 10);
    }

    @Override
    protected int getIntentHistoryMaxChars() {
        return getConfigInt("intent.history.max.chars", 5000);
    }

    @Override
    public int getHistoryAssistantMaxChars() {
        return getConfigInt("history.assistant.max.chars", 1000);
    }

    @Override
    public int getHistoryAssistantSummaryMaxChars() {
        return getConfigInt("history.assistant.summary.max.chars", 1000);
    }

    /**
     * Extracts the {@code finishReason} string from a candidate JSON node.
     *
     * @param candidate the candidate JSON node (may be {@code null}).
     * @return the {@code finishReason} text, or {@code null} when absent, JSON-null, blank, or the literal "null".
     */
    static String extractFinishReason(final JsonNode candidate) {
        if (candidate == null || !candidate.has("finishReason")) {
            return null;
        }
        final JsonNode node = candidate.get("finishReason");
        if (node.isNull()) {
            return null;
        }
        final String text = node.asText();
        if (StringUtil.isBlank(text) || "null".equals(text)) {
            return null;
        }
        return text;
    }

    /**
     * Returns whether the given {@code finishReason} indicates an abnormal stream/chat completion.
     *
     * @param reason the {@code finishReason} text (may be {@code null}).
     * @return {@code false} for {@code null}, {@code "STOP"}, and {@code "FINISH_REASON_UNSPECIFIED"}; {@code true} otherwise
     *         (e.g. {@code MAX_TOKENS}, {@code SAFETY}, {@code RECITATION}, {@code BLOCKLIST}, {@code PROHIBITED_CONTENT},
     *         {@code SPII}, {@code MALFORMED_FUNCTION_CALL}, {@code IMAGE_SAFETY}, {@code OTHER}).
     */
    static boolean isAbnormalFinishReason(final String reason) {
        if (reason == null || "STOP".equals(reason) || "FINISH_REASON_UNSPECIFIED".equals(reason)) {
            return false;
        }
        // LANGUAGE / SAFETY / RECITATION / BLOCKLIST / PROHIBITED_CONTENT / SPII /
        // MALFORMED_FUNCTION_CALL / IMAGE_SAFETY / OTHER all flow through this
        // catch-all so the WARN sibling log fires on any non-STOP completion.
        return true;
    }

    /**
     * Renders a candidate's {@code safetyRatings} array as a single-line diagnostic
     * string of the form {@code "[CATEGORY:PROBABILITY(blocked),...]"}. Categories or
     * probabilities that are missing are rendered as {@code UNKNOWN}; the
     * {@code (blocked)} suffix appears only when the rating's {@code blocked} flag
     * is {@code true}.
     *
     * @param candidate the candidate JSON node (may be {@code null}); also accepts a
     *            {@code promptFeedback} node, since both expose a {@code safetyRatings}
     *            array with the same shape.
     * @return the formatted ratings string, or {@code null} when no {@code safetyRatings}
     *         array is present.
     */
    private static String stringifySafetyRatings(final JsonNode candidate) {
        if (candidate == null || !candidate.has("safetyRatings")) {
            return null;
        }
        final JsonNode ratings = candidate.get("safetyRatings");
        if (!ratings.isArray()) {
            return null;
        }
        final StringBuilder sb = new StringBuilder("[");
        for (int i = 0; i < ratings.size(); i++) {
            final JsonNode r = ratings.get(i);
            if (i > 0) {
                sb.append(",");
            }
            sb.append(r.path("category").asText("UNKNOWN")).append(":").append(r.path("probability").asText("UNKNOWN"));
            if (r.has("blocked") && r.get("blocked").asBoolean(false)) {
                sb.append("(blocked)");
            }
        }
        sb.append("]");
        return sb.toString();
    }

    /**
     * The model-name rule behind the configurable {@code thinking.*.enabled} capability
     * predicates: it is the {@code auto} inference of {@link #usesThinkingLevel(String)}, which
     * {@link #usesThinkingHeadroom(String)} and {@link #supportsMinimalThinking(String)} in turn
     * chain to. It detects whether a model id refers to the Gemini 3 generation, which uses
     * {@code thinkingLevel} (MINIMAL/LOW/MEDIUM/HIGH) instead of the integer
     * {@code thinkingBudget} accepted by Gemini 2.x. Note that {@code MINIMAL} is only supported
     * on a subset of Gemini 3 models — see {@link #supportsMinimalThinking}.
     *
     * <p>Kept a pure, config-free static so it stays testable independently of the overrides
     * that can replace it. An id this rule does not recognise (a future {@code gemini-4}, a
     * Vertex/gateway route id) falls through to the Gemini 2.x branch — the configurable
     * predicates exist precisely so that misclassification can be corrected explicitly.
     * Case-insensitive, so a differently-cased id such as {@code "GEMINI-3-FLASH"} still
     * classifies correctly.
     *
     * @param model the model id, for example {@code "gemini-3-flash"} or {@code "gemini-3.1-pro"}.
     * @return {@code true} when the id starts with {@code "gemini-3-"} or {@code "gemini-3."}, or
     *         equals {@code "gemini-3"} (case-insensitively); {@code false} when blank or any
     *         other generation.
     */
    static boolean isGemini3(final String model) {
        if (StringUtil.isBlank(model)) {
            return false;
        }
        return model.regionMatches(true, 0, "gemini-3-", 0, "gemini-3-".length())
                || model.regionMatches(true, 0, "gemini-3.", 0, "gemini-3.".length()) || "gemini-3".equalsIgnoreCase(model);
    }

    /**
     * Determines whether the given model must send the string {@code thinkingLevel} thinking-config
     * field instead of the integer {@code thinkingBudget} field used by Gemini 2.x.
     *
     * <p>Defaults to {@link #isGemini3(String)}, a prefix match on Gemini's own model names, which
     * says nothing about a model served through a Gemini-protocol gateway or a Vertex-style route
     * id (e.g. {@code publishers/google/models/gemini-3-flash}). Set
     * {@code rag.llm.gemini.thinking.level.enabled} to {@code true} or {@code false} to classify
     * such a model explicitly.
     *
     * @param model the model id.
     * @return {@code true} when {@code thinkingLevel} must be sent instead of {@code thinkingBudget}.
     */
    protected boolean usesThinkingLevel(final String model) {
        return resolveCapability(CONFIG_THINKING_LEVEL_ENABLED, () -> isGemini3(model));
    }

    /**
     * Determines whether {@link #defaultMaxTokens(int, boolean)} should add
     * {@link #GEMINI3_THINKING_HEADROOM} on top of a prompt type's visible-output budget for the
     * given model, because the model always spends some tokens on thinking even at its lowest
     * {@code thinkingLevel} bucket.
     *
     * <p>Defaults ({@code auto}) to the <em>resolved</em> {@link #usesThinkingLevel(String)}, not to
     * the raw {@link #isGemini3(String)} name rule: a model that sends {@code thinkingLevel} always
     * spends thinking tokens, so classifying an unrecognised id with
     * {@code rag.llm.gemini.thinking.level.enabled} alone also gives it the headroom it needs. With
     * every key unset the two are identical, because {@code usesThinkingLevel} then <em>is</em>
     * {@code isGemini3}. Set {@code rag.llm.gemini.thinking.headroom.enabled} to {@code true} or
     * {@code false} to decide the headroom independently of the wire format.
     *
     * @param model the model id.
     * @return {@code true} when {@link #GEMINI3_THINKING_HEADROOM} should be added.
     */
    protected boolean usesThinkingHeadroom(final String model) {
        return resolveCapability(CONFIG_THINKING_HEADROOM_ENABLED, () -> usesThinkingLevel(model));
    }

    /**
     * Detects whether the given Gemini 3 model supports the {@code MINIMAL} thinking level.
     * Per the thinking-levels table in the official Gemini API docs, {@code MINIMAL} is listed for
     * {@code gemini-3-flash-preview}, {@code gemini-3.1-flash-lite}, {@code gemini-3.5-flash-lite}
     * and {@code gemini-3.6-flash}, and is NOT listed for the Gemini 3 / 3.1 Pro models or for
     * {@code gemini-3.8-flash} (the docs state "Not supported on Gemini 4 models or
     * {@code gemini-3.8-flash}"). A Flash id is therefore not enough to imply {@code MINIMAL}.
     *
     * <p>Defaults ({@code auto}) to the <em>resolved</em> {@link #usesThinkingLevel(String)} plus
     * membership in that documented list ({@link #MINIMAL_THINKING_MODEL}), matched
     * case-insensitively against the last path segment of the id so a differently-cased id such as
     * {@code "GEMINI-3-FLASH"} or a route id such as {@code "publishers/google/models/gemini-3-flash"}
     * classifies like its plain form. An id that is not in the list - including a newer or
     * undocumented Flash id - gets {@code LOW}, the level every listed text model accepts, rather
     * than a {@code MINIMAL} that may be rejected with HTTP 400. Chaining to the resolved sibling
     * rather than to the raw {@link #isGemini3(String)} name rule means forcing
     * {@code rag.llm.gemini.thinking.level.enabled} on an unrecognised id still picks a level for
     * it. The capability keeps its own key because it names a distinct wire effect - which level
     * string is sent at a non-positive budget, as opposed to which thinking field is sent at all:
     * set {@code rag.llm.gemini.thinking.minimal.enabled} to {@code true} or {@code false} to force
     * the level explicitly regardless of model name, e.g. {@code true} for a new model whose docs
     * list {@code minimal}.
     *
     * @param model the model id, e.g. {@code "gemini-3-flash"}, {@code "gemini-3.5-flash-lite"}, {@code "gemini-3.1-pro"}.
     * @return {@code true} when the id is (or is configured as) a model that supports {@code MINIMAL}.
     */
    protected boolean supportsMinimalThinking(final String model) {
        return resolveCapability(CONFIG_THINKING_MINIMAL_ENABLED, () -> usesThinkingLevel(model) && listsMinimalThinking(model));
    }

    /**
     * Applies {@link #MINIMAL_THINKING_MODEL} to the last path segment of the model id,
     * case-insensitively. Blank-safe: a forced {@code usesThinkingLevel} can reach here with a
     * blank id.
     *
     * @param model the model id.
     * @return {@code true} when the thinking-levels docs list {@code minimal} for this id.
     */
    static boolean listsMinimalThinking(final String model) {
        if (StringUtil.isBlank(model)) {
            return false;
        }
        final String id = model.trim().toLowerCase(Locale.ROOT);
        return MINIMAL_THINKING_MODEL.matcher(id.substring(id.lastIndexOf('/') + 1)).matches();
    }

    /**
     * Translates a Gemini 2.x {@code thinkingBudget} (integer token allowance) into the
     * Gemini 3.x {@code thinkingLevel} bucket. Mapping:
     * {@code <=0 -> MINIMAL} (when {@code model} supports it, otherwise {@code LOW}),
     * {@code <=4096 -> MEDIUM}, {@code >4096 -> HIGH}.
     *
     * <p>{@code MINIMAL} is only listed for some Gemini 3 models (see
     * {@link #supportsMinimalThinking(String)}), so the {@code budget <= 0} branch is
     * model-dependent.
     *
     * @param budget the requested thinking budget in tokens.
     * @param model the resolved model id, used to decide whether {@code MINIMAL} is supported.
     * @return one of {@code "MINIMAL"}, {@code "LOW"}, {@code "MEDIUM"}, {@code "HIGH"}.
     */
    protected String budgetToThinkingLevel(final int budget, final String model) {
        if (budget <= 0) {
            return supportsMinimalThinking(model) ? "MINIMAL" : "LOW";
        }
        if (budget <= 4096) {
            return "MEDIUM";
        }
        return "HIGH";
    }

    /**
     * Reads a String configuration value under this client's config prefix.
     *
     * <p>Uses {@code getOrDefault}, i.e. {@code fess_config.properties} plus the
     * {@code -Dfess.config.*} JVM override - the same channel as every other
     * {@code rag.llm.gemini.*} property, including {@code rag.llm.gemini.model} and
     * {@code api.url}. This deliberately does <em>not</em> call
     * {@code AbstractEmbeddingClient#getConfigString}, which reads {@code conf/system.properties}
     * - a different store. The two must not be "deduplicated" into one another: delegating this
     * method to that one would make every {@code rag.llm.gemini.*} value in
     * {@code fess_config.properties} stop being read, silently.
     *
     * @param keySuffix the key suffix appended to {@link #getConfigPrefix()} and a dot.
     * @param defaultValue the value to return when the key is absent.
     * @return the configured value, or {@code defaultValue} when the key is absent.
     */
    protected String getConfigString(final String keySuffix, final String defaultValue) {
        return ComponentUtil.getFessConfig().getOrDefault(getConfigPrefix() + "." + keySuffix, defaultValue);
    }

    /**
     * Resolves an {@code auto} / {@code true} / {@code false} capability override.
     *
     * <p>{@code auto} - the default - means "infer from the model name", which is what
     * {@link #isGemini3(String)} and the predicates built on it do unconditionally on their own.
     * An explicit {@code true} or {@code false} forces the capability whatever the model is
     * called, which is what a Gemini-protocol gateway or a Vertex-style route id needs: such an
     * id carries no Gemini generation semantics, so prefix matching cannot classify it.
     *
     * <p>The value is trimmed defensively rather than out of necessity: the config channel this
     * reads already trims. {@code FessConfigImpl}'s property lookup ends in
     * {@code filterPropertyAsDefault}, i.e. LastaFlute's {@code filterPropertyTrimming} ->
     * {@code String.trim()}, and the {@code -Dfess.config.*} JVM override is consulted inside the
     * cache lookup upstream of it, so both channels arrive trimmed. Keeping the {@code trim()}
     * here means the parsing does not silently depend on that. A blank value is treated as
     * {@code auto} in silence - {@code key=} in a properties file reads as "left in place but
     * unset". Any other unrecognized value degrades to {@code auto} rather than to {@code false},
     * so a typo cannot silently switch a capability off, and is reported with a WARN each time it
     * is read - these predicates run on every request, so the WARN recurs for as long as the
     * misconfiguration lasts, alongside the per-request completion log.
     *
     * @param keySuffix the capability key suffix under {@link #getConfigPrefix()}.
     * @return {@link Boolean#TRUE} or {@link Boolean#FALSE} when the capability is forced,
     *         {@code null} when the caller should infer it from the model name.
     */
    protected Boolean getCapabilityOverride(final String keySuffix) {
        final String rawValue = getConfigString(keySuffix, Constants.AUTO);
        // Defensive only: getOrDefault already returns a trimmed value (FessConfigImpl ->
        // filterPropertyAsDefault -> String.trim()), for both fess_config.properties and
        // -Dfess.config.*. This keeps the parsing self-contained rather than channel-dependent.
        final String value = rawValue == null ? StringUtil.EMPTY : rawValue.trim();
        if (Constants.TRUE.equalsIgnoreCase(value)) {
            return Boolean.TRUE;
        }
        if (Constants.FALSE.equalsIgnoreCase(value)) {
            return Boolean.FALSE;
        }
        if (StringUtil.isBlank(value) || Constants.AUTO.equalsIgnoreCase(value)) {
            return null;
        }
        logger.warn("[LLM:GEMINI] Invalid {}.{} value: {}. Using {}.", getConfigPrefix(), keySuffix, value, Constants.AUTO);
        return null;
    }

    /**
     * Resolves a capability from its override property, falling back to a model-name inference.
     *
     * <p>The inference is a supplier rather than a value so it is not evaluated when an explicit
     * {@code true} / {@code false} already decides the answer.
     *
     * @param keySuffix the capability key suffix under {@link #getConfigPrefix()}.
     * @param inference the model-name rule to apply when the property is on {@code auto}.
     * @return the resolved capability.
     */
    private boolean resolveCapability(final String keySuffix, final BooleanSupplier inference) {
        final Boolean override = getCapabilityOverride(keySuffix);
        return override != null ? override.booleanValue() : inference.getAsBoolean();
    }

    /**
     * Returns the maximum number of attempts (initial + retries) for a single HTTP call.
     * Configured via {@code rag.llm.gemini.retry.max} (default {@code 3}).
     *
     * @return the maximum number of attempts.
     */
    protected int getRetryMaxAttempts() {
        return getConfigInt("retry.max", 3);
    }

    /**
     * Returns the base delay in milliseconds for exponential backoff between retries.
     * Configured via {@code rag.llm.gemini.retry.base.delay.ms} (default {@code 2000}).
     *
     * @return the base retry delay in milliseconds.
     */
    protected long getRetryBaseDelayMs() {
        return Long.parseLong(ComponentUtil.getFessConfig().getOrDefault(getConfigPrefix() + ".retry.base.delay.ms", "2000"));
    }

    /** Default hard cap on a single retry wait, in line with the other LLM and embedding plugins. */
    static final int DEFAULT_MAX_BACKOFF_MS = 60_000;

    /**
     * Returns the hard cap in milliseconds on any single retry wait. Configured via
     * {@code rag.llm.gemini.retry.max.delay.ms} (default {@code 60000}). A non-positive or
     * unparseable value falls back to the default, because a cap of {@code 0} would clamp every
     * wait to nothing and silently disable backoff.
     *
     * <p>With the default {@code retry.max} of {@code 3} and base delay of {@code 2000}, the
     * waits of one call are {@code 2 + 4 = 6} seconds plus jitter; the cap matters when
     * {@code retry.max} or the base delay is raised.
     *
     * @return the per-wait cap in milliseconds (always {@code > 0}).
     */
    protected long getRetryMaxDelayMs() {
        return getConfigInt("retry.max.delay.ms", DEFAULT_MAX_BACKOFF_MS);
    }

    /**
     * Functional interface for the retryable HTTP call body executed by {@link #executeWithRetry}.
     *
     * @param <T> the call result type.
     */
    @FunctionalInterface
    interface HttpCall<T> {
        /**
         * Executes the HTTP call.
         *
         * @return the call result.
         * @throws IOException on I/O failure.
         * @throws ParseException on response parse failure.
         */
        T call() throws IOException, ParseException;
    }

    /**
     * Executes {@code call} with retry on {@link RetryableHttpException}. {@link IOException},
     * {@link ParseException}, and {@link LlmException} (RuntimeException, NOT caught here) are
     * all propagated immediately without retry. Backoff is exponential
     * ({@code base * 2^(attempt-1)}) with ±20% jitter. Sleep duration honors
     * {@link #getRetryBaseDelayMs()}, each single sleep is capped at
     * {@link #getRetryMaxDelayMs()}, and the number of attempts is capped by
     * {@link #getRetryMaxAttempts()}.
     *
     * @param operation the operation label used in log messages (e.g. {@code "chat"}).
     * @param call the HTTP call body.
     * @param <T> the call result type.
     * @return the call result on success.
     * @throws IOException if the call throws a non-retryable {@link IOException}.
     * @throws LlmException if the retry budget is exhausted ({@code rate_limit} for 429, else
     *             {@code service_unavailable}).
     * @throws ParseException if the call throws {@link ParseException}.
     */
    <T> T executeWithRetry(final String operation, final HttpCall<T> call) throws IOException, ParseException {
        return executeWithRetry(operation, call, null);
    }

    /**
     * Same as {@link #executeWithRetry(String, HttpCall)} but additionally notifies the
     * given {@link LlmStreamCallback} (when non-{@code null}) between attempts via
     * {@link LlmStreamCallback#onRetry(String, int, int, long, Throwable)}.
     *
     * @param operation log label, e.g. {@code "chat"} or {@code "streamChat"}.
     * @param call the HTTP call body.
     * @param callback optional callback to notify on retry; may be {@code null}.
     * @param <T> the call result type.
     * @return the call result on success.
     * @throws IOException if the call throws a non-retryable {@link IOException}.
     * @throws LlmException if the retry budget is exhausted ({@code rate_limit} for 429, else
     *             {@code service_unavailable}).
     * @throws ParseException if the call throws {@link ParseException}.
     */
    <T> T executeWithRetry(final String operation, final HttpCall<T> call, final LlmStreamCallback callback)
            throws IOException, ParseException {
        final int maxAttempts = Math.max(1, getRetryMaxAttempts());
        final long baseDelay = Math.max(0L, getRetryBaseDelayMs());
        final long maxDelay = getRetryMaxDelayMs();
        IOException lastIo = null;
        ParseException lastParse = null;
        for (int attempt = 1; attempt <= maxAttempts; attempt++) {
            try {
                return call.call();
            } catch (final RetryableHttpException e) {
                if (attempt == maxAttempts) {
                    logger.warn("[LLM:GEMINI] {} retry exhausted. attempts={}, lastStatus={}", operation, attempt, e.statusCode);
                    // Not an IOException: the callers report that as connection_error, which hides a rate limit.
                    throw new LlmException("Gemini API retryable error: " + e.statusCode + " " + e.reason,
                            e.statusCode == 429 ? LlmException.ERROR_RATE_LIMIT : LlmException.ERROR_SERVICE_UNAVAILABLE, e);
                }
                sleepBackoff(operation, attempt, maxAttempts, baseDelay, maxDelay, e, callback);
            } catch (final IOException e) {
                lastIo = e;
                break;
            } catch (final ParseException e) {
                lastParse = e;
                break;
            }
        }
        if (lastIo != null) {
            throw lastIo;
        }
        throw lastParse;
    }

    /**
     * Sleeps the computed backoff interval, capped at {@code maxDelay}, and notifies the supplied
     * callback before the actual sleep. Restores interrupt status if interrupted. Exceptions thrown
     * by the callback are swallowed (logged at DEBUG) so retry behavior is never
     * affected by callback bugs.
     *
     * @param operation log label.
     * @param attempt 1-based current attempt index.
     * @param maxAttempts total attempts including the first.
     * @param baseDelay base delay in milliseconds (already clamped to {@code >= 0}).
     * @param maxDelay per-sleep cap in milliseconds (always {@code > 0}).
     * @param cause the {@link RetryableHttpException} that triggered the retry.
     * @param callback optional callback to notify; may be {@code null}.
     * @throws IOException if the sleep is interrupted.
     */
    private void sleepBackoff(final String operation, final int attempt, final int maxAttempts, final long baseDelay, final long maxDelay,
            final RetryableHttpException cause, final LlmStreamCallback callback) throws IOException {
        final long jitter = (long) (baseDelay * 0.2 * ThreadLocalRandom.current().nextDouble(-1.0, 1.0)); // ±20%
        final long delay = (long) (baseDelay * Math.pow(2, attempt - 1)) + jitter;
        final long sleepMs = Math.min(maxDelay, Math.max(0L, delay));
        logger.info("[LLM:GEMINI] {} retrying. attempt={}/{}, status={}, sleepMs={}", operation, attempt, maxAttempts, cause.statusCode,
                sleepMs);
        if (callback != null) {
            try {
                callback.onRetry(operation, attempt, maxAttempts, sleepMs, cause);
            } catch (final Exception cbEx) {
                if (logger.isDebugEnabled()) {
                    logger.debug("[LLM:GEMINI] onRetry callback threw. error={}", cbEx.getMessage());
                }
            }
        }
        try {
            Thread.sleep(sleepMs);
        } catch (final InterruptedException ie) {
            Thread.currentThread().interrupt();
            throw new IOException("Retry interrupted", ie);
        }
    }

    /**
     * Internal signaling exception thrown by the HTTP call body to indicate that the
     * received status code is retryable (per {@link #isRetryableStatus(int)}). Caught by
     * {@link #executeWithRetry(String, HttpCall)}; never escapes the client.
     */
    static final class RetryableHttpException extends FessSystemException {
        private static final long serialVersionUID = 1L;
        /** The HTTP status code that triggered the retry. */
        final int statusCode;
        /** The HTTP reason phrase associated with {@link #statusCode}. */
        final String reason;

        /**
         * Creates a new {@code RetryableHttpException}.
         *
         * @param statusCode the HTTP status code.
         * @param reason the HTTP reason phrase.
         */
        RetryableHttpException(final int statusCode, final String reason) {
            super("retryable http error: " + statusCode + " " + reason);
            this.statusCode = statusCode;
            this.reason = reason;
        }
    }

    /**
     * Returns whether the given HTTP status code should be retried. Retryable statuses
     * are {@code 429} (RESOURCE_EXHAUSTED), {@code 500} (INTERNAL),
     * {@code 503} (UNAVAILABLE), and {@code 504} (DEADLINE_EXCEEDED).
     *
     * @param statusCode the HTTP status code.
     * @return {@code true} when the status is retryable.
     */
    static boolean isRetryableStatus(final int statusCode) {
        return statusCode == 429 || statusCode == 500 || statusCode == 503 || statusCode == 504;
    }

    /**
     * Returns the error code of a call that failed in transport: {@code timeout} when the failure, or one of
     * its causes, is a timeout, {@code connection_error} otherwise (DNS, TCP, TLS, dropped connection).
     *
     * @param e the failure.
     * @return the {@link LlmException} error code.
     */
    static String transportErrorCode(final Throwable e) {
        for (Throwable t = e; t != null; t = t.getCause()) {
            // SocketTimeoutException is an InterruptedIOException; HttpClient's connect timeout is listed for clarity
            if (t instanceof InterruptedIOException || t instanceof ConnectTimeoutException) {
                return LlmException.ERROR_TIMEOUT;
            }
            if (t.getCause() == t) {
                break;
            }
        }
        return LlmException.ERROR_CONNECTION;
    }
}
