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

import static org.junit.jupiter.api.Assertions.assertThrows;

import java.io.IOException;
import java.net.URLDecoder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.atomic.AtomicReference;

import org.apache.logging.log4j.Level;
import org.apache.logging.log4j.LogManager;
import org.apache.logging.log4j.core.LogEvent;
import org.apache.logging.log4j.core.appender.AbstractAppender;
import org.apache.logging.log4j.core.config.Configurator;
import org.apache.logging.log4j.core.config.Property;
import org.codelibs.fess.llm.LlmChatRequest;
import org.codelibs.fess.llm.LlmChatResponse;
import org.codelibs.fess.llm.LlmException;
import org.codelibs.fess.llm.LlmStreamCallback;
import org.codelibs.fess.llm.LlmUsage;
import org.codelibs.fess.unit.UnitFessTestCase;
import org.junit.jupiter.api.Assertions;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.TestInfo;

import okhttp3.mockwebserver.MockResponse;
import okhttp3.mockwebserver.MockWebServer;
import okhttp3.mockwebserver.RecordedRequest;
import tools.jackson.databind.JsonNode;
import tools.jackson.databind.ObjectMapper;

/**
 * Tests {@code rag.llm.gemini.auth.type=adc}: the Vertex AI endpoint with a bearer token from
 * Application Default Credentials, against in-process servers for the token endpoint, the metadata
 * server and the model endpoint. The API-key mode is covered by {@link GeminiLlmClientTest}; the
 * tests here only pin that it is unchanged.
 */
public class GeminiLlmClientAdcTest extends UnitFessTestCase {

    private static final ObjectMapper MAPPER = new ObjectMapper();
    private static final String SECRET = "SECRET-MARKER-91c2";
    private static final String CHAT_RESPONSE =
            "{\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"Hello from Vertex\"}],\"role\":\"model\"},\"finishReason\":\"STOP\"}],"
                    + "\"usageMetadata\":{\"promptTokenCount\":3,\"candidatesTokenCount\":4,\"totalTokenCount\":7},"
                    + "\"modelVersion\":\"gemini-3.5-flash-lite\"}";

    private AdcClient client;
    private MockWebServer modelServer;
    private MockWebServer tokenServer;
    private Path tmpDir;

    @Override
    protected void setUp(final TestInfo testInfo) throws Exception {
        super.setUp(testInfo);
        modelServer = new MockWebServer();
        modelServer.start();
        tokenServer = new MockWebServer();
        tokenServer.start();
        tmpDir = Files.createTempDirectory("gemini-adc-test");
        client = new AdcClient();
        // The real environment and home directory must not take part.
        client.env.put("CLOUDSDK_CONFIG", tmpDir.resolve("no-gcloud").toString());
        client.env.put("GCE_METADATA_HOST", "127.0.0.1:1");
        client.config.put("auth.type", "adc");
        client.config.put("vertex.api.url", modelServer.url("/v1").toString());
        client.config.put("vertex.project", "example-project");
        client.config.put("adc.credentials.file", writeAuthorizedUser("user.json", null).toString());
    }

    @Override
    protected void tearDown(final TestInfo testInfo) throws Exception {
        client.destroy();
        modelServer.shutdown();
        tokenServer.shutdown();
        if (tmpDir != null) {
            try (var paths = Files.walk(tmpDir)) {
                paths.sorted(java.util.Comparator.reverseOrder()).forEach(p -> p.toFile().delete());
            }
        }
        super.tearDown(testInfo);
    }

    // --- helpers ---

    private Path writeAuthorizedUser(final String name, final String quotaProject) throws IOException {
        final Map<String, Object> json = new java.util.LinkedHashMap<>();
        json.put("type", "authorized_user");
        json.put("client_id", "client-id-1.apps.googleusercontent.com");
        json.put("client_secret", "client-" + SECRET);
        json.put("refresh_token", "refresh-" + SECRET);
        json.put("token_uri", tokenServer.url("/token").toString());
        if (quotaProject != null) {
            json.put("quota_project_id", quotaProject);
        }
        final Path file = tmpDir.resolve(name);
        Files.writeString(file, MAPPER.writeValueAsString(json), StandardCharsets.UTF_8);
        return file;
    }

    private void enqueueToken(final String token, final long expiresIn) {
        tokenServer.enqueue(new MockResponse()
                .setBody("{\"access_token\":\"" + token + "\",\"expires_in\":" + expiresIn + ",\"token_type\":\"Bearer\"}")
                .addHeader("Content-Type", "application/json"));
    }

    private void enqueueChat() {
        modelServer.enqueue(new MockResponse().setBody(CHAT_RESPONSE).addHeader("Content-Type", "application/json"));
    }

    private static LlmChatRequest hello() {
        return new LlmChatRequest().addUserMessage("Hello");
    }

    private static final class RecordingCallback implements LlmStreamCallback {
        final StringBuilder text = new StringBuilder();
        final AtomicReference<Throwable> error = new AtomicReference<>();
        final AtomicReference<LlmUsage> usage = new AtomicReference<>();
        boolean done;

        @Override
        public void onChunk(final String chunk, final boolean isDone) {
            text.append(chunk);
            done |= isDone;
        }

        @Override
        public void onError(final Throwable e) {
            error.set(e);
        }

        @Override
        public void onUsage(final LlmUsage u) {
            usage.set(u);
        }
    }

    // --- chat on Vertex AI ---

    @Test
    public void test_chat_sendsBearerTokenToVertexAndNeverTheApiKey() throws Exception {
        client.apiKey = "must-not-be-sent";
        enqueueToken("ya29.TOKEN-1", 3600);
        enqueueChat();

        final LlmChatResponse response = client.chat(hello());

        assertEquals("Hello from Vertex", response.getContent());
        assertEquals(Integer.valueOf(7), response.getTotalTokens());
        final RecordedRequest request = modelServer.takeRequest();
        assertEquals("POST", request.getMethod());
        assertEquals("/v1/projects/example-project/locations/global/publishers/google/models/gemini-3.5-flash-lite:generateContent",
                request.getPath());
        assertEquals("Bearer ya29.TOKEN-1", request.getHeader("Authorization"));
        assertNull(request.getHeader("x-goog-api-key"));
        assertNull(request.getHeader("x-goog-user-project"));
        final JsonNode body = MAPPER.readTree(request.getBody().readUtf8());
        assertEquals("Hello", body.path("contents").get(0).path("parts").get(0).path("text").asText());
        // The refresh token and client secret went to the token endpoint only.
        final String tokenRequestBody = tokenServer.takeRequest().getBody().readUtf8();
        assertTrue(URLDecoder.decode(tokenRequestBody, StandardCharsets.UTF_8).contains("refresh-" + SECRET));
        assertFalse(modelServer.getRequestCount() > 1);
    }

    @Test
    public void test_chat_quotaProjectOfTheCredentialsIsSentAsUserProject() throws Exception {
        client.config.put("adc.credentials.file", writeAuthorizedUser("quota.json", "billing-project").toString());
        enqueueToken("ya29.TOKEN-1", 3600);
        enqueueChat();

        client.chat(hello());

        assertEquals("billing-project", modelServer.takeRequest().getHeader("x-goog-user-project"));
    }

    @Test
    public void test_streamChat_sseFramingOnVertex() throws Exception {
        enqueueToken("ya29.TOKEN-1", 3600);
        final String sse =
                "data: {\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"Hel\"}]}}],\"responseId\":\"r1\"}\r\n\r\n"
                        + "data: {\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"lo\"}]},\"finishReason\":\"STOP\"}],"
                        + "\"usageMetadata\":{\"promptTokenCount\":3,\"candidatesTokenCount\":2,\"totalTokenCount\":5},"
                        + "\"modelVersion\":\"gemini-3.5-flash-lite\"}\r\n\r\n";
        modelServer.enqueue(new MockResponse().setBody(sse).addHeader("Content-Type", "text/event-stream"));
        final RecordingCallback callback = new RecordingCallback();

        client.streamChat(hello(), callback);

        assertEquals("Hello", callback.text.toString());
        assertTrue(callback.done);
        assertNull(callback.error.get());
        assertEquals(Integer.valueOf(5), callback.usage.get().totalTokens());
        final RecordedRequest request = modelServer.takeRequest();
        assertEquals(
                "/v1/projects/example-project/locations/global/publishers/google/models/gemini-3.5-flash-lite:streamGenerateContent?alt=sse",
                request.getPath());
        assertEquals("Bearer ya29.TOKEN-1", request.getHeader("Authorization"));
        assertNull(request.getHeader("x-goog-api-key"));
    }

    @Test
    public void test_chat_defaultEndpointIsTheGlobalHostAndRegionsUseTheirOwn() {
        client.config.remove("vertex.api.url");
        assertEquals(
                "https://aiplatform.googleapis.com/v1/projects/example-project/locations/global/publishers/google/models/gemini-3.5-flash-lite:generateContent",
                client.buildApiUrl("gemini-3.5-flash-lite", false));
        client.config.put("vertex.location", "us-central1");
        assertEquals(
                "https://us-central1-aiplatform.googleapis.com/v1/projects/example-project/locations/us-central1/publishers/google/models/gemini-3.5-flash-lite:streamGenerateContent?alt=sse",
                client.buildApiUrl("gemini-3.5-flash-lite", true));
    }

    @Test
    public void test_chat_locationAndProjectFallBackToTheGoogleEnvironmentVariables() {
        client.config.remove("vertex.api.url");
        client.config.remove("vertex.project");
        client.env.put("GOOGLE_CLOUD_PROJECT", "env-project");
        client.env.put("GOOGLE_CLOUD_LOCATION", "europe-west4");

        assertTrue(client.buildApiUrl("m", false)
                .startsWith("https://europe-west4-aiplatform.googleapis.com/v1/projects/env-project/" + "locations/europe-west4/"));

        client.config.put("vertex.project", "config-project");
        client.config.put("vertex.location", "asia-northeast1");
        assertTrue(
                client.buildApiUrl("m", false).startsWith("https://asia-northeast1-aiplatform.googleapis.com/v1/projects/config-project/"));
    }

    @Test
    public void test_chat_projectFromTheCredentialsFile() throws Exception {
        client.config.remove("vertex.project");
        client.config.put("adc.credentials.file", writeAuthorizedUser("quota.json", "file-project").toString());

        assertTrue(client.buildApiUrl("m", false).contains("/projects/file-project/"));
    }

    @Test
    public void test_chat_routeIdsAndPlainIds() throws Exception {
        enqueueToken("ya29.TOKEN-1", 3600);
        enqueueChat();
        enqueueChat();

        client.chat(hello().setModel("publishers/google/models/gemini-2.5-flash"));
        client.chat(hello().setModel("projects/other/locations/us-central1/publishers/google/models/gemini-2.5-pro"));

        assertEquals("/v1/projects/example-project/locations/global/publishers/google/models/gemini-2.5-flash:generateContent",
                modelServer.takeRequest().getPath());
        assertEquals("/v1/projects/other/locations/us-central1/publishers/google/models/gemini-2.5-pro:generateContent",
                modelServer.takeRequest().getPath());
    }

    // --- thinking config keeps working on Vertex ---

    private JsonNode thinkingConfigSentFor(final String model) throws Exception {
        enqueueChat();
        client.chat(hello().setModel(model).setThinkingBudget(0));
        return MAPPER.readTree(modelServer.takeRequest().getBody().readUtf8()).path("generationConfig").path("thinkingConfig");
    }

    @Test
    public void test_thinking_gemini3PlainIdSendsThinkingLevel() throws Exception {
        enqueueToken("ya29.TOKEN-1", 3600);

        final JsonNode flash = thinkingConfigSentFor("gemini-3.5-flash-lite");
        assertEquals("MINIMAL", flash.path("thinkingLevel").asText());
        assertTrue(flash.path("thinkingBudget").isMissingNode());

        final JsonNode pro = thinkingConfigSentFor("gemini-3.1-pro");
        assertEquals("LOW", pro.path("thinkingLevel").asText());
    }

    @Test
    public void test_thinking_gemini2PlainIdSendsThinkingBudget() throws Exception {
        enqueueToken("ya29.TOKEN-1", 3600);

        final JsonNode config = thinkingConfigSentFor("gemini-2.5-flash");

        assertEquals(0, config.path("thinkingBudget").asInt(-1));
        assertTrue(config.path("thinkingLevel").isMissingNode());
    }

    @Test
    public void test_thinking_routeIdNeedsTheExistingOverrideExactlyAsOnAnyOtherEndpoint() throws Exception {
        enqueueToken("ya29.TOKEN-1", 3600);
        final String route = "publishers/google/models/gemini-3-flash";

        // The name rule does not parse route ids, so the Gemini 2.x shape is sent until the documented override is set.
        assertTrue(thinkingConfigSentFor(route).path("thinkingLevel").isMissingNode());

        client.config.put("thinking.level.enabled", "true");
        assertEquals("MINIMAL", thinkingConfigSentFor(route).path("thinkingLevel").asText());
    }

    // --- token lifetime ---

    @Test
    public void test_token_isCachedAcrossCalls() throws Exception {
        enqueueToken("ya29.TOKEN-1", 3600);
        enqueueChat();
        enqueueChat();

        client.chat(hello());
        client.chat(hello());

        assertEquals(1, tokenServer.getRequestCount());
        assertEquals("Bearer ya29.TOKEN-1", modelServer.takeRequest().getHeader("Authorization"));
        assertEquals("Bearer ya29.TOKEN-1", modelServer.takeRequest().getHeader("Authorization"));
    }

    @Test
    public void test_token_everyRetryAttemptCarriesAFreshToken() throws Exception {
        // A call that retries for minutes must not keep sending the token it started with. The first token lives 1 s and is
        // renewed after 0.5 s; the retry sleeps at least 0.56 s.
        client.retryBaseDelayMs = 700L;
        enqueueToken("ya29.OLD", 1);
        enqueueToken("ya29.NEW", 3600);
        modelServer.enqueue(new MockResponse().setResponseCode(503).setBody("{\"error\":{\"status\":\"UNAVAILABLE\"}}"));
        enqueueChat();

        final LlmChatResponse response = client.chat(hello());

        assertEquals("Hello from Vertex", response.getContent());
        assertEquals("Bearer ya29.OLD", modelServer.takeRequest().getHeader("Authorization"));
        assertEquals("Bearer ya29.NEW", modelServer.takeRequest().getHeader("Authorization"));
    }

    // --- 401 and other failures ---

    @Test
    public void test_401_isAnAuthErrorAndTheNextCallFetchesANewToken() throws Exception {
        enqueueToken("ya29.REJECTED", 3600);
        enqueueToken("ya29.SECOND", 3600);
        modelServer.enqueue(new MockResponse().setResponseCode(401).setBody("{\"error\":{\"status\":\"UNAUTHENTICATED\"}}"));
        enqueueChat();

        final LlmException e = assertThrows(LlmException.class, () -> client.chat(hello()));

        assertEquals(LlmException.ERROR_AUTH, e.getErrorCode());
        assertFalse(e.getMessage().contains("ya29."));
        Assertions.assertEquals(1, modelServer.getRequestCount(), "401 is not retried");

        assertEquals("Hello from Vertex", client.chat(hello()).getContent());
        assertEquals("Bearer ya29.REJECTED", modelServer.takeRequest().getHeader("Authorization"));
        assertEquals("Bearer ya29.SECOND", modelServer.takeRequest().getHeader("Authorization"));
    }

    @Test
    public void test_403_isAnAuthErrorWithoutDroppingTheToken() throws Exception {
        enqueueToken("ya29.TOKEN-1", 3600);
        modelServer.enqueue(new MockResponse().setResponseCode(403).setBody("{\"error\":{\"status\":\"PERMISSION_DENIED\"}}"));
        enqueueChat();

        final LlmException e = assertThrows(LlmException.class, () -> client.chat(hello()));
        assertEquals(LlmException.ERROR_AUTH, e.getErrorCode());
        client.chat(hello());

        assertEquals(1, tokenServer.getRequestCount());
    }

    @Test
    public void test_tokenEndpointRejectsTheGrant_authErrorWithoutSecrets() throws Exception {
        tokenServer.enqueue(new MockResponse().setResponseCode(400)
                .setBody("{\"error\":\"invalid_grant\",\"error_description\":\"Token has been expired or revoked.\"}"));

        final List<String> logs = new ArrayList<>();
        final LlmException e = captureLogs(logs, () -> assertThrows(LlmException.class, () -> client.chat(hello())));

        assertEquals(LlmException.ERROR_AUTH, e.getErrorCode());
        assertTrue(logs.stream().anyMatch(m -> m.contains("Could not obtain a Google access token")), "the failure is logged: " + logs);
        assertTrue(e.getMessage().contains("invalid_grant"), e.getMessage());
        Assertions.assertEquals(0, modelServer.getRequestCount(), "no model call without a token");
        assertNoSecret(e, logs);
    }

    @Test
    public void test_tokenEndpointDown_connectionError() throws Exception {
        tokenServer.shutdown();

        final LlmException e = assertThrows(LlmException.class, () -> client.chat(hello()));

        assertEquals(LlmException.ERROR_CONNECTION, e.getErrorCode());
    }

    @Test
    public void test_tokenEndpointDoesNotAnswer_timeout() throws Exception {
        client.timeoutMs = 500;
        tokenServer.enqueue(new MockResponse().setSocketPolicy(okhttp3.mockwebserver.SocketPolicy.NO_RESPONSE));

        final LlmException e = assertThrows(LlmException.class, () -> client.chat(hello()));

        assertEquals(LlmException.ERROR_TIMEOUT, e.getErrorCode());
    }

    @Test
    public void test_streamChat_authFailureReachesTheCallback() throws Exception {
        tokenServer.enqueue(new MockResponse().setResponseCode(400).setBody("{\"error\":\"invalid_grant\"}"));
        final RecordingCallback callback = new RecordingCallback();

        assertThrows(LlmException.class, () -> client.streamChat(hello(), callback));

        assertTrue(callback.error.get() instanceof LlmException);
        assertEquals(LlmException.ERROR_AUTH, ((LlmException) callback.error.get()).getErrorCode());
    }

    @Test
    public void test_missingProject_failsEarlyAndStreamErrorsReachTheCallback() {
        client.config.remove("vertex.project");

        final LlmException chatError = assertThrows(LlmException.class, () -> client.chat(hello()));
        assertEquals(LlmException.ERROR_AUTH, chatError.getErrorCode());
        assertTrue(chatError.getMessage().contains("vertex.project"));

        final RecordingCallback callback = new RecordingCallback();
        assertThrows(LlmException.class, () -> client.streamChat(hello(), callback));
        assertTrue(callback.error.get() instanceof LlmException);
        assertEquals(0, tokenServer.getRequestCount());
        assertEquals(0, modelServer.getRequestCount());
    }

    @Test
    public void test_invalidLocation_isRejectedBeforeAnyRequest() {
        client.config.put("vertex.location", "evil.example.com/x");

        final LlmException e = assertThrows(LlmException.class, () -> client.chat(hello()));

        assertTrue(e.getMessage().contains("vertex.location"));
        assertEquals(0, modelServer.getRequestCount());
    }

    // --- metadata server ---

    @Test
    public void test_metadataServer_tokenAndProjectWithoutAnyFile() throws Exception {
        client.config.remove("adc.credentials.file");
        client.config.remove("vertex.project");
        client.env.put("GCE_METADATA_HOST", tokenServer.getHostName() + ":" + tokenServer.getPort());
        // The project is resolved before the first request is built, i.e. before the token is fetched.
        tokenServer.enqueue(new MockResponse().setBody("metadata-project"));
        enqueueToken("ya29.META", 3599);
        enqueueChat();

        client.chat(hello());

        final RecordedRequest request = modelServer.takeRequest();
        assertEquals("Bearer ya29.META", request.getHeader("Authorization"));
        assertTrue(request.getPath().contains("/projects/metadata-project/"), request.getPath());
        assertEquals("/computeMetadata/v1/project/project-id", tokenServer.takeRequest().getPath());
        final RecordedRequest metadataTokenRequest = tokenServer.takeRequest();
        assertEquals("/computeMetadata/v1/instance/service-accounts/default/token", metadataTokenRequest.getPath());
        assertEquals("Google", metadataTokenRequest.getHeader("Metadata-Flavor"));
    }

    // --- availability ---

    @Test
    public void test_availability_adcModeNeedsNoApiKeyAndMakesNoNetworkCall() {
        client.apiKey = "";

        assertTrue(client.isAvailable());

        assertEquals(0, tokenServer.getRequestCount());
        assertEquals(0, modelServer.getRequestCount());
    }

    @Test
    public void test_availability_noProjectMeansUnavailable() {
        client.config.remove("vertex.project");
        client.config.put("adc.credentials.file", tmpDir.resolve("user.json").toString());

        assertFalse(client.isAvailable());
    }

    @Test
    public void test_availability_brokenCredentialsFileMeansUnavailable() throws Exception {
        final Path broken = tmpDir.resolve("broken.json");
        Files.writeString(broken, "{ not json");
        client.config.put("adc.credentials.file", broken.toString());

        assertFalse(client.isAvailable());
    }

    @Test
    public void test_availability_noCredentialsAtAllMeansUnavailable() {
        client.config.remove("adc.credentials.file");

        assertFalse(client.isAvailable());
    }

    // --- the API-key mode is unchanged ---

    @Test
    public void test_apiKeyMode_isTheDefaultAndSendsTheKeyHeader() throws Exception {
        client.config.remove("auth.type");
        client.apiKey = "the-api-key";
        client.apiUrl = modelServer.url("/v1beta").toString();
        enqueueChat();

        client.chat(hello());

        final RecordedRequest request = modelServer.takeRequest();
        assertEquals("/v1beta/models/gemini-3.5-flash-lite:generateContent", request.getPath());
        assertEquals("the-api-key", request.getHeader("x-goog-api-key"));
        assertNull(request.getHeader("Authorization"));
        assertNull(request.getHeader("x-goog-user-project"));
        assertEquals(0, tokenServer.getRequestCount());
    }

    @Test
    public void test_apiKeyMode_explicitValueAndStreaming() throws Exception {
        client.config.put("auth.type", " API_KEY ");
        client.apiKey = "the-api-key";
        client.apiUrl = modelServer.url("/v1beta").toString();
        modelServer.enqueue(new MockResponse()
                .setBody("data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"ok\"}]}," + "\"finishReason\":\"STOP\"}]}\n\n"));
        final RecordingCallback callback = new RecordingCallback();

        client.streamChat(hello(), callback);

        assertEquals("ok", callback.text.toString());
        final RecordedRequest request = modelServer.takeRequest();
        assertEquals("/v1beta/models/gemini-3.5-flash-lite:streamGenerateContent?alt=sse", request.getPath());
        assertEquals("the-api-key", request.getHeader("x-goog-api-key"));
        assertNull(request.getHeader("Authorization"));
    }

    @Test
    public void test_apiKeyMode_unknownValueFallsBackWithAWarningAndStillNeedsTheKey() throws Exception {
        client.config.put("auth.type", "oauth");
        client.apiKey = "";
        client.apiUrl = modelServer.url("/v1beta").toString();
        final List<String> logs = new ArrayList<>();

        captureLogs(logs, () -> {
            assertFalse(client.isAvailable());
            assertFalse(client.isAvailable());
            return null;
        });

        final long warnings = logs.stream().filter(m -> m.contains("auth.type") && m.contains("not recognized")).count();
        Assertions.assertEquals(1L, warnings, "warned once per value: " + logs);
    }

    // --- nothing secret reaches a log ---

    @Test
    public void test_logsNeverContainTokensOrCredentialsAtDebugLevel() throws Exception {
        enqueueToken("ya29." + SECRET, 3600);
        enqueueChat();
        enqueueChat();
        modelServer.enqueue(new MockResponse().setResponseCode(401).setBody("{}"));
        final List<String> logs = new ArrayList<>();

        captureLogs(logs, () -> {
            client.chat(hello());
            client.chat(hello());
            assertThrows(LlmException.class, () -> client.chat(hello()));
            client.isAvailable();
            return null;
        });

        assertTrue(logs.stream().anyMatch(m -> m.contains("Chat response received")), "INFO lines are captured: " + logs);
        assertTrue(logs.stream().anyMatch(m -> m.contains("requestBody=")), "DEBUG lines are captured: " + logs);
        for (final String line : logs) {
            assertFalse(line.contains(SECRET), "secret in log line: " + line);
            assertFalse(line.contains("Bearer"), "authorization header in log line: " + line);
        }
    }

    private void assertNoSecret(final Throwable e, final List<String> logs) {
        for (Throwable t = e; t != null; t = t.getCause()) {
            assertFalse(String.valueOf(t.getMessage()).contains(SECRET), "secret in exception: " + t.getMessage());
        }
        for (final String line : logs) {
            assertFalse(line.contains(SECRET), "secret in log line: " + line);
        }
    }

    private <T> T captureLogs(final List<String> sink, final java.util.concurrent.Callable<T> action) throws Exception {
        final Class<?>[] sources = { GeminiLlmClient.class, GeminiAdcSupport.class, org.codelibs.fess.gemini.AdcTokenProvider.class };
        final CapturingAppender appender = new CapturingAppender();
        appender.start();
        final Map<String, Level> previousLevels = new HashMap<>();
        for (final Class<?> source : sources) {
            previousLevels.put(source.getName(), LogManager.getLogger(source).getLevel());
            // Set the level first: it can replace the logger's configuration, and an appender added earlier would be lost with it.
            Configurator.setLevel(source.getName(), Level.DEBUG);
            ((org.apache.logging.log4j.core.Logger) LogManager.getLogger(source)).addAppender(appender);
        }
        try {
            return action.call();
        } finally {
            for (final Class<?> source : sources) {
                ((org.apache.logging.log4j.core.Logger) LogManager.getLogger(source)).removeAppender(appender);
                Configurator.setLevel(source.getName(), previousLevels.get(source.getName()));
            }
            appender.stop();
            sink.addAll(appender.snapshot());
        }
    }

    private static final class CapturingAppender extends AbstractAppender {
        private final List<String> messages = Collections.synchronizedList(new ArrayList<>());

        CapturingAppender() {
            super("CaptureAdcLogs-" + System.nanoTime(), null, null, true, Property.EMPTY_ARRAY);
        }

        @Override
        public void append(final LogEvent event) {
            final StringBuilder buf = new StringBuilder(event.getMessage().getFormattedMessage());
            Throwable thrown = event.getThrown();
            for (int depth = 0; thrown != null && depth < 16; thrown = thrown.getCause(), depth++) {
                buf.append(" | thrown: ").append(thrown.getClass().getName()).append(": ").append(thrown.getMessage());
            }
            messages.add(buf.toString());
        }

        List<String> snapshot() {
            synchronized (messages) {
                return new ArrayList<>(messages);
            }
        }
    }

    /** The client under test with the Fess configuration replaced by maps. */
    private static final class AdcClient extends GeminiLlmClient {
        final Map<String, String> config = new HashMap<>();
        final Map<String, String> env = new HashMap<>();
        String apiKey = "";
        String apiUrl = "https://generativelanguage.googleapis.com/v1beta";
        long retryBaseDelayMs = 1L;
        int timeoutMs = 30000;

        @Override
        protected String getConfigString(final String keySuffix, final String defaultValue) {
            final String value = config.get(keySuffix);
            return value != null ? value : defaultValue;
        }

        @Override
        protected String getEnv(final String name) {
            return env.get(name);
        }

        @Override
        protected String getApiKey() {
            return apiKey;
        }

        @Override
        protected String getApiUrl() {
            return apiUrl;
        }

        @Override
        protected String getModel() {
            return "gemini-3.5-flash-lite";
        }

        @Override
        protected int getTimeout() {
            return timeoutMs;
        }

        @Override
        protected String getLlmType() {
            return NAME;
        }

        @Override
        protected boolean isRagChatEnabled() {
            return false;
        }

        @Override
        protected int getAvailabilityCheckInterval() {
            return 0;
        }

        @Override
        protected int getRetryMaxAttempts() {
            return 3;
        }

        @Override
        protected long getRetryBaseDelayMs() {
            return retryBaseDelayMs;
        }

        @Override
        protected String getProxyHost() {
            return "";
        }

        @Override
        protected Integer getProxyPort() {
            return null;
        }

        @Override
        protected String getProxyUsername() {
            return "";
        }

        @Override
        protected String getProxyPassword() {
            return "";
        }
    }
}
