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
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicReference;

import org.apache.logging.log4j.Level;
import org.apache.logging.log4j.LogManager;
import org.apache.logging.log4j.core.LogEvent;
import org.apache.logging.log4j.core.appender.AbstractAppender;
import org.apache.logging.log4j.core.config.Configurator;
import org.apache.logging.log4j.core.config.Property;
import org.codelibs.fess.gemini.GeminiApiUrl;
import org.codelibs.fess.util.CredentialUrlUtil;
import org.codelibs.fess.llm.LlmChatRequest;
import org.codelibs.fess.llm.LlmChatResponse;
import org.codelibs.fess.llm.LlmException;
import org.codelibs.fess.llm.LlmMessage;
import org.codelibs.fess.llm.LlmStreamCallback;
import org.codelibs.fess.llm.LlmUsage;
import org.codelibs.fess.llm.gemini.GeminiLlmClient.StreamSummary;
import org.codelibs.fess.unit.UnitFessTestCase;
import org.junit.jupiter.api.Test;

import org.junit.jupiter.api.TestInfo;

import tools.jackson.databind.JsonNode;

import okhttp3.mockwebserver.MockResponse;
import okhttp3.mockwebserver.MockWebServer;
import okhttp3.mockwebserver.RecordedRequest;

public class GeminiLlmClientTest extends UnitFessTestCase {

    private TestableGeminiLlmClient client;
    private MockWebServer mockServer;

    @Override
    protected void setUp(TestInfo testInfo) throws Exception {
        super.setUp(testInfo);
        client = new TestableGeminiLlmClient();
        mockServer = new MockWebServer();
        mockServer.start();
    }

    @Override
    protected void tearDown(TestInfo testInfo) throws Exception {
        if (client != null) {
            client.destroy();
        }
        if (mockServer != null) {
            mockServer.shutdown();
        }
        super.tearDown(testInfo);
    }

    @Test
    public void test_getName() {
        assertEquals("gemini", client.getName());
    }

    @Test
    public void test_isAvailable_noApiKey() {
        client.setTestApiKey("");
        client.setTestApiUrl("https://generativelanguage.googleapis.com/v1beta");
        assertFalse(client.isAvailable());
    }

    @Test
    public void test_isAvailable_nullApiKey() {
        client.setTestApiKey(null);
        client.setTestApiUrl("https://generativelanguage.googleapis.com/v1beta");
        assertFalse(client.isAvailable());
    }

    @Test
    public void test_isAvailable_noApiUrl() {
        client.setTestApiKey("test-api-key");
        client.setTestApiUrl("");
        assertFalse(client.isAvailable());
    }

    @Test
    public void test_isAvailable_nullApiUrl() {
        client.setTestApiKey("test-api-key");
        client.setTestApiUrl(null);
        assertFalse(client.isAvailable());
    }

    @Test
    public void test_isAvailable_valid() throws IOException {
        // Mock the models endpoint for availability check
        mockServer.enqueue(new MockResponse().setBody("{\"models\":[]}").addHeader("Content-Type", "application/json"));
        setupClientForMockServer();
        assertTrue(client.isAvailable());
    }

    @Test
    public void test_convertMessage_user() {
        final LlmMessage message = LlmMessage.user("Hello, how are you?");
        final Map<String, Object> result = client.convertMessage(message);

        assertEquals("user", result.get("role"));
        @SuppressWarnings("unchecked")
        final List<Map<String, String>> parts = (List<Map<String, String>>) result.get("parts");
        assertEquals(1, parts.size());
        assertEquals("Hello, how are you?", parts.get(0).get("text"));
    }

    @Test
    public void test_convertMessage_assistant() {
        final LlmMessage message = LlmMessage.assistant("I'm doing well, thank you!");
        final Map<String, Object> result = client.convertMessage(message);

        // Assistant should be converted to "model" for Gemini
        assertEquals("model", result.get("role"));
        @SuppressWarnings("unchecked")
        final List<Map<String, String>> parts = (List<Map<String, String>>) result.get("parts");
        assertEquals(1, parts.size());
        assertEquals("I'm doing well, thank you!", parts.get(0).get("text"));
    }

    @Test
    public void test_buildRequestBody_defaultValues() {
        client.setTestModel("gemini-2.5-flash");

        final LlmChatRequest request = new LlmChatRequest().setTemperature(0.7).setMaxTokens(4096).addUserMessage("Hello");

        final Map<String, Object> body = client.buildRequestBody(request);

        // Check contents
        @SuppressWarnings("unchecked")
        final List<Map<String, Object>> contents = (List<Map<String, Object>>) body.get("contents");
        assertEquals(1, contents.size());
        assertEquals("user", contents.get(0).get("role"));

        @SuppressWarnings("unchecked")
        final List<Map<String, String>> parts = (List<Map<String, String>>) contents.get(0).get("parts");
        assertEquals("Hello", parts.get(0).get("text"));

        // Check generation config
        @SuppressWarnings("unchecked")
        final Map<String, Object> generationConfig = (Map<String, Object>) body.get("generationConfig");
        assertEquals(0.7, generationConfig.get("temperature"));
        assertEquals(4096, generationConfig.get("maxOutputTokens"));

        // No system instruction for this request
        assertNull(body.get("systemInstruction"));
    }

    @Test
    public void test_buildRequestBody_withSystemMessage() {
        client.setTestModel("gemini-2.5-flash");
        client.setTestTemperature(0.7);
        client.setTestMaxTokens(4096);

        final LlmChatRequest request = new LlmChatRequest().addSystemMessage("You are a helpful assistant.").addUserMessage("Hello");

        final Map<String, Object> body = client.buildRequestBody(request);

        // Check system instruction
        @SuppressWarnings("unchecked")
        final Map<String, Object> systemInstruction = (Map<String, Object>) body.get("systemInstruction");
        assertNotNull(systemInstruction);

        @SuppressWarnings("unchecked")
        final List<Map<String, String>> systemParts = (List<Map<String, String>>) systemInstruction.get("parts");
        assertEquals(1, systemParts.size());
        assertEquals("You are a helpful assistant.", systemParts.get(0).get("text"));

        // Check contents (should not include system message)
        @SuppressWarnings("unchecked")
        final List<Map<String, Object>> contents = (List<Map<String, Object>>) body.get("contents");
        assertEquals(1, contents.size());
        assertEquals("user", contents.get(0).get("role"));
    }

    @Test
    public void test_buildRequestBody_withMultipleSystemMessages() {
        client.setTestModel("gemini-2.5-flash");
        client.setTestTemperature(0.7);
        client.setTestMaxTokens(4096);

        final LlmChatRequest request = new LlmChatRequest().addSystemMessage("You are a helpful assistant.")
                .addSystemMessage("Always be polite.")
                .addUserMessage("Hello");

        final Map<String, Object> body = client.buildRequestBody(request);

        // Check system instruction (should be combined)
        @SuppressWarnings("unchecked")
        final Map<String, Object> systemInstruction = (Map<String, Object>) body.get("systemInstruction");
        assertNotNull(systemInstruction);

        @SuppressWarnings("unchecked")
        final List<Map<String, String>> systemParts = (List<Map<String, String>>) systemInstruction.get("parts");
        assertEquals(1, systemParts.size());
        assertEquals("You are a helpful assistant.\nAlways be polite.", systemParts.get(0).get("text"));
    }

    @Test
    public void test_buildRequestBody_withRequestTemperature() {
        client.setTestModel("gemini-2.5-flash");
        client.setTestTemperature(0.7);
        client.setTestMaxTokens(4096);

        final LlmChatRequest request = new LlmChatRequest().setTemperature(0.5).addUserMessage("Hello");

        final Map<String, Object> body = client.buildRequestBody(request);

        @SuppressWarnings("unchecked")
        final Map<String, Object> generationConfig = (Map<String, Object>) body.get("generationConfig");
        assertEquals(0.5, generationConfig.get("temperature"));
    }

    @Test
    public void test_buildRequestBody_withRequestMaxTokens() {
        client.setTestModel("gemini-2.5-flash");
        client.setTestTemperature(0.7);
        client.setTestMaxTokens(4096);

        final LlmChatRequest request = new LlmChatRequest().setMaxTokens(1000).addUserMessage("Hello");

        final Map<String, Object> body = client.buildRequestBody(request);

        @SuppressWarnings("unchecked")
        final Map<String, Object> generationConfig = (Map<String, Object>) body.get("generationConfig");
        assertEquals(1000, generationConfig.get("maxOutputTokens"));
    }

    @Test
    public void test_buildRequestBody_multipleMessages() {
        client.setTestModel("gemini-2.5-flash");
        client.setTestTemperature(0.7);
        client.setTestMaxTokens(4096);

        final LlmChatRequest request = new LlmChatRequest().addSystemMessage("You are a helpful assistant.")
                .addUserMessage("What is the weather?")
                .addAssistantMessage("I cannot access weather information.")
                .addUserMessage("OK");

        final Map<String, Object> body = client.buildRequestBody(request);

        @SuppressWarnings("unchecked")
        final List<Map<String, Object>> contents = (List<Map<String, Object>>) body.get("contents");
        assertEquals(3, contents.size());

        // First message: user
        assertEquals("user", contents.get(0).get("role"));
        @SuppressWarnings("unchecked")
        final List<Map<String, String>> parts0 = (List<Map<String, String>>) contents.get(0).get("parts");
        assertEquals("What is the weather?", parts0.get(0).get("text"));

        // Second message: model (converted from assistant)
        assertEquals("model", contents.get(1).get("role"));
        @SuppressWarnings("unchecked")
        final List<Map<String, String>> parts1 = (List<Map<String, String>>) contents.get(1).get("parts");
        assertEquals("I cannot access weather information.", parts1.get(0).get("text"));

        // Third message: user
        assertEquals("user", contents.get(2).get("role"));
        @SuppressWarnings("unchecked")
        final List<Map<String, String>> parts2 = (List<Map<String, String>>) contents.get(2).get("parts");
        assertEquals("OK", parts2.get(0).get("text"));
    }

    @Test
    public void test_buildApiUrl_nonStreaming() {
        client.setTestApiUrl("https://generativelanguage.googleapis.com/v1beta");
        client.setTestApiKey("test-key");

        final String url = client.buildApiUrl("gemini-2.5-flash", false);

        assertEquals("https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent", url);
    }

    @Test
    public void test_buildApiUrl_streaming() {
        client.setTestApiUrl("https://generativelanguage.googleapis.com/v1beta");
        client.setTestApiKey("test-key");

        final String url = client.buildApiUrl("gemini-2.5-flash", true);

        assertEquals("https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:streamGenerateContent?alt=sse", url);
    }

    @Test
    public void test_getModelName_fromRequest() {
        client.setTestModel("gemini-2.5-flash");

        final LlmChatRequest request = new LlmChatRequest().setModel("gemini-1.5-pro").addUserMessage("Hello");

        assertEquals("gemini-1.5-pro", client.getModelName(request));
    }

    @Test
    public void test_getModelName_fromConfig() {
        client.setTestModel("gemini-2.5-flash");

        final LlmChatRequest request = new LlmChatRequest().addUserMessage("Hello");

        assertEquals("gemini-2.5-flash", client.getModelName(request));
    }

    @Test
    public void test_getModelName_blankModelUsesDefault() {
        client.setTestModel("gemini-2.5-flash");

        final LlmChatRequest request = new LlmChatRequest().setModel("").addUserMessage("Hello");

        assertEquals("gemini-2.5-flash", client.getModelName(request));
    }

    @Test
    public void test_getModelName_nullModelUsesDefault() {
        client.setTestModel("gemini-2.5-flash");

        final LlmChatRequest request = new LlmChatRequest().setModel(null).addUserMessage("Hello");

        assertEquals("gemini-2.5-flash", client.getModelName(request));
    }

    @Test
    public void test_init() {
        client.setTestTimeout(30000);
        client.init();
        assertNotNull(client.getHttpClient());
    }

    @Test
    public void test_getHttpClient_lazyInitialization() {
        client.setTestTimeout(60000);
        // First call should initialize the client
        assertNotNull(client.getHttpClient());
        // Second call should return the same client
        assertNotNull(client.getHttpClient());
    }

    @Test
    public void test_buildRequestBody_withThinkingBudget() {
        // Gemini 2.x retains the integer thinkingBudget field on the wire.
        client.setTestModel("gemini-2.5-flash");
        client.setTestTemperature(0.7);
        client.setTestMaxTokens(4096);

        final LlmChatRequest request = new LlmChatRequest().setThinkingBudget(1024).addUserMessage("Hello");

        final Map<String, Object> body = client.buildRequestBody(request);

        @SuppressWarnings("unchecked")
        final Map<String, Object> generationConfig = (Map<String, Object>) body.get("generationConfig");
        assertNotNull(generationConfig);

        @SuppressWarnings("unchecked")
        final Map<String, Object> thinkingConfig = (Map<String, Object>) generationConfig.get("thinkingConfig");
        assertNotNull(thinkingConfig);
        assertEquals(1024, thinkingConfig.get("thinkingBudget"));
    }

    @Test
    public void test_buildRequestBody_withThinkingBudgetZero() {
        // Gemini 2.x retains the integer thinkingBudget field on the wire.
        client.setTestModel("gemini-2.5-flash");
        client.setTestTemperature(0.3);
        client.setTestMaxTokens(500);

        final LlmChatRequest request = new LlmChatRequest().setThinkingBudget(0).addUserMessage("Detect intent");

        final Map<String, Object> body = client.buildRequestBody(request);

        @SuppressWarnings("unchecked")
        final Map<String, Object> generationConfig = (Map<String, Object>) body.get("generationConfig");
        assertNotNull(generationConfig);

        @SuppressWarnings("unchecked")
        final Map<String, Object> thinkingConfig = (Map<String, Object>) generationConfig.get("thinkingConfig");
        assertNotNull(thinkingConfig);
        assertEquals(0, thinkingConfig.get("thinkingBudget"));
    }

    @Test
    public void test_buildRequestBody_withoutThinkingBudget() {
        client.setTestModel("gemini-2.5-flash");

        final LlmChatRequest request = new LlmChatRequest().setTemperature(0.7).setMaxTokens(4096).addUserMessage("Hello");

        final Map<String, Object> body = client.buildRequestBody(request);

        @SuppressWarnings("unchecked")
        final Map<String, Object> generationConfig = (Map<String, Object>) body.get("generationConfig");
        assertNotNull(generationConfig);
        assertNull(generationConfig.get("thinkingConfig"));
    }

    @Test
    public void test_buildRequestBody_noSystemMessage() {
        client.setTestModel("gemini-2.5-flash");
        client.setTestTemperature(0.7);
        client.setTestMaxTokens(4096);

        final LlmChatRequest request =
                new LlmChatRequest().addUserMessage("Hello").addAssistantMessage("Hi there!").addUserMessage("How are you?");

        final Map<String, Object> body = client.buildRequestBody(request);

        // No system instruction
        assertNull(body.get("systemInstruction"));

        // Check contents
        @SuppressWarnings("unchecked")
        final List<Map<String, Object>> contents = (List<Map<String, Object>>) body.get("contents");
        assertEquals(3, contents.size());
    }

    @Test
    public void test_convertMessage_preservesUserRole() {
        final LlmMessage message = LlmMessage.user("Test message");
        final Map<String, Object> result = client.convertMessage(message);

        assertEquals("user", result.get("role"));
    }

    @Test
    public void test_convertMessage_convertsAssistantToModel() {
        final LlmMessage message = LlmMessage.assistant("Test response");
        final Map<String, Object> result = client.convertMessage(message);

        // "assistant" should be converted to "model" for Gemini API
        assertEquals("model", result.get("role"));
    }

    // ========== chat() method tests ==========

    @Test
    public void test_chat_success() throws IOException {
        final String responseJson = """
                {
                    "candidates": [{
                        "content": {
                            "parts": [{
                                "text": "Hello! How can I help you today?"
                            }],
                            "role": "model"
                        },
                        "finishReason": "STOP"
                    }],
                    "usageMetadata": {
                        "promptTokenCount": 10,
                        "candidatesTokenCount": 20,
                        "totalTokenCount": 30
                    },
                    "modelVersion": "gemini-2.0-flash"
                }
                """;

        mockServer.enqueue(new MockResponse().setBody(responseJson).addHeader("Content-Type", "application/json"));

        setupClientForMockServer();

        final LlmChatRequest request = new LlmChatRequest().addUserMessage("Hello");
        final LlmChatResponse response = client.chat(request);

        assertEquals("Hello! How can I help you today?", response.getContent());
        assertEquals("STOP", response.getFinishReason());
        assertEquals("gemini-2.0-flash", response.getModel());
        assertEquals(10, response.getPromptTokens());
        assertEquals(20, response.getCompletionTokens());
        assertEquals(30, response.getTotalTokens());
    }

    @Test
    public void test_chat_successWithMinimalResponse() throws IOException {
        final String responseJson = """
                {
                    "candidates": [{
                        "content": {
                            "parts": [{
                                "text": "Response text"
                            }]
                        }
                    }]
                }
                """;

        mockServer.enqueue(new MockResponse().setBody(responseJson).addHeader("Content-Type", "application/json"));

        setupClientForMockServer();

        final LlmChatRequest request = new LlmChatRequest().addUserMessage("Hello");
        final LlmChatResponse response = client.chat(request);

        assertEquals("Response text", response.getContent());
    }

    @Test
    public void test_chat_successWithoutModelVersion() throws IOException {
        final String responseJson = """
                {
                    "candidates": [{
                        "content": {
                            "parts": [{
                                "text": "Response text"
                            }]
                        }
                    }]
                }
                """;

        mockServer.enqueue(new MockResponse().setBody(responseJson).addHeader("Content-Type", "application/json"));

        setupClientForMockServer();

        final LlmChatRequest request = new LlmChatRequest().addUserMessage("Hello");
        final LlmChatResponse response = client.chat(request);

        // Should use the configured model name when modelVersion is not in response
        assertEquals("gemini-2.0-flash", response.getModel());
    }

    @Test
    public void test_chat_errorResponse_withBody() throws IOException {
        final String errorJson = """
                {
                    "error": {
                        "code": 401,
                        "message": "API key not valid. Please pass a valid API key.",
                        "status": "UNAUTHENTICATED"
                    }
                }
                """;

        mockServer.enqueue(new MockResponse().setResponseCode(401).setBody(errorJson).addHeader("Content-Type", "application/json"));

        setupClientForMockServer();

        final LlmChatRequest request = new LlmChatRequest().addUserMessage("Hello");

        try {
            client.chat(request);
            fail("Expected LlmException to be thrown");
        } catch (final LlmException error) {
            assertTrue(error.getMessage().contains("401"));
        }
    }

    @Test
    public void test_chat_errorResponse_quotaExceeded() throws IOException {
        final String errorJson = """
                {
                    "error": {
                        "code": 429,
                        "message": "Resource has been exhausted",
                        "status": "RESOURCE_EXHAUSTED"
                    }
                }
                """;

        mockServer.enqueue(new MockResponse().setResponseCode(429).setBody(errorJson).addHeader("Content-Type", "application/json"));

        setupClientForMockServer();
        client.setTestRetryBaseDelayMs(0);
        client.setTestRetryMaxAttempts(1);

        final LlmChatRequest request = new LlmChatRequest().addUserMessage("Hello");

        try {
            client.chat(request);
            fail("Expected LlmException to be thrown");
        } catch (final LlmException error) {
            assertTrue(causeChainContains(error, "429"));
        }
    }

    @Test
    public void test_chat_errorResponse_serverError() throws IOException {
        final String errorJson = """
                {
                    "error": {
                        "code": 500,
                        "message": "Internal error encountered",
                        "status": "INTERNAL"
                    }
                }
                """;

        mockServer.enqueue(new MockResponse().setResponseCode(500).setBody(errorJson).addHeader("Content-Type", "application/json"));

        setupClientForMockServer();
        client.setTestRetryBaseDelayMs(0);
        client.setTestRetryMaxAttempts(1);

        final LlmChatRequest request = new LlmChatRequest().addUserMessage("Hello");

        try {
            client.chat(request);
            fail("Expected LlmException to be thrown");
        } catch (final LlmException error) {
            assertTrue(causeChainContains(error, "500"));
        }
    }

    @Test
    public void test_chat_errorResponse_emptyBody() throws IOException {
        mockServer.enqueue(new MockResponse().setResponseCode(503).setBody("").addHeader("Content-Type", "application/json"));

        setupClientForMockServer();
        client.setTestRetryBaseDelayMs(0);
        client.setTestRetryMaxAttempts(1);

        final LlmChatRequest request = new LlmChatRequest().addUserMessage("Hello");

        try {
            client.chat(request);
            fail("Expected LlmException to be thrown");
        } catch (final LlmException error) {
            assertTrue(causeChainContains(error, "503"));
        }
    }

    @Test
    public void test_chat_emptyCandidates() throws IOException {
        final String responseJson = """
                {
                    "candidates": []
                }
                """;

        mockServer.enqueue(new MockResponse().setBody(responseJson).addHeader("Content-Type", "application/json"));

        setupClientForMockServer();

        final LlmChatRequest request = new LlmChatRequest().addUserMessage("Hello");
        final LlmChatResponse response = client.chat(request);

        assertNull(response.getContent());
    }

    @Test
    public void test_chat_nullFinishReason() throws IOException {
        final String responseJson = """
                {
                    "candidates": [{
                        "content": {
                            "parts": [{
                                "text": "Test"
                            }]
                        },
                        "finishReason": null
                    }]
                }
                """;

        mockServer.enqueue(new MockResponse().setBody(responseJson).addHeader("Content-Type", "application/json"));

        setupClientForMockServer();

        final LlmChatRequest request = new LlmChatRequest().addUserMessage("Hello");
        final LlmChatResponse response = client.chat(request);

        assertEquals("Test", response.getContent());
        assertNull(response.getFinishReason());
    }

    @Test
    public void test_chat_partialUsageMetadata() throws IOException {
        final String responseJson = """
                {
                    "candidates": [{
                        "content": {
                            "parts": [{
                                "text": "Test"
                            }]
                        }
                    }],
                    "usageMetadata": {
                        "promptTokenCount": 5
                    }
                }
                """;

        mockServer.enqueue(new MockResponse().setBody(responseJson).addHeader("Content-Type", "application/json"));

        setupClientForMockServer();

        final LlmChatRequest request = new LlmChatRequest().addUserMessage("Hello");
        final LlmChatResponse response = client.chat(request);

        assertEquals(5, response.getPromptTokens());
        assertNull(response.getCompletionTokens());
        assertNull(response.getTotalTokens());
    }

    @Test
    public void test_chat_emptyParts() throws IOException {
        final String responseJson = """
                {
                    "candidates": [{
                        "content": {
                            "parts": []
                        }
                    }]
                }
                """;

        mockServer.enqueue(new MockResponse().setBody(responseJson).addHeader("Content-Type", "application/json"));

        setupClientForMockServer();

        final LlmChatRequest request = new LlmChatRequest().addUserMessage("Hello");
        final LlmChatResponse response = client.chat(request);

        assertNull(response.getContent());
    }

    // ========== streamChat() method tests ==========

    @Test
    public void test_streamChat_success() throws IOException {
        final String streamResponse = """
                [
                {"candidates":[{"content":{"parts":[{"text":"Hello"}],"role":"model"}}]},
                {"candidates":[{"content":{"parts":[{"text":" World"}],"role":"model"}}]},
                {"candidates":[{"content":{"parts":[{"text":"!"}],"role":"model"},"finishReason":"STOP"}]}
                ]
                """;

        mockServer.enqueue(new MockResponse().setBody(streamResponse).addHeader("Content-Type", "application/json"));

        setupClientForMockServer();

        final LlmChatRequest request = new LlmChatRequest().addUserMessage("Hello");
        final List<String> chunks = new ArrayList<>();
        final AtomicBoolean doneReceived = new AtomicBoolean(false);

        client.streamChat(request, new LlmStreamCallback() {
            @Override
            public void onChunk(final String content, final boolean done) {
                chunks.add(content);
                if (done) {
                    doneReceived.set(true);
                }
            }

            @Override
            public void onError(final Throwable error) {
                fail("Unexpected error: " + error.getMessage());
            }
        });

        assertEquals(3, chunks.size());
        assertEquals("Hello", chunks.get(0));
        assertEquals(" World", chunks.get(1));
        assertEquals("!", chunks.get(2));
        assertTrue(doneReceived.get());
    }

    @Test
    public void test_streamChat_multipleChunks() throws IOException {
        final String streamResponse = """
                [
                {"candidates":[{"content":{"parts":[{"text":"A"}]}}]},
                {"candidates":[{"content":{"parts":[{"text":"B"}]}}]},
                {"candidates":[{"content":{"parts":[{"text":"C"}]}}]},
                {"candidates":[{"content":{"parts":[{"text":"D"}]},"finishReason":"STOP"}]}
                ]
                """;

        mockServer.enqueue(new MockResponse().setBody(streamResponse).addHeader("Content-Type", "application/json"));

        setupClientForMockServer();

        final LlmChatRequest request = new LlmChatRequest().addUserMessage("Hello");
        final StringBuilder content = new StringBuilder();
        final AtomicInteger chunkCount = new AtomicInteger(0);

        client.streamChat(request, new LlmStreamCallback() {
            @Override
            public void onChunk(final String chunk, final boolean done) {
                content.append(chunk);
                chunkCount.incrementAndGet();
            }

            @Override
            public void onError(final Throwable error) {
                fail("Unexpected error: " + error.getMessage());
            }
        });

        assertEquals("ABCD", content.toString());
        assertEquals(4, chunkCount.get());
    }

    @Test
    public void test_streamChat_errorResponse_withBody() throws IOException {
        final String errorJson = """
                {
                    "error": {
                        "code": 429,
                        "message": "Resource has been exhausted",
                        "status": "RESOURCE_EXHAUSTED"
                    }
                }
                """;

        mockServer.enqueue(new MockResponse().setResponseCode(429).setBody(errorJson).addHeader("Content-Type", "application/json"));

        setupClientForMockServer();
        client.setTestRetryBaseDelayMs(0);
        client.setTestRetryMaxAttempts(1);

        final LlmChatRequest request = new LlmChatRequest().addUserMessage("Hello");
        final AtomicBoolean errorReceived = new AtomicBoolean(false);

        try {
            client.streamChat(request, new LlmStreamCallback() {
                @Override
                public void onChunk(final String content, final boolean done) {
                    fail("Should not receive chunks on error");
                }

                @Override
                public void onError(final Throwable error) {
                    errorReceived.set(true);
                }
            });
            fail("Expected LlmException to be thrown");
        } catch (final LlmException error) {
            assertTrue(causeChainContains(error, "429"));
            assertTrue(errorReceived.get());
        }
    }

    @Test
    public void test_streamChat_errorResponse_serverError() throws IOException {
        final String errorJson = """
                {
                    "error": {
                        "code": 500,
                        "message": "Internal error encountered"
                    }
                }
                """;

        mockServer.enqueue(new MockResponse().setResponseCode(500).setBody(errorJson).addHeader("Content-Type", "application/json"));

        setupClientForMockServer();
        client.setTestRetryBaseDelayMs(0);
        client.setTestRetryMaxAttempts(1);

        final LlmChatRequest request = new LlmChatRequest().addUserMessage("Hello");
        final AtomicBoolean errorReceived = new AtomicBoolean(false);

        try {
            client.streamChat(request, new LlmStreamCallback() {
                @Override
                public void onChunk(final String content, final boolean done) {
                    fail("Should not receive chunks on error");
                }

                @Override
                public void onError(final Throwable error) {
                    errorReceived.set(true);
                }
            });
            fail("Expected LlmException to be thrown");
        } catch (final LlmException error) {
            assertTrue(causeChainContains(error, "500"));
            assertTrue(errorReceived.get());
        }
    }

    @Test
    public void test_streamChat_emptyBody() throws IOException {
        // Neither a finishReason nor [DONE] arrived, so there is no answer to report as complete.
        mockServer.enqueue(new MockResponse().setResponseCode(200).setBody("").addHeader("Content-Type", "application/json"));

        setupClientForMockServer();

        final List<String> chunks = new ArrayList<>();

        final LlmException e = streamChatExpectingFailure(chunks);

        assertEquals(LlmException.ERROR_INVALID_RESPONSE, e.getErrorCode());
        assertEquals(0, chunks.size());
    }

    @Test
    public void test_streamChat_truncatedStream_invalidResponse() throws IOException {
        // The chunked body ends cleanly, but Gemini never said that the answer is complete.
        mockServer.enqueue(
                new MockResponse().setChunkedBody("data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"partial\"}]}}]}\n\n", 16)
                        .addHeader("Content-Type", "text/event-stream"));
        setupClientForMockServer();
        final List<String> chunks = new ArrayList<>();

        final LlmException e = streamChatExpectingFailure(chunks);

        assertEquals(LlmException.ERROR_INVALID_RESPONSE, e.getErrorCode());
        assertEquals(List.of("partial"), chunks);
    }

    @Test
    public void test_streamChat_errorEvent_throws() throws IOException {
        final Map<Integer, String> expected = new LinkedHashMap<>();
        expected.put(429, LlmException.ERROR_RATE_LIMIT);
        expected.put(500, LlmException.ERROR_SERVICE_UNAVAILABLE);
        expected.put(503, LlmException.ERROR_SERVICE_UNAVAILABLE);
        expected.put(400, LlmException.ERROR_UNKNOWN);
        setupClientForMockServer();
        for (final Map.Entry<Integer, String> entry : expected.entrySet()) {
            mockServer.enqueue(new MockResponse().setBody("data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"partial\"}]}}]}\n\n" //
                    + "data: {\"error\":{\"code\":" + entry.getKey() + ",\"message\":\"boom\",\"status\":\"X\"}}\n\n" + "data: [DONE]\n\n")
                    .addHeader("Content-Type", "text/event-stream"));
            final List<String> chunks = new ArrayList<>();

            final LlmException e = streamChatExpectingFailure(chunks);

            final String message = "code " + entry.getKey();
            assertEquals(message, entry.getValue(), e.getErrorCode());
            assertEquals(message, List.of("partial"), chunks);
        }
    }

    @Test
    public void test_streamChat_doneWithoutFinishReason_succeeds() throws IOException {
        mockServer.enqueue(
                new MockResponse().setBody("data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"ok\"}]}}]}\n\ndata: [DONE]\n\n")
                        .addHeader("Content-Type", "text/event-stream"));
        setupClientForMockServer();
        final List<String> chunks = new ArrayList<>();

        client.streamChat(new LlmChatRequest().addUserMessage("Hello"), (content, done) -> chunks.add(content));

        assertEquals(List.of("ok"), chunks);
    }

    @Test
    public void test_streamChat_blockedPrompt_succeeds() throws IOException {
        // A blocked prompt has no candidate and therefore no finishReason, yet the reply is complete.
        mockServer.enqueue(new MockResponse().setBody("data: {\"promptFeedback\":{\"blockReason\":\"SAFETY\"}}\n\n")
                .addHeader("Content-Type", "text/event-stream"));
        setupClientForMockServer();
        final List<String> chunks = new ArrayList<>();

        client.streamChat(new LlmChatRequest().addUserMessage("Hello"), (content, done) -> chunks.add(content));

        assertTrue(chunks.isEmpty());
    }

    /** Runs streamChat, expecting it to report the same LlmException to the callback and to the caller. */
    private LlmException streamChatExpectingFailure(final List<String> chunks) {
        final List<Throwable> errors = new ArrayList<>();
        try {
            client.streamChat(new LlmChatRequest().addUserMessage("Hello"), new LlmStreamCallback() {
                @Override
                public void onChunk(final String content, final boolean done) {
                    assertFalse(done, "a failed stream must not be reported as done");
                    chunks.add(content);
                }

                @Override
                public void onError(final Throwable error) {
                    errors.add(error);
                }
            });
        } catch (final LlmException e) {
            assertEquals(List.of(e), errors);
            return e;
        }
        throw new AssertionError("expected LlmException");
    }

    @Test
    public void test_streamChat_abandonedStreamIsNotDrained() throws IOException {
        // Closing an unfinished entity reads it to its end, so the model would keep generating an answer
        // nobody reads unless the request is cancelled first.
        final StringBuilder body = new StringBuilder();
        for (int i = 0; i < 200; i++) {
            body.append("data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"chunk").append(i).append("\"}]}}]}\n\n");
        }
        // ~15 KB at 256 bytes per 200 ms: reading it to the end takes about 11 seconds.
        mockServer.enqueue(new MockResponse().setBody(body.toString())
                .addHeader("Content-Type", "text/event-stream")
                .throttleBody(256, 200, java.util.concurrent.TimeUnit.MILLISECONDS));
        setupClientForMockServer();

        final IllegalStateException abort = new IllegalStateException("client disconnected");
        final long start = System.currentTimeMillis();
        try {
            client.streamChat(new LlmChatRequest().addUserMessage("Hello"), (content, done) -> {
                throw abort;
            });
            fail("expected the callback's exception to propagate");
        } catch (final IllegalStateException e) {
            assertSame(abort, e);
        }
        final long elapsed = System.currentTimeMillis() - start;
        assertTrue("streamChat kept reading the abandoned stream for " + elapsed + "ms", elapsed < 3000);
        assertEquals(1, mockServer.getRequestCount());
    }

    @Test
    public void test_streamChat_droppedStream_connectionError() throws IOException {
        mockServer.enqueue(new MockResponse()
                .setBody("data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"Hello\"}]}}]}\n\n"
                        + "data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\" World\"}]},\"finishReason\":\"STOP\"}]}\n\n")
                .addHeader("Content-Type", "text/event-stream")
                .setSocketPolicy(okhttp3.mockwebserver.SocketPolicy.DISCONNECT_DURING_RESPONSE_BODY));
        setupClientForMockServer();

        final List<Throwable> errors = new ArrayList<>();
        try {
            client.streamChat(new LlmChatRequest().addUserMessage("Hello"), new LlmStreamCallback() {
                @Override
                public void onChunk(final String content, final boolean done) {
                    // swallow
                }

                @Override
                public void onError(final Throwable error) {
                    errors.add(error);
                }
            });
            fail("expected LlmException");
        } catch (final LlmException e) {
            assertEquals(LlmException.ERROR_CONNECTION, e.getErrorCode());
        }
        assertEquals(1, errors.size());
    }

    @Test
    public void test_streamChat_finishReasonStop() throws IOException {
        final String streamResponse = """
                [
                {"candidates":[{"content":{"parts":[{"text":"Test"}]},"finishReason":"STOP"}]}
                ]
                """;

        mockServer.enqueue(new MockResponse().setBody(streamResponse).addHeader("Content-Type", "application/json"));

        setupClientForMockServer();

        final LlmChatRequest request = new LlmChatRequest().addUserMessage("Hello");
        final AtomicBoolean doneReceived = new AtomicBoolean(false);
        final List<String> chunks = new ArrayList<>();

        client.streamChat(request, new LlmStreamCallback() {
            @Override
            public void onChunk(final String content, final boolean done) {
                chunks.add(content);
                if (done) {
                    doneReceived.set(true);
                }
            }

            @Override
            public void onError(final Throwable error) {
                fail("Unexpected error: " + error.getMessage());
            }
        });

        assertEquals(1, chunks.size());
        assertEquals("Test", chunks.get(0));
        assertTrue(doneReceived.get());
    }

    @Test
    public void test_streamChat_finishReasonMaxTokens() throws IOException {
        final String streamResponse = """
                [
                {"candidates":[{"content":{"parts":[{"text":"Truncated"}]},"finishReason":"MAX_TOKENS"}]}
                ]
                """;

        mockServer.enqueue(new MockResponse().setBody(streamResponse).addHeader("Content-Type", "application/json"));

        setupClientForMockServer();

        final LlmChatRequest request = new LlmChatRequest().addUserMessage("Hello");
        final AtomicBoolean doneReceived = new AtomicBoolean(false);

        client.streamChat(request, new LlmStreamCallback() {
            @Override
            public void onChunk(final String content, final boolean done) {
                if (done) {
                    doneReceived.set(true);
                }
            }

            @Override
            public void onError(final Throwable error) {
                fail("Unexpected error: " + error.getMessage());
            }
        });

        assertTrue(doneReceived.get());
    }

    @Test
    public void test_streamChat_logsFinishReasonAndUsage() throws IOException {
        final String streamResponse =
                """
                        [
                        {"candidates":[{"content":{"parts":[{"text":"Hello"}],"role":"model"}}]},
                        {"responseId":"resp-abc","candidates":[{"content":{"parts":[{"text":" world"}],"role":"model"},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":12,"cachedContentTokenCount":3,"candidatesTokenCount":2,"totalTokenCount":14,"thoughtsTokenCount":0}}
                        ]
                        """;

        mockServer.enqueue(new MockResponse().setBody(streamResponse).addHeader("Content-Type", "text/event-stream"));
        setupClientForMockServer();

        final LlmChatRequest request = new LlmChatRequest().addUserMessage("Hi");
        final List<String> chunks = new ArrayList<>();
        final AtomicReference<StreamSummary> summaryRef = new AtomicReference<>();

        client.setStreamSummaryConsumer(summaryRef::set);

        client.streamChat(request, new LlmStreamCallback() {
            @Override
            public void onChunk(final String content, final boolean done) {
                chunks.add(content);
            }

            @Override
            public void onError(final Throwable error) {
                fail("Unexpected: " + error.getMessage());
            }
        });

        assertEquals(2, chunks.size());
        final StreamSummary s = summaryRef.get();
        assertNotNull(s);
        assertEquals("STOP", s.finishReason);
        assertEquals("resp-abc", s.responseId);
        assertEquals(2, s.objectCount);
        assertEquals(2, s.chunkCount);
        assertEquals(Integer.valueOf(2), s.candidatesTokenCount);
        assertEquals(Integer.valueOf(0), s.thoughtsTokenCount);
        assertEquals(Integer.valueOf(3), s.cachedContentTokenCount);
    }

    @Test
    public void test_streamChat_reportsUsageOnceAfterTheLastChunk() throws IOException {
        // usageMetadata grows with every chunk; only the totals of the last one are reported.
        final String streamResponse = "data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"Hel\"}],\"role\":\"model\"}}],"
                + "\"usageMetadata\":{\"promptTokenCount\":3,\"totalTokenCount\":3},\"modelVersion\":\"gemini-2.0-flash-001\"}\n\n"
                + "data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"lo\"}],\"role\":\"model\"},\"finishReason\":\"STOP\"}],"
                + "\"usageMetadata\":{\"promptTokenCount\":3,\"candidatesTokenCount\":2,\"totalTokenCount\":5},"
                + "\"modelVersion\":\"gemini-2.0-flash-001\"}\n\n";
        final List<String> events = new ArrayList<>();
        final List<LlmUsage> usages = new ArrayList<>();
        streamAndRecordUsage(streamResponse, events, usages);
        assertEquals(List.of(new LlmUsage(3, 2, 5, "gemini-2.0-flash-001")), usages);
        // The totals belong to the finished call: they arrive after the final chunk, not before.
        assertEquals(List.of("chunk", "chunk", "usage"), events);
    }

    @Test
    public void test_streamChat_reportsRequestedModelWithoutUsageMetadata() throws IOException {
        // As chat() does, a response without modelVersion is attributed to the requested model; the
        // counts Gemini left out stay unknown (null), not zero.
        final String streamResponse =
                "data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"Hi\"}],\"role\":\"model\"},\"finishReason\":\"STOP\"}]}\n\n";
        final List<LlmUsage> usages = new ArrayList<>();
        streamAndRecordUsage(streamResponse, new ArrayList<>(), usages);
        assertEquals(List.of(new LlmUsage(null, null, null, "gemini-2.0-flash")), usages);
    }

    private void streamAndRecordUsage(final String body, final List<String> events, final List<LlmUsage> usages) {
        mockServer.enqueue(new MockResponse().setBody(body).addHeader("Content-Type", "text/event-stream"));
        setupClientForMockServer();
        client.streamChat(new LlmChatRequest().addUserMessage("Hi"), new LlmStreamCallback() {
            @Override
            public void onChunk(final String content, final boolean done) {
                events.add("chunk");
            }

            @Override
            public void onUsage(final LlmUsage usage) {
                events.add("usage");
                usages.add(usage);
            }
        });
    }

    @Test
    public void test_streamChat_sseFormatTwoEvents() throws IOException {
        final String streamResponse = "" + "data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"Hel\"}],\"role\":\"model\"}}]}\n"
                + "\n"
                + "data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"lo\"}],\"role\":\"model\"},\"finishReason\":\"STOP\"}],\"usageMetadata\":{\"promptTokenCount\":3,\"candidatesTokenCount\":2,\"totalTokenCount\":5}}\n"
                + "\n";

        mockServer.enqueue(new MockResponse().setBody(streamResponse).addHeader("Content-Type", "text/event-stream"));
        setupClientForMockServer();

        final LlmChatRequest request = new LlmChatRequest().addUserMessage("Hi");
        final List<String> chunks = new ArrayList<>();
        final AtomicBoolean doneReceived = new AtomicBoolean(false);
        client.streamChat(request, new LlmStreamCallback() {
            @Override
            public void onChunk(final String content, final boolean done) {
                chunks.add(content);
                if (done) {
                    doneReceived.set(true);
                }
            }

            @Override
            public void onError(final Throwable error) {
                fail("Unexpected: " + error.getMessage());
            }
        });

        assertEquals(2, chunks.size());
        assertEquals("Hel", chunks.get(0));
        assertEquals("lo", chunks.get(1));
        assertTrue(doneReceived.get());
    }

    @Test
    public void test_streamChat_sseTerminatorDoneIsIgnored() throws IOException {
        final String streamResponse =
                "" + "data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"x\"}],\"role\":\"model\"},\"finishReason\":\"STOP\"}]}\n"
                        + "\n" + "data: [DONE]\n" + "\n";
        mockServer.enqueue(new MockResponse().setBody(streamResponse).addHeader("Content-Type", "text/event-stream"));
        setupClientForMockServer();

        final LlmChatRequest request = new LlmChatRequest().addUserMessage("Hi");
        final List<String> chunks = new ArrayList<>();
        client.streamChat(request, new LlmStreamCallback() {
            @Override
            public void onChunk(final String content, final boolean done) {
                chunks.add(content);
            }

            @Override
            public void onError(final Throwable error) {
                fail("Unexpected: " + error.getMessage());
            }
        });

        assertEquals(1, chunks.size());
        assertEquals("x", chunks.get(0));
    }

    @Test
    public void test_streamChat_sseCommentLinesIgnored() throws IOException {
        // Some proxies send heartbeats as ":keepalive" SSE comments
        final String streamResponse = "" + ": ping\n"
                + "data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"y\"}],\"role\":\"model\"},\"finishReason\":\"STOP\"}]}\n"
                + "\n";
        mockServer.enqueue(new MockResponse().setBody(streamResponse).addHeader("Content-Type", "text/event-stream"));
        setupClientForMockServer();

        final LlmChatRequest request = new LlmChatRequest().addUserMessage("Hi");
        final List<String> chunks = new ArrayList<>();
        client.streamChat(request, new LlmStreamCallback() {
            @Override
            public void onChunk(final String content, final boolean done) {
                chunks.add(content);
            }

            @Override
            public void onError(final Throwable error) {
                fail("Unexpected: " + error.getMessage());
            }
        });
        assertEquals(1, chunks.size());
        assertEquals("y", chunks.get(0));
    }

    @Test
    public void test_streamChat_acceptsApplicationJsonArray() throws IOException {
        // Backwards-compat: when alt=sse is overridden by config or proxy, server may still serve an array
        final String streamResponse = """
                [
                {"candidates":[{"content":{"parts":[{"text":"A"}],"role":"model"},"finishReason":"STOP"}]}
                ]
                """;
        mockServer.enqueue(new MockResponse().setBody(streamResponse).addHeader("Content-Type", "application/json"));
        setupClientForMockServer();

        final LlmChatRequest request = new LlmChatRequest().addUserMessage("Hi");
        final List<String> chunks = new ArrayList<>();
        client.streamChat(request, new LlmStreamCallback() {
            @Override
            public void onChunk(final String content, final boolean done) {
                chunks.add(content);
            }

            @Override
            public void onError(final Throwable error) {
                fail("Unexpected: " + error.getMessage());
            }
        });
        assertEquals(1, chunks.size());
        assertEquals("A", chunks.get(0));
    }

    @Test
    public void test_streamChat_malformedJson() throws IOException {
        final String streamResponse = """
                [
                {"candidates":[{"content":{"parts":[{"text":"Hello"}]}}]},
                {invalid json},
                {"candidates":[{"content":{"parts":[{"text":" World"}]},"finishReason":"STOP"}]}
                ]
                """;

        mockServer.enqueue(new MockResponse().setBody(streamResponse).addHeader("Content-Type", "application/json"));

        setupClientForMockServer();

        final LlmChatRequest request = new LlmChatRequest().addUserMessage("Hello");
        final List<String> chunks = new ArrayList<>();

        client.streamChat(request, new LlmStreamCallback() {
            @Override
            public void onChunk(final String content, final boolean done) {
                if (!content.isEmpty()) {
                    chunks.add(content);
                }
            }

            @Override
            public void onError(final Throwable error) {
                // Malformed JSON is logged but doesn't stop streaming
            }
        });

        // Should still receive valid chunks
        assertTrue(chunks.size() >= 2);
        assertTrue(chunks.contains("Hello"));
        assertTrue(chunks.contains(" World"));
    }

    @Test
    public void test_streamChat_ignoresArrayBrackets() throws IOException {
        final String streamResponse = """
                [
                {"candidates":[{"content":{"parts":[{"text":"Test"}]},"finishReason":"STOP"}]}
                ]
                """;

        mockServer.enqueue(new MockResponse().setBody(streamResponse).addHeader("Content-Type", "application/json"));

        setupClientForMockServer();

        final LlmChatRequest request = new LlmChatRequest().addUserMessage("Hello");
        final List<String> chunks = new ArrayList<>();

        client.streamChat(request, new LlmStreamCallback() {
            @Override
            public void onChunk(final String content, final boolean done) {
                chunks.add(content);
            }

            @Override
            public void onError(final Throwable error) {
                fail("Unexpected error: " + error.getMessage());
            }
        });

        assertEquals(1, chunks.size());
        assertEquals("Test", chunks.get(0));
    }

    @Test
    public void test_streamChat_handlesCommasInStreamFormat() throws IOException {
        // Gemini streaming format often has commas between JSON objects
        final String streamResponse = """
                [
                {"candidates":[{"content":{"parts":[{"text":"A"}]}}]}
                ,
                {"candidates":[{"content":{"parts":[{"text":"B"}]},"finishReason":"STOP"}]}
                ]
                """;

        mockServer.enqueue(new MockResponse().setBody(streamResponse).addHeader("Content-Type", "application/json"));

        setupClientForMockServer();

        final LlmChatRequest request = new LlmChatRequest().addUserMessage("Hello");
        final StringBuilder content = new StringBuilder();

        client.streamChat(request, new LlmStreamCallback() {
            @Override
            public void onChunk(final String chunk, final boolean done) {
                content.append(chunk);
            }

            @Override
            public void onError(final Throwable error) {
                fail("Unexpected error: " + error.getMessage());
            }
        });

        assertEquals("AB", content.toString());
    }

    @Test
    public void test_streamChat_emptyCandidates() throws IOException {
        final String streamResponse = """
                [
                {"candidates":[]}
                ]
                """;

        mockServer.enqueue(new MockResponse().setBody(streamResponse).addHeader("Content-Type", "application/json"));

        setupClientForMockServer();

        final List<String> chunks = new ArrayList<>();

        // No candidate ever carried a finishReason, and no blockReason explains why.
        final LlmException e = streamChatExpectingFailure(chunks);

        assertEquals(LlmException.ERROR_INVALID_RESPONSE, e.getErrorCode());
        assertEquals(0, chunks.size());
    }

    // ========== destroy() tests ==========

    @Test
    public void test_destroy_closesHttpClient() {
        client.setTestTimeout(30000);
        client.init();
        assertNotNull(client.getHttpClient());
        client.destroy();
        // After destroy, calling getHttpClient() triggers re-init
        // Verify no exception is thrown during destroy
    }

    @Test
    public void test_destroy_beforeInit() {
        // destroy before init should not throw
        client.destroy();
    }

    // ========== Request format verification tests ==========

    @Test
    public void test_chat_verifyRequestFormat() throws Exception {
        final String responseJson = """
                {
                    "candidates": [{
                        "content": {
                            "parts": [{
                                "text": "Response"
                            }]
                        }
                    }]
                }
                """;

        mockServer.enqueue(new MockResponse().setBody(responseJson).addHeader("Content-Type", "application/json"));

        setupClientForMockServer();

        final LlmChatRequest request = new LlmChatRequest().addUserMessage("Hello");
        client.chat(request);

        final RecordedRequest recorded = mockServer.takeRequest();
        assertEquals("POST", recorded.getMethod());
        assertTrue(recorded.getPath().contains("/models/gemini-2.0-flash:generateContent"));
        assertFalse("API key MUST NOT be in path: " + recorded.getPath(), recorded.getPath().contains("key="));
        assertEquals("test-key", recorded.getHeader("x-goog-api-key"));
        assertEquals("application/json; charset=UTF-8", recorded.getHeader("Content-Type"));

        // Verify body contains expected structure
        final String body = recorded.getBody().readUtf8();
        assertTrue(body.contains("\"contents\""));
        assertTrue(body.contains("Hello"));
    }

    @Test
    public void test_streamChat_verifyRequestFormat() throws Exception {
        final String streamResponse = """
                [
                {"candidates":[{"content":{"parts":[{"text":"Test"}]},"finishReason":"STOP"}]}
                ]
                """;

        mockServer.enqueue(new MockResponse().setBody(streamResponse).addHeader("Content-Type", "application/json"));

        setupClientForMockServer();

        final LlmChatRequest request = new LlmChatRequest().addUserMessage("Hello");
        client.streamChat(request, new LlmStreamCallback() {
            @Override
            public void onChunk(final String content, final boolean done) {
            }

            @Override
            public void onError(final Throwable error) {
            }
        });

        final RecordedRequest recorded = mockServer.takeRequest();
        assertEquals("POST", recorded.getMethod());
        assertTrue(recorded.getPath().contains("/models/gemini-2.0-flash:streamGenerateContent"));
        assertFalse("API key MUST NOT be in path: " + recorded.getPath(), recorded.getPath().contains("key="));
        assertEquals("test-key", recorded.getHeader("x-goog-api-key"));
    }

    // ========== checkAvailabilityNow() tests ==========

    @Test
    public void test_checkAvailabilityNow_success() throws Exception {
        mockServer.enqueue(new MockResponse().setBody("{\"models\":[]}").addHeader("Content-Type", "application/json"));

        setupClientForMockServer();

        assertTrue(client.checkAvailabilityNow());

        final RecordedRequest recorded = mockServer.takeRequest();
        assertEquals("GET", recorded.getMethod());
        assertTrue(recorded.getPath().contains("/models"));
        assertFalse("API key MUST NOT be in path: " + recorded.getPath(), recorded.getPath().contains("key="));
        assertEquals("test-key", recorded.getHeader("x-goog-api-key"));
    }

    @Test
    public void test_checkAvailabilityNow_serverError() throws IOException {
        mockServer.enqueue(new MockResponse().setResponseCode(500).setBody("Internal Server Error"));

        setupClientForMockServer();

        assertFalse(client.checkAvailabilityNow());
    }

    @Test
    public void test_isAvailable_serverError() throws IOException {
        mockServer.enqueue(new MockResponse().setResponseCode(401).setBody("Unauthorized"));

        setupClientForMockServer();

        assertFalse(client.isAvailable());
    }

    @Test
    public void test_streamChat_serviceUnavailable() throws IOException {
        mockServer.enqueue(new MockResponse().setResponseCode(503).setBody("Service Unavailable"));

        setupClientForMockServer();
        client.setTestRetryBaseDelayMs(0);
        client.setTestRetryMaxAttempts(1);

        final LlmChatRequest request = new LlmChatRequest().addUserMessage("Hello");
        final AtomicBoolean errorReceived = new AtomicBoolean(false);

        try {
            client.streamChat(request, new LlmStreamCallback() {
                @Override
                public void onChunk(final String content, final boolean done) {
                    fail("Should not receive chunks on error");
                }

                @Override
                public void onError(final Throwable error) {
                    errorReceived.set(true);
                }
            });
            fail("Expected LlmException to be thrown");
        } catch (final LlmException error) {
            assertTrue(causeChainContains(error, "503"));
            assertTrue(errorReceived.get());
        }
    }

    @Test
    public void test_chat_serviceUnavailable() throws IOException {
        mockServer.enqueue(new MockResponse().setResponseCode(503).setBody("Service Unavailable"));

        setupClientForMockServer();
        client.setTestRetryBaseDelayMs(0);
        client.setTestRetryMaxAttempts(1);

        final LlmChatRequest request = new LlmChatRequest().addUserMessage("Hello");

        try {
            client.chat(request);
            fail("Expected LlmException to be thrown");
        } catch (final LlmException error) {
            assertTrue(causeChainContains(error, "503"));
        }
    }

    // ========== Multi-line JSON and thinking token tests ==========

    @Test
    public void test_streamChat_multiLineJson() throws IOException {
        // Gemini 3 sends multi-line JSON objects in streaming responses
        final String streamResponse = "[{\n" //
                + "  \"candidates\": [{\n" //
                + "    \"content\": {\n" //
                + "      \"parts\": [{\n" //
                + "        \"text\": \"Hello\"\n" //
                + "      }],\n" //
                + "      \"role\": \"model\"\n" //
                + "    }\n" //
                + "  }]\n" //
                + "}\n" //
                + ",{\n" //
                + "  \"candidates\": [{\n" //
                + "    \"content\": {\n" //
                + "      \"parts\": [{\n" //
                + "        \"text\": \" World\"\n" //
                + "      }],\n" //
                + "      \"role\": \"model\"\n" //
                + "    },\n" //
                + "    \"finishReason\": \"STOP\"\n" //
                + "  }]\n" //
                + "}]";

        mockServer.enqueue(new MockResponse().setBody(streamResponse).addHeader("Content-Type", "application/json"));

        setupClientForMockServer();

        final LlmChatRequest request = new LlmChatRequest().addUserMessage("Hello");
        final List<String> chunks = new ArrayList<>();
        final AtomicBoolean doneReceived = new AtomicBoolean(false);

        client.streamChat(request, new LlmStreamCallback() {
            @Override
            public void onChunk(final String content, final boolean done) {
                chunks.add(content);
                if (done) {
                    doneReceived.set(true);
                }
            }

            @Override
            public void onError(final Throwable error) {
                fail("Unexpected error: " + error.getMessage());
            }
        });

        assertEquals(2, chunks.size());
        assertEquals("Hello", chunks.get(0));
        assertEquals(" World", chunks.get(1));
        assertTrue(doneReceived.get());
    }

    @Test
    public void test_streamChat_skipsThinkingParts() throws IOException {
        // Gemini 3 models may include thinking parts with "thought": true
        final String streamResponse = """
                [
                {"candidates":[{"content":{"parts":[{"thought":true,"text":"Let me think about this..."}],"role":"model"}}]},
                {"candidates":[{"content":{"parts":[{"text":"Actual response"}],"role":"model"},"finishReason":"STOP"}]}
                ]
                """;

        mockServer.enqueue(new MockResponse().setBody(streamResponse).addHeader("Content-Type", "application/json"));

        setupClientForMockServer();

        final LlmChatRequest request = new LlmChatRequest().addUserMessage("Hello");
        final List<String> chunks = new ArrayList<>();
        final AtomicBoolean doneReceived = new AtomicBoolean(false);

        client.streamChat(request, new LlmStreamCallback() {
            @Override
            public void onChunk(final String content, final boolean done) {
                chunks.add(content);
                if (done) {
                    doneReceived.set(true);
                }
            }

            @Override
            public void onError(final Throwable error) {
                fail("Unexpected error: " + error.getMessage());
            }
        });

        // Thinking part should be skipped, only actual response should be received
        assertEquals(1, chunks.size());
        assertEquals("Actual response", chunks.get(0));
        assertTrue(doneReceived.get());
    }

    @Test
    public void test_streamChat_multiLineJsonWithThinking() throws IOException {
        // Gemini 3 multi-line format with thinking parts
        final String streamResponse = "[{\n" //
                + "  \"candidates\": [{\n" //
                + "    \"content\": {\n" //
                + "      \"parts\": [{\n" //
                + "        \"thought\": true,\n" //
                + "        \"text\": \"Thinking about the question...\"\n" //
                + "      }],\n" //
                + "      \"role\": \"model\"\n" //
                + "    }\n" //
                + "  }]\n" //
                + "},\n" //
                + "{\n" //
                + "  \"candidates\": [{\n" //
                + "    \"content\": {\n" //
                + "      \"parts\": [{\n" //
                + "        \"text\": \"The answer is 42.\"\n" //
                + "      }],\n" //
                + "      \"role\": \"model\"\n" //
                + "    },\n" //
                + "    \"finishReason\": \"STOP\"\n" //
                + "  }]\n" //
                + "}]";

        mockServer.enqueue(new MockResponse().setBody(streamResponse).addHeader("Content-Type", "application/json"));

        setupClientForMockServer();

        final LlmChatRequest request = new LlmChatRequest().addUserMessage("What is the answer?");
        final List<String> chunks = new ArrayList<>();
        final AtomicBoolean doneReceived = new AtomicBoolean(false);

        client.streamChat(request, new LlmStreamCallback() {
            @Override
            public void onChunk(final String content, final boolean done) {
                chunks.add(content);
                if (done) {
                    doneReceived.set(true);
                }
            }

            @Override
            public void onError(final Throwable error) {
                fail("Unexpected error: " + error.getMessage());
            }
        });

        assertEquals(1, chunks.size());
        assertEquals("The answer is 42.", chunks.get(0));
        assertTrue(doneReceived.get());
    }

    @Test
    public void test_chat_skipsThinkingParts() throws IOException {
        // Non-streaming chat with thinking parts
        final String responseJson = """
                {
                    "candidates": [{
                        "content": {
                            "parts": [
                                {"thought": true, "text": "Let me reason about this..."},
                                {"text": "The actual answer."}
                            ],
                            "role": "model"
                        },
                        "finishReason": "STOP"
                    }],
                    "usageMetadata": {
                        "promptTokenCount": 10,
                        "candidatesTokenCount": 50,
                        "totalTokenCount": 60
                    }
                }
                """;

        mockServer.enqueue(new MockResponse().setBody(responseJson).addHeader("Content-Type", "application/json"));

        setupClientForMockServer();

        final LlmChatRequest request = new LlmChatRequest().addUserMessage("Hello");
        final LlmChatResponse response = client.chat(request);

        // Should skip thinking part and only return actual text
        assertEquals("The actual answer.", response.getContent());
        assertEquals("STOP", response.getFinishReason());
    }

    @Test
    public void test_chat_onlyThinkingParts() throws IOException {
        // Edge case: response contains only thinking parts
        final String responseJson = """
                {
                    "candidates": [{
                        "content": {
                            "parts": [
                                {"thought": true, "text": "Thinking..."}
                            ],
                            "role": "model"
                        },
                        "finishReason": "STOP"
                    }]
                }
                """;

        mockServer.enqueue(new MockResponse().setBody(responseJson).addHeader("Content-Type", "application/json"));

        setupClientForMockServer();

        final LlmChatRequest request = new LlmChatRequest().addUserMessage("Hello");
        final LlmChatResponse response = client.chat(request);

        // No non-thinking text content
        assertNull(response.getContent());
    }

    @Test
    public void test_chat_logsFinishReasonInInfo() throws IOException {
        final String responseJson = """
                {
                    "candidates": [{
                        "content": {"parts": [{"text": "Tru"}], "role": "model"},
                        "finishReason": "MAX_TOKENS"
                    }],
                    "usageMetadata": {"promptTokenCount": 5, "candidatesTokenCount": 1, "totalTokenCount": 6}
                }
                """;
        mockServer.enqueue(new MockResponse().setBody(responseJson).addHeader("Content-Type", "application/json"));
        setupClientForMockServer();

        final LlmChatRequest request = new LlmChatRequest().addUserMessage("Hi");
        final LlmChatResponse response = client.chat(request);

        assertEquals("Tru", response.getContent());
        assertEquals("MAX_TOKENS", response.getFinishReason());
        // The fact that the WARN actually fired is verified manually via log capture in CI; here we
        // just guard the response shape and that isAbnormalFinishReason classifies it.
        assertTrue(GeminiLlmClient.isAbnormalFinishReason(response.getFinishReason()));
    }

    // ========== buildApiUrl streaming alt=sse tests ==========

    @Test
    public void test_buildApiUrl_streamingUsesAltSse() {
        setupClientForMockServer();
        final String url = client.testBuildApiUrl("gemini-2.5-flash", true);
        assertTrue("expected ?alt=sse but was: " + url, url.contains("alt=sse"));
        assertFalse("API key MUST NOT be in URL: " + url, url.contains("key="));
        assertTrue("expected streamGenerateContent action", url.contains(":streamGenerateContent"));
    }

    @Test
    public void test_buildApiUrl_nonStreamingHasNoAltSse() {
        setupClientForMockServer();
        final String url = client.testBuildApiUrl("gemini-2.5-flash", false);
        assertFalse("non-stream URL should NOT carry alt=sse: " + url, url.contains("alt=sse"));
        assertFalse("API key MUST NOT be in URL: " + url, url.contains("key="));
        assertTrue(url.contains(":generateContent"));
    }

    @Test
    public void test_chat_sendsApiKeyAsHeader() throws Exception {
        final String responseJson = """
                {"candidates":[{"content":{"parts":[{"text":"ok"}]},"finishReason":"STOP"}]}
                """;
        mockServer.enqueue(new MockResponse().setBody(responseJson).addHeader("Content-Type", "application/json"));
        setupClientForMockServer();

        final LlmChatRequest request = new LlmChatRequest().addUserMessage("hi");
        client.chat(request);

        final RecordedRequest recorded = mockServer.takeRequest();
        assertEquals("test-key", recorded.getHeader("x-goog-api-key"));
        // The path/query should NOT contain key=
        assertFalse("API key MUST NOT appear in path: " + recorded.getPath(), recorded.getPath().contains("key="));
    }

    @Test
    public void test_maskApiKeyInUrl_withAltSse() {
        setupClientForMockServer();
        final String masked = client.testMaskApiKeyInUrl(
                "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:streamGenerateContent?key=SECRET&alt=sse");
        assertEquals("https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:streamGenerateContent?key=***&alt=sse",
                masked);
    }

    /**
     * {@code rag.llm.gemini.api.url} may point at a gateway that carries its credential as
     * RFC 3986 userinfo rather than as Gemini's documented {@code ?key=...} parameter; that form
     * is logged at WARN on every API error, so it must be masked too.
     */
    @Test
    public void test_maskApiKeyInUrl_userInfo() {
        setupClientForMockServer();
        assertEquals("https://***:***@gw.example.com/v1beta", client.testMaskApiKeyInUrl("https://u:secret@gw.example.com/v1beta"));
        assertEquals("http://***:***@gw.example.com:8080/v1beta", client.testMaskApiKeyInUrl("http://u:secret@gw.example.com:8080/v1beta"));
        // Both credential styles at once.
        assertEquals("https://***:***@gw.example.com/v1beta?key=***",
                client.testMaskApiKeyInUrl("https://u:secret@gw.example.com/v1beta?key=AIzaSecret"));
        // An '@' later in the path must not be mistaken for a userinfo delimiter.
        assertEquals("https://gw.example.com/v1beta/a:b@c", client.testMaskApiKeyInUrl("https://gw.example.com/v1beta/a:b@c"));
    }

    /** Every credential-bearing parameter spelling a gateway may use must be masked, case-insensitively. */
    @Test
    public void test_maskApiKeyInUrl_parameterSpellings() {
        setupClientForMockServer();
        assertEquals("https://host/v1beta?key=***", client.testMaskApiKeyInUrl("https://host/v1beta?key=AIzaSecret"));
        assertEquals("https://host/v1beta?api_key=***&api-key=***&apikey=***",
                client.testMaskApiKeyInUrl("https://host/v1beta?api_key=s1&api-key=s2&apikey=s3"));
        assertEquals("https://host/v1beta?token=***&access_token=***&access-token=***",
                client.testMaskApiKeyInUrl("https://host/v1beta?token=s1&access_token=s2&access-token=s3"));
        // Uppercase and mixed-case parameter names must be masked as well.
        assertEquals("https://host/v1beta?KEY=***", client.testMaskApiKeyInUrl("https://host/v1beta?KEY=AIzaSecret"));
        assertEquals("https://host/v1beta?API_KEY=***&Token=***", client.testMaskApiKeyInUrl("https://host/v1beta?API_KEY=s1&Token=s2"));
        assertNull(client.testMaskApiKeyInUrl(null));
    }

    /**
     * A credential-free URL must survive verbatim. The {@code host:port} colon is the trap here:
     * a userinfo pattern that is not anchored to the authority would mask {@code gw.example.com:8443}.
     */
    @Test
    public void test_maskApiKeyInUrl_cleanUrlWithPortUnchanged() {
        setupClientForMockServer();
        assertEquals("https://gw.example.com:8443/v1beta", client.testMaskApiKeyInUrl("https://gw.example.com:8443/v1beta"));
        assertEquals("http://localhost:8080/v1beta/models", client.testMaskApiKeyInUrl("http://localhost:8080/v1beta/models"));
        assertEquals("https://host/v1beta?alt=json", client.testMaskApiKeyInUrl("https://host/v1beta?alt=json"));
        assertEquals("https://host/v1beta", client.testMaskApiKeyInUrl("https://host/v1beta"));
    }

    /**
     * The availability check logs the configured {@code apiUrl} verbatim; when that URL carries
     * Gemini's documented {@code ?key=...} credential the debug log must not leak it.
     */
    @Test
    public void test_checkAvailabilityNow_successLogMasksCredential() {
        mockServer.enqueue(new MockResponse().setBody("{\"models\":[]}").addHeader("Content-Type", "application/json"));
        setupClientForMockServer();
        client.setTestApiUrl(client.getApiUrl() + "?key=" + AVAILABILITY_SECRET);

        final List<String> logs = captureDebugLogs(() -> assertTrue(client.isAvailable()));

        final String line = findLog(logs, "Gemini availability check.");
        assertNotNull(line, "availability-check debug log not captured: " + logs);
        assertTrue("credential not masked: " + line, line.contains("key=***"));
        assertNoSecret(logs);
    }

    /**
     * Same requirement on the failure branch, which logs the URL when the availability probe
     * throws — the branch a misconfigured gateway actually hits.
     *
     * <p>The credential is carried as Gemini's documented {@code ?key=...} parameter, which is the
     * only credential-in-URL form that still reaches this log: a userinfo-bearing URL is now
     * refused before the probe runs (see
     * {@link #test_checkAvailabilityNow_userInfoApiUrl_reportsUnavailableWithRemedy()}), so no log
     * statement on this branch ever renders one.
     */
    @Test
    public void test_checkAvailabilityNow_failureLogMasksCredential() {
        setupClientForMockServer();
        // Port 1 refuses immediately, so the probe throws and takes the error-logging branch.
        client.setTestApiUrl("http://127.0.0.1:1/v1beta?key=" + AVAILABILITY_SECRET);

        final List<String> logs = captureDebugLogs(() -> assertFalse(client.isAvailable()));

        final String line = findLog(logs, "Gemini is not available. url=");
        assertNotNull(line, "availability-failure debug log not captured: " + logs);
        assertTrue("query credential not masked: " + line, line.contains("key=***"));
        assertNoSecret(logs);
    }

    /**
     * The failure branch also logs the exception message, and the exception raised while building
     * the request quotes the offending URI verbatim - so the message needs the same masking as the
     * URL placeholder next to it.
     */
    @Test
    public void test_checkAvailabilityNow_failureLogMasksCredentialInExceptionMessage() {
        setupClientForMockServer();
        // '|' is illegal in a URI query, so HttpGet rejects the URI with the full URI in its message.
        client.setTestApiUrl("http://127.0.0.1:1/v1beta?key=" + AVAILABILITY_SECRET + "|x");

        final List<String> logs = captureDebugLogs(() -> assertFalse(client.isAvailable()));

        final String line = findLog(logs, "Gemini is not available. url=");
        assertNotNull(line, "availability-failure debug log not captured: " + logs);
        assertNoSecret(logs);
    }

    /**
     * A malformed {@code api.url} is rejected while the request object is being built, and the
     * {@link IllegalArgumentException} raised there quotes the offending URI in full. That is the
     * dominant leak channel for the only credential-in-URL form a working configuration can carry -
     * Gemini's documented {@code ?key=...} parameter - and it escapes on three routes at once: the
     * {@code error={}} argument, the throwable attached to the same log statement, and the cause of
     * the exception handed to the caller. Masking the argument alone closes one of the three.
     */
    @Test
    public void test_chat_malformedApiUrlDoesNotLeakCredential() {
        setupClientForMockServer();
        // '|' is illegal in a URI query, so building the request rejects the URI and quotes it.
        client.setTestApiUrl("http://127.0.0.1:1/v1beta?key=" + AVAILABILITY_SECRET + "|x");
        final AtomicReference<Throwable> thrown = new AtomicReference<>();

        final List<String> logs = captureDebugLogs(() -> {
            try {
                client.chat(new LlmChatRequest().addUserMessage("hello"));
                fail("expected the malformed api.url to fail the call");
            } catch (final RuntimeException e) {
                thrown.set(e);
            }
        });

        assertNotNull(findLog(logs, "Failed to call Gemini API."), "failure log not captured: " + logs);
        assertNoSecret(logs);
        assertNoSecretInChain(thrown.get());
    }

    /**
     * The streaming path builds its request the same way, but its catch clauses cover only
     * {@code IOException} and {@code ParseException}, so the URI-rejection exception escapes
     * {@code streamChat} uncaught and reaches the caller directly. No amount of masking at the log
     * statements covers that route - only masking where the URI is built does.
     */
    @Test
    public void test_streamChat_malformedApiUrlDoesNotLeakCredential() {
        setupClientForMockServer();
        client.setTestApiUrl("http://127.0.0.1:1/v1beta?key=" + AVAILABILITY_SECRET + "|x");
        final AtomicReference<Throwable> thrown = new AtomicReference<>();
        final AtomicReference<Throwable> callbackError = new AtomicReference<>();

        final List<String> logs = captureDebugLogs(() -> {
            try {
                client.streamChat(new LlmChatRequest().addUserMessage("hello"), new LlmStreamCallback() {
                    @Override
                    public void onChunk(final String content, final boolean done) {
                        // no-op
                    }

                    @Override
                    public void onError(final Throwable error) {
                        callbackError.set(error);
                    }
                });
                fail("expected the malformed api.url to fail the stream");
            } catch (final RuntimeException e) {
                thrown.set(e);
            }
        });

        assertNoSecret(logs);
        assertNoSecretInChain(thrown.get());
        if (callbackError.get() != null) {
            assertNoSecretInChain(callbackError.get());
        }
    }

    /**
     * A URL is unparseable precisely because it contains a character the masking patterns exclude,
     * so on this path those patterns are least likely to match: the userinfo pattern excludes
     * whitespace, so a password containing a space - entirely plausible - is not masked at all.
     * The replacement exception must therefore carry nothing derived from the URL, only the parser
     * constants and the name of the setting to look at.
     *
     * <p>Scope is the exception itself - message, throwable, cause chain - which is what travels to
     * callers and upstream loggers. The {@code url={}} placeholders alongside it mask on a
     * best-effort basis and are unaffected by this test.
     */
    @Test
    public void test_chat_malformedApiUrlWithSpacedCredentialDoesNotLeakThroughException() {
        setupClientForMockServer();
        // The space makes the URI unparseable and defeats the userinfo mask, which excludes whitespace.
        client.setTestApiUrl("https://user:" + SPACED_SECRET + "@127.0.0.1:1/v1beta");
        Throwable thrown = null;

        try {
            client.chat(new LlmChatRequest().addUserMessage("hello"));
            fail("expected the malformed api.url to fail the call");
        } catch (final RuntimeException e) {
            thrown = e;
        }

        assertNoSecretInChain(thrown, SPACED_SECRET);
        assertNotNull(findInChain(thrown, "rag.llm.gemini.api.url"), "the setting to look at is not named anywhere in the chain");
    }

    /** Distinctive credential value used by the availability-check log tests. */
    private static final String AVAILABILITY_SECRET = "AIzaSyLeakCanary";

    /**
     * Credential whose own value contains a space, so the userinfo mask - which excludes
     * whitespace - cannot match it.
     */
    private static final String SPACED_SECRET = "AIza Sy Leak Canary";

    /** Fails if any captured log line contains the credential value. */
    private void assertNoSecret(final List<String> logs) {
        assertNoSecret(logs, AVAILABILITY_SECRET);
    }

    /** Same, for a test that uses its own credential value. */
    private void assertNoSecret(final List<String> logs, final String secret) {
        for (final String m : logs) {
            assertFalse("credential leaked into log: " + m, m.contains(secret));
        }
    }

    /** Returns the number of captured log lines containing {@code needle}. */
    private static int countLogs(final List<String> logs, final String needle) {
        int count = 0;
        for (final String m : logs) {
            if (m.contains(needle)) {
                count++;
            }
        }
        return count;
    }

    /**
     * Renders a log event the way a layout would: the formatted message followed by the whole
     * throwable chain, which a stack trace prints in full.
     */
    private static String renderLogEvent(final LogEvent event) {
        final StringBuilder buf = new StringBuilder(event.getMessage().getFormattedMessage());
        Throwable thrown = event.getThrown();
        for (int depth = 0; thrown != null && depth < 16; thrown = thrown.getCause(), depth++) {
            buf.append(" | thrown: ").append(thrown.getClass().getName()).append(": ").append(thrown.getMessage());
        }
        return buf.toString();
    }

    /**
     * Fails if the credential value survives anywhere in a thrown exception's cause chain. This is
     * the channel that outlives the client: the exception is handed to callers and to every
     * upstream logger, which render the chain in full.
     */
    private void assertNoSecretInChain(final Throwable thrown) {
        assertNoSecretInChain(thrown, AVAILABILITY_SECRET);
    }

    /** Same, for a test that uses its own credential value. */
    private void assertNoSecretInChain(final Throwable thrown, final String secret) {
        assertTrue("no exception was thrown", thrown != null);
        Throwable cause = thrown;
        for (int depth = 0; cause != null && depth < 16; cause = cause.getCause(), depth++) {
            final String message = cause.getMessage();
            assertFalse("credential leaked through exception " + cause.getClass().getName() + ": " + message,
                    message != null && message.contains(secret));
        }
    }

    /** Returns the first message in the chain containing {@code needle}, or null if none. */
    private static String findInChain(final Throwable thrown, final String needle) {
        Throwable cause = thrown;
        for (int depth = 0; cause != null && depth < 16; cause = cause.getCause(), depth++) {
            if (cause.getMessage() != null && cause.getMessage().contains(needle)) {
                return cause.getMessage();
            }
        }
        return null;
    }

    /** Returns the first captured log line containing {@code needle}, or null if none. */
    private static String findLog(final List<String> logs, final String needle) {
        for (final String m : logs) {
            if (m.contains(needle)) {
                return m;
            }
        }
        return null;
    }

    /**
     * Runs {@code action} with the GeminiLlmClient logger forced to DEBUG and a capturing appender
     * attached, restoring both afterwards so the logger configuration is left untouched for
     * subsequent tests.
     */
    private List<String> captureDebugLogs(final Runnable action) {
        final org.apache.logging.log4j.core.Logger coreLogger =
                (org.apache.logging.log4j.core.Logger) LogManager.getLogger(GeminiLlmClient.class);
        final Level previousLevel = coreLogger.getLevel();
        final CapturingAppender appender = new CapturingAppender();
        appender.start();
        coreLogger.addAppender(appender);
        Configurator.setLevel(GeminiLlmClient.class.getName(), Level.DEBUG);
        try {
            action.run();
        } finally {
            Configurator.setLevel(GeminiLlmClient.class.getName(), previousLevel);
            coreLogger.removeAppender(appender);
            appender.stop();
        }
        return appender.snapshot();
    }

    // ========== userinfo-bearing api.url rejection ==========

    /**
     * Credential embedded as RFC 3986 userinfo. Its value contains spaces on purpose: that is the
     * input class the masking regex cannot handle, and it is exactly what a refusal has to keep out
     * of every channel without relying on masking.
     */
    private static final String USERINFO_SECRET = "AIza Sy Leak Canary";

    /**
     * A configured endpoint whose authority carries userinfo. The host is deliberately
     * non-resolvable: a correct refusal never resolves it, so a test that accidentally lets the
     * request through fails on the request count rather than on a slow DNS lookup.
     */
    private static String userInfoApiUrl() {
        return "https://gemini:" + USERINFO_SECRET + "@gw.example.com:8443/v1beta";
    }

    /**
     * HttpClient rejects a request URI whose authority carries userinfo (RFC 9110 4.2.4), so such
     * an {@code api.url} can never issue a request. The client must therefore report itself
     * unavailable and say what to do instead, rather than fail opaquely on every probe.
     */
    @Test
    public void test_checkAvailabilityNow_userInfoApiUrl_reportsUnavailableWithRemedy() {
        setupClientForMockServer();
        client.setTestApiUrl(userInfoApiUrl());

        final List<String> logs = captureDebugLogs(() -> assertFalse(client.isAvailable()));

        // assertNotNull here takes (actual, message) - the (message, actual) order silently binds
        // the message as the value under test and can never fail.
        assertNotNull(findLog(logs, "http.proxy.username"), "the supported alternative is not named in any log line: " + logs);
        assertNotNull(findLog(logs, "http.proxy.password"), "the supported alternative is not named in any log line: " + logs);
        assertNotNull(findLog(logs, "rag.llm.gemini.api.url"), "the offending setting is not named in any log line: " + logs);
        assertNoSecret(logs, USERINFO_SECRET);
        assertEquals("a userinfo-bearing api.url must not issue a request", 0, mockServer.getRequestCount());
    }

    /**
     * The refusal must be a false return, never a throw. {@code init()} runs as a LastaDi
     * {@code postConstruct} and reaches this method synchronously through
     * {@code startAvailabilityCheck()} -&gt; {@code updateAvailability()}, neither of which catches
     * anything; an exception escaping here would abort container assembly and stop the server from
     * starting over one mistyped property.
     */
    @Test
    public void test_checkAvailabilityNow_userInfoApiUrl_failsClosedInsteadOfThrowing() {
        setupClientForMockServer();
        client.setTestApiUrl(userInfoApiUrl());

        assertFalse(client.checkAvailabilityNow());
    }

    /**
     * No state may silence the report: every check that finds the URL broken logs it again, so a
     * problem that persists - or comes back after the URL was fixed - is never hidden.
     */
    @Test
    public void test_checkAvailabilityNow_userInfoApiUrl_errorLoggedOnEveryCheck() {
        setupClientForMockServer();
        client.setTestApiUrl(userInfoApiUrl());

        final List<String> logs = captureDebugLogs(() -> {
            assertFalse(client.isAvailable());
            assertFalse(client.isAvailable());
            assertFalse(client.isAvailable());
        });

        assertEquals("the configuration error must be reported on every check: " + logs, 3, countLogs(logs, "http.proxy.username"));
    }

    @Test
    public void test_checkAvailabilityNow_userInfoApiUrl_reportedAgainWhenItRecurs() {
        setupClientForMockServer();

        final List<String> logs = captureDebugLogs(() -> {
            assertTrue(client.reportUserInfoApiUrl(userInfoApiUrl()));
            assertFalse(client.reportUserInfoApiUrl("https://generativelanguage.googleapis.com/v1beta"));
            assertTrue(client.reportUserInfoApiUrl(userInfoApiUrl()));
        });

        assertEquals("a recurrence after recovery must be reported again: " + logs, 2, countLogs(logs, "http.proxy.username"));
    }

    /**
     * A {@code host:port} authority also contains a colon but no {@code @}, so it is not userinfo.
     * The mock server URL is exactly that shape, and it must keep probing normally.
     */
    @Test
    public void test_checkAvailabilityNow_hostWithPortIsNotUserInfo() {
        mockServer.enqueue(new MockResponse().setBody("{\"models\":[]}").addHeader("Content-Type", "application/json"));
        setupClientForMockServer();

        final List<String> logs = captureDebugLogs(() -> assertTrue(client.isAvailable()));

        assertNull(findLog(logs, "http.proxy.username"), "a host:port authority must not be mistaken for userinfo: " + logs);
        assertEquals(1, mockServer.getRequestCount());
    }

    /**
     * The refusal also has to reach the chat path, which builds its request URI from the same
     * setting: without it the call fails deep inside HttpClient and the failure log renders the raw
     * URL through a mask that whitespace in the credential defeats.
     */
    @Test
    public void test_chat_userInfoApiUrl_refusedBeforeAnyRequest() {
        setupClientForMockServer();
        client.setTestApiUrl(userInfoApiUrl());
        final AtomicReference<Throwable> thrown = new AtomicReference<>();

        final List<String> logs = captureDebugLogs(() -> {
            try {
                client.chat(new LlmChatRequest().addUserMessage("hello"));
                fail("expected the userinfo-bearing api.url to be refused");
            } catch (final RuntimeException e) {
                thrown.set(e);
            }
        });

        assertNoSecret(logs, USERINFO_SECRET);
        assertNoSecretInChain(thrown.get(), USERINFO_SECRET);
        assertNotNull(findInChain(thrown.get(), "http.proxy.username"), "the supported alternative is not named in the chain");
        assertNotNull(findInChain(thrown.get(), "rag.llm.gemini.api.url"), "the offending setting is not named in the chain");
        assertEquals("a userinfo-bearing api.url must not issue a request", 0, mockServer.getRequestCount());
    }

    /**
     * The detection itself, as a pure function. It is structural - the authority is delimited by
     * {@code ://} and by the first {@code /}, {@code ?}, or {@code #} - rather than pattern-based,
     * so a credential containing whitespace (the input class that defeats the masking pattern) is
     * still detected, while a {@code host:port} authority and a later {@code @} are not false
     * positives.
     */
    @Test
    public void test_hasUserInfo_structuralDetection() {
        // Credential-bearing authorities.
        assertTrue(CredentialUrlUtil.hasUserInfo("https://u:secret@gw.example.com/v1beta"));
        assertTrue(CredentialUrlUtil.hasUserInfo("http://u:secret@gw.example.com:8080/v1beta"));
        // No password, and no path at all.
        assertTrue(CredentialUrlUtil.hasUserInfo("https://token@gw.example.com"));
        // Whitespace inside the credential: masked incorrectly by the pattern, detected here.
        assertTrue(CredentialUrlUtil.hasUserInfo("https://u:AIza Sy Leak@gw.example.com:8443/v1beta"));
        // Authority terminated by '?' and by '#' rather than by '/'.
        assertTrue(CredentialUrlUtil.hasUserInfo("https://u:secret@gw.example.com?alt=json"));
        assertTrue(CredentialUrlUtil.hasUserInfo("https://u:secret@gw.example.com#frag"));

        // A host:port authority carries a colon but no '@'.
        assertFalse(CredentialUrlUtil.hasUserInfo("https://gw.example.com:8443/v1beta"));
        assertFalse(CredentialUrlUtil.hasUserInfo("https://generativelanguage.googleapis.com/v1beta"));
        // An '@' outside the authority - in the path, or in a query value - is not userinfo.
        assertFalse(CredentialUrlUtil.hasUserInfo("https://gw.example.com/v1beta/a:b@c"));
        assertFalse(CredentialUrlUtil.hasUserInfo("https://gw.example.com:8443/v1beta?user=a@b"));
        assertFalse(CredentialUrlUtil.hasUserInfo("https://gw.example.com/v1beta#a@b"));
        // Nothing to inspect.
        assertFalse(CredentialUrlUtil.hasUserInfo(null));
        assertFalse(CredentialUrlUtil.hasUserInfo(""));
        assertFalse(CredentialUrlUtil.hasUserInfo("gw.example.com/v1beta"));
    }

    /** Same for the streaming path, which must also notify the callback before propagating. */
    @Test
    public void test_streamChat_userInfoApiUrl_refusedBeforeAnyRequest() {
        setupClientForMockServer();
        client.setTestApiUrl(userInfoApiUrl());
        final AtomicReference<Throwable> reported = new AtomicReference<>();
        Throwable thrown = null;

        try {
            client.streamChat(new LlmChatRequest().addUserMessage("hello"), new LlmStreamCallback() {
                @Override
                public void onChunk(final String content, final boolean done) {
                    fail("no chunk may be delivered for a refused api.url");
                }

                @Override
                public void onError(final Throwable error) {
                    reported.set(error);
                }
            });
            fail("expected the userinfo-bearing api.url to be refused");
        } catch (final RuntimeException e) {
            thrown = e;
        }

        assertNotNull(reported.get(), "the stream callback was not notified of the refusal");
        assertNoSecretInChain(thrown, USERINFO_SECRET);
        assertNoSecretInChain(reported.get(), USERINFO_SECRET);
        assertNotNull(findInChain(thrown, "http.proxy.username"), "the supported alternative is not named in the chain");
        assertEquals("a userinfo-bearing api.url must not issue a request", 0, mockServer.getRequestCount());
    }

    // ========== Model-aware thinking config tests ==========

    @Test
    public void test_buildRequestBody_gemini3FlashUsesMinimalForZeroBudget() throws Exception {
        setupClientForMockServer();
        final LlmChatRequest request = new LlmChatRequest().addUserMessage("hi").setMaxTokens(1024).setThinkingBudget(0);
        // Gemini 3 Flash supports MINIMAL — thinkingBudget=0 should map to it for lowest cost/latency.
        final String json = client.testBuildRequestBodyForModel(request, "gemini-3-flash");
        final JsonNode body = new tools.jackson.databind.ObjectMapper().readTree(json);
        final JsonNode thinking = body.path("generationConfig").path("thinkingConfig");
        assertFalse("thinkingBudget MUST NOT be sent to Gemini 3", thinking.has("thinkingBudget"));
        assertEquals("MINIMAL", thinking.path("thinkingLevel").asText());
    }

    @Test
    public void test_buildRequestBody_gemini3FlashLiteUsesMinimalForZeroBudget() throws Exception {
        setupClientForMockServer();
        final LlmChatRequest request = new LlmChatRequest().addUserMessage("hi").setMaxTokens(1024).setThinkingBudget(0);
        // The default model gemini-3.5-flash-lite also supports MINIMAL.
        final String json = client.testBuildRequestBodyForModel(request, "gemini-3.5-flash-lite");
        final JsonNode body = new tools.jackson.databind.ObjectMapper().readTree(json);
        assertEquals("MINIMAL", body.path("generationConfig").path("thinkingConfig").path("thinkingLevel").asText());
    }

    @Test
    public void test_buildRequestBody_gemini3ProUsesLowForZeroBudget() throws Exception {
        setupClientForMockServer();
        final LlmChatRequest request = new LlmChatRequest().addUserMessage("hi").setMaxTokens(1024).setThinkingBudget(0);
        // Gemini 3 Pro / 3.1 Pro do NOT support MINIMAL — thinkingBudget=0 falls back to LOW.
        final String json = client.testBuildRequestBodyForModel(request, "gemini-3.1-pro");
        final JsonNode body = new tools.jackson.databind.ObjectMapper().readTree(json);
        final JsonNode thinking = body.path("generationConfig").path("thinkingConfig");
        assertFalse("thinkingBudget MUST NOT be sent to Gemini 3", thinking.has("thinkingBudget"));
        assertEquals("LOW", thinking.path("thinkingLevel").asText());
    }

    @Test
    public void test_buildRequestBody_gemini3MediumLevel() throws Exception {
        setupClientForMockServer();
        final LlmChatRequest request = new LlmChatRequest().addUserMessage("hi").setMaxTokens(2048).setThinkingBudget(2048);
        final String json = client.testBuildRequestBodyForModel(request, "gemini-3-pro");
        final JsonNode body = new tools.jackson.databind.ObjectMapper().readTree(json);
        assertEquals("MEDIUM", body.path("generationConfig").path("thinkingConfig").path("thinkingLevel").asText());
    }

    @Test
    public void test_buildRequestBody_gemini3HighLevel() throws Exception {
        setupClientForMockServer();
        final LlmChatRequest request = new LlmChatRequest().addUserMessage("hi").setMaxTokens(8192).setThinkingBudget(8192);
        final String json = client.testBuildRequestBodyForModel(request, "gemini-3.1-pro");
        final JsonNode body = new tools.jackson.databind.ObjectMapper().readTree(json);
        assertEquals("HIGH", body.path("generationConfig").path("thinkingConfig").path("thinkingLevel").asText());
    }

    @Test
    public void test_buildRequestBody_gemini25KeepsThinkingBudget() throws Exception {
        setupClientForMockServer();
        final LlmChatRequest request = new LlmChatRequest().addUserMessage("hi").setMaxTokens(8192).setThinkingBudget(2048);
        final String json = client.testBuildRequestBodyForModel(request, "gemini-2.5-flash");
        final JsonNode body = new tools.jackson.databind.ObjectMapper().readTree(json);
        final JsonNode thinking = body.path("generationConfig").path("thinkingConfig");
        assertEquals(2048, thinking.path("thinkingBudget").asInt());
        assertFalse("thinkingLevel MUST NOT be sent to Gemini 2.x", thinking.has("thinkingLevel"));
    }

    @Test
    public void test_isGemini3_recognisesIds() {
        assertTrue(GeminiLlmClient.isGemini3("gemini-3-flash"));
        assertTrue(GeminiLlmClient.isGemini3("gemini-3-flash-preview"));
        assertTrue(GeminiLlmClient.isGemini3("gemini-3.1-pro"));
        assertFalse(GeminiLlmClient.isGemini3("gemini-2.5-flash"));
        assertFalse(GeminiLlmClient.isGemini3("gemini-1.5-pro"));
        assertFalse(GeminiLlmClient.isGemini3(null));
    }

    @Test
    public void test_isGemini3_doesNotMatchGemini30() {
        // Hypothetical "gemini-30-..." id MUST NOT be classified as Gemini 3 generation.
        assertFalse(GeminiLlmClient.isGemini3("gemini-30-flash"));
    }

    @Test
    public void test_isGemini3_blankGuardHandlesWhitespace() {
        // Contract regression test, not a change detector: null, empty and whitespace-only have
        // always classified as false here, so this cannot tell a bare null check from
        // StringUtil.isBlank. It pins the contract the callers rely on -- most directly
        // supportsMinimalThinking, which calls toLowerCase on the same id.
        assertFalse(GeminiLlmClient.isGemini3(null));
        assertFalse(GeminiLlmClient.isGemini3(""));
        assertFalse(GeminiLlmClient.isGemini3("   "));
    }

    @Test
    public void test_isGemini3_isCaseInsensitive() {
        // A differently-cased id (e.g. from a gateway that normalizes casing) must classify the
        // same as its lowercase form -- the truth table for ids the rule already recognised is
        // otherwise unchanged.
        assertTrue(GeminiLlmClient.isGemini3("GEMINI-3-FLASH"));
        assertTrue(GeminiLlmClient.isGemini3("Gemini-3.1-Pro"));
        assertTrue(GeminiLlmClient.isGemini3("GEMINI-3"));
        assertFalse(GeminiLlmClient.isGemini3("GEMINI-2.5-FLASH"));
    }

    @Test
    public void test_isGemini3_futureGenerationNotClassified() {
        // A future generation id the prefix rule does not recognise falls through to false --
        // this is exactly the silent-misclassification risk the configurable overrides
        // (added in a later task) exist to let operators correct explicitly.
        assertFalse(GeminiLlmClient.isGemini3("gemini-4"));
        assertFalse(GeminiLlmClient.isGemini3("gemini-4-flash"));
    }

    @Test
    public void test_supportsMinimalThinking_flashAndFlashLite() {
        assertTrue(client.supportsMinimalThinking("gemini-3-flash"));
        assertTrue(client.supportsMinimalThinking("gemini-3-flash-preview"));
        assertTrue(client.supportsMinimalThinking("gemini-3.5-flash-lite"));
    }

    @Test
    public void test_supportsMinimalThinking_proNotSupported() {
        // Gemini 3 Pro / 3.1 Pro explicitly do NOT support the MINIMAL thinking level.
        assertFalse(client.supportsMinimalThinking("gemini-3-pro"));
        assertFalse(client.supportsMinimalThinking("gemini-3.1-pro"));
    }

    @Test
    public void test_supportsMinimalThinking_nonGemini3() {
        // MINIMAL is a Gemini 3 concept — Gemini 2.x and earlier are out of scope.
        assertFalse(client.supportsMinimalThinking("gemini-2.5-flash"));
        assertFalse(client.supportsMinimalThinking("gemini-1.5-flash"));
    }

    @Test
    public void test_supportsMinimalThinking_flashTestIsCaseInsensitive() throws Exception {
        // Both halves of the auto inference must be case-insensitive. Testing only isGemini3
        // hides the bug: with a case-sensitive flash check, "GEMINI-3-FLASH" is a Gemini 3 id
        // whose lowest level silently becomes LOW instead of MINIMAL.
        assertTrue("an upper-cased Flash id must still support MINIMAL", client.supportsMinimalThinking("GEMINI-3-FLASH"));
        assertTrue("mixed case must behave the same as lower case", client.supportsMinimalThinking("Gemini-3.1-Flash-Lite-Preview"));
        assertFalse("an upper-cased Pro id must still not support MINIMAL", client.supportsMinimalThinking("GEMINI-3-PRO"));

        // ...and the resulting wire level at a non-positive budget, not just the predicate.
        final LlmChatRequest request = new LlmChatRequest().addUserMessage("hi").setThinkingBudget(0);
        final JsonNode body =
                new tools.jackson.databind.ObjectMapper().readTree(client.testBuildRequestBodyForModel(request, "GEMINI-3-FLASH"));
        assertEquals("MINIMAL", body.path("generationConfig").path("thinkingConfig").path("thinkingLevel").asText());
    }

    @Test
    public void test_budgetToThinkingLevel_minimalForFlashWhenZero() {
        assertEquals("MINIMAL", client.budgetToThinkingLevel(0, "gemini-3-flash"));
        assertEquals("MINIMAL", client.budgetToThinkingLevel(-1, "gemini-3.5-flash-lite"));
    }

    @Test
    public void test_budgetToThinkingLevel_lowForProWhenZero() {
        assertEquals("LOW", client.budgetToThinkingLevel(0, "gemini-3.1-pro"));
        assertEquals("LOW", client.budgetToThinkingLevel(-1, "gemini-3-pro"));
    }

    @Test
    public void test_budgetToThinkingLevel_mediumAndHighIgnoreModel() {
        assertEquals("MEDIUM", client.budgetToThinkingLevel(2048, "gemini-3.1-pro"));
        assertEquals("MEDIUM", client.budgetToThinkingLevel(4096, "gemini-3-flash"));
        assertEquals("HIGH", client.budgetToThinkingLevel(8192, "gemini-3-flash"));
        assertEquals("HIGH", client.budgetToThinkingLevel(8192, "gemini-3.1-pro"));
    }

    // ========== getCapabilityOverride tests ==========
    // Note: getConfigString itself is NOT exercised from this class -- TestableGeminiLlmClient
    // overrides it wholesale against a HashMap, so a test here would only assert that the stub
    // works. GeminiLlmClientCapabilityConfigTest covers the production implementation, including
    // the key composition and the config channel it reads.

    @Test
    public void test_getCapabilityOverride_defaultsToAuto() {
        // Unset means "infer from the model name" -- null, not FALSE. Returning FALSE here would
        // silently force the capability off for every existing deployment.
        assertNull(client.getCapabilityOverride("thinking.level.enabled"), "unset must resolve to auto (null)");
    }

    @Test
    public void test_getCapabilityOverride_explicitAutoIsNull() {
        client.setTestConfig("thinking.level.enabled", "auto");
        assertNull(client.getCapabilityOverride("thinking.level.enabled"), "explicit auto must resolve to null");
    }

    @Test
    public void test_getCapabilityOverride_forcedTrueAndFalse() {
        client.setTestConfig("thinking.level.enabled", "true");
        assertEquals(Boolean.TRUE, client.getCapabilityOverride("thinking.level.enabled"));
        client.setTestConfig("thinking.level.enabled", "false");
        assertEquals(Boolean.FALSE, client.getCapabilityOverride("thinking.level.enabled"));
    }

    @Test
    public void test_getCapabilityOverride_isCaseInsensitive() {
        client.setTestConfig("thinking.level.enabled", "TRUE");
        assertEquals(Boolean.TRUE, client.getCapabilityOverride("thinking.level.enabled"));
        client.setTestConfig("thinking.level.enabled", "False");
        assertEquals(Boolean.FALSE, client.getCapabilityOverride("thinking.level.enabled"));
        client.setTestConfig("thinking.level.enabled", "AUTO");
        assertNull(client.getCapabilityOverride("thinking.level.enabled"), "AUTO in any case must resolve to null");
    }

    @Test
    public void test_getCapabilityOverride_trimsSurroundingWhitespace() {
        // Pins the defensive trim in getCapabilityOverride, so the parsing stays correct for a
        // padded value on its own. In production the config channel already trims (FessConfigImpl
        // -> filterPropertyAsDefault -> String.trim()), so a padded value never reaches it here.
        final List<String> messages = new ArrayList<>();
        runStreamWithCapturedLogs(messages, () -> {
            client.setTestConfig("thinking.level.enabled", "true ");
            assertEquals(Boolean.TRUE, client.getCapabilityOverride("thinking.level.enabled"));
            client.setTestConfig("thinking.level.enabled", "  false");
            assertEquals(Boolean.FALSE, client.getCapabilityOverride("thinking.level.enabled"));
            client.setTestConfig("thinking.level.enabled", " auto ");
            assertNull(client.getCapabilityOverride("thinking.level.enabled"), "padded auto must resolve to null");
            client.setTestConfig("thinking.level.enabled", "   ");
            assertNull(client.getCapabilityOverride("thinking.level.enabled"), "whitespace-only must resolve to auto");
        });
        assertTrue("a padded but valid value must not WARN, messages=" + messages, messages.isEmpty());
    }

    @Test
    public void test_getCapabilityOverride_blankIsAutoWithoutWarning() {
        // "key=" in a properties file reads as "left in place but unset", not as a typo.
        client.setTestConfig("thinking.level.enabled", "");
        final List<String> messages = new ArrayList<>();
        runStreamWithCapturedLogs(messages,
                () -> assertNull(client.getCapabilityOverride("thinking.level.enabled"), "blank must resolve to auto"));
        assertTrue("blank must not WARN, messages=" + messages, messages.isEmpty());
    }

    @Test
    public void test_getCapabilityOverride_unrecognizedDegradesToAutoAndWarnsEveryTime() {
        // Degrades to auto, not to false: a typo must not silently disable a capability. No state
        // may silence the WARN, so it is repeated on every read for as long as the typo lasts.
        client.setTestConfig("thinking.level.enabled", "ture");
        final List<String> messages = new ArrayList<>();
        runStreamWithCapturedLogs(messages, () -> {
            assertNull(client.getCapabilityOverride("thinking.level.enabled"), "unrecognized value must degrade to auto");
            assertNull(client.getCapabilityOverride("thinking.level.enabled"), "unrecognized value must degrade to auto");
            assertNull(client.getCapabilityOverride("thinking.level.enabled"), "unrecognized value must degrade to auto");
        });
        final List<String> warns =
                messages.stream().filter(s -> s.contains("rag.llm.gemini.thinking.level.enabled") && s.contains("ture")).toList();
        assertEquals("an unrecognized value must WARN on every read, messages=" + messages, 3, warns.size());
    }

    @Test
    public void test_getCapabilityOverride_warnsAgainWhenTheTypoRecursAfterAFix() {
        final List<String> messages = new ArrayList<>();
        runStreamWithCapturedLogs(messages, () -> {
            client.setTestConfig("thinking.level.enabled", "ture");
            client.getCapabilityOverride("thinking.level.enabled");
            client.setTestConfig("thinking.level.enabled", "true");
            client.getCapabilityOverride("thinking.level.enabled");
            client.setTestConfig("thinking.level.enabled", "ture");
            client.getCapabilityOverride("thinking.level.enabled");
        });
        final List<String> warns = messages.stream().filter(s -> s.contains("rag.llm.gemini.thinking.level.enabled")).toList();
        assertEquals("the same bad value must be reported again when it comes back, warns=" + warns, 2, warns.size());
    }

    @Test
    public void test_getCapabilityOverride_eachKeyNamedByItsOwnWarn() {
        final List<String> messages = new ArrayList<>();
        runStreamWithCapturedLogs(messages, () -> {
            client.setTestConfig("thinking.level.enabled", "ture");
            client.setTestConfig("thinking.headroom.enabled", "ture");
            client.getCapabilityOverride("thinking.level.enabled");
            client.getCapabilityOverride("thinking.headroom.enabled");
        });
        final List<String> warns = messages.stream().filter(s -> s.contains("value: ture")).toList();
        assertEquals("the same bad value under two keys must be reported for each key, warns=" + warns, 2, warns.size());
        assertTrue("thinking.level.enabled must be named by its own WARN, warns=" + warns,
                warns.stream().anyMatch(s -> s.contains("rag.llm.gemini.thinking.level.enabled")));
        assertTrue("thinking.headroom.enabled must be named by its own WARN, warns=" + warns,
                warns.stream().anyMatch(s -> s.contains("rag.llm.gemini.thinking.headroom.enabled")));
    }

    // ========== usesThinkingLevel / usesThinkingHeadroom / supportsMinimalThinking wiring ==========
    // These assert on the outgoing request body (or the maxOutputTokens it feeds into), not just
    // on the predicate return value -- the point of the override is which field reaches the wire.

    @Test
    public void test_thinkingLevelEnabled_autoFollowsNameRule() throws Exception {
        // No setupClientForMockServer(): testBuildRequestBodyForModel never touches the network.
        client.setTestConfig("thinking.level.enabled", "auto");

        // Gemini 3 name -> thinkingLevel, not thinkingBudget.
        final LlmChatRequest gemini3Request = new LlmChatRequest().addUserMessage("hi").setThinkingBudget(0);
        final JsonNode gemini3Body =
                new tools.jackson.databind.ObjectMapper().readTree(client.testBuildRequestBodyForModel(gemini3Request, "gemini-3-flash"));
        final JsonNode gemini3Thinking = gemini3Body.path("generationConfig").path("thinkingConfig");
        assertTrue("auto on a Gemini 3 name must send thinkingLevel", gemini3Thinking.has("thinkingLevel"));
        assertFalse("auto on a Gemini 3 name must NOT send thinkingBudget", gemini3Thinking.has("thinkingBudget"));

        // Non-Gemini-3 name -> thinkingBudget, not thinkingLevel.
        final LlmChatRequest legacyRequest = new LlmChatRequest().addUserMessage("hi").setThinkingBudget(0);
        final JsonNode legacyBody =
                new tools.jackson.databind.ObjectMapper().readTree(client.testBuildRequestBodyForModel(legacyRequest, "gemini-2.5-flash"));
        final JsonNode legacyThinking = legacyBody.path("generationConfig").path("thinkingConfig");
        assertTrue("auto on a non-Gemini-3 name must send thinkingBudget", legacyThinking.has("thinkingBudget"));
        assertFalse("auto on a non-Gemini-3 name must NOT send thinkingLevel", legacyThinking.has("thinkingLevel"));
    }

    @Test
    public void test_thinkingLevelEnabled_trueForcesThinkingLevelOnNameRuleRejectedModel() throws Exception {
        client.setTestConfig("thinking.level.enabled", "true");

        // "gemini-4-flash" is rejected by the isGemini3 name rule, but the forced override must
        // still route it through thinkingLevel.
        final LlmChatRequest request = new LlmChatRequest().addUserMessage("hi").setThinkingBudget(0);
        final JsonNode body =
                new tools.jackson.databind.ObjectMapper().readTree(client.testBuildRequestBodyForModel(request, "gemini-4-flash"));
        final JsonNode thinking = body.path("generationConfig").path("thinkingConfig");
        assertTrue("forced true must send thinkingLevel even on a name the rule rejects", thinking.has("thinkingLevel"));
        assertFalse("forced true must NOT send thinkingBudget", thinking.has("thinkingBudget"));
    }

    @Test
    public void test_thinkingLevelEnabled_falseForcesThinkingBudgetOnGemini3Model() throws Exception {
        client.setTestConfig("thinking.level.enabled", "false");

        // "gemini-3-flash" matches the isGemini3 name rule, but the forced override must still
        // route it through the legacy integer thinkingBudget field.
        final LlmChatRequest request = new LlmChatRequest().addUserMessage("hi").setThinkingBudget(1234);
        final JsonNode body =
                new tools.jackson.databind.ObjectMapper().readTree(client.testBuildRequestBodyForModel(request, "gemini-3-flash"));
        final JsonNode thinking = body.path("generationConfig").path("thinkingConfig");
        assertEquals(1234, thinking.path("thinkingBudget").asInt());
        assertFalse("forced false must NOT send thinkingLevel even on a Gemini 3 name", thinking.has("thinkingLevel"));
    }

    @Test
    public void test_thinkingHeadroomEnabled_autoFollowsNameRule() {
        client.setTestConfig("thinking.headroom.enabled", "auto");

        client.setTestModel("gemini-3-flash-preview");
        final LlmChatRequest gemini3Request = new LlmChatRequest();
        client.testApplyDefaultParams(gemini3Request, "intent");
        assertEquals(Integer.valueOf(512 + GeminiLlmClient.GEMINI3_THINKING_HEADROOM), gemini3Request.getMaxTokens());

        client.setTestModel("gemini-2.5-flash");
        final LlmChatRequest legacyRequest = new LlmChatRequest();
        client.testApplyDefaultParams(legacyRequest, "intent");
        assertEquals(Integer.valueOf(512), legacyRequest.getMaxTokens());
    }

    @Test
    public void test_thinkingHeadroomEnabled_trueAddsHeadroomOnNameRuleRejectedModel() {
        client.setTestConfig("thinking.headroom.enabled", "true");
        // "gemini-4-flash" is rejected by the isGemini3 name rule; the forced override must still
        // add the headroom. answer's visible budget is 8192 (see applyDefaultParams).
        client.setTestModel("gemini-4-flash");
        final LlmChatRequest request = new LlmChatRequest();
        client.testApplyDefaultParams(request, "answer");
        assertEquals(Integer.valueOf(8192 + GeminiLlmClient.GEMINI3_THINKING_HEADROOM), request.getMaxTokens());
    }

    @Test
    public void test_thinkingHeadroomEnabled_falseOmitsHeadroomOnGemini3Model() {
        client.setTestConfig("thinking.headroom.enabled", "false");
        // "gemini-3-flash" matches the isGemini3 name rule; the forced override must still omit
        // the headroom. answer's visible budget is 8192 (see applyDefaultParams).
        client.setTestModel("gemini-3-flash");
        final LlmChatRequest request = new LlmChatRequest();
        client.testApplyDefaultParams(request, "answer");
        assertEquals(Integer.valueOf(8192), request.getMaxTokens());
    }

    @Test
    public void test_thinkingMinimalEnabled_autoFollowsNameAndFlashRule() throws Exception {
        client.setTestConfig("thinking.minimal.enabled", "auto");

        final LlmChatRequest flashRequest = new LlmChatRequest().addUserMessage("hi").setThinkingBudget(0);
        final JsonNode flashBody =
                new tools.jackson.databind.ObjectMapper().readTree(client.testBuildRequestBodyForModel(flashRequest, "gemini-3-flash"));
        assertEquals("MINIMAL", flashBody.path("generationConfig").path("thinkingConfig").path("thinkingLevel").asText());

        final LlmChatRequest proRequest = new LlmChatRequest().addUserMessage("hi").setThinkingBudget(0);
        final JsonNode proBody =
                new tools.jackson.databind.ObjectMapper().readTree(client.testBuildRequestBodyForModel(proRequest, "gemini-3-pro"));
        assertEquals("LOW", proBody.path("generationConfig").path("thinkingConfig").path("thinkingLevel").asText());
    }

    @Test
    public void test_thinkingMinimalEnabled_trueForcesMinimalIndependentOfModel() throws Exception {
        client.setTestConfig("thinking.minimal.enabled", "true");

        // "gemini-3-pro" fails the flash substring check the auto inference relies on, but the
        // forced override must still choose MINIMAL at a non-positive budget.
        final LlmChatRequest request = new LlmChatRequest().addUserMessage("hi").setThinkingBudget(0);
        final JsonNode body =
                new tools.jackson.databind.ObjectMapper().readTree(client.testBuildRequestBodyForModel(request, "gemini-3-pro"));
        assertEquals("MINIMAL", body.path("generationConfig").path("thinkingConfig").path("thinkingLevel").asText());
    }

    @Test
    public void test_thinkingMinimalEnabled_falseForcesLowIndependentOfModel() throws Exception {
        client.setTestConfig("thinking.minimal.enabled", "false");

        // "gemini-3-flash" passes the flash substring check the auto inference relies on, but the
        // forced override must still choose LOW at a non-positive budget.
        final LlmChatRequest request = new LlmChatRequest().addUserMessage("hi").setThinkingBudget(0);
        final JsonNode body =
                new tools.jackson.databind.ObjectMapper().readTree(client.testBuildRequestBodyForModel(request, "gemini-3-flash"));
        assertEquals("LOW", body.path("generationConfig").path("thinkingConfig").path("thinkingLevel").asText());
    }

    @Test
    public void test_allThreeCapabilitiesForced_readmeGatewayRouteExample() throws Exception {
        // All three keys forced on at once, on a Gemini 3 Flash model behind a Vertex/gateway
        // route id that the isGemini3 name rule cannot parse. Both wire effects must appear
        // together -- the level field AND the headroom-inflated maxOutputTokens. (README documents
        // thinking.level.enabled alone for this case, since the other two derive from it; the
        // explicit form must keep working, and is what an operator overriding one of them writes.)
        final String routeId = "publishers/google/models/gemini-3-flash";
        client.setTestConfig("thinking.level.enabled", "true");
        client.setTestConfig("thinking.minimal.enabled", "true");
        client.setTestConfig("thinking.headroom.enabled", "true");
        client.setTestModel(routeId);

        final LlmChatRequest request = new LlmChatRequest().addUserMessage("hi");
        request.setModel(routeId);
        client.testApplyDefaultParams(request, "answer");

        final JsonNode body = new tools.jackson.databind.ObjectMapper().readTree(client.testBuildRequestBodyForModel(request, routeId));
        final JsonNode generationConfig = body.path("generationConfig");
        assertEquals("MINIMAL", generationConfig.path("thinkingConfig").path("thinkingLevel").asText());
        assertFalse("forced thinkingLevel must not be accompanied by thinkingBudget",
                generationConfig.path("thinkingConfig").has("thinkingBudget"));
        // answer's visible budget is 8192 (see applyDefaultParams).
        assertEquals("forced headroom must inflate the answer default", 8192 + GeminiLlmClient.GEMINI3_THINKING_HEADROOM,
                generationConfig.path("maxOutputTokens").asInt());
    }

    // ========== chained auto derivation: thinking.level.enabled drives the other two ==========
    // usesThinkingHeadroom and supportsMinimalThinking infer from the RESOLVED
    // usesThinkingLevel, not from the raw isGemini3 name rule, so classifying an unrecognised id
    // takes one key rather than three. Forcing all three is in fact the wrong advice: a Pro route
    // id with thinking.minimal.enabled=true would be sent MINIMAL, which Pro rejects.

    @Test
    public void test_thinkingLevelEnabled_trueAloneAlsoAddsHeadroom() {
        // Only the classification key is set. With headroom inferring from the name rule instead,
        // "gemini-4-flash" would keep the bare visible budget and truncate.
        client.setTestConfig("thinking.level.enabled", "true");
        client.setTestModel("gemini-4-flash");
        final LlmChatRequest request = new LlmChatRequest();
        client.testApplyDefaultParams(request, "answer");
        // answer's visible budget is 8192 (see applyDefaultParams).
        assertEquals(Integer.valueOf(8192 + GeminiLlmClient.GEMINI3_THINKING_HEADROOM), request.getMaxTokens());
    }

    @Test
    public void test_thinkingLevelEnabled_trueAloneSendsLowForAProRouteId() throws Exception {
        // README's gateway example, Pro variant. The flash substring test still applies to the
        // route id, so the chained inference declines MINIMAL on its own -- no
        // thinking.minimal.enabled needed, and none that could wrongly force MINIMAL onto Pro.
        client.setTestConfig("thinking.level.enabled", "true");
        final LlmChatRequest request = new LlmChatRequest().addUserMessage("hi").setThinkingBudget(0);
        final JsonNode body = new tools.jackson.databind.ObjectMapper()
                .readTree(client.testBuildRequestBodyForModel(request, "publishers/google/models/gemini-3-pro"));
        final JsonNode thinking = body.path("generationConfig").path("thinkingConfig");
        assertEquals("LOW", thinking.path("thinkingLevel").asText());
        assertFalse("a forced thinkingLevel must not be accompanied by thinkingBudget", thinking.has("thinkingBudget"));
    }

    @Test
    public void test_thinkingLevelEnabled_trueAloneSendsMinimalForAFlashRouteId() throws Exception {
        // Same single key, Flash variant of the same gateway route: MINIMAL, not LOW.
        client.setTestConfig("thinking.level.enabled", "true");
        final LlmChatRequest request = new LlmChatRequest().addUserMessage("hi").setThinkingBudget(0);
        final JsonNode body = new tools.jackson.databind.ObjectMapper()
                .readTree(client.testBuildRequestBodyForModel(request, "publishers/google/models/gemini-3-flash"));
        assertEquals("MINIMAL", body.path("generationConfig").path("thinkingConfig").path("thinkingLevel").asText());
    }

    @Test
    public void test_thinkingLevelEnabled_trueWithBlankModelDoesNotThrow() throws Exception {
        // The chained minimal inference calls model.toLowerCase(). The old leading term
        // isGemini3(model) short-circuited that away for a blank id; a forced usesThinkingLevel
        // returns true instead, so the explicit blank guard is what keeps this from NPEing.
        client.setTestConfig("thinking.level.enabled", "true");
        for (final String model : new String[] { null, "", "   " }) {
            client.setTestModel(model);
            final LlmChatRequest request = new LlmChatRequest().addUserMessage("hi").setThinkingBudget(0);
            final JsonNode body = new tools.jackson.databind.ObjectMapper().readTree(client.testBuildRequestBodyForModel(request, model));
            assertEquals("LOW", body.path("generationConfig").path("thinkingConfig").path("thinkingLevel").asText());

            // applyDefaultParams resolves the same chained capabilities on the same blank id.
            final LlmChatRequest defaults = new LlmChatRequest();
            client.testApplyDefaultParams(defaults, "answer");
            assertEquals(Integer.valueOf(8192 + GeminiLlmClient.GEMINI3_THINKING_HEADROOM), defaults.getMaxTokens());
        }
    }

    // ========== Stream completion log diagnostics tests ==========
    // These tests verify that streamChat emits finishReason and usageMetadata
    // in its "Stream completed" INFO log so that 1-character / truncated-response
    // cases (MAX_TOKENS, SAFETY, RECITATION, thinking-budget exhaustion) are
    // distinguishable from chunk count alone.

    @Test
    public void test_streamChat_logIncludesFinishReasonStop() throws IOException {
        final String streamResponse = """
                [
                {"candidates":[{"content":{"parts":[{"text":"Hi"}]},"finishReason":"STOP"}]}
                ]
                """;
        mockServer.enqueue(new MockResponse().setBody(streamResponse).addHeader("Content-Type", "application/json"));
        setupClientForMockServer();

        final List<String> messages = new ArrayList<>();
        runStreamWithCapturedLogs(messages, () -> {
            client.streamChat(new LlmChatRequest().addUserMessage("Hello"), new NoopCallback());
        });

        final String completed = findCompletionLog(messages);
        assertNotNull(completed, "Stream completed log not emitted");
        assertTrue(completed.contains("finishReason=STOP"), "missing finishReason=STOP: " + completed);
    }

    @Test
    public void test_streamChat_logIncludesFinishReasonMaxTokens() throws IOException {
        final String streamResponse = """
                [
                {"candidates":[{"content":{"parts":[{"text":"!"}]},"finishReason":"MAX_TOKENS"}]}
                ]
                """;
        mockServer.enqueue(new MockResponse().setBody(streamResponse).addHeader("Content-Type", "application/json"));
        setupClientForMockServer();

        final List<String> messages = new ArrayList<>();
        runStreamWithCapturedLogs(messages, () -> {
            client.streamChat(new LlmChatRequest().addUserMessage("Hello"), new NoopCallback());
        });

        final String completed = findCompletionLog(messages);
        assertNotNull(completed, "Stream completed log not emitted");
        assertTrue(completed.contains("finishReason=MAX_TOKENS"), "missing finishReason=MAX_TOKENS: " + completed);
    }

    @Test
    public void test_streamChat_logIncludesFinishReasonSafety() throws IOException {
        // SAFETY may arrive without any text parts
        final String streamResponse = """
                [
                {"candidates":[{"finishReason":"SAFETY"}]}
                ]
                """;
        mockServer.enqueue(new MockResponse().setBody(streamResponse).addHeader("Content-Type", "application/json"));
        setupClientForMockServer();

        final List<String> messages = new ArrayList<>();
        final AtomicBoolean doneReceived = new AtomicBoolean(false);
        runStreamWithCapturedLogs(messages, () -> {
            client.streamChat(new LlmChatRequest().addUserMessage("Hello"), new LlmStreamCallback() {
                @Override
                public void onChunk(final String content, final boolean done) {
                    if (done) {
                        doneReceived.set(true);
                    }
                }

                @Override
                public void onError(final Throwable error) {
                    fail("Unexpected error: " + error.getMessage());
                }
            });
        });

        assertTrue(doneReceived.get(), "done callback not invoked for SAFETY finish");
        final String completed = findCompletionLog(messages);
        assertNotNull(completed, "Stream completed log not emitted");
        assertTrue(completed.contains("finishReason=SAFETY"), "missing finishReason=SAFETY: " + completed);
    }

    @Test
    public void test_streamChat_logIncludesUsageMetadata() throws IOException {
        final String streamResponse = """
                [
                {"candidates":[{"content":{"parts":[{"text":"!"}]},"finishReason":"MAX_TOKENS"}],
                 "usageMetadata":{"promptTokenCount":8192,"candidatesTokenCount":1,"totalTokenCount":8193}}
                ]
                """;
        mockServer.enqueue(new MockResponse().setBody(streamResponse).addHeader("Content-Type", "application/json"));
        setupClientForMockServer();

        final List<String> messages = new ArrayList<>();
        runStreamWithCapturedLogs(messages, () -> {
            client.streamChat(new LlmChatRequest().addUserMessage("Hello"), new NoopCallback());
        });

        final String completed = findCompletionLog(messages);
        assertNotNull(completed, "Stream completed log not emitted");
        assertTrue(completed.contains("promptTokens=8192"), "missing promptTokens in usage: " + completed);
        assertTrue(completed.contains("candidatesTokens=1"), "missing candidatesTokens: " + completed);
        assertTrue(completed.contains("totalTokens=8193"), "missing totalTokens: " + completed);
    }

    @Test
    public void test_streamChat_logIncludesThoughtsTokenCount() throws IOException {
        // Diagnostic case: thinking budget consumed all output → 1-char visible response
        final String streamResponse = """
                [
                {"candidates":[{"content":{"parts":[{"text":"!"}]},"finishReason":"MAX_TOKENS"}],
                 "usageMetadata":{"promptTokenCount":120,"candidatesTokenCount":1,"thoughtsTokenCount":4095,"totalTokenCount":4216}}
                ]
                """;
        mockServer.enqueue(new MockResponse().setBody(streamResponse).addHeader("Content-Type", "application/json"));
        setupClientForMockServer();

        final List<String> messages = new ArrayList<>();
        runStreamWithCapturedLogs(messages, () -> {
            client.streamChat(new LlmChatRequest().addUserMessage("Hello"), new NoopCallback());
        });

        final String completed = findCompletionLog(messages);
        assertNotNull(completed, "Stream completed log not emitted");
        assertTrue(completed.contains("thoughtsTokens=4095"),
                "missing thoughtsTokens in usage (needed to diagnose thinking-budget exhaustion): " + completed);
        assertTrue(completed.contains("finishReason=MAX_TOKENS"), "missing finishReason=MAX_TOKENS: " + completed);
    }

    @Test
    public void test_streamChat_logCapturesLastUsageMetadata() throws IOException {
        // When usageMetadata appears in multiple chunks, the last one (typically richest) wins
        final String streamResponse = """
                [
                {"candidates":[{"content":{"parts":[{"text":"A"}]}}],
                 "usageMetadata":{"promptTokenCount":100,"totalTokenCount":101}},
                {"candidates":[{"content":{"parts":[{"text":"B"}]},"finishReason":"STOP"}],
                 "usageMetadata":{"promptTokenCount":100,"candidatesTokenCount":2,"totalTokenCount":102}}
                ]
                """;
        mockServer.enqueue(new MockResponse().setBody(streamResponse).addHeader("Content-Type", "application/json"));
        setupClientForMockServer();

        final List<String> messages = new ArrayList<>();
        runStreamWithCapturedLogs(messages, () -> {
            client.streamChat(new LlmChatRequest().addUserMessage("Hello"), new NoopCallback());
        });

        final String completed = findCompletionLog(messages);
        assertNotNull(completed, "Stream completed log not emitted");
        // Final usage carries candidatesTokenCount=2 — proves we logged the last, not the first
        assertTrue(completed.contains("candidatesTokens=2"), "expected last usageMetadata to win, but log was: " + completed);
        assertTrue(completed.contains("totalTokens=102"), "expected totalTokens=102 in final usage: " + completed);
    }

    @Test
    public void test_streamChat_logShowsNullsWhenNoFinishReasonOrUsage() throws IOException {
        // Stream that ends with [DONE] only, without any finishReason or usageMetadata.
        // The log must still be emitted (no NPE) and show the absence explicitly as null.
        final String streamResponse = """
                data: {"candidates":[{"content":{"parts":[{"text":"Partial"}]}}]}

                data: [DONE]
                """;
        mockServer.enqueue(new MockResponse().setBody(streamResponse).addHeader("Content-Type", "application/json"));
        setupClientForMockServer();

        final List<String> messages = new ArrayList<>();
        runStreamWithCapturedLogs(messages, () -> {
            client.streamChat(new LlmChatRequest().addUserMessage("Hello"), new NoopCallback());
        });

        final String completed = findCompletionLog(messages);
        assertNotNull(completed, "Stream completed log not emitted");
        assertTrue(completed.contains("finishReason=null"), "expected finishReason=null when absent: " + completed);
        assertTrue(completed.contains("promptTokens=null"), "expected promptTokens=null when absent: " + completed);
        assertTrue(completed.contains("candidatesTokens=null"), "expected candidatesTokens=null when absent: " + completed);
        assertTrue(completed.contains("thoughtsTokens=null"), "expected thoughtsTokens=null when absent: " + completed);
        assertTrue(completed.contains("totalTokens=null"), "expected totalTokens=null when absent: " + completed);
    }

    @Test
    public void test_streamChat_logHandlesJsonNullUsageMetadata() throws IOException {
        // usageMetadata field present with explicit JSON null — must not throw
        final String streamResponse = """
                [
                {"candidates":[{"content":{"parts":[{"text":"X"}]},"finishReason":"STOP"}],"usageMetadata":null}
                ]
                """;
        mockServer.enqueue(new MockResponse().setBody(streamResponse).addHeader("Content-Type", "application/json"));
        setupClientForMockServer();

        final List<String> messages = new ArrayList<>();
        runStreamWithCapturedLogs(messages, () -> {
            client.streamChat(new LlmChatRequest().addUserMessage("Hello"), new NoopCallback());
        });

        final String completed = findCompletionLog(messages);
        assertNotNull(completed, "Stream completed log not emitted");
        assertTrue(completed.contains("finishReason=STOP"), "missing finishReason=STOP: " + completed);
        // usageMetadata is JSON null — all individual token fields must remain null
        assertTrue(completed.contains("promptTokens=null"), "expected promptTokens=null with JSON null usageMetadata: " + completed);
        assertTrue(completed.contains("candidatesTokens=null"),
                "expected candidatesTokens=null with JSON null usageMetadata: " + completed);
        assertTrue(completed.contains("totalTokens=null"), "expected totalTokens=null with JSON null usageMetadata: " + completed);
    }

    @Test
    public void test_streamChat_existingChunkBehaviorPreserved() throws IOException {
        // Regression guard: the diagnostic logging additions must not change the
        // existing chunk delivery / done-flag contract.
        final String streamResponse = """
                [
                {"candidates":[{"content":{"parts":[{"text":"Hello"}],"role":"model"}}]},
                {"candidates":[{"content":{"parts":[{"text":" World"}],"role":"model"}}]},
                {"candidates":[{"content":{"parts":[{"text":"!"}],"role":"model"},"finishReason":"STOP"}],
                 "usageMetadata":{"promptTokenCount":5,"candidatesTokenCount":3,"totalTokenCount":8}}
                ]
                """;
        mockServer.enqueue(new MockResponse().setBody(streamResponse).addHeader("Content-Type", "application/json"));
        setupClientForMockServer();

        final List<String> chunks = new ArrayList<>();
        final AtomicBoolean doneReceived = new AtomicBoolean(false);
        final AtomicInteger doneCount = new AtomicInteger(0);
        client.streamChat(new LlmChatRequest().addUserMessage("Hello"), new LlmStreamCallback() {
            @Override
            public void onChunk(final String content, final boolean done) {
                chunks.add(content);
                if (done) {
                    doneReceived.set(true);
                    doneCount.incrementAndGet();
                }
            }

            @Override
            public void onError(final Throwable error) {
                fail("Unexpected error: " + error.getMessage());
            }
        });

        assertEquals(3, chunks.size());
        assertEquals("Hello", chunks.get(0));
        assertEquals(" World", chunks.get(1));
        assertEquals("!", chunks.get(2));
        assertTrue(doneReceived.get(), "done callback not invoked");
        assertEquals(1, doneCount.get());
    }

    // ========== promptFeedback / safetyRatings WARN tests ==========

    @Test
    public void test_chat_promptFeedbackBlockedTriggersWarn() throws IOException {
        final String responseJson =
                """
                        {
                            "promptFeedback": {"blockReason": "SAFETY", "safetyRatings": [{"category": "HARM_CATEGORY_HARASSMENT", "probability": "HIGH", "blocked": true}]},
                            "candidates": []
                        }
                        """;
        mockServer.enqueue(new MockResponse().setBody(responseJson).addHeader("Content-Type", "application/json"));
        setupClientForMockServer();

        final LlmChatRequest request = new LlmChatRequest().addUserMessage("Hi");
        final List<String> messages = new ArrayList<>();
        final AtomicReference<LlmChatResponse> responseRef = new AtomicReference<>();
        runStreamWithCapturedLogs(messages, () -> responseRef.set(client.chat(request)));

        final LlmChatResponse response = responseRef.get();
        // No content, no finishReason. We're verifying the call path doesn't crash.
        assertNull(response.getContent());
        // Verify the WARN actually fires with the expected blockReason.
        int matched = 0;
        for (final String m : messages) {
            if (m.contains("Prompt blocked. blockReason=SAFETY")) {
                matched++;
            }
        }
        assertEquals("expected exactly one 'Prompt blocked. blockReason=SAFETY' WARN, captured=" + messages, 1, matched);
    }

    @Test
    public void test_streamChat_safetyRatingsCapturedOnSafetyStop() throws IOException {
        final String streamResponse =
                """
                        [
                        {"candidates":[{"content":{"parts":[{"text":"Partial"}],"role":"model"},"finishReason":"SAFETY","safetyRatings":[{"category":"HARM_CATEGORY_HATE_SPEECH","probability":"HIGH","blocked":true}]}],"usageMetadata":{"promptTokenCount":5,"candidatesTokenCount":1,"totalTokenCount":6}}
                        ]
                        """;
        mockServer.enqueue(new MockResponse().setBody(streamResponse).addHeader("Content-Type", "text/event-stream"));
        setupClientForMockServer();

        final LlmChatRequest request = new LlmChatRequest().addUserMessage("Hi");
        final List<String> chunks = new ArrayList<>();
        final List<String> messages = new ArrayList<>();
        runStreamWithCapturedLogs(messages, () -> client.streamChat(request, new LlmStreamCallback() {
            @Override
            public void onChunk(final String content, final boolean done) {
                chunks.add(content);
            }

            @Override
            public void onError(final Throwable error) {
                fail("Unexpected error: " + error.getMessage());
            }
        }));
        assertEquals(1, chunks.size());
        assertEquals("Partial", chunks.get(0));
        // Verify the WARN log carries the safety detail we expect.
        int matched = 0;
        for (final String m : messages) {
            if (m.contains("Stream candidate safety ratings.") && m.contains("finishReason=SAFETY")
                    && m.contains("safetyRatings=[HARM_CATEGORY_HATE_SPEECH:HIGH(blocked)]")) {
                matched++;
            }
        }
        assertEquals("expected exactly one 'Stream candidate safety ratings.' WARN with SAFETY/HATE_SPEECH; captured=" + messages, 1,
                matched);
    }

    // ========== Retry with exponential backoff tests ==========

    @Test
    public void test_chat_retriesOn503ThenSucceeds() throws Exception {
        mockServer.enqueue(new MockResponse().setResponseCode(503)
                .setBody("{\"error\":{\"code\":503,\"status\":\"UNAVAILABLE\",\"message\":\"busy\"}}"));
        mockServer.enqueue(
                new MockResponse().setBody("{\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"ok\"}]},\"finishReason\":\"STOP\"}]}")
                        .addHeader("Content-Type", "application/json"));
        setupClientForMockServer();
        client.setTestRetryBaseDelayMs(0);

        final LlmChatRequest request = new LlmChatRequest().addUserMessage("hi");
        final LlmChatResponse response = client.chat(request);
        assertEquals("ok", response.getContent());
        assertEquals(2, mockServer.getRequestCount());
    }

    @Test
    public void test_streamChat_capsEachRetryWaitAtMaxDelay() throws IOException {
        // 429 then 503 then success. With a 1 s base the uncapped waits would be about 1 s and
        // 2 s (+/-200ms jitter); the 20ms cap must bound both, as reported to onRetry.
        mockServer.enqueue(new MockResponse().setResponseCode(429));
        mockServer.enqueue(new MockResponse().setResponseCode(503));
        mockServer.enqueue(new MockResponse().setBody("""
                [
                {"candidates":[{"content":{"parts":[{"text":"ok"}],"role":"model"},"finishReason":"STOP"}]}
                ]
                """).addHeader("Content-Type", "application/json"));
        setupClientForMockServer();
        client.setTestRetryBaseDelayMs(1000);
        client.setTestRetryMaxAttempts(3);
        client.setTestRetryMaxDelayMs(20);

        final List<Long> sleeps = new ArrayList<>();
        final List<String> chunks = new ArrayList<>();
        client.streamChat(new LlmChatRequest().addUserMessage("Hello"), new LlmStreamCallback() {
            @Override
            public void onChunk(final String content, final boolean done) {
                chunks.add(content);
            }

            @Override
            public void onRetry(final String op, final int attempt, final int max, final long sleepMs, final Throwable cause) {
                sleeps.add(sleepMs);
            }

            @Override
            public void onError(final Throwable error) {
                fail("Unexpected error: " + error.getMessage());
            }
        });

        assertEquals(3, mockServer.getRequestCount());
        assertEquals(List.of(20L, 20L), sleeps);
        assertEquals("ok", chunks.get(0));
    }

    @Test
    public void test_chat_giveUpAfterMaxRetries() throws Exception {
        for (int i = 0; i < 3; i++) {
            mockServer.enqueue(new MockResponse().setResponseCode(503).setBody("{\"error\":{\"code\":503,\"status\":\"UNAVAILABLE\"}}"));
        }
        setupClientForMockServer();
        client.setTestRetryBaseDelayMs(0);
        client.setTestRetryMaxAttempts(3);

        final LlmChatRequest request = new LlmChatRequest().addUserMessage("hi");
        try {
            client.chat(request);
            fail("expected exception");
        } catch (final LlmException expected) {
            // expected
        }
        assertEquals(3, mockServer.getRequestCount());
    }

    @Test
    public void test_chat_doesNotRetryOn400() throws Exception {
        mockServer.enqueue(new MockResponse().setResponseCode(400).setBody("{\"error\":{\"code\":400,\"status\":\"INVALID_ARGUMENT\"}}"));
        setupClientForMockServer();
        client.setTestRetryBaseDelayMs(0);
        client.setTestRetryMaxAttempts(3);

        try {
            client.chat(new LlmChatRequest().addUserMessage("hi"));
            fail("expected exception");
        } catch (final LlmException expected) {
            // expected
        }
        assertEquals(1, mockServer.getRequestCount());
    }

    @Test
    public void test_isRetryableStatus_classification() {
        assertTrue(GeminiLlmClient.isRetryableStatus(429));
        assertTrue(GeminiLlmClient.isRetryableStatus(500));
        assertTrue(GeminiLlmClient.isRetryableStatus(503));
        assertTrue(GeminiLlmClient.isRetryableStatus(504));
        assertFalse(GeminiLlmClient.isRetryableStatus(400));
        assertFalse(GeminiLlmClient.isRetryableStatus(403));
        assertFalse(GeminiLlmClient.isRetryableStatus(404));
        assertFalse(GeminiLlmClient.isRetryableStatus(200));
    }

    @Test
    public void test_chat_rateLimitAfterRetries_reportsRateLimit() throws IOException {
        assertEquals(LlmException.ERROR_RATE_LIMIT, errorCodeOfExhaustedRetries(429, false));
    }

    @Test
    public void test_streamChat_rateLimitAfterRetries_reportsRateLimit() throws IOException {
        assertEquals(LlmException.ERROR_RATE_LIMIT, errorCodeOfExhaustedRetries(429, true));
    }

    @Test
    public void test_chat_serverErrorAfterRetries_reportsServiceUnavailable() throws IOException {
        assertEquals(LlmException.ERROR_SERVICE_UNAVAILABLE, errorCodeOfExhaustedRetries(500, false));
    }

    @Test
    public void test_streamChat_serverErrorAfterRetries_reportsServiceUnavailable() throws IOException {
        assertEquals(LlmException.ERROR_SERVICE_UNAVAILABLE, errorCodeOfExhaustedRetries(503, true));
    }

    private String errorCodeOfExhaustedRetries(final int status, final boolean stream) {
        mockServer.enqueue(new MockResponse().setResponseCode(status));
        mockServer.enqueue(new MockResponse().setResponseCode(status));
        setupClientForMockServer();
        client.setTestRetryBaseDelayMs(0);
        client.setTestRetryMaxAttempts(2);
        final LlmChatRequest request = new LlmChatRequest().addUserMessage("Hello");
        final LlmException error = assertThrows(LlmException.class, () -> {
            if (stream) {
                client.streamChat(request, (chunk, done) -> fail("Should not receive chunks on error"));
            } else {
                client.chat(request);
            }
        });
        assertEquals(2, mockServer.getRequestCount());
        assertTrue(causeChainContains(error, String.valueOf(status)));
        return error.getErrorCode();
    }

    // ========== Helper methods ==========

    /**
     * Returns true when {@code throwable} or any cause in its chain has a message that
     * contains {@code needle}. Used to assert on retry-wrapped status codes that are
     * surfaced via the cause chain after retry exhaustion.
     */
    private static boolean causeChainContains(final Throwable throwable, final String needle) {
        Throwable t = throwable;
        while (t != null) {
            if (t.getMessage() != null && t.getMessage().contains(needle)) {
                return true;
            }
            t = t.getCause();
        }
        return false;
    }

    @Test
    public void test_chat_readTimeoutIsReportedAsTimeout() {
        mockServer.enqueue(new MockResponse().setSocketPolicy(okhttp3.mockwebserver.SocketPolicy.NO_RESPONSE));
        setupClientWithShortTimeout();
        try {
            client.chat(new LlmChatRequest().addUserMessage("Hello"));
            fail("expected LlmException");
        } catch (final LlmException e) {
            assertEquals(LlmException.ERROR_TIMEOUT, e.getErrorCode());
        }
    }

    @Test
    public void test_streamChat_readTimeoutMidStreamIsReportedAsTimeout() {
        // the headers arrive, the body does not within the response timeout
        mockServer.enqueue(new MockResponse().addHeader("Content-Type", "text/event-stream")
                .setBody("data: [DONE]\n\n")
                .setBodyDelay(3, java.util.concurrent.TimeUnit.SECONDS));
        setupClientWithShortTimeout();
        final List<Throwable> errors = new ArrayList<>();
        try {
            client.streamChat(new LlmChatRequest().addUserMessage("Hello"), new LlmStreamCallback() {
                @Override
                public void onChunk(final String content, final boolean done) {
                    // swallow
                }

                @Override
                public void onError(final Throwable t) {
                    errors.add(t);
                }
            });
            fail("expected LlmException");
        } catch (final LlmException e) {
            assertEquals(LlmException.ERROR_TIMEOUT, e.getErrorCode());
        }
        assertEquals(1, errors.size());
    }

    private void setupClientWithShortTimeout() {
        setupClientForMockServer();
        client.destroy();
        client.setTestTimeout(500);
        client.init();
    }

    private void setupClientForMockServer() {
        final String baseUrl = mockServer.url("").toString();
        // Remove trailing slash
        final String apiUrl = baseUrl.endsWith("/") ? baseUrl.substring(0, baseUrl.length() - 1) : baseUrl;
        client.setTestApiUrl(apiUrl);
        client.setTestApiKey("test-key");
        client.setTestModel("gemini-2.0-flash");
        client.setTestTemperature(0.7);
        client.setTestMaxTokens(4096);
        client.setTestTimeout(30000);
        client.init();
    }

    // --- Proxy tests ---

    @Test
    public void test_chat_throughProxy_withoutAuth() throws Exception {
        // Use a separate MockWebServer as the proxy. With a configured HTTP proxy,
        // HttpClient sends the request to the proxy with an absolute-form request URI.
        final MockWebServer proxyServer = new MockWebServer();
        try {
            proxyServer.start();
            final String responseJson = """
                    {
                        "candidates": [{
                            "content": {"parts": [{"text": "ok"}]},
                            "finishReason": "STOP"
                        }],
                        "modelVersion": "gemini-2.0-flash"
                    }
                    """;
            proxyServer.enqueue(new MockResponse().setBody(responseJson).addHeader("Content-Type", "application/json"));

            // Point the client at a non-localhost target so we can verify the request was routed via the proxy.
            client.setTestApiUrl("http://gemini.invalid/v1beta");
            client.setTestApiKey("test-key");
            client.setTestModel("gemini-2.0-flash");
            client.setTestTimeout(30000);
            client.setTestProxyHost(proxyServer.getHostName());
            client.setTestProxyPort(proxyServer.getPort());
            client.init();

            final LlmChatRequest request = new LlmChatRequest().addUserMessage("Hello");
            final LlmChatResponse response = client.chat(request);
            assertEquals("ok", response.getContent());

            final RecordedRequest recorded = proxyServer.takeRequest();
            // Proxy receives an absolute-form request URI starting with the target URL.
            assertTrue("Expected absolute-form URI starting with http://gemini.invalid/, got: " + recorded.getRequestLine(),
                    recorded.getRequestLine().contains("http://gemini.invalid/"));
            assertNull(recorded.getHeader("Proxy-Authorization"), "No proxy auth expected");
        } finally {
            proxyServer.shutdown();
        }
    }

    @Test
    public void test_chat_throughProxy_withBasicAuth() throws Exception {
        final MockWebServer proxyServer = new MockWebServer();
        try {
            proxyServer.start();
            // First response: 407 challenges the client to authenticate.
            proxyServer
                    .enqueue(new MockResponse().setResponseCode(407).addHeader("Proxy-Authenticate", "Basic realm=\"proxy\"").setBody(""));
            // Second response: success after the client retries with credentials.
            final String responseJson = """
                    {
                        "candidates": [{
                            "content": {"parts": [{"text": "ok"}]},
                            "finishReason": "STOP"
                        }],
                        "modelVersion": "gemini-2.0-flash"
                    }
                    """;
            proxyServer.enqueue(new MockResponse().setBody(responseJson).addHeader("Content-Type", "application/json"));

            client.setTestApiUrl("http://gemini.invalid/v1beta");
            client.setTestApiKey("test-key");
            client.setTestModel("gemini-2.0-flash");
            client.setTestTimeout(30000);
            client.setTestProxyHost(proxyServer.getHostName());
            client.setTestProxyPort(proxyServer.getPort());
            client.setTestProxyUsername("proxyuser");
            client.setTestProxyPassword("proxypass");
            client.init();

            final LlmChatRequest request = new LlmChatRequest().addUserMessage("Hello");
            final LlmChatResponse response = client.chat(request);
            assertEquals("ok", response.getContent());

            // First request: no credentials.
            final RecordedRequest first = proxyServer.takeRequest();
            assertNull(first.getHeader("Proxy-Authorization"));
            // Second request: includes Basic credentials.
            final RecordedRequest second = proxyServer.takeRequest();
            final String auth = second.getHeader("Proxy-Authorization");
            assertNotNull(auth, "Proxy-Authorization header expected on retry");
            assertTrue("Expected Basic auth header, got: " + auth, auth.startsWith("Basic "));
            final String expected = "Basic "
                    + java.util.Base64.getEncoder().encodeToString("proxyuser:proxypass".getBytes(java.nio.charset.StandardCharsets.UTF_8));
            assertEquals(expected, auth);
        } finally {
            proxyServer.shutdown();
        }
    }

    @Test
    public void test_chat_noProxy_directConnection() throws Exception {
        // When proxy host is blank, requests go directly to the target server.
        final String responseJson = """
                {
                    "candidates": [{
                        "content": {"parts": [{"text": "direct"}]},
                        "finishReason": "STOP"
                    }],
                    "modelVersion": "gemini-2.0-flash"
                }
                """;
        mockServer.enqueue(new MockResponse().setBody(responseJson).addHeader("Content-Type", "application/json"));
        // Explicitly leave proxy unset; setupClientForMockServer omits proxy config.
        setupClientForMockServer();

        final LlmChatRequest request = new LlmChatRequest().addUserMessage("Hello");
        final LlmChatResponse response = client.chat(request);
        assertEquals("direct", response.getContent());

        final RecordedRequest recorded = mockServer.takeRequest();
        // Direct connection uses origin-form (path only), not absolute-form.
        assertTrue("Expected origin-form request line, got: " + recorded.getRequestLine(),
                recorded.getRequestLine().startsWith("POST /models/"));
    }

    /**
     * Attaches a capturing appender to the GeminiLlmClient logger, runs the action,
     * then detaches the appender — leaving the logger configuration untouched for
     * subsequent tests. Captured formatted messages are appended to {@code sink}.
     */
    private void runStreamWithCapturedLogs(final List<String> sink, final Runnable action) {
        final org.apache.logging.log4j.core.Logger coreLogger =
                (org.apache.logging.log4j.core.Logger) LogManager.getLogger(GeminiLlmClient.class);
        final CapturingAppender appender = new CapturingAppender();
        appender.start();
        coreLogger.addAppender(appender);
        try {
            action.run();
        } finally {
            coreLogger.removeAppender(appender);
            appender.stop();
            sink.addAll(appender.snapshot());
        }
    }

    /** Returns the first captured "Stream completed." log line, or null if none. */
    private static String findCompletionLog(final List<String> messages) {
        for (final String m : messages) {
            if (m.contains("Stream completed.")) {
                return m;
            }
        }
        return null;
    }

    /** Callback that swallows chunks/done and fails on error — for log-only assertions. */
    private static final class NoopCallback implements LlmStreamCallback {
        @Override
        public void onChunk(final String content, final boolean done) {
            // no-op
        }

        @Override
        public void onError(final Throwable error) {
            throw new AssertionError("Unexpected onError: " + error.getMessage(), error);
        }
    }

    /**
     * Log4j2 appender that records each event's formatted message <em>and</em> its throwable chain.
     *
     * <p>A layout renders the throwable as a stack trace next to the message, so an assertion that
     * only sees {@code getMessage().getFormattedMessage()} passes while the rendered log still
     * leaks whatever the exception carries. Recording both makes the throwable channel visible to
     * every capture-based assertion in this class.
     */
    private static final class CapturingAppender extends AbstractAppender {
        private final List<String> messages = Collections.synchronizedList(new ArrayList<>());

        CapturingAppender() {
            super("CaptureGeminiLogs-" + System.nanoTime(), null, null, true, Property.EMPTY_ARRAY);
        }

        @Override
        public void append(final LogEvent event) {
            messages.add(renderLogEvent(event));
        }

        List<String> snapshot() {
            synchronized (messages) {
                return new ArrayList<>(messages);
            }
        }
    }

    // --- applyPromptTypeParams tests ---

    @Test
    public void test_applyDefaultParams_intent() {
        final LlmChatRequest request = new LlmChatRequest();
        client.testApplyDefaultParams(request, "intent");
        assertEquals(Double.valueOf(0.1), request.getTemperature());
        assertEquals(Integer.valueOf(512), request.getMaxTokens());
        assertEquals(Integer.valueOf(0), request.getThinkingBudget());
    }

    @Test
    public void test_applyDefaultParams_evaluation() {
        final LlmChatRequest request = new LlmChatRequest();
        client.testApplyDefaultParams(request, "evaluation");
        assertEquals(Double.valueOf(0.1), request.getTemperature());
        assertEquals(Integer.valueOf(256), request.getMaxTokens());
        assertEquals(Integer.valueOf(0), request.getThinkingBudget());
    }

    @Test
    public void test_applyDefaultParams_unclear() {
        final LlmChatRequest request = new LlmChatRequest();
        client.testApplyDefaultParams(request, "unclear");
        assertEquals(Double.valueOf(0.7), request.getTemperature());
        assertEquals(Integer.valueOf(512), request.getMaxTokens());
        assertEquals(Integer.valueOf(0), request.getThinkingBudget());
    }

    @Test
    public void test_applyDefaultParams_noresults() {
        final LlmChatRequest request = new LlmChatRequest();
        client.testApplyDefaultParams(request, "noresults");
        assertEquals(Double.valueOf(0.7), request.getTemperature());
        assertEquals(Integer.valueOf(512), request.getMaxTokens());
        assertEquals(Integer.valueOf(0), request.getThinkingBudget());
    }

    @Test
    public void test_applyDefaultParams_docnotfound() {
        final LlmChatRequest request = new LlmChatRequest();
        client.testApplyDefaultParams(request, "docnotfound");
        assertEquals(Double.valueOf(0.7), request.getTemperature());
        assertEquals(Integer.valueOf(512), request.getMaxTokens());
        assertEquals(Integer.valueOf(0), request.getThinkingBudget());
    }

    @Test
    public void test_applyDefaultParams_direct() {
        final LlmChatRequest request = new LlmChatRequest();
        client.testApplyDefaultParams(request, "direct");
        assertEquals(Double.valueOf(0.7), request.getTemperature());
        assertEquals(Integer.valueOf(2048), request.getMaxTokens());
        assertEquals(Integer.valueOf(0), request.getThinkingBudget());
    }

    @Test
    public void test_applyDefaultParams_faq() {
        final LlmChatRequest request = new LlmChatRequest();
        client.testApplyDefaultParams(request, "faq");
        assertEquals(Double.valueOf(0.7), request.getTemperature());
        assertEquals(Integer.valueOf(2048), request.getMaxTokens());
        assertEquals(Integer.valueOf(0), request.getThinkingBudget());
    }

    @Test
    public void test_applyDefaultParams_answer() {
        final LlmChatRequest request = new LlmChatRequest();
        client.testApplyDefaultParams(request, "answer");
        assertEquals(Double.valueOf(0.5), request.getTemperature());
        assertEquals(Integer.valueOf(8192), request.getMaxTokens());
        assertEquals(Integer.valueOf(0), request.getThinkingBudget());
    }

    @Test
    public void test_applyDefaultParams_summary() {
        final LlmChatRequest request = new LlmChatRequest();
        client.testApplyDefaultParams(request, "summary");
        assertEquals(Double.valueOf(0.3), request.getTemperature());
        assertEquals(Integer.valueOf(4096), request.getMaxTokens());
        assertEquals(Integer.valueOf(0), request.getThinkingBudget());
    }

    @Test
    public void test_applyPromptTypeParams_searchsummaryBuildsTheSameRequestAsSummary() {
        // "searchsummary" is the prompt type of Fess core's AI summary (POST /api/v2/search/summary).
        for (final String model : new String[] { "gemini-2.5-flash", "gemini-3-flash-preview" }) {
            client.setTestModel(model);
            final LlmChatRequest summary = new LlmChatRequest().addUserMessage("Hello");
            client.applyPromptTypeParams(summary, "summary");
            final LlmChatRequest searchSummary = new LlmChatRequest().addUserMessage("Hello");
            client.applyPromptTypeParams(searchSummary, "searchsummary");
            assertEquals(Integer.valueOf(0), searchSummary.getThinkingBudget());
            assertEquals(client.buildRequestBody(summary), client.buildRequestBody(searchSummary));
        }
    }

    @Test
    public void test_applyDefaultParams_queryregeneration() {
        final LlmChatRequest request = new LlmChatRequest();
        client.testApplyDefaultParams(request, "queryregeneration");
        assertEquals(Double.valueOf(0.3), request.getTemperature());
        assertEquals(Integer.valueOf(256), request.getMaxTokens());
        assertEquals(Integer.valueOf(0), request.getThinkingBudget());
    }

    @Test
    public void test_applyDefaultParams_userSettingsPreserved() {
        final LlmChatRequest request = new LlmChatRequest();
        request.setTemperature(0.9);
        request.setMaxTokens(8192);
        request.setThinkingBudget(1000);
        client.testApplyDefaultParams(request, "intent");
        assertEquals(Double.valueOf(0.9), request.getTemperature());
        assertEquals(Integer.valueOf(8192), request.getMaxTokens());
        assertEquals(Integer.valueOf(1000), request.getThinkingBudget());
    }

    @Test
    public void test_applyDefaultParams_unknownType() {
        final LlmChatRequest request = new LlmChatRequest();
        client.testApplyDefaultParams(request, "unknown");
        assertNull(request.getTemperature());
        assertNull(request.getMaxTokens());
        assertNull(request.getThinkingBudget());
    }

    // --- Gemini 3 thinking-headroom tests ---
    //
    // Gemini 3.x always emits some thinking tokens (even at thinkingLevel=LOW), so the
    // visible-output budget alone is not enough: requests truncate with finishReason=
    // MAX_TOKENS. The defaults add GEMINI3_THINKING_HEADROOM (1024) on top of each
    // visible budget for Gemini 3.x models only; Gemini 2.x defaults are unchanged.

    @Test
    public void test_applyDefaultParams_gemini3_intent() {
        client.setTestModel("gemini-3-flash-preview");
        final LlmChatRequest request = new LlmChatRequest();
        client.testApplyDefaultParams(request, "intent");
        assertEquals(Double.valueOf(0.1), request.getTemperature());
        assertEquals(Integer.valueOf(512 + GeminiLlmClient.GEMINI3_THINKING_HEADROOM), request.getMaxTokens());
        assertEquals(Integer.valueOf(0), request.getThinkingBudget());
    }

    @Test
    public void test_applyDefaultParams_gemini3_evaluation() {
        client.setTestModel("gemini-3-flash-preview");
        final LlmChatRequest request = new LlmChatRequest();
        client.testApplyDefaultParams(request, "evaluation");
        assertEquals(Integer.valueOf(256 + GeminiLlmClient.GEMINI3_THINKING_HEADROOM), request.getMaxTokens());
    }

    @Test
    public void test_applyDefaultParams_gemini3_unclear() {
        client.setTestModel("gemini-3-flash-preview");
        final LlmChatRequest request = new LlmChatRequest();
        client.testApplyDefaultParams(request, "unclear");
        assertEquals(Integer.valueOf(512 + GeminiLlmClient.GEMINI3_THINKING_HEADROOM), request.getMaxTokens());
    }

    @Test
    public void test_applyDefaultParams_gemini3_noresults() {
        client.setTestModel("gemini-3-pro");
        final LlmChatRequest request = new LlmChatRequest();
        client.testApplyDefaultParams(request, "noresults");
        assertEquals(Integer.valueOf(512 + GeminiLlmClient.GEMINI3_THINKING_HEADROOM), request.getMaxTokens());
    }

    @Test
    public void test_applyDefaultParams_gemini3_docnotfound() {
        client.setTestModel("gemini-3.1-pro");
        final LlmChatRequest request = new LlmChatRequest();
        client.testApplyDefaultParams(request, "docnotfound");
        assertEquals(Integer.valueOf(512 + GeminiLlmClient.GEMINI3_THINKING_HEADROOM), request.getMaxTokens());
    }

    @Test
    public void test_applyDefaultParams_gemini3_direct() {
        client.setTestModel("gemini-3-flash-preview");
        final LlmChatRequest request = new LlmChatRequest();
        client.testApplyDefaultParams(request, "direct");
        assertEquals(Integer.valueOf(2048 + GeminiLlmClient.GEMINI3_THINKING_HEADROOM), request.getMaxTokens());
    }

    @Test
    public void test_applyDefaultParams_gemini3_faq() {
        client.setTestModel("gemini-3-flash-preview");
        final LlmChatRequest request = new LlmChatRequest();
        client.testApplyDefaultParams(request, "faq");
        assertEquals(Integer.valueOf(2048 + GeminiLlmClient.GEMINI3_THINKING_HEADROOM), request.getMaxTokens());
    }

    @Test
    public void test_applyDefaultParams_gemini3_answer() {
        client.setTestModel("gemini-3-flash-preview");
        final LlmChatRequest request = new LlmChatRequest();
        client.testApplyDefaultParams(request, "answer");
        assertEquals(Integer.valueOf(8192 + GeminiLlmClient.GEMINI3_THINKING_HEADROOM), request.getMaxTokens());
    }

    @Test
    public void test_applyDefaultParams_gemini3_summary() {
        client.setTestModel("gemini-3-flash-preview");
        final LlmChatRequest request = new LlmChatRequest();
        client.testApplyDefaultParams(request, "summary");
        assertEquals(Integer.valueOf(4096 + GeminiLlmClient.GEMINI3_THINKING_HEADROOM), request.getMaxTokens());
    }

    @Test
    public void test_applyDefaultParams_gemini3_queryregeneration() {
        client.setTestModel("gemini-3-flash-preview");
        final LlmChatRequest request = new LlmChatRequest();
        client.testApplyDefaultParams(request, "queryregeneration");
        assertEquals(Integer.valueOf(256 + GeminiLlmClient.GEMINI3_THINKING_HEADROOM), request.getMaxTokens());
    }

    @Test
    public void test_applyDefaultParams_gemini3_userMaxTokensPreserved() {
        client.setTestModel("gemini-3-flash-preview");
        final LlmChatRequest request = new LlmChatRequest();
        request.setMaxTokens(1234);
        client.testApplyDefaultParams(request, "intent");
        assertEquals(Integer.valueOf(1234), request.getMaxTokens());
    }

    @Test
    public void test_applyDefaultParams_requestModelOverridesConfig() {
        client.setTestModel("gemini-2.5-flash");
        final LlmChatRequest request = new LlmChatRequest();
        request.setModel("gemini-3-flash-preview");
        client.testApplyDefaultParams(request, "intent");
        assertEquals(Integer.valueOf(512 + GeminiLlmClient.GEMINI3_THINKING_HEADROOM), request.getMaxTokens());
    }

    @Test
    public void test_defaultMaxTokens_helper() {
        assertEquals(256, GeminiLlmClient.defaultMaxTokens(256, false));
        assertEquals(256 + GeminiLlmClient.GEMINI3_THINKING_HEADROOM, GeminiLlmClient.defaultMaxTokens(256, true));
        assertEquals(8192, GeminiLlmClient.defaultMaxTokens(8192, false));
        assertEquals(8192 + GeminiLlmClient.GEMINI3_THINKING_HEADROOM, GeminiLlmClient.defaultMaxTokens(8192, true));
    }

    // --- Budget method tests ---

    @Test
    public void test_getHistoryMaxChars_default() {
        assertEquals(10000, client.testGetHistoryMaxChars());
    }

    @Test
    public void test_getIntentHistoryMaxMessages_default() {
        assertEquals(10, client.testGetIntentHistoryMaxMessages());
    }

    @Test
    public void test_getHistoryAssistantMaxChars_default() {
        assertEquals(1000, client.testGetHistoryAssistantMaxChars());
    }

    /**
     * Testable subclass of GeminiLlmClient that allows setting configuration values
     * directly without depending on FessConfig.
     */
    private static class TestableGeminiLlmClient extends GeminiLlmClient {
        private String testApiKey = "";
        private String testApiUrl = "https://generativelanguage.googleapis.com/v1beta";
        private String testModel = "gemini-2.5-flash";
        private int testTimeout = 60000;
        private double testTemperature = 0.7;
        private int testMaxTokens = 4096;
        private long testRetryBaseDelayMs = 2000L;
        private int testRetryMaxAttempts = 3;
        private Long testRetryMaxDelayMs = null;
        private String testProxyHost = "";
        private Integer testProxyPort = null;
        private String testProxyUsername = "";
        private String testProxyPassword = "";
        private final Map<String, String> testConfigOverrides = new HashMap<>();

        void setTestConfig(final String suffixKey, final String value) {
            testConfigOverrides.put(suffixKey, value);
        }

        /**
         * Config seam for the capability overrides. Returns the supplied default directly
         * rather than delegating to {@code super}, so no test depends on a FessConfig
         * component being present in the container.
         */
        @Override
        protected String getConfigString(final String keySuffix, final String defaultValue) {
            final String v = testConfigOverrides.get(keySuffix);
            return v != null ? v : defaultValue;
        }

        public void setTestRetryBaseDelayMs(final long ms) {
            this.testRetryBaseDelayMs = ms;
        }

        public void setTestRetryMaxAttempts(final int n) {
            this.testRetryMaxAttempts = n;
        }

        public void setTestRetryMaxDelayMs(final long ms) {
            this.testRetryMaxDelayMs = ms;
        }

        @Override
        protected long getRetryMaxDelayMs() {
            return testRetryMaxDelayMs != null ? testRetryMaxDelayMs : super.getRetryMaxDelayMs();
        }

        @Override
        protected long getRetryBaseDelayMs() {
            return testRetryBaseDelayMs;
        }

        @Override
        protected int getRetryMaxAttempts() {
            return testRetryMaxAttempts;
        }

        void setTestApiKey(final String apiKey) {
            this.testApiKey = apiKey;
        }

        void setTestApiUrl(final String apiUrl) {
            this.testApiUrl = apiUrl;
        }

        void setTestModel(final String model) {
            this.testModel = model;
        }

        void setTestTimeout(final int timeout) {
            this.testTimeout = timeout;
        }

        void setTestTemperature(final double temperature) {
            this.testTemperature = temperature;
        }

        void setTestMaxTokens(final int maxTokens) {
            this.testMaxTokens = maxTokens;
        }

        void setTestProxyHost(final String proxyHost) {
            this.testProxyHost = proxyHost;
        }

        void setTestProxyPort(final Integer proxyPort) {
            this.testProxyPort = proxyPort;
        }

        void setTestProxyUsername(final String proxyUsername) {
            this.testProxyUsername = proxyUsername;
        }

        void setTestProxyPassword(final String proxyPassword) {
            this.testProxyPassword = proxyPassword;
        }

        @Override
        protected String getProxyHost() {
            return testProxyHost;
        }

        @Override
        protected Integer getProxyPort() {
            return testProxyPort;
        }

        @Override
        protected String getProxyUsername() {
            return testProxyUsername;
        }

        @Override
        protected String getProxyPassword() {
            return testProxyPassword;
        }

        @Override
        protected String getApiKey() {
            return testApiKey;
        }

        @Override
        protected String getApiUrl() {
            return testApiUrl;
        }

        @Override
        protected String getModel() {
            return testModel;
        }

        @Override
        protected int getTimeout() {
            return testTimeout;
        }

        protected double getTemperature() {
            return testTemperature;
        }

        protected int getMaxTokens() {
            return testMaxTokens;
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
        protected int getHistoryMaxChars() {
            return 10000;
        }

        @Override
        protected int getIntentHistoryMaxMessages() {
            return 10;
        }

        @Override
        protected int getIntentHistoryMaxChars() {
            return 5000;
        }

        @Override
        public int getHistoryAssistantMaxChars() {
            return 1000;
        }

        @Override
        public int getHistoryAssistantSummaryMaxChars() {
            return 1000;
        }

        void testApplyDefaultParams(final LlmChatRequest request, final String promptType) {
            applyDefaultParams(request, promptType);
        }

        public String testBuildApiUrl(final String model, final boolean stream) {
            return buildApiUrl(model, stream);
        }

        public String testMaskApiKeyInUrl(final String url) {
            return maskApiKeyInUrl(url);
        }

        public String testBuildRequestBodyForModel(final LlmChatRequest request, final String model) throws Exception {
            request.setModel(model);
            return objectMapper.writeValueAsString(buildRequestBody(request));
        }

        int testGetHistoryMaxChars() {
            return getHistoryMaxChars();
        }

        int testGetIntentHistoryMaxMessages() {
            return getIntentHistoryMaxMessages();
        }

        int testGetHistoryAssistantMaxChars() {
            return getHistoryAssistantMaxChars();
        }
    }
}
