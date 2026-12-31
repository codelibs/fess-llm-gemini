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

import java.util.Map;

import org.codelibs.fess.llm.LlmChatRequest;
import org.codelibs.fess.unit.UnitFessTestCase;
import org.junit.jupiter.api.Test;

/**
 * Pins the {@code thinkingLevel} the plugin sends at a non-positive thinking budget for each model
 * id in the thinking-levels table of the official Gemini API docs
 * (https://ai.google.dev/gemini-api/docs/thinking): {@code MINIMAL} only where the table lists
 * {@code minimal}, otherwise {@code LOW}, which every listed text model accepts.
 *
 * <p>The unit tests here only pin the plugin's own mapping; they do not call the live API.
 *
 * <p>{@link #isUseOneTimeContainer()} is {@code true} because the override test plants a value that
 * the real {@code FessConfig} memoizes for the lifetime of the DI container.
 */
public class GeminiLlmClientThinkingLevelTest extends UnitFessTestCase {

    private static final String LEVEL_KEY = "fess.config.rag.llm.gemini.thinking.level.enabled";
    private static final String MINIMAL_KEY = "fess.config.rag.llm.gemini.thinking.minimal.enabled";

    @Override
    protected boolean isUseOneTimeContainer() {
        return true;
    }

    private String levelAtZeroBudget(final String model) {
        return new GeminiLlmClient().budgetToThinkingLevel(0, model);
    }

    @Test
    public void test_zeroBudget_modelsListingMinimalGetMinimal() {
        // Rows of the docs table that list "minimal", plus gemini-3-flash which predates the table.
        assertEquals("MINIMAL", levelAtZeroBudget("gemini-3.6-flash"));
        assertEquals("MINIMAL", levelAtZeroBudget("gemini-3.5-flash-lite"));
        assertEquals("MINIMAL", levelAtZeroBudget("gemini-3.1-flash-lite"));
        assertEquals("MINIMAL", levelAtZeroBudget("gemini-3-flash-preview"));
        assertEquals("MINIMAL", levelAtZeroBudget("gemini-3-flash"));
    }

    @Test
    public void test_zeroBudget_previewAndRevisionSuffixesKeepMinimal() {
        // Ids that already worked before the allowlist must keep working.
        assertEquals("MINIMAL", levelAtZeroBudget("gemini-3.1-flash-lite-preview"));
        assertEquals("MINIMAL", levelAtZeroBudget("gemini-3.6-flash-latest"));
        assertEquals("MINIMAL", levelAtZeroBudget("gemini-3.6-flash-001"));
    }

    @Test
    public void test_zeroBudget_caseAndRouteIdAreNormalized() {
        assertEquals("MINIMAL", levelAtZeroBudget("GEMINI-3.6-FLASH"));
        // A route id is not a Gemini 3 name until thinking.level.enabled is forced, but the list
        // lookup itself looks at the last path segment.
        assertTrue(GeminiLlmClient.listsMinimalThinking("models/gemini-3.5-flash-lite"));
        assertTrue(GeminiLlmClient.listsMinimalThinking("publishers/google/models/gemini-3-flash"));
        assertFalse(GeminiLlmClient.listsMinimalThinking("models/gemini-3.8-flash"));
        assertFalse(GeminiLlmClient.listsMinimalThinking("gemini-3.6-flash/extra"));
        assertFalse(GeminiLlmClient.listsMinimalThinking(null));
        assertFalse(GeminiLlmClient.listsMinimalThinking("  "));
    }

    @Test
    public void test_zeroBudget_routeIdWithForcedThinkingLevelFollowsTheList() {
        System.setProperty(LEVEL_KEY, "true");
        try {
            final GeminiLlmClient client = new GeminiLlmClient();
            assertEquals("MINIMAL", client.budgetToThinkingLevel(0, "publishers/google/models/gemini-3.6-flash"));
            assertEquals("LOW", client.budgetToThinkingLevel(0, "publishers/google/models/gemini-3.8-flash"));
        } finally {
            System.clearProperty(LEVEL_KEY);
        }
    }

    @Test
    public void test_zeroBudget_flashWithoutMinimalInTheDocsGetsLow() {
        // The docs: "Not supported on Gemini 4 models or gemini-3.8-flash".
        assertEquals("LOW", levelAtZeroBudget("gemini-3.8-flash"));
        assertEquals("LOW", levelAtZeroBudget("Gemini-3.8-Flash"));
    }

    @Test
    public void test_zeroBudget_proModelsGetLow() {
        assertEquals("LOW", levelAtZeroBudget("gemini-3.1-pro-preview"));
        assertEquals("LOW", levelAtZeroBudget("gemini-3-pro-preview"));
        assertEquals("LOW", levelAtZeroBudget("gemini-3.1-pro"));
    }

    @Test
    public void test_zeroBudget_unknownGemini3IdGetsLowNotMinimal() {
        // Not in the docs table, so MINIMAL is not known to be accepted; LOW is accepted everywhere.
        assertEquals("LOW", levelAtZeroBudget("gemini-3.7-flash"));
        assertEquals("LOW", levelAtZeroBudget("gemini-3.9-flash-lite"));
        assertEquals("LOW", levelAtZeroBudget("gemini-3.6-flash-lite"));
        assertEquals("LOW", levelAtZeroBudget("gemini-3-flash-image"));
        assertEquals("LOW", levelAtZeroBudget("gemini-3.6-flashy"));
    }

    @Test
    public void test_supportsMinimal_falseForNonGemini3AndBlankIds() {
        // usesThinkingLevel is not forced here, so non-Gemini-3 ids never reach the minimal list.
        final GeminiLlmClient client = new GeminiLlmClient();
        assertFalse(client.supportsMinimalThinking("gemini-4-neon"));
        assertFalse(client.supportsMinimalThinking("gemini-2.5-flash"));
        assertFalse(client.supportsMinimalThinking(null));
        assertFalse(client.supportsMinimalThinking(""));
    }

    @Test
    public void test_positiveBudgetsAreModelIndependent() {
        final GeminiLlmClient client = new GeminiLlmClient();
        assertEquals("MEDIUM", client.budgetToThinkingLevel(2048, "gemini-3.8-flash"));
        assertEquals("HIGH", client.budgetToThinkingLevel(8192, "gemini-3.8-flash"));
    }

    @Test
    public void test_requestBody_gemini38FlashSendsLowAndNoBudget() {
        final LlmChatRequest request = new LlmChatRequest().setModel("gemini-3.8-flash").setThinkingBudget(0).addUserMessage("hi");
        final Map<String, Object> thinking = thinkingConfig(new GeminiLlmClient().buildRequestBody(request));
        assertEquals("LOW", thinking.get("thinkingLevel"));
        assertFalse(thinking.containsKey("thinkingBudget"));
    }

    @Test
    public void test_requestBody_gemini36FlashSendsMinimal() {
        final LlmChatRequest request = new LlmChatRequest().setModel("gemini-3.6-flash").setThinkingBudget(0).addUserMessage("hi");
        assertEquals("MINIMAL", thinkingConfig(new GeminiLlmClient().buildRequestBody(request)).get("thinkingLevel"));
    }

    @Test
    public void test_requestBody_gemini25KeepsThinkingBudget() {
        final LlmChatRequest request = new LlmChatRequest().setModel("gemini-2.5-flash-lite").setThinkingBudget(0).addUserMessage("hi");
        final Map<String, Object> thinking = thinkingConfig(new GeminiLlmClient().buildRequestBody(request));
        assertEquals(0, thinking.get("thinkingBudget"));
        assertFalse(thinking.containsKey("thinkingLevel"));
    }

    @Test
    public void test_overrideKey_forcesMinimalOnAnUnlistedModel() {
        System.setProperty(MINIMAL_KEY, "true");
        try {
            final GeminiLlmClient client = new GeminiLlmClient();
            assertEquals("MINIMAL", client.budgetToThinkingLevel(0, "gemini-3.7-flash"));
            final LlmChatRequest request = new LlmChatRequest().setModel("gemini-3.7-flash").setThinkingBudget(0).addUserMessage("hi");
            assertEquals("MINIMAL", thinkingConfig(client.buildRequestBody(request)).get("thinkingLevel"));
        } finally {
            System.clearProperty(MINIMAL_KEY);
        }
    }

    @Test
    public void test_overrideKey_forcesLowOnAListedModel() {
        System.setProperty(MINIMAL_KEY, "false");
        try {
            assertEquals("LOW", new GeminiLlmClient().budgetToThinkingLevel(0, "gemini-3.6-flash"));
        } finally {
            System.clearProperty(MINIMAL_KEY);
        }
    }

    @SuppressWarnings("unchecked")
    private static Map<String, Object> thinkingConfig(final Map<String, Object> body) {
        return (Map<String, Object>) ((Map<String, Object>) body.get("generationConfig")).get("thinkingConfig");
    }
}
