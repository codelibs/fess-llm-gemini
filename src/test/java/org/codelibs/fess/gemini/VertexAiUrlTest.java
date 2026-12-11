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
package org.codelibs.fess.gemini;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import org.junit.jupiter.api.Test;

public class VertexAiUrlTest {

    @Test
    public void test_host_global() {
        assertEquals("aiplatform.googleapis.com", VertexAiUrl.host("global"));
    }

    @Test
    public void test_host_multiRegional() {
        assertEquals("aiplatform.us.rep.googleapis.com", VertexAiUrl.host("us"));
        assertEquals("aiplatform.eu.rep.googleapis.com", VertexAiUrl.host("eu"));
    }

    @Test
    public void test_host_regional() {
        assertEquals("us-central1-aiplatform.googleapis.com", VertexAiUrl.host("us-central1"));
        assertEquals("asia-northeast1-aiplatform.googleapis.com", VertexAiUrl.host("asia-northeast1"));
    }

    @Test
    public void test_defaultBaseUrl() {
        assertEquals("https://aiplatform.googleapis.com/v1", VertexAiUrl.defaultBaseUrl("global"));
        assertEquals("https://europe-west4-aiplatform.googleapis.com/v1", VertexAiUrl.defaultBaseUrl("europe-west4"));
    }

    @Test
    public void test_modelPath_bareId() {
        assertEquals("projects/p/locations/global/publishers/google/models/gemini-3.5-flash-lite",
                VertexAiUrl.modelPath("p", "global", "gemini-3.5-flash-lite"));
    }

    @Test
    public void test_modelPath_publisherAndModel() {
        assertEquals("projects/p/locations/us-central1/publishers/anthropic/models/claude-x",
                VertexAiUrl.modelPath("p", "us-central1", "anthropic/claude-x"));
    }

    @Test
    public void test_modelPath_relativeRouteIds() {
        assertEquals("projects/p/locations/l/publishers/google/models/gemini-2.5-flash",
                VertexAiUrl.modelPath("p", "l", "publishers/google/models/gemini-2.5-flash"));
        assertEquals("projects/p/locations/l/models/my-model", VertexAiUrl.modelPath("p", "l", "models/my-model"));
        assertEquals("projects/p/locations/l/endpoints/123", VertexAiUrl.modelPath("p", "l", "endpoints/123"));
    }

    @Test
    public void test_modelPath_fullResourceNameIsUsedAsIs() {
        assertEquals("projects/other/locations/europe-west4/publishers/google/models/m",
                VertexAiUrl.modelPath("p", "l", "projects/other/locations/europe-west4/publishers/google/models/m"));
    }

    @Test
    public void test_modelPath_rejectsPathTricks() {
        for (final String bad : new String[] { "", " ", "a/../b", "m?x=1", "m&x", "m#f", "m n", "m\\n" }) {
            assertThrows(IllegalArgumentException.class, () -> VertexAiUrl.modelPath("p", "l", bad), bad);
        }
        assertThrows(IllegalArgumentException.class, () -> VertexAiUrl.modelPath("p", "l", null));
    }

    @Test
    public void test_endpoint_generateContent() {
        assertEquals("https://aiplatform.googleapis.com/v1/projects/p/locations/global/publishers/google/models/m:generateContent",
                VertexAiUrl.endpoint("https://aiplatform.googleapis.com/v1", "p", "global", "m", false));
    }

    @Test
    public void test_endpoint_streamUsesSse() {
        assertEquals(
                "https://aiplatform.googleapis.com/v1/projects/p/locations/global/publishers/google/models/m:streamGenerateContent?alt=sse",
                VertexAiUrl.endpoint("https://aiplatform.googleapis.com/v1/", "p", "global", "m", true));
    }

    @Test
    public void test_endpoint_keepsQueryOfTheBaseUrl() {
        assertEquals("https://gw.example.com/v1/projects/p/locations/l/publishers/google/models/m:generateContent?x=1",
                VertexAiUrl.endpoint("https://gw.example.com/v1?x=1", "p", "l", "m", false));
        assertEquals("https://gw.example.com/v1/projects/p/locations/l/publishers/google/models/m:streamGenerateContent?x=1&alt=sse",
                VertexAiUrl.endpoint("https://gw.example.com/v1?x=1", "p", "l", "m", true));
    }

    @Test
    public void test_validation() {
        assertTrue(VertexAiUrl.isValidLocation("global"));
        assertTrue(VertexAiUrl.isValidLocation("us-central1"));
        assertFalse(VertexAiUrl.isValidLocation("Us"));
        assertFalse(VertexAiUrl.isValidLocation("a/b"));
        assertFalse(VertexAiUrl.isValidLocation("evil.example.com#"));
        assertFalse(VertexAiUrl.isValidLocation(""));
        assertFalse(VertexAiUrl.isValidLocation(null));
        assertTrue(VertexAiUrl.isValidProject("my-project-123"));
        assertTrue(VertexAiUrl.isValidProject("123456789012"));
        assertTrue(VertexAiUrl.isValidProject("example.com:my-project"));
        assertFalse(VertexAiUrl.isValidProject("a/b"));
        assertFalse(VertexAiUrl.isValidProject("a b"));
        assertFalse(VertexAiUrl.isValidProject(null));
    }
}
