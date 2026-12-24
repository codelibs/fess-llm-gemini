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

import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.atomic.AtomicInteger;

import org.codelibs.fess.llm.LlmException;
import org.codelibs.fess.llm.LlmStreamCallback;
import org.codelibs.fess.unit.UnitFessTestCase;
import org.junit.jupiter.api.Test;

public class GeminiLlmClientRetryTest extends UnitFessTestCase {

    @Test
    public void test_getRetryMaxAttempts_default() {
        assertEquals(3, new GeminiLlmClient().getRetryMaxAttempts());
    }

    /**
     * Verifies that {@link GeminiLlmClient#executeWithRetry} invokes
     * {@link LlmStreamCallback#onRetry} once between every pair of attempts (i.e. n-1
     * times for n attempts) and supplies the expected operation label, attempt
     * counters, and a non-null cause.
     */
    @Test
    public void test_executeWithRetry_invokesOnRetryBetweenAttempts() throws Exception {
        final GeminiLlmClient client = new GeminiLlmClient() {
            @Override
            protected int getRetryMaxAttempts() {
                return 3;
            }

            @Override
            protected long getRetryBaseDelayMs() {
                return 0L; // skip real backoff sleep
            }
        };

        final AtomicInteger retryCount = new AtomicInteger(0);
        final List<Integer> seenAttempts = new ArrayList<>();
        final List<Throwable> seenCauses = new ArrayList<>();
        final LlmStreamCallback cb = new LlmStreamCallback() {
            @Override
            public void onChunk(final String chunk, final boolean done) {
                // not used in this test
            }

            @Override
            public void onRetry(final String op, final int attempt, final int max, final long sleepMs, final Throwable cause) {
                retryCount.incrementAndGet();
                seenAttempts.add(attempt);
                seenCauses.add(cause);
                assertEquals("test", op);
                assertEquals(3, max);
                assertTrue("sleepMs should be >= 0", sleepMs >= 0);
                assertNotNull(cause);
            }
        };

        final AtomicInteger attempts = new AtomicInteger(0);
        try {
            client.executeWithRetry("test", () -> {
                attempts.incrementAndGet();
                throw new GeminiLlmClient.RetryableHttpException(500, "boom");
            }, cb);
            fail("expected LlmException after retries are exhausted");
        } catch (final LlmException expected) {
            assertTrue("message should mention retryable error: " + expected.getMessage(), expected.getMessage().contains("retryable"));
        }

        assertEquals("HTTP call should run exactly maxAttempts times", 3, attempts.get());
        assertEquals("onRetry fires between attempts (n-1 times)", 2, retryCount.get());
        assertEquals(List.of(1, 2), seenAttempts);
        for (final Throwable cause : seenCauses) {
            assertTrue("cause should be RetryableHttpException, got: " + cause, cause instanceof GeminiLlmClient.RetryableHttpException);
        }
    }

    /**
     * Verifies that the 2-arg overload of {@code executeWithRetry} (used by the
     * non-streaming {@code chat()} path) still works when no callback is supplied.
     */
    @Test
    public void test_executeWithRetry_nullCallback_doesNotThrow() throws Exception {
        final GeminiLlmClient client = new GeminiLlmClient() {
            @Override
            protected int getRetryMaxAttempts() {
                return 2;
            }

            @Override
            protected long getRetryBaseDelayMs() {
                return 0L;
            }
        };

        final AtomicInteger attempts = new AtomicInteger(0);
        try {
            client.executeWithRetry("chat", () -> {
                attempts.incrementAndGet();
                throw new GeminiLlmClient.RetryableHttpException(503, "unavailable");
            });
            fail("expected LlmException after retries are exhausted");
        } catch (final LlmException expected) {
            // ok
        }
        assertEquals(2, attempts.get());
    }

    /**
     * The exponential term {@code base * 2^(attempt-1)} grows without bound; each sleep must be
     * clamped to {@code getRetryMaxDelayMs()} so a throttled endpoint cannot hold an interactive
     * chat request for the whole doubling series. The sleep is observed through
     * {@link LlmStreamCallback#onRetry}, which receives the exact interval about to be slept.
     */
    @Test
    public void test_executeWithRetry_capsEveryBackoffAtMaxDelay() throws Exception {
        // base=3000ms: the uncapped delays are about 3 s, 6 s and 12 s (+/-600ms jitter), always
        // far above the 50ms cap, so the clamp is deterministic.
        for (final int status : new int[] { 429, 503 }) {
            final List<Long> sleeps = new ArrayList<>();
            runUntilExhausted(status, 4, 3000L, 50L, sleeps);
            assertEquals("status " + status, List.of(50L, 50L, 50L), sleeps);
        }
    }

    /**
     * The cap only lowers a sleep: a computed delay below it is left as computed, so the early
     * retries still back off on the usual schedule.
     */
    @Test
    public void test_executeWithRetry_capLargerThanDelayLeavesBackoffUnchanged() throws Exception {
        final List<Long> sleeps = new ArrayList<>();
        // base=100ms: attempt 1 sleeps 100ms +/-20ms, attempt 2 sleeps 200ms +/-20ms; both are
        // well below the 5000ms cap.
        runUntilExhausted(503, 3, 100L, 5000L, sleeps);
        assertEquals(2, sleeps.size());
        assertTrue("first sleep should stay near 100ms but was " + sleeps.get(0), sleeps.get(0) >= 80L && sleeps.get(0) <= 120L);
        assertTrue("second sleep should stay near 200ms but was " + sleeps.get(1), sleeps.get(1) >= 180L && sleeps.get(1) <= 220L);
    }

    /**
     * Runs a call that fails with the given retryable status on every attempt, collecting the
     * sleep intervals reported to the retry callback until the budget is exhausted.
     */
    private void runUntilExhausted(final int status, final int maxAttempts, final long baseDelayMs, final long maxDelayMs,
            final List<Long> sleeps) throws Exception {
        final GeminiLlmClient client = new GeminiLlmClient() {
            @Override
            protected int getRetryMaxAttempts() {
                return maxAttempts;
            }

            @Override
            protected long getRetryBaseDelayMs() {
                return baseDelayMs;
            }

            @Override
            protected long getRetryMaxDelayMs() {
                return maxDelayMs;
            }
        };
        final LlmStreamCallback cb = new LlmStreamCallback() {
            @Override
            public void onChunk(final String chunk, final boolean done) {
                // not used in this test
            }

            @Override
            public void onRetry(final String op, final int attempt, final int max, final long sleepMs, final Throwable cause) {
                sleeps.add(sleepMs);
            }
        };
        final AtomicInteger attempts = new AtomicInteger(0);
        try {
            client.executeWithRetry("test", () -> {
                attempts.incrementAndGet();
                throw new GeminiLlmClient.RetryableHttpException(status, "retry me");
            }, cb);
            fail("expected LlmException after retries are exhausted");
        } catch (final LlmException expected) {
            assertEquals(status == 429 ? LlmException.ERROR_RATE_LIMIT : LlmException.ERROR_SERVICE_UNAVAILABLE, expected.getErrorCode());
        }
        assertEquals(maxAttempts, attempts.get());
    }
}
