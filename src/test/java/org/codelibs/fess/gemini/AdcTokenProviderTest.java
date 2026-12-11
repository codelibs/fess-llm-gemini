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
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.io.IOException;
import java.net.InetAddress;
import java.net.ServerSocket;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.KeyPair;
import java.security.KeyPairGenerator;
import java.security.Signature;
import java.time.Clock;
import java.time.Instant;
import java.time.ZoneId;
import java.util.ArrayList;
import java.util.Base64;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicLong;

import org.apache.hc.client5.http.config.RequestConfig;
import org.apache.hc.client5.http.impl.classic.CloseableHttpClient;
import org.apache.hc.client5.http.impl.classic.HttpClients;
import org.apache.hc.core5.util.Timeout;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import okhttp3.mockwebserver.MockResponse;
import okhttp3.mockwebserver.MockWebServer;
import okhttp3.mockwebserver.RecordedRequest;
import tools.jackson.databind.JsonNode;
import tools.jackson.databind.ObjectMapper;

/**
 * Tests {@link AdcTokenProvider} against in-process servers standing in for the Google token endpoint
 * and the metadata server. Nothing here talks to Google.
 */
public class AdcTokenProviderTest {

    private static final ObjectMapper MAPPER = new ObjectMapper();
    private static final String SECRET_MARKER = "SECRET-MARKER-7f3a";

    private static KeyPair keyPair;

    @TempDir
    Path tmp;

    private MockWebServer tokenServer;
    private CloseableHttpClient http;
    private final Map<String, String> env = new HashMap<>();
    private final MutableClock clock = new MutableClock();
    private String configuredFile = "";

    @BeforeAll
    static void generateKey() throws Exception {
        final KeyPairGenerator generator = KeyPairGenerator.getInstance("RSA");
        generator.initialize(2048);
        keyPair = generator.generateKeyPair();
    }

    @BeforeEach
    void setUp() throws IOException {
        tokenServer = new MockWebServer();
        tokenServer.start();
        // Built like the plugin's own client (no automatic retries) with a bound so a missing mock response fails instead of hanging.
        http = HttpClients.custom()
                .setDefaultRequestConfig(RequestConfig.custom().setResponseTimeout(Timeout.ofSeconds(10)).build())
                .disableAutomaticRetries()
                .build();
        // Keep the real environment and the real home directory out of every test.
        env.put(AdcTokenProvider.CLOUDSDK_CONFIG_ENV, tmp.resolve("no-gcloud-config").toString());
        env.put(AdcTokenProvider.METADATA_HOST_ENV, "127.0.0.1:1");
    }

    @AfterEach
    void tearDown() throws IOException {
        http.close();
        tokenServer.shutdown();
    }

    private AdcTokenProvider provider() {
        return provider(500);
    }

    private AdcTokenProvider provider(final int metadataTimeoutMs) {
        return new AdcTokenProvider(() -> http, () -> configuredFile, env::get, clock, metadataTimeoutMs);
    }

    private String tokenUri() {
        return tokenServer.url("/token").toString();
    }

    private static String tokenResponse(final String token, final long expiresIn) {
        return "{\"access_token\":\"" + token + "\",\"expires_in\":" + expiresIn + ",\"token_type\":\"Bearer\"}";
    }

    private static String pem(final byte[] pkcs8) {
        final String body = Base64.getMimeEncoder(64, "\n".getBytes(StandardCharsets.US_ASCII)).encodeToString(pkcs8);
        return "-----BEGIN PRIVATE KEY-----\n" + body + "\n-----END PRIVATE KEY-----\n";
    }

    private Path writeServiceAccount(final String name, final String projectId, final String quotaProject) throws IOException {
        final Map<String, Object> json = new java.util.LinkedHashMap<>();
        json.put("type", "service_account");
        json.put("project_id", projectId);
        json.put("private_key_id", "key-id-1");
        json.put("private_key", pem(keyPair.getPrivate().getEncoded()));
        json.put("client_email", "fess@example-project.iam.gserviceaccount.com");
        json.put("token_uri", tokenUri());
        if (quotaProject != null) {
            json.put("quota_project_id", quotaProject);
        }
        return write(name, MAPPER.writeValueAsString(json));
    }

    private Path writeAuthorizedUser(final String name, final String quotaProject) throws IOException {
        final Map<String, Object> json = new java.util.LinkedHashMap<>();
        json.put("type", "authorized_user");
        json.put("client_id", "client-id-1.apps.googleusercontent.com");
        json.put("client_secret", "client-" + SECRET_MARKER);
        json.put("refresh_token", "refresh-" + SECRET_MARKER);
        json.put("token_uri", tokenUri());
        if (quotaProject != null) {
            json.put("quota_project_id", quotaProject);
        }
        return write(name, MAPPER.writeValueAsString(json));
    }

    private Path write(final String name, final String content) throws IOException {
        final Path file = tmp.resolve(name);
        Files.createDirectories(file.getParent());
        Files.writeString(file, content, StandardCharsets.UTF_8);
        return file;
    }

    private static Map<String, String> form(final RecordedRequest request) {
        final Map<String, String> result = new HashMap<>();
        for (final String pair : request.getBody().readUtf8().split("&")) {
            final int eq = pair.indexOf('=');
            result.put(java.net.URLDecoder.decode(pair.substring(0, eq), StandardCharsets.UTF_8),
                    java.net.URLDecoder.decode(pair.substring(eq + 1), StandardCharsets.UTF_8));
        }
        return result;
    }

    private static JsonNode jwtPart(final String part) throws IOException {
        return MAPPER.readTree(new String(Base64.getUrlDecoder().decode(part), StandardCharsets.UTF_8));
    }

    // --- service account ---

    @Test
    public void test_serviceAccount_signedJwtBearerGrant() throws Exception {
        configuredFile = writeServiceAccount("sa.json", "example-project", null).toString();
        tokenServer.enqueue(new MockResponse().setBody(tokenResponse("ya29.SA-1", 3600)));

        final AdcAccessToken token = provider().getAccessToken();

        assertEquals("ya29.SA-1", token.value());
        final RecordedRequest request = tokenServer.takeRequest();
        assertEquals("POST", request.getMethod());
        assertEquals("/token", request.getPath());
        assertTrue(request.getHeader("Content-Type").startsWith("application/x-www-form-urlencoded"));
        final Map<String, String> form = form(request);
        assertEquals("urn:ietf:params:oauth:grant-type:jwt-bearer", form.get("grant_type"));

        final String[] jwt = form.get("assertion").split("\\.");
        assertEquals(3, jwt.length);
        final JsonNode header = jwtPart(jwt[0]);
        assertEquals("RS256", header.path("alg").asText());
        assertEquals("JWT", header.path("typ").asText());
        assertEquals("key-id-1", header.path("kid").asText());
        final JsonNode claims = jwtPart(jwt[1]);
        assertEquals("fess@example-project.iam.gserviceaccount.com", claims.path("iss").asText());
        assertEquals("https://www.googleapis.com/auth/cloud-platform", claims.path("scope").asText());
        assertEquals(tokenUri(), claims.path("aud").asText());
        assertEquals(clock.millis() / 1000L, claims.path("iat").asLong());
        assertEquals(claims.path("iat").asLong() + 3600L, claims.path("exp").asLong());

        final Signature verifier = Signature.getInstance("SHA256withRSA");
        verifier.initVerify(keyPair.getPublic());
        verifier.update((jwt[0] + "." + jwt[1]).getBytes(StandardCharsets.US_ASCII));
        assertTrue(verifier.verify(Base64.getUrlDecoder().decode(jwt[2])), "JWT signature must verify with the matching public key");
    }

    @Test
    public void test_serviceAccount_projectAndQuotaProjectFromFile() throws Exception {
        configuredFile = writeServiceAccount("sa.json", "example-project", "billing-project").toString();
        tokenServer.enqueue(new MockResponse().setBody(tokenResponse("ya29.SA-1", 3600)));

        final AdcTokenProvider provider = provider();

        assertEquals("example-project", provider.getProjectId());
        assertEquals("billing-project", provider.getAccessToken().quotaProjectId());
    }

    // --- authorized user ---

    @Test
    public void test_authorizedUser_refreshTokenGrant() throws Exception {
        configuredFile = writeAuthorizedUser("user.json", "quota-project").toString();
        tokenServer.enqueue(new MockResponse().setBody(tokenResponse("ya29.USER-1", 3599)));

        final AdcAccessToken token = provider().getAccessToken();

        assertEquals("ya29.USER-1", token.value());
        assertEquals("quota-project", token.quotaProjectId());
        final Map<String, String> form = form(tokenServer.takeRequest());
        assertEquals("refresh_token", form.get("grant_type"));
        assertEquals("client-id-1.apps.googleusercontent.com", form.get("client_id"));
        assertEquals("client-" + SECRET_MARKER, form.get("client_secret"));
        assertEquals("refresh-" + SECRET_MARKER, form.get("refresh_token"));
    }

    @Test
    public void test_authorizedUser_quotaProjectIsTheProject() throws Exception {
        configuredFile = writeAuthorizedUser("user.json", "quota-project").toString();
        assertEquals("quota-project", provider().getProjectId());
    }

    @Test
    public void test_authorizedUser_withoutProject() throws Exception {
        configuredFile = writeAuthorizedUser("user.json", null).toString();
        assertNull(provider().getProjectId());
    }

    // --- discovery order ---

    @Test
    public void test_discovery_environmentVariable() throws Exception {
        env.put(AdcTokenProvider.CREDENTIALS_ENV, writeAuthorizedUser("env-user.json", null).toString());
        tokenServer.enqueue(new MockResponse().setBody(tokenResponse("ya29.ENV", 3600)));

        assertEquals("ya29.ENV", provider().getAccessToken().value());
    }

    @Test
    public void test_discovery_configuredFileWinsOverEnvironment() throws Exception {
        configuredFile = writeAuthorizedUser("configured.json", null).toString();
        env.put(AdcTokenProvider.CREDENTIALS_ENV, tmp.resolve("does-not-exist.json").toString());
        tokenServer.enqueue(new MockResponse().setBody(tokenResponse("ya29.CONFIGURED", 3600)));

        assertEquals("ya29.CONFIGURED", provider().getAccessToken().value());
    }

    @Test
    public void test_discovery_wellKnownGcloudFile() throws Exception {
        final Path dir = tmp.resolve("gcloud-config");
        env.put(AdcTokenProvider.CLOUDSDK_CONFIG_ENV, dir.toString());
        final Path source = writeAuthorizedUser("tmp-user.json", null);
        Files.createDirectories(dir);
        Files.copy(source, dir.resolve("application_default_credentials.json"));
        tokenServer.enqueue(new MockResponse().setBody(tokenResponse("ya29.GCLOUD", 3600)));

        assertEquals("ya29.GCLOUD", provider().getAccessToken().value());
    }

    @Test
    public void test_discovery_namedFileThatIsMissingDoesNotFallThrough() throws Exception {
        final Path dir = tmp.resolve("gcloud-config");
        env.put(AdcTokenProvider.CLOUDSDK_CONFIG_ENV, dir.toString());
        Files.createDirectories(dir);
        Files.copy(writeAuthorizedUser("tmp-user.json", null), dir.resolve("application_default_credentials.json"));
        env.put(AdcTokenProvider.CREDENTIALS_ENV, tmp.resolve("missing.json").toString());

        final GoogleAuthException e = assertThrows(GoogleAuthException.class, () -> provider().getAccessToken());

        assertTrue(e.isAuthFailure());
        assertTrue(e.getMessage().contains("missing.json"));
        assertEquals(0, tokenServer.getRequestCount());
    }

    // --- metadata server ---

    @Test
    public void test_metadataServer_tokenAndProject() throws Exception {
        env.put(AdcTokenProvider.METADATA_HOST_ENV, tokenServer.getHostName() + ":" + tokenServer.getPort());
        tokenServer.enqueue(new MockResponse().setBody(tokenResponse("ya29.META", 1800)));
        tokenServer.enqueue(new MockResponse().setBody("metadata-project\n"));

        final AdcTokenProvider provider = provider();
        assertEquals("ya29.META", provider.getAccessToken().value());
        assertEquals("metadata-project", provider.getProjectId());
        assertEquals("metadata-project", provider.getProjectId());

        final RecordedRequest tokenRequest = tokenServer.takeRequest();
        assertEquals("GET", tokenRequest.getMethod());
        assertEquals("/computeMetadata/v1/instance/service-accounts/default/token", tokenRequest.getPath());
        assertEquals("Google", tokenRequest.getHeader("Metadata-Flavor"));
        final RecordedRequest projectRequest = tokenServer.takeRequest();
        assertEquals("/computeMetadata/v1/project/project-id", projectRequest.getPath());
        assertEquals(2, tokenServer.getRequestCount(), "the project id is looked up once");
    }

    @Test
    public void test_metadataServer_unreachableMeansNoCredentials() {
        // GCE_METADATA_HOST points at a closed port.
        final GoogleAuthException e = assertThrows(GoogleAuthException.class, () -> provider().getAccessToken());

        assertTrue(e.isAuthFailure());
        assertTrue(e.getMessage().startsWith("No Google Application Default Credentials were found."), e.getMessage());
    }

    @Test
    public void test_probe_metadataServerPresent() throws Exception {
        env.put(AdcTokenProvider.METADATA_HOST_ENV, tokenServer.getHostName() + ":" + tokenServer.getPort());
        tokenServer.enqueue(new MockResponse().addHeader("Metadata-Flavor", "Google").setBody("computeMetadata/\n"));

        assertTrue(provider().isCredentialSourceAvailable());
        assertEquals("Google", tokenServer.takeRequest().getHeader("Metadata-Flavor"));
    }

    @Test
    public void test_probe_aServerThatIsNotAMetadataServer() {
        env.put(AdcTokenProvider.METADATA_HOST_ENV, tokenServer.getHostName() + ":" + tokenServer.getPort());
        tokenServer.enqueue(new MockResponse().setBody("hello"));

        assertFalse(provider().isCredentialSourceAvailable());
    }

    @Test
    public void test_probe_isBoundedByItsOwnShortTimeout() throws Exception {
        // A server that accepts the connection and never answers: with the 60 s timeout of the plugin's HTTP client the probe
        // would stall; it must give up after its own short timeout, and must not try again within the negative-cache window.
        try (ServerSocket silent = new ServerSocket(0, 5, InetAddress.getLoopbackAddress())) {
            env.put(AdcTokenProvider.METADATA_HOST_ENV, "127.0.0.1:" + silent.getLocalPort());
            final AdcTokenProvider provider = provider(300);

            final long start = System.nanoTime();
            assertFalse(provider.isCredentialSourceAvailable());
            final long elapsedMs = TimeUnit.NANOSECONDS.toMillis(System.nanoTime() - start);
            assertTrue(elapsedMs < 3000, "probe took " + elapsedMs + " ms");

            final long again = System.nanoTime();
            assertFalse(provider.isCredentialSourceAvailable());
            assertTrue(TimeUnit.NANOSECONDS.toMillis(System.nanoTime() - again) < 100, "the failure is cached");

            clock.advance(31_000);
            final long retry = System.nanoTime();
            assertFalse(provider.isCredentialSourceAvailable());
            assertTrue(TimeUnit.NANOSECONDS.toMillis(System.nanoTime() - retry) >= 250, "after the window the probe runs again");
        }
    }

    @Test
    public void test_availability_fileIsCheckedLocallyWithoutAnyRequest() throws Exception {
        configuredFile = writeServiceAccount("sa.json", "p", null).toString();

        assertTrue(provider().isCredentialSourceAvailable());
        assertEquals(0, tokenServer.getRequestCount());
    }

    @Test
    public void test_availability_brokenFileIsUnavailable() throws Exception {
        configuredFile = write("broken.json", "{").toString();

        assertFalse(provider().isCredentialSourceAvailable());
    }

    // --- caching and refresh ---

    @Test
    public void test_cache_tokenIsReusedUntilShortlyBeforeExpiry() throws Exception {
        configuredFile = writeAuthorizedUser("user.json", null).toString();
        tokenServer.enqueue(new MockResponse().setBody(tokenResponse("ya29.A", 3600)));
        tokenServer.enqueue(new MockResponse().setBody(tokenResponse("ya29.B", 3600)));
        final AdcTokenProvider provider = provider();

        assertEquals("ya29.A", provider.getAccessToken().value());
        clock.advance(3600_000L - 300_000L - 1);
        assertEquals("ya29.A", provider.getAccessToken().value());
        assertEquals(1, tokenServer.getRequestCount());

        clock.advance(2);
        assertEquals("ya29.B", provider.getAccessToken().value());
        assertEquals(2, tokenServer.getRequestCount());
    }

    @Test
    public void test_cache_shortLivedTokenIsRenewedAtHalfItsLifetime() throws Exception {
        configuredFile = writeAuthorizedUser("user.json", null).toString();
        tokenServer.enqueue(new MockResponse().setBody(tokenResponse("ya29.A", 100)));
        tokenServer.enqueue(new MockResponse().setBody(tokenResponse("ya29.B", 100)));
        final AdcTokenProvider provider = provider();

        assertEquals("ya29.A", provider.getAccessToken().value());
        clock.advance(49_000);
        assertEquals("ya29.A", provider.getAccessToken().value());
        clock.advance(2_000);
        assertEquals("ya29.B", provider.getAccessToken().value());
    }

    @Test
    public void test_cache_invalidateForcesANewToken() throws Exception {
        configuredFile = writeAuthorizedUser("user.json", null).toString();
        tokenServer.enqueue(new MockResponse().setBody(tokenResponse("ya29.A", 3600)));
        tokenServer.enqueue(new MockResponse().setBody(tokenResponse("ya29.B", 3600)));
        final AdcTokenProvider provider = provider();

        assertEquals("ya29.A", provider.getAccessToken().value());
        provider.invalidate();
        assertEquals("ya29.B", provider.getAccessToken().value());
    }

    @Test
    public void test_cache_failedRenewalKeepsServingAStillValidToken() throws Exception {
        configuredFile = writeAuthorizedUser("user.json", null).toString();
        tokenServer.enqueue(new MockResponse().setBody(tokenResponse("ya29.A", 3600)));
        tokenServer.enqueue(new MockResponse().setResponseCode(503).setBody("unavailable"));
        final AdcTokenProvider provider = provider();
        assertEquals("ya29.A", provider.getAccessToken().value());

        clock.advance(3600_000L - 200_000L); // inside the renewal margin, not yet expired
        assertEquals("ya29.A", provider.getAccessToken().value());

        clock.advance(300_000L); // really expired
        tokenServer.enqueue(new MockResponse().setResponseCode(503).setBody("unavailable"));
        assertThrows(GoogleAuthException.class, () -> provider.getAccessToken());
    }

    @Test
    public void test_cache_concurrentCallersShareOneRefresh() throws Exception {
        configuredFile = writeAuthorizedUser("user.json", null).toString();
        tokenServer.enqueue(new MockResponse().setBody(tokenResponse("ya29.ONCE", 3600)).setBodyDelay(300, TimeUnit.MILLISECONDS));
        final AdcTokenProvider provider = provider();
        final int threads = 8;
        final ExecutorService pool = Executors.newFixedThreadPool(threads);
        try {
            final CountDownLatch start = new CountDownLatch(1);
            final List<Future<String>> results = new ArrayList<>();
            for (int i = 0; i < threads; i++) {
                results.add(pool.submit(() -> {
                    start.await();
                    return provider.getAccessToken().value();
                }));
            }
            start.countDown();
            for (final Future<String> result : results) {
                assertEquals("ya29.ONCE", result.get(10, TimeUnit.SECONDS));
            }
            assertEquals(1, tokenServer.getRequestCount());
        } finally {
            pool.shutdownNow();
        }
    }

    // --- failures never carry secrets ---

    @Test
    public void test_error_rejectedGrantIsAnAuthFailureWithGooglesErrorCode() throws Exception {
        configuredFile = writeAuthorizedUser("user.json", null).toString();
        tokenServer.enqueue(new MockResponse().setResponseCode(400)
                .setBody("{\"error\":\"invalid_grant\",\"error_description\":\"Token has been expired or revoked.\"}"));

        final GoogleAuthException e = assertThrows(GoogleAuthException.class, () -> provider().getAccessToken());

        assertTrue(e.isAuthFailure());
        assertTrue(e.getMessage().contains("HTTP 400 invalid_grant (Token has been expired or revoked.)"), e.getMessage());
        assertTrue(e.getMessage().contains("gcloud auth application-default login"));
        assertNoSecret(e);
    }

    @Test
    public void test_error_serverErrorIsNotAnAuthFailure() throws Exception {
        configuredFile = writeServiceAccount("sa.json", "p", null).toString();
        tokenServer.enqueue(new MockResponse().setResponseCode(503).setBody("busy"));

        final GoogleAuthException e = assertThrows(GoogleAuthException.class, () -> provider().getAccessToken());

        assertFalse(e.isAuthFailure());
        assertTrue(e.getMessage().contains("HTTP 503"));
        assertNoSecret(e);
    }

    @Test
    public void test_error_unreachableTokenEndpointIsNotAnAuthFailure() throws Exception {
        configuredFile = writeAuthorizedUser("user.json", null).toString();
        tokenServer.shutdown();

        final GoogleAuthException e = assertThrows(GoogleAuthException.class, () -> provider().getAccessToken());

        assertFalse(e.isAuthFailure());
        assertNoSecret(e);
    }

    @Test
    public void test_error_responseWithoutAccessToken() throws Exception {
        configuredFile = writeAuthorizedUser("user.json", null).toString();
        tokenServer.enqueue(new MockResponse().setBody("{\"token_type\":\"Bearer\"}"));

        final GoogleAuthException e = assertThrows(GoogleAuthException.class, () -> provider().getAccessToken());

        assertFalse(e.isAuthFailure());
        assertNoSecret(e);
    }

    @Test
    public void test_error_malformedJsonFileDoesNotQuoteItsContent() throws Exception {
        configuredFile =
                write("broken.json", "{\"type\":\"service_account\",\"private_key\":\"" + SECRET_MARKER + " not closed").toString();

        final GoogleAuthException e = assertThrows(GoogleAuthException.class, () -> provider().getAccessToken());

        assertTrue(e.isAuthFailure());
        assertNull(e.getCause(), "a parse failure must not be chained: its message quotes the input");
        assertNoSecret(e);
    }

    @Test
    public void test_error_garbagePrivateKeyDoesNotLeakKeyMaterial() throws Exception {
        final String json =
                MAPPER.writeValueAsString(Map.of("type", "service_account", "client_email", "a@b.iam.gserviceaccount.com", "private_key",
                        "-----BEGIN PRIVATE KEY-----\n" + SECRET_MARKER + "AAAA\n-----END PRIVATE KEY-----\n", "token_uri", tokenUri()));
        configuredFile = write("garbage-key.json", json).toString();

        final GoogleAuthException e = assertThrows(GoogleAuthException.class, () -> provider().getAccessToken());

        assertTrue(e.isAuthFailure());
        assertNoSecret(e);
        assertEquals(0, tokenServer.getRequestCount());
    }

    @Test
    public void test_error_pkcs1KeyIsRejectedClearly() throws Exception {
        final String json = MAPPER.writeValueAsString(Map.of("type", "service_account", "client_email", "a@b.iam.gserviceaccount.com",
                "private_key", "-----BEGIN RSA PRIVATE KEY-----\n" + SECRET_MARKER + "\n-----END RSA PRIVATE KEY-----\n"));
        configuredFile = write("pkcs1.json", json).toString();

        final GoogleAuthException e = assertThrows(GoogleAuthException.class, () -> provider().getAccessToken());

        assertTrue(e.getMessage().contains("PKCS#8"));
        assertNoSecret(e);
    }

    @Test
    public void test_error_unsupportedCredentialTypes() throws Exception {
        for (final String type : new String[] { "external_account", "impersonated_service_account" }) {
            final String json = MAPPER.writeValueAsString(Map.of("type", type, "audience", "//iam.googleapis.com/x", "client_secret",
                    SECRET_MARKER, "token_url", "https://sts.example.invalid/token"));
            configuredFile = write(type + ".json", json).toString();

            final GoogleAuthException e = assertThrows(GoogleAuthException.class, () -> provider().getAccessToken());

            assertTrue(e.isAuthFailure());
            assertTrue(e.getMessage().contains("unsupported credential type '" + type + "'"), e.getMessage());
            assertNoSecret(e);
        }
    }

    @Test
    public void test_error_serviceAccountMissingFields() throws Exception {
        configuredFile = write("sa-incomplete.json", "{\"type\":\"service_account\",\"client_email\":\"a@b.c\"}").toString();

        final GoogleAuthException e = assertThrows(GoogleAuthException.class, () -> provider().getAccessToken());

        assertTrue(e.getMessage().contains("lacks client_email or private_key"));
    }

    @Test
    public void test_token_toStringIsRedacted() {
        final AdcAccessToken token = new AdcAccessToken("ya29." + SECRET_MARKER, "quota");

        assertFalse(token.toString().contains(SECRET_MARKER));
        assertFalse(token.toString().contains("quota"));
        assertNotEquals("", token.toString());
    }

    private static void assertNoSecret(final Throwable e) {
        for (Throwable t = e; t != null; t = t.getCause()) {
            final String message = String.valueOf(t.getMessage());
            assertFalse(message.contains(SECRET_MARKER), "secret in exception message: " + message);
            assertFalse(message.contains("BEGIN PRIVATE KEY"), "key material in exception message");
            assertFalse(message.contains("ya29."), "token in exception message");
        }
    }

    /** A clock the test moves by hand. */
    private static final class MutableClock extends Clock {
        private final AtomicLong now = new AtomicLong(1_800_000_000_000L);

        void advance(final long millis) {
            now.addAndGet(millis);
        }

        @Override
        public ZoneId getZone() {
            return ZoneId.of("UTC");
        }

        @Override
        public Clock withZone(final ZoneId zone) {
            return this;
        }

        @Override
        public Instant instant() {
            return Instant.ofEpochMilli(now.get());
        }

        @Override
        public long millis() {
            return now.get();
        }
    }
}
