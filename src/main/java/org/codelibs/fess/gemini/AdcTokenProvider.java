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

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.security.GeneralSecurityException;
import java.security.KeyFactory;
import java.security.PrivateKey;
import java.security.Signature;
import java.security.spec.PKCS8EncodedKeySpec;
import java.time.Clock;
import java.util.ArrayList;
import java.util.Base64;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.function.Supplier;
import java.util.function.UnaryOperator;

import org.apache.hc.client5.http.classic.methods.HttpGet;
import org.apache.hc.client5.http.classic.methods.HttpPost;
import org.apache.hc.client5.http.config.ConnectionConfig;
import org.apache.hc.client5.http.config.RequestConfig;
import org.apache.hc.client5.http.entity.UrlEncodedFormEntity;
import org.apache.hc.client5.http.impl.classic.CloseableHttpClient;
import org.apache.hc.client5.http.impl.classic.HttpClients;
import org.apache.hc.client5.http.impl.io.PoolingHttpClientConnectionManagerBuilder;
import org.apache.hc.core5.http.ClassicHttpRequest;
import org.apache.hc.core5.http.Header;
import org.apache.hc.core5.http.NameValuePair;
import org.apache.hc.core5.http.ParseException;
import org.apache.hc.core5.http.io.entity.EntityUtils;
import org.apache.hc.core5.http.message.BasicNameValuePair;
import org.apache.hc.core5.util.Timeout;
import org.apache.logging.log4j.LogManager;
import org.apache.logging.log4j.Logger;
import org.codelibs.core.lang.StringUtil;

import tools.jackson.databind.JsonNode;
import tools.jackson.databind.ObjectMapper;

/**
 * Obtains OAuth 2.0 access tokens from Google Application Default Credentials (ADC) with nothing but
 * the JDK and the HTTP client the plugin already uses, so the plugin needs no Google SDK.
 *
 * <p>The credential source is resolved the way Google documents ADC, first match wins:
 * <ol>
 * <li>a credentials file named by the plugin configuration, else by the
 * {@code GOOGLE_APPLICATION_CREDENTIALS} environment variable;</li>
 * <li>the file written by {@code gcloud auth application-default login}
 * ({@code ~/.config/gcloud/application_default_credentials.json}, {@code %APPDATA%\gcloud\...} on
 * Windows, or under {@code CLOUDSDK_CONFIG});</li>
 * <li>the metadata server of Compute Engine, GKE and Cloud Run (the attached service account).</li>
 * </ol>
 * A file that is named but unusable is an error; it never falls through to the next source.
 *
 * <p>Supported credential file types are {@code service_account} (signed-JWT bearer grant) and
 * {@code authorized_user} (refresh-token grant). Other types, notably {@code external_account}
 * (Workload Identity Federation) and {@code impersonated_service_account}, are rejected with a
 * message that names the type and nothing else.
 *
 * <p>Tokens are cached until shortly before they expire and refreshed by one thread at a time. No
 * token, key or secret is ever logged or placed in an exception message, and a malformed credentials
 * file is reported without the parser's message because that quotes the input.
 *
 * @author FessProject
 * @see <a href="https://cloud.google.com/docs/authentication/application-default-credentials">How
 *      Application Default Credentials works</a>
 * @see <a href="https://developers.google.com/identity/protocols/oauth2/service-account#httprest">Using OAuth 2.0 for
 *      server to server applications</a>
 */
public final class AdcTokenProvider {

    private static final Logger logger = LogManager.getLogger(AdcTokenProvider.class);

    /** The OAuth scope requested for service account and metadata server tokens. */
    public static final String CLOUD_PLATFORM_SCOPE = "https://www.googleapis.com/auth/cloud-platform";

    /** The token endpoint used when a credentials file does not carry a {@code token_uri}. */
    public static final String DEFAULT_TOKEN_URI = "https://oauth2.googleapis.com/token";

    /** The standard environment variable naming a credentials file. */
    public static final String CREDENTIALS_ENV = "GOOGLE_APPLICATION_CREDENTIALS";

    /** The environment variable that redirects the metadata server host (also honored by Google's libraries). */
    public static final String METADATA_HOST_ENV = "GCE_METADATA_HOST";

    /** The environment variable that relocates the gcloud configuration directory. */
    public static final String CLOUDSDK_CONFIG_ENV = "CLOUDSDK_CONFIG";

    static final String DEFAULT_METADATA_HOST = "metadata.google.internal";
    static final String WELL_KNOWN_FILE_NAME = "application_default_credentials.json";

    private static final long DEFAULT_LIFETIME_SECONDS = 3600L;
    /** Tokens are renewed this long before expiry, or half of their lifetime when that is shorter. */
    private static final long MAX_REFRESH_MARGIN_MS = 300_000L;
    private static final long PROBE_FAILURE_TTL_MS = 30_000L;
    private static final long MAX_CREDENTIALS_FILE_BYTES = 1L << 20;
    private static final String NO_CREDENTIALS_MESSAGE =
            "No Google Application Default Credentials were found. Set GOOGLE_APPLICATION_CREDENTIALS"
                    + " (or the plugin's credentials file setting) to a credentials file, run 'gcloud auth application-default login', or run on"
                    + " Google Cloud with an attached service account (the metadata server was not reachable).";

    private enum Kind {
        SERVICE_ACCOUNT, AUTHORIZED_USER, METADATA
    }

    /** What discovery found. Holds secrets, so it is private and has a redacted {@code toString}. */
    private static final class Source {
        final Kind kind;
        String clientEmail;
        String privateKey;
        String privateKeyId;
        String tokenUri = DEFAULT_TOKEN_URI;
        String clientId;
        String clientSecret;
        String refreshToken;
        String projectId;
        String quotaProjectId;

        Source(final Kind kind) {
            this.kind = kind;
        }

        @Override
        public String toString() {
            return "Source[" + kind + "]";
        }
    }

    private static final class Cached {
        final AdcAccessToken token;
        final long refreshAtMillis;
        final long expiresAtMillis;

        Cached(final AdcAccessToken token, final long refreshAtMillis, final long expiresAtMillis) {
            this.token = token;
            this.refreshAtMillis = refreshAtMillis;
            this.expiresAtMillis = expiresAtMillis;
        }
    }

    private final ObjectMapper objectMapper = new ObjectMapper();
    private final Supplier<CloseableHttpClient> httpClient;
    private final Supplier<String> credentialsFile;
    private final UnaryOperator<String> env;
    private final Clock clock;
    private final int metadataTimeoutMs;
    private final Object refreshLock = new Object();

    private volatile Cached cached;
    private volatile Source lastSource;
    private volatile String metadataProjectId;
    private volatile long probeFailedUntilMillis;

    /**
     * Creates a provider.
     *
     * @param httpClient the client for token endpoint calls (the plugin's own, so timeouts and proxy settings apply)
     * @param credentialsFile the credentials file path set in the plugin configuration; may return {@code null} or blank
     * @param env environment lookup, normally {@code System::getenv}
     * @param clock the time source
     * @param metadataTimeoutMs connect and response timeout of calls to the metadata server, which is link-local and
     *            must answer quickly or not at all
     */
    public AdcTokenProvider(final Supplier<CloseableHttpClient> httpClient, final Supplier<String> credentialsFile,
            final UnaryOperator<String> env, final Clock clock, final int metadataTimeoutMs) {
        this.httpClient = httpClient;
        this.credentialsFile = credentialsFile;
        this.env = env;
        this.clock = clock;
        this.metadataTimeoutMs = metadataTimeoutMs;
    }

    /**
     * Returns a valid access token, fetching or renewing it when needed. Concurrent callers wait for a
     * single renewal. When a renewal fails while the previous token is still valid, the previous token
     * is returned.
     *
     * @return the token
     * @throws GoogleAuthException when no token can be obtained
     */
    public AdcAccessToken getAccessToken() {
        final Cached current = cached;
        if (current != null && clock.millis() < current.refreshAtMillis) {
            return current.token;
        }
        synchronized (refreshLock) {
            final Cached again = cached;
            if (again != null && clock.millis() < again.refreshAtMillis) {
                return again.token;
            }
            try {
                final Cached fresh = fetch(discover());
                cached = fresh;
                return fresh.token;
            } catch (final GoogleAuthException e) {
                if (again != null && clock.millis() < again.expiresAtMillis) {
                    logger.warn("[GEMINI:ADC] Renewing the access token failed; the previous token is still valid and is used. reason={}",
                            e.getMessage());
                    return again.token;
                }
                throw e;
            }
        }
    }

    /**
     * Forgets the cached token so that the next call fetches a new one. Called when the service
     * answered {@code 401} for it.
     */
    public void invalidate() {
        cached = null;
    }

    /**
     * Returns the project of the credentials: {@code project_id} of a service account file,
     * {@code quota_project_id} of an authorized-user file, or the project the metadata server reports.
     *
     * @return the project id, or {@code null} when the credentials carry none
     * @throws GoogleAuthException when the credential source is unusable
     */
    public String getProjectId() {
        final Source source = lastSource != null ? lastSource : discover();
        if (source.kind != Kind.METADATA) {
            return source.projectId != null ? source.projectId : source.quotaProjectId;
        }
        if (metadataProjectId == null) {
            try {
                final String id = metadataGet("/computeMetadata/v1/project/project-id", false);
                if (!StringUtil.isBlank(id)) {
                    metadataProjectId = id.trim();
                }
            } catch (final GoogleAuthException e) {
                logger.debug("[GEMINI:ADC] The project id could not be read from the metadata server. reason={}", e.getMessage());
            }
        }
        return metadataProjectId;
    }

    /**
     * Checks whether a credential source exists, without fetching a token. A credentials file is
     * checked locally; only when there is none is the metadata server asked (with a short timeout,
     * and not again for a while after a failure). Failures are logged at DEBUG only.
     *
     * @return {@code true} when a credential source was found
     */
    public boolean isCredentialSourceAvailable() {
        final Source source;
        try {
            source = discover();
        } catch (final GoogleAuthException e) {
            logger.debug("[GEMINI:ADC] Credentials are not usable. reason={}", e.getMessage());
            return false;
        }
        if (source.kind != Kind.METADATA) {
            return true;
        }
        final long now = clock.millis();
        if (now < probeFailedUntilMillis) {
            return false;
        }
        final boolean reachable = probeMetadataServer();
        if (!reachable) {
            probeFailedUntilMillis = now + PROBE_FAILURE_TTL_MS;
            logger.debug("[GEMINI:ADC] No credentials file and the metadata server is not reachable.");
        }
        return reachable;
    }

    // --- discovery ---

    private Source discover() {
        String path = trimToNull(credentialsFile.get());
        String origin = "configured";
        if (path == null) {
            path = trimToNull(env.apply(CREDENTIALS_ENV));
            origin = CREDENTIALS_ENV;
        }
        final Source source;
        if (path != null) {
            source = readCredentialsFile(Paths.get(path), origin);
        } else {
            final Path wellKnown = wellKnownFile();
            if (wellKnown != null && Files.isRegularFile(wellKnown)) {
                source = readCredentialsFile(wellKnown, "gcloud");
            } else {
                source = new Source(Kind.METADATA);
            }
        }
        lastSource = source;
        return source;
    }

    private Path wellKnownFile() {
        final String sdkConfig = trimToNull(env.apply(CLOUDSDK_CONFIG_ENV));
        if (sdkConfig != null) {
            return Paths.get(sdkConfig, WELL_KNOWN_FILE_NAME);
        }
        if (System.getProperty("os.name", "").toLowerCase(Locale.ROOT).startsWith("windows")) {
            final String appData = trimToNull(env.apply("APPDATA"));
            return appData == null ? null : Paths.get(appData, "gcloud", WELL_KNOWN_FILE_NAME);
        }
        final String home = trimToNull(System.getProperty("user.home"));
        return home == null ? null : Paths.get(home, ".config", "gcloud", WELL_KNOWN_FILE_NAME);
    }

    private Source readCredentialsFile(final Path path, final String origin) {
        final String content;
        try {
            if (Files.size(path) > MAX_CREDENTIALS_FILE_BYTES) {
                throw new GoogleAuthException("The Google credentials file " + path + " is unreasonably large.", true);
            }
            content = Files.readString(path, StandardCharsets.UTF_8);
        } catch (final IOException e) {
            throw new GoogleAuthException("The Google credentials file " + path + " (" + origin + ") cannot be read.", true);
        }
        final JsonNode json;
        try {
            json = objectMapper.readTree(content);
        } catch (final RuntimeException e) {
            // No cause and no parser message: both quote the file content.
            throw new GoogleAuthException("The Google credentials file " + path + " is not valid JSON.", true);
        }
        final String type = text(json, "type");
        if ("service_account".equals(type)) {
            final Source source = new Source(Kind.SERVICE_ACCOUNT);
            source.clientEmail = text(json, "client_email");
            source.privateKey = text(json, "private_key");
            source.privateKeyId = text(json, "private_key_id");
            source.projectId = text(json, "project_id");
            source.quotaProjectId = text(json, "quota_project_id");
            if (text(json, "token_uri") != null) {
                source.tokenUri = text(json, "token_uri");
            }
            if (source.clientEmail == null || source.privateKey == null) {
                throw new GoogleAuthException("The service account credentials file " + path + " lacks client_email or private_key.", true);
            }
            return source;
        }
        if ("authorized_user".equals(type)) {
            final Source source = new Source(Kind.AUTHORIZED_USER);
            source.clientId = text(json, "client_id");
            source.clientSecret = text(json, "client_secret");
            source.refreshToken = text(json, "refresh_token");
            source.quotaProjectId = text(json, "quota_project_id");
            if (text(json, "token_uri") != null) {
                source.tokenUri = text(json, "token_uri");
            }
            if (source.clientId == null || source.clientSecret == null || source.refreshToken == null) {
                throw new GoogleAuthException(
                        "The authorized-user credentials file " + path
                                + " lacks client_id, client_secret or refresh_token. Run 'gcloud auth application-default login' again.",
                        true);
            }
            return source;
        }
        throw new GoogleAuthException("The Google credentials file " + path + " has an unsupported credential type"
                + (type == null ? "" : " '" + sanitize(type) + "'") + ". Supported types are service_account and authorized_user;"
                + " external_account (Workload Identity Federation) and impersonated_service_account are not supported.", true);
    }

    // --- token requests ---

    private Cached fetch(final Source source) {
        final long requestedAt = clock.millis();
        final JsonNode response;
        switch (source.kind) {
        case SERVICE_ACCOUNT:
            response = postForm(source, List.of(new BasicNameValuePair("grant_type", "urn:ietf:params:oauth:grant-type:jwt-bearer"),
                    new BasicNameValuePair("assertion", buildAssertion(source, requestedAt / 1000L))));
            break;
        case AUTHORIZED_USER:
            response = postForm(source,
                    List.of(new BasicNameValuePair("grant_type", "refresh_token"), new BasicNameValuePair("client_id", source.clientId),
                            new BasicNameValuePair("client_secret", source.clientSecret),
                            new BasicNameValuePair("refresh_token", source.refreshToken)));
            break;
        default:
            response = parseJson(metadataGet("/computeMetadata/v1/instance/service-accounts/default/token", true));
            break;
        }
        final String accessToken = text(response, "access_token");
        if (accessToken == null) {
            throw new GoogleAuthException("The Google token endpoint answered without an access token.", false);
        }
        final long lifetimeMs = lifetimeSeconds(response) * 1000L;
        final long margin = Math.min(MAX_REFRESH_MARGIN_MS, lifetimeMs / 2);
        if (logger.isDebugEnabled()) {
            logger.debug("[GEMINI:ADC] Obtained an access token. source={}, lifetimeSeconds={}", source.kind, lifetimeMs / 1000L);
        }
        return new Cached(new AdcAccessToken(accessToken, source.quotaProjectId), requestedAt + lifetimeMs - margin,
                requestedAt + lifetimeMs);
    }

    private long lifetimeSeconds(final JsonNode response) {
        final JsonNode node = response.path("expires_in");
        try {
            if (node.isNumber()) {
                return Math.max(0L, node.asLong());
            }
            if (node.isTextual()) {
                return Math.max(0L, Long.parseLong(node.asText().trim()));
            }
        } catch (final NumberFormatException e) {
            // fall through to the default
        }
        return DEFAULT_LIFETIME_SECONDS;
    }

    private String buildAssertion(final Source source, final long issuedAtSeconds) {
        final Map<String, Object> header = new LinkedHashMap<>();
        header.put("alg", "RS256");
        header.put("typ", "JWT");
        if (source.privateKeyId != null) {
            header.put("kid", source.privateKeyId);
        }
        final Map<String, Object> claims = new LinkedHashMap<>();
        claims.put("iss", source.clientEmail);
        claims.put("scope", CLOUD_PLATFORM_SCOPE);
        claims.put("aud", source.tokenUri);
        claims.put("iat", issuedAtSeconds);
        claims.put("exp", issuedAtSeconds + DEFAULT_LIFETIME_SECONDS);
        final String signingInput = base64Url(toJson(header)) + "." + base64Url(toJson(claims));
        try {
            final Signature signature = Signature.getInstance("SHA256withRSA");
            signature.initSign(parsePrivateKey(source.privateKey));
            signature.update(signingInput.getBytes(StandardCharsets.US_ASCII));
            return signingInput + "." + Base64.getUrlEncoder().withoutPadding().encodeToString(signature.sign());
        } catch (final GeneralSecurityException e) {
            throw new GoogleAuthException("The private_key of the service account credentials cannot be used to sign.", true);
        }
    }

    private PrivateKey parsePrivateKey(final String pem) throws GeneralSecurityException {
        if (!pem.contains("-----BEGIN PRIVATE KEY-----")) {
            throw new GoogleAuthException("The private_key of the service account credentials is not a PKCS#8 PEM key.", true);
        }
        final String body = pem.replace("-----BEGIN PRIVATE KEY-----", "").replace("-----END PRIVATE KEY-----", "").replaceAll("\\s", "");
        try {
            return KeyFactory.getInstance("RSA").generatePrivate(new PKCS8EncodedKeySpec(Base64.getDecoder().decode(body)));
        } catch (final IllegalArgumentException | GeneralSecurityException e) {
            throw new GoogleAuthException("The private_key of the service account credentials is not a valid RSA key.", true);
        }
    }

    private JsonNode postForm(final Source source, final List<NameValuePair> form) {
        final HttpPost post;
        try {
            post = new HttpPost(source.tokenUri);
        } catch (final IllegalArgumentException e) {
            throw new GoogleAuthException("The token_uri of the Google credentials is not a valid URI.", true);
        }
        post.setEntity(new UrlEncodedFormEntity(new ArrayList<>(form), StandardCharsets.UTF_8));
        post.setHeader("Accept", "application/json");
        final String hint = source.kind == Kind.AUTHORIZED_USER ? " Run 'gcloud auth application-default login' again." : "";
        return parseJson(execute(httpClient.get(), post, hint));
    }

    private String metadataBase() {
        final String host = trimToNull(env.apply(METADATA_HOST_ENV));
        return host == null ? "http://" + DEFAULT_METADATA_HOST : host.contains("://") ? host : "http://" + host;
    }

    private String metadataGet(final String path, final boolean tokenRequest) {
        final HttpGet get;
        try {
            get = new HttpGet(metadataBase() + path);
        } catch (final IllegalArgumentException e) {
            throw new GoogleAuthException("GCE_METADATA_HOST is not a valid host.", true);
        }
        get.setHeader("Metadata-Flavor", "Google");
        try (CloseableHttpClient client = newMetadataClient()) {
            return execute(client, get, "");
        } catch (final GoogleAuthException e) {
            if (tokenRequest && e.getCause() != null) {
                // Not reachable at all: from the caller's point of view there simply are no credentials.
                throw new GoogleAuthException(NO_CREDENTIALS_MESSAGE, true, e.getCause());
            }
            throw e;
        } catch (final IOException e) {
            throw new GoogleAuthException(NO_CREDENTIALS_MESSAGE, true, e);
        }
    }

    private boolean probeMetadataServer() {
        final HttpGet get;
        try {
            get = new HttpGet(metadataBase());
        } catch (final IllegalArgumentException e) {
            return false;
        }
        get.setHeader("Metadata-Flavor", "Google");
        try (CloseableHttpClient client = newMetadataClient()) {
            return client.execute(get, response -> {
                final Header flavor = response.getFirstHeader("Metadata-Flavor");
                return response.getCode() == 200 && flavor != null && "Google".equals(flavor.getValue());
            });
        } catch (final IOException | RuntimeException e) {
            return false;
        }
    }

    private CloseableHttpClient newMetadataClient() {
        final Timeout timeout = Timeout.ofMilliseconds(metadataTimeoutMs);
        return HttpClients.custom()
                .setConnectionManager(PoolingHttpClientConnectionManagerBuilder.create()
                        .setDefaultConnectionConfig(ConnectionConfig.custom().setConnectTimeout(timeout).setSocketTimeout(timeout).build())
                        .build())
                .setDefaultRequestConfig(RequestConfig.custom().setConnectionRequestTimeout(timeout).setResponseTimeout(timeout).build())
                .disableAutomaticRetries()
                .build();
    }

    /** Runs a request and returns the 2xx body; maps every failure to a secret-free {@link GoogleAuthException}. */
    private String execute(final CloseableHttpClient client, final ClassicHttpRequest request, final String hint) {
        try (var response = client.execute(request)) {
            final int status = response.getCode();
            final String body = response.getEntity() == null ? "" : EntityUtils.toString(response.getEntity());
            if (status >= 200 && status < 300) {
                return body;
            }
            final boolean authFailure = status == 400 || status == 401 || status == 403 || status == 404;
            throw new GoogleAuthException(
                    "The Google token endpoint rejected the request: HTTP " + status + describeError(body) + (authFailure ? hint : ""),
                    authFailure);
        } catch (final IOException | ParseException e) {
            throw new GoogleAuthException("The Google token endpoint could not be reached (" + e.getClass().getSimpleName() + ").", false,
                    e);
        }
    }

    /** Extracts the OAuth {@code error} and {@code error_description} fields; both are Google's own wording. */
    private String describeError(final String body) {
        try {
            final JsonNode json = objectMapper.readTree(body);
            final String error = text(json, "error");
            final String description = text(json, "error_description");
            if (error == null) {
                return "";
            }
            return " " + sanitize(error) + (description == null ? "" : " (" + sanitize(description) + ")");
        } catch (final RuntimeException e) {
            return "";
        }
    }

    private JsonNode parseJson(final String body) {
        try {
            return objectMapper.readTree(body);
        } catch (final RuntimeException e) {
            throw new GoogleAuthException("The Google token endpoint answered with a body that is not JSON.", false);
        }
    }

    private String toJson(final Map<String, Object> map) {
        try {
            return objectMapper.writeValueAsString(map);
        } catch (final RuntimeException e) {
            throw new IllegalStateException("Cannot serialize a JWT part.");
        }
    }

    private static String base64Url(final String json) {
        return Base64.getUrlEncoder().withoutPadding().encodeToString(json.getBytes(StandardCharsets.UTF_8));
    }

    private static String text(final JsonNode json, final String field) {
        final JsonNode node = json.path(field);
        return node.isTextual() ? trimToNull(node.asText()) : null;
    }

    private static String trimToNull(final String value) {
        if (value == null) {
            return null;
        }
        final String trimmed = value.trim();
        return trimmed.isEmpty() ? null : trimmed;
    }

    /** Keeps a server-supplied string short and on one line before it enters a message. */
    private static String sanitize(final String value) {
        final String line = value.replaceAll("[\\r\\n\\t]+", " ");
        return line.length() > 200 ? line.substring(0, 200) + "..." : line;
    }
}
