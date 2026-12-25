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

import java.time.Clock;
import java.util.Locale;
import java.util.function.BiFunction;
import java.util.function.Supplier;
import java.util.function.UnaryOperator;

import org.apache.hc.client5.http.classic.methods.HttpUriRequestBase;
import org.apache.hc.client5.http.impl.classic.CloseableHttpClient;
import org.apache.logging.log4j.LogManager;
import org.apache.logging.log4j.Logger;
import org.codelibs.core.lang.StringUtil;
import org.codelibs.fess.gemini.AdcAccessToken;
import org.codelibs.fess.gemini.AdcTokenProvider;
import org.codelibs.fess.gemini.GoogleAuthException;
import org.codelibs.fess.gemini.VertexAiUrl;
import org.codelibs.fess.llm.LlmException;

/**
 * The {@code rag.llm.gemini.auth.type=adc} half of {@link GeminiLlmClient}: reads the ADC settings,
 * builds Vertex AI URLs and puts the bearer token on a request. Everything the API-key mode does stays
 * in {@link GeminiLlmClient}; this class only decides which mode applies.
 *
 * <p>Every setting is read through the supplied {@code config} function with a key suffix, i.e. the same
 * {@code fess_config.properties} channel as every other {@code rag.llm.gemini.*} key.
 *
 * @author FessProject
 */
final class GeminiAdcSupport {

    private static final Logger logger = LogManager.getLogger(GeminiAdcSupport.class);

    /** Config key suffix selecting the authentication mode. */
    static final String CONFIG_AUTH_TYPE = "auth.type";
    /** Config key suffix of the Google Cloud project. */
    static final String CONFIG_VERTEX_PROJECT = "vertex.project";
    /** Config key suffix of the Vertex AI location. */
    static final String CONFIG_VERTEX_LOCATION = "vertex.location";
    /** Config key suffix of the Vertex AI base URL override. */
    static final String CONFIG_VERTEX_API_URL = "vertex.api.url";
    /** Config key suffix of the credentials file path. */
    static final String CONFIG_ADC_CREDENTIALS_FILE = "adc.credentials.file";

    static final String AUTH_TYPE_API_KEY = "api_key";
    static final String AUTH_TYPE_ADC = "adc";
    static final String DEFAULT_LOCATION = "global";

    private static final String PREFIX = "rag.llm.gemini.";
    private static final int METADATA_TIMEOUT_MS = 3000;

    private final BiFunction<String, String, String> config;
    private final UnaryOperator<String> env;
    private final AdcTokenProvider tokenProvider;
    private volatile String warnedAuthType;

    GeminiAdcSupport(final BiFunction<String, String, String> config, final UnaryOperator<String> env,
            final Supplier<CloseableHttpClient> httpClient) {
        this.config = config;
        this.env = env;
        this.tokenProvider = new AdcTokenProvider(httpClient, () -> config.apply(CONFIG_ADC_CREDENTIALS_FILE, ""), env, Clock.systemUTC(),
                METADATA_TIMEOUT_MS);
    }

    /**
     * Tells which authentication mode is configured. Anything but {@code adc} is the API-key mode; an
     * unrecognized value is reported once and treated as the API-key mode, which is what a
     * configuration without the key has always meant.
     *
     * @return {@code true} for {@code adc}
     */
    boolean isAdcMode() {
        final String raw = config.apply(CONFIG_AUTH_TYPE, AUTH_TYPE_API_KEY);
        final String value = raw == null ? "" : raw.trim().toLowerCase(Locale.ROOT);
        if (AUTH_TYPE_ADC.equals(value)) {
            return true;
        }
        if (!value.isEmpty() && !AUTH_TYPE_API_KEY.equals(value) && !value.equals(warnedAuthType)) {
            warnedAuthType = value;
            logger.warn("[LLM:GEMINI] {}{} must be '{}' or '{}'; '{}' is not recognized and '{}' is used.", PREFIX, CONFIG_AUTH_TYPE,
                    AUTH_TYPE_API_KEY, AUTH_TYPE_ADC, value.length() > 40 ? value.substring(0, 40) : value, AUTH_TYPE_API_KEY);
        }
        return false;
    }

    /**
     * Resolves the project and location now, so that a missing setting fails before a request is built.
     *
     * @throws LlmException when the project cannot be determined or a setting is malformed
     */
    void prepare() {
        requireProject();
        requireLocation();
    }

    /**
     * Builds the Vertex AI URL for a model.
     *
     * @param model the model id
     * @param stream whether the streaming method is addressed
     * @return the URL
     * @throws LlmException when the project cannot be determined or a setting is malformed
     */
    String buildUrl(final String model, final boolean stream) {
        final String project = requireProject();
        final String location = requireLocation();
        final String override = config.apply(CONFIG_VERTEX_API_URL, "");
        final String baseUrl = StringUtil.isBlank(override) ? VertexAiUrl.defaultBaseUrl(location) : override.trim();
        try {
            return VertexAiUrl.endpoint(baseUrl, project, location, model, stream);
        } catch (final IllegalArgumentException e) {
            throw new LlmException(e.getMessage(), LlmException.ERROR_UNKNOWN);
        }
    }

    /**
     * Puts the bearer token (and the quota project, when the credentials name one) on a request,
     * replacing the values of an earlier attempt. Called for every attempt so that a call that is
     * retried for a long time never reuses a token that has expired meanwhile.
     *
     * @param request the request to authenticate
     * @throws LlmException {@code auth_error} when the credentials are missing or rejected,
     *             {@code timeout} when the token endpoint does not answer in time,
     *             {@code connection_error} when it cannot be reached otherwise
     */
    void authenticate(final HttpUriRequestBase request) {
        final AdcAccessToken token;
        try {
            token = tokenProvider.getAccessToken();
        } catch (final GoogleAuthException e) {
            logger.warn("[LLM:GEMINI] Could not obtain a Google access token. reason={}", e.getMessage());
            throw new LlmException("Failed to obtain a Google access token: " + e.getMessage(),
                    e.isAuthFailure() ? LlmException.ERROR_AUTH : GeminiLlmClient.transportErrorCode(e), e);
        }
        request.setHeader("Authorization", "Bearer " + token.value());
        if (token.quotaProjectId() != null) {
            request.setHeader("x-goog-user-project", token.quotaProjectId());
        }
    }

    /**
     * Drops the cached token when the service answered {@code 401}, so the next call fetches a new one.
     *
     * @param statusCode the HTTP status of the response
     */
    void onResponseStatus(final int statusCode) {
        if (statusCode == 401) {
            tokenProvider.invalidate();
        }
    }

    /**
     * Local availability check: a usable credential source and a resolvable project and location.
     * Never fetches a token and never calls the Vertex AI endpoint.
     *
     * @return {@code true} when a request could be attempted
     */
    boolean isAvailable() {
        try {
            requireLocation();
            if (!tokenProvider.isCredentialSourceAvailable()) {
                logger.debug("[LLM:GEMINI] Gemini is not available. No usable Application Default Credentials.");
                return false;
            }
            requireProject();
            return true;
        } catch (final LlmException e) {
            logger.debug("[LLM:GEMINI] Gemini is not available. reason={}", e.getMessage());
            return false;
        }
    }

    private String requireProject() {
        String project = trimToNull(config.apply(CONFIG_VERTEX_PROJECT, ""));
        if (project == null) {
            project = trimToNull(env.apply("GOOGLE_CLOUD_PROJECT"));
        }
        if (project == null) {
            try {
                project = tokenProvider.getProjectId();
            } catch (final GoogleAuthException e) {
                throw new LlmException("Failed to determine the Google Cloud project: " + e.getMessage(),
                        e.isAuthFailure() ? LlmException.ERROR_AUTH : GeminiLlmClient.transportErrorCode(e), e);
            }
        }
        if (project == null) {
            throw new LlmException(
                    "The Google Cloud project is not set. Set " + PREFIX + CONFIG_VERTEX_PROJECT + " or GOOGLE_CLOUD_PROJECT.",
                    LlmException.ERROR_AUTH);
        }
        if (!VertexAiUrl.isValidProject(project)) {
            throw new LlmException(PREFIX + CONFIG_VERTEX_PROJECT + " is not a valid Google Cloud project id.", LlmException.ERROR_AUTH);
        }
        return project;
    }

    private String requireLocation() {
        String location = trimToNull(config.apply(CONFIG_VERTEX_LOCATION, ""));
        if (location == null) {
            location = trimToNull(env.apply("GOOGLE_CLOUD_LOCATION"));
        }
        if (location == null) {
            location = DEFAULT_LOCATION;
        }
        if (!VertexAiUrl.isValidLocation(location)) {
            throw new LlmException(PREFIX + CONFIG_VERTEX_LOCATION + " is not a valid Vertex AI location.", LlmException.ERROR_UNKNOWN);
        }
        return location;
    }

    private static String trimToNull(final String value) {
        if (value == null) {
            return null;
        }
        final String trimmed = value.trim();
        return trimmed.isEmpty() ? null : trimmed;
    }
}
