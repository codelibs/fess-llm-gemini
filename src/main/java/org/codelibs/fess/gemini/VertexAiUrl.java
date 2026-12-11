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

import java.util.regex.Pattern;

/**
 * URL rules of the Vertex AI {@code generateContent} / {@code streamGenerateContent} REST methods:
 * which host serves a location and how a model id becomes a resource path.
 *
 * <p>The rules mirror Google's own SDK (google-genai): the {@code global} location is served by
 * {@code aiplatform.googleapis.com}, the multi-regional locations {@code us} and {@code eu} by
 * {@code aiplatform.<location>.rep.googleapis.com}, every other location by
 * {@code <location>-aiplatform.googleapis.com}; a bare model id lives under
 * {@code publishers/google/models/}.
 *
 * @author FessProject
 * @see <a href="https://cloud.google.com/vertex-ai/docs/reference/rest">Vertex AI REST reference</a>
 */
public final class VertexAiUrl {

    /** The REST version used unless the operator overrides the base URL. */
    public static final String API_VERSION = "v1";

    private static final Pattern LOCATION = Pattern.compile("[a-z0-9][a-z0-9-]*");
    private static final Pattern PROJECT = Pattern.compile("[A-Za-z0-9][A-Za-z0-9._:-]*");
    private static final Pattern FORBIDDEN_IN_MODEL = Pattern.compile("\\.\\.|[?&#\\s\\\\]");

    private VertexAiUrl() {
        // utility class
    }

    /**
     * Tells whether {@code location} is usable in a host name and a path.
     *
     * @param location a Vertex AI location such as {@code global} or {@code us-central1}
     * @return {@code true} for a well-formed location
     */
    public static boolean isValidLocation(final String location) {
        return location != null && LOCATION.matcher(location).matches();
    }

    /**
     * Tells whether {@code project} is usable in a path.
     *
     * @param project a project id or number
     * @return {@code true} for a well-formed project
     */
    public static boolean isValidProject(final String project) {
        return project != null && PROJECT.matcher(project).matches();
    }

    /**
     * Returns the service host for a location.
     *
     * @param location a valid location
     * @return the host name, without scheme
     */
    public static String host(final String location) {
        if ("global".equals(location)) {
            return "aiplatform.googleapis.com";
        }
        if ("us".equals(location) || "eu".equals(location)) {
            return "aiplatform." + location + ".rep.googleapis.com";
        }
        return location + "-aiplatform.googleapis.com";
    }

    /**
     * Returns the default base URL (scheme, host and API version) for a location.
     *
     * @param location a valid location
     * @return for example {@code https://aiplatform.googleapis.com/v1}
     */
    public static String defaultBaseUrl(final String location) {
        return "https://" + host(location) + "/" + API_VERSION;
    }

    /**
     * Maps a configured model id to its resource path below {@code /<version>/}.
     *
     * <ul>
     * <li>{@code projects/...} is used as it is;</li>
     * <li>{@code publishers/...}, {@code models/...} and {@code endpoints/...} are placed under the
     * project and location;</li>
     * <li>{@code <publisher>/<model>} becomes {@code publishers/<publisher>/models/<model>};</li>
     * <li>a bare id such as {@code gemini-3.5-flash-lite} becomes {@code publishers/google/models/<id>}.</li>
     * </ul>
     *
     * @param project a valid project
     * @param location a valid location
     * @param model the configured model id
     * @return the resource path
     * @throws IllegalArgumentException when the model id is blank or contains characters that do not belong in a path
     */
    public static String modelPath(final String project, final String location, final String model) {
        if (model == null || model.isBlank() || FORBIDDEN_IN_MODEL.matcher(model).find()) {
            throw new IllegalArgumentException("The model id is blank or contains characters that are not allowed.");
        }
        if (model.startsWith("projects/")) {
            return model;
        }
        final String scope = "projects/" + project + "/locations/" + location + "/";
        if (model.startsWith("publishers/") || model.startsWith("models/") || model.startsWith("endpoints/")) {
            return scope + model;
        }
        final int slash = model.indexOf('/');
        if (slash > 0) {
            return scope + "publishers/" + model.substring(0, slash) + "/models/" + model.substring(slash + 1);
        }
        return scope + "publishers/google/models/" + model;
    }

    /**
     * Builds the request URL.
     *
     * @param baseUrl the base URL including the API version, with or without a trailing slash
     * @param project a valid project
     * @param location a valid location
     * @param model the configured model id
     * @param stream {@code true} for {@code streamGenerateContent?alt=sse}, {@code false} for {@code generateContent}
     * @return the URL
     * @throws IllegalArgumentException see {@link #modelPath(String, String, String)}
     */
    public static String endpoint(final String baseUrl, final String project, final String location, final String model,
            final boolean stream) {
        final String path = modelPath(project, location, model);
        final String url = GeminiApiUrl.appendPath(baseUrl, "/" + path + (stream ? ":streamGenerateContent" : ":generateContent"));
        if (!stream) {
            return url;
        }
        return url + (url.indexOf('?') < 0 ? "?alt=sse" : "&alt=sse");
    }
}
