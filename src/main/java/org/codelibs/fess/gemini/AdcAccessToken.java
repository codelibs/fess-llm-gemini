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

/**
 * An OAuth 2.0 access token obtained from Application Default Credentials.
 *
 * <p>{@link #toString()} is redacted on purpose: a record's generated one would print the token.
 *
 * @param value the bearer token
 * @param quotaProjectId the {@code quota_project_id} of the credentials file, or {@code null}; sent as
 *            {@code x-goog-user-project} like Google's own client libraries do
 * @author FessProject
 */
public record AdcAccessToken(String value, String quotaProjectId) {

    @Override
    public String toString() {
        return "AdcAccessToken[redacted]";
    }
}
