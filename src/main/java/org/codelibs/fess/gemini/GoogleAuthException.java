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

import org.codelibs.fess.exception.FessSystemException;

/**
 * Thrown when a Google access token cannot be obtained from Application Default Credentials.
 *
 * <p>The message of every instance is built from fixed text and from non-secret facts only (an HTTP
 * status, the OAuth {@code error} code, a file path). It never contains a token, a private key, a
 * refresh token, a client secret, or a snippet of a credentials file, and a parse failure of such a
 * file is deliberately thrown without its cause for the same reason: JSON parser messages quote the
 * input.
 *
 * @author FessProject
 */
public class GoogleAuthException extends FessSystemException {

    private static final long serialVersionUID = 1L;

    private final boolean authFailure;

    /**
     * Creates an exception.
     *
     * @param message the secret-free message
     * @param authFailure {@code true} when the credentials are missing, malformed or rejected,
     *            {@code false} when the token endpoint could not be reached or was unavailable
     */
    public GoogleAuthException(final String message, final boolean authFailure) {
        super(message);
        this.authFailure = authFailure;
    }

    /**
     * Creates an exception with a cause. The cause must be an I/O failure, never a parse failure of
     * credential content.
     *
     * @param message the secret-free message
     * @param authFailure see {@link #GoogleAuthException(String, boolean)}
     * @param cause the I/O cause
     */
    public GoogleAuthException(final String message, final boolean authFailure, final Throwable cause) {
        super(message, cause);
        this.authFailure = authFailure;
    }

    /**
     * Tells which kind of failure this is.
     *
     * @return {@code true} for a credentials problem (maps to an authentication error), {@code false}
     *         for a connectivity or availability problem
     */
    public boolean isAuthFailure() {
        return authFailure;
    }
}
