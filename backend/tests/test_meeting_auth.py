import asyncio
import os
import time
from unittest.mock import MagicMock, patch

import jwt
import pytest
from argon2 import PasswordHasher
from fastapi import HTTPException
from starlette.requests import Request
from starlette.responses import JSONResponse

import app
from meeting_auth import (
    ACCESS_TOKEN_TTL_SECONDS,
    AuthConfigurationError,
    AuthTokenError,
    auth_disabled_for_local_development,
    create_access_token,
    validate_auth_configuration,
    verify_access_token,
    verify_login_credentials,
)


def _request(path="/api/meetings", authorization=None, client=("127.0.0.1", 1)):
    headers = []
    if authorization:
        headers.append((b"authorization", authorization.encode("ascii")))
    return Request({
        "type": "http",
        "method": "GET",
        "path": path,
        "headers": headers,
        "query_string": b"",
        "server": ("testserver", 80),
        "client": client,
        "scheme": "http",
    })


@pytest.fixture
def configured_auth():
    password_hash = PasswordHasher(
        time_cost=1,
        memory_cost=8192,
        parallelism=1,
    ).hash("correct horse battery")
    values = {
        "MEETINGIQ_LOGIN_USERNAME": "owner@example.com",
        "MEETINGIQ_LOGIN_PASSWORD_HASH": password_hash,
        "MEETINGIQ_AUTH_SIGNING_KEY": "test-key-" + ("x" * 40),
    }
    with patch.dict(os.environ, values, clear=True):
        yield values


def test_password_authentication_checks_configured_username_and_hash(configured_auth):
    validate_auth_configuration()
    assert verify_login_credentials(
        "owner@example.com",
        "correct horse battery",
    ) == "owner@example.com"
    assert verify_login_credentials(
        "other@example.com",
        "correct horse battery",
    ) is None
    assert verify_login_credentials(
        "owner@example.com",
        "wrong password",
    ) is None


def test_auth_configuration_fails_closed_when_required_values_are_missing():
    with (
        patch.dict(os.environ, {}, clear=True),
        pytest.raises(AuthConfigurationError, match="MEETINGIQ_LOGIN_USERNAME"),
    ):
        validate_auth_configuration()


def test_auth_configuration_rejects_malformed_password_hash():
    with (
        patch.dict(
            os.environ,
            {
                "MEETINGIQ_LOGIN_USERNAME": "owner@example.com",
                "MEETINGIQ_LOGIN_PASSWORD_HASH": "$argon2id$not-a-real-hash",
                "MEETINGIQ_AUTH_SIGNING_KEY": "test-key-" + ("x" * 40),
            },
            clear=True,
        ),
        pytest.raises(AuthConfigurationError, match="valid Argon2id hash"),
    ):
        validate_auth_configuration()


def test_access_tokens_validate_signature_claims_and_expiry(configured_auth):
    token = create_access_token("owner@example.com")
    assert verify_access_token(token)["sub"] == "owner@example.com"

    expired = jwt.encode(
        {
            "sub": "owner@example.com",
            "iss": "meetingiq-api",
            "aud": "meetingiq-api",
            "iat": int(time.time()) - ACCESS_TOKEN_TTL_SECONDS - 2,
            "exp": int(time.time()) - 1,
            "token_use": "access",
        },
        configured_auth["MEETINGIQ_AUTH_SIGNING_KEY"],
        algorithm="HS256",
    )
    with pytest.raises(AuthTokenError, match="invalid or expired"):
        verify_access_token(expired)

    with patch.dict(
        os.environ,
        {"MEETINGIQ_AUTH_SIGNING_KEY": "different-key-" + ("z" * 40)},
    ):
        with pytest.raises(AuthTokenError, match="invalid or expired"):
            verify_access_token(token)


def test_auth_disabled_requires_development_and_loopback():
    with patch.dict(
        os.environ,
        {"MEETINGIQ_AUTH_DISABLED": "true", "APP_ENV": "development"},
    ):
        assert auth_disabled_for_local_development("127.0.0.1")
        assert auth_disabled_for_local_development("::1")
        assert not auth_disabled_for_local_development("203.0.113.8")

    with patch.dict(
        os.environ,
        {"MEETINGIQ_AUTH_DISABLED": "true", "APP_ENV": "production"},
    ):
        assert not auth_disabled_for_local_development("127.0.0.1")

    with patch.dict(
        os.environ,
        {"MEETINGIQ_AUTH_DISABLED": "true", "APP_ENV": "test"},
    ):
        assert not auth_disabled_for_local_development("127.0.0.1")


def test_api_auth_middleware_rejects_missing_bearer_token():
    request = _request()
    call_next = MagicMock()
    with patch.dict(
        os.environ,
        {"APP_ENV": "production", "MEETINGIQ_AUTH_DISABLED": "false"},
    ):
        response = asyncio.run(
            app.require_bearer_access_token(request, call_next)
        )

    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"
    call_next.assert_not_called()


def test_login_and_health_are_public_middleware_routes():
    for path in ("/api/auth/login", "/api/health"):
        request = _request(path=path)

        async def next_response(received_request):
            assert received_request is request
            return JSONResponse({"ok": True})

        response = asyncio.run(
            app.require_bearer_access_token(request, next_response)
        )
        assert response.status_code == 200


def test_api_auth_middleware_sets_verified_subject_on_request():
    request = _request(authorization="Bearer signed-access-token")
    expected_claims = {"sub": "owner@example.com"}

    async def next_response(received_request):
        assert received_request.state.authenticated_user == expected_claims
        return JSONResponse({"ok": True})

    with (
        patch.dict(
            os.environ,
            {"APP_ENV": "production", "MEETINGIQ_AUTH_DISABLED": "false"},
        ),
        patch("app.verify_access_token", return_value=expected_claims),
    ):
        response = asyncio.run(
            app.require_bearer_access_token(request, next_response)
        )

    assert response.status_code == 200


def test_login_throttles_repeated_failed_attempts(configured_auth):
    app._LOGIN_FAILURES.clear()
    http_request = _request(path="/api/auth/login", client=("192.0.2.42", 1))
    for _ in range(app._LOGIN_ATTEMPT_LIMIT):
        with pytest.raises(HTTPException) as error:
            app.login(
                app.AuthLoginRequest(
                    username="owner@example.com",
                    password="incorrect",
                ),
                http_request,
            )
        assert error.value.status_code == 401

    with pytest.raises(HTTPException) as error:
        app.login(
            app.AuthLoginRequest(
                username="owner@example.com",
                password="correct horse battery",
            ),
            http_request,
        )
    assert error.value.status_code == 429


def test_login_returns_a_signed_token_without_echoing_password(configured_auth):
    app._LOGIN_FAILURES.clear()
    result = app.login(
        app.AuthLoginRequest(
            username="owner@example.com",
            password="correct horse battery",
        ),
        _request(path="/api/auth/login", client=("192.0.2.43", 1)),
    )

    assert result["token_type"] == "bearer"
    assert result["expires_in"] == ACCESS_TOKEN_TTL_SECONDS
    assert result["username"] == "owner@example.com"
    assert verify_access_token(result["access_token"])["sub"] == "owner@example.com"
    assert "password" not in result
