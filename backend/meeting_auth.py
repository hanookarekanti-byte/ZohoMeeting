import ipaddress
import hmac
import os
import time

import jwt
from argon2 import PasswordHasher, extract_parameters
from argon2.exceptions import InvalidHashError, VerificationError, VerifyMismatchError
from argon2.low_level import Type
from jwt.exceptions import PyJWTError


ACCESS_TOKEN_TTL_SECONDS = 60 * 60
TOKEN_ISSUER = "meetingiq-api"
TOKEN_AUDIENCE = "meetingiq-api"
_PASSWORD_HASHER = PasswordHasher()


class AuthConfigurationError(RuntimeError):
    pass


class AuthTokenError(ValueError):
    pass


def _auth_settings() -> tuple[str, str, str]:
    username = os.getenv("MEETINGIQ_LOGIN_USERNAME", "").strip()
    password_hash = os.getenv("MEETINGIQ_LOGIN_PASSWORD_HASH", "").strip()
    signing_key = os.getenv("MEETINGIQ_AUTH_SIGNING_KEY", "")
    if not username:
        raise AuthConfigurationError(
            "MEETINGIQ_LOGIN_USERNAME must be configured."
        )
    if len(username) > 255:
        raise AuthConfigurationError(
            "MEETINGIQ_LOGIN_USERNAME must be at most 255 characters."
        )
    if not password_hash.startswith("$argon2id$"):
        raise AuthConfigurationError(
            "MEETINGIQ_LOGIN_PASSWORD_HASH must be an Argon2id password hash."
        )
    try:
        password_parameters = extract_parameters(password_hash)
    except InvalidHashError as exc:
        raise AuthConfigurationError(
            "MEETINGIQ_LOGIN_PASSWORD_HASH is not a valid Argon2id hash."
        ) from exc
    if password_parameters.type != Type.ID:
        raise AuthConfigurationError(
            "MEETINGIQ_LOGIN_PASSWORD_HASH must use Argon2id."
        )
    if len(signing_key.encode("utf-8")) < 32:
        raise AuthConfigurationError(
            "MEETINGIQ_AUTH_SIGNING_KEY must contain at least 32 bytes."
        )
    return username, password_hash, signing_key


def validate_auth_configuration() -> None:
    _auth_settings()


def verify_login_credentials(username: str, password: str) -> str | None:
    configured_username, password_hash, _ = _auth_settings()
    username_matches = hmac.compare_digest(
        username.encode("utf-8"),
        configured_username.encode("utf-8"),
    )
    try:
        password_matches = _PASSWORD_HASHER.verify(password_hash, password)
    except VerifyMismatchError:
        password_matches = False
    except (InvalidHashError, VerificationError) as exc:
        raise AuthConfigurationError(
            "MEETINGIQ_LOGIN_PASSWORD_HASH is not a valid Argon2id hash."
        ) from exc

    return configured_username if username_matches and password_matches else None


def create_access_token(subject: str) -> str:
    _, _, signing_key = _auth_settings()
    issued_at = int(time.time())
    return jwt.encode(
        {
            "sub": subject,
            "iss": TOKEN_ISSUER,
            "aud": TOKEN_AUDIENCE,
            "iat": issued_at,
            "exp": issued_at + ACCESS_TOKEN_TTL_SECONDS,
            "token_use": "access",
        },
        signing_key,
        algorithm="HS256",
    )


def verify_access_token(token: str) -> dict:
    _, _, signing_key = _auth_settings()
    try:
        claims = jwt.decode(
            token,
            signing_key,
            algorithms=["HS256"],
            audience=TOKEN_AUDIENCE,
            issuer=TOKEN_ISSUER,
            options={
                "require": ["exp", "iat", "sub", "token_use"],
            },
        )
    except PyJWTError as exc:
        raise AuthTokenError("The access token is invalid or expired.") from exc

    if claims.get("token_use") != "access":
        raise AuthTokenError("The token is not an API access token.")
    if not isinstance(claims.get("sub"), str) or not claims["sub"].strip():
        raise AuthTokenError("The access token is missing its subject.")
    return claims


def auth_disabled_for_local_development(client_host: str | None) -> bool:
    if os.getenv("MEETINGIQ_AUTH_DISABLED", "").strip().lower() != "true":
        return False
    environment = os.getenv("APP_ENV", "").strip().lower()
    if environment != "development" or not client_host:
        return False
    try:
        return ipaddress.ip_address(client_host).is_loopback
    except ValueError:
        return False
