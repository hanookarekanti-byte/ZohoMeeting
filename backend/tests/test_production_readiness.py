import os
from unittest.mock import patch

from fastapi.responses import JSONResponse

import app


def test_health_returns_503_when_database_is_unavailable():
    with (
        patch.object(
            app,
            "check_database_connection",
            side_effect=RuntimeError("database offline"),
        ),
        patch.object(app.logger, "warning") as warning,
    ):
        response = app.health()

    assert isinstance(response, JSONResponse)
    assert response.status_code == 503
    assert response.body == b'{"status":"unhealthy","database":"unhealthy"}'
    warning.assert_called_once()


def test_health_checks_database_without_running_schema_ddl():
    with (
        patch.object(app, "check_database_connection") as check_database,
        patch.object(app, "ensure_schema") as ensure_schema,
    ):
        response = app.health()

    assert response == {"status": "healthy", "database": "healthy"}
    check_database.assert_called_once_with()
    ensure_schema.assert_not_called()


def test_production_frontend_origins_exclude_localhost_origins():
    with patch.dict(
        os.environ,
        {
            "APP_ENV": "production",
            "FRONTEND_ORIGINS": "https://meetings.example.com/",
        },
        clear=False,
    ):
        assert app._configured_frontend_origins() == [
            "https://meetings.example.com"
        ]
        app.validate_production_frontend_origins()


def test_production_frontend_origins_reject_insecure_and_local_origins():
    for origin in (
        "http://meetings.example.com",
        "https://localhost:5173",
        "https://meetings.example.com/app",
    ):
        with (
            patch.dict(
                os.environ,
                {
                    "APP_ENV": "production",
                    "FRONTEND_ORIGINS": origin,
                },
                clear=False,
            ),
        ):
            try:
                app.validate_production_frontend_origins()
            except RuntimeError as exc:
                assert "HTTPS origins" in str(exc)
            else:
                raise AssertionError("Invalid production origin was accepted.")


def test_production_ollama_allows_same_host_http_endpoint():
    with (
        patch.dict(
            os.environ,
            {
                "APP_ENV": "production",
                "OLLAMA_BASE_URL": "http://127.0.0.1:11434",
            },
            clear=False,
        ),
        patch.object(app, "OLLAMA_BASE_URL", "http://127.0.0.1:11434"),
    ):
        app.validate_ollama_configuration()


def test_production_ollama_requires_https_for_remote_hosts():
    with (
        patch.dict(
            os.environ,
            {
                "APP_ENV": "production",
                "OLLAMA_BASE_URL": "http://ollama.internal:11434",
            },
            clear=False,
        ),
        patch.object(app, "OLLAMA_BASE_URL", "http://ollama.internal:11434"),
    ):
        try:
            app.validate_ollama_configuration()
        except RuntimeError as exc:
            assert "must use HTTPS" in str(exc)
        else:
            raise AssertionError("Insecure remote Ollama URL was accepted.")
