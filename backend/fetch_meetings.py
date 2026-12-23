"""
Fetch recording inventory from the Brain–Zoho gateway.

This file uses the existing Auth0 client-credentials configuration.
It does not require the old src/brain_pilot package.
"""

import json
import os
from pathlib import Path
from typing import Any

import requests

PROJECT_ROOT = Path(__file__).resolve().parent
from project_config import DATA_DIR

BRAIN_GATEWAY_URL = os.getenv("BRAIN_GATEWAY_URL", "").rstrip("/")
MEETINGS_API_URL = os.getenv(
    "MEETINGS_API_URL",
    f"{BRAIN_GATEWAY_URL}/v1/recordings" if BRAIN_GATEWAY_URL else "",
)
OUTPUT_DIR = DATA_DIR

AUTH0_DOMAIN = os.getenv("AUTH0_DOMAIN", "").strip()
CLIENT_ID = os.getenv("AUTH0_CLIENT_ID", "").strip()
CLIENT_SECRET = os.getenv("AUTH0_CLIENT_SECRET", "")
AUDIENCE = os.getenv("AUTH0_AUDIENCE", "").strip()

REQUIRED = {
    "AUTH0_DOMAIN": AUTH0_DOMAIN,
    "AUTH0_CLIENT_ID": CLIENT_ID,
    "AUTH0_CLIENT_SECRET": CLIENT_SECRET,
    "AUTH0_AUDIENCE": AUDIENCE,
    "BRAIN_GATEWAY_URL": BRAIN_GATEWAY_URL,
    "MEETINGS_API_URL": MEETINGS_API_URL,
}


def validate_configuration() -> None:
    missing = [name for name, value in REQUIRED.items() if not value]
    if missing:
        raise RuntimeError(
            "Missing .env configuration: " + ", ".join(missing)
        )
    if not AUTH0_DOMAIN.startswith("https://") and "/" in AUTH0_DOMAIN:
        raise RuntimeError(
            "AUTH0_DOMAIN must be a hostname, without https:// or a path."
        )


def get_access_token() -> str:
    """Request an Auth0 token. The token is returned in memory only."""
    validate_configuration()

    domain = AUTH0_DOMAIN.removeprefix("https://").removeprefix("http://").strip("/")
    token_url = f"https://{domain}/oauth/token"

    try:
        response = requests.post(
            token_url,
            json={
                "grant_type": "client_credentials",
                "client_id": CLIENT_ID,
                "client_secret": CLIENT_SECRET,
                "audience": AUDIENCE,
            },
            headers={"Accept": "application/json"},
            timeout=30,
        )
        response.raise_for_status()
        token_data = response.json()
    except requests.HTTPError:
        status = response.status_code if "response" in locals() else "unknown"
        raise RuntimeError(
            f"Auth0 rejected the token request (HTTP {status}). "
            "Check the client credentials and audience in .env."
        ) from None
    except (requests.RequestException, ValueError):
        raise RuntimeError(
            "Could not obtain a valid Auth0 token. Check network access "
            "and the Auth0 configuration."
        ) from None

    access_token = token_data.get("access_token") if isinstance(token_data, dict) else None
    if not isinstance(access_token, str) or not access_token:
        raise RuntimeError("Auth0 response did not contain an access token.")

    print("[SUCCESS] Auth0 authentication completed.")
    return access_token


def get_meeting_data(access_token: str) -> Any:
    """Retrieve the recording inventory from the configured gateway URL."""
    headers = {
        "Authorization": f"Bearer {access_token}",
        "Accept": "application/json",
    }

    try:
        response = requests.get(
            MEETINGS_API_URL,
            headers=headers,
            timeout=60,
            allow_redirects=False,
        )
        response.raise_for_status()
        return response.json()
    except requests.HTTPError:
        status = response.status_code if "response" in locals() else "unknown"
        raise RuntimeError(
            f"Recording inventory request failed (HTTP {status}). "
            "Check the gateway URL and API permissions."
        ) from None
    except ValueError:
        raise RuntimeError(
            "The recording inventory endpoint did not return valid JSON."
        ) from None
    except requests.RequestException:
        raise RuntimeError(
            "Could not reach the recording inventory endpoint."
        ) from None


def find_recordings(data: Any) -> list[dict]:
    """Find a recording list in common API response wrappers."""
    if isinstance(data, list):
        return [item for item in data if isinstance(item, dict)]

    if isinstance(data, dict):
        for key in ("recordings", "data", "results", "items"):
            value = data.get(key)
            if isinstance(value, list):
                return [item for item in value if isinstance(item, dict)]

        for value in data.values():
            if isinstance(value, (dict, list)):
                result = find_recordings(value)
                if result:
                    return result

    return []


def get_recordings(access_token: str) -> tuple[Any, list[dict]]:
    """Fetch and parse the inventory; return both raw JSON and recordings."""
    print("[INFO] Fetching recording inventory...")
    raw_data = get_meeting_data(access_token)
    recordings = find_recordings(raw_data)

    if not recordings:
        raise RuntimeError(
            "No recording list was found in the API response. "
            "Inspect data/meetings_response.json to confirm its structure."
        )

    print(f"[SUCCESS] Found {len(recordings)} recording(s).")
    return raw_data, recordings


def save_response(data: Any, output_dir: Path | None = None) -> Path:
    """Save the raw inventory response for traceability."""
    target_dir = output_dir or OUTPUT_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    output_file = target_dir / "meetings_response.json"

    with output_file.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=4, ensure_ascii=False)

    print(f"[SUCCESS] Inventory response saved: {output_file}")
    return output_file


def display_recordings(recordings: list[dict]) -> None:
    """Print useful non-secret fields from the inventory."""
    print(f"\nTotal recordings found: {len(recordings)}\n")
    fields = (
        "id",
        "erecordingId",
        "meetingKey",
        "topic",
        "title",
        "resourceName",
        "datenTime",
        "startTimeMillis",
        "duration",
        "durationInMins",
        "isTranscriptionEnabled",
        "isTranscriptGenerated",
        "isSummaryGenerated",
    )

    for index, recording in enumerate(recordings, start=1):
        print(f"========== Recording {index} ==========")
        for field in fields:
            if field in recording:
                print(f"{field}: {recording[field]}")
        print()


if __name__ == "__main__":
    token = get_access_token()
    raw, found = get_recordings(token)
    save_response(raw)
    display_recordings(found)
