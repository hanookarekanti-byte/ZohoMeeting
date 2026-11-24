"""
Download one Brain–Zoho recording and, if available, its original transcript.

Video downloads use HTTP byte ranges and validate Content-Range and the MP4
container signature. Tokens are never written to disk or printed.
"""

import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote, urlparse

import requests
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / "env", override=False)
load_dotenv(PROJECT_ROOT / ".env", override=False)

BASE_URL = os.getenv("BRAIN_GATEWAY_URL", "").rstrip("/")
VIDEO_PATH_TEMPLATE = os.getenv(
    "BRAIN_VIDEO_PATH_TEMPLATE",
    "/v1/recordings/{recording_id}/video",
)
TRANSCRIPT_PATH_TEMPLATE = os.getenv(
    "BRAIN_TRANSCRIPT_PATH_TEMPLATE",
    "/v1/recordings/{recording_id}/transcript",
)
TRANSCRIPT_AUTH = os.getenv("BRAIN_TRANSCRIPT_AUTH", "bearer").lower()
CHUNK_SIZE = int(os.getenv("DOWNLOAD_CHUNK_BYTES", str(4 * 1024 * 1024)))
MIN_CHUNK_SIZE = 64 * 1024
MAX_FILE_BYTES = int(os.getenv("MAX_VIDEO_BYTES", str(2 * 1024**3)))
MAX_RANGE_ATTEMPTS = 3
RETRYABLE_STATUS_CODES = {502, 503, 504}
CHUNK_GROW_AFTER_SUCCESSES = 4

CONTENT_RANGE_RE = re.compile(r"bytes (\d+)-(\d+)/(\d+)$")


def _safe_recording_id(recording: dict) -> str:
    recording_id = recording.get("erecordingId") or recording.get("id")
    if not isinstance(recording_id, (str, int)):
        raise RuntimeError("The selected recording has no usable recording ID.")

    recording_id = str(recording_id)
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", recording_id):
        raise RuntimeError("The recording ID contains unsupported characters.")
    return recording_id


def _build_gateway_url(path_template: str, recording_id: str) -> str:
    if not BASE_URL.startswith("https://"):
        raise RuntimeError("BRAIN_GATEWAY_URL must use HTTPS.")

    encoded_id = quote(recording_id, safe="")
    path = path_template.format(recording_id=encoded_id)
    return BASE_URL + "/" + path.lstrip("/")


def _download_video_in_ranges(
    video_url: str,
    token: str,
    destination: Path,
) -> dict:
    """Download a video in validated HTTP 206 byte ranges."""
    headers_base = {
        "Authorization": f"Bearer {token}",
        "Accept": "video/mp4",
        "Accept-Encoding": "identity",
    }

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".part")

    total_size = None
    bytes_written = 0
    if temporary.is_file():
        bytes_written = temporary.stat().st_size
        if bytes_written < 8:
            temporary.unlink()
            bytes_written = 0
        else:
            with temporary.open("rb") as partial:
                has_mp4_signature = partial.read(8)[4:8] == b"ftyp"
            if not has_mp4_signature:
                temporary.unlink()
                bytes_written = 0
            elif bytes_written > MAX_FILE_BYTES:
                raise RuntimeError(
                    "Partial MP4 exceeds the configured file size limit."
                )

    if bytes_written:
        print(
            f"[DOWNLOAD] Resuming at {bytes_written:,} bytes.",
            flush=True,
        )

    try:
        with temporary.open("ab" if bytes_written else "wb") as output:
            start = bytes_written
            range_size = CHUNK_SIZE
            successful_ranges = 0

            while total_size is None or start < total_size:
                end = start + range_size - 1
                if total_size is not None:
                    end = min(end, total_size - 1)

                headers = dict(headers_base)
                headers["Range"] = f"bytes={start}-{end}"
                response = None
                retryable_failure = None

                for attempt in range(MAX_RANGE_ATTEMPTS):
                    try:
                        response = requests.get(
                            video_url,
                            headers=headers,
                            timeout=(30, 180),
                            allow_redirects=False,
                        )
                    except requests.RequestException:
                        if attempt + 1 == MAX_RANGE_ATTEMPTS:
                            retryable_failure = "network error"
                            break
                        print(
                            f"\n[DOWNLOAD] Network error; retrying range "
                            f"({attempt + 2}/{MAX_RANGE_ATTEMPTS}).",
                            flush=True,
                        )
                        time.sleep(attempt + 1)
                        continue

                    if (
                        response.status_code in RETRYABLE_STATUS_CODES
                        and attempt + 1 < MAX_RANGE_ATTEMPTS
                    ):
                        status_code = response.status_code
                        response.close()
                        print(
                            f"\n[DOWNLOAD] HTTP {status_code}; retrying range "
                            f"({attempt + 2}/{MAX_RANGE_ATTEMPTS}).",
                            flush=True,
                        )
                        time.sleep(attempt + 1)
                        continue
                    if response.status_code in RETRYABLE_STATUS_CODES:
                        retryable_failure = f"HTTP {response.status_code}"
                        response.close()
                        response = None
                        break
                    break

                if retryable_failure:
                    if range_size > MIN_CHUNK_SIZE:
                        smaller_range = max(MIN_CHUNK_SIZE, range_size // 2)
                        print(
                            f"\n[DOWNLOAD] {retryable_failure} at byte {start:,}; "
                            f"reducing range to {smaller_range:,} bytes and retrying.",
                            flush=True,
                        )
                        range_size = smaller_range
                        continue
                    raise RuntimeError(
                        f"{retryable_failure} persisted at byte {start:,} "
                        f"after {MAX_RANGE_ATTEMPTS} attempts with "
                        f"{range_size:,}-byte ranges."
                    )

                if response is None:
                    raise RuntimeError("Could not download an MP4 byte range.")

                try:
                    if response.status_code != 206:
                        raise RuntimeError(
                            "Video endpoint did not return HTTP 206 for a "
                            f"byte-range request (received {response.status_code})."
                        )

                    content_type = response.headers.get("Content-Type", "")
                    if "video/mp4" not in content_type.lower():
                        raise RuntimeError(
                            "Video endpoint did not identify the response as video/mp4."
                        )

                    content_range = response.headers.get("Content-Range", "")
                    match = CONTENT_RANGE_RE.fullmatch(content_range)
                    if not match:
                        raise RuntimeError(
                            "Video response is missing a valid Content-Range header."
                        )

                    actual_start, actual_end, actual_total = map(int, match.groups())
                    expected_end = min(end, actual_total - 1)
                    if actual_start != start or actual_end != expected_end:
                        raise RuntimeError(
                            "Video server returned a byte range different from the request."
                        )
                    if total_size is None:
                        total_size = actual_total
                        if total_size <= 0 or total_size > MAX_FILE_BYTES:
                            raise RuntimeError(
                                f"Video size is outside the configured limit ({MAX_FILE_BYTES} bytes)."
                            )
                    elif actual_total != total_size:
                        raise RuntimeError(
                            "Video size changed during download; refusing to combine chunks."
                        )

                    chunk = response.content
                    expected_length = actual_end - actual_start + 1
                    if len(chunk) != expected_length:
                        raise RuntimeError(
                            "Downloaded chunk length does not match Content-Range."
                        )

                    if start == 0 and (len(chunk) < 8 or chunk[4:8] != b"ftyp"):
                        raise RuntimeError(
                            "The downloaded content does not have an MP4 signature."
                        )

                    output.write(chunk)
                    bytes_written += len(chunk)
                finally:
                    response.close()

                start = actual_end + 1
                print(
                    f"\r[DOWNLOAD] {bytes_written:,} / {total_size:,} bytes",
                    end="",
                    flush=True,
                )

                successful_ranges += 1
                if (
                    successful_ranges >= CHUNK_GROW_AFTER_SUCCESSES
                    and range_size < CHUNK_SIZE
                ):
                    range_size = min(CHUNK_SIZE, range_size * 2)
                    successful_ranges = 0
                    print(
                        f"\n[DOWNLOAD] Ranges stable; increasing to "
                        f"{range_size:,} bytes.",
                        flush=True,
                    )

        if total_size is None or bytes_written != total_size:
            raise RuntimeError("MP4 download ended before all bytes were received.")

        temporary.replace(destination)
        print()
        return {
            "status": "success",
            "path": str(destination),
            "size_bytes": bytes_written,
        }

    except Exception:
        if temporary.is_file():
            if temporary.stat().st_size < 8:
                temporary.unlink()
            else:
                with temporary.open("rb") as partial:
                    has_mp4_signature = partial.read(8)[4:8] == b"ftyp"
                if not has_mp4_signature:
                    temporary.unlink()
                else:
                    print(
                        f"\n[DOWNLOAD] Keeping {temporary.stat().st_size:,} "
                        "verified bytes to resume on the next run.",
                        flush=True,
                    )
        raise


def _download_transcript(
    recording: dict,
    recording_id: str,
    token: str,
    output_dir: Path,
) -> dict:
    generated = recording.get("isTranscriptGenerated") is True
    enabled = recording.get("isTranscriptionEnabled")

    if not generated:
        return {
            "status": "not_generated",
            "reason": "The inventory says the transcript has not been generated.",
        }

    transcript_url = recording.get("transcriptionDownloadUrl")
    if not transcript_url:
        transcript_url = _build_gateway_url(
            TRANSCRIPT_PATH_TEMPLATE, recording_id
        )

    parsed = urlparse(transcript_url)
    if parsed.scheme != "https" or not parsed.hostname:
        return {
            "status": "unavailable",
            "reason": "Transcript URL is missing or is not HTTPS.",
        }

    headers = {"Accept": "application/json, text/plain, application/xml"}
    if TRANSCRIPT_AUTH == "bearer":
        # Do not send the gateway bearer token to a different host/CDN.
        gateway_host = urlparse(BASE_URL).hostname
        if parsed.hostname == gateway_host:
            headers["Authorization"] = f"Bearer {token}"
    elif TRANSCRIPT_AUTH != "none":
        return {
            "status": "configuration_error",
            "reason": "BRAIN_TRANSCRIPT_AUTH must be 'bearer' or 'none'.",
        }

    try:
        response = requests.get(
            transcript_url,
            headers=headers,
            timeout=(30, 120),
            allow_redirects=False,
        )
    except requests.RequestException:
        return {
            "status": "failed",
            "reason": "Network error while requesting the transcript.",
        }

    try:
        if response.status_code == 404:
            return {
                "status": "unavailable",
                "reason": "The configured transcript endpoint returned HTTP 404.",
            }
        if response.status_code in (401, 403):
            return {
                "status": "access_denied",
                "reason": f"Transcript endpoint returned HTTP {response.status_code}.",
            }
        if response.status_code != 200:
            return {
                "status": "failed",
                "reason": f"Transcript endpoint returned HTTP {response.status_code}.",
            }

        content_type = response.headers.get("Content-Type", "").lower()
        if "text/html" in content_type:
            return {
                "status": "failed",
                "reason": "Transcript endpoint returned HTML instead of transcript data.",
            }

        body = response.content
        if not body:
            return {"status": "failed", "reason": "Transcript response was empty."}

        if "json" in content_type:
            extension = ".json"
        elif "xml" in content_type:
            extension = ".xml"
        elif "text" in content_type:
            extension = ".txt"
        else:
            extension = ".bin"

        destination = output_dir / f"original_transcript{extension}"
        temporary = destination.with_name(destination.name + ".part")
        temporary.write_bytes(body)
        temporary.replace(destination)

        return {
            "status": "success",
            "path": str(destination),
            "size_bytes": len(body),
            "content_type": content_type or "not supplied",
        }
    finally:
        response.close()


def download_one_recording(
    recording: dict,
    token: str,
    output_dir: Path,
    recording_number: int = 1,
) -> dict:
    """Download MP4, attempt original transcript, and write metadata JSON."""
    if not BASE_URL:
        raise RuntimeError("BRAIN_GATEWAY_URL is missing from .env.")

    recording_id = _safe_recording_id(recording)
    output_dir.mkdir(parents=True, exist_ok=True)

    video_url = _build_gateway_url(VIDEO_PATH_TEMPLATE, recording_id)
    print(f"[INFO] Downloading recording ID: {recording_id}")

    mp4_result = _download_video_in_ranges(
        video_url,
        token,
        output_dir / "original.mp4",
    )

    transcript_result = _download_transcript(
        recording,
        recording_id,
        token,
        output_dir,
    )

    metadata = {
        "recording_number": recording_number,
        "recording_id": recording_id,
        "recording_title": recording.get("topic") or recording.get("title"),
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "transcription_enabled": recording.get("isTranscriptionEnabled"),
        "transcript_generated": recording.get("isTranscriptGenerated"),
        "mp4": mp4_result,
        "original_transcript": transcript_result,
        "processing_stage": "part_1_original_download",
    }

    metadata_path = output_dir / "metadata.json"
    with metadata_path.open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4, ensure_ascii=False)

    print(f"[SUCCESS] Metadata saved: {metadata_path}")
    return metadata
