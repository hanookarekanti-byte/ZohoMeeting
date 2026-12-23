"""
Download one Brain–Zoho recording and, if available, its original transcript.

Video downloads use HTTP byte ranges and validate Content-Range and the MP4
container signature. Tokens are never written to disk or printed.
"""

import json
import math
import os
import re
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from urllib.parse import quote, urljoin, urlparse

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
RETRYABLE_STATUS_CODES = {408, 425, 429, 500, 502, 503, 504}
CHUNK_GROW_AFTER_SUCCESSES = 4
MIN_RETRY_BACKOFF_SECONDS = 5
MAX_RETRY_BACKOFF_SECONDS = 300
MAX_PERSISTENT_RANGE_FAILURES = 6
MAX_DOWNLOAD_ATTEMPTS_SECONDS = 20 * 60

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


def _retry_after_seconds(response) -> float | None:
    value = response.headers.get("Retry-After")
    if not value:
        return None
    try:
        delay = float(value)
    except (TypeError, ValueError):
        try:
            retry_at = parsedate_to_datetime(value)
            if retry_at.tzinfo is None:
                retry_at = retry_at.replace(tzinfo=timezone.utc)
            delay = (retry_at - datetime.now(timezone.utc)).total_seconds()
        except (TypeError, ValueError, OverflowError):
            return None
    if not math.isfinite(delay) or delay < 0:
        return None
    return delay


def _try_full_stream_download(
    video_url: str,
    token: str,
    output,
) -> tuple[int | None, float | None]:
    """Try a full streamed response when byte-range requests fail at byte zero."""
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "video/mp4",
        "Accept-Encoding": "identity",
    }
    gateway_host = urlparse(BASE_URL).hostname
    current_url = video_url

    for redirect_count in range(6):
        try:
            response = requests.get(
                current_url,
                headers=dict(headers),
                timeout=(30, 180),
                allow_redirects=False,
                stream=True,
            )
        except requests.RequestException:
            print(
                "\n[DOWNLOAD] Full-stream fallback had a network error.",
                flush=True,
            )
            return None, None

        if response.status_code not in (301, 302, 303, 307, 308):
            break

        location = response.headers.get("Location")
        response.close()
        if not location or redirect_count == 5:
            raise RuntimeError(
                "Full-stream fallback returned an invalid or excessive redirect."
            )
        current_url = urljoin(current_url, location)
        redirected = urlparse(current_url)
        if redirected.scheme != "https" or not redirected.hostname:
            raise RuntimeError(
                "Full-stream fallback redirected to a non-HTTPS URL."
            )
        if redirected.hostname != gateway_host:
            headers.pop("Authorization", None)
    else:
        raise RuntimeError("Full-stream fallback exceeded the redirect limit.")

    try:
        if response.status_code in RETRYABLE_STATUS_CODES:
            retry_after = _retry_after_seconds(response)
            print(
                "\n[DOWNLOAD] Full-stream fallback returned HTTP {}; "
                "will keep retrying.".format(response.status_code),
                flush=True,
            )
            return None, retry_after

        if response.status_code == 416:
            print(
                "\n[DOWNLOAD] Full-stream fallback returned HTTP 416; "
                "retrying with byte ranges.",
                flush=True,
            )
            return None, None

        if response.status_code != 200:
            raise RuntimeError(
                "Full-stream fallback expected HTTP 200, received {}.".format(
                    response.status_code
                )
            )
        content_type = response.headers.get("Content-Type", "")
        if "video/mp4" not in content_type.lower():
            raise RuntimeError(
                "Full-stream fallback did not identify its response as video/mp4."
            )

        content_length_header = response.headers.get("Content-Length")
        content_length = None
        if content_length_header is not None:
            try:
                content_length = int(content_length_header)
            except ValueError:
                raise RuntimeError(
                    "Full-stream fallback returned an invalid Content-Length."
                ) from None
            if content_length <= 0 or content_length > MAX_FILE_BYTES:
                raise RuntimeError(
                    "Full-stream fallback size is outside the configured limit."
                )

        output.seek(0)
        output.truncate()
        bytes_written = 0
        signature = bytearray()
        try:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if not chunk:
                    continue
                if len(signature) < 8:
                    signature.extend(chunk[: 8 - len(signature)])
                bytes_written += len(chunk)
                if bytes_written > MAX_FILE_BYTES:
                    raise RuntimeError(
                        "Full-stream fallback exceeded the configured file size limit."
                    )
                output.write(chunk)
        except requests.RequestException:
            output.seek(0)
            output.truncate()
            print(
                "\n[DOWNLOAD] Full-stream fallback was interrupted; "
                "retrying the recording.",
                flush=True,
            )
            return None, None

        if (
            bytes_written == 0
            or bytes(signature[4:8]) != b"ftyp"
        ):
            raise RuntimeError(
                "Full-stream fallback content does not have an MP4 signature."
            )
        if content_length is not None and bytes_written != content_length:
            output.seek(0)
            output.truncate()
            print(
                "\n[DOWNLOAD] Full-stream fallback ended before Content-Length; "
                "retrying the recording.",
                flush=True,
            )
            return None, None

        output.flush()
        return bytes_written, None
    finally:
        response.close()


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
    persistent_failures = 0
    full_stream_fallback_attempts = 0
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
            download_started_at = time.monotonic()

            while total_size is None or start < total_size:
                if time.monotonic() - download_started_at >= MAX_DOWNLOAD_ATTEMPTS_SECONDS:
                    raise RuntimeError(
                        "Zoho video download exceeded the 20-minute retry deadline."
                    )
                end = start + range_size - 1
                if total_size is not None:
                    end = min(end, total_size - 1)

                headers = dict(headers_base)
                headers["Range"] = f"bytes={start}-{end}"
                response = None
                retryable_failure = None
                retry_after_delay = None

                for attempt in range(MAX_RANGE_ATTEMPTS):
                    try:
                        response = requests.get(
                            video_url,
                            headers=headers,
                            timeout=(30, 180),
                            allow_redirects=False,
                        )
                    except requests.RequestException:
                        retry_after_delay = None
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
                    ):
                        status_code = response.status_code
                        retry_after_delay = _retry_after_seconds(response)
                        if attempt + 1 < MAX_RANGE_ATTEMPTS:
                            retry_delay = (
                                retry_after_delay
                                if retry_after_delay is not None
                                else attempt + 1
                            )
                            response.close()
                            print(
                                f"\n[DOWNLOAD] HTTP {status_code}; retrying range "
                                f"({attempt + 2}/{MAX_RANGE_ATTEMPTS}).",
                                flush=True,
                            )
                            time.sleep(retry_delay)
                            continue
                        retryable_failure = f"HTTP {status_code}"
                        response.close()
                        response = None
                        break
                    break

                if retryable_failure:
                    if start == 0 and (
                        full_stream_fallback_attempts == 0
                        or (
                            range_size == MIN_CHUNK_SIZE
                            and persistent_failures > 0
                            and persistent_failures % 3 == 0
                        )
                    ):
                        full_stream_fallback_attempts += 1
                        full_stream_size, full_stream_retry_after = (
                            _try_full_stream_download(
                                video_url,
                                token,
                                output,
                            )
                        )
                        if full_stream_size is not None:
                            total_size = full_stream_size
                            bytes_written = full_stream_size
                            start = full_stream_size
                            print(
                                "\n[DOWNLOAD] Full-stream fallback completed: "
                                "{:,} bytes.".format(full_stream_size),
                                flush=True,
                            )
                            break
                        if full_stream_retry_after is not None:
                            retry_after_delay = full_stream_retry_after

                    if range_size > MIN_CHUNK_SIZE:
                        if retry_after_delay is not None:
                            time.sleep(retry_after_delay)
                        smaller_range = max(MIN_CHUNK_SIZE, range_size // 2)
                        print(
                            f"\n[DOWNLOAD] {retryable_failure} at byte {start:,}; "
                            f"reducing range to {smaller_range:,} bytes and retrying.",
                            flush=True,
                        )
                        range_size = smaller_range
                        continue
                    persistent_failures += 1
                    if (
                        start == 0
                        and persistent_failures >= MAX_PERSISTENT_RANGE_FAILURES
                    ):
                        raise RuntimeError(
                            "Zoho video download persisted with HTTP 502 "
                            "for byte 0; skipping this recording."
                        )
                    backoff_seconds = min(
                        MIN_RETRY_BACKOFF_SECONDS
                        * (2 ** min(persistent_failures - 1, 6)),
                        MAX_RETRY_BACKOFF_SECONDS,
                    )
                    if retry_after_delay is not None:
                        backoff_seconds = max(
                            backoff_seconds,
                            math.ceil(retry_after_delay),
                        )
                    print(
                        f"\n[DOWNLOAD] {retryable_failure} persisted at byte "
                        f"{start:,}; retrying this range automatically in "
                        f"{backoff_seconds}s.",
                        flush=True,
                    )
                    time.sleep(backoff_seconds)
                    continue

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
                persistent_failures = 0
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
    video_result: dict | None = None,
) -> dict:
    """Download MP4, attempt original transcript, and write metadata JSON."""
    if not BASE_URL:
        raise RuntimeError("BRAIN_GATEWAY_URL is missing from .env.")

    recording_id = _safe_recording_id(recording)
    output_dir.mkdir(parents=True, exist_ok=True)

    video_url = _build_gateway_url(VIDEO_PATH_TEMPLATE, recording_id)
    print(f"[INFO] Downloading recording ID: {recording_id}")

    if video_result is None:
        mp4_result = _download_video_in_ranges(
            video_url,
            token,
            output_dir / "original.mp4",
        )
    else:
        expected_path = (output_dir / "original.mp4").resolve()
        provided_path = Path(video_result.get("path", "")).resolve()
        if (
            video_result.get("status") != "success"
            or provided_path != expected_path
            or not expected_path.is_file()
            or video_result.get("size_bytes") != expected_path.stat().st_size
        ):
            raise RuntimeError(
                "The pre-downloaded MP4 does not match the expected output file."
            )
        mp4_result = dict(video_result)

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
