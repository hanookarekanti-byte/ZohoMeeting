"""urllib-based byte-range downloader for the Zoho gateway."""

from __future__ import annotations

import re
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urljoin, urlparse
from urllib.request import HTTPRedirectHandler, Request, build_opener

from scripts.download_zoho_recording import (
    MAX_FILE_BYTES,
    VIDEO_PATH_TEMPLATE,
    _build_gateway_url,
    _safe_recording_id,
)

CHUNK_SIZE = 4 * 1024 * 1024
MIN_CHUNK_SIZE = 64 * 1024
MAX_RANGE_ATTEMPTS = 3
MAX_REDIRECTS = 6
RETRYABLE_STATUS_CODES = {408, 425, 429, 500, 502, 503, 504}
REDIRECT_STATUS_CODES = {301, 302, 303, 307, 308}
CONTENT_RANGE_RE = re.compile(r"bytes (\d+)-(\d+)/(\d+)$")


class _NoRedirectHandler(HTTPRedirectHandler):
    def redirect_request(self, request, file, code, message, headers, new_url):
        return None


_OPENER = build_opener(_NoRedirectHandler())


def _open_response(url: str, headers: dict[str, str]):
    current_url = url
    request_headers = dict(headers)
    original_netloc = urlparse(url).netloc

    for redirect_count in range(MAX_REDIRECTS + 1):
        request = Request(current_url, headers=request_headers, method="GET")
        try:
            return _OPENER.open(request, timeout=30)
        except HTTPError as error:
            if error.code not in REDIRECT_STATUS_CODES:
                raise
            location = error.headers.get("Location")
            error.close()
            if not location or redirect_count == MAX_REDIRECTS:
                raise RuntimeError(
                    "Video endpoint returned an invalid or excessive redirect."
                ) from None

            current_url = urljoin(current_url, location)
            redirected = urlparse(current_url)
            if redirected.scheme != "https" or not redirected.hostname:
                raise RuntimeError(
                    "Video endpoint redirected to a non-HTTPS URL."
                ) from None
            if redirected.netloc != original_netloc:
                request_headers.pop("Authorization", None)

    raise RuntimeError("Video endpoint exceeded the redirect limit.")


def download_recording(
    recording: dict,
    token: str,
    destination: Path,
) -> dict:
    """Download one Zoho gateway MP4 using urllib byte ranges."""
    recording_id = _safe_recording_id(recording)
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError("Experimental destination already exists: {}".format(destination))

    destination.parent.mkdir(parents=True, exist_ok=True)
    partial_path = destination.with_name(destination.name + ".part")

    video_url = _build_gateway_url(VIDEO_PATH_TEMPLATE, recording_id)
    headers = {
        "Authorization": "Bearer " + token,
        "Accept": "video/mp4",
        "Accept-Encoding": "identity",
    }
    total_size = None
    start = 0
    if partial_path.is_file():
        start = partial_path.stat().st_size
        if start < 8:
            partial_path.unlink()
            start = 0
        else:
            with partial_path.open("rb") as partial:
                has_mp4_signature = partial.read(8)[4:8] == b"ftyp"
            if not has_mp4_signature:
                partial_path.unlink()
                start = 0
            elif start > MAX_FILE_BYTES:
                raise RuntimeError(
                    "Partial MP4 exceeds the configured file size limit."
                )

    range_size = CHUNK_SIZE
    range_count = 0
    started_at = time.monotonic()
    if start:
        print(
            "[DOWNLOAD] Resuming urllib transfer for {} at {:,} bytes."
            .format(recording_id, start),
            flush=True,
        )
    else:
        print(
            "[DOWNLOAD] Starting urllib range transfer for {}."
            .format(recording_id),
            flush=True,
        )

    try:
        with partial_path.open("ab" if start else "wb") as output:
            while total_size is None or start < total_size:
                end = start + range_size - 1
                if total_size is not None:
                    end = min(end, total_size - 1)

                range_headers = dict(headers)
                range_headers["Range"] = "bytes={}-{}".format(start, end)
                response = None
                failure = None

                for attempt in range(MAX_RANGE_ATTEMPTS):
                    try:
                        response = _open_response(video_url, range_headers)
                        break
                    except HTTPError as error:
                        failure = error
                        error.close()
                        if (
                            error.code not in RETRYABLE_STATUS_CODES
                            or attempt + 1 == MAX_RANGE_ATTEMPTS
                        ):
                            break
                        print(
                            "[DOWNLOAD] urllib HTTP {} at byte {}; retrying "
                            "range ({}/{}).".format(
                                error.code,
                                start,
                                attempt + 2,
                                MAX_RANGE_ATTEMPTS,
                            ),
                            flush=True,
                        )
                        time.sleep(attempt + 1)

                if response is None:
                    if (
                        failure is not None
                        and failure.code in RETRYABLE_STATUS_CODES
                        and range_size > MIN_CHUNK_SIZE
                    ):
                        smaller_range = max(MIN_CHUNK_SIZE, range_size // 2)
                        print(
                            "[DOWNLOAD] urllib HTTP {} persisted at byte {}; "
                            "reducing range to {:,} bytes."
                            .format(failure.code, start, smaller_range),
                            flush=True,
                        )
                        range_size = smaller_range
                        continue
                    if failure is not None:
                        raise RuntimeError(
                            "Video range request failed with HTTP {} at byte {}."
                            .format(failure.code, start)
                        ) from None
                    raise RuntimeError(
                        "Video range request failed at byte {}.".format(start)
                    )

                try:
                    if response.status != 206:
                        raise RuntimeError(
                            "Expected HTTP 206 for a byte range, received {}."
                            .format(response.status)
                        )
                    content_type = response.headers.get("Content-Type", "")
                    if "video/mp4" not in content_type.lower():
                        raise RuntimeError(
                            "Video range response did not identify as video/mp4."
                        )

                    match = CONTENT_RANGE_RE.fullmatch(
                        response.headers.get("Content-Range", "")
                    )
                    if not match:
                        raise RuntimeError(
                            "Video range response has an invalid Content-Range."
                        )
                    actual_start, actual_end, actual_total = map(int, match.groups())
                    expected_end = min(end, actual_total - 1)
                    if actual_start != start or actual_end != expected_end:
                        raise RuntimeError(
                            "Video endpoint returned a different byte range."
                        )
                    if total_size is None:
                        total_size = actual_total
                        if total_size <= 0 or total_size > MAX_FILE_BYTES:
                            raise RuntimeError(
                                "Video size is outside the configured limit."
                            )
                    elif actual_total != total_size:
                        raise RuntimeError(
                            "Video size changed during the download."
                        )

                    expected_length = actual_end - actual_start + 1
                    chunk = response.read(expected_length + 1)
                    if len(chunk) != expected_length:
                        raise RuntimeError(
                            "Video range length does not match Content-Range."
                        )
                    if start == 0 and (
                        len(chunk) < 8 or chunk[4:8] != b"ftyp"
                    ):
                        raise RuntimeError(
                            "Downloaded content does not have an MP4 signature."
                        )
                    output.write(chunk)
                finally:
                    response.close()

                start = actual_end + 1
                range_count += 1
                print(
                    "[DOWNLOAD] {} | {}/{} bytes | ranges={} | {:.1f}s"
                    .format(
                        recording_id,
                        start,
                        total_size,
                        range_count,
                        time.monotonic() - started_at,
                    ),
                    flush=True,
                )

        if total_size is None or partial_path.stat().st_size != total_size:
            raise RuntimeError(
                "Experimental MP4 download ended before all bytes arrived."
            )
        partial_path.replace(destination)
    except Exception:
        if partial_path.exists():
            has_mp4_signature = False
            if partial_path.stat().st_size >= 8:
                with partial_path.open("rb") as partial:
                    has_mp4_signature = partial.read(8)[4:8] == b"ftyp"
            if not has_mp4_signature:
                partial_path.unlink()
        raise

    return {
        "recording_id": recording_id,
        "path": str(destination),
        "bytes": total_size,
        "ranges": range_count,
        "transport": "urllib",
    }
