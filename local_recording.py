import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import threading
import uuid
from pathlib import Path
from typing import BinaryIO

from project_config import get_ffmpeg_bin


MAX_LOCAL_VIDEO_BYTES = 1024 * 1024 * 1024
UPLOAD_CHUNK_BYTES = 1024 * 1024
LOCAL_VIDEO_PATH_ENV = "ZOHOMEETINGIQ_LOCAL_VIDEO_PATH"

_jobs: dict[str, dict[str, object]] = {}
_jobs_lock = threading.Lock()
_processing_lock = threading.Lock()


class InvalidLocalVideo(ValueError):
    pass


def save_uploaded_video(file_handle: BinaryIO, filename: str) -> Path:
    if Path(filename or "").suffix.lower() != ".mp4":
        raise InvalidLocalVideo("Choose an MP4 video file.")

    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix="zohomeetingiq-upload-",
            suffix=".mp4",
            delete=False,
        ) as temp_file:
            temp_path = Path(temp_file.name)
            total_bytes = 0
            file_handle.seek(0)
            while True:
                chunk = file_handle.read(UPLOAD_CHUNK_BYTES)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > MAX_LOCAL_VIDEO_BYTES:
                    raise InvalidLocalVideo(
                        "The MP4 exceeds the 1 GiB local-upload limit."
                    )
                temp_file.write(chunk)

        if total_bytes == 0:
            raise InvalidLocalVideo("The selected MP4 is empty.")
        return temp_path
    except Exception:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
        raise


def configured_local_video_path() -> Path:
    configured_path = os.environ.get(
        "ZOHOMEETINGIQ_LOCAL_VIDEO_PATH",
        "",
    ).strip()
    if not configured_path:
        raise InvalidLocalVideo(
            f"No upload was provided and {LOCAL_VIDEO_PATH_ENV} is not set."
        )
    return Path(configured_path).expanduser().resolve()


def validate_video_file(video_path: Path) -> None:
    if not video_path.is_file():
        raise InvalidLocalVideo(f"Local video does not exist: {video_path}")
    if video_path.suffix.lower() != ".mp4":
        raise InvalidLocalVideo("The local video path must end in .mp4.")
    if video_path.stat().st_size == 0:
        raise InvalidLocalVideo("The local MP4 is empty.")
    if video_path.stat().st_size > MAX_LOCAL_VIDEO_BYTES:
        raise InvalidLocalVideo("The local MP4 exceeds the 1 GiB size limit.")

    ffmpeg_bin = get_ffmpeg_bin()
    if ffmpeg_bin is None:
        raise RuntimeError("FFmpeg and FFprobe are required to validate local MP4 files.")

    ffprobe_name = "ffprobe.exe" if os.name == "nt" else "ffprobe"
    ffprobe_path = ffmpeg_bin / ffprobe_name
    if not ffprobe_path.is_file():
        raise RuntimeError(f"FFprobe was not found: {ffprobe_path}")

    try:
        result = subprocess.run(
            [
                str(ffprobe_path),
                "-v",
                "error",
                "-show_entries",
                "stream=codec_type",
                "-of",
                "json",
                str(video_path),
            ],
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
        )
    except subprocess.TimeoutExpired as exc:
        raise InvalidLocalVideo("FFprobe timed out while reading the local MP4.") from exc

    if result.returncode != 0:
        raise InvalidLocalVideo("FFprobe could not read the selected MP4.")

    try:
        streams = json.loads(result.stdout).get("streams", [])
    except (json.JSONDecodeError, AttributeError, TypeError) as exc:
        raise InvalidLocalVideo("FFprobe returned invalid media metadata.") from exc

    stream_types = {
        stream.get("codec_type")
        for stream in streams
        if isinstance(stream, dict)
    }
    if "video" not in stream_types:
        raise InvalidLocalVideo("The selected MP4 has no video stream.")
    if "audio" not in stream_types:
        raise InvalidLocalVideo("The selected MP4 has no audio stream.")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file_handle:
        for chunk in iter(lambda: file_handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _local_title(filename: str) -> str:
    title = Path(filename).stem
    title = "".join(character for character in title if character.isprintable()).strip()
    return title[:120] or "Local recording"


def _process_local_video(video_path: Path) -> dict[str, object]:
    import auto_main

    validate_video_file(video_path)
    content_hash = _sha256_file(video_path)
    recording_id = f"local_{content_hash}"
    title = _local_title(video_path.name)
    output_dir = auto_main.make_processing_dir(recording_id)
    output_dir.mkdir(parents=True, exist_ok=True)
    stored_video = output_dir / "original.mp4"

    if stored_video.is_file():
        if _sha256_file(stored_video) != content_hash:
            raise FileExistsError(
                f"Stored local video does not match recording ID {recording_id}."
            )
    else:
        shutil.copy2(video_path, stored_video)

    result = auto_main.process_recording(
        {"id": recording_id, "topic": title},
        token="",
        base_root=auto_main.RECORDINGS_ROOT,
    )
    return {
        "recording_id": result["recording_id"],
        "title": result["title"],
        "processing_status": result["status"],
        "source": "local",
    }


def _process_selected_zoho_recording(recording_id: str) -> dict[str, object]:
    import auto_main

    token = auto_main.get_access_token()
    _, recordings = auto_main.get_recordings(token)
    selected_recording = None
    for recording in recordings:
        try:
            if auto_main.normalize_recording_id(recording) == recording_id:
                selected_recording = recording
                break
        except ValueError:
            continue

    if selected_recording is None:
        raise FileNotFoundError(
            f"Selected Zoho recording {recording_id} was not found in the API inventory."
        )

    result = auto_main.process_recording(
        selected_recording,
        token=token,
        base_root=auto_main.RECORDINGS_ROOT,
    )
    return {
        "recording_id": result["recording_id"],
        "title": result["title"],
        "processing_status": result["status"],
        "source": "zoho",
    }


def create_processing_job(
    source: str,
    fallback_used: bool = False,
    fallback_reason: str | None = None,
) -> str:
    job_id = str(uuid.uuid4())
    with _jobs_lock:
        _jobs[job_id] = {
            "job_id": job_id,
            "status": "queued",
            "source": source,
            "fallback_used": fallback_used,
            "fallback_reason": fallback_reason,
            "result": None,
            "error": None,
        }
    return job_id


def get_processing_job(job_id: str) -> dict[str, object] | None:
    with _jobs_lock:
        job = _jobs.get(job_id)
        return dict(job) if job is not None else None


def run_processing_job(
    job_id: str,
    video_path: Path | None,
    cleanup_video_path: bool,
    fallback_recording_id: str | None,
    fallback_reason: str | None,
) -> None:
    with _jobs_lock:
        job = _jobs.get(job_id)
        if job is None:
            raise KeyError(f"Unknown processing job: {job_id}")
        job["status"] = "processing"

    try:
        with _processing_lock:
            if video_path is not None:
                result = _process_local_video(video_path)
            else:
                if not fallback_recording_id:
                    raise ValueError("A selected Zoho recording ID is required for fallback.")
                result = _process_selected_zoho_recording(fallback_recording_id)
                result["fallback_used"] = True
                result["fallback_reason"] = fallback_reason

        with _jobs_lock:
            job = _jobs[job_id]
            job["status"] = "completed"
            job["result"] = result
    except Exception as exc:
        print(f"[LOCAL RECORDING][ERROR] Job {job_id} failed: {exc}")
        with _jobs_lock:
            job = _jobs[job_id]
            job["status"] = "failed"
            job["error"] = str(exc)
    finally:
        if cleanup_video_path and video_path is not None:
            try:
                video_path.unlink(missing_ok=True)
            except OSError as exc:
                print(
                    f"[LOCAL RECORDING][WARNING] Could not remove temporary "
                    f"upload {video_path}: {exc}"
                )
                with _jobs_lock:
                    job = _jobs[job_id]
                    job["cleanup_warning"] = str(exc)
