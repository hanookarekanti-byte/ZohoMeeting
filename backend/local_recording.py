import hashlib
import json
import os
import socket
import subprocess
import tempfile
import threading
import uuid
from pathlib import Path
from typing import BinaryIO, Mapping

from project_config import get_ffmpeg_bin
from log_utils import sanitize_log_text, sanitized_console_output


MAX_LOCAL_VIDEO_BYTES = 1024 * 1024 * 1024
UPLOAD_CHUNK_BYTES = 1024 * 1024
LOCAL_VIDEO_PATH_ENV = "ZOHOMEETINGIQ_LOCAL_VIDEO_PATH"

_processing_lock = threading.Lock()
PROCESSING_JOB_LEASE_SECONDS = 300
PROCESSING_JOB_RETRY_DELAY_SECONDS = 30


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


def local_recording_title(filename: str) -> str:
    title = Path(filename).stem
    title = "".join(character for character in title if character.isprintable()).strip()
    return title[:120] or "Local recording"


def _process_local_video(
    video_path: Path,
    progress_callback=None,
    recording_title: str | None = None,
    recording_id: str | None = None,
    preserve_source_on_failure: bool = False,
) -> dict[str, object]:
    from zoho_hybrid_pipeline import pipeline

    validate_video_file(video_path)
    recording_id = recording_id or f"local_{_sha256_file(video_path)}"
    title = local_recording_title(recording_title or video_path.name)
    with sanitized_console_output():
        result = pipeline.process_recording(
            {"id": recording_id, "topic": title},
            token="",
            source_video=video_path,
            progress_callback=progress_callback,
            force_reprocess=True,
            preserve_source_on_failure=preserve_source_on_failure,
        )
    if result.get("status") not in {
        "processed",
        "skipped",
        "skipped_no_audio",
        "skipped_no_speech",
        "skipped_no_speakers",
    }:
        raise RuntimeError(
            result.get("error")
            or result.get("reason")
            or "The local video did not complete processing."
        )
    return {
        "recording_id": result["recording_id"],
        "title": result["title"],
        "processing_status": result["status"],
        "source": "local",
    }


def _process_selected_zoho_recording(
    recording_id: str,
    progress_callback=None,
) -> dict[str, object]:
    from zoho_hybrid_pipeline import pipeline

    token = pipeline.get_access_token()
    _, recordings = pipeline.get_recordings(token)
    selected_recording = None
    for recording in recordings:
        try:
            if pipeline._recording_id(recording) == recording_id:
                selected_recording = recording
                break
        except ValueError:
            continue

    if selected_recording is None:
        raise FileNotFoundError(
            f"Selected Zoho recording {recording_id} was not found in the API inventory."
        )

    with sanitized_console_output():
        result = pipeline.process_recording(
            selected_recording,
            token=token,
            progress_callback=progress_callback,
        )
    return {
        "recording_id": result["recording_id"],
        "title": result["title"],
        "processing_status": result["status"],
        "source": "zoho",
    }


def create_processing_job(
    owner_id: str,
    source: str,
    payload: Mapping,
    fallback_used: bool = False,
    fallback_reason: str | None = None,
) -> str:
    job_id = str(uuid.uuid4())
    from postgresql_store import enqueue_processing_job

    enqueue_processing_job(
        job_id,
        owner_id,
        source,
        payload,
        fallback_used=fallback_used,
        fallback_reason=fallback_reason,
    )
    return job_id


def get_processing_job(job_id: str, owner_id: str) -> dict | None:
    from postgresql_store import get_processing_job as load_processing_job

    return load_processing_job(job_id, owner_id)


def get_next_active_processing_job(owner_id: str) -> dict | None:
    from postgresql_store import get_next_active_processing_job as load_active_job

    return load_active_job(owner_id)


def _delete_job_source_video(payload: Mapping) -> None:
    meeting_id = str(payload.get("meeting_id") or "").strip()
    if not meeting_id:
        return
    try:
        from postgresql_store import clear_meeting_source_video
        from r2_store import delete_meeting_video

        delete_meeting_video(meeting_id)
        clear_meeting_source_video(meeting_id)
    except Exception as cleanup_error:
        safe_error = sanitize_log_text(cleanup_error)
        print(
            "[LOCAL RECORDING][CLEANUP ERROR] Could not remove source video "
            f"for {meeting_id}: {safe_error}",
            flush=True,
        )
        try:
            from postgresql_store import mark_meeting_source_video_cleanup_pending

            mark_meeting_source_video_cleanup_pending(meeting_id, safe_error)
        except Exception as status_error:
            print(
                "[LOCAL RECORDING][STATUS ERROR] Could not persist source "
                f"cleanup state for {meeting_id}: "
                f"{sanitize_log_text(status_error)}",
                flush=True,
            )


def _reap_exhausted_jobs() -> None:
    from postgresql_store import fail_exhausted_processing_jobs, mark_meeting_failed

    for row in fail_exhausted_processing_jobs():
        payload = row.get("payload") or {}
        job_id = str(row.get("id") or "")
        error = "Worker lease expired after maximum processing attempts."
        print(
            f"[LOCAL RECORDING][ERROR] Job {job_id} exhausted its retries.",
            flush=True,
        )
        _delete_job_source_video(payload)
        meeting_id = str(payload.get("meeting_id") or "").strip()
        if meeting_id:
            mark_meeting_failed(meeting_id, error, stage="worker_recovery")


def run_processing_job(job: Mapping, worker_id: str) -> None:
    from postgresql_store import (
        complete_processing_job,
        extend_processing_job_lease,
        get_meeting_processing_status,
        mark_meeting_failed,
        mark_meeting_processing,
        retry_or_fail_processing_job,
        update_processing_job_progress,
    )

    job_id = str(job["id"])
    payload = job.get("payload") or {}
    meeting_id = str(payload.get("meeting_id") or "").strip() or None
    max_attempts = int(job.get("max_attempts") or 3)
    stop_heartbeat = threading.Event()
    current_stage = {"value": "audio_preparation"}

    def heartbeat() -> None:
        while not stop_heartbeat.wait(PROCESSING_JOB_LEASE_SECONDS // 3):
            try:
                extended = extend_processing_job_lease(
                    job_id,
                    worker_id,
                    lease_seconds=PROCESSING_JOB_LEASE_SECONDS,
                )
                if not extended:
                    print(
                        f"[LOCAL RECORDING][LEASE WARNING] Job {job_id} "
                        "is no longer owned by this worker.",
                        flush=True,
                    )
                    return
            except Exception as exc:
                print(
                    f"[LOCAL RECORDING][LEASE ERROR] Job {job_id}: "
                    f"{sanitize_log_text(exc)}",
                    flush=True,
                )

    heartbeat_thread = threading.Thread(
        target=heartbeat,
        name=f"processing-job-heartbeat-{job_id}",
        daemon=True,
    )
    heartbeat_thread.start()

    def update_progress(event: dict) -> None:
        stage = str(event.get("stage") or "").strip() or "processing"
        current_stage["value"] = stage
        stage_status = str(event.get("status") or "").strip() or "running"
        progress_percent = int(event.get("progress_percent", 0))
        update_processing_job_progress(
            job_id,
            worker_id,
            stage=stage,
            stage_status=stage_status,
            progress_percent=progress_percent,
            lease_seconds=PROCESSING_JOB_LEASE_SECONDS,
        )

    try:
        if meeting_id:
            existing_meeting = get_meeting_processing_status(meeting_id)
            if existing_meeting and existing_meeting["status"] in {
                "processed",
                "skipped_no_audio",
                "skipped_no_speech",
                "skipped_no_speakers",
            }:
                _delete_job_source_video(payload)
                complete_processing_job(
                    job_id,
                    worker_id,
                    {
                        "recording_id": meeting_id,
                        "title": existing_meeting["title"],
                        "processing_status": existing_meeting["status"],
                        "source": payload.get("source", "r2"),
                    },
                )
                return
            mark_meeting_processing(meeting_id)

        with _processing_lock:
            r2_video = payload.get("r2_video")
            if isinstance(r2_video, dict):
                from r2_store import materialize_meeting_video

                bucket = str(r2_video.get("bucket") or "").strip()
                key = str(r2_video.get("key") or "").strip()
                if not bucket or not key:
                    raise ValueError("R2 processing requires a bucket and object key.")
                with materialize_meeting_video(bucket, key) as r2_video_path:
                    result = _process_local_video(
                        r2_video_path,
                        update_progress,
                        recording_title=str(payload.get("recording_title") or ""),
                        recording_id=meeting_id,
                        preserve_source_on_failure=True,
                    )
                result["source"] = "r2"
            else:
                fallback_recording_id = str(
                    payload.get("fallback_recording_id") or ""
                ).strip()
                if not fallback_recording_id:
                    raise ValueError(
                        "A selected Zoho recording ID is required for fallback."
                    )
                result = _process_selected_zoho_recording(
                    fallback_recording_id,
                    progress_callback=update_progress,
                )
                result["fallback_used"] = bool(job.get("fallback_used"))
                result["fallback_reason"] = job.get("fallback_reason")

        completed_statuses = {
            "processed",
            "skipped",
            "skipped_no_audio",
            "skipped_no_speech",
            "skipped_no_speakers",
        }
        if result.get("processing_status") not in completed_statuses:
            raise RuntimeError(
                result.get("error")
                or "The recording did not complete successfully."
            )
        if not complete_processing_job(job_id, worker_id, result):
            raise RuntimeError(
                "The worker lost ownership before the job result was saved."
            )
    except Exception as exc:
        safe_error = sanitize_log_text(exc)
        failed_stage = current_stage["value"]
        print(f"[LOCAL RECORDING][ERROR] Job {job_id} failed: {safe_error}")
        retry = retry_or_fail_processing_job(
            job_id,
            worker_id,
            error=safe_error,
            failed_stage=failed_stage,
            retry_delay_seconds=PROCESSING_JOB_RETRY_DELAY_SECONDS,
        )
        if retry is None:
            print(
                f"[LOCAL RECORDING][WARNING] Job {job_id} could not update "
                "its durable queue status; its lease will expire for recovery.",
                flush=True,
            )
            return
        if retry["status"] == "queued":
            print(
                f"[LOCAL RECORDING][RETRY] Job {job_id} will retry "
                f"({int(job.get('attempts') or 1)}/{max_attempts}).",
                flush=True,
            )
            if meeting_id:
                mark_meeting_processing(meeting_id)
        else:
            _delete_job_source_video(retry.get("payload") or payload)
            if meeting_id:
                mark_meeting_failed(
                    meeting_id,
                    error=safe_error,
                    stage=failed_stage,
                )
    finally:
        stop_heartbeat.set()
        heartbeat_thread.join(timeout=2)


def process_next_processing_job() -> bool:
    worker_id = f"{socket.gethostname()}-{os.getpid()}"
    _reap_exhausted_jobs()
    from postgresql_store import claim_processing_job

    job = claim_processing_job(
        worker_id,
        lease_seconds=PROCESSING_JOB_LEASE_SECONDS,
    )
    if job is None:
        return False
    print(
        f"[LOCAL RECORDING][QUEUE] Claimed job {job['id']} "
        f"(attempt {job['attempts']}/{job['max_attempts']}).",
        flush=True,
    )
    run_processing_job(job, worker_id)
    return True
