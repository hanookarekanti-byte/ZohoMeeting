from __future__ import annotations

import argparse
import codecs
import contextlib
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import uuid
import wave
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / "env", override=False)
load_dotenv(PROJECT_ROOT / ".env", override=False)

from project_config import DATA_DIR, ZOHO_VIDEO_DIR, get_ffmpeg_bin, zoho_video_path
from log_utils import sanitize_log_text, sanitize_log_value

from fetch_meetings import get_access_token, get_recordings

ZOHO_ASD_ROOT = PROJECT_ROOT / "Zoho_ASD_Test"
WHISPERX_SCRIPT = PROJECT_ROOT / "whisperx_full_diarization" / "run_pipeline.py"
HYBRID_SCRIPT = ZOHO_ASD_ROOT / "webcamONOFF" / "run_pipeline.py"
_VENV_BIN = "Scripts" if os.name == "nt" else "bin"
_PYTHON = "python.exe" if os.name == "nt" else "python"
HYBRID_PYTHON = Path(
    os.environ.get(
        "ZOHOMEETINGIQ_TALKNET_PYTHON",
        str(ZOHO_ASD_ROOT / ".venv-talknet" / _VENV_BIN / _PYTHON),
    )
).expanduser()
PIPELINE_ROOT = DATA_DIR / "zoho_hybrid_pipeline"
RECORDINGS_ROOT = PIPELINE_ROOT / "recordings"
CATALOG_PATH = PIPELINE_ROOT / "catalog.json"
HYBRID_OUTPUT_ROOT = Path(
    os.environ.get(
        "ZOHOMEETINGIQ_HYBRID_OUTPUT_ROOT",
        str(ZOHO_ASD_ROOT / "webcamONOFF" / "output"),
    )
).expanduser().resolve()
_ACTIVE_LOG_PATH: Path | None = None
WATCH_POLL_INTERVAL_SECONDS = 3 * 60 * 60
DOWNLOAD_RETRY_DELAY_SECONDS = WATCH_POLL_INTERVAL_SECONDS
TERMINAL_STATUSES = {
    "processed",
    "skipped_no_audio",
    "skipped_no_speech",
    "skipped_no_speakers",
}
ATTEMPT_END_STATUSES = TERMINAL_STATUSES | {"failed"}


class _TeeTextIO:
    def __init__(self, terminal, log_file):
        self.terminal = terminal
        self.log_file = log_file

    @property
    def encoding(self):
        return getattr(self.terminal, "encoding", "utf-8")

    def write(self, text: str) -> int:
        safe_text = sanitize_log_text(text)
        self.terminal.write(safe_text)
        self.log_file.write(safe_text)
        return len(text)

    def flush(self) -> None:
        self.terminal.flush()
        self.log_file.flush()

    def isatty(self) -> bool:
        return self.terminal.isatty()

    def fileno(self) -> int:
        return self.terminal.fileno()


@contextlib.contextmanager
def _tee_output(log_path: Path):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8", buffering=1) as log_file:
        stdout = sys.stdout
        stderr = sys.stderr
        with contextlib.redirect_stdout(_TeeTextIO(stdout, log_file)):
            with contextlib.redirect_stderr(_TeeTextIO(stderr, log_file)):
                yield


def _new_run_log_path(log_directory: Path) -> Path:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return Path(log_directory) / "pipeline_{}_{}.log".format(
        timestamp,
        uuid.uuid4().hex[:8],
    )


def _persist_pipeline_event(
    level: str,
    event: str,
    *,
    status: str | None = None,
    meeting_id: str | None = None,
    details: dict | None = None,
) -> None:
    event_details = dict(details or {})
    if _ACTIVE_LOG_PATH is not None and _ACTIVE_LOG_PATH.is_file():
        event_details.setdefault(
            "log_text",
            _ACTIVE_LOG_PATH.read_text(
                encoding="utf-8",
                errors="replace",
            )[-100000:],
        )
    event_details = sanitize_log_value(event_details)
    try:
        from postgresql_store import log_event

        log_event(
            level,
            "pipeline",
            event,
            status=status,
            meeting_id=meeting_id,
            details=event_details,
        )
    except Exception as error:
        print(
            "[LOG STORAGE ERROR] Could not write {} to PostgreSQL "
            "application_logs: {}: {}".format(
                event,
                type(error).__name__,
                sanitize_log_text(error),
            ),
            flush=True,
        )


def _run_logged_process(
    command: list[str],
    cwd: Path,
    environment: dict[str, str] | None = None,
) -> None:
    child_environment = dict(environment or os.environ)
    child_environment["PYTHONUNBUFFERED"] = "1"
    with subprocess.Popen(
        command,
        cwd=cwd,
        env=child_environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        bufsize=0,
    ) as process:
        if process.stdout is None:
            raise RuntimeError("Could not capture subprocess output.")
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        while True:
            chunk = process.stdout.read(4096)
            if not chunk:
                break
            text = decoder.decode(chunk)
            sys.stdout.write(text)
            sys.stdout.flush()
        remaining = decoder.decode(b"", final=True)
        if remaining:
            sys.stdout.write(remaining)
            sys.stdout.flush()
        return_code = process.wait()
    if return_code:
        raise subprocess.CalledProcessError(return_code, command)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _retry_after_seconds(value: str | None) -> float:
    if not value:
        return 0.0
    try:
        retry_at = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        if retry_at.tzinfo is None:
            retry_at = retry_at.replace(tzinfo=timezone.utc)
        return max(0.0, (retry_at - datetime.now(timezone.utc)).total_seconds())
    except (TypeError, ValueError, OverflowError):
        return 0.0


def _meeting_state(recording_id: str) -> tuple[str | None, dict]:
    from postgresql_store import connection

    try:
        with connection() as conn:
            with conn.cursor() as cursor:
                cursor.execute(
                    "SELECT status, metadata, r2_bucket, r2_object_key "
                    "FROM meetings WHERE id = %s",
                    (recording_id,),
                )
                row = cursor.fetchone()
    except Exception as error:
        raise RuntimeError(
            "Could not read the cloud processing state from PostgreSQL."
        ) from error
    if row is None:
        return None, {}
    metadata = row["metadata"] if isinstance(row["metadata"], dict) else {}
    if row["r2_bucket"] and row["r2_object_key"]:
        metadata = {
            **metadata,
            "_r2_bucket": row["r2_bucket"],
            "_r2_object_key": row["r2_object_key"],
        }
    return row["status"], metadata


def _persist_meeting_status(
    recording_id: str,
    title: str,
    status: str,
    metadata: dict,
) -> None:
    try:
        from postgresql_store import upsert_meeting

        upsert_meeting(
            recording_id,
            title,
            status=status,
            metadata=sanitize_log_value(metadata),
        )
    except Exception as error:
        print(
            "[STATUS STORAGE ERROR] Could not store {} for meeting {} in "
            "PostgreSQL: {}: {}".format(
                status,
                recording_id,
                type(error).__name__,
                sanitize_log_text(error),
            ),
            flush=True,
        )


def _publish_available_transcripts(
    recordings: list[dict],
    token: str,
) -> None:
    if not any(
        recording.get("isTranscriptGenerated") is True
        for recording in recordings
    ):
        return

    try:
        from transcriptImplementation.postgres_ingest import (
            ingest_generated_zoho_transcripts,
        )

        ingest_generated_zoho_transcripts(recordings, token)
    except Exception as error:
        print(
            "[TRANSCRIPT WARNING] Could not publish provisional Zoho "
            "transcripts; video processing will continue: {}: {}".format(
                type(error).__name__,
                sanitize_log_text(error),
            ),
            flush=True,
        )


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temporary.replace(path)


def _recording_id(recording: dict) -> str:
    value = (
        recording.get("erecordingId")
        or recording.get("id")
        or recording.get("meetingKey")
    )
    if value is None:
        raise ValueError("Recording is missing a valid recording ID.")
    value = str(value).strip().replace("/", "_").replace("\\", "_")
    if not value or not re.fullmatch(r"[A-Za-z0-9_.-]{1,200}", value):
        raise ValueError("Recording ID contains unsupported characters.")
    return value


def _recording_title(recording: dict, recording_id: str) -> str:
    return str(
        recording.get("topic")
        or recording.get("title")
        or recording.get("resourceName")
        or "Meeting {}".format(recording_id[-6:])
    )


def _recording_details(
    recording: dict,
    recording_id: str,
    title: str,
    video_path: Path,
) -> dict:
    zoho_fields = {}
    for field in (
        "meetingKey",
        "resourceName",
        "datenTime",
        "startTimeMillis",
        "duration",
        "durationInMins",
        "isTranscriptionEnabled",
        "isTranscriptGenerated",
        "isSummaryGenerated",
    ):
        value = recording.get(field)
        if isinstance(value, (str, int, float, bool)) or value is None:
            if field in recording:
                zoho_fields[field] = value
    details = {
        "recording_id": recording_id,
        "title": title,
        "duration_seconds": _duration_seconds(recording),
        "source": "zoho",
        "source_video_path": str(video_path),
        "video_size_bytes": video_path.stat().st_size,
        "captured_at_utc": _now(),
        "zoho_fields": zoho_fields,
    }
    return details


def _duration_seconds(recording: dict) -> float | None:
    try:
        duration = float(recording.get("duration"))
        if duration > 0:
            return duration / 1000 if duration > 10000 else duration
    except (TypeError, ValueError):
        pass
    try:
        minutes = float(recording.get("durationInMins"))
        return minutes * 60 if minutes > 0 else None
    except (TypeError, ValueError):
        return None


def _manifest_path(recording_id: str) -> Path:
    return RECORDINGS_ROOT / recording_id / "manifest.json"


def _load_manifest(recording_id: str) -> dict:
    path = _manifest_path(recording_id)
    if not path.is_file():
        return {
            "recording_id": recording_id,
            "status": "pending",
            "stages": {},
        }
    data = _read_json(path)
    if not isinstance(data, dict) or data.get("recording_id") != recording_id:
        raise ValueError("Invalid processing manifest: {}".format(path))
    data.setdefault("stages", {})
    return data


def _save_manifest(recording_id: str, manifest: dict) -> None:
    manifest["updated_at_utc"] = _now()
    _write_json(_manifest_path(recording_id), manifest)


def _is_window_test_complete(manifest: dict) -> bool:
    if manifest.get("status") != "window_tested":
        return False
    outputs = manifest.get("window_test_outputs")
    if not isinstance(outputs, dict):
        return False
    required = (
        outputs.get("final_json_path"),
        outputs.get("searchable_passages_path"),
        outputs.get("embedding_metadata_path"),
        outputs.get("embeddings_path"),
    )
    if not all(path and Path(path).is_file() for path in required):
        return False
    for path in required[:3]:
        data = _read_json(Path(path))
        if _without_speaker_ids(data) != data:
            return False
    return True


def _video_has_audio_stream(video_path: Path, ffmpeg_bin: Path) -> bool:
    from auto_main import video_has_audio_stream

    return video_has_audio_stream(video_path, ffmpeg_bin)


def _audio_contains_signal(audio_path: Path) -> bool:
    from auto_main import audio_contains_signal

    return audio_contains_signal(audio_path)


def _store_source_video_in_r2(
    video_path: Path,
    recording_id: str,
    *,
    replace: bool = False,
) -> dict:
    from r2_store import get_meeting_video_metadata, upload_meeting_video

    existing = get_meeting_video_metadata(recording_id)
    if (
        not replace
        and existing is not None
        and existing["bytes"] == video_path.stat().st_size
    ):
        return existing
    return upload_meeting_video(video_path, recording_id)


def _restore_source_video_from_r2(
    recording_id: str,
    video_path: Path,
) -> dict | None:
    from r2_store import download_video, get_meeting_video_metadata

    metadata = get_meeting_video_metadata(recording_id)
    if metadata is None:
        return None
    download_video(metadata["bucket"], metadata["key"], video_path)
    return metadata


def _ensure_video(
    recording: dict,
    recording_id: str,
    output_dir: Path,
    token: str,
    source_video: Path | None = None,
    *,
    reuse_r2: bool = False,
) -> Path:
    video_path = output_dir / "original.mp4"
    if video_path.is_file() and video_path.stat().st_size:
        _store_source_video_in_r2(video_path, recording_id)
        print("[REUSE] Pipeline video: {}".format(video_path))
        return video_path

    if source_video is not None:
        source_video = source_video.expanduser().resolve()
        if not source_video.is_file() or source_video.stat().st_size == 0:
            raise FileNotFoundError(
                "Local test video is missing or empty: {}".format(source_video)
            )
        _store_source_video_in_r2(source_video, recording_id)
        print(
            "[INPUT] Using the source video in the worker's temporary "
            "processing workspace."
        )
        return source_video

    output_dir.mkdir(parents=True, exist_ok=True)
    if reuse_r2:
        r2_metadata = _restore_source_video_from_r2(recording_id, video_path)
        if r2_metadata is not None:
            print(
                "[R2] Reused source video for {}: s3://{}/{} ({} bytes).".format(
                    recording_id,
                    r2_metadata["bucket"],
                    r2_metadata["key"],
                    r2_metadata["bytes"],
                ),
                flush=True,
            )
            return video_path

    download_recording = dict(recording)
    download_recording["id"] = (
        recording.get("id")
        or recording.get("erecordingId")
        or recording_id
    )

    try:
        from .urllib_downloader import (
            RetryableDownloadError,
            download_recording as download_with_urllib,
        )
        result = download_with_urllib(
            download_recording,
            token,
            video_path,
        )
        print(
            "[DOWNLOAD] urllib transport completed: {:,} bytes in {} ranges."
            .format(result["bytes"], result["ranges"]),
            flush=True,
        )
        from scripts.download_zoho_recording import download_one_recording
        download_one_recording(
            recording=download_recording,
            token=token,
            output_dir=output_dir,
            recording_number=1,
            video_result={
                "status": "success",
                "path": str(video_path),
                "size_bytes": result["bytes"],
                "transport": result["transport"],
                "ranges": result["ranges"],
            },
        )
        _store_source_video_in_r2(video_path, recording_id, replace=True)
        r2_metadata = _restore_source_video_from_r2(recording_id, video_path)
        if r2_metadata is None:
            raise RuntimeError(
                "Zoho source was uploaded, but could not be read back from R2."
            )
        print(
            "[R2] Source video stored and read back for {}: s3://{}/{}.".format(
                recording_id,
                r2_metadata["bucket"],
                r2_metadata["key"],
            ),
            flush=True,
        )
        return video_path
    except RetryableDownloadError as urllib_error:
        print(
            "[DOWNLOAD] Transient HTTP failure for {}; deferring this recording."
            .format(recording_id),
            flush=True,
        )
        raise VideoDownloadError(str(urllib_error)) from urllib_error
    except (OSError, RuntimeError) as urllib_error:
        print(
            "[DOWNLOAD] urllib transport could not download {}: {}."
            .format(recording_id, urllib_error),
            flush=True,
        )
        try:
            from scripts.download_zoho_recording import download_one_recording
            download_one_recording(
                recording=download_recording,
                token=token,
                output_dir=output_dir,
                recording_number=1,
            )
            if video_path.is_file():
                _store_source_video_in_r2(
                    video_path,
                    recording_id,
                    replace=True,
                )
                r2_metadata = _restore_source_video_from_r2(
                    recording_id,
                    video_path,
                )
                if r2_metadata is None:
                    raise RuntimeError(
                        "Zoho source was uploaded, but could not be read back from R2."
                    )
                return video_path
        except (OSError, RuntimeError) as fallback_error:
            print(
                "[DOWNLOAD] Full-stream fallback could not download {}: {}."
                .format(recording_id, fallback_error),
                flush=True,
            )
        raise VideoDownloadError(str(urllib_error)) from urllib_error


def _extract_audio(video_path: Path, output_dir: Path) -> Path:
    ffmpeg_bin = get_ffmpeg_bin()
    if ffmpeg_bin is None:
        raise FileNotFoundError("FFmpeg was not found on PATH.")
    ffmpeg_name = "ffmpeg.exe" if os.name == "nt" else "ffmpeg"
    ffmpeg_path = ffmpeg_bin / ffmpeg_name
    if not ffmpeg_path.is_file():
        raise FileNotFoundError("FFmpeg executable not found: {}".format(ffmpeg_path))

    audio_path = output_dir / "audio.wav"
    if not audio_path.is_file() or audio_path.stat().st_size == 0:
        subprocess.run(
            [
                str(ffmpeg_path),
                "-hide_banner", "-loglevel", "error", "-y",
                "-i", str(video_path), "-map", "0:a:0", "-vn",
                "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le",
                str(audio_path),
            ],
            check=True,
        )
    if not audio_path.is_file() or audio_path.stat().st_size == 0:
        raise RuntimeError("Audio extraction did not produce a usable WAV file.")
    return audio_path


def _read_whisperx_manifest(directory: Path) -> dict:
    path = directory / "manifest.json"
    if not path.is_file():
        return {}
    data = _read_json(path)
    return data if isinstance(data, dict) else {}


def _transcript_has_turns(path: Path) -> bool:
    data = _read_json(path)
    if isinstance(data, list):
        turns = data
    elif isinstance(data, dict):
        turns = data.get("conversation") or data.get("turns")
    else:
        turns = None
    return isinstance(turns, list) and bool(turns)


def _is_windows_access_violation(exit_code: int | None) -> bool:
    return (
        exit_code is not None
        and exit_code & 0xFFFFFFFF == 0xC0000005
    )


def _transcript_has_diarized_speakers(path: Path) -> bool:
    data = _read_json(path)
    if isinstance(data, list):
        turns = data
    elif isinstance(data, dict):
        speaker_ids = data.get("speaker_ids")
        if isinstance(speaker_ids, list):
            return any(str(speaker_id).strip() for speaker_id in speaker_ids)
        validation = data.get("validation")
        if isinstance(validation, dict):
            try:
                return int(validation.get("speaker_count", 0)) > 0
            except (TypeError, ValueError):
                pass
        turns = data.get("conversation") or data.get("turns")
    else:
        return False
    if not isinstance(turns, list):
        return False
    return any(
        isinstance(turn, dict) and str(turn.get("speaker_id") or "").strip()
        for turn in turns
    )


def _is_transcript_only(path: Path) -> bool:
    data = _read_json(path)
    processing = data.get("processing") if isinstance(data, dict) else None
    return (
        isinstance(processing, dict)
        and processing.get("diarization") == "disabled"
    )


def _write_transcript_only_hybrid_inputs(
    transcript_path: Path,
    output_dir: Path,
) -> Path:
    data = _read_json(transcript_path)
    source_turns = data.get("conversation") if isinstance(data, dict) else None
    if not isinstance(source_turns, list):
        raise ValueError("Transcript-only output has no conversation turns.")

    diarization_turns = []
    named_segments = []
    for source_turn in source_turns:
        if not isinstance(source_turn, dict):
            raise ValueError("Transcript-only output contains an invalid turn.")
        text = source_turn.get("text")
        if not isinstance(text, str) or not text.strip():
            continue
        try:
            start = float(source_turn["start"])
            end = float(source_turn["end"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(
                "Transcript-only output contains invalid turn timestamps."
            ) from error
        if not math.isfinite(start) or not math.isfinite(end) or end <= start:
            raise ValueError(
                "Transcript-only output contains invalid turn timestamps."
            )

        index = len(diarization_turns) + 1
        turn_id = str(source_turn.get("turn_id") or "TURN_{:04d}".format(index))
        speaker_id = "UNATTRIBUTED_TURN_{:04d}".format(index)
        normalized_text = text.strip()
        diarization_turns.append({
            "turn_id": turn_id,
            "speaker_id": speaker_id,
            "start": start,
            "end": end,
            "text": normalized_text,
            "overlap": bool(source_turn.get("overlap", False)),
        })
        named_segment = {
            "turn_id": turn_id,
            "speaker_id": speaker_id,
            "speaker_name": [],
            "start": start,
            "end": end,
            "text": normalized_text,
        }
        words = source_turn.get("words")
        if isinstance(words, list):
            named_segment["words"] = words
        named_segments.append(named_segment)

    if not diarization_turns:
        raise ValueError("Transcript-only output contains no usable turns.")

    _write_json(output_dir / "diarization.json", {"turns": diarization_turns})
    named_path = output_dir / "diarization_named.json"
    _write_json(named_path, named_segments)
    return named_path


def _select_speech_window(
    transcript_path: Path,
    source_duration: float,
    requested_duration: float,
) -> dict[str, float | int]:
    if not math.isfinite(source_duration) or source_duration <= 0:
        raise ValueError("Source duration must be finite and greater than zero.")
    if not math.isfinite(requested_duration) or requested_duration <= 0:
        raise ValueError("Test-window duration must be finite and greater than zero.")

    transcript = _read_json(transcript_path)
    if not isinstance(transcript, dict):
        raise ValueError("WhisperX transcript must be a JSON object.")
    turns = transcript.get("conversation") or transcript.get("turns")
    if not isinstance(turns, list):
        raise NoSpeechDetected("WhisperX transcript contains no timed conversation turns.")

    duration = min(source_duration, requested_duration)
    max_start = max(0.0, source_duration - duration)
    candidates = {0.0, max_start}
    eligible_turns = []
    for index, turn in enumerate(turns, start=1):
        if not isinstance(turn, dict):
            raise ValueError("WhisperX turn {} must be a JSON object.".format(index))
        speaker_id = str(turn.get("speaker_id") or "").strip()
        if not speaker_id:
            continue
        try:
            start = float(turn["start"])
            end = float(turn["end"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(
                "WhisperX turn {} has invalid timestamps.".format(index)
            ) from error
        if not math.isfinite(start) or not math.isfinite(end) or end <= start:
            raise ValueError(
                "WhisperX turn {} has an invalid time range.".format(index)
            )
        text = turn.get("text")
        if not isinstance(text, str):
            raise ValueError("WhisperX turn {} text must be a string.".format(index))
        words = turn.get("words")
        word_ranges = []
        if isinstance(words, list):
            for word_index, word in enumerate(words, start=1):
                if not isinstance(word, dict):
                    raise ValueError(
                        "WhisperX turn {} word {} must be a JSON object.".format(
                            index,
                            word_index,
                        )
                    )
                try:
                    word_start = float(word["start"])
                    word_end = float(word["end"])
                except (KeyError, TypeError, ValueError) as error:
                    raise ValueError(
                        "WhisperX turn {} word {} has invalid timestamps.".format(
                            index,
                            word_index,
                        )
                    ) from error
                if (
                    not math.isfinite(word_start)
                    or not math.isfinite(word_end)
                    or word_end <= word_start
                ):
                    raise ValueError(
                        "WhisperX turn {} word {} has an invalid time range.".format(
                            index,
                            word_index,
                        )
                    )
                word_ranges.append((word_start, word_end, str(word.get("text") or "")))
                candidates.add(min(max(0.0, word_start), max_start))
                candidates.add(min(max(0.0, word_end - duration), max_start))
        candidates.add(min(max(0.0, start), max_start))
        candidates.add(min(max(0.0, end - duration), max_start))
        eligible_turns.append({
            "speaker_id": speaker_id,
            "start": start,
            "end": end,
            "text": text,
            "word_ranges": word_ranges,
        })

    if not eligible_turns:
        raise NoSpeakersDetected("WhisperX found no turns with speaker IDs.")

    best = None
    for candidate_start in candidates:
        candidate_end = candidate_start + duration
        word_score = 0.0
        speakers = set()
        for turn in eligible_turns:
            overlap = min(turn["end"], candidate_end) - max(
                turn["start"],
                candidate_start,
            )
            if overlap <= 0:
                continue
            speakers.add(turn["speaker_id"])
            word_ranges = turn["word_ranges"]
            if word_ranges:
                word_score += sum(
                    1
                    for word_start, word_end, word_text in word_ranges
                    if word_text.strip()
                    and word_start < candidate_end
                    and word_end > candidate_start
                )
            else:
                turn_duration = turn["end"] - turn["start"]
                word_score += len(turn["text"].split()) * overlap / turn_duration
        candidate = (
            word_score,
            len(speakers),
            -candidate_start,
            candidate_start,
            speakers,
        )
        if best is None or candidate[:3] > best[:3]:
            best = candidate

    if best is None or best[0] <= 0:
        raise NoSpeechDetected(
            "No timed, speaker-attributed words were found in the test window."
        )
    return {
        "start_seconds": round(best[3], 3),
        "duration_seconds": round(duration, 3),
        "estimated_word_count": round(best[0], 3),
        "speaker_count": len(best[4]),
    }


def _write_window_transcript(
    source_path: Path,
    output_path: Path,
    start_seconds: float,
    duration_seconds: float,
) -> dict[str, int | str]:
    transcript = _read_json(source_path)
    if not isinstance(transcript, dict):
        raise ValueError("WhisperX transcript must be a JSON object.")
    source_turns = transcript.get("conversation") or transcript.get("turns")
    if not isinstance(source_turns, list):
        raise ValueError("WhisperX transcript has no conversation turns.")

    window_end = start_seconds + duration_seconds
    selected_turns = []
    speaker_ids = set()
    dropped_unattributed = 0
    for turn in source_turns:
        if not isinstance(turn, dict):
            raise ValueError("WhisperX turn must be a JSON object.")
        try:
            turn_start = float(turn["start"])
            turn_end = float(turn["end"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("WhisperX turn has invalid timestamps.") from error
        if turn_start >= window_end or turn_end <= start_seconds:
            continue
        speaker_id = str(turn.get("speaker_id") or "").strip()
        if not speaker_id:
            dropped_unattributed += 1
            continue

        selected = dict(turn)
        source_words = turn.get("words")
        if isinstance(source_words, list) and source_words:
            words = []
            for word in source_words:
                if not isinstance(word, dict):
                    raise ValueError("WhisperX turn contains an invalid word.")
                try:
                    word_start = float(word["start"])
                    word_end = float(word["end"])
                except (KeyError, TypeError, ValueError) as error:
                    raise ValueError("WhisperX word has invalid timestamps.") from error
                if word_start < window_end and word_end > start_seconds:
                    words.append(dict(word))
            if not words:
                continue
            selected["words"] = words
            selected["start"] = min(float(word["start"]) for word in words)
            selected["end"] = max(float(word["end"]) for word in words)
            selected["text"] = " ".join(
                str(word.get("text") or "").strip()
                for word in words
                if str(word.get("text") or "").strip()
            )
        elif turn_start < start_seconds or turn_end > window_end:
            continue

        if not str(selected.get("text") or "").strip():
            continue
        selected_turns.append(selected)
        speaker_ids.add(speaker_id)

    if not selected_turns:
        raise ValueError(
            "The selected window has no safely crop-able speaker-attributed turns."
        )

    result = dict(transcript)
    result["conversation"] = selected_turns
    if "turns" in result:
        result["turns"] = selected_turns
    result["speaker_ids"] = sorted(speaker_ids)
    validation = result.get("validation")
    if isinstance(validation, dict):
        validation = dict(validation)
        validation["turn_count"] = len(selected_turns)
        validation["speaker_count"] = len(speaker_ids)
        result["validation"] = validation
    _write_json(output_path, result)
    return {
        "path": str(output_path),
        "turn_count": len(selected_turns),
        "speaker_count": len(speaker_ids),
        "dropped_unattributed_turns": dropped_unattributed,
    }


def _run_whisperx(audio_path: Path, output_dir: Path) -> Path:
    if not WHISPERX_SCRIPT.is_file():
        raise FileNotFoundError("WhisperX runner not found: {}".format(WHISPERX_SCRIPT))
    diarization_dir = output_dir / "_whisperx"
    diarization_dir.mkdir(parents=True, exist_ok=True)
    transcript_path = diarization_dir / "final_transcript.json"
    if transcript_path.is_file() and _transcript_has_turns(transcript_path):
        print("[REUSE] WhisperX transcript: {}".format(transcript_path))
        return transcript_path

    environment = os.environ.copy()
    environment["WHISPERX_OUTPUT_DIR"] = str(diarization_dir)
    command = [
        sys.executable,
        str(WHISPERX_SCRIPT),
        "--audio",
        str(audio_path),
    ]
    try:
        _run_logged_process(command, cwd=PROJECT_ROOT, environment=environment)
    except subprocess.CalledProcessError as error:
        manifest = _read_whisperx_manifest(diarization_dir)
        if manifest.get("final_status") == "no_speech":
            raise NoSpeechDetected(
                manifest.get(
                    "failure_reason",
                    "WhisperX found no speech to transcribe.",
                )
            ) from None
        if not _is_windows_access_violation(error.returncode):
            raise

        print(
            "[DEGRADED] Speaker diarization stopped unexpectedly; resuming "
            "from saved ASR/alignment chunks without speaker attribution.",
            flush=True,
        )
        _run_logged_process(
            command + ["--no-diarize"],
            cwd=PROJECT_ROOT,
            environment=environment,
        )

    manifest = _read_whisperx_manifest(diarization_dir)
    if manifest.get("final_status") == "no_speech":
        raise NoSpeechDetected(
            manifest.get(
                "failure_reason",
                "WhisperX found no speech to transcribe.",
            )
        )
    if not transcript_path.is_file() or not _transcript_has_turns(transcript_path):
        raise RuntimeError(
            "WhisperX completed without a non-empty final transcript: {}".format(
                transcript_path
            )
        )
    return transcript_path


def _persist_source_video_status(
    recording_id: str,
    title: str,
) -> None:
    from postgresql_store import upsert_meeting
    from r2_store import get_meeting_video_metadata

    metadata = get_meeting_video_metadata(recording_id)
    if metadata is None:
        raise RuntimeError(
            "Source video is missing from R2 after upload verification."
        )
    _, existing_metadata = _meeting_state(recording_id)
    existing_metadata.pop("_r2_bucket", None)
    existing_metadata.pop("_r2_object_key", None)
    existing_metadata.update({
        "source_video_retained": True,
        "source_video_cleanup_pending": False,
    })
    upsert_meeting(
        recording_id,
        title,
        status="processing",
        source_path=None,
        r2_bucket=metadata["bucket"],
        r2_object_key=metadata["key"],
        metadata=sanitize_log_value(existing_metadata),
    )


def _delete_completed_source_video(recording_id: str) -> bool:
    from postgresql_store import (
        clear_meeting_source_video,
        mark_meeting_source_video_cleanup_pending,
    )
    from r2_store import delete_meeting_video

    try:
        delete_meeting_video(recording_id)
        clear_meeting_source_video(recording_id)
    except Exception as error:
        safe_error = sanitize_log_text(
            "{}: {}".format(type(error).__name__, error)
        )
        print(
            "[R2 CLEANUP ERROR] Could not delete temporary source video for "
            "{}: {}. It will be retried during the next inventory cycle."
            .format(recording_id, safe_error),
            flush=True,
        )
        try:
            mark_meeting_source_video_cleanup_pending(
                recording_id,
                safe_error,
            )
        except Exception as status_error:
            print(
                "[STATUS STORAGE ERROR] Could not record pending R2 source "
                "cleanup for {}: {}."
                .format(
                    recording_id,
                    sanitize_log_text(status_error),
                ),
                flush=True,
            )
        _persist_pipeline_event(
            "ERROR",
            "source_video_cleanup",
            status="cleanup_pending",
            meeting_id=recording_id,
            details={"error": safe_error},
        )
        return False

    print(
        "[R2] Deleted temporary source video after the processing attempt for "
        "{}.".format(recording_id),
        flush=True,
    )
    return True


def _should_cleanup_attempt_source_video(
    status: str | None,
    preserve_source_on_failure: bool,
) -> bool:
    return (
        status in ATTEMPT_END_STATUSES
        and not (preserve_source_on_failure and status == "failed")
    )


def _retry_pending_source_video_cleanups() -> None:
    from postgresql_store import list_meetings_requiring_source_video_cleanup

    recording_ids = list_meetings_requiring_source_video_cleanup()
    if not recording_ids:
        return
    print(
        "[R2 CLEANUP] Retrying source cleanup for {} meeting(s).".format(
            len(recording_ids)
        ),
        flush=True,
    )
    for recording_id in recording_ids:
        _delete_completed_source_video(recording_id)


class NoSpeechDetected(RuntimeError):
    pass


class VideoDownloadError(RuntimeError):
    pass


class NoSpeakersDetected(RuntimeError):
    pass


def _new_hybrid_run_dir(recording_id: str) -> Path:
    HYBRID_OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    run_name = "z_{}_{}_{}".format(
        recording_id[:8],
        datetime.now().strftime("%y%m%d_%H%M%S"),
        uuid.uuid4().hex[:8],
    )
    return HYBRID_OUTPUT_ROOT / run_name


def _run_hybrid(
    video_path: Path,
    diarization_path: Path,
    output_dir: Path,
    start_seconds: float | None = None,
    duration_seconds: float | None = None,
) -> Path:
    if not HYBRID_SCRIPT.is_file():
        raise FileNotFoundError("Hybrid runner not found: {}".format(HYBRID_SCRIPT))
    if not HYBRID_PYTHON.is_file():
        raise FileNotFoundError(
            "Hybrid Python environment not found: {}".format(HYBRID_PYTHON)
        )
    if output_dir.exists():
        raise FileExistsError(
            "Hybrid output directory already exists; choose a fresh run directory: "
            + str(output_dir)
        )
    command = [
        str(HYBRID_PYTHON),
        str(HYBRID_SCRIPT),
        "--video",
        str(video_path),
        "--diarization-json",
        str(diarization_path),
        "--output-dir",
        str(output_dir),
    ]
    if start_seconds is not None or duration_seconds is not None:
        if start_seconds is None or duration_seconds is None:
            raise ValueError(
                "Hybrid window processing requires both a start and duration."
            )
        command.extend([
            "--start-seconds",
            "{:.3f}".format(start_seconds),
            "--duration-seconds",
            "{:.3f}".format(duration_seconds),
        ])
    _run_logged_process(command, cwd=HYBRID_SCRIPT.parent)
    named_path = output_dir / "diarization_named.json"
    if not named_path.is_file():
        raise RuntimeError(
            "Hybrid pipeline completed without producing {}".format(named_path)
        )
    return named_path


def _is_fallback_speaker_name(value: str) -> bool:
    normalized = " ".join(value.split()).strip()
    return (
        normalized.casefold() in {
            "a",
            "of",
            "speaker",
            "unknown",
            "unidentified speaker",
        }
        or re.fullmatch(r"speaker\s+\d+", normalized, flags=re.IGNORECASE) is not None
    )


def _speaker_names(value: Any) -> list[str]:
    values = value if isinstance(value, list) else [value]
    names = []
    for candidate in values:
        if not isinstance(candidate, str):
            continue
        name = " ".join(candidate.split()).strip()
        if (
            name
            and name.casefold() not in {"none", "null"}
            and not _is_fallback_speaker_name(name)
            and name not in names
        ):
            names.append(name)
    return names


def _speaker_name(value: Any) -> str | list[str]:
    names = _speaker_names(value)
    return names[0] if len(names) == 1 else names


def _speaker_label(value: Any) -> str:
    names = [
        name for name in _speaker_names(value)
        if not _is_fallback_speaker_name(name)
    ]
    if not names:
        return ""
    if len(names) == 1:
        return names[0]
    return "Possible speakers ({})".format(", ".join(names))


def _without_speaker_ids(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            key: _without_speaker_ids(item)
            for key, item in value.items()
            if key.casefold() not in {"speaker_id", "speaker_ids"}
        }
    if isinstance(value, list):
        return [_without_speaker_ids(item) for item in value]
    return value


def _aligned_named_turns(diarization: Any, named_segments: Any) -> list[dict]:
    turns = diarization.get("turns") if isinstance(diarization, dict) else None
    if not isinstance(turns, list) or not turns:
        raise ValueError("Hybrid diarization must contain a non-empty turns list.")
    if not isinstance(named_segments, list) or len(named_segments) != len(turns):
        raise ValueError("Named transcript must have one row per diarization turn.")

    names_by_speaker_id = {}
    for turn, named in zip(turns, named_segments):
        if isinstance(turn, dict) and isinstance(named, dict):
            speaker_id = str(turn.get("speaker_id") or "").strip()
            speaker_name = _speaker_name(named.get("speaker_name"))
            if speaker_id and speaker_name:
                names_by_speaker_id.setdefault(speaker_id, speaker_name)

    aligned = []
    for index, (turn, named) in enumerate(zip(turns, named_segments), start=1):
        if not isinstance(turn, dict) or not isinstance(named, dict):
            raise ValueError("Turn {} is not a JSON object.".format(index))
        try:
            start = float(turn["start"])
            end = float(turn["end"])
            named_start = float(named["start"])
            named_end = float(named["end"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("Turn {} has invalid timestamps.".format(index)) from error
        if (
            not math.isfinite(start)
            or not math.isfinite(end)
            or end <= start
            or named_end <= named_start
            or abs(start - named_start) > 0.001
            or abs(end - named_end) > 0.001
            or turn.get("text") != named.get("text")
        ):
            raise ValueError(
                "Named transcript turn {} does not match the diarization.".format(index)
            )
        speaker_id = str(turn.get("speaker_id") or "").strip()
        text = turn.get("text")
        if not speaker_id or not isinstance(text, str):
            raise ValueError("Diarization turn {} lacks speaker ID or text.".format(index))
        speaker_name = _speaker_name(named.get("speaker_name"))
        if not speaker_name:
            speaker_name = names_by_speaker_id.get(speaker_id, [])
        aligned.append({
            "turn_id": str(turn.get("turn_id") or "TURN_{:04d}".format(index)),
            "speaker_id": speaker_id,
            "speaker_name": speaker_name,
            "start": start,
            "end": end,
            "text": text.strip(),
            "overlap": bool(turn.get("overlap", False)),
        })
    return aligned


def write_searchable_passages(
    turns: list[dict],
    output_path: Path,
    recording_id: str,
    recording_name: str,
    source_path: Path,
) -> Path:
    turns = [turn for turn in turns if turn["text"]]
    if not turns:
        raise ValueError("No non-empty named transcript turns are available to index.")
    passages = []
    current: list[dict] = []
    max_duration = 45.0
    max_words = 100
    max_gap = 8.0

    def word_count(turn: dict) -> int:
        return len(turn["text"].split())

    def make_passage(items: list[dict], passage_number: int) -> dict:
        labeled_text = []
        for turn in items:
            label = _speaker_label(turn["speaker_name"])
            labeled_text.append(
                "{}: {}".format(label, turn["text"])
                if label
                else turn["text"]
            )
        return {
            "passage_id": "PASSAGE_{:04d}".format(passage_number),
            "start": items[0]["start"],
            "end": items[-1]["end"],
            "duration": round(items[-1]["end"] - items[0]["start"], 3),
            "speaker_names": list(dict.fromkeys(
                name
                for item in items
                for name in _speaker_names(item["speaker_name"])
                if not _is_fallback_speaker_name(name)
            )),
            "turn_ids": [item["turn_id"] for item in items],
            "overlap": any(item["overlap"] for item in items),
            "word_count": sum(word_count(item) for item in items),
            "text": " ".join(labeled_text),
            "turns": [
                {
                    "turn_id": item["turn_id"],
                    "speaker_name": item["speaker_name"],
                    "start": item["start"],
                    "end": item["end"],
                    "text": item["text"],
                    "overlap": item["overlap"],
                }
                for item in items
            ],
        }

    for turn in turns:
        if not current:
            current = [turn]
            continue
        duration = turn["end"] - current[0]["start"]
        words = sum(word_count(item) for item in current)
        gap = turn["start"] - current[-1]["end"]
        if (
            duration > max_duration
            or words + word_count(turn) > max_words
            or gap > max_gap
        ):
            passages.append(make_passage(current, len(passages) + 1))
            current = [turn]
        else:
            current.append(turn)
    if current:
        passages.append(make_passage(current, len(passages) + 1))

    _write_json(output_path, {
        "recording_id": recording_id,
        "recording_name": recording_name,
        "source_transcript": str(source_path),
        "total_source_turns": len(turns),
        "total_passages": len(passages),
        "passages": passages,
    })
    return output_path


def _index_result(
    recording_id: str,
    title: str,
    hybrid_dir: Path,
    named_path: Path,
    recording_dir: Path,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, str]:
    diarization = _read_json(hybrid_dir / "diarization.json")
    named_segments = _read_json(named_path)
    turns = _aligned_named_turns(diarization, named_segments)

    transcript_path = recording_dir / "transcripts" / "diarization_named.json"
    clean_segments = _without_speaker_ids(named_segments)
    for segment, turn in zip(clean_segments, turns):
        segment["speaker_name"] = turn["speaker_name"]
    _write_json(transcript_path, clean_segments)
    final_segments = _read_json(transcript_path)
    if not isinstance(final_segments, list) or len(final_segments) != len(turns):
        raise ValueError("Clean transcript rows do not match the aligned diarization.")
    passage_turns = []
    for segment, turn in zip(final_segments, turns):
        if not isinstance(segment, dict):
            raise ValueError("Clean transcript contains an invalid turn.")
        passage_turn = dict(turn)
        passage_turn.update({
            "start": float(segment["start"]),
            "end": float(segment["end"]),
            "text": str(segment["text"]).strip(),
            "speaker_name": segment.get("speaker_name"),
        })
        passage_turns.append(passage_turn)
    if progress_callback:
        progress_callback({
            "stage": "clean_transcript",
            "status": "completed",
            "progress_percent": 84,
        })
    passages_path = recording_dir / "transcripts" / "searchable_passages.json"
    write_searchable_passages(
        passage_turns,
        passages_path,
        recording_id,
        title,
        transcript_path,
    )
    if progress_callback:
        progress_callback({
            "stage": "embeddings",
            "status": "running",
            "progress_percent": 90,
        })
    from auto_main import vectorize_searchable_passages

    embeddings_dir = recording_dir / "embeddings"
    metadata_path = vectorize_searchable_passages(
        passages_path,
        embeddings_dir,
        recording_id,
    )
    embeddings_path = embeddings_dir / "embeddings.npy"
    if not metadata_path.is_file() or not embeddings_path.is_file():
        raise RuntimeError("Embedding generation did not produce complete outputs.")
    if progress_callback:
        progress_callback({
            "stage": "embeddings",
            "status": "completed",
            "progress_percent": 98,
        })
    return {
        "final_json_path": str(transcript_path),
        "searchable_passages_path": str(passages_path),
        "embedding_metadata_path": str(metadata_path),
        "embeddings_path": str(embeddings_path),
    }


def _audio_duration_seconds(audio_path: Path) -> float:
    with wave.open(str(audio_path), "rb") as audio_file:
        frame_rate = audio_file.getframerate()
        if frame_rate <= 0:
            raise ValueError("Extracted audio has an invalid sample rate.")
        duration = audio_file.getnframes() / float(frame_rate)
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("Extracted audio has an invalid duration.")
    return duration


def _fresh_start_clearing_local_cache() -> dict[str, int]:
    pipeline_root = PIPELINE_ROOT.resolve()
    recordings_root = RECORDINGS_ROOT.resolve()
    videos_root = ZOHO_VIDEO_DIR.resolve()
    logs_root = (PIPELINE_ROOT / "logs").resolve()
    catalog_path = CATALOG_PATH.resolve()
    if (
        RECORDINGS_ROOT.is_symlink()
        or recordings_root.parent != pipeline_root
        or ZOHO_VIDEO_DIR.is_symlink()
        or videos_root.parent != pipeline_root
        or (PIPELINE_ROOT / "logs").is_symlink()
        or logs_root.parent != pipeline_root
        or CATALOG_PATH.is_symlink()
        or catalog_path.parent != pipeline_root
    ):
        raise RuntimeError(
            "Refusing fresh-start cleanup outside the pipeline data directory."
        )
    removed_recordings = 0
    for root in (recordings_root, videos_root, logs_root):
        if not root.exists():
            continue
        if not root.is_dir():
            raise RuntimeError("Unexpected local pipeline cache path.")
        for item in root.iterdir():
            if item.is_symlink():
                raise RuntimeError(
                    "Refusing fresh-start cleanup through a symbolic link."
                )
            if item.is_dir():
                shutil.rmtree(item)
            else:
                item.unlink()
            removed_recordings += 1
        root.rmdir()
    if CATALOG_PATH.is_file():
        CATALOG_PATH.unlink()
        removed_recordings += 1
    elif CATALOG_PATH.exists():
        raise RuntimeError("Pipeline catalog path is not a regular file.")

    print(
        "[FRESH_START] Cleared {} local pipeline cache item(s); future source "
        "videos will be downloaded from Zoho and stored in R2.".format(
            removed_recordings
        )
    )
    return {
        "removed_items": removed_recordings,
    }


def _reset_zoho_recording_artifacts(recording_ids: list[str]) -> dict[str, int]:
    ids = list(dict.fromkeys(recording_ids))
    if not ids:
        raise ValueError("No Zoho recording IDs were provided for full refresh.")

    pipeline_root = PIPELINE_ROOT.resolve()
    recordings_root = RECORDINGS_ROOT.resolve()
    videos_root = ZOHO_VIDEO_DIR.resolve()
    catalog_path = CATALOG_PATH.resolve()
    if (
        RECORDINGS_ROOT.is_symlink()
        or recordings_root.parent != pipeline_root
        or ZOHO_VIDEO_DIR.is_symlink()
        or videos_root.parent != pipeline_root
        or CATALOG_PATH.is_symlink()
        or catalog_path.parent != pipeline_root
    ):
        raise RuntimeError(
            "Refusing full refresh because pipeline paths are outside their "
            "expected data directories."
        )

    recording_dirs = []
    video_paths = []
    for recording_id in ids:
        if (
            not recording_id
            or recording_id in {".", ".."}
            or Path(recording_id).name != recording_id
            or "/" in recording_id
            or "\\" in recording_id
        ):
            raise ValueError(
                "Invalid Zoho recording ID for full refresh: {}".format(
                    recording_id
                )
            )
        recording_dir = RECORDINGS_ROOT / recording_id
        if recording_dir.is_symlink() or (
            recording_dir.exists() and not recording_dir.is_dir()
        ):
            raise RuntimeError(
                "Unexpected recording path during full refresh: {}".format(
                    recording_dir
                )
            )
        source_video = zoho_video_path(recording_id)
        if source_video.parent.resolve() != videos_root:
            raise RuntimeError(
                "Zoho video path is outside the configured video directory: "
                "{}".format(source_video)
            )
        if source_video.is_symlink() or (
            source_video.exists() and not source_video.is_file()
        ):
            raise RuntimeError(
                "Unexpected Zoho video path during full refresh: {}".format(
                    source_video
                )
            )
        recording_dirs.append(recording_dir)
        video_paths.append(source_video)

    catalog = None
    if CATALOG_PATH.exists():
        if not CATALOG_PATH.is_file():
            raise RuntimeError("Pipeline catalog path is not a regular file.")
        catalog = _read_json(CATALOG_PATH)
        if not isinstance(catalog, dict) or not isinstance(
            catalog.get("recordings", {}),
            dict,
        ):
            raise ValueError("Invalid recording catalog: {}".format(CATALOG_PATH))

    from postgresql_store import mark_meetings_pending

    database_rows_reset = mark_meetings_pending(ids)

    removed_recordings = 0
    for recording_dir in recording_dirs:
        if recording_dir.is_dir():
            shutil.rmtree(recording_dir)
            removed_recordings += 1
    removed_videos = 0
    for source_video in video_paths:
        if source_video.is_file():
            source_video.unlink()
            removed_videos += 1

    if catalog is not None:
        for recording_id in ids:
            catalog["recordings"].pop(recording_id, None)
        catalog["updated_at_utc"] = _now()
        _write_json(CATALOG_PATH, catalog)

    return {
        "recording_directories": removed_recordings,
        "source_videos": removed_videos,
        "database_rows_reset": database_rows_reset,
    }


def _clear_recording_workspace(recording_id: str) -> None:
    if (
        not recording_id
        or recording_id in {".", ".."}
        or Path(recording_id).name != recording_id
        or "/" in recording_id
        or "\\" in recording_id
    ):
        raise ValueError(
            "Invalid recording ID for workspace refresh: {}".format(recording_id)
        )

    recordings_root = RECORDINGS_ROOT.resolve()
    recording_dir = RECORDINGS_ROOT / recording_id
    if (
        RECORDINGS_ROOT.is_symlink()
        or recording_dir.is_symlink()
        or recording_dir.resolve().parent != recordings_root
    ):
        raise RuntimeError(
            "Refusing to clear an unexpected recording workspace: {}".format(
                recording_dir
            )
        )
    if recording_dir.exists():
        if not recording_dir.is_dir():
            raise RuntimeError(
                "Recording workspace is not a directory: {}".format(recording_dir)
            )
        shutil.rmtree(recording_dir)


def _prepare_full_zoho_refresh() -> dict[str, int]:
    print("[FULL REFRESH] Fetching the current Zoho inventory.")
    token = get_access_token()
    _, recordings = get_recordings(token)
    _retry_pending_source_video_cleanups()
    recording_ids = []
    for recording in recordings:
        try:
            recording_ids.append(_recording_id(recording))
        except ValueError as error:
            print("[SKIP] Invalid recording entry: {}".format(error))
    if not recording_ids:
        raise RuntimeError(
            "Zoho returned no valid recording IDs; refusing to clear local data."
        )

    result = _reset_zoho_recording_artifacts(recording_ids)
    print(
        "[FULL REFRESH] Cleared {} recording workspace(s) and {} retained "
        "video(s); marked {} saved meeting row(s) pending. Manual uploads "
        "were left untouched.".format(
            result["recording_directories"],
            result["source_videos"],
            result["database_rows_reset"],
        ),
        flush=True,
    )
    return result


def process_recording(
    recording: dict,
    token: str,
    source_video: Path | None = None,
    diarization_only: bool = False,
    test_window_seconds: float | None = None,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    force_reprocess: bool = False,
    preserve_source_on_failure: bool = False,
) -> dict:
    recording_started = time.perf_counter()
    recording_id = _recording_id(recording)
    title = _recording_title(recording, recording_id)
    recording_dir = RECORDINGS_ROOT / recording_id
    stored_status, stored_metadata = _meeting_state(recording_id)
    if not force_reprocess and stored_status == "processed":
        if recording_dir.exists():
            _clear_recording_workspace(recording_id)
        print("[SKIP] Existing complete database record for {}.".format(recording_id))
        return {
            "recording_id": recording_id,
            "title": title,
            "status": "skipped",
        }
    if force_reprocess:
        print(
            "[REPROCESS] Clearing temporary workspace for {}.".format(recording_id),
            flush=True,
        )
    if recording_dir.exists():
        _clear_recording_workspace(recording_id)
    recording_dir.mkdir(parents=True, exist_ok=True)
    print("[RECORDING] Starting {}: {}".format(recording_id, title))
    if stored_status in {
        "skipped_no_audio",
        "skipped_no_speech",
        "skipped_no_speakers",
    } or (diarization_only and stored_status == "diarization_ready"):
        shutil.rmtree(recording_dir)
        return {
            "recording_id": recording_id,
            "title": title,
            "status": stored_status,
            "reason": stored_metadata.get("reason"),
        }
    manifest = _load_manifest(recording_id)
    reuse_r2_source = False
    manifest.update({
        "recording_id": recording_id,
        "title": title,
        "status": "processing",
        "stages": manifest.get("stages", {}),
        "started_at_utc": manifest.get("started_at_utc") or _now(),
        "error": None,
    })
    if _ACTIVE_LOG_PATH is not None:
        manifest["pipeline_log_path"] = str(_ACTIVE_LOG_PATH)
    if stored_status == "transcript_ready":
        _persist_meeting_status(
            recording_id,
            title,
            "processing",
            manifest,
        )

    video_path: Path | None = None
    hybrid_dir: Path | None = None
    try:
        source_stage = "download" if source_video is None else "source_video"
        manifest["stages"][source_stage] = {"status": "running"}
        _save_manifest(recording_id, manifest)
        source_started = time.perf_counter()
        print("[STAGE] {}: obtaining source video.".format(recording_id))
        video_path = _ensure_video(
            recording,
            recording_id,
            recording_dir,
            token,
            source_video,
            reuse_r2=reuse_r2_source,
        )
        _persist_source_video_status(recording_id, title)
        manifest["video_path"] = str(video_path)
        if source_video is None:
            details = _recording_details(recording, recording_id, title, video_path)
        else:
            details = {
                "recording_id": recording_id,
                "title": title,
                "source": "local_test",
                "source_video_path": str(source_video.resolve()),
                "video_size_bytes": video_path.stat().st_size,
                "captured_at_utc": _now(),
            }
        details_path = recording_dir / "recording_details.json"
        _write_json(details_path, details)
        manifest["recording_details"] = details
        manifest["recording_details_path"] = str(details_path)
        if source_video is None:
            manifest["stages"]["download"] = {
                "status": "completed",
                "duration_seconds": round(time.perf_counter() - source_started, 3),
                "size_bytes": video_path.stat().st_size,
            }
        else:
            manifest["source_mode"] = "local_test"
            manifest["source_video_path"] = str(source_video.resolve())
            manifest["stages"]["source_video"] = {
                "status": "completed",
                "duration_seconds": round(time.perf_counter() - source_started, 3),
                "size_bytes": video_path.stat().st_size,
            }
        print(
            "[STAGE] Source video ready: {} ({} bytes, {:.1f}s).".format(
                video_path,
                video_path.stat().st_size,
                time.perf_counter() - source_started,
            )
        )
        if progress_callback:
            progress_callback({
                "stage": "audio_preparation",
                "status": "running",
                "progress_percent": 5,
            })
        _save_manifest(recording_id, manifest)

        media_started = time.perf_counter()
        print("[STAGE] {}: checking audio and speech signal.".format(recording_id))
        ffmpeg_bin = get_ffmpeg_bin()
        if ffmpeg_bin is None:
            raise FileNotFoundError("FFmpeg was not found on PATH.")
        if not _video_has_audio_stream(video_path, ffmpeg_bin):
            manifest.update({
                "status": "skipped_no_audio",
                "skip_reason": "Downloaded MP4 contains no audio stream.",
            })
            manifest["stages"]["speech_gate"] = {"status": "skipped"}
            _save_manifest(recording_id, manifest)
            print("[SKIP] {}: video has no audio stream.".format(recording_id))
            _persist_meeting_status(
                recording_id,
                title,
                "skipped_no_audio",
                {"reason": manifest["skip_reason"]},
            )
            _persist_pipeline_event(
                "WARNING",
                "recording_not_chat_ready",
                status="skipped_no_audio",
                meeting_id=recording_id,
                details={"title": title, "reason": manifest["skip_reason"]},
            )
            return {"recording_id": recording_id, "status": "skipped_no_audio"}

        audio_path = _extract_audio(video_path, recording_dir)
        if not _audio_contains_signal(audio_path):
            manifest.update({
                "status": "skipped_no_audio",
                "skip_reason": "Extracted audio is silent or below the speech threshold.",
                "audio_path": str(audio_path),
            })
            manifest["stages"]["speech_gate"] = {"status": "skipped"}
            _save_manifest(recording_id, manifest)
            print(
                "[SKIP] {}: extracted audio is silent or below the signal threshold.".format(
                    recording_id
                )
            )
            _persist_meeting_status(
                recording_id,
                title,
                "skipped_no_audio",
                {"reason": manifest["skip_reason"]},
            )
            _persist_pipeline_event(
                "WARNING",
                "recording_not_chat_ready",
                status="skipped_no_audio",
                meeting_id=recording_id,
                details={"title": title, "reason": manifest["skip_reason"]},
            )
            return {"recording_id": recording_id, "status": "skipped_no_audio"}
        manifest["audio_path"] = str(audio_path)
        manifest["stages"]["audio"] = {
            "status": "completed",
            "path": str(audio_path),
            "duration_seconds": round(time.perf_counter() - media_started, 3),
        }
        manifest["stages"]["speech_gate"] = {"status": "speech_signal_detected"}
        print(
            "[STAGE] Audio/speech gate passed: {} ({:.1f}s).".format(
                audio_path,
                time.perf_counter() - media_started,
            )
        )
        _save_manifest(recording_id, manifest)

        whisperx_started = time.perf_counter()
        if progress_callback:
            progress_callback({
                "stage": "diarization",
                "status": "running",
                "progress_percent": 12,
            })
        print("[STAGE] {}: starting WhisperX.".format(recording_id))
        manifest["stages"]["whisperx"] = {"status": "running"}
        _save_manifest(recording_id, manifest)
        transcript_path = _run_whisperx(audio_path, recording_dir)
        manifest["whisperx_json_path"] = str(transcript_path)
        manifest["stages"]["whisperx"] = {
            "status": "completed",
            "duration_seconds": round(time.perf_counter() - whisperx_started, 3),
            "output_path": str(transcript_path),
        }
        print(
            "[STAGE] WhisperX completed in {:.1f}s: {}.".format(
                time.perf_counter() - whisperx_started,
                transcript_path,
            )
        )
        _save_manifest(recording_id, manifest)
        transcript_only = (
            not diarization_only and _is_transcript_only(transcript_path)
        )
        if (
            not _transcript_has_diarized_speakers(transcript_path)
            and not transcript_only
        ):
            raise NoSpeakersDetected(
                "WhisperX produced no diarized speaker IDs; identity processing and "
                "embedding generation were skipped."
            )
        if diarization_only:
            manifest["stages"]["hybrid"] = {
                "status": "not_run",
                "reason": "Diarization-only mode.",
            }
            manifest["stages"]["index_and_embeddings"] = {
                "status": "not_run",
                "reason": "Diarization-only mode.",
            }
            manifest["status"] = "diarization_ready"
            manifest["completed_at_utc"] = _now()
            _save_manifest(recording_id, manifest)
            _persist_meeting_status(
                recording_id,
                title,
                "diarization_ready",
                {"reason": "Embedding/indexing has not completed."},
            )
            print(
                "[DIARIZATION_READY] {}: {}.".format(
                    recording_id,
                    transcript_path,
                )
            )
            return {
                "recording_id": recording_id,
                "title": title,
                "status": "diarization_ready",
            }

        window_info = None
        hybrid_transcript_path = transcript_path
        hybrid_output_parent = recording_dir
        if test_window_seconds is not None:
            audio_duration = _audio_duration_seconds(audio_path)
            window_info = _select_speech_window(
                transcript_path,
                audio_duration,
                test_window_seconds,
            )
            window_dir_name = "window_start_{:09.3f}_{}_{}".format(
                window_info["start_seconds"],
                datetime.now().strftime("%y%m%d_%H%M%S"),
                uuid.uuid4().hex[:8],
            )
            hybrid_output_parent = recording_dir / "window_tests" / window_dir_name
            hybrid_output_parent.mkdir(parents=True, exist_ok=False)
            window_transcript_info = _write_window_transcript(
                transcript_path,
                hybrid_output_parent / "diarization_input.json",
                window_info["start_seconds"],
                window_info["duration_seconds"],
            )
            window_info.update(window_transcript_info)
            window_info["source_video_path"] = str(video_path)
            hybrid_transcript_path = Path(window_transcript_info["path"])
            print(
                "[WINDOW] {}: selected {:.1f}s starting at {:.1f}s "
                "({} estimated speech words, {} speaker(s)).".format(
                    recording_id,
                    window_info["duration_seconds"],
                    window_info["start_seconds"],
                    window_info["estimated_word_count"],
                    window_info["speaker_count"],
                )
            )
            manifest["window_test"] = window_info
            _save_manifest(recording_id, manifest)

        if progress_callback:
            progress_callback({
                "stage": "diarization",
                "status": "running",
                "progress_percent": 45,
            })
        hybrid_dir = _new_hybrid_run_dir(recording_id)
        manifest["hybrid_output_dir"] = str(hybrid_dir)
        if transcript_only:
            named_path = _write_transcript_only_hybrid_inputs(
                hybrid_transcript_path,
                hybrid_dir,
            )
            manifest["stages"]["hybrid"] = {
                "status": "skipped",
                "reason": (
                    "Speaker diarization was unavailable; transcript indexed "
                    "without speaker attribution."
                ),
            }
            print(
                "[DEGRADED] Speaker diarization unavailable; continuing with "
                "an unattributed transcript."
            )
            if progress_callback:
                progress_callback({
                    "stage": "diarization",
                    "status": "completed",
                    "progress_percent": 76,
                })
        else:
            manifest["stages"]["hybrid"] = {"status": "running"}
            _save_manifest(recording_id, manifest)
            hybrid_started = time.perf_counter()
            print("[STAGE] {}: starting webcam-on/off hybrid{}.".format(
                recording_id,
                " on the selected test window" if window_info else "",
            ))
            if window_info:
                named_path = _run_hybrid(
                    video_path,
                    hybrid_transcript_path,
                    hybrid_dir,
                    start_seconds=window_info["start_seconds"],
                    duration_seconds=window_info["duration_seconds"],
                )
            else:
                named_path = _run_hybrid(
                    video_path,
                    hybrid_transcript_path,
                    hybrid_dir,
                )
            manifest["stages"]["hybrid"] = {
                "status": "completed",
                "duration_seconds": round(time.perf_counter() - hybrid_started, 3),
                "output_dir": str(hybrid_dir),
                "final_json_path": str(named_path),
            }
            if window_info:
                manifest["stages"]["hybrid"]["source_window"] = {
                    "start_seconds": window_info["start_seconds"],
                    "duration_seconds": window_info["duration_seconds"],
                }
            print(
                "[STAGE] Hybrid completed in {:.1f}s: {}.".format(
                    time.perf_counter() - hybrid_started,
                    named_path,
                )
            )
            if progress_callback:
                progress_callback({
                    "stage": "diarization",
                    "status": "completed",
                    "progress_percent": 76,
                })
        _save_manifest(recording_id, manifest)

        manifest["stages"]["index_and_embeddings"] = {"status": "running"}
        if progress_callback:
            progress_callback({
                "stage": "clean_transcript",
                "status": "running",
                "progress_percent": 78,
            })
        _save_manifest(recording_id, manifest)
        index_started = time.perf_counter()
        print("[STAGE] {}: validating transcript and creating embeddings.".format(recording_id))
        index_paths = _index_result(
            recording_id,
            title,
            hybrid_dir,
            named_path,
            hybrid_output_parent,
            progress_callback=progress_callback,
        )
        manifest["stages"]["index_and_embeddings"] = {
            "status": "completed",
            "duration_seconds": round(time.perf_counter() - index_started, 3),
            "paths": index_paths,
        }
        if window_info:
            manifest["window_test_outputs"] = index_paths
            manifest["status"] = "window_tested"
            manifest["window_tested_at_utc"] = _now()
        else:
            manifest.update(index_paths)
            manifest["status"] = "processed"
        manifest.update(index_paths)
        manifest["completed_at_utc"] = _now()
        _save_manifest(recording_id, manifest)
        status = "window_tested" if window_info else "processed"

        persistence_result = None
        manifest["status"] = "persisting"
        manifest["stages"]["database_cloud_sync"] = {
            "status": "running",
        }
        _save_manifest(recording_id, manifest)
        try:
            if video_path.is_file() and video_path.stat().st_size > 0:
                from pipeline_persistence import persist_processed_recording
                persistence_result = persist_processed_recording(
                    recording_id,
                    title,
                    recording_dir,
                    manifest,
                )
                if persistence_result["video_storage"] == "r2":
                    print(
                        "[PERSISTED] {}: PostgreSQL segments={}; temporary "
                        "source MP4 was verified in R2 and will be deleted "
                        "after processing.".format(
                            recording_id,
                            persistence_result["segment_count"],
                        )
                    )
                    for artifact in persistence_result.get(
                        "r2_artifacts",
                        {},
                    ).values():
                        print(
                            "[CLOUD ARTIFACT] s3://{}/{}.".format(
                                artifact["bucket"],
                                artifact["key"],
                            )
                        )
                else:
                    print(
                        "[PERSISTED] {}: PostgreSQL segments={}; source video stored in {}.".format(
                            recording_id,
                            persistence_result["segment_count"],
                            persistence_result["video_storage"],
                        )
                    )
            else:
                manifest["status"] = (
                    "window_tested"
                    if window_info is not None
                    else "processed"
                )
                manifest["stages"]["database_cloud_sync"] = {
                    "status": "skipped_test_fixture",
                    "reason": "The source video is empty.",
                }
                _save_manifest(recording_id, manifest)
                print(
                    "[PERSISTENCE SKIPPED] {}: empty test fixture.".format(
                        recording_id
                    )
                )
        except Exception as persistence_error:
            manifest["status"] = "failed"
            manifest["error"] = sanitize_log_text(
                "{}: {}".format(
                    type(persistence_error).__name__,
                    persistence_error,
                )
            )
            manifest["stages"]["database_cloud_sync"] = {
                "status": "failed",
                "error": manifest["error"],
            }
            _save_manifest(recording_id, manifest)
            _persist_pipeline_event(
                "ERROR",
                "recording_persistence",
                status="failed",
                meeting_id=recording_id,
                details={"error": manifest["error"]},
            )
            raise persistence_error

        if progress_callback:
            progress_callback({
                "stage": "complete",
                "status": "completed",
                "progress_percent": 100,
            })
        print(
            "[{}] {} completed in {:.1f}s. Clean JSON: {}; passages: {}; embeddings: {}.".format(
                status.upper(),
                recording_id,
                time.perf_counter() - recording_started,
                index_paths["final_json_path"],
                index_paths["searchable_passages_path"],
                index_paths["embeddings_path"],
            )
        )
        if status == "processed" and persistence_result is not None:
            print(
                "[READY FOR CHAT] {}: PostgreSQL status=processed; "
                "searchable passages={}; temporary source MP4 is removed "
                "after processing; generated artifacts remain in R2 "
                "({} object(s)).".format(
                    recording_id,
                    persistence_result["segment_count"],
                    len(persistence_result.get("r2_artifacts", {})),
                ),
                flush=True,
            )
        result = {
            "recording_id": recording_id,
            "title": title,
            "status": status,
        }
        if persistence_result is not None:
            result.update({
                "video_storage": persistence_result["video_storage"],
                "r2_bucket": persistence_result["r2_bucket"],
                "r2_object_key": persistence_result["r2_object_key"],
                "r2_artifacts": persistence_result.get("r2_artifacts", {}),
            })
        return result
    except VideoDownloadError as error:
        retry_at = (
            datetime.now(timezone.utc)
            + timedelta(seconds=DOWNLOAD_RETRY_DELAY_SECONDS)
        ).isoformat()
        manifest.update({
            "status": "failed",
            "error": sanitize_log_text(
                "{}: {}".format(type(error).__name__, error)
            ),
            "retry_after_utc": retry_at,
        })
        manifest["stages"]["download"] = {
            "status": "failed",
            "error": manifest["error"],
        }
        _save_manifest(recording_id, manifest)
        _persist_meeting_status(
            recording_id,
            title,
            "failed",
            {
                "error": manifest["error"],
                "retry_after_utc": retry_at,
                "failed_stage": "download",
            },
        )
        print("[DOWNLOAD FAILED] {}: {}".format(recording_id, error))
        _persist_pipeline_event(
            "ERROR",
            "recording_failed",
            status="failed",
            meeting_id=recording_id,
            details={
                "title": title,
                "stage": "download",
                "error": manifest["error"],
                "retry_after_utc": retry_at,
            },
        )
        return {
            "recording_id": recording_id,
            "title": title,
            "status": "failed",
            "stage": "download",
            "error": manifest["error"],
        }
    except NoSpeechDetected as error:
        manifest.update({
            "status": "skipped_no_speech",
            "skip_reason": str(error),
        })
        manifest["stages"]["whisperx"] = {"status": "no_speech"}
        _save_manifest(recording_id, manifest)
        _persist_meeting_status(
            recording_id,
            title,
            "skipped_no_speech",
            {"reason": str(error)},
        )
        print("[SKIP] {}: {}".format(recording_id, error))
        _persist_pipeline_event(
            "WARNING",
            "recording_not_chat_ready",
            status="skipped_no_speech",
            meeting_id=recording_id,
            details={"title": title, "reason": str(error)},
        )
        return {
            "recording_id": recording_id,
            "title": title,
            "status": "skipped_no_speech",
            "reason": str(error),
        }
    except NoSpeakersDetected as error:
        manifest.update({
            "status": "skipped_no_speakers",
            "skip_reason": str(error),
        })
        manifest["stages"]["hybrid"] = {
            "status": "skipped",
            "reason": str(error),
        }
        manifest["stages"]["index_and_embeddings"] = {
            "status": "skipped",
            "reason": str(error),
        }
        _save_manifest(recording_id, manifest)
        _persist_meeting_status(
            recording_id,
            title,
            "skipped_no_speakers",
            {"reason": str(error)},
        )
        print("[SKIP] {}: {}".format(recording_id, error))
        _persist_pipeline_event(
            "WARNING",
            "recording_not_chat_ready",
            status="skipped_no_speakers",
            meeting_id=recording_id,
            details={"title": title, "reason": str(error)},
        )
        return {
            "recording_id": recording_id,
            "title": title,
            "status": "skipped_no_speakers",
            "reason": str(error),
        }
    except Exception as error:
        manifest.update({
            "status": "failed",
            "error": sanitize_log_text(
                "{}: {}".format(type(error).__name__, error)
            ),
        })
        for stage in manifest["stages"].values():
            if isinstance(stage, dict) and stage.get("status") == "running":
                stage["status"] = "failed"
                stage["error"] = manifest["error"]
        _save_manifest(recording_id, manifest)
        _persist_meeting_status(
            recording_id,
            title,
            "failed",
            {
                "error": manifest["error"],
                "failed_stages": [
                    name
                    for name, stage in manifest["stages"].items()
                    if isinstance(stage, dict) and stage.get("status") == "failed"
                ],
            },
        )
        print("[ERROR] {}: {}".format(recording_id, manifest["error"]))
        traceback.print_exc()
        _persist_pipeline_event(
            "ERROR",
            "recording_failed",
            status="failed",
            meeting_id=recording_id,
            details={
                "title": title,
                "error": manifest["error"],
                "stages": manifest["stages"],
            },
        )
        return {
            "recording_id": recording_id,
            "title": title,
            "status": "failed",
            "error": manifest["error"],
        }
    finally:
        try:
            final_status, final_metadata = _meeting_state(recording_id)
            if (
                _should_cleanup_attempt_source_video(
                    final_status,
                    preserve_source_on_failure,
                )
                and (
                    video_path is not None
                    or final_metadata.get("_r2_object_key")
                    or final_metadata.get("source_video_cleanup_pending")
                )
            ):
                _delete_completed_source_video(recording_id)
        except Exception as cleanup_error:
            safe_error = sanitize_log_text(cleanup_error)
            print(
                "[R2 CLEANUP ERROR] Could not verify source-video cleanup "
                "state for {}: {}.".format(recording_id, safe_error),
                flush=True,
            )
            _persist_pipeline_event(
                "ERROR",
                "source_video_cleanup",
                status="cleanup_pending",
                meeting_id=recording_id,
                details={"error": safe_error},
            )
        if (
            recording_dir.is_dir()
            and recording_dir.parent.resolve() == RECORDINGS_ROOT.resolve()
        ):
            try:
                shutil.rmtree(recording_dir)
            except OSError as cleanup_error:
                safe_error = sanitize_log_text(cleanup_error)
                print(
                    "[SCRATCH CLEANUP ERROR] Could not remove temporary "
                    "recording work files: {}.".format(safe_error),
                    flush=True,
                )
                _persist_pipeline_event(
                    "ERROR",
                    "scratch_cleanup_failed",
                    status="cleanup_failed",
                    meeting_id=recording_id,
                    details={"error": safe_error},
                )
        if hybrid_dir is not None and hybrid_dir.is_dir():
            if HYBRID_OUTPUT_ROOT.resolve() in hybrid_dir.resolve().parents:
                try:
                    shutil.rmtree(hybrid_dir)
                except OSError as cleanup_error:
                    safe_error = sanitize_log_text(cleanup_error)
                    print(
                        "[SCRATCH CLEANUP ERROR] Could not remove temporary "
                        "diarization work files: {}.".format(safe_error),
                        flush=True,
                    )
                    _persist_pipeline_event(
                        "ERROR",
                        "scratch_cleanup_failed",
                        status="cleanup_failed",
                        meeting_id=recording_id,
                        details={"error": safe_error},
                    )


def process_pending_recordings(
    limit: int | str = 1,
    recording_id: str | None = None,
    diarization_only: bool = False,
    exclude_recording_ids: set[str] | None = None,
    test_window_seconds: float | None = None,
    target_successes: int | None = None,
    between_recordings: Callable[[], None] | None = None,
) -> list[dict]:
    if limit != "all" and (not isinstance(limit, int) or limit < 1):
        raise ValueError("limit must be a positive integer or 'all'.")
    if target_successes is not None and (
        not isinstance(target_successes, int) or target_successes < 1
    ):
        raise ValueError("target_successes must be a positive integer.")

    token = get_access_token()
    _, recordings = get_recordings(token)
    _publish_available_transcripts(recordings, token)
    success_status = (
        "diarization_ready"
        if diarization_only
        else "window_tested"
        if test_window_seconds is not None
        else "processed"
    )
    excluded = exclude_recording_ids or set()
    if excluded:
        print(
            "[INFO] Excluding recording ID(s): {}.".format(
                ", ".join(sorted(excluded))
            )
        )
    pending = []
    previously_successful = []
    for recording in recordings:
        try:
            current_id = _recording_id(recording)
        except ValueError as error:
            print("[SKIP] Invalid recording entry: {}".format(error))
            continue
        if recording_id and current_id != recording_id:
            continue
        if current_id in excluded:
            continue
        manifest = _load_manifest(current_id)
        stored_status, stored_metadata = _meeting_state(current_id)
        if target_successes is not None and stored_status == success_status:
            is_complete = (
                _is_window_test_complete(manifest)
                if success_status == "window_tested"
                else stored_status == "processed"
                if success_status == "processed"
                else stored_status == "diarization_ready"
            )
            if is_complete:
                previously_successful.append({
                    "recording_id": current_id,
                    "title": _recording_title(recording, current_id),
                    "status": success_status,
                    "reused": True,
                })
                continue
        if (
            test_window_seconds is not None
            and _is_window_test_complete(manifest)
        ):
            continue
        if (
            stored_status in ATTEMPT_END_STATUSES
            and (
                stored_metadata.get("_r2_object_key")
                or stored_metadata.get("source_video_cleanup_pending")
            )
        ):
            _delete_completed_source_video(current_id)
        if diarization_only and stored_status == "diarization_ready":
            continue
        if stored_status == "failed":
            remaining = _retry_after_seconds(
                stored_metadata.get("retry_after_utc")
            )
            if remaining > 0:
                print(
                    "[DEFERRED] {}: download retry in {:.0f} seconds."
                    .format(current_id, remaining),
                    flush=True,
                )
                continue
        if stored_status not in TERMINAL_STATUSES:
            pending.append(recording)

    pending.sort(
        key=lambda item: (
            _duration_seconds(item) is None,
            _duration_seconds(item) or float("inf"),
        )
    )
    if limit != "all":
        pending = pending[:limit]
    print("[INFO] {} pending recording(s) selected.".format(len(pending)))

    results = list(previously_successful)
    successful_count = len(previously_successful)
    if previously_successful:
        print(
            "[INFO] Reusing {} completed recording(s) toward the success target."
            .format(len(previously_successful))
        )
    for recording in pending:
        current_id = _recording_id(recording)
        duration = _duration_seconds(recording)
        print(
            "[QUEUE] {} | duration={}s | title={}".format(
                current_id,
                "unknown" if duration is None else round(duration, 1),
                _recording_title(recording, current_id),
            )
        )
        result = process_recording(
            recording,
            token,
            diarization_only=diarization_only,
            test_window_seconds=test_window_seconds,
        )
        results.append(result)
        if between_recordings is not None:
            between_recordings()
        if result.get("stage") == "download":
            print(
                "[DOWNLOAD DEFERRED] {}; next retry in 3 hours."
                .format(result["recording_id"]),
                flush=True,
            )
            continue

        print(
            "[{}] {}".format(result["status"].upper(), result["recording_id"]),
            flush=True,
        )
        if result["status"] == success_status:
            successful_count += 1
        if (
            target_successes is not None
            and successful_count >= target_successes
        ):
            print(
                "[INFO] Reached the target of {} successful recording(s).".format(
                    target_successes
                )
            )
            break
        if (
            target_successes is None
            and test_window_seconds is not None
            and result["status"] == "window_tested"
        ):
            print(
                "[INFO] One successful test-window run completed; stopping the test batch."
            )
            break

    return results


def _main(
    argv: list[str] | None = None,
    between_recordings: Callable[[], None] | None = None,
) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Download Zoho recordings, skip no-speech meetings, run hybrid "
            "diarization, and create per-recording search embeddings."
        )
    )
    parser.add_argument(
        "--limit",
        help=(
            "Maximum candidate recordings to try, or 'all'. Defaults to 1, "
            "or 'all' when --target-successes is supplied."
        ),
    )
    parser.add_argument(
        "--target-successes",
        type=int,
        help=(
            "Stop after this many complete pipeline outputs. Skipped empty/no-speaker "
            "recordings do not count."
        ),
    )
    parser.add_argument(
        "--recording-id",
        help="Process only this Zoho recording ID.",
    )
    parser.add_argument(
        "--exclude-recording-id",
        action="append",
        default=[],
        metavar="ID",
        help="Exclude a Zoho recording ID from pending selection; may be repeated.",
    )
    parser.add_argument(
        "--video",
        type=Path,
        help="Process a local video as a fresh test instead of fetching Zoho recordings.",
    )
    parser.add_argument(
        "--diarization-only",
        action="store_true",
        help="Download and diarize the full recording, then stop before hybrid identity and embeddings.",
    )
    parser.add_argument(
        "--test-window-seconds",
        type=float,
        help=(
            "After full-recording WhisperX diarization, run hybrid identity and "
            "embeddings on the most speech-dense window of this length."
        ),
    )
    parser.add_argument(
        "--fresh-start",
        action="store_true",
        help=(
            "Clear generated pipeline workspaces, source-video caches, logs, "
            "and the old catalog before processing."
        ),
    )
    parser.add_argument(
        "--full-refresh",
        action="store_true",
        help=(
            "Re-download and reprocess every recording in the current Zoho "
            "inventory, then continue three-hour polling."
        ),
    )
    parser.add_argument(
        "--watch",
        action="store_true",
        help=(
            "Process all pending Zoho recordings, then poll for new recordings "
            "every three hours."
        ),
    )
    args = parser.parse_args(argv)
    if args.watch or args.full_refresh:
        if (
            args.limit not in (None, "all")
            or args.target_successes is not None
            or args.recording_id
            or args.exclude_recording_id
            or args.video is not None
            or args.diarization_only
            or args.test_window_seconds is not None
            or args.fresh_start
        ):
            parser.error(
                "--watch and --full-refresh process the full Zoho inventory "
                "and cannot be combined with selection, test, or fresh-start "
                "options."
            )
        if args.full_refresh:
            try:
                _prepare_full_zoho_refresh()
            except Exception as error:
                print("[FULL REFRESH ERROR] {}: {}".format(type(error).__name__, error))
                traceback.print_exc()
                return 1
        from postgresql_store import ensure_schema
        from local_recording import process_next_processing_job

        def poll_processing_queue() -> None:
            try:
                process_next_processing_job()
            except KeyboardInterrupt:
                raise
            except Exception as error:
                print(
                    "[WATCH ERROR] Durable processing-job poll failed: "
                    "{}: {}".format(type(error).__name__, error),
                    flush=True,
                )
                traceback.print_exc()
                _persist_pipeline_event(
                    "ERROR",
                    "manual_processing_queue",
                    status="failed",
                    details={
                        "error": "{}: {}".format(type(error).__name__, error),
                    },
                )

        ensure_schema()
        return _run_watch_loop(
            lambda: _main(
                ["--limit", "all"],
                between_recordings=poll_processing_queue,
            ),
            inventory_checker=_fetch_zoho_inventory_ids,
            processing_job_runner=poll_processing_queue,
        )
    if args.target_successes is not None and args.target_successes < 1:
        parser.error("--target-successes must be a positive integer.")
    if args.video is not None and args.recording_id:
        parser.error("--video and --recording-id cannot be used together.")
    if args.video is not None and args.diarization_only:
        parser.error("--video and --diarization-only are not supported together.")
    if args.diarization_only and args.test_window_seconds is not None:
        parser.error("--diarization-only and --test-window-seconds cannot be used together.")
    if args.test_window_seconds is not None and (
        not math.isfinite(args.test_window_seconds)
        or args.test_window_seconds <= 0
    ):
        parser.error("--test-window-seconds must be finite and greater than zero.")
    if args.video is not None and args.fresh_start:
        parser.error("--fresh-start is only available in Zoho mode.")
    if args.video is not None and args.target_successes is not None:
        parser.error("--target-successes is only available in Zoho mode.")
    limit: int | str = args.limit or (
        "all" if args.target_successes is not None else "1"
    )
    if limit != "all":
        try:
            limit = int(limit)
        except ValueError:
            parser.error("--limit must be a positive integer or 'all'.")
        if limit < 1:
            parser.error("--limit must be a positive integer or 'all'.")

    try:
        if args.video is not None:
            video_path = args.video.expanduser().resolve()
            if not video_path.is_file():
                parser.error("Local video does not exist: {}".format(video_path))
            local_id = re.sub(
                r"[^A-Za-z0-9_.-]+",
                "_",
                video_path.stem,
            ).strip("._-")[:180]
            if not local_id:
                parser.error("Local video filename cannot form a recording ID.")
            video_hash = hashlib.sha256(video_path.read_bytes()).hexdigest()[:12]
            local_id = "{}_{}".format(local_id, video_hash)
            print("[RUN] Source mode: local test; Zoho API will not be contacted.")
            result = process_recording(
                {
                    "id": "local_{}".format(local_id),
                    "topic": "Local test: {}".format(video_path.stem),
                },
                "",
                source_video=video_path,
                test_window_seconds=args.test_window_seconds,
            )
            results = [result]
            print(
                "[{}] {}".format(result["status"].upper(), result["recording_id"]),
                flush=True,
            )
        else:
            if args.fresh_start:
                _fresh_start_clearing_local_cache()
            print(
                "[RUN] Source mode: Zoho; limit={} target-successes={} "
                "recording-id={} diarization-only={} test-window-seconds={}.".format(
                    limit,
                    args.target_successes or "not set",
                    args.recording_id or "any pending",
                    args.diarization_only,
                    args.test_window_seconds or "full video",
                )
            )
            results = process_pending_recordings(
                limit,
                args.recording_id,
                diarization_only=args.diarization_only,
                exclude_recording_ids=set(args.exclude_recording_id),
                test_window_seconds=args.test_window_seconds,
                target_successes=args.target_successes,
                between_recordings=between_recordings,
            )
    except KeyboardInterrupt:
        print("\n[STOPPED] Processing was interrupted.")
        return 130
    except Exception as error:
        print("[ERROR] {}: {}".format(type(error).__name__, error))
        traceback.print_exc()
        return 1
    failed = sum(item["status"] == "failed" for item in results)
    processed = sum(item["status"] == "processed" for item in results)
    window_tested = sum(item["status"] == "window_tested" for item in results)
    diarized = sum(item["status"] == "diarization_ready" for item in results)
    skipped = sum(
        item["status"] == "skipped" or item["status"].startswith("skipped_")
        for item in results
    )
    print(
        "[DONE] Processed {}; window-tested {}; diarization-ready {}; skipped {}; failed {}.".format(
            processed,
            window_tested,
            diarized,
            skipped,
            failed,
        )
    )
    successful_count = (
        diarized
        if args.diarization_only
        else window_tested
        if args.test_window_seconds is not None
        else processed
    )
    if (
        args.target_successes is not None
        and successful_count < args.target_successes
    ):
        print(
            "[INCOMPLETE] Requested {} successful recording(s), but only {} "
            "completed.".format(args.target_successes, successful_count)
        )
        return 1
    return 1 if failed else 0


def _fetch_zoho_inventory_ids() -> set[str]:
    token = get_access_token()
    _, recordings = get_recordings(token)
    recording_ids = set()
    for recording in recordings:
        try:
            recording_ids.add(_recording_id(recording))
        except ValueError as error:
            print(
                "[WATCH] Ignoring invalid inventory entry: {}.".format(error),
                flush=True,
            )
    print(
        "[WATCH] Parallel inventory check found {} Zoho recording(s).".format(
            len(recording_ids)
        ),
        flush=True,
    )
    return recording_ids


def _monitor_zoho_inventory(
    stop_event: threading.Event,
    inventory_event: threading.Event,
    poll_interval_seconds: int,
    inventory_checker: Callable[[], set[str]],
) -> None:
    try:
        known_ids = inventory_checker()
    except Exception as error:
        known_ids = set()
        print(
            "[WATCH ERROR] Initial parallel Zoho inventory check failed: "
            "{}: {}".format(type(error).__name__, error),
            flush=True,
        )
        _persist_pipeline_event(
            "ERROR",
            "zoho_inventory_poll",
            status="failed",
            details={
                "error": "{}: {}".format(type(error).__name__, error),
            },
        )

    while not stop_event.wait(poll_interval_seconds):
        try:
            current_ids = inventory_checker()
        except Exception as error:
            print(
                "[WATCH ERROR] Parallel Zoho inventory check failed: "
                "{}: {}".format(type(error).__name__, error),
                flush=True,
            )
            _persist_pipeline_event(
                "ERROR",
                "zoho_inventory_poll",
                status="failed",
                details={
                    "error": "{}: {}".format(type(error).__name__, error),
                },
            )
            continue

        new_ids = sorted(current_ids - known_ids)
        known_ids = current_ids
        _persist_pipeline_event(
            "INFO",
            "zoho_inventory_poll",
            status="success",
            details={
                "recording_count": len(current_ids),
                "new_recording_ids": new_ids,
            },
        )
        if new_ids:
            print(
                "[WATCH] Detected {} new Zoho recording(s); they will be "
                "processed by the worker after the current cycle.".format(
                    len(new_ids)
                ),
                flush=True,
            )
        inventory_event.set()


def _run_watch_loop(
    run_cycle: Callable[[], int],
    poll_interval_seconds: int = WATCH_POLL_INTERVAL_SECONDS,
    inventory_checker: Callable[[], set[str]] | None = None,
    processing_job_runner: Callable[[], Any] | None = None,
) -> int:
    if poll_interval_seconds < 1:
        raise ValueError("poll_interval_seconds must be at least one.")

    stop_event = threading.Event()
    inventory_event = threading.Event()
    monitor_thread = None
    if inventory_checker is not None:
        monitor_thread = threading.Thread(
            target=_monitor_zoho_inventory,
            args=(
                stop_event,
                inventory_event,
                poll_interval_seconds,
                inventory_checker,
            ),
            name="zoho-inventory-monitor",
            daemon=True,
        )
        monitor_thread.start()

    cycle_number = 0

    def run_queued_job() -> None:
        if processing_job_runner is None:
            return
        try:
            processing_job_runner()
        except KeyboardInterrupt:
            raise
        except Exception as error:
            print(
                "[WATCH ERROR] Durable processing-job poll failed: "
                "{}: {}".format(type(error).__name__, error),
                flush=True,
            )
            traceback.print_exc()
            _persist_pipeline_event(
                "ERROR",
                "manual_processing_queue",
                status="failed",
                details={
                    "error": "{}: {}".format(type(error).__name__, error),
                },
            )

    try:
        while True:
            try:
                run_queued_job()
            except KeyboardInterrupt:
                print("\n[WATCH] Stopped during queued processing.", flush=True)
                return 130
            cycle_number += 1
            print(
                "[WATCH] Starting inventory cycle {}.".format(cycle_number),
                flush=True,
            )
            try:
                result = run_cycle()
            except KeyboardInterrupt:
                print("\n[WATCH] Stopped during processing.", flush=True)
                return 130
            except Exception as error:
                print(
                    "[WATCH ERROR] Inventory cycle {} failed: {}: {}".format(
                        cycle_number,
                        type(error).__name__,
                        error,
                    ),
                    flush=True,
                )
                traceback.print_exc()
                _persist_pipeline_event(
                    "ERROR",
                    "inventory_cycle",
                    status="failed",
                    details={
                        "cycle": cycle_number,
                        "error": "{}: {}".format(type(error).__name__, error),
                    },
                )
                result = 1

            if result == 130:
                return 130
            if result:
                print(
                    "[WATCH] Cycle {} finished with status {}; the worker "
                    "will retry after the next inventory check.".format(
                        cycle_number,
                        result,
                    ),
                    flush=True,
                )
            if inventory_checker is None:
                print(
                    "[WATCH] Next Zoho inventory check in {} seconds.".format(
                        poll_interval_seconds
                    ),
                    flush=True,
                )
                if processing_job_runner is None:
                    time.sleep(poll_interval_seconds)
                else:
                    remaining = poll_interval_seconds
                    while remaining > 0:
                        interval = min(5, remaining)
                        time.sleep(interval)
                        remaining -= interval
                        run_queued_job()
            else:
                print(
                    "[WATCH] The parallel Zoho inventory monitor checks every "
                    "{} seconds; the next worker cycle starts after its check."
                    .format(poll_interval_seconds),
                    flush=True,
                )
                while not inventory_event.wait(timeout=5):
                    run_queued_job()
                inventory_event.clear()
    except KeyboardInterrupt:
        print("\n[WATCH] Stopped while waiting.", flush=True)
        return 130
    finally:
        stop_event.set()
        if monitor_thread is not None:
            monitor_thread.join(timeout=2)


def main(argv: list[str] | None = None) -> int:
    global _ACTIVE_LOG_PATH
    arguments = sys.argv[1:] if argv is None else argv
    if any(argument in {"-h", "--help"} for argument in arguments):
        return _main(arguments)

    previous_log_path = _ACTIVE_LOG_PATH
    with tempfile.TemporaryDirectory(prefix="meetingiq-pipeline-log-") as directory:
        log_path = _new_run_log_path(Path(directory))
        _ACTIVE_LOG_PATH = log_path
        try:
            with _tee_output(log_path):
                print(
                    "[LOG] Detailed output is temporary on the worker; "
                    "recording statuses and error summaries are written to "
                    "PostgreSQL application_logs."
                )
                from postgresql_store import ingestion_worker_lock

                with ingestion_worker_lock() as acquired:
                    if not acquired:
                        print(
                            "[WORKER LOCKED] Another ingestion worker already "
                            "owns the PostgreSQL worker lock. Exiting without "
                            "starting a second pipeline.",
                            flush=True,
                        )
                        return 2
                    print(
                        "[WORKER LOCK] Acquired the PostgreSQL single-worker "
                        "lock.",
                        flush=True,
                    )
                    return _main(arguments)
        finally:
            _ACTIVE_LOG_PATH = previous_log_path


if __name__ == "__main__":
    raise SystemExit(main())
