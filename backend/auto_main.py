import json
import os
import re
import shutil
import subprocess
import sys
import wave
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from fetch_meetings import get_access_token, get_recordings
from project_config import DATA_DIR, get_ffmpeg_bin
from speaker_identification.identity_resolver import (
    verified_identity_is_supported,
)

PROJECT_ROOT = Path(__file__).resolve().parent
STATE_FILE = DATA_DIR / "processed_recordings.json"
RECORDINGS_ROOT = DATA_DIR / "recordings"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DIARIZATION_SCRIPT = PROJECT_ROOT / "whisperx_full_diarization" / "run_pipeline.py"


def normalize_recording_id(recording: dict) -> str:
    raw_value = recording.get("erecordingId") or recording.get("id") or recording.get("meetingKey")
    if raw_value is None:
        raise ValueError("Recording is missing a valid recording ID.")

    value = str(raw_value).strip()
    if not value:
        raise ValueError("Recording ID is blank.")

    value = value.replace("/", "_").replace("\\", "_")
    if not re.fullmatch(r"[A-Za-z0-9_.-]{1,200}", value):
        raise ValueError(f"Recording ID contains unsupported characters: {value}")

    return value


def recording_duration_seconds(recording: dict) -> float | None:
    raw_duration = recording.get("duration")
    try:
        duration = float(raw_duration)
        if duration > 0:
            return duration / 1000 if duration > 10000 else duration
    except (TypeError, ValueError):
        pass

    try:
        minutes = float(recording.get("durationInMins"))
        return minutes * 60 if minutes > 0 else None
    except (TypeError, ValueError):
        return None


def make_processing_dir(recording_id: str) -> Path:
    RECORDINGS_ROOT.mkdir(parents=True, exist_ok=True)
    return RECORDINGS_ROOT / recording_id


def load_state() -> dict:
    if not STATE_FILE.exists():
        return {"processed_recordings": []}

    try:
        with STATE_FILE.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        if isinstance(data, dict):
            processed = data.get("processed_recordings", [])
            if isinstance(processed, list):
                unavailable = data.get("unavailable_recordings", [])
                data["unavailable_recordings"] = unavailable if isinstance(unavailable, list) else []
                return data
    except Exception:
        pass

    return {"processed_recordings": []}


def save_state(state: dict) -> None:
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    with STATE_FILE.open("w", encoding="utf-8") as handle:
        json.dump(state, handle, indent=2, ensure_ascii=False)


def mark_processed(recording_id: str, recording_name: str, output_dir: Path) -> None:
    state = load_state()
    processed = state.setdefault("processed_recordings", [])

    state["unavailable_recordings"] = [
        item for item in state.get("unavailable_recordings", [])
        if item.get("recording_id") != recording_id
    ]
    state["failed_recordings"] = [
        item for item in state.get("failed_recordings", [])
        if item.get("recording_id") != recording_id
    ]
    record = next((item for item in processed if item.get("recording_id") == recording_id), None)
    if record is None:
        record = {}
        processed.append(record)
    record.update({
        "recording_id": recording_id,
        "recording_name": recording_name,
        "output_dir": str(output_dir),
        "status": "processed",
        "processed_at_utc": datetime.now(timezone.utc).isoformat(),
    })

    state["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
    save_state(state)


def mark_unavailable(
    recording_id: str,
    recording_name: str,
    reason: str,
    status: str = "no_audio",
) -> None:
    state = load_state()
    unavailable = state.setdefault("unavailable_recordings", [])
    unavailable[:] = [item for item in unavailable if item.get("recording_id") != recording_id]
    unavailable.append({
        "recording_id": recording_id,
        "recording_name": recording_name,
        "reason": reason,
        "status": status,
        "marked_at_utc": datetime.now(timezone.utc).isoformat(),
    })
    state["failed_recordings"] = [
        item for item in state.get("failed_recordings", [])
        if item.get("recording_id") != recording_id
    ]
    state["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
    save_state(state)



def mark_failed(recording_id: str, recording_name: str, reason: str) -> None:
    state = load_state()
    failed = state.setdefault("failed_recordings", [])
    failed[:] = [item for item in failed if item.get("recording_id") != recording_id]
    failed.append({
        "recording_id": recording_id,
        "recording_name": recording_name,
        "reason": reason,
        "status": "processing_failed",
        "marked_at_utc": datetime.now(timezone.utc).isoformat(),
    })
    state["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
    save_state(state)


def video_has_audio_stream(video_path: Path, ffmpeg_bin: Path) -> bool:
    """Return whether ffprobe detects at least one audio stream in the MP4."""
    ffprobe_name = "ffprobe.exe" if os.name == "nt" else "ffprobe"
    ffprobe_path = ffmpeg_bin / ffprobe_name
    if not ffprobe_path.is_file():
        raise FileNotFoundError(
            f"FFprobe was not found beside FFmpeg: {ffprobe_path}. "
            "Install the FFmpeg full build containing ffprobe.exe."
        )

    result = subprocess.run(
        [
            str(ffprobe_path),
            "-v", "error",
            "-select_streams", "a:0",
            "-show_entries", "stream=index",
            "-of", "csv=p=0",
            str(video_path),
        ],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    return bool(result.stdout.strip())


def audio_contains_signal(audio_path: Path, minimum_window_rms: float = 100.0) -> bool:
    with wave.open(str(audio_path), "rb") as audio:
        frames_per_read = audio.getframerate() * 10
        while True:
            frames = audio.readframes(frames_per_read)
            if not frames:
                return False
            samples = np.frombuffer(frames, dtype=np.int16).astype(np.float32)
            if samples.size and float(np.sqrt(np.mean(samples * samples))) >= minimum_window_rms:
                return True


def build_searchable_passages(
    transcript_path: Path,
    output_path: Path,
    recording_id: str,
    recording_name: str,
    speaker_map_path: Path | None = None,
    speaker_map_source_hash: str | None = None,
) -> Path:
    if not transcript_path.exists():
        raise FileNotFoundError(f"Missing transcript file: {transcript_path}")

    with transcript_path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)

    conversation = data.get("conversation") or data.get("segments") or []
    if not conversation:
        raise ValueError(f"No conversation turns found in {transcript_path}.")

    cleaned = []
    for turn in conversation:
        if not isinstance(turn, dict):
            continue
        text = str(turn.get("text", "")).strip()
        if not text:
            continue
        cleaned.append({
            "turn_id": turn.get("turn_id") or len(cleaned) + 1,
            "source_turn_ids": list(
                turn.get("source_turn_ids")
                or ([turn["turn_id"]] if turn.get("turn_id") else [])
            ),
            "speaker_id": turn.get("speaker_id") or turn.get("speaker") or "UNKNOWN",
            "start": float(turn.get("start", 0.0)),
            "end": float(turn.get("end", 0.0)),
            "text": text,
            "overlap": bool(turn.get("overlap", False)),
            "source_chunks": list(turn.get("source_chunks") or []),
        })

    cleaned.sort(key=lambda item: (item["start"], item["end"]))
    verified_names = _load_verified_speaker_names(
        speaker_map_path,
        {turn["speaker_id"] for turn in cleaned},
        speaker_map_source_hash,
    )

    passages = []
    current = []
    max_duration = 45.0
    max_words = 100
    max_gap = 8.0

    def word_count(turn):
        return len(str(turn.get("text", "")).split())

    def build_passage(turns, passage_number):
        speakers = list(dict.fromkeys(turn["speaker_id"] for turn in turns if turn.get("speaker_id")))
        labeled_turn_text = []
        for turn in turns:
            speaker_id = turn["speaker_id"]
            participant_name = verified_names.get(speaker_id)
            speaker_label = (
                f"{speaker_id} ({participant_name})"
                if participant_name
                else speaker_id
            )
            text = turn.get("text", "").strip()
            if text:
                labeled_turn_text.append(f"{speaker_label}: {text}")
        return {
            "passage_id": f"PASSAGE_{passage_number:04d}",
            "start": turns[0]["start"],
            "end": turns[-1]["end"],
            "duration": round(turns[-1]["end"] - turns[0]["start"], 3),
            "speaker_ids": speakers,
            "turn_ids": list(dict.fromkeys(
                source_turn_id
                for turn in turns
                for source_turn_id in (
                    turn.get("source_turn_ids") or [turn["turn_id"]]
                )
            )),
            "source_chunks": list(dict.fromkeys(
                source_chunk
                for turn in turns
                for source_chunk in turn.get("source_chunks", [])
            )),
            "overlap": any(turn["overlap"] for turn in turns),
            "word_count": sum(word_count(turn) for turn in turns),
            "text": " ".join(labeled_turn_text),
            "turns": turns,
        }

    for turn in cleaned:
        if not current:
            current = [turn]
            continue

        current_start = current[0]["start"]
        current_end = current[-1]["end"]
        duration = turn["end"] - current_start
        words = sum(word_count(item) for item in current)
        gap = turn["start"] - current_end

        should_split = (
            duration > max_duration
            or words + word_count(turn) > max_words
            or gap > max_gap
        )

        if should_split:
            passages.append(build_passage(current, len(passages) + 1))
            current = [turn]
        else:
            current.append(turn)

    if current:
        passages.append(build_passage(current, len(passages) + 1))

    output_data = {
        "recording_id": recording_id,
        "recording_name": recording_name,
        "source_transcript": str(transcript_path),
        "total_source_turns": len(cleaned),
        "total_passages": len(passages),
        "passages": passages,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(output_data, handle, ensure_ascii=False, indent=2)

    return output_path


def _load_verified_speaker_names(
    speaker_map_path: Path | None,
    allowed_speaker_ids: set[str],
    expected_source_hash: str | None = None,
) -> dict[str, str]:
    if speaker_map_path is None:
        return {}

    speaker_map_path = Path(speaker_map_path)
    if not speaker_map_path.is_file():
        return {}

    try:
        with speaker_map_path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        print(f"[WARNING] Could not read speaker identity map {speaker_map_path}: {exc}")
        return {}

    if not isinstance(data, dict) or not isinstance(data.get("speakers"), dict):
        print(f"[WARNING] Invalid speaker identity map: {speaker_map_path}")
        return {}
    if (
        expected_source_hash
        and data.get("source_transcript_sha256") != expected_source_hash
    ):
        print(
            "[WARNING] Speaker identity map does not match the current "
            f"transcript: {speaker_map_path}"
        )
        return {}

    verified_names = {}
    for speaker_id, entry in data["speakers"].items():
        if (
            str(speaker_id) not in allowed_speaker_ids
            or not isinstance(entry, dict)
            or not verified_identity_is_supported(entry)
        ):
            continue
        participant_name = str(entry.get("participant_name") or "").strip()
        if participant_name:
            verified_names[str(speaker_id)] = participant_name
    return verified_names


def vectorize_texts(texts: list[str]) -> np.ndarray:
    if not texts:
        raise ValueError("No passages are available for embedding.")
    if any(not text.strip() for text in texts):
        raise ValueError("Cannot embed an empty passage.")
    device_mode = os.getenv("ZOHOMEETINGIQ_DEVICE", "auto").strip().lower()
    if device_mode not in {"auto", "cpu", "cuda"}:
        raise ValueError("ZOHOMEETINGIQ_DEVICE must be auto, cpu, or cuda.")
    if device_mode == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "ZOHOMEETINGIQ_DEVICE=cuda was requested, but CUDA is unavailable."
        )
    device = (
        "cuda"
        if device_mode != "cpu" and torch.cuda.is_available()
        else "cpu"
    )
    print(f"[EMBEDDING] Using device: {device}")
    model = SentenceTransformer(MODEL_NAME, device=device)
    try:
        try:
            embeddings = model.encode(
                texts,
                batch_size=16,
                show_progress_bar=False,
                convert_to_numpy=True,
                normalize_embeddings=True,
            ).astype(np.float32)
        except RuntimeError as exc:
            if device != "cuda" or device_mode != "auto" or not any(
                marker in str(exc).lower()
                for marker in ("cuda", "out of memory", "cublas", "cudnn")
            ):
                raise

            print(f"[GPU FALLBACK] Embedding failed on CUDA: {exc}")
            del model
            model = None
            torch.cuda.empty_cache()
            model = SentenceTransformer(MODEL_NAME, device="cpu")
            embeddings = model.encode(
                texts,
                batch_size=16,
                show_progress_bar=False,
                convert_to_numpy=True,
                normalize_embeddings=True,
            ).astype(np.float32)
        return embeddings
    finally:
        if model is not None:
            del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def vectorize_searchable_passages(searchable_path: Path, output_dir: Path, recording_id: str) -> Path:
    if not searchable_path.exists():
        raise FileNotFoundError(f"Missing searchable passages: {searchable_path}")

    with searchable_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    passages = payload.get("passages") or []
    if not passages:
        raise ValueError(f"No passages available for recording {recording_id}")

    texts = [str(item.get("text", "")).strip() for item in passages]
    if any(not text for text in texts):
        raise ValueError(f"Some passages are empty for recording {recording_id}")

    output_dir.mkdir(parents=True, exist_ok=True)
    embeddings = vectorize_texts(texts)

    np.save(output_dir / "embeddings.npy", embeddings)

    metadata = {
        "recording_id": recording_id,
        "model": MODEL_NAME,
        "dimensions": int(embeddings.shape[1]),
        "total_embeddings": int(embeddings.shape[0]),
        "normalized": True,
        "similarity_metric": "cosine",
        "source_file": str(searchable_path),
        "passages": passages,
    }

    metadata_path = output_dir / "embedding_metadata.json"
    with metadata_path.open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, ensure_ascii=False, indent=2)

    return metadata_path


def delete_raw_video_files(process_dir: Path) -> None:
    for file_name in [
        "original.mp4.part",
        "audio.wav",
        "transcript.json",
        "final_transcript.json",
    ]:
        file_path = process_dir / file_name
        if file_path.exists():
            file_path.unlink()

    for folder_name in ["audio", "audio_chunks", "chunks", "temp", "runtime", "_whisperx"]:
        folder_path = process_dir / folder_name
        if folder_path.exists():
            shutil.rmtree(folder_path, ignore_errors=True)


def run_optional_identity_processing(
    recording_id: str,
    video_path: Path,
    transcript_path: Path,
) -> dict:
    try:
        from speaker_identification.pipeline import run_identity_pipeline

        result = run_identity_pipeline(
            recording_id=recording_id,
            video_path=video_path,
            transcript_path=transcript_path,
        )
        warning_count = len(result.get("errors", []))
        status = "completed_with_warnings" if warning_count else "completed"
        print(
            "[IDENTITY] "
            f"{status}: {recording_id}; "
            f"device Torch={result.get('torch_device', 'unknown')}, "
            f"face={result.get('face_detector_device', 'unknown')}, "
            f"OCR={result.get('ocr_device', 'unknown')}; "
            f"elapsed={result.get('elapsed_seconds', 'unknown')}s"
        )
        return {**result, "status": status}
    except Exception as exc:
        print(
            f"[IDENTITY][WARNING] Optional identity processing failed for "
            f"{recording_id}; continuing transcription/indexing flow: {exc}"
        )
        return {"recording_id": recording_id, "status": "failed", "error": str(exc)}


def rebuild_recording_embeddings(
    recording_dir: Path,
    recording_id: str,
    recording_name: str,
    identity_result: dict | None = None,
) -> dict[str, str]:
    from speaker_identification.schemas import (
        empty_speaker_map,
        identified_transcript,
        speaker_turn_transcript,
        transcript_sha256,
        transcript_speaker_ids,
    )

    recording_dir = Path(recording_dir)
    transcript_path = recording_dir / "transcripts" / "diarized_transcript.json"
    identity_result = identity_result or {}
    raw_speaker_map_path = identity_result.get("speaker_map_path")
    speaker_map_path = (
        Path(raw_speaker_map_path)
        if raw_speaker_map_path
        else recording_dir / "speaker_identification" / "speaker_map.json"
    )
    raw_speaker_turns_path = identity_result.get("speaker_turns_path")
    speaker_turns_path = (
        Path(raw_speaker_turns_path)
        if raw_speaker_turns_path
        else recording_dir / "speaker_identification" / "speaker_turns.json"
    )
    source_hash = transcript_sha256(transcript_path)
    speaker_turn_data = None
    if speaker_turns_path.is_file():
        try:
            with speaker_turns_path.open("r", encoding="utf-8") as handle:
                speaker_turn_data = json.load(handle)
        except (OSError, json.JSONDecodeError) as exc:
            print(
                f"[WARNING] Could not read clean speaker turns "
                f"{speaker_turns_path}: {exc}"
            )
        if (
            not isinstance(speaker_turn_data, dict)
            or speaker_turn_data.get("source_transcript_sha256") != source_hash
            or not isinstance(speaker_turn_data.get("conversation"), list)
        ):
            print(
                "[WARNING] Clean speaker turns are stale or invalid; "
                f"rebuilding from {transcript_path}."
            )
            speaker_turn_data = None

    if speaker_turn_data is None:
        with transcript_path.open("r", encoding="utf-8") as handle:
            transcript = json.load(handle)
        speaker_map = empty_speaker_map(
            recording_id,
            transcript_speaker_ids(transcript),
            source_hash,
        )
        if speaker_map_path.is_file():
            try:
                with speaker_map_path.open("r", encoding="utf-8") as handle:
                    candidate_map = json.load(handle)
            except (OSError, json.JSONDecodeError) as exc:
                print(
                    f"[WARNING] Could not read speaker map "
                    f"{speaker_map_path}: {exc}"
                )
            else:
                if (
                    isinstance(candidate_map, dict)
                    and candidate_map.get("source_transcript_sha256") == source_hash
                    and isinstance(candidate_map.get("speakers"), dict)
                ):
                    speaker_map = candidate_map
                else:
                    print(
                        "[WARNING] Speaker map is stale or invalid; "
                        "building clean turns without unverified names."
                    )

        identified = identified_transcript(transcript, speaker_map)
        speaker_turn_data = speaker_turn_transcript(identified, source_hash)
        speaker_turns_path.parent.mkdir(parents=True, exist_ok=True)
        with speaker_turns_path.open("w", encoding="utf-8") as handle:
            json.dump(speaker_turn_data, handle, ensure_ascii=False, indent=2)

    searchable_path = build_searchable_passages(
        transcript_path=speaker_turns_path,
        output_path=recording_dir / "transcripts" / "searchable_passages.json",
        recording_id=recording_id,
        recording_name=recording_name,
        speaker_map_path=speaker_map_path,
        speaker_map_source_hash=source_hash,
    )
    metadata_path = vectorize_searchable_passages(
        searchable_path=searchable_path,
        output_dir=recording_dir / "embeddings",
        recording_id=recording_id,
    )
    result = {
        "searchable_passages_path": str(searchable_path),
        "embedding_metadata_path": str(metadata_path),
        "embeddings_path": str(metadata_path.parent / "embeddings.npy"),
        "speaker_turns_path": str(speaker_turns_path),
    }
    return result


def process_recording(recording: dict, token: str, base_root: Path) -> dict:
    recording_id = normalize_recording_id(recording)
    title = (
        recording.get("topic")
        or recording.get("title")
        or recording.get("resourceName")
        or f"Meeting {recording_id[-6:]}"
    )

    output_dir = make_processing_dir(recording_id)
    if is_recording_processed(output_dir):
        print(f"[SKIP] Recording {recording_id} is already indexed.")
        return {
            "recording_id": recording_id,
            "title": title,
            "status": "skipped",
            "output_dir": str(output_dir),
        }

    print(f"\n[START] Processing recording {recording_id} - {title}")

    try:
        from scripts.download_zoho_recording import download_one_recording

        video_path = output_dir / "original.mp4"
        if not video_path.is_file() or video_path.stat().st_size == 0:
            result = download_one_recording(
                recording=recording,
                token=token,
                output_dir=output_dir,
                recording_number=1,
            )
            if result.get("mp4", {}).get("status") != "success":
                raise RuntimeError("MP4 download failed.")
            video_path = Path(result["mp4"]["path"])
        else:
            print(f"[REUSE] Using downloaded video: {video_path}")

        if not video_path.is_file():
            raise FileNotFoundError(f"Downloaded video not found: {video_path}")

        ffmpeg_bin = get_ffmpeg_bin()
        ffmpeg_name = "ffmpeg.exe" if os.name == "nt" else "ffmpeg"
        ffmpeg_path = ffmpeg_bin / ffmpeg_name if ffmpeg_bin else None
        if not ffmpeg_path or not ffmpeg_path.is_file():
            raise FileNotFoundError("FFmpeg was not found on PATH.")

        if not video_has_audio_stream(video_path, ffmpeg_bin):
            reason = "The downloaded MP4 contains no audio stream."
            mark_unavailable(recording_id, title, reason, status="no_audio")
            raise RuntimeError(reason)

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
        else:
            print(f"[REUSE] Using extracted audio: {audio_path}")
        if not audio_path.is_file() or audio_path.stat().st_size == 0:
            raise RuntimeError("Audio extraction did not produce a usable WAV file.")
        if not audio_contains_signal(audio_path):
            reason = "Extracted audio is silent or too quiet for reliable speech recognition."
            mark_unavailable(recording_id, title, reason, status="no_audio")
            raise RuntimeError(reason)

        diarization_dir = output_dir / "_whisperx"
        environment = os.environ.copy()
        environment["WHISPERX_OUTPUT_DIR"] = str(diarization_dir)
        try:
            subprocess.run(
                [sys.executable, str(DIARIZATION_SCRIPT), "--audio", str(audio_path)],
                check=True,
                env=environment,
            )
        except subprocess.CalledProcessError:
            manifest_path = diarization_dir / "manifest.json"
            if manifest_path.is_file():
                with manifest_path.open("r", encoding="utf-8") as handle:
                    manifest = json.load(handle)
                if manifest.get("final_status") == "no_speech":
                    mark_unavailable(
                        recording_id,
                        title,
                        manifest.get(
                            "failure_reason",
                            "WhisperX found no speech to transcribe.",
                        ),
                        status="no_speech_detected",
                    )
            raise

        diarized_path = diarization_dir / "final_transcript.json"
        if not diarized_path.is_file():
            raise FileNotFoundError(f"Diarized transcript not generated at {diarized_path}")

        transcript_path = output_dir / "transcripts" / "diarized_transcript.json"
        transcript_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(diarized_path, transcript_path)

        identity_result = run_optional_identity_processing(
            recording_id,
            video_path,
            transcript_path,
        )
        rebuild_recording_embeddings(
            output_dir,
            recording_id,
            title,
            identity_result,
        )
        delete_raw_video_files(output_dir)
        mark_processed(recording_id, title, output_dir)

        return {
            "recording_id": recording_id,
            "title": title,
            "status": "processed",
            "identity_status": identity_result.get("status"),
            "output_dir": str(output_dir),
        }
    except Exception as exc:
        raise RuntimeError(f"Failed to process recording {recording_id}: {exc}") from exc


def is_recording_processed(output_dir: Path) -> bool:
    required_files = (
        output_dir / "transcripts" / "diarized_transcript.json",
        output_dir / "transcripts" / "searchable_passages.json",
        output_dir / "embeddings" / "embedding_metadata.json",
        output_dir / "embeddings" / "embeddings.npy",
    )
    return all(path.is_file() for path in required_files)


def get_new_recordings() -> list[dict]:
    token = get_access_token()
    _, recordings = get_recordings(token)

    state = load_state()
    processed_ids = {item.get("recording_id") for item in state.get("processed_recordings", []) if item.get("recording_id")}
    unavailable_ids = {item.get("recording_id") for item in state.get("unavailable_recordings", []) if item.get("recording_id")}

    pending = []
    for recording in recordings:
        recording_id = None
        try:
            recording_id = normalize_recording_id(recording)
        except Exception:
            continue

        if recording_id not in processed_ids and recording_id not in unavailable_ids:
            pending.append(recording)

    return pending


def process_pending_recordings(limit: int | str = 5) -> list[dict]:
    if limit != "all" and (not isinstance(limit, int) or limit < 1):
        raise ValueError("PROCESS_LIMIT must be a positive integer or 'all'.")

    token = get_access_token()
    _, recordings = get_recordings(token)
    state = load_state()
    unavailable_ids = {
        item.get("recording_id")
        for item in state.get("unavailable_recordings", [])
        if item.get("recording_id")
    }
    pending = []
    for recording in recordings:
        try:
            recording_id = normalize_recording_id(recording)
        except Exception:
            continue
        if (
            not is_recording_processed(make_processing_dir(recording_id))
            and recording_id not in unavailable_ids
        ):
            pending.append(recording)

    pending.sort(
        key=lambda recording: (
            recording_duration_seconds(recording) is None,
            recording_duration_seconds(recording) or float("inf"),
        )
    )

    if limit != "all":
        pending = pending[:limit]

    results = []
    print(f"[INFO] {len(pending)} unprocessed recording(s) selected.")
    if pending:
        print("[INFO] Selected order (shortest to longest):")
        for index, recording in enumerate(pending, 1):
            duration = recording_duration_seconds(recording)
            duration_label = (
                f"{duration / 60:.1f} min"
                if duration is not None
                else "duration unknown"
            )
            recording_id = normalize_recording_id(recording)
            title = (
                recording.get("topic")
                or recording.get("title")
                or f"Meeting {recording_id[-6:]}"
            )
            print(
                f"  {index}. {title} ({recording_id}) - {duration_label}",
                flush=True,
            )

    for recording in pending:
        try:
            result = process_recording(recording, token, RECORDINGS_ROOT)
            results.append(result)
            print(f"[{result['status'].upper()}] {result['recording_id']}.")
        except Exception as exc:
            recording_id = normalize_recording_id(recording)
            title = (
                recording.get("topic")
                or recording.get("title")
                or f"Meeting {recording_id[-6:]}"
            )
            current_state = load_state()
            unavailable_ids = {
                item.get("recording_id")
                for item in current_state.get("unavailable_recordings", [])
                if item.get("recording_id")
            }
            if recording_id not in unavailable_ids:
                mark_failed(recording_id, title, str(exc))
            print(f"[ERROR] {exc}")
            results.append({
                "recording_id": recording_id,
                "status": "unavailable" if recording_id in unavailable_ids else "failed",
                "error": str(exc),
            })
    return results
