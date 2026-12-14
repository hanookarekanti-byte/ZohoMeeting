
import hashlib
import json
import os
import urllib.error
import urllib.request
from contextlib import asynccontextmanager
from pathlib import Path
import re
from typing import Literal
import numpy as np
from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from speaker_identification.identity_resolver import (
    resolve_speaker_identity,
    verified_identity_is_supported,
)
from speaker_identification.manual_identity_store import (
    IdentityStoreError,
    IdentityStorageError,
    IdentityValidationError,
    InvalidTranscriptError,
    MappingNotFoundError,
    MappingVersionConflictError,
    MeetingNotFoundError,
    ManualIdentityStore,
    SidecarCorruptError,
    StaleSidecarError,
)
from local_recording import (
    InvalidLocalVideo,
    configured_local_video_path,
    create_processing_job,
    get_processing_job,
    run_processing_job,
    save_uploaded_video,
    validate_video_file,
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

DATA_DIR = Path(
    os.getenv(
        "BRAIN_LOCAL_DATA_DIR",
        str(PROJECT_ROOT / "data")
    )
).expanduser().resolve()

RECORDINGS_DIR = DATA_DIR / "recordings"
STATE_FILE = DATA_DIR / "processed_recordings.json"

os.environ.setdefault(
    "HF_HOME",
    str(DATA_DIR / "_model_cache" / "huggingface")
)

OLLAMA_URL = "http://localhost:11434/api/chat"
OLLAMA_MODEL = "qwen2.5:3b"

TOP_K = 5
MAX_HISTORY_MESSAGES = 8
OLLAMA_TIMEOUT = 180
SEMANTIC_CANDIDATE_COUNT = 12
BM25_CANDIDATE_COUNT = 12
RRF_K = 60
FINAL_PASSAGE_COUNT = 6
GLOBAL_SEARCH_CANDIDATE_COUNT = 12
CONTEXT_NEIGHBOR_TURNS = 1
CONTEXT_MAX_TURNS = 20
CONTEXT_MAX_CHARS = 12000
SUMMARY_CHUNK_MAX_CHARS = 6000
SUMMARY_AGGREGATION_MAX_CHARS = 5000
GLOBAL_SUMMARY_CACHE_SIZE = 8
GLOBAL_SUMMARY_RESULT_MAX_CHARS = 5000
ENABLE_CROSS_ENCODER_RERANKING = False
CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# Active recording data
passages = []
embeddings = None
embedding_model = None
diarized_conversation = []
diarized_speaker_ids = []
speaker_identity_map = {}
speaker_display_names = {}
bm25_index = None
bm25_recording_id = None
_cross_encoder = None
_global_embedding_models = {}
_global_summary_cache = {}

selected_recording_id = None
selected_recording_name = ""
selected_recording_path = None

# ============================================================
# 2. TIMESTAMP FORMATTING
# ============================================================

def format_timestamp(seconds):
    seconds = max(0, int(float(seconds)))

    hours = seconds // 3600
    minutes = (seconds % 3600) // 60
    remaining_seconds = seconds % 60

    return (
        f"{hours:02d}:"
        f"{minutes:02d}:"
        f"{remaining_seconds:02d}"
    )


def load_verified_speaker_map(recording_path, allowed_speaker_ids):
    identity_path = (
        Path(recording_path)
        / "speaker_identification"
        / "speaker_map.json"
    )
    if not identity_path.is_file():
        return {}

    try:
        with identity_path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        print(f"[WARNING] Could not read speaker identity map {identity_path}: {exc}")
        return {}

    if not isinstance(data, dict) or not isinstance(data.get("speakers"), dict):
        print(f"[WARNING] Invalid speaker identity map: {identity_path}")
        return {}

    allowed = {str(value) for value in allowed_speaker_ids}
    verified = {}
    for speaker_id, entry in data["speakers"].items():
        if (
            str(speaker_id) not in allowed
            or not isinstance(entry, dict)
            or not verified_identity_is_supported(entry)
        ):
            continue
        participant_name = str(entry.get("participant_name") or "").strip()
        if not participant_name:
            print(
                f"[WARNING] Ignoring verified identity without a name for "
                f"{speaker_id} in {identity_path}"
            )
            continue
        verified[str(speaker_id)] = {
            "participant_id": entry.get("participant_id"),
            "participant_name": participant_name,
            "identity_status": "VERIFIED",
        }
    return verified


def _speaker_identity(speaker_id, turn_id=None):
    meeting_id = selected_recording_id
    pipeline_name = speaker_display_names.get(str(speaker_id))
    if pipeline_name:
        return {
            "meeting_id": meeting_id,
            "participant_id": None,
            "participant_name": None,
            "display_name": pipeline_name,
            "identity_status": "UNVERIFIED",
            "verification_status": "UNVERIFIED",
            "identity_source": "hybrid_video_pipeline",
        }
    if meeting_id:
        resolved = resolve_speaker_identity(
            RECORDINGS_DIR,
            meeting_id,
            speaker_id,
            turn_id,
        )
        identity_status = resolved["identity_status"]
        if identity_status == "VERIFIED":
            return {
                "meeting_id": meeting_id,
                "participant_id": resolved["participant_id"],
                "participant_name": resolved["participant_name"],
                "display_name": resolved["participant_name"],
                "identity_status": "VERIFIED",
                "verification_status": "VERIFIED",
                "identity_source": resolved["identity_source"],
                "mapping_status": resolved["mapping_status"],
            }
        if identity_status == "UNVERIFIED":
            return {
                "meeting_id": meeting_id,
                "participant_id": resolved["participant_id"],
                "participant_name": None,
                "display_name": str(speaker_id or "").strip() or "UNKNOWN",
                "identity_status": "UNVERIFIED",
                "verification_status": "UNVERIFIED",
                "identity_source": resolved["identity_source"],
                "mapping_status": resolved["mapping_status"],
            }
        return {
            "meeting_id": meeting_id,
            "participant_id": None,
            "participant_name": None,
            "display_name": str(speaker_id or "").strip() or "UNKNOWN",
            "identity_status": "UNKNOWN",
            "verification_status": "UNKNOWN",
            "identity_source": None,
            "mapping_status": resolved["mapping_status"],
        }

    identity = speaker_identity_map.get(str(speaker_id))
    if identity and identity.get("identity_status") == "VERIFIED":
        return {
            "participant_id": identity.get("participant_id"),
            "participant_name": identity.get("participant_name"),
            "display_name": identity.get("participant_name"),
            "identity_status": "VERIFIED",
            "verification_status": "VERIFIED",
            "identity_source": "legacy_verified_map",
        }
    return {
        "participant_id": None,
        "participant_name": None,
        "display_name": str(speaker_id or "").strip() or "UNKNOWN",
        "identity_status": "UNKNOWN",
        "verification_status": "UNKNOWN",
        "identity_source": None,
    }


def _speaker_display_name(speaker_id, turn_id=None):
    speaker_id = str(speaker_id or "").strip() or "UNKNOWN"
    identity = _speaker_identity(speaker_id, turn_id)
    if identity["identity_status"] == "VERIFIED":
        return identity["participant_name"]
    if identity.get("display_name") and identity["display_name"] != speaker_id:
        return identity["display_name"]
    match = re.fullmatch(r"(PIPELINE_)?SPEAKER_(\d+)", speaker_id)
    if match:
        speaker_number = int(match.group(2))
        if match.group(1):
            return f"Speaker {speaker_number}" if speaker_number else "Speaker"
        return f"Speaker {speaker_number + 1}"
    if speaker_id.startswith(("SPEAKER_", "PIPELINE_SPEAKER_")):
        return "Speaker"
    return "Speaker" if speaker_id == "UNKNOWN" else speaker_id


def _is_fallback_speaker_label(value):
    normalized = " ".join(str(value or "").split()).strip()
    return (
        normalized.casefold() in {
            "a",
            "of",
            "speaker",
            "unknown",
            "unidentified speaker",
            "participant speaking",
        }
        or re.fullmatch(r"speaker\s+\d+", normalized, flags=re.IGNORECASE) is not None
        or re.fullmatch(
            r"(?:PIPELINE_)?SPEAKER_[A-Za-z0-9_-]+",
            normalized,
            flags=re.IGNORECASE,
        ) is not None
    )


def _source_speaker_name(speaker_id, turn_id=None, supplied_name=None, identity=None):
    if identity is None:
        identity = _speaker_identity(speaker_id, turn_id)
    if identity.get("identity_status") == "VERIFIED":
        name = str(identity.get("participant_name") or "").strip()
        if name and not _is_fallback_speaker_label(name):
            return name

    if isinstance(supplied_name, list):
        names = [
            str(name).strip()
            for name in supplied_name
            if str(name).strip() and not _is_fallback_speaker_label(name)
        ]
        if names:
            return ", ".join(dict.fromkeys(names))
    else:
        name = str(supplied_name or "").strip()
        if name and not _is_fallback_speaker_label(name):
            return name

    return "Participant speaking"


def _sanitize_internal_speaker_ids(text, turn_id=None):
    def replace(match):
        speaker_id = match.group(0)
        return _speaker_display_name(speaker_id, turn_id)

    return re.sub(
        r"\b(?:PIPELINE_)?SPEAKER_[A-Za-z0-9_-]+\b",
        replace,
        str(text),
    )


def _sanitize_internal_turn_ids(text):
    text = re.sub(r"\[\[?TURN_[A-Za-z0-9_-]+\]\]?", "", str(text))
    text = re.sub(r"\bTURN_[A-Za-z0-9_-]+\b", "", text)
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    text = re.sub(r"([.!?])(?:\s*[.!?])+", r"\1", text)
    text = re.sub(r"\(\s*\)|\[\s*\]", "", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()


def _sanitize_model_text(text, turn_id=None):
    return _sanitize_fallback_speaker_labels(
        _sanitize_internal_turn_ids(
            _sanitize_internal_speaker_ids(text, turn_id)
        )
    )


def _sanitize_fallback_speaker_labels(text):
    replacements = {}

    def replace(match):
        label = match.group(0).casefold()
        if label not in replacements:
            if not replacements:
                replacements[label] = "a participant"
            elif len(replacements) == 1:
                replacements[label] = "another participant"
            else:
                replacements[label] = "a different participant"
        return replacements[label]

    sanitized = re.sub(
        r"\b(?:speaker(?:\s+\d+)?|unidentified speaker)\b",
        replace,
        str(text),
        flags=re.IGNORECASE,
    )
    return re.sub(r"^([a-z])", lambda match: match.group(1).upper(), sanitized)


def _sanitize_global_speaker_ids(text, turns):
    labels = {}
    ambiguous_ids = set()
    for turn in turns:
        speaker_id = str(turn.get("speaker_id") or "").strip()
        speaker_name = str(turn.get("speaker_name") or "").strip()
        if not speaker_id or not speaker_name:
            continue
        if speaker_id in labels and labels[speaker_id] != speaker_name:
            ambiguous_ids.add(speaker_id)
        else:
            labels[speaker_id] = speaker_name

    def replace(match):
        speaker_id = match.group(0)
        if speaker_id in labels and speaker_id not in ambiguous_ids:
            return labels[speaker_id]
        speaker_number = re.fullmatch(r"SPEAKER_(\d+)", speaker_id)
        if speaker_number:
            return f"Speaker {int(speaker_number.group(1)) + 1}"
        return "Speaker"

    return re.sub(
        r"\b(?:PIPELINE_)?SPEAKER_[A-Za-z0-9_-]+\b",
        replace,
        str(text),
    )


def _speaker_context_label(speaker_id, turn_id=None):
    identity = _speaker_identity(speaker_id, turn_id)
    if identity["identity_status"] == "VERIFIED":
        return f"VERIFIED participant: {identity['participant_name']}"
    return _speaker_display_name(speaker_id, turn_id)


# ============================================================
# 3. PROCESSING STATE
# ============================================================

def load_processing_state():

    if not STATE_FILE.is_file():
        return {
            "processed_recordings": [],
            "unavailable_recordings": [],
            "failed_recordings": [],
        }

    try:
        with STATE_FILE.open("r", encoding="utf-8") as handle:
            state = json.load(handle)

        if not isinstance(state, dict):
            raise ValueError("Invalid processing state format.")

        return state

    except Exception as exc:

        print(f"[WARNING] Could not read processing state: {exc}")

        return {
            "processed_recordings": [],
            "unavailable_recordings": [],
            "failed_recordings": [],
        }


# ============================================================
# 4. DISCOVER RECORDINGS
# ============================================================

def discover_recordings():

    results = []

    state = load_processing_state()

    unavailable = {
        str(item.get("recording_id")): item
        for item in state.get("unavailable_recordings", [])
        if isinstance(item, dict) and item.get("recording_id")
    }

    failed = {
        str(item.get("recording_id")): item
        for item in state.get("failed_recordings", [])
        if isinstance(item, dict) and item.get("recording_id")
    }

    seen_ids = set()

    directories = (
        sorted(RECORDINGS_DIR.iterdir(), key=lambda item: item.name.lower())
        if RECORDINGS_DIR.exists()
        else []
    )

    for directory in directories:

        if not directory.is_dir():
            continue

        recording_id = directory.name
        seen_ids.add(recording_id)

        unavailable_item = unavailable.get(recording_id)
        failed_item = failed.get(recording_id)

        transcript_path = (
            directory / "transcripts" / "searchable_passages.json"
        )

        diarized_path = (
            directory / "transcripts" / "diarized_transcript.json"
        )

        metadata_path = (
            directory / "embeddings" / "embedding_metadata.json"
        )

        embeddings_path = (
            metadata_path.parent / "embeddings.npy"
        )

        title = (
            (unavailable_item or {}).get("recording_name")
            or (failed_item or {}).get("recording_name")
            or f"Meeting {recording_id[-6:]}"
        )

        chat_ready = False
        passage_count = 0

        if all(
            path.is_file()
            for path in (
                transcript_path,
                diarized_path,
                metadata_path,
                embeddings_path,
            )
        ):

            try:

                with transcript_path.open("r", encoding="utf-8") as handle:
                    transcript_data = json.load(handle)

                with diarized_path.open("r", encoding="utf-8") as handle:
                    diarized_data = json.load(handle)

                with metadata_path.open("r", encoding="utf-8") as handle:
                    metadata = json.load(handle)

                passages_data = transcript_data.get("passages") or []

                vectors = np.load(
                    embeddings_path,
                    mmap_mode="r"
                )

                passage_count = len(passages_data)

                chat_ready = bool(
                    passages_data
                    and diarized_data.get("conversation")
                    and diarized_data.get("speaker_ids")
                    and vectors.ndim == 2
                    and len(passages_data) == vectors.shape[0]
                    and metadata.get("total_embeddings") == vectors.shape[0]
                    and metadata.get("dimensions") == vectors.shape[1]
                )

                title = (
                    transcript_data.get("title")
                    or transcript_data.get("recording_name")
                    or transcript_data.get("meeting_name")
                    or title
                )

            except Exception as exc:

                print(
                    f"[WARNING] Invalid recording {recording_id}: {exc}"
                )

        if chat_ready:

            results.append({
                "id": recording_id,
                "title": str(title),
                "path": str(directory),
                "transcript_path": str(transcript_path),
                "diarized_path": str(diarized_path),
                "metadata_path": str(metadata_path),
                "status": "completed",
                "status_label": "Ready to chat",
                "chat_available": True,
                "passage_count": passage_count,
                "reason": None,
            })

        elif unavailable_item:

            status = unavailable_item.get("status") or "no_audio"

            if status not in ("no_audio", "no_speech_detected"):
                status = "no_audio"

            results.append({
                "id": recording_id,
                "title": str(title),
                "path": str(directory),
                "status": status,
                "status_label": (
                    "No usable audio"
                    if status == "no_audio"
                    else "No speech detected"
                ),
                "chat_available": False,
                "passage_count": 0,
                "reason": unavailable_item.get(
                    "reason",
                    "This recording cannot currently be processed."
                ),
            })

        elif failed_item:

            results.append({
                "id": recording_id,
                "title": str(title),
                "path": str(directory),
                "status": "processing_failed",
                "status_label": "Processing failed",
                "chat_available": False,
                "passage_count": 0,
                "reason": failed_item.get(
                    "reason",
                    "Processing failed. It can be retried."
                ),
            })

        else:

            results.append({
                "id": recording_id,
                "title": str(title),
                "path": str(directory),
                "status": "not_processed",
                "status_label": "Not processed",
                "chat_available": False,
                "passage_count": 0,
                "reason": (
                    "This recording has not completed transcription "
                    "and indexing."
                ),
            })

    # Legacy entries without recording folders
    for recording_id, item in unavailable.items():

        if recording_id in seen_ids:
            continue

        status = item.get("status") or "no_audio"

        if status not in ("no_audio", "no_speech_detected"):
            status = "no_audio"

        results.append({
            "id": recording_id,
            "title": item.get("recording_name")
            or f"Meeting {recording_id[-6:]}",
            "status": status,
            "status_label": (
                "No usable audio"
                if status == "no_audio"
                else "No speech detected"
            ),
            "chat_available": False,
            "passage_count": 0,
            "reason": item.get("reason"),
        })

    for recording_id, item in failed.items():

        if recording_id in seen_ids:
            continue

        results.append({
            "id": recording_id,
            "title": item.get("recording_name")
            or f"Meeting {recording_id[-6:]}",
            "status": "processing_failed",
            "status_label": "Processing failed",
            "chat_available": False,
            "passage_count": 0,
            "reason": item.get("reason"),
        })

    hybrid_results = _discover_hybrid_recordings()
    hybrid_ids = {item["id"] for item in hybrid_results}
    results = [item for item in results if item["id"] not in hybrid_ids]
    results.extend(hybrid_results)
    return results


def _discover_hybrid_recordings():
    hybrid_root = DATA_DIR / "zoho_hybrid_pipeline" / "recordings"
    if not hybrid_root.is_dir():
        return []

    results = []
    for directory in sorted(hybrid_root.iterdir(), key=lambda item: item.name.lower()):
        if not directory.is_dir():
            continue
        manifest_path = directory / "manifest.json"
        manifest = {}
        if manifest_path.is_file():
            try:
                with manifest_path.open("r", encoding="utf-8") as handle:
                    manifest = json.load(handle)
            except (OSError, json.JSONDecodeError) as exc:
                print(f"[WARNING] Could not read hybrid manifest {manifest_path}: {exc}")

        recording_id = directory.name
        transcript_path = directory / "transcripts" / "diarization_named.json"
        passages_path = directory / "transcripts" / "searchable_passages.json"
        metadata_path = directory / "embeddings" / "embedding_metadata.json"
        embeddings_path = directory / "embeddings" / "embeddings.npy"
        hybrid_stage = (manifest.get("stages") or {}).get("hybrid") or {}
        hybrid_output_dir = (
            manifest.get("hybrid_output_dir")
            or hybrid_stage.get("output_dir")
        )
        hybrid_diarization_path = (
            Path(hybrid_output_dir) / "diarization.json"
            if hybrid_output_dir
            else None
        )
        ready = False
        passage_count = 0
        if all(path.is_file() for path in (
            transcript_path,
            passages_path,
            metadata_path,
            embeddings_path,
        )):
            try:
                with passages_path.open("r", encoding="utf-8") as handle:
                    passage_data = json.load(handle)
                with metadata_path.open("r", encoding="utf-8") as handle:
                    metadata = json.load(handle)
                vectors = np.load(embeddings_path, mmap_mode="r")
                indexed_passages = passage_data.get("passages") or []
                passage_count = len(indexed_passages)
                ready = bool(
                    isinstance(passage_data, dict)
                    and indexed_passages
                    and vectors.ndim == 2
                    and len(indexed_passages) == vectors.shape[0]
                    and metadata.get("total_embeddings") == vectors.shape[0]
                    and metadata.get("dimensions") == vectors.shape[1]
                )
            except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
                print(f"[WARNING] Invalid hybrid recording {recording_id}: {exc}")

        status = "completed" if ready else str(manifest.get("status") or "not_processed")
        status_labels = {
            "completed": "Ready to chat",
            "processed": "Ready to chat",
            "processing": "Processing",
            "failed": "Processing failed",
            "skipped_no_audio": "No usable audio",
            "skipped_no_speech": "No speech detected",
            "skipped_no_speakers": "No speakers detected",
            "diarization_ready": "Diarization complete; indexing required",
        }
        results.append({
            "id": recording_id,
            "title": str(manifest.get("title") or f"Meeting {recording_id[-6:]}"),
            "path": str(directory),
            "transcript_path": str(transcript_path),
            "passages_path": str(passages_path),
            "metadata_path": str(metadata_path),
            "hybrid_diarization_path": (
                str(hybrid_diarization_path) if hybrid_diarization_path else None
            ),
            "status": status,
            "status_label": status_labels.get(status, "Not processed"),
            "chat_available": ready,
            "passage_count": passage_count,
            "reason": manifest.get("error") or manifest.get("skip_reason"),
            "record_type": "hybrid",
        })
    return results


def _load_hybrid_diarization_turns(meeting, named_turns):
    diarization_path = meeting.get("hybrid_diarization_path")
    if not diarization_path or not Path(diarization_path).is_file():
        return None

    with Path(diarization_path).open("r", encoding="utf-8") as handle:
        diarization = json.load(handle)
    diarization_turns = (
        diarization.get("turns") if isinstance(diarization, dict) else None
    )
    if not isinstance(diarization_turns, list):
        raise ValueError("Hybrid diarization is missing its turns list.")
    if len(diarization_turns) != len(named_turns):
        raise ValueError("Hybrid diarization does not match the clean transcript.")

    for index, (named, diarized) in enumerate(
        zip(named_turns, diarization_turns),
        start=1,
    ):
        try:
            timestamps_match = (
                abs(float(named["start"]) - float(diarized["start"])) <= 0.001
                and abs(float(named["end"]) - float(diarized["end"])) <= 0.001
            )
        except (KeyError, TypeError, ValueError):
            timestamps_match = False
        if (
            not isinstance(named, dict)
            or not isinstance(diarized, dict)
            or not timestamps_match
            or named.get("text") != diarized.get("text")
            or not str(diarized.get("speaker_id") or "").strip()
        ):
            raise ValueError(
                f"Hybrid diarization turn {index} does not match the clean transcript."
            )
    return diarization_turns


def _build_hybrid_conversation(named_turns, diarization_turns=None):
    if not isinstance(named_turns, list):
        raise ValueError("Named transcript is missing or invalid.")
    if diarization_turns is not None and (
        not isinstance(diarization_turns, list)
        or len(diarization_turns) != len(named_turns)
    ):
        raise ValueError("Hybrid diarization does not match the clean transcript.")

    identity_keys = []
    names_by_key = {}
    fallback_keys = set()
    for index, turn in enumerate(named_turns):
        if not isinstance(turn, dict):
            raise ValueError("Named transcript contains an invalid turn.")
        raw_name = turn.get("speaker_name")
        names = raw_name if isinstance(raw_name, list) else [raw_name]
        names = [
            " ".join(str(name).split()).strip()
            for name in names
            if (
                isinstance(name, str)
                and name.strip()
                and name.strip().casefold() not in {"none", "null"}
                and not _is_fallback_speaker_label(name)
            )
        ]
        diarized_turn = diarization_turns[index] if diarization_turns else None
        if diarized_turn is not None and not isinstance(diarized_turn, dict):
            raise ValueError("Hybrid diarization contains an invalid turn.")
        diarized_speaker_id = str(
            (diarized_turn or {}).get("speaker_id") or ""
        ).strip()
        if diarized_speaker_id.casefold() not in {
            "",
            "unknown",
            "speaker_unknown",
            "none",
            "null",
        }:
            identity_key = ("diarization", diarized_speaker_id.casefold())
            fallback_keys.add(identity_key)
        elif names:
            identity_key = ("name", json.dumps(names, ensure_ascii=False))
        else:
            identity_key = ("unidentified",)
        identity_keys.append((identity_key, names))
        if names:
            names_by_key.setdefault(identity_key, names)

    speaker_ids_by_key = {}
    display_names = {}
    next_fallback_label = 1
    conversation = []
    for index, (turn, identity) in enumerate(
        zip(named_turns, identity_keys),
        start=1,
    ):
        identity_key, turn_names = identity
        speaker_id = speaker_ids_by_key.get(identity_key)
        if speaker_id is None:
            speaker_id = f"PIPELINE_SPEAKER_{len(speaker_ids_by_key) + 1:04d}"
            speaker_ids_by_key[identity_key] = speaker_id
            names = names_by_key.get(identity_key, turn_names)
            if len(names) == 1:
                display_name = names[0]
            elif names:
                display_name = f"Possible speakers ({', '.join(names)})"
            elif identity_key in fallback_keys:
                display_name = f"Speaker {next_fallback_label}"
                next_fallback_label += 1
            else:
                display_name = "Unidentified speaker"
            display_names[speaker_id] = display_name

        conversation.append({
            "turn_id": str(turn.get("turn_id") or f"TURN_{index:04d}"),
            "speaker_id": speaker_id,
            "speaker_name": display_names[speaker_id],
            "start": float(turn["start"]),
            "end": float(turn["end"]),
            "text": str(turn.get("text") or "").strip(),
        })

    return conversation, list(speaker_ids_by_key.values()), display_names


# ============================================================
# 5. LOAD SELECTED RECORDING
# ============================================================

def load_recording(recording_id=None):

    global passages
    global embeddings
    global embedding_model
    global selected_recording_id
    global selected_recording_name
    global selected_recording_path
    global diarized_conversation
    global diarized_speaker_ids
    global speaker_identity_map
    global speaker_display_names

    discovered = discover_recordings()

    if not discovered:
        raise FileNotFoundError(
            "No recordings were found."
        )

    if recording_id is None:

        selected = next(
            (
                item for item in discovered
                if item.get("chat_available")
            ),
            None
        )

    else:

        selected = next(
            (
                item for item in discovered
                if item["id"] == recording_id
            ),
            None
        )

    if selected is None:

        if recording_id:
            raise FileNotFoundError(
                f"Recording {recording_id} was not found."
            )

        raise FileNotFoundError(
            "No chat-ready recordings were found."
        )

    if not selected.get("chat_available"):

        raise ValueError(
            f"{selected['title']} is unavailable: "
            f"{selected.get('reason') or selected['status_label']}"
        )

    transcript_path = Path(selected["transcript_path"])
    metadata_path = Path(selected["metadata_path"])
    embeddings_path = metadata_path.parent / "embeddings.npy"
    with metadata_path.open("r", encoding="utf-8") as handle:
        metadata = json.load(handle)

    new_display_names = {}
    if selected.get("record_type") == "hybrid":
        with transcript_path.open("r", encoding="utf-8") as handle:
            named_turns = json.load(handle)
        with Path(selected["passages_path"]).open("r", encoding="utf-8") as handle:
            transcript_data = json.load(handle)
        if not isinstance(named_turns, list) or not named_turns:
            raise ValueError("Named transcript is missing or invalid.")
        new_passages = transcript_data.get("passages") or []
        diarization_turns = _load_hybrid_diarization_turns(selected, named_turns)
        (
            new_conversation,
            new_speaker_ids,
            new_display_names,
        ) = _build_hybrid_conversation(named_turns, diarization_turns)
        new_identity_map = {}
    else:
        diarized_path = Path(selected["diarized_path"])
        with transcript_path.open("r", encoding="utf-8") as handle:
            transcript_data = json.load(handle)
        with diarized_path.open("r", encoding="utf-8") as handle:
            diarized_data = json.load(handle)
        new_passages = transcript_data["passages"]
        new_conversation = diarized_data.get("conversation", [])
        new_speaker_ids = diarized_data.get("speaker_ids", [])
        if not isinstance(new_conversation, list) or not new_conversation:
            raise ValueError("Diarized conversation is missing or invalid.")
        if not isinstance(new_speaker_ids, list):
            raise ValueError("Diarized speaker IDs are invalid.")
        new_identity_map = load_verified_speaker_map(
            selected["path"],
            new_speaker_ids,
        )

    new_embeddings = np.load(embeddings_path)

    if len(new_passages) != len(new_embeddings):
        raise ValueError(
            "Passage count does not match embedding count."
        )

    if len(new_passages) != metadata["total_embeddings"]:
        raise ValueError(
            "Metadata passage count mismatch."
        )

    if new_embeddings.ndim != 2:
        raise ValueError(
            "Embeddings must be a two-dimensional array."
        )

    if new_embeddings.shape[1] != metadata["dimensions"]:
        raise ValueError(
            "Embedding dimension mismatch."
        )

    print("[INFO] Loading embedding model...")

    from sentence_transformers import SentenceTransformer

    new_embedding_model = SentenceTransformer(
        metadata["model"],
        device="cpu"
    )

    passages = new_passages
    embeddings = new_embeddings
    embedding_model = new_embedding_model
    diarized_conversation = new_conversation
    diarized_speaker_ids = new_speaker_ids
    speaker_identity_map = new_identity_map
    speaker_display_names = new_display_names

    selected_recording_id = selected["id"]
    selected_recording_name = selected["title"]
    selected_recording_path = selected["path"]

    print("[SUCCESS] Recording loaded:", selected_recording_name)
    print("[INFO] Passages:", len(passages))
    print("[INFO] Embedding shape:", embeddings.shape)

    return {
        "id": selected_recording_id,
        "title": selected_recording_name,
        "path": selected_recording_path,
    }


# ============================================================
# 6. APPLICATION LIFESPAN
# ============================================================

@asynccontextmanager
async def lifespan(app: FastAPI):

    try:
        load_recording()

    except Exception as exc:

        print("[WARNING] No recording loaded at startup:", exc)

    yield


# ============================================================
# 7. FASTAPI APPLICATION
# ============================================================

app = FastAPI(
    title="Zoho Meeting RAG Chatbot",
    description="Timestamp-aware meeting transcript assistant",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================
# 8. REQUEST MODELS
# ============================================================

class ChatMessage(BaseModel):

    role: str
    content: str


class ChatRequest(BaseModel):

    question: str = Field(
        min_length=1,
        max_length=5000
    )

    history: list[ChatMessage] = Field(
        default_factory=list
    )

    recording_id: str | None = None
    scope: Literal["meeting", "global"] = "meeting"
    meeting_title_overrides: dict[str, str] = Field(default_factory=dict)


class ManualIdentityMappingRequest(BaseModel):

    participant_id: str | None = Field(default=None, max_length=200)
    participant_name: str | None = Field(default=None, max_length=200)
    status: Literal["VERIFIED", "UNVERIFIED", "UNKNOWN"]
    verification_method: Literal["manual_audio_review"] = "manual_audio_review"
    evidence_turn_ids: list[str] = Field(default_factory=list)
    reviewer: str | None = Field(default=None, max_length=200)
    reason: str | None = Field(default=None, max_length=200)
    expected_mapping_version: int = Field(ge=0)


class ManualTurnOverrideRequest(ManualIdentityMappingRequest):

    reason: str = Field(min_length=1, max_length=200)


class ManualIdentityResetRequest(BaseModel):

    confirm: bool
    expected_mapping_version: int = Field(ge=0)
    reason: str = Field(min_length=1, max_length=200)


class ManualIdentityRevalidateRequest(BaseModel):

    confirm_mappings_reviewed: bool
    expected_mapping_version: int = Field(ge=0)
    reason: str = Field(min_length=1, max_length=200)


# ============================================================
# 9. QUERY CLASSIFICATION AND RETRIEVAL
# ============================================================

STOPWORDS = {
    "a", "about", "above", "after", "again", "against", "all", "am",
    "an", "and", "any", "are", "as", "at", "be", "because", "been",
    "before", "being", "below", "between", "both", "but", "by", "can",
    "could", "did", "do", "does", "doing", "down", "during", "each",
    "few", "for", "from", "further", "had", "has", "have", "having", "he",
    "her", "here", "hers", "herself", "him", "himself", "his", "how",
    "i", "if", "in", "into", "is", "it", "its", "itself", "just", "me",
    "more", "most", "my", "myself", "no", "nor", "not", "of", "off",
    "on", "once", "only", "or", "other", "our", "ours", "ourselves",
    "out", "over", "own", "same", "she", "should", "so", "some", "such",
    "than", "that", "the", "their", "theirs", "them", "themselves", "then",
    "there", "these", "they", "this", "those", "through", "to", "too",
    "under", "until", "up", "very", "was", "we", "were", "what", "when",
    "where", "which", "while", "who", "whom", "why", "will", "with",
    "you", "your", "yours", "yourself", "yourselves"
}


def classify_query(question):
    text = (question or "").strip()
    cleaned = re.sub(r"\s+", " ", text)
    normalized = cleaned.lower()

    if not normalized:
        return {
            "query_type": "general_meeting",
            "confidence": 0.0,
            "requires_full_meeting": False,
            "retrieval_strategy": "hybrid",
            "reason": "No question text provided.",
        }

    category_scores = {
        "general_meeting": 0,
        "meeting_summary": 0,
        "topic_specific": 0,
        "speaker_related": 0,
        "decisions_conclusions": 0,
        "action_items_responsibilities": 0,
        "dates_deadlines_timelines": 0,
        "important_events_discussion_points": 0,
        "comparisons": 0,
        "full_meeting": 0,
    }

    def bump(category, score):
        category_scores[category] += score

    phrase_map = {
        "general_meeting": [
            "what was discussed", "what happened", "what was said",
            "what did they discuss", "talk about", "in this meeting",
            "for this meeting"
        ],
        "meeting_summary": [
            "summarize", "summary", "overview", "overall", "whole meeting",
            "entire meeting", "high level", "big picture"
        ],
        "topic_specific": [
            "about the project", "about", "topic", "issue", "problem",
            "concern", "risk", "feature", "requirement", "scope"
        ],
        "speaker_related": [
            "who said", "who mentioned", "who raised", "who suggested",
            "who was speaking", "who was assigned", "who said this",
            "which speaker", "speaker"
        ],
        "decisions_conclusions": [
            "decision", "decisions", "conclusion", "conclusions",
            "agreed", "approved", "final decision", "we decided",
            "resolved", "recommendation"
        ],
        "action_items_responsibilities": [
            "action item", "action items", "task", "tasks", "owner",
            "responsible", "assigned", "who is responsible", "follow up",
            "owners", "to do"
        ],
        "dates_deadlines_timelines": [
            "deadline", "deadlines", "date", "dates", "when", "timeline",
            "schedule", "milestone", "due", "by when", "timeframe"
        ],
        "important_events_discussion_points": [
            "important event", "major issue", "major problem", "key point",
            "important points", "critical discussion", "main challenge",
            "concern raised", "what were the problems"
        ],
        "comparisons": [
            "compare", "comparison", "versus", "difference between",
            "better than", "instead of", "contrast", "initial proposal",
            "final decision"
        ],
        "full_meeting": [
            "entire meeting", "whole meeting", "across the whole meeting",
            "throughout the meeting", "all meeting", "overall meeting"
        ],
    }

    for category, phrases in phrase_map.items():
        for phrase in phrases:
            if phrase in normalized:
                bump(category, 2)

    if any(token in normalized for token in ["who", "whom", "speaker"]):
        bump("speaker_related", 1)

    if any(token in normalized for token in ["decision", "decide", "agreed", "approved"]):
        bump("decisions_conclusions", 2)

    if any(token in normalized for token in ["deadline", "date", "when", "timeline", "due", "schedule"]):
        bump("dates_deadlines_timelines", 2)

    if any(token in normalized for token in ["summary", "summarize", "overview", "overall"]):
        bump("meeting_summary", 3)

    if any(token in normalized for token in ["compare", "difference", "versus", "contrast"]):
        bump("comparisons", 2)

    if any(token in normalized for token in ["issue", "problem", "risk", "challenge", "concern"]):
        bump("important_events_discussion_points", 1)

    if any(token in normalized for token in ["task", "owner", "responsible", "assigned", "follow up"]):
        bump("action_items_responsibilities", 2)

    best_category = max(category_scores, key=category_scores.get)
    confidence = category_scores[best_category]
    if confidence == 0:
        best_category = "general_meeting"
        confidence = 1

    requires_full_meeting = (
        best_category in {"meeting_summary", "full_meeting", "comparisons", "important_events_discussion_points"}
        or "overall" in normalized
        or "throughout the meeting" in normalized
        or "whole meeting" in normalized
    )

    if best_category in {"speaker_related", "action_items_responsibilities"}:
        retrieval_strategy = "keyword_focus"
    elif best_category in {"dates_deadlines_timelines", "comparisons"}:
        retrieval_strategy = "hybrid"
    else:
        retrieval_strategy = "hybrid"

    reason = (
        f"The question appears to target {best_category.replace('_', ' ')} "
        f"with {confidence} matching cues."
    )

    return {
        "query_type": best_category,
        "confidence": min(1.0, max(0.0, confidence / 6.0)),
        "requires_full_meeting": requires_full_meeting,
        "retrieval_strategy": retrieval_strategy,
        "reason": reason,
    }


def _contextualize_retrieval_query(question, history):
    question = str(question or "").strip()
    normalized = question.casefold()
    follow_up_pattern = re.compile(
        r"\b(?:it|this|that|these|those|them|they|there|same|earlier|"
        r"previous|former|latter|next|more|continue|mentioned)\b|"
        r"\b(?:what|how) about\b|\b(?:explain|elaborate) further\b"
    )
    short_follow_up = normalized.strip(" ?!.") in {
        "why",
        "how",
        "when",
        "who",
        "where",
        "which",
        "what next",
    }
    if not follow_up_pattern.search(normalized) and not short_follow_up:
        return question

    previous_user_questions = []
    for message in reversed(history or []):
        role = (
            message.get("role")
            if isinstance(message, dict)
            else getattr(message, "role", None)
        )
        content = (
            message.get("content")
            if isinstance(message, dict)
            else getattr(message, "content", "")
        )
        if role != "user":
            continue
        content = " ".join(str(content or "").split())
        if not content or content.casefold() == normalized:
            continue
        previous_user_questions.append(content[:400])
        if len(previous_user_questions) == 2:
            break

    if not previous_user_questions:
        return question

    previous_user_questions.reverse()
    return (
        f"{question}\nPrevious user topic(s): "
        + " | ".join(previous_user_questions)
    )


def build_bm25_index():
    global bm25_index
    global bm25_recording_id

    if not passages:
        bm25_index = None
        bm25_recording_id = None
        return None

    documents = []

    for passage in passages:
        if not isinstance(passage, dict):
            continue

        text = str(passage.get("text") or "").strip()
        if not text:
            continue

        tokens = [
            token.lower()
            for token in re.findall(r"[A-Za-z0-9]+(?:[._-][A-Za-z0-9]+)*", text)
            if token.lower() not in STOPWORDS and len(token) > 1
        ]

        if tokens:
            documents.append(tokens)

    if not documents:
        bm25_index = None
        bm25_recording_id = None
        return None

    try:
        from rank_bm25 import BM25Okapi
    except Exception as exc:
        print("[WARNING] BM25 is unavailable:", exc)
        bm25_index = None
        bm25_recording_id = None
        return None

    bm25_index = BM25Okapi(documents)
    bm25_recording_id = selected_recording_id
    return bm25_index


def semantic_search(question, limit=SEMANTIC_CANDIDATE_COUNT):
    if embedding_model is None or embeddings is None:
        raise RuntimeError("No active embedding model is loaded.")

    if not passages:
        return []

    query_embedding = embedding_model.encode(
        question,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )

    scores = np.dot(embeddings, query_embedding)
    top_indices = np.argsort(scores)[::-1][:limit]

    results = []
    for index in top_indices:
        passage = passages[int(index)]
        if not isinstance(passage, dict):
            continue

        results.append({
            "passage": passage,
            "score": float(scores[int(index)]),
            "source": "semantic",
        })

    return results


def keyword_search(question, limit=BM25_CANDIDATE_COUNT):
    if not passages:
        return []

    if bm25_index is None or bm25_recording_id != selected_recording_id:
        build_bm25_index()

    if bm25_index is None:
        return []

    tokens = [
        token.lower()
        for token in re.findall(r"[A-Za-z0-9]+(?:[._-][A-Za-z0-9]+)*", question)
        if token.lower() not in STOPWORDS and len(token) > 1
    ]

    if not tokens:
        return []

    scores = bm25_index.get_scores(tokens)
    top_indices = np.argsort(scores)[::-1][:limit]

    results = []
    for index in top_indices:
        passage = passages[int(index)]
        if not isinstance(passage, dict):
            continue

        results.append({
            "passage": passage,
            "score": float(scores[int(index)]),
            "source": "keyword",
        })

    return results


def reciprocal_rank_fusion(semantic_results, keyword_results, k=RRF_K):
    ranked = {}

    def add_results(results, source_name):
        for rank, result in enumerate(results, start=1):
            passage = result.get("passage")
            if not isinstance(passage, dict):
                continue

            passage_id = str(
                passage.get("passage_id")
                or passage.get("turn_id")
                or ""
            ).strip()

            if not passage_id:
                continue

            entry = ranked.setdefault(
                passage_id,
                {
                    "passage": passage,
                    "score": 0.0,
                    "sources": [],
                },
            )

            entry["score"] += 1.0 / (k + rank)
            entry["sources"].append({
                "source": source_name,
                "rank": rank,
                "score": float(result.get("score", 0.0)),
            })

    add_results(semantic_results, "semantic")
    add_results(keyword_results, "keyword")

    fused = []
    for passage_id, entry in ranked.items():
        fused.append({
            "passage": entry["passage"],
            "score": float(entry["score"]),
            "source": "hybrid",
            "sources": entry["sources"],
        })

    fused.sort(key=lambda item: item["score"], reverse=True)
    return fused


def get_cross_encoder():
    global _cross_encoder

    if not ENABLE_CROSS_ENCODER_RERANKING:
        return None

    if _cross_encoder is not None:
        return _cross_encoder

    try:
        from sentence_transformers import CrossEncoder
    except Exception as exc:
        print("[WARNING] Cross-encoder unavailable:", exc)
        return None

    try:
        _cross_encoder = CrossEncoder(CROSS_ENCODER_MODEL, device="cpu")
    except Exception as exc:
        print("[WARNING] Cross-encoder model failed to load:", exc)
        return None

    return _cross_encoder


def rerank_with_cross_encoder(question, results, limit=None):
    if not results:
        return []

    cross_encoder = get_cross_encoder()
    if cross_encoder is None:
        return results

    pairs = [
        (question, str(item.get("passage", {}).get("text") or ""))
        for item in results
    ]

    if not pairs:
        return results

    try:
        scores = cross_encoder.predict(pairs)
    except Exception as exc:
        print("[WARNING] Cross-encoder rerank failed:", exc)
        return results

    reranked = []
    for item, score in zip(results, scores):
        candidate = dict(item)
        candidate["score"] = float(score)
        reranked.append(candidate)

    reranked.sort(key=lambda item: item["score"], reverse=True)

    if limit is not None:
        return reranked[:limit]

    return reranked


def retrieve_passages(question, top_k=TOP_K, classification=None):
    if embedding_model is None or embeddings is None:
        raise RuntimeError("No active embedding model is loaded.")

    if classification is None:
        classification = classify_query(question)

    retrieval_strategy = classification.get("retrieval_strategy", "hybrid")

    if retrieval_strategy == "semantic_only":
        candidates = semantic_search(question, limit=SEMANTIC_CANDIDATE_COUNT)
    elif retrieval_strategy == "keyword_only":
        candidates = keyword_search(question, limit=BM25_CANDIDATE_COUNT)
    else:
        semantic_candidates = semantic_search(
            question,
            limit=SEMANTIC_CANDIDATE_COUNT,
        )
        keyword_candidates = keyword_search(
            question,
            limit=BM25_CANDIDATE_COUNT,
        )
        candidates = reciprocal_rank_fusion(
            semantic_candidates,
            keyword_candidates,
            k=RRF_K,
        )

    if not candidates and retrieval_strategy != "keyword_only":
        fallback_candidates = keyword_search(question, limit=BM25_CANDIDATE_COUNT)
        if fallback_candidates:
            candidates = fallback_candidates

    if not candidates and retrieval_strategy != "semantic_only":
        fallback_candidates = semantic_search(question, limit=SEMANTIC_CANDIDATE_COUNT)
        if fallback_candidates:
            candidates = fallback_candidates

    candidates = rerank_with_cross_encoder(
        question,
        candidates,
        limit=max(top_k, FINAL_PASSAGE_COUNT),
    ) if ENABLE_CROSS_ENCODER_RERANKING else candidates

    deduplicated = []
    seen_ids = set()
    for item in candidates:
        passage = item.get("passage")
        if not isinstance(passage, dict):
            continue

        passage_id = str(passage.get("passage_id") or "").strip()
        if not passage_id:
            continue

        if passage_id in seen_ids:
            continue

        seen_ids.add(passage_id)
        deduplicated.append({
            "passage": passage,
            "score": float(item.get("score", 0.0)),
            "source": item.get("source", "hybrid"),
            "sources": item.get("sources", []),
        })

    if not deduplicated:
        return []

    deduplicated.sort(key=lambda item: item["score"], reverse=True)
    return deduplicated[:top_k]


def _global_search_indexes(recordings=None):
    indexes = []
    recordings_to_search = (
        discover_recordings() if recordings is None else recordings
    )
    for meeting in recordings_to_search:
        if not meeting.get("chat_available"):
            continue
        metadata_path = Path(meeting["metadata_path"])
        passages_path = Path(
            meeting.get("passages_path") or meeting["transcript_path"]
        )
        embeddings_path = metadata_path.parent / "embeddings.npy"
        with passages_path.open("r", encoding="utf-8") as handle:
            passage_data = json.load(handle)
        with metadata_path.open("r", encoding="utf-8") as handle:
            metadata = json.load(handle)
        vectors = np.load(embeddings_path, mmap_mode="r")
        meeting_passages = passage_data.get("passages") or []
        if (
            not meeting_passages
            or vectors.ndim != 2
            or len(meeting_passages) != vectors.shape[0]
            or metadata.get("dimensions") != vectors.shape[1]
        ):
            raise ValueError(
                f"Meeting index is inconsistent for {meeting['title']}."
            )

        conversation_by_id = {}
        identity_map = {}
        if meeting.get("record_type") == "hybrid":
            with Path(meeting["transcript_path"]).open("r", encoding="utf-8") as handle:
                named_turns = json.load(handle)
            diarization_turns = _load_hybrid_diarization_turns(
                meeting,
                named_turns,
            )
            normalized_turns, _, _ = _build_hybrid_conversation(
                named_turns,
                diarization_turns,
            )
            for turn in normalized_turns:
                index = len(conversation_by_id) + 1
                turn_id = str(turn.get("turn_id") or f"TURN_{index:04d}")
                conversation_by_id[turn_id] = turn
        else:
            with Path(meeting["diarized_path"]).open("r", encoding="utf-8") as handle:
                diarized_data = json.load(handle)
            turns = diarized_data.get("conversation") or []
            conversation_by_id = {
                str(turn.get("turn_id")): turn
                for turn in turns
                if isinstance(turn, dict) and turn.get("turn_id")
            }
            identity_map = load_verified_speaker_map(
                meeting["path"],
                diarized_data.get("speaker_ids") or [],
            )

        indexes.append({
            "meeting": meeting,
            "passages": meeting_passages,
            "vectors": vectors,
            "model_name": metadata.get("model"),
            "conversation_by_id": conversation_by_id,
            "identity_map": identity_map,
        })
    return indexes


def _get_global_embedding_model(model_name):
    if model_name not in _global_embedding_models:
        from sentence_transformers import SentenceTransformer

        _global_embedding_models[model_name] = SentenceTransformer(
            model_name,
            device="cpu",
        )
    return _global_embedding_models[model_name]


def retrieve_global_passages(question, top_k=TOP_K, indexes=None):
    indexes = _global_search_indexes() if indexes is None else indexes
    if not indexes:
        raise FileNotFoundError("No processed meetings are available for global chat.")

    ranked = {}
    try:
        from rank_bm25 import BM25Okapi
    except ImportError as exc:
        raise RuntimeError("The rank-bm25 dependency is required for global search.") from exc

    def add_ranked(index, candidates, source_name):
        meeting = index["meeting"]
        for rank, passage_index in enumerate(candidates, start=1):
            passage = index["passages"][int(passage_index)]
            passage_id = str(passage.get("passage_id") or passage_index)
            key = f"{meeting['id']}::{passage_id}"
            entry = ranked.setdefault(key, {
                "passage": passage,
                "score": 0.0,
                "sources": [],
                "meeting_id": meeting["id"],
                "meeting_title": meeting["title"],
                "meeting_path": meeting["path"],
                "record_type": meeting.get("record_type", "legacy"),
                "conversation_by_id": index["conversation_by_id"],
                "identity_map": index["identity_map"],
            })
            entry["score"] += 1.0 / (RRF_K + rank)
            entry["sources"].append(source_name)

    query_by_model = {}
    for index in indexes:
        model_name = index["model_name"]
        if not model_name:
            raise ValueError(
                f"Embedding model metadata is missing for {index['meeting']['title']}."
            )
        if model_name not in query_by_model:
            model = _get_global_embedding_model(model_name)
            query_by_model[model_name] = model.encode(
                question,
                normalize_embeddings=True,
                convert_to_numpy=True,
            )

        query_vector = query_by_model[model_name]
        vectors = index["vectors"]
        if vectors.shape[1] != len(query_vector):
            raise ValueError(
                f"Embedding dimension mismatch for {index['meeting']['title']}."
            )
        semantic_scores = np.dot(vectors, query_vector)
        semantic_indices = np.argsort(semantic_scores)[::-1][
            :GLOBAL_SEARCH_CANDIDATE_COUNT
        ]
        add_ranked(index, semantic_indices, "semantic")

        tokenized_passages = [
            [
                token.lower()
                for token in re.findall(
                    r"[A-Za-z0-9]+(?:[._-][A-Za-z0-9]+)*",
                    str(passage.get("text") or ""),
                )
                if token.lower() not in STOPWORDS and len(token) > 1
            ]
            for passage in index["passages"]
        ]
        bm25 = BM25Okapi(tokenized_passages)
        query_tokens = [
            token.lower()
            for token in re.findall(
                r"[A-Za-z0-9]+(?:[._-][A-Za-z0-9]+)*",
                question,
            )
            if token.lower() not in STOPWORDS and len(token) > 1
        ]
        if query_tokens:
            keyword_scores = bm25.get_scores(query_tokens)
            keyword_indices = np.argsort(keyword_scores)[::-1][
                :GLOBAL_SEARCH_CANDIDATE_COUNT
            ]
            if any(keyword_scores[int(item)] > 0 for item in keyword_indices):
                add_ranked(index, keyword_indices, "keyword")

    results = sorted(
        ranked.values(),
        key=lambda item: item["score"],
        reverse=True,
    )
    return results[:top_k]


def _meeting_display_title(meeting_id, original_title, overrides):
    override = overrides.get(str(meeting_id))
    if isinstance(override, str):
        display_title = " ".join(override.split())[:120]
        if display_title:
            return display_title
    return original_title


def build_global_context(
    results,
    max_chars=CONTEXT_MAX_CHARS,
    meeting_title_overrides=None,
):
    meeting_title_overrides = meeting_title_overrides or {}
    context_lines = []
    context_turns = []
    sources = []
    seen_turns = set()
    next_turn_number = 1

    for result in results:
        passage = result["passage"]
        meeting_title = _meeting_display_title(
            result["meeting_id"],
            result["meeting_title"],
            meeting_title_overrides,
        )
        passage_turns = passage.get("turns") or []
        if not passage_turns:
            passage_turns = [{
                "turn_id": str(passage.get("passage_id") or "PASSAGE"),
                "start": passage.get("start", 0),
                "end": passage.get("end", passage.get("start", 0)),
                "text": passage.get("text", ""),
            }]
        for passage_turn in passage_turns:
            original_turn_id = str(passage_turn.get("turn_id") or "").strip()
            key = (result["meeting_id"], original_turn_id)
            if original_turn_id and key in seen_turns:
                continue
            if original_turn_id:
                seen_turns.add(key)
            full_turn = result["conversation_by_id"].get(original_turn_id, {})
            text = str(passage_turn.get("text") or full_turn.get("text") or "").strip()
            if not text:
                continue
            start = float(passage_turn.get("start", full_turn.get("start", 0)))
            end = float(passage_turn.get("end", full_turn.get("end", start)))
            speaker_id = str(full_turn.get("speaker_id") or "").strip()
            raw_speaker_name = (
                passage_turn.get("speaker_name")
                or full_turn.get("speaker_name")
            )
            identity = result["identity_map"].get(speaker_id, {})
            speaker_name = _source_speaker_name(
                speaker_id,
                original_turn_id,
                raw_speaker_name,
                identity,
            )

            turn_id = f"TURN_{next_turn_number:06d}"
            next_turn_number += 1
            timestamp = format_timestamp(start)
            line = (
                f"[{turn_id}] [{meeting_title} | {timestamp}] "
                f"[{speaker_name}] {text}"
            )
            if context_lines and sum(map(len, context_lines)) + len(line) > max_chars:
                continue
            context_lines.append(line)
            context_turn = {
                "turn_id": turn_id,
                "speaker_id": speaker_id,
                "speaker_name": speaker_name,
                "meeting_id": result["meeting_id"],
                "meeting_title": meeting_title,
                "start": start,
                "end": end,
                "text": text,
                "passage_id": passage.get("passage_id"),
                "relevance_score": result["score"],
                "identity_status": identity.get("identity_status", "UNKNOWN"),
            }
            context_turns.append(context_turn)
            sources.append({
                **context_turn,
                "timestamp": timestamp,
                "is_retrieved_evidence": True,
            })

    return "\n".join(context_lines), context_turns, sources


def _build_global_corpus_turns(indexes, meeting_title_overrides=None):
    meeting_title_overrides = meeting_title_overrides or {}
    conversation = []
    summary_conversation = []

    for index in indexes:
        meeting = index["meeting"]
        meeting_id = meeting["id"]
        meeting_title = _meeting_display_title(
            meeting_id,
            meeting["title"],
            meeting_title_overrides,
        )
        identity_map = index.get("identity_map") or {}
        local_turns = sorted(
            index["conversation_by_id"].values(),
            key=lambda turn: float(turn.get("start", 0)),
        )
        for local_turn in local_turns:
            text = str(local_turn.get("text") or "").strip()
            if not text:
                continue
            speaker_id = str(local_turn.get("speaker_id") or "").strip() or "UNKNOWN"
            identity = identity_map.get(speaker_id, {})
            speaker_name = _source_speaker_name(
                speaker_id,
                str(local_turn.get("turn_id") or ""),
                local_turn.get("speaker_name"),
                identity,
            )
            turn_id = f"TURN_{len(conversation) + 1:06d}"
            start = float(local_turn.get("start", 0))
            turn = {
                "turn_id": turn_id,
                "speaker_id": speaker_id,
                "speaker_name": speaker_name,
                "identity_status": (
                    "VERIFIED"
                    if speaker_name != "Participant speaking"
                    else "UNKNOWN"
                ),
                "meeting_id": meeting_id,
                "meeting_title": meeting_title,
                "start": start,
                "end": float(local_turn.get("end", start)),
                "text": text,
                "corpus_position": len(conversation),
            }
            conversation.append(turn)
            summary_conversation.append({
                **turn,
                "speaker_id": "UNKNOWN",
            })

    return conversation, summary_conversation


def _summarize_global_meetings(summary_conversation, question):
    meetings = {}
    for turn in summary_conversation:
        meeting_id = str(turn.get("meeting_id") or "").strip()
        if not meeting_id:
            continue
        meeting = meetings.setdefault(meeting_id, {
            "meeting_id": meeting_id,
            "meeting_title": str(turn.get("meeting_title") or "Meeting").strip(),
            "turns": [],
        })
        meeting["turns"].append(turn)

    summaries = []
    for meeting in meetings.values():
        entry = {
            "meeting_id": meeting["meeting_id"],
            "meeting_title": meeting["meeting_title"],
        }
        try:
            entry["summary"] = summarize_full_meeting(
                meeting["turns"],
                question=question,
            )
        except RuntimeError as exc:
            print(
                "[GLOBAL SUMMARY ERROR] "
                f"Meeting {meeting['meeting_id']}: {exc}"
            )
            entry["summary"] = _empty_meeting_summary()
            entry["error"] = str(exc)
        summaries.append(entry)
    return summaries


def _format_global_meeting_summaries(meeting_summaries):
    if not meeting_summaries:
        return "No transcript turns were available in the processed meetings."

    lines = []
    for entry in meeting_summaries:
        summary = entry["summary"]
        title = entry["meeting_title"]
        overview = str(summary.get("meeting_overview") or "").strip()
        overview_ids = summary.get("_overview_supporting_turn_ids") or []
        supported_overview = bool(overview and overview_ids)
        lines.extend(["", f"### {title}"])
        if entry.get("error"):
            lines.append(
                "The local model couldn't complete this meeting's summary. "
                "Please retry this question."
            )
            continue
        if supported_overview:
            lines.append(overview)
        else:
            lines.append("No transcript-supported overview was produced.")

        points = []
        for field in (
            "main_topics",
            "important_points",
            "decisions",
            "problems_and_concerns",
            "action_items",
            "deadlines",
        ):
            for item in summary.get(field) or []:
                if not item.get("supporting_turn_ids"):
                    continue
                text = str(
                    item.get("text")
                    or item.get("task")
                    or item.get("decision")
                    or ""
                ).strip()
                if text and text not in points:
                    points.append(text)
                if len(points) == 2:
                    break
            if len(points) == 2:
                break
        lines.extend(f"- {point}" for point in points)

    return "\n".join(lines).strip()


def _global_summary_source_ids(meeting_summaries, max_per_meeting=3):
    turn_ids = []
    for entry in meeting_summaries:
        summary = entry["summary"]
        selected = []

        for turn_id in summary.get("_overview_supporting_turn_ids") or []:
            if turn_id not in selected:
                selected.append(turn_id)

        for field in (
            "main_topics",
            "important_points",
            "decisions",
            "problems_and_concerns",
            "action_items",
            "deadlines",
        ):
            for item in summary.get(field) or []:
                for turn_id in item.get("supporting_turn_ids") or []:
                    if turn_id not in selected:
                        selected.append(turn_id)
                    if len(selected) >= max_per_meeting:
                        break
                if len(selected) >= max_per_meeting:
                    break
            if len(selected) >= max_per_meeting:
                break

        turn_ids.extend(selected[:max_per_meeting])
    return list(dict.fromkeys(turn_ids))


def _global_sources_for_turn_ids(turn_ids, conversation):
    wanted_ids = set(turn_ids)
    sources = []
    seen = set()
    for turn in conversation:
        turn_id = str(turn.get("turn_id") or "").strip()
        if turn_id not in wanted_ids or turn_id in seen:
            continue
        seen.add(turn_id)
        start = float(turn.get("start", 0))
        sources.append({
            "turn_id": turn_id,
            "speaker_id": turn.get("speaker_id") or "UNKNOWN",
            "speaker_name": _source_speaker_name(
                turn.get("speaker_id"),
                turn_id,
                turn.get("speaker_name"),
            ),
            "identity_status": turn.get("identity_status", "UNKNOWN"),
            "meeting_id": turn["meeting_id"],
            "meeting_title": turn["meeting_title"],
            "timestamp": format_timestamp(start),
            "start": start,
            "end": float(turn.get("end", start)),
            "text": str(turn.get("text") or "").strip(),
            "passage_id": None,
            "relevance_score": 0.0,
            "is_retrieved_evidence": True,
        })
    return sources


def _global_chat_coverage(recordings, indexes):
    indexed_ids = {
        str(index["meeting"].get("id"))
        for index in indexes
        if isinstance(index.get("meeting"), dict)
    }
    excluded = [
        {
            "id": str(recording.get("id") or ""),
            "title": str(recording.get("title") or "Untitled meeting"),
            "status": str(
                recording.get("status_label")
                or recording.get("status")
                or "Not ready to chat"
            ),
        }
        for recording in recordings
        if str(recording.get("id") or "") not in indexed_ids
    ]
    return {
        "indexed_meetings": len(indexed_ids),
        "excluded_meetings": excluded,
        "complete": not excluded,
    }


def _append_global_coverage_note(answer, coverage):
    excluded = coverage["excluded_meetings"]
    if not excluded:
        return answer

    titles = [
        f"{item['title']} ({item['status']})"
        for item in excluded[:5]
    ]
    remaining = len(excluded) - len(titles)
    if remaining:
        titles.append(f"and {remaining} more")
    note = (
        f"**Coverage note:** This answer uses "
        f"{coverage['indexed_meetings']} processed meeting(s). "
        f"{len(excluded)} recording(s) are not searchable: "
        + ", ".join(titles)
        + "."
    )
    return f"{answer}\n\n{note}".strip()


# ============================================================
# 10. BUILD CONTEXT AND EVIDENCE
# ============================================================


def get_context_turns(
    results,
    neighbor_turns=CONTEXT_NEIGHBOR_TURNS,
    max_turns=CONTEXT_MAX_TURNS,
    max_chars=CONTEXT_MAX_CHARS,
):
    if not diarized_conversation:
        return []

    ordered_turns = list(diarized_conversation)
    ordered_turns = [
        turn for turn in ordered_turns
        if isinstance(turn, dict) and turn.get("turn_id") and str(turn.get("text", "")).strip()
    ]
    ordered_turns.sort(key=lambda turn: float(turn.get("start", 0.0)))

    turn_index_by_id = {
        str(turn.get("turn_id")): index
        for index, turn in enumerate(ordered_turns)
    }

    evidence_ids = set()

    for result in results:
        passage = result.get("passage") or {}
        for passage_turn in passage.get("turns") or []:
            if not isinstance(passage_turn, dict):
                continue
            turn_id = str(passage_turn.get("turn_id", "")).strip()
            if turn_id in turn_index_by_id:
                evidence_ids.add(turn_id)

    evidence_indices = {
        turn_index_by_id[turn_id]
        for turn_id in evidence_ids
    }

    selected_indices = set(evidence_indices)
    remaining_turns = max(0, max_turns - len(selected_indices))
    neighbor_candidates = set()

    def context_line_cost(turn):
        turn_id = str(turn.get("turn_id", "")).strip()
        timestamp = format_timestamp(turn.get("start", 0))
        speaker_id = str(turn.get("speaker_id", "")).strip() or "UNKNOWN"
        speaker_context = f"[{_speaker_context_label(speaker_id, turn_id)}]"
        text = str(turn.get("text", "")).strip()
        return len(f"[{turn_id}] [{timestamp}] {speaker_context} {text}")

    for evidence_index in evidence_indices:
        start_index = max(0, evidence_index - max(0, neighbor_turns))
        end_index = min(
            len(ordered_turns),
            evidence_index + max(0, neighbor_turns) + 1,
        )
        neighbor_candidates.update(range(start_index, end_index))

    neighbor_candidates.difference_update(selected_indices)
    ranked_neighbors = sorted(
        neighbor_candidates,
        key=lambda index: (
            min(abs(index - evidence_index) for evidence_index in evidence_indices),
            index,
        ),
    )

    selected_char_count = sum(
        context_line_cost(ordered_turns[index])
        for index in selected_indices
    ) + max(0, len(selected_indices) - 1)
    for index in ranked_neighbors:
        if len(selected_indices) >= max_turns:
            break
        line_length = context_line_cost(ordered_turns[index])
        required_chars = line_length + (1 if selected_indices else 0)
        if selected_char_count + required_chars > max_chars:
            continue
        selected_indices.add(index)
        selected_char_count += required_chars

    if selected_char_count > max_chars:
        print(
            "[WARNING] Retrieved evidence exceeds the configured context "
            f"character limit ({selected_char_count} > {max_chars}); "
            "retaining all evidence turns."
        )

    return [ordered_turns[index] for index in sorted(selected_indices)]


def build_context(
    results,
    neighbor_turns=CONTEXT_NEIGHBOR_TURNS,
    max_turns=CONTEXT_MAX_TURNS,
    max_chars=CONTEXT_MAX_CHARS,
):
    context_parts = []
    sources = []
    seen_turns = set()

    passage_by_turn_id = {}
    for result in results:
        passage = result.get("passage") or {}
        for passage_turn in passage.get("turns") or []:
            if isinstance(passage_turn, dict):
                turn_id = str(passage_turn.get("turn_id", "")).strip()
                if turn_id:
                    passage_by_turn_id.setdefault(turn_id, []).append(
                        (passage.get("passage_id"), result.get("score", 0.0))
                    )

    selected_turns = get_context_turns(
        results,
        neighbor_turns=neighbor_turns,
        max_turns=max_turns,
        max_chars=max_chars,
    )

    for turn in selected_turns:
        turn_id = str(turn.get("turn_id", "")).strip()
        if not turn_id or turn_id in seen_turns:
            continue

        text = str(turn.get("text", "")).strip()
        if not text:
            continue

        seen_turns.add(turn_id)

        start = float(turn.get("start", 0.0))
        timestamp = format_timestamp(start)

        speaker_id = str(turn.get("speaker_id", "")).strip() or "UNKNOWN"
        identity = _speaker_identity(speaker_id, turn_id)
        speaker_context = f"[{_speaker_context_label(speaker_id, turn_id)}]"

        context_parts.append(
            f"[{turn_id}] "
            f"[{timestamp}] "
            f"{speaker_context} "
            f"{text}"
        )

        sources.append({
            "turn_id": turn_id,
            "speaker_id": speaker_id,
            "speaker_name": _source_speaker_name(
                speaker_id,
                turn_id,
                turn.get("speaker_name"),
            ),
            **identity,
            "timestamp": timestamp,
            "start": start,
            "end": float(turn.get("end", start)),
            "text": text,
            "passage_id": (
                passage_by_turn_id.get(turn_id, [(None, 0.0)])[0][0]
            ),
            "relevance_score": max(
                (float(item[1]) for item in passage_by_turn_id.get(turn_id, [])),
                default=0.0,
            ),
            "is_retrieved_evidence": turn_id in passage_by_turn_id,
        })

    context = "\n".join(context_parts)
    return context, sources


# ============================================================
# 11. GENERATE ANSWER USING OLLAMA
# ============================================================

# def validate_and_format_citations(answer, context):

#     citation_pattern = re.compile(r"\[\[(TURN_\d+)\]\]")

#     cited_ids = citation_pattern.findall(answer)

#     if not cited_ids:
#         return (
#             "I couldn't generate an answer with verifiable "
#             "transcript references. Please try rephrasing "
#             "your question."
#         )

#     # Only turns retrieved for the current question are allowed.
#     retrieved_ids = set(
#         re.findall(r"\[(TURN_\d+)\]", context)
#     )

#     # Authoritative lookup from the complete diarized transcript.
#     conversation_by_id = {
#         str(turn.get("turn_id")): turn
#         for turn in diarized_conversation
#         if turn.get("turn_id")
#     }

#     invalid_ids = [
#         turn_id
#         for turn_id in cited_ids
#         if (
#             turn_id not in retrieved_ids
#             or turn_id not in conversation_by_id
#         )
#     ]

#     if invalid_ids:
#         print("[WARNING] Invalid or unretrieved citations:", invalid_ids)

#         return (
#             "I couldn't verify the transcript references "
#             "generated for this answer. Please try again."
#         )

#     def replace_citation(match):

#         turn_id = match.group(1)
#         turn = conversation_by_id[turn_id]

#         timestamp = format_timestamp(turn["start"])

#         speaker_id = str(
#             turn.get("speaker_id", "UNKNOWN")
#         ).strip()

#         if speaker_id not in diarized_speaker_ids:
#             speaker_id = "UNKNOWN"

#         return f"[{timestamp} | {speaker_id}]"

#     return citation_pattern.sub(
#         replace_citation,
#         answer
#     )



def validate_and_format_citations(
    answer,
    context,
    conversation=None,
    global_scope=False,
):

    citation_pattern = re.compile(r"\[\[(TURN_\d+)\]\]")

    cited_ids = citation_pattern.findall(answer)

    if not cited_ids:
        return (
            "I couldn't produce an answer with verifiable "
            "transcript references. Please try again."
        )

    retrieved_ids = set(
        re.findall(r"\[(TURN_\d+)\]", context)
    )

    turns = diarized_conversation if conversation is None else conversation
    conversation_by_id = {
        str(turn.get("turn_id")): turn
        for turn in turns
        if turn.get("turn_id")
    }

    invalid_ids = [
        turn_id
        for turn_id in cited_ids
        if (
            turn_id not in retrieved_ids
            or turn_id not in conversation_by_id
        )
    ]

    if invalid_ids:
        print(
            "[WARNING] Invalid citations:",
            invalid_ids
        )

        return (
            "I couldn't verify the transcript references "
            "in the generated answer. Please try again."
        )

    def replace_citation(match):

        turn_id = match.group(1)
        turn = conversation_by_id[turn_id]

        timestamp = format_timestamp(turn["start"])
        if global_scope:
            meeting_title = str(turn.get("meeting_title") or "Meeting").strip()
            speaker_name = _source_speaker_name(
                turn.get("speaker_id"),
                turn_id,
                turn.get("speaker_name"),
            )
            return f"[{meeting_title} | {timestamp} | {speaker_name}]"

        speaker_id = str(turn.get("speaker_id") or "").strip() or "UNKNOWN"
        speaker_name = _source_speaker_name(
            speaker_id,
            turn_id,
            turn.get("speaker_name"),
        )
        return f"[{timestamp} | {speaker_name}]"

    formatted = citation_pattern.sub(replace_citation, answer)

    if global_scope:
        formatted = _sanitize_internal_turn_ids(
            _sanitize_global_speaker_ids(formatted, turns)
        )
    else:
        formatted = _sanitize_model_text(formatted)
    return formatted


def _strip_inline_citations(text):
    answer = str(text or "")
    timestamp_answer_pattern = re.compile(
        r"(^|[.!?]\s+)[^.!?\r\n]*\btimestamps?\b[^.!?\r\n]*"
        r"[.!?]?",
        re.IGNORECASE | re.MULTILINE,
    )
    citation_pattern = re.compile(
        r"\[\[TURN_[A-Za-z0-9_-]+\]\]|"
        r"\[[^\]\r\n]*\b\d{2}:\d{2}:\d{2}\b[^\]\r\n]*\]"
    )
    answer = timestamp_answer_pattern.sub(
        lambda match: (
            match.group(1)
            if citation_pattern.search(match.group(0))
            else match.group(0)
        ),
        answer,
    )
    answer = re.sub(
        r"\b(?:at|around|near)\s+"
        r"(?:\[\[TURN_[A-Za-z0-9_-]+\]\]|"
        r"\[[^\]\r\n]*\b\d{2}:\d{2}:\d{2}\b[^\]\r\n]*\])"
        r"\s*,?\s*",
        "",
        answer,
        flags=re.IGNORECASE,
    )
    answer = citation_pattern.sub("", answer)
    answer = re.sub(r"\(\s*\)", "", answer)
    answer = re.sub(r"[ \t]{2,}", " ", answer)
    answer = re.sub(r" +([,.;!?])", r"\1", answer)
    answer = re.sub(r"([.!?])\s*,\s*", r"\1 ", answer)
    answer = re.sub(r",\s*(?=[.!?]|$)", "", answer)
    answer = re.sub(r"\n{3,}", "\n\n", answer)
    cleaned = answer.strip()
    if not cleaned and citation_pattern.search(str(text or "")):
        return "The relevant discussion moments are listed below."
    return re.sub(r"^([a-z])", lambda match: match.group(1).upper(), cleaned)


def call_ollama(messages, num_predict=600, temperature=0.1, json_mode=False):
    payload = {
        "model": OLLAMA_MODEL,
        "messages": messages,
        "stream": False,
        "options": {
            "temperature": temperature,
            "num_ctx": 4096,
            "num_predict": num_predict,
        },
    }
    if json_mode:
        payload["format"] = "json"

    request = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(request, timeout=OLLAMA_TIMEOUT) as response:
            result = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        error_body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Ollama HTTP error {exc.code}: {error_body}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Cannot connect to Ollama: {exc}") from exc
    except TimeoutError as exc:
        raise RuntimeError("Ollama request timed out.") from exc

    answer = result.get("message", {}).get("content", "").strip()
    if not answer:
        raise RuntimeError("Ollama returned an empty answer.")
    return answer


def _call_ollama_with_repeat_recovery(
    messages,
    num_predict,
    temperature,
    json_mode=False,
):
    try:
        return call_ollama(
            messages,
            num_predict=num_predict,
            temperature=temperature,
            json_mode=json_mode,
        )
    except RuntimeError as exc:
        if "token repeat limit reached" not in str(exc).casefold():
            raise

        print(
            "[WARNING] Ollama stopped generation after repeating tokens; "
            "retrying once with a shorter output budget."
        )
        retry_messages = [
            *messages,
            {
                "role": "user",
                "content": (
                    "The previous generation stopped because it repeated "
                    "tokens. Regenerate the requested answer concisely, avoid "
                    "repeating phrases, and preserve the required JSON "
                    "structure and transcript citations."
                ),
            },
        ]
        retry_budget = max(128, min(num_predict // 2, 384))
        try:
            return call_ollama(
                retry_messages,
                num_predict=retry_budget,
                temperature=0.0,
                json_mode=json_mode,
            )
        except RuntimeError as retry_error:
            raise RuntimeError(
                "Ollama generation failed after a shorter retry: "
                f"{retry_error}"
            ) from retry_error


def generate_answer(
    question,
    history,
    context,
    conversation=None,
    global_scope=False,
):

    if not context.strip():

        return (
            "I could not find relevant transcript evidence "
            "for this question."
        )

    
    system_prompt = """
You are a meeting transcript question-answering assistant.

Your task is to answer questions using ONLY the meeting transcript
evidence supplied by the user.

MANDATORY OUTPUT RULES:

1. Write a useful answer in complete sentences.
2. Every factual sentence MUST end with one or more citations.
3. Citation syntax MUST be exactly: [[TURN_0158]]
4. Copy turn IDs exactly from the supplied evidence.
5. Never output a factual sentence without a citation.
6. Never infer or guess a participant name.
7. Use a person's name only when it is present in the transcript evidence.
   Never repeat a generated label such as "Speaker 2" or an internal speaker
   ID. If no name is available, say "a participant" or omit the attribution.
8. Focus on substantive discussion, decisions, progress, blockers, actions,
   deadlines, and open questions. Omit greetings, filler, repeated
   acknowledgements, and irrelevant side remarks unless asked about them.
9. Preserve important context, qualifications, and disagreements.
10. Never invent participant names or timestamps.
11. Never add conclusions that are not directly supported.
12. If a statement is uncertain, explicitly say so.
13. Do not output citation IDs by themselves.
14. Never transfer a person's name or speaker mapping across meetings.
15. Attribute statements only to the speaker associated with the cited turn.
16. Treat TURN identifiers as citation markers only; never expose them outside
    the required citation syntax.
17. Synthesize the relevant discussion instead of returning raw transcript
    chunks. When multiple people speak, distinguish their contributions and
    preserve any agreement or disagreement.
18. Put citation markers only at the end of factual sentences. Never use a
    citation marker as a timestamp or place one in the middle of prose.
19. If asked for timestamps, summarize the relevant discussion in your answer;
    the application shows exact times and speakers in the transcript moments.

REQUIRED STRUCTURE:

- Write 2 to 4 explanatory sentences.
- Put the supporting citation at the end of each sentence.
- Do not write a separate references section.
- Do not include unsupported assumptions.

IMPORTANT:
A response without valid [[TURN_XXXX]] citations is incorrect.
A response containing only citations without an explanation is also incorrect.
"""


    if global_scope:
        system_prompt = system_prompt.replace(
            "Never infer or guess a participant name.",
            "Never infer a participant name beyond names present in transcript evidence.",
        )
        system_prompt += """
For global search, evidence lines are verbatim turns from the original
transcripts, selected after reviewing all processed meetings. Treat only those
turns as factual evidence; do not trust assumptions from chat history or
invent details from absent transcript context. Use a person's name only when
present in the cited turn. Do not repeat generated labels such as "Speaker 2"
or internal speaker IDs. When no name is available, describe the speaker as a
participant or omit the attribution. Make clear which meeting contains each
relevant fact. If the excerpts do not directly support an answer, say that the
transcript evidence is insufficient.
"""
    elif speaker_display_names:
        system_prompt = system_prompt.replace(
            "Never infer or guess a participant name.",
            "Never infer a participant name beyond names present in transcript evidence.",
        )

    messages = [
        {
            "role": "system",
            "content": system_prompt,
        }
    ]

    for message in history[-MAX_HISTORY_MESSAGES:]:

        if message.role not in ("user", "assistant"):
            continue

        messages.append({
            "role": message.role,
            "content": message.content,
        })

    
    user_prompt = f"""
You are an assistant that answers questions about meeting transcripts.

MEETING TRANSCRIPT EVIDENCE:
{context}

CURRENT QUESTION:
{question}

INSTRUCTIONS:
1. Answer the question directly in complete, meaningful sentences.
2. Explain what was discussed in a concise, natural answer; do not return raw
   transcript chunks or citations alone.
3. Use a person's name only when it appears in the transcript evidence. Never
   repeat generated labels such as "Speaker 2" or internal speaker IDs. If no
   name is available, say "a participant" or omit the attribution.
4. Cite every factual statement using the exact evidence ID, for example [[TURN_0158]].
5. Use only evidence present in the transcript.
6. Do not invent details, decisions, or speaker identities.
7. If several people discuss the topic, explain each relevant contribution and
   distinguish agreement or disagreement without overstating consensus.
8. If the evidence is insufficient, clearly say what cannot be established.
9. Focus on meaningful content and omit filler or irrelevant conversation.

REQUIRED ANSWER FORMAT:
- Provide a short introductory explanation.
- Attribute statements by a transcript-provided name when available; otherwise
  refer to a participant without using a generated speaker label.
- Use 2 to 4 complete sentences where the evidence supports it.

IMPORTANT:
Your response must contain explanatory text, not just citation IDs.
"""

    if global_scope:
        user_prompt += """
For global search, always make clear which meeting the evidence came from.
Use transcript-provided names when available; otherwise refer to a participant.
Do not repeat generated speaker labels or internal IDs. Verify every factual
claim against the original transcript excerpts supplied above. If an excerpt
does not support a claim, omit it rather than filling gaps with a guess.
"""
    elif speaker_display_names:
        user_prompt += """
Use names present in the transcript; otherwise refer to a participant. Do not
repeat generated speaker labels or internal IDs.
"""


    messages.append({
        "role": "user",
        "content": user_prompt,
    })

    unverifiable_answer = (
        "I couldn't verify an answer from the retrieved transcript evidence. "
        "Please rephrase the question or review the transcript moments."
    )

    try:
        answer = _call_ollama_with_repeat_recovery(
            messages,
            num_predict=600,
            temperature=0.1,
        )
        print(
            "[DEBUG] Ollama answer received; validating transcript citations."
        )
        formatted_answer = validate_and_format_citations(
            answer,
            context,
            conversation=conversation,
            global_scope=global_scope,
        )
        citation_failure_prefixes = (
            "I couldn't produce an answer with verifiable",
            "I couldn't verify the transcript references",
        )
        if not formatted_answer.startswith(citation_failure_prefixes):
            return _sanitize_fallback_speaker_labels(
                _strip_inline_citations(formatted_answer)
            )

        repair_messages = messages + [
            {"role": "assistant", "content": answer},
            {
                "role": "user",
                "content": (
                    "Your previous answer omitted valid citations. Keep its "
                    "meaning, but add one or more exact [[TURN_XXXX]] citations "
                    "from the supplied evidence to every factual sentence. "
                    "Do not invent or alter facts, names, or speaker labels. "
                    "Return only the corrected answer."
                ),
            },
        ]
        try:
            repaired_answer = _call_ollama_with_repeat_recovery(
                repair_messages,
                num_predict=600,
                temperature=0.1,
            )
        except RuntimeError as exc:
            print(f"[WARNING] Citation repair request failed: {exc}")
            return unverifiable_answer
        formatted_repair = validate_and_format_citations(
            repaired_answer,
            context,
            conversation=conversation,
            global_scope=global_scope,
        )
        if not formatted_repair.startswith(citation_failure_prefixes):
            return _sanitize_fallback_speaker_labels(
                _strip_inline_citations(formatted_repair)
            )

        print(
            "[WARNING] Ollama did not provide verifiable citations after "
            "the repair attempt; refusing to return unverified model text."
        )
        return unverifiable_answer
    except RuntimeError:
        raise


SUMMARY_LIST_FIELDS = (
    "main_topics",
    "important_points",
    "decisions",
    "problems_and_concerns",
    "action_items",
    "deadlines",
    "unresolved_questions",
)


def _format_turn_for_model(turn):
    turn_id = str(turn.get("turn_id", "")).strip()
    timestamp = format_timestamp(turn.get("start", 0))
    speaker_id = str(turn.get("speaker_id", "")).strip() or "UNKNOWN"
    text = str(turn.get("text", "")).strip()
    speaker_label = _source_speaker_name(
        speaker_id,
        turn_id,
        turn.get("speaker_name"),
    )
    meeting_title = str(turn.get("meeting_title") or "").strip()
    location = f"[{meeting_title} | {timestamp}]" if meeting_title else f"[{timestamp}]"
    return f"[{turn_id}] {location} [{speaker_label}] {text}"


def chunk_transcript_turns(turns, max_chars=9000):
    if max_chars < 1:
        raise ValueError("max_chars must be greater than zero.")

    ordered_turns = [
        turn for turn in turns
        if isinstance(turn, dict)
        and turn.get("turn_id")
        and str(turn.get("text", "")).strip()
    ]
    ordered_turns.sort(
        key=lambda turn: float(
            turn.get("corpus_position", turn.get("start", 0.0))
        )
    )

    chunks = []
    current_turns = []
    current_lines = []
    current_chars = 0

    for turn in ordered_turns:
        text = str(turn.get("text", "")).strip()
        line = _format_turn_for_model(turn)

        if len(line) > max_chars:
            parts = []
            remaining = text
            while remaining:
                available = max(1, max_chars - len(line) + len(text))
                split_at = min(len(remaining), available)
                if split_at < len(remaining):
                    whitespace = remaining.rfind(" ", 0, split_at + 1)
                    if whitespace > 0:
                        split_at = whitespace
                parts.append(remaining[:split_at].strip())
                remaining = remaining[split_at:].strip()

            for part in parts:
                piece = dict(turn)
                piece["text"] = part
                piece_line = _format_turn_for_model(piece)
                if current_lines:
                    chunks.append({
                        "turns": current_turns,
                        "text": "\n".join(current_lines),
                    })
                    current_turns, current_lines, current_chars = [], [], 0
                chunks.append({"turns": [piece], "text": piece_line})
            continue

        required_chars = len(line) + (1 if current_lines else 0)
        if current_lines and current_chars + required_chars > max_chars:
            chunks.append({
                "turns": current_turns,
                "text": "\n".join(current_lines),
            })
            current_turns, current_lines, current_chars = [], [], 0
            required_chars = len(line)

        current_turns.append(turn)
        current_lines.append(line)
        current_chars += required_chars

    if current_lines:
        chunks.append({
            "turns": current_turns,
            "text": "\n".join(current_lines),
        })

    return chunks


def parse_structured_response(content):
    cleaned = re.sub(
        r"^\s*```(?:json)?\s*|\s*```\s*$",
        "",
        content.strip(),
        flags=re.IGNORECASE,
    )
    decoder = json.JSONDecoder()
    errors = []
    for start in (match.start() for match in re.finditer(r"\{", cleaned)):
        try:
            parsed, _ = decoder.raw_decode(cleaned[start:])
        except json.JSONDecodeError as exc:
            errors.append(exc)
            continue
        if isinstance(parsed, dict):
            return parsed

    if errors:
        raise RuntimeError(f"Ollama returned invalid JSON: {errors[-1]}") from errors[-1]
    raise RuntimeError("Ollama response did not contain a JSON object.")


def call_ollama_json(messages, num_predict=700, temperature=0.1):
    response = _call_ollama_with_repeat_recovery(
        messages,
        num_predict=num_predict,
        temperature=temperature,
        json_mode=True,
    )
    try:
        return parse_structured_response(response)
    except RuntimeError as first_error:
        repair_messages = [
            *messages,
            {"role": "assistant", "content": response},
            {
                "role": "user",
                "content": (
                    "Your previous response was not a valid JSON object. "
                    "Return the same information as exactly one valid JSON "
                    "object, without markdown fences or text outside it. "
                    f"Parser error: {first_error}"
                ),
            },
        ]
        repaired = _call_ollama_with_repeat_recovery(
            repair_messages,
            num_predict=num_predict,
            temperature=0.0,
            json_mode=True,
        )
        try:
            return parse_structured_response(repaired)
        except RuntimeError as retry_error:
            raise RuntimeError(
                "Ollama failed to return valid structured JSON after one "
                f"repair attempt: {retry_error}"
            ) from retry_error


def _turn_lookup(turns):
    return {
        str(turn.get("turn_id")): turn
        for turn in turns
        if isinstance(turn, dict) and turn.get("turn_id")
    }


def _valid_turn_ids(value, turn_lookup):
    if not isinstance(value, list):
        return []
    return list(dict.fromkeys(
        str(turn_id).strip()
        for turn_id in value
        if str(turn_id).strip() in turn_lookup
    ))


def _summary_item(
    value,
    turn_lookup,
    text_keys=("text", "topic", "point", "decision", "task", "question", "deadline"),
):
    if isinstance(value, str):
        value = {"text": value}
    if not isinstance(value, dict):
        return None

    turn_ids = _valid_turn_ids(
        value.get("supporting_turn_ids") or value.get("turn_ids"),
        turn_lookup,
    )
    text = next(
        (str(value.get(key, "")).strip() for key in text_keys if value.get(key)),
        "",
    )
    text = _sanitize_model_text(text, turn_ids[0] if turn_ids else None)
    if not text or not turn_ids:
        return None

    turns = [turn_lookup[turn_id] for turn_id in turn_ids]
    timestamp = format_timestamp(min(float(turn.get("start", 0)) for turn in turns))
    speaker_ids = list(dict.fromkeys(
        str(turn.get("speaker_id", "")).strip() or "UNKNOWN"
        for turn in turns
    ))
    speaker_names = list(dict.fromkeys(
        _source_speaker_name(
            turn.get("speaker_id"),
            turn.get("turn_id"),
            turn.get("speaker_name"),
        )
        for turn in turns
    ))
    normalized = {
        "text": text,
        "supporting_turn_ids": turn_ids,
        "speaker_ids": speaker_ids,
        "speaker_names": speaker_names,
        "timestamp": timestamp,
    }
    if value.get("decision"):
        normalized["decision"] = _sanitize_model_text(
            str(value["decision"]).strip()
        )
        normalized["description"] = _sanitize_model_text(str(
            value.get("description") or value["decision"]
        ).strip())
    if value.get("task"):
        normalized["task"] = _sanitize_model_text(
            str(value["task"]).strip()
        )
        cited_text_turns = [turn_lookup[turn_id] for turn_id in turn_ids]
        owner = str(value.get("assigned_to") or "Not specified").strip()
        deadline = str(value.get("deadline") or "Not specified").strip()
        status = str(value.get("status") or "Not specified").strip()
        normalized["assigned_to"] = (
            owner if _explicitly_supported_value(owner, cited_text_turns)
            else "Not specified"
        )
        normalized["assigned_to"] = _sanitize_model_text(
            normalized["assigned_to"]
        )
        normalized["deadline"] = (
            deadline if _explicitly_supported_value(deadline, cited_text_turns)
            else "Not specified"
        )
        normalized["status"] = (
            status if _explicitly_supported_value(status, cited_text_turns)
            else "Not specified"
        )
    if value.get("deadline"):
        deadline = str(value["deadline"]).strip()
        normalized["deadline"] = (
            deadline if _explicitly_supported_value(
                deadline,
                [turn_lookup[turn_id] for turn_id in turn_ids],
            )
            else "Not specified"
        )
        normalized["deadline"] = _sanitize_model_text(normalized["deadline"])
    if "status" in normalized:
        normalized["status"] = _sanitize_model_text(normalized["status"])
    return normalized


def _normalize_meeting_summary(raw_summary, turns):
    turn_lookup = _turn_lookup(turns)
    overview_turn_ids = [
        turn_id for turn_id in re.findall(
            r"\[\[(TURN_[A-Za-z0-9_-]+)\]\]",
            str(raw_summary.get("meeting_overview", "")),
        )
        if turn_id in turn_lookup
    ]
    evidence_ids = _valid_turn_ids(
        raw_summary.get("supporting_turn_ids"),
        turn_lookup,
    )
    if not overview_turn_ids and evidence_ids:
        overview_turn_ids = evidence_ids[:1]
    evidence_ids.extend(
        turn_id for turn_id in overview_turn_ids if turn_id not in evidence_ids
    )

    raw_overview = str(raw_summary.get("meeting_overview") or "")
    normalized = {
        "meeting_overview": _sanitize_model_text(
            raw_overview,
            overview_turn_ids[0] if overview_turn_ids else None,
        ),
        "_overview_supporting_turn_ids": list(dict.fromkeys(overview_turn_ids)),
    }
    for field in SUMMARY_LIST_FIELDS:
        raw_items = raw_summary.get(field, [])
        if isinstance(raw_items, (str, dict)):
            raw_items = [raw_items]
        normalized[field] = [
            item
            for item in (
                _summary_item(value, turn_lookup)
                for value in raw_items
            )
            if item is not None
        ]
        for item in normalized[field]:
            evidence_ids.extend(
                turn_id for turn_id in item["supporting_turn_ids"]
                if turn_id not in evidence_ids
            )

    normalized["supporting_evidence"] = [
        {
            "turn_id": turn_id,
            "timestamp": format_timestamp(turn_lookup[turn_id].get("start", 0)),
            "speaker_id": str(turn_lookup[turn_id].get("speaker_id", "")).strip() or "UNKNOWN",
            **_speaker_identity(
                str(turn_lookup[turn_id].get("speaker_id", "")).strip() or "UNKNOWN",
                turn_id,
            ),
            "speaker_name": _source_speaker_name(
                str(turn_lookup[turn_id].get("speaker_id", "")).strip() or "UNKNOWN",
                turn_id,
                turn_lookup[turn_id].get("speaker_name"),
            ),
            "text": str(turn_lookup[turn_id].get("text", "")).strip(),
        }
        for turn_id in evidence_ids
    ]
    return normalized


def _empty_meeting_summary():
    return {
        "meeting_overview": "No transcript turns are available for this meeting.",
        "main_topics": [],
        "important_points": [],
        "decisions": [],
        "problems_and_concerns": [],
        "action_items": [],
        "deadlines": [],
        "unresolved_questions": [],
        "supporting_evidence": [],
    }


def _aggregate_summary_batch(summaries, question=None):
    serialized_summaries = json.dumps(summaries, ensure_ascii=False)
    question_instruction = (
        f" Give extra attention to answering this user question: {question}"
        if question
        else ""
    )
    aggregate_messages = [
        {
            "role": "system",
            "content": (
                "Combine the supplied chronological meeting summaries without "
                "adding facts or turn IDs. Every list item must retain "
                "supporting_turn_ids copied from the input. Return one JSON "
                "object with meeting_overview, main_topics, important_points, "
                "decisions, problems_and_concerns, action_items, deadlines, "
                "unresolved_questions, and supporting_turn_ids. Use objects "
                "with text and supporting_turn_ids for ordinary list items. "
                "For decisions use decision, description, supporting_turn_ids; "
                "for action items use task, assigned_to, deadline, status, "
                "supporting_turn_ids. Use Not specified for unsupported owners "
                "or deadlines. Keep substantive topics, decisions, progress, "
                "blockers, actions, deadlines, and open questions. Omit filler, "
                "repeated acknowledgements, and irrelevant side remarks while "
                "preserving important context and qualifications."
                f"{question_instruction}"
            ),
        },
        {
            "role": "user",
            "content": (
                "Chronological intermediate summaries:\n"
                f"{serialized_summaries}\n\n"
                "Keep the categories separate and include only "
                "transcript-supported information."
                + (
                    f"\nPrioritize coverage relevant to: {question}"
                    if question
                    else ""
                )
            ),
        },
    ]
    return call_ollama_json(
        aggregate_messages,
        num_predict=1200,
        temperature=0.1,
    )


def _batch_summary_objects(summaries, max_chars):
    batches = []
    current = []
    current_size = 2
    for summary in summaries:
        serialized = json.dumps(summary, ensure_ascii=False)
        additional_size = len(serialized) + (1 if current else 0)
        if current and current_size + additional_size > max_chars:
            batches.append(current)
            current = []
            current_size = 2
            additional_size = len(serialized)
        current.append(summary)
        current_size += additional_size
    if current:
        batches.append(current)
    return batches


def summarize_full_meeting(
    turns=None,
    max_chunk_chars=SUMMARY_CHUNK_MAX_CHARS,
    question=None,
):
    source_turns = diarized_conversation if turns is None else turns
    chunks = chunk_transcript_turns(source_turns, max_chars=max_chunk_chars)
    if not chunks:
        return _empty_meeting_summary()

    chunk_summaries = []
    for index, chunk in enumerate(chunks, start=1):
        messages = [
            {
                "role": "system",
                "content": (
                    "Summarize only the supplied meeting transcript segment. "
                    "Do not infer missing facts. Preserve supporting TURN IDs. "
                    "Focus on substantive topics, decisions, progress, blockers, "
                    "actions, deadlines, and open questions. Omit greetings, "
                    "filler, repeated acknowledgements, and irrelevant side "
                    "remarks, but preserve important context and qualifications. "
                    "Use a participant's name only when it is present as a "
                    "verified name in the supplied evidence; otherwise say "
                    "'Participant speaking'. Never repeat a speaker ID or a "
                    "generated speaker label. "
                    "Return only JSON with summary and key_points, where each "
                    "key point has text and supporting_turn_ids. Return no more "
                    "than four key points for this segment."
                    + (
                        f" Pay particular attention to: {question}"
                        if question
                        else ""
                    )
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Segment {index} of {len(chunks)} (chronological):\n"
                    f"{chunk['text']}\n\n"
                    "Return JSON: {\"summary\":\"...\","
                    "\"key_points\":[{\"text\":\"...\","
                    "\"supporting_turn_ids\":[\"TURN_0001\"]}]}"
                ),
            },
        ]
        chunk_summaries.append(call_ollama_json(
            messages,
            num_predict=700,
            temperature=0.1,
        ))

    aggregate_inputs = chunk_summaries
    for _ in range(8):
        serialized_size = len(json.dumps(aggregate_inputs, ensure_ascii=False))
        if serialized_size <= SUMMARY_AGGREGATION_MAX_CHARS:
            break
        batches = _batch_summary_objects(
            aggregate_inputs,
            SUMMARY_AGGREGATION_MAX_CHARS,
        )
        aggregate_inputs = [
            _aggregate_summary_batch(batch, question=question)
            for batch in batches
        ]
    else:
        raise RuntimeError(
            "Could not reduce meeting summaries below the model context budget."
        )

    final_result = _aggregate_summary_batch(
        aggregate_inputs,
        question=question,
    )
    result_budget = (
        GLOBAL_SUMMARY_RESULT_MAX_CHARS
        if question
        else SUMMARY_AGGREGATION_MAX_CHARS
    )
    for _ in range(8):
        if len(json.dumps(final_result, ensure_ascii=False)) <= result_budget:
            break
        final_result = _aggregate_summary_batch(
            [final_result],
            question=question,
        )
    else:
        raise RuntimeError(
            "Could not reduce the final meeting summary below the context budget."
        )
    return _normalize_meeting_summary(final_result, source_turns)


def _extract_items_by_chunks(
    turns,
    item_name,
    instruction,
    max_chunk_chars=SUMMARY_CHUNK_MAX_CHARS,
):
    chunks = chunk_transcript_turns(turns, max_chars=max_chunk_chars)
    if not chunks:
        return []

    extracted = []
    for index, chunk in enumerate(chunks, start=1):
        messages = [
            {
                "role": "system",
                "content": (
                    f"Extract only actual, explicitly supported {item_name} "
                    "from the supplied transcript segment. Do not treat "
                    "suggestions, proposals, questions, or tentative ideas "
                    "as completed facts. Do not infer missing details. "
                    f"{instruction}"
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Chronological segment {index} of {len(chunks)}:\n"
                    f"{chunk['text']}\n\n"
                    f"Return only JSON with a {item_name} array. Every item "
                    "must include supporting_turn_ids copied exactly from "
                    "this segment. Return an empty array when none are found."
                ),
            },
        ]
        parsed = call_ollama_json(
            messages,
            num_predict=700,
            temperature=0.1,
        )
        items = parsed.get(item_name, [])
        if isinstance(items, dict):
            items = [items]
        if isinstance(items, list):
            extracted.extend(items)
    return extracted


def _merge_extracted_record(records, record, identity_key):
    identity = re.sub(
        r"\s+",
        " ",
        str(record.get(identity_key, "")).strip().lower(),
    )
    if not identity:
        return

    existing = next(
        (
            item for item in records
            if re.sub(r"\s+", " ", str(item.get(identity_key, "")).strip().lower()) == identity
        ),
        None,
    )
    if existing is None:
        records.append(record)
        return

    existing["supporting_turn_ids"] = list(dict.fromkeys(
        existing["supporting_turn_ids"] + record["supporting_turn_ids"]
    ))
    existing["speaker_ids"] = list(dict.fromkeys(
        existing["speaker_ids"] + record["speaker_ids"]
    ))
    existing["timestamp"] = min(existing["timestamp"], record["timestamp"])


def extract_meeting_decisions(turns=None, max_chunk_chars=9000):
    source_turns = diarized_conversation if turns is None else turns
    raw_items = _extract_items_by_chunks(
        source_turns,
        item_name="decisions",
        instruction=(
            "A decision must be explicitly made, agreed, approved, or "
            "confirmed. Exclude suggestions, proposals, options under "
            "discussion, and unresolved questions. Use JSON items with "
            "decision, description, and supporting_turn_ids."
        ),
        max_chunk_chars=max_chunk_chars,
    )
    turn_lookup = _turn_lookup(source_turns)
    decisions = []
    for raw_item in raw_items:
        if not isinstance(raw_item, dict):
            continue
        turn_ids = _valid_turn_ids(
            raw_item.get("supporting_turn_ids") or raw_item.get("turn_ids"),
            turn_lookup,
        )
        if not turn_ids:
            continue
        decision = _sanitize_model_text(
            str(raw_item.get("decision", "")).strip(),
            turn_ids[0],
        )
        if not decision:
            continue

        cited_turns = [turn_lookup[turn_id] for turn_id in turn_ids]
        record = {
            "decision": decision,
            "description": _sanitize_model_text(
                str(raw_item.get("description") or decision).strip(),
                turn_ids[0],
            ),
            "supporting_turn_ids": turn_ids,
            "speaker_ids": list(dict.fromkeys(
                str(turn.get("speaker_id", "")).strip() or "UNKNOWN"
                for turn in cited_turns
            )),
            "timestamp": format_timestamp(min(
                float(turn.get("start", 0)) for turn in cited_turns
            )),
        }
        _merge_extracted_record(decisions, record, "decision")

    return decisions


def _explicitly_supported_value(value, cited_turns):
    value = str(value or "").strip()
    if not value or value.lower() == "not specified":
        return False

    normalized_value = re.sub(r"\s+", " ", value).casefold()
    transcript_text = " ".join(
        re.sub(r"\s+", " ", str(turn.get("text", ""))).casefold()
        for turn in cited_turns
    )
    return normalized_value in transcript_text


def extract_meeting_action_items(turns=None, max_chunk_chars=9000):
    source_turns = diarized_conversation if turns is None else turns
    raw_items = _extract_items_by_chunks(
        source_turns,
        item_name="action_items",
        instruction=(
            "Extract concrete tasks or follow-up actions only. Set assigned_to "
            "and deadline to Not specified unless the transcript explicitly "
            "states them. Set status to Not specified unless explicitly "
            "stated. Use JSON items with task, assigned_to, deadline, status, "
            "and supporting_turn_ids."
        ),
        max_chunk_chars=max_chunk_chars,
    )
    turn_lookup = _turn_lookup(source_turns)
    action_items = []

    for raw_item in raw_items:
        if not isinstance(raw_item, dict):
            continue
        turn_ids = _valid_turn_ids(
            raw_item.get("supporting_turn_ids") or raw_item.get("turn_ids"),
            turn_lookup,
        )
        if not turn_ids:
            continue
        task = _sanitize_model_text(
            str(raw_item.get("task", "")).strip(),
            turn_ids[0],
        )
        if not task:
            continue

        cited_turns = [turn_lookup[turn_id] for turn_id in turn_ids]
        owner = str(raw_item.get("assigned_to") or "Not specified").strip()
        deadline = str(raw_item.get("deadline") or "Not specified").strip()
        status = str(raw_item.get("status") or "Not specified").strip()
        if not _explicitly_supported_value(owner, cited_turns):
            owner = "Not specified"
        if not _explicitly_supported_value(deadline, cited_turns):
            deadline = "Not specified"
        if not _explicitly_supported_value(status, cited_turns):
            status = "Not specified"
        owner = _sanitize_model_text(owner, turn_ids[0])
        deadline = _sanitize_model_text(deadline, turn_ids[0])
        status = _sanitize_model_text(status, turn_ids[0])

        record = {
            "task": task,
            "assigned_to": owner,
            "deadline": deadline,
            "status": status,
            "supporting_turn_ids": turn_ids,
            "speaker_ids": list(dict.fromkeys(
                str(turn.get("speaker_id", "")).strip() or "UNKNOWN"
                for turn in cited_turns
            )),
            "timestamp": format_timestamp(min(
                float(turn.get("start", 0)) for turn in cited_turns
            )),
        }
        _merge_extracted_record(action_items, record, "task")

    return action_items


def _format_citations(turn_ids):
    turns_by_id = {
        str(turn.get("turn_id")): turn
        for turn in diarized_conversation
        if turn.get("turn_id")
    }
    citations = []
    seen = set()
    for turn_id in turn_ids:
        turn = turns_by_id.get(str(turn_id))
        if turn is None:
            continue
        speaker_id = str(turn.get("speaker_id", "")).strip() or "UNKNOWN"
        citation = (
            f"[{format_timestamp(turn.get('start', 0))} | "
            f"{_source_speaker_name(speaker_id, str(turn_id), turn.get('speaker_name'))}]"
        )
        if citation not in seen:
            seen.add(citation)
            citations.append(citation)
    return " ".join(citations)


def _format_summary_answer(summary):
    overview = str(summary.get("meeting_overview") or "")
    overview_citations = _format_citations(
        summary.get("_overview_supporting_turn_ids", [])
    )
    lines = [_sanitize_model_text(f"{overview} {overview_citations}".strip())]
    headings = {
        "main_topics": "Main topics",
        "important_points": "Important points",
        "decisions": "Decisions",
        "problems_and_concerns": "Problems and concerns",
        "action_items": "Action items",
        "deadlines": "Deadlines",
        "unresolved_questions": "Unresolved questions",
    }

    for field, heading in headings.items():
        items = summary.get(field) or []
        if not items:
            continue
        lines.extend(["", f"**{heading}**"])
        for item in items:
            text = item.get("text") or item.get("task") or item.get("decision") or ""
            citation = _format_citations(item.get("supporting_turn_ids", []))
            if text:
                lines.append(f"- {text} {citation}".rstrip())

    return _sanitize_model_text("\n".join(lines))


def _format_extraction_answer(items, kind):
    if not items:
        if kind == "decision":
            return "No transcript-supported decisions were identified."
        return "No transcript-supported action items were identified."

    lines = []
    for item in items:
        citations = _format_citations(item.get("supporting_turn_ids", []))
        if kind == "decision":
            lines.append(
                f"- {item['decision']}: {item['description']} "
                f"{citations}"
            )
        else:
            lines.append(
                f"- {item['task']} — assigned to: {item['assigned_to']}; "
                f"deadline: {item['deadline']}; status: {item['status']} "
                f"{citations}"
            )
    return _sanitize_model_text("\n".join(lines))


# ============================================================
# 12. API: HOME
# ============================================================

@app.get("/")
def home():

    return {
        "status": "running",
        "application": "Zoho Meeting RAG Chatbot",
        "version": "2.0.0",
    }


@app.post("/api/local-recordings", status_code=202)
def create_local_recording_job(
    background_tasks: BackgroundTasks,
    video: UploadFile | None = File(default=None),
    fallback_recording_id: str | None = Form(default=None),
):
    fallback_recording_id = (fallback_recording_id or "").strip() or None
    video_path = None
    cleanup_video_path = False
    source = "configured_path"

    try:
        if video is not None:
            video_path = save_uploaded_video(
                video.file,
                video.filename or "",
            )
            cleanup_video_path = True
            source = "upload"
        else:
            video_path = configured_local_video_path()

        validate_video_file(video_path)
    except InvalidLocalVideo as exc:
        if cleanup_video_path and video_path is not None:
            video_path.unlink(missing_ok=True)

        if not fallback_recording_id:
            raise HTTPException(
                status_code=400,
                detail=f"Local video is invalid: {exc}",
            ) from exc
        if fallback_recording_id.startswith("local_"):
            raise HTTPException(
                status_code=400,
                detail="Zoho fallback requires a selected Zoho recording.",
            ) from exc

        job_id = create_processing_job(
            source="zoho",
            fallback_used=True,
            fallback_reason=str(exc),
        )
        background_tasks.add_task(
            run_processing_job,
            job_id,
            None,
            False,
            fallback_recording_id,
            str(exc),
        )
        return {
            "job_id": job_id,
            "status": "queued",
            "source": "zoho",
            "fallback_used": True,
            "fallback_reason": str(exc),
        }
    except Exception:
        if cleanup_video_path and video_path is not None:
            video_path.unlink(missing_ok=True)
        raise

    job_id = create_processing_job(source=source)
    background_tasks.add_task(
        run_processing_job,
        job_id,
        video_path,
        cleanup_video_path,
        fallback_recording_id,
        None,
    )
    return {
        "job_id": job_id,
        "status": "queued",
        "source": source,
        "fallback_used": False,
    }


@app.get("/api/local-recordings/jobs/{job_id}")
def local_recording_job_status(job_id: str):
    job = get_processing_job(job_id)
    if job is None:
        raise HTTPException(
            status_code=404,
            detail="Local recording processing job was not found.",
        )
    return {"job": job}


# ============================================================
# 13. API: LIST MEETINGS
# ============================================================

@app.get("/api/meetings")
def list_meetings():

    return {
        "meetings": discover_recordings()
    }


@app.get("/api/meetings/{meeting_id}/video")
def stream_meeting_video(meeting_id: str):
    meeting = next(
        (item for item in discover_recordings() if item.get("id") == meeting_id),
        None,
    )
    if meeting is None:
        raise HTTPException(status_code=404, detail="Meeting not found.")

    video_path = Path(meeting["path"]) / "original.mp4"
    if not video_path.is_file():
        raise HTTPException(
            status_code=404,
            detail="The original video is not available for this meeting.",
        )

    return FileResponse(video_path, media_type="video/mp4")


def _manual_identity_store() -> ManualIdentityStore:
    return ManualIdentityStore(RECORDINGS_DIR)


def _raise_identity_http_error(exc: IdentityStoreError) -> None:
    if isinstance(exc, (MeetingNotFoundError, MappingNotFoundError)):
        status_code = 404
    elif isinstance(exc, IdentityValidationError):
        status_code = 422
    elif isinstance(
        exc,
        (
            InvalidTranscriptError,
            MappingVersionConflictError,
            SidecarCorruptError,
            StaleSidecarError,
        ),
    ):
        status_code = 409
    elif isinstance(exc, IdentityStorageError):
        status_code = 500
    else:
        status_code = 500
    raise HTTPException(status_code=status_code, detail=str(exc)) from exc


def _identity_mapping_payload(
    payload: ManualIdentityMappingRequest,
) -> dict:
    return payload.model_dump(exclude={"expected_mapping_version"})


@app.get("/api/meetings/{meeting_id}/speaker-identities")
def get_meeting_speaker_identities(meeting_id: str):
    try:
        return _manual_identity_store().get_sidecar(meeting_id)
    except IdentityStoreError as exc:
        _raise_identity_http_error(exc)


@app.get("/api/meetings/{meeting_id}/speaker-identities/status")
def get_meeting_speaker_identity_status(meeting_id: str):
    try:
        return _manual_identity_store().get_status(meeting_id)
    except IdentityStoreError as exc:
        _raise_identity_http_error(exc)


@app.get("/api/meetings/{meeting_id}/transcript-turns")
def get_meeting_transcript_turns(meeting_id: str):
    try:
        return _manual_identity_store().get_transcript_turns(meeting_id)
    except IdentityStoreError as exc:
        _raise_identity_http_error(exc)


@app.put("/api/meetings/{meeting_id}/speaker-identities/speakers/{speaker_id}")
def put_meeting_speaker_identity(
    meeting_id: str,
    speaker_id: str,
    payload: ManualIdentityMappingRequest,
):
    try:
        return _manual_identity_store().set_speaker_mapping(
            meeting_id,
            speaker_id,
            _identity_mapping_payload(payload),
            expected_mapping_version=payload.expected_mapping_version,
        )
    except IdentityStoreError as exc:
        _raise_identity_http_error(exc)


@app.put("/api/meetings/{meeting_id}/speaker-identities/turns/{turn_id}")
def put_meeting_turn_identity_override(
    meeting_id: str,
    turn_id: str,
    payload: ManualTurnOverrideRequest,
):
    try:
        return _manual_identity_store().set_turn_override(
            meeting_id,
            turn_id,
            _identity_mapping_payload(payload),
            expected_mapping_version=payload.expected_mapping_version,
        )
    except IdentityStoreError as exc:
        _raise_identity_http_error(exc)


@app.delete("/api/meetings/{meeting_id}/speaker-identities/speakers/{speaker_id}")
def delete_meeting_speaker_identity(
    meeting_id: str,
    speaker_id: str,
    payload: ManualIdentityResetRequest,
):
    try:
        return _manual_identity_store().remove_speaker_mapping(
            meeting_id,
            speaker_id,
            expected_mapping_version=payload.expected_mapping_version,
            confirm=payload.confirm,
            reason=payload.reason,
        )
    except IdentityStoreError as exc:
        _raise_identity_http_error(exc)


@app.delete("/api/meetings/{meeting_id}/speaker-identities/turns/{turn_id}")
def delete_meeting_turn_identity_override(
    meeting_id: str,
    turn_id: str,
    payload: ManualIdentityResetRequest,
):
    try:
        return _manual_identity_store().remove_turn_override(
            meeting_id,
            turn_id,
            expected_mapping_version=payload.expected_mapping_version,
            confirm=payload.confirm,
            reason=payload.reason,
        )
    except IdentityStoreError as exc:
        _raise_identity_http_error(exc)


@app.post("/api/meetings/{meeting_id}/speaker-identities/revalidate")
def revalidate_meeting_speaker_identities(
    meeting_id: str,
    payload: ManualIdentityRevalidateRequest,
):
    try:
        return _manual_identity_store().revalidate_sidecar(
            meeting_id,
            expected_mapping_version=payload.expected_mapping_version,
            confirm_mappings_reviewed=payload.confirm_mappings_reviewed,
            reason=payload.reason,
        )
    except IdentityStoreError as exc:
        _raise_identity_http_error(exc)


# ============================================================
# 14. API: SELECT RECORDING
# ============================================================

@app.post("/api/select-recording")
def select_recording(payload: dict):

    recording_id = str(
        payload.get("recording_id", "")
    ).strip()

    if not recording_id:

        raise HTTPException(
            status_code=400,
            detail="recording_id is required.",
        )

    try:

        info = load_recording(recording_id)

        return {
            "meeting": info
        }

    except ValueError as exc:

        raise HTTPException(
            status_code=409,
            detail=str(exc),
        )

    except FileNotFoundError as exc:

        raise HTTPException(
            status_code=404,
            detail=str(exc),
        )

    except Exception as exc:

        raise HTTPException(
            status_code=500,
            detail=str(exc),
        )


# ============================================================
# 15. API: HEALTH
# ============================================================

@app.get("/api/health")
def health():

    records = discover_recordings()

    ready_count = sum(
        1 for item in records
        if item.get("chat_available")
    )

    return {
        "status": "healthy",
        "ready_records": ready_count,
        "records": len(records),
        "selected_recording_id": selected_recording_id,
        "selected_recording_name": selected_recording_name,
        "passages": len(passages),
        "embedding_shape": (
            list(embeddings.shape)
            if embeddings is not None
            else None
        ),
        "llm": OLLAMA_MODEL,
        "chat_ready": (
            embeddings is not None
            and embedding_model is not None
        ),
    }


# ============================================================
# 16. API: CHAT
# ============================================================

@app.post("/api/chat")
def chat(request: ChatRequest):

    question = request.question.strip()

    if not question:

        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty.",
        )

    try:
        if request.scope == "global":
            classification = classify_query(question)
            recordings = discover_recordings()
            indexes = _global_search_indexes(recordings)
            coverage = _global_chat_coverage(recordings, indexes)
            retrieval_query = _contextualize_retrieval_query(
                question,
                request.history,
            )
            if _is_global_full_corpus_request(question, classification):
                conversation, summary_conversation = _build_global_corpus_turns(
                    indexes,
                    request.meeting_title_overrides,
                )
                cache_material = [
                    question.strip().casefold(),
                    retrieval_query.casefold(),
                    [
                        (
                            turn["meeting_id"],
                            turn["meeting_title"],
                            turn["start"],
                            turn["end"],
                            turn["speaker_name"],
                            turn["text"],
                        )
                        for turn in conversation
                    ],
                ]
                cache_key = hashlib.sha256(
                    json.dumps(
                        cache_material,
                        ensure_ascii=False,
                        separators=(",", ":"),
                    ).encode("utf-8")
                ).hexdigest()
                meeting_summaries = _global_summary_cache.get(cache_key)
                if meeting_summaries is None:
                    meeting_summaries = _summarize_global_meetings(
                        summary_conversation,
                        retrieval_query,
                    )
                    if not any(
                        entry.get("error")
                        for entry in meeting_summaries
                    ):
                        if len(_global_summary_cache) >= GLOBAL_SUMMARY_CACHE_SIZE:
                            _global_summary_cache.pop(
                                next(iter(_global_summary_cache))
                            )
                        _global_summary_cache[cache_key] = meeting_summaries

                answer = _append_global_coverage_note(
                    _format_global_meeting_summaries(meeting_summaries),
                    coverage,
                )
                evidence_ids = _global_summary_source_ids(
                    meeting_summaries,
                )
                all_sources = _global_sources_for_turn_ids(
                    evidence_ids,
                    conversation,
                )
                sources_by_meeting = {}
                for source in all_sources:
                    sources_by_meeting[source["meeting_id"]] = (
                        sources_by_meeting.get(source["meeting_id"], 0) + 1
                    )
                matched_meetings = [
                    {
                        "id": entry["meeting_id"],
                        "title": entry["meeting_title"],
                        "score": 0.0,
                        "passage_count": sources_by_meeting.get(
                            entry["meeting_id"],
                            0,
                        ),
                    }
                    for entry in meeting_summaries
                ]
                return {
                    "answer": answer,
                    "scope": "global",
                    "analysis_scope": "all_processed_meetings",
                    "classification": classification,
                    "coverage": coverage,
                    "summary_failures": [
                        {
                            "meeting_id": entry["meeting_id"],
                            "meeting_title": entry["meeting_title"],
                            "reason": (
                                "The local model could not complete this "
                                "meeting summary."
                            ),
                        }
                        for entry in meeting_summaries
                        if entry.get("error")
                    ],
                    "evidence": all_sources,
                    "sources": all_sources,
                    "matched_meetings": matched_meetings,
                    "retrieved_passages": [],
                }

            results = retrieve_global_passages(
                retrieval_query,
                indexes=indexes,
            )
            context, context_turns, sources = build_global_context(
                results,
                meeting_title_overrides=request.meeting_title_overrides,
            )
            answer = generate_answer(
                question,
                request.history,
                context,
                conversation=context_turns,
                global_scope=True,
            )
            answer = _append_global_coverage_note(answer, coverage)
            meeting_matches = {}
            for item in results:
                match = meeting_matches.setdefault(item["meeting_id"], {
                    "id": item["meeting_id"],
                    "title": _meeting_display_title(
                        item["meeting_id"],
                        item["meeting_title"],
                        request.meeting_title_overrides,
                    ),
                    "score": item["score"],
                    "passage_count": 0,
                })
                match["score"] = max(match["score"], item["score"])
                match["passage_count"] += 1
            matched_meetings = sorted(
                meeting_matches.values(),
                key=lambda item: item["score"],
                reverse=True,
            )
            return {
                "answer": answer,
                "scope": "global",
                "classification": classification,
                "coverage": coverage,
                "evidence": sources[:20],
                "sources": sources[:20],
                "matched_meetings": matched_meetings,
                "retrieved_passages": [
                    {
                        "passage_id": item["passage"].get("passage_id"),
                        "meeting_id": item["meeting_id"],
                        "meeting_title": _meeting_display_title(
                            item["meeting_id"],
                            item["meeting_title"],
                            request.meeting_title_overrides,
                        ),
                        "score": round(item["score"], 4),
                        "start": format_timestamp(item["passage"].get("start", 0)),
                        "end": format_timestamp(item["passage"].get("end", 0)),
                        "speaker_names": item["passage"].get("speaker_names", []),
                        "text": item["passage"].get("text", ""),
                    }
                    for item in results
                ],
            }

        # Load the exact requested meeting.
        if request.recording_id:

            if request.recording_id != selected_recording_id:

                load_recording(request.recording_id)

        elif embeddings is None:

            load_recording()

        classification = classify_query(question)

        if _is_full_meeting_summary_request(question, classification):
            summary = summarize_full_meeting()
            answer = _format_summary_answer(summary)
            summary.pop("_overview_supporting_turn_ids", None)
            evidence = summary.get("supporting_evidence", [])
            return {
                "answer": answer,
                "classification": classification,
                "meeting_summary": summary,
                "decisions": summary.get("decisions", []),
                "action_items": summary.get("action_items", []),
                "evidence": evidence,
                "sources": evidence,
                "selected_recording_id": selected_recording_id,
                "selected_recording_name": selected_recording_name,
                "retrieved_passages": [],
            }

        if classification.get("query_type") == "decisions_conclusions":
            decisions = extract_meeting_decisions()
            evidence = _sources_for_turn_ids(
                turn_id
                for item in decisions
                for turn_id in item["supporting_turn_ids"]
            )
            return {
                "answer": _format_extraction_answer(decisions, "decision"),
                "classification": classification,
                "decisions": decisions,
                "evidence": evidence,
                "sources": evidence,
                "selected_recording_id": selected_recording_id,
                "selected_recording_name": selected_recording_name,
                "retrieved_passages": [],
            }

        if classification.get("query_type") == "action_items_responsibilities":
            action_items = extract_meeting_action_items()
            evidence = _sources_for_turn_ids(
                turn_id
                for item in action_items
                for turn_id in item["supporting_turn_ids"]
            )
            return {
                "answer": _format_extraction_answer(action_items, "action_item"),
                "classification": classification,
                "action_items": action_items,
                "evidence": evidence,
                "sources": evidence,
                "selected_recording_id": selected_recording_id,
                "selected_recording_name": selected_recording_name,
                "retrieved_passages": [],
            }

        # Retrieve evidence using the question type in the retrieval strategy.
        retrieval_query = _contextualize_retrieval_query(
            question,
            request.history,
        )
        results = retrieve_passages(
            retrieval_query,
            classification=classification,
        )

        # Prepare transcript context and source passages.
        context, sources = build_context(results)

        # Generate the natural-language answer.
        answer = generate_answer(
            question,
            request.history,
            context
        )

        # Return result sections with the frontend-compatible and legacy keys.
        evidence = sources[:20]
        return {
            "answer": answer,
            "classification": classification,
            "evidence": evidence,
            "sources": evidence,
            "selected_recording_id": selected_recording_id,
            "selected_recording_name": selected_recording_name,
            "retrieved_passages": [
                {
                    "passage_id": item["passage"].get("passage_id"),
                    "meeting_id": selected_recording_id,
                    "score": round(item["score"], 4),
                    "start": format_timestamp(
                        item["passage"].get("start", 0)
                    ),
                    "end": format_timestamp(
                        item["passage"].get("end", 0)
                    ),
                    "speaker_ids": list(item["passage"].get("speaker_ids") or []),
                    "resolved_speaker_turns": [
                        {
                            "turn_id": str(turn.get("turn_id", "")).strip(),
                            "speaker_id": str(turn.get("speaker_id", "")).strip()
                            or "UNKNOWN",
                            **(
                                _speaker_identity(
                                    str(turn.get("speaker_id", "")).strip() or "UNKNOWN",
                                    str(turn.get("turn_id", "")).strip(),
                                )
                            ),
                            "text": str(turn.get("text", "")).strip(),
                            "start": float(turn.get("start", 0)),
                            "end": float(turn.get("end", turn.get("start", 0))),
                        }
                        for turn in (item["passage"].get("turns") or [])
                        if isinstance(turn, dict)
                    ],
                }
                for item in results
            ],
        }

    except Exception as exc:

        print("[CHAT ERROR]", str(exc))

        raise HTTPException(
            status_code=500,
            detail=str(exc),
        )


def _is_full_meeting_summary_request(question, classification):
    normalized = re.sub(r"\s+", " ", question.lower()).strip()
    asks_for_summary = bool(re.search(
        r"\b(summary|summar(?:y|ize|ise)|overview)\b",
        normalized,
    ))
    meeting_wide = bool(re.search(
        r"\b(whole|entire|full|complete|overall)\s+meeting\b"
        r"|\bmeeting\s+(summary|overview)\b"
        r"|\bsummar(?:y|ize|ise)\s+(the|this)\s+meeting\b"
        r"|\bthis\s+meeting\b.*\b(summary|overview|summar)",
        normalized,
    ))
    topic_scoped = bool(re.search(
        r"\b(about|regarding|on)\s+(the\s+)?"
        r"(project|topic|decision|action item|deadline|issue|problem)\b",
        normalized,
    ))
    asks_general_discussion = bool(re.search(
        r"\bwhat\s+(was|were)\s+discussed\s+in\s+(this|the)\s+meeting\b",
        normalized,
    ))
    return (
        (asks_for_summary and meeting_wide)
        or asks_general_discussion
        or (
            classification.get("query_type") == "full_meeting"
            and asks_for_summary
        )
        or (
            classification.get("query_type") == "meeting_summary"
            and asks_for_summary
            and not topic_scoped
        )
    )


def _is_global_full_corpus_request(question, classification):
    normalized = re.sub(r"\s+", " ", question.casefold()).strip()
    broad_question = re.search(
        r"\bwhat(?:'s| is| are| was| were)?\s+going on\b.*\bmeetings?\b"
        r"|\bwhat (?:is|are) (?:happening|going on)\b.*\bmeetings?\b"
        r"|\bwhat (?:are|is) (?:the\s+|these\s+|all\s+)?meetings?\b"
        r"|\bcore of (?:this|the|that) meeting\b"
        r"|\bwhat (?:is|was|are) (?:this|the|that|these|all)\s+meetings?\s+about\b"
        r"|\bwhat (?:was|were) discussed\b.*\bmeetings?\b"
        r"|\b(?:important|key|main) discussion "
        r"(?:timestamps?|moments?|points?)\b"
        r"|\bshow me the important discussion timestamps\b",
        normalized,
    )
    return bool(
        broad_question
        or classification.get("requires_full_meeting")
        or classification.get("query_type") in {
            "meeting_summary",
            "full_meeting",
        }
    )


def _sources_for_turn_ids(turn_ids):
    wanted_ids = set(turn_ids)
    sources = []
    seen = set()
    for turn in sorted(
        diarized_conversation,
        key=lambda item: float(item.get("start", 0)),
    ):
        turn_id = str(turn.get("turn_id", "")).strip()
        if turn_id not in wanted_ids or turn_id in seen:
            continue
        seen.add(turn_id)
        start = float(turn.get("start", 0))
        speaker_id = str(turn.get("speaker_id", "")).strip() or "UNKNOWN"
        identity = _speaker_identity(speaker_id, turn_id)
        sources.append({
            "turn_id": turn_id,
            "speaker_id": speaker_id,
            "speaker_name": _source_speaker_name(
                speaker_id,
                turn_id,
                turn.get("speaker_name"),
                identity,
            ),
            **identity,
            "timestamp": format_timestamp(start),
            "start": start,
            "end": float(turn.get("end", start)),
            "text": str(turn.get("text", "")).strip(),
            "passage_id": None,
            "relevance_score": 0.0,
            "is_retrieved_evidence": True,
        })
    return sources


# ============================================================
# 17. STARTUP
# ============================================================

if __name__ == "__main__":

    import uvicorn

    uvicorn.run(
        "app:app",
        host="127.0.0.1",
        port=8000,
        reload=False,
    )
