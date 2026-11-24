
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
CONTEXT_NEIGHBOR_TURNS = 1
CONTEXT_MAX_TURNS = 20
CONTEXT_MAX_CHARS = 12000
SUMMARY_AGGREGATION_MAX_CHARS = 9000
ENABLE_CROSS_ENCODER_RERANKING = False
CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# Active recording data
passages = []
embeddings = None
embedding_model = None
diarized_conversation = []
diarized_speaker_ids = []
speaker_identity_map = {}
bm25_index = None
bm25_recording_id = None
_cross_encoder = None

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
    return speaker_id


def _sanitize_internal_speaker_ids(text, turn_id=None):
    def replace(match):
        speaker_id = match.group(0)
        if speaker_id not in diarized_speaker_ids:
            return speaker_id
        return _speaker_display_name(speaker_id, turn_id)

    return re.sub(r"\bSPEAKER_[A-Za-z0-9_-]+\b", replace, str(text))


def _speaker_context_label(speaker_id, turn_id=None):
    identity = _speaker_identity(speaker_id, turn_id)
    if identity["identity_status"] == "VERIFIED":
        return (
            f"VERIFIED participant: {identity['participant_name']} "
            f"(speaker ID: {speaker_id})"
        )
    return str(speaker_id or "").strip() or "UNKNOWN"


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

    return results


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
    diarized_path = Path(selected["diarized_path"])
    metadata_path = Path(selected["metadata_path"])

    embeddings_path = metadata_path.parent / "embeddings.npy"

    with transcript_path.open("r", encoding="utf-8") as handle:
        transcript_data = json.load(handle)

    with diarized_path.open("r", encoding="utf-8") as handle:
        diarized_data = json.load(handle)

    with metadata_path.open("r", encoding="utf-8") as handle:
        metadata = json.load(handle)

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



def validate_and_format_citations(answer, context):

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

    conversation_by_id = {
        str(turn.get("turn_id")): turn
        for turn in diarized_conversation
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

        speaker_id = (
            str(turn.get("speaker_id") or "").strip() or "UNKNOWN"
        )

        identity = _speaker_identity(speaker_id, turn_id)
        if identity["identity_status"] == "VERIFIED":
            return f"[{timestamp} | {identity['participant_name']}]"
        return f"[{timestamp} | {speaker_id}]"

    formatted = citation_pattern.sub(replace_citation, answer)

    return _sanitize_internal_speaker_ids(formatted)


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


def generate_answer(question, history, context):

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
7. Use a participant name only when marked VERIFIED. For an unresolved
   speaker, use its canonical speaker ID; do not replace it with a generic label.
8. Focus on substantive discussion, decisions, progress, blockers, actions,
   deadlines, and open questions. Omit greetings, filler, repeated
   acknowledgements, and irrelevant side remarks unless asked about them.
9. Preserve important context, qualifications, and disagreements.
10. Never invent participant names or timestamps.
11. Never add conclusions that are not directly supported.
12. If a statement is uncertain, explicitly say so.
13. Do not output citation IDs by themselves.
14. For each evidence turn, use only the identity explicitly marked VERIFIED.
15. Never transfer a person's name or speaker mapping across meetings.
16. If identity evidence is UNKNOWN or UNVERIFIED, use the original speaker ID.
17. Attribute statements only to the speaker associated with the cited turn.

REQUIRED STRUCTURE:

- Write 2 to 4 explanatory sentences.
- Put the supporting citation at the end of each sentence.
- Do not write a separate references section.
- Do not include unsupported assumptions.

IMPORTANT:
A response without valid [[TURN_XXXX]] citations is incorrect.
A response containing only citations without an explanation is also incorrect.
"""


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
2. Explain what was discussed. Do not respond with citations alone.
3. Use a participant name only when the evidence marks it VERIFIED. Otherwise
   identify the speaker with the canonical speaker ID from the evidence.
4. Cite every factual statement using the exact evidence ID, for example [[TURN_0158]].
5. Use only evidence present in the transcript.
6. Do not invent details, decisions, or speaker identities.
7. If the evidence is insufficient, clearly say what cannot be established.
8. Focus on meaningful content and omit filler or irrelevant conversation.

REQUIRED ANSWER FORMAT:
- Provide a short introductory explanation.
- Explain the relevant statements and identify who said them.
- Use 2 to 4 complete sentences where the evidence supports it.

IMPORTANT:
Your response must contain explanatory text, not just citation IDs.
"""


    messages.append({
        "role": "user",
        "content": user_prompt,
    })

    try:
        answer = call_ollama(messages, num_predict=600, temperature=0.1)
        print("[DEBUG] Raw Ollama answer:", repr(answer))
        return validate_and_format_citations(
            answer,
            context
        )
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
    speaker_label = _speaker_context_label(speaker_id)
    return f"[{turn_id}] [{timestamp}] [{speaker_label}] {text}"


def chunk_transcript_turns(turns, max_chars=9000):
    if max_chars < 1:
        raise ValueError("max_chars must be greater than zero.")

    ordered_turns = [
        turn for turn in turns
        if isinstance(turn, dict)
        and turn.get("turn_id")
        and str(turn.get("text", "")).strip()
    ]
    ordered_turns.sort(key=lambda turn: float(turn.get("start", 0.0)))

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
    response = call_ollama(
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
        repaired = call_ollama(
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
    text = _sanitize_internal_speaker_ids(text, turn_ids[0] if turn_ids else None)
    if not text or not turn_ids:
        return None

    turns = [turn_lookup[turn_id] for turn_id in turn_ids]
    timestamp = format_timestamp(min(float(turn.get("start", 0)) for turn in turns))
    speaker_ids = list(dict.fromkeys(
        str(turn.get("speaker_id", "")).strip() or "UNKNOWN"
        for turn in turns
    ))
    speaker_names = list(dict.fromkeys(
        _speaker_display_name(speaker_id, turn_ids[index] if index < len(turn_ids) else turn_ids[0])
        for index, speaker_id in enumerate(speaker_ids)
    ))
    normalized = {
        "text": text,
        "supporting_turn_ids": turn_ids,
        "speaker_ids": speaker_ids,
        "speaker_names": speaker_names,
        "timestamp": timestamp,
    }
    if value.get("decision"):
        normalized["decision"] = _sanitize_internal_speaker_ids(
            str(value["decision"]).strip()
        )
        normalized["description"] = _sanitize_internal_speaker_ids(str(
            value.get("description") or value["decision"]
        ).strip())
    if value.get("task"):
        normalized["task"] = _sanitize_internal_speaker_ids(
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
        normalized["assigned_to"] = _sanitize_internal_speaker_ids(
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
    return normalized


def _normalize_meeting_summary(raw_summary, turns):
    turn_lookup = _turn_lookup(turns)
    evidence_ids = _valid_turn_ids(
        raw_summary.get("supporting_turn_ids"),
        turn_lookup,
    )
    evidence_ids.extend(
        turn_id for turn_id in re.findall(
            r"\[\[(TURN_[A-Za-z0-9_-]+)\]\]",
            str(raw_summary.get("meeting_overview", "")),
        )
        if turn_id in turn_lookup and turn_id not in evidence_ids
    )

    normalized = {
        "meeting_overview": _sanitize_internal_speaker_ids(
            raw_summary.get("meeting_overview") or ""
        ).strip(),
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
            "speaker_name": _speaker_display_name(
                str(turn_lookup[turn_id].get("speaker_id", "")).strip() or "UNKNOWN",
                turn_id,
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


def _aggregate_summary_batch(summaries):
    serialized_summaries = json.dumps(summaries, ensure_ascii=False)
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
            ),
        },
        {
            "role": "user",
            "content": (
                "Chronological intermediate summaries:\n"
                f"{serialized_summaries}\n\n"
                "Keep the categories separate and include only "
                "transcript-supported information."
            ),
        },
    ]
    return parse_structured_response(call_ollama(
        aggregate_messages,
        num_predict=1200,
        temperature=0.1,
    ))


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


def summarize_full_meeting(turns=None, max_chunk_chars=9000):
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
                    "Use participant names only when the evidence marks them "
                    "VERIFIED; otherwise retain canonical speaker IDs. "
                    "Return only JSON with summary and key_points, where each "
                    "key point has text and supporting_turn_ids."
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
        chunk_summaries.append(parse_structured_response(call_ollama(
            messages,
            num_predict=700,
            temperature=0.1,
        )))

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
            _aggregate_summary_batch(batch)
            for batch in batches
        ]
    else:
        raise RuntimeError(
            "Could not reduce meeting summaries below the model context budget."
        )

    final_result = _aggregate_summary_batch(aggregate_inputs)
    return _normalize_meeting_summary(final_result, source_turns)


def _extract_items_by_chunks(turns, item_name, instruction, max_chunk_chars):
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
        parsed = parse_structured_response(call_ollama(
            messages,
            num_predict=700,
            temperature=0.1,
        ))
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
        decision = str(raw_item.get("decision", "")).strip()
        if not decision or not turn_ids:
            continue

        cited_turns = [turn_lookup[turn_id] for turn_id in turn_ids]
        record = {
            "decision": decision,
            "description": str(raw_item.get("description") or decision).strip(),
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
        task = str(raw_item.get("task", "")).strip()
        if not task or not turn_ids:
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
            f"{_speaker_display_name(speaker_id, str(turn_id))}]"
        )
        if citation not in seen:
            seen.add(citation)
            citations.append(citation)
    return " ".join(citations)


def _format_inline_turn_citations(text):
    citation_pattern = re.compile(r"\[\[(TURN_[A-Za-z0-9_-]+)\]\]")
    formatted = citation_pattern.sub(
        lambda match: _format_citations([match.group(1)]),
        str(text),
    )
    return _sanitize_internal_speaker_ids(formatted)


def _format_summary_answer(summary):
    lines = [_format_inline_turn_citations(summary["meeting_overview"])]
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

    return "\n".join(lines)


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
    return "\n".join(lines)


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

        # Load the exact requested meeting.
        if request.recording_id:

            if request.recording_id != selected_recording_id:

                load_recording(request.recording_id)

        elif embeddings is None:

            load_recording()

        classification = classify_query(question)

        if _is_full_meeting_summary_request(question, classification):
            summary = summarize_full_meeting()
            evidence = summary.get("supporting_evidence", [])
            return {
                "answer": _format_summary_answer(summary),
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
        results = retrieve_passages(
            question,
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
