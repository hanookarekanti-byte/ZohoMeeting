"""Publish Zoho's generated transcript into PostgreSQL before video diarization."""

import hashlib
import re
import tempfile
import time
from pathlib import Path

import psycopg

from .prototype import normalize_payload

MAX_PROVISIONAL_WORDS = 80
TRANSCRIPT_FETCH_MAX_ATTEMPTS = 3


def _build_provisional_passages(turns: list[dict]) -> list[dict]:
    passages = []
    turn_number = 0

    for source_turn in turns:
        words = source_turn["text"].split()
        for offset in range(0, len(words), MAX_PROVISIONAL_WORDS):
            text = " ".join(words[offset : offset + MAX_PROVISIONAL_WORDS]).strip()
            if not text:
                continue
            turn_number += 1
            turn_id = f"TURN_{turn_number:06d}"
            speaker = source_turn.get("speaker")
            speaker_id = str(speaker).strip() if speaker else "UNKNOWN"
            speaker_name = None
            if speaker and not re.fullmatch(
                r"(?:speaker|spk)[ _-]*\d+",
                str(speaker).strip(),
                flags=re.IGNORECASE,
            ):
                speaker_name = str(speaker).strip()
            turn = {
                "turn_id": turn_id,
                "speaker_id": speaker_id,
                "speaker_name": speaker_name,
                "start": source_turn.get("start_seconds"),
                "end": source_turn.get("end_seconds"),
                "text": text,
            }
            passages.append(
                {
                    "passage_id": f"PROVISIONAL_{len(passages) + 1:06d}",
                    "start": turn["start"],
                    "end": turn["end"],
                    "speaker_id": speaker_id,
                    "speaker_ids": [] if speaker_id == "UNKNOWN" else [speaker_id],
                    "turn_ids": [turn_id],
                    "word_count": len(text.split()),
                    "text": text,
                    "turns": [turn],
                    "transcript_stage": "provisional",
                }
            )

    if not passages:
        raise ValueError("The generated Zoho transcript contains no searchable text.")
    return passages


def _download_generated_transcript(
    download_transcript,
    recording: dict,
    recording_id: str,
    access_token: str,
    output_dir: Path,
) -> dict:
    for attempt in range(1, TRANSCRIPT_FETCH_MAX_ATTEMPTS + 1):
        response = download_transcript(
            recording,
            recording_id,
            access_token,
            output_dir,
        )
        if response.get("status") == "success":
            return response

        reason = str(response.get("reason") or "")
        transient_http_failure = bool(
            re.search(r"\bHTTP 5\d\d\b", reason, flags=re.IGNORECASE)
        )
        transient_network_failure = "network error" in reason.casefold()
        if (
            response.get("status") != "failed"
            or not (transient_http_failure or transient_network_failure)
            or attempt == TRANSCRIPT_FETCH_MAX_ATTEMPTS
        ):
            raise RuntimeError(
                "Zoho transcript fetch {}: {}".format(
                    response.get("status", "unknown"),
                    reason or "No further details provided.",
                )
            )

        delay = 2 ** (attempt - 1)
        print(
            "[TRANSCRIPT RETRY] {}: transient fetch error; retry {}/{} "
            "in {} second(s).".format(
                recording_id,
                attempt + 1,
                TRANSCRIPT_FETCH_MAX_ATTEMPTS,
                delay,
            ),
            flush=True,
        )
        time.sleep(delay)

    raise RuntimeError("Zoho transcript fetch ended without a response.")


def ingest_generated_zoho_transcripts(
    recordings: list[dict],
    access_token: str,
    *,
    database_url: str = "",
) -> dict:
    """Fetch only transcripts marked generated, embed them, and publish to PostgreSQL."""
    generated = [
        recording
        for recording in recordings
        if recording.get("isTranscriptGenerated") is True
    ]
    result = {
        "generated_count": len(generated),
        "skipped_count": 0,
        "published_count": 0,
        "failures": [],
    }
    if not generated:
        return result

    from postgresql_store import (
        ensure_schema,
        get_meeting_transcript_state,
        replace_transcript_segments,
    )
    from scripts.download_zoho_recording import (
        _download_transcript,
        _safe_recording_id,
    )

    ensure_schema(database_url)
    pending = []
    for recording in generated:
        candidate_id = str(
            recording.get("erecordingId") or recording.get("id") or "<unknown>"
        )
        try:
            recording_id = _safe_recording_id(recording)
            state = get_meeting_transcript_state(recording_id, database_url)
            if state and (
                state.get("transcript_stage") in {"provisional", "final"}
                or (
                    state.get("transcript_stage") is None
                    and state.get("status") == "processed"
                )
            ):
                result["skipped_count"] += 1
                continue

            with tempfile.TemporaryDirectory(
                prefix="zoho-provisional-transcript-"
            ) as directory:
                response = _download_generated_transcript(
                    _download_transcript,
                    recording,
                    recording_id,
                    access_token,
                    Path(directory),
                )
                payload = Path(response["path"]).read_bytes()

            turns = normalize_payload(payload)
            pending.append(
                {
                    "recording_id": recording_id,
                    "title": str(
                        recording.get("topic")
                        or recording.get("title")
                        or f"Meeting {recording_id[-6:]}"
                    ),
                    "source_hash": hashlib.sha256(payload).hexdigest(),
                    "passages": _build_provisional_passages(turns),
                }
            )
        except (OSError, RuntimeError, UnicodeError, ValueError) as error:
            result["failures"].append((candidate_id, str(error)))
            print(f"[TRANSCRIPT DEFERRED] {candidate_id}: {error}", flush=True)

    if not pending:
        print(
            "[TRANSCRIPT] Generated={}, skipped={}, published=0, failed={}."
            .format(
                result["generated_count"],
                result["skipped_count"],
                len(result["failures"]),
            ),
            flush=True,
        )
        return result

    from auto_main import MODEL_NAME, vectorize_texts
    import numpy as np

    all_passages = [
        passage
        for item in pending
        for passage in item["passages"]
    ]
    all_texts = [passage["text"] for passage in all_passages]
    vectors = vectorize_texts(all_texts)
    if (
        vectors.ndim != 2
        or vectors.shape[0] != len(all_passages)
        or not np.isfinite(vectors).all()
    ):
        raise ValueError("Provisional transcript embeddings are invalid.")

    cursor = 0
    for item in pending:
        passage_count = len(item["passages"])
        meeting_vectors = vectors[cursor : cursor + passage_count]
        cursor += passage_count
        try:
            inserted = replace_transcript_segments(
                item["recording_id"],
                item["passages"],
                embeddings=meeting_vectors,
                model_name=MODEL_NAME,
                transcript_stage="provisional",
                source_hash=item["source_hash"],
                meeting_title=item["title"],
                database_url=database_url,
            )
        except (psycopg.Error, ValueError) as error:
            result["failures"].append(
                (item["recording_id"], str(error))
            )
            print(
                "[TRANSCRIPT PUBLISH FAILED] {}: {}: {}".format(
                    item["recording_id"],
                    type(error).__name__,
                    error,
                ),
                flush=True,
            )
            continue
        result["published_count"] += 1
        print(
            "[TRANSCRIPT READY] {}: {} searchable passage(s).".format(
                item["recording_id"],
                inserted,
            ),
            flush=True,
        )

    print(
        "[TRANSCRIPT] Generated={}, skipped={}, published={}, failed={}."
        .format(
            result["generated_count"],
            result["skipped_count"],
            result["published_count"],
            len(result["failures"]),
        ),
        flush=True,
    )
    return result
