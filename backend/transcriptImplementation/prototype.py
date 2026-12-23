"""Isolated prototype for publishing a provisional transcript, then its final revision."""

import argparse
import hashlib
import json
import math
import sqlite3
import sys
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from xml.etree import ElementTree


ROOT = Path(__file__).resolve().parent
DEFAULT_DATABASE = ROOT / "runtime" / "transcripts.sqlite3"
TEXT_KEYS = ("text", "content", "transcript", "word", "phrase", "value")
SEGMENT_KEYS = (
    "segments",
    "utterances",
    "transcript",
    "transcription",
    "conversation",
    "results",
    "data",
    "items",
)


def _case_value(mapping: dict, names: tuple[str, ...]) -> Any:
    lowered = {str(key).lower(): value for key, value in mapping.items()}
    for name in names:
        if name.lower() in lowered:
            return lowered[name.lower()]
    return None


def _parse_time(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        if isinstance(value, str) and ":" in value:
            parts = value.split(":")
            if len(parts) != 3:
                raise ValueError
            hours, minutes, seconds = parts
            parsed = int(hours) * 3600 + int(minutes) * 60 + float(seconds)
        else:
            parsed = float(value)
    except (TypeError, ValueError):
        raise ValueError("Transcript timestamps must be seconds or HH:MM:SS.") from None
    if not math.isfinite(parsed) or parsed < 0:
        raise ValueError("Transcript timestamps must be finite and non-negative.")
    return parsed


def _find_segments(value: Any) -> list | None:
    if isinstance(value, list):
        return value
    if not isinstance(value, dict):
        return None
    for key in SEGMENT_KEYS:
        child = _case_value(value, (key,))
        if isinstance(child, list):
            return child
        if isinstance(child, dict):
            found = _find_segments(child)
            if found is not None:
                return found
    for child in value.values():
        if isinstance(child, dict):
            found = _find_segments(child)
            if found is not None:
                return found
    return None


def normalize_payload(payload: bytes | str | dict | list) -> list[dict]:
    """Convert common JSON transcript shapes or plain text into canonical turns."""
    if isinstance(payload, bytes):
        payload = payload.decode("utf-8-sig")
    if isinstance(payload, str):
        try:
            decoded = json.loads(payload)
        except json.JSONDecodeError:
            if payload.lstrip().startswith("<"):
                try:
                    ElementTree.fromstring(payload)
                except ElementTree.ParseError:
                    pass
                else:
                    raise ValueError("XML transcript payloads are not supported.")
            lines = [line.strip() for line in payload.splitlines() if line.strip()]
            if not lines:
                raise ValueError("Transcript payload contains no readable text.")
            return [
                {"start_seconds": None, "end_seconds": None, "speaker": None, "text": line}
                for line in lines
            ]
        payload = decoded

    segments = _find_segments(payload)
    if segments is None and isinstance(payload, dict) and _case_value(payload, TEXT_KEYS):
        segments = [payload]
    if segments is None:
        raise ValueError("Transcript JSON must contain a recognized segment list or text field.")

    turns = []
    for segment in segments:
        if isinstance(segment, str):
            text = segment.strip()
            start = end = speaker = None
        elif isinstance(segment, dict):
            text_value = _case_value(segment, TEXT_KEYS)
            text = text_value.strip() if isinstance(text_value, str) else ""
            start = _parse_time(
                _case_value(segment, ("start", "startTime", "start_time", "begin", "offset"))
            )
            end = _parse_time(
                _case_value(segment, ("end", "endTime", "end_time", "finish"))
            )
            speaker_value = _case_value(
                segment, ("speaker", "speakerName", "speaker_name", "speaker_id")
            )
            speaker = str(speaker_value).strip() if speaker_value is not None else None
            speaker = speaker or None
        else:
            continue

        if not text:
            continue
        if start is not None and end is not None and end < start:
            raise ValueError("A transcript segment ends before it starts.")
        turns.append(
            {
                "start_seconds": start,
                "end_seconds": end,
                "speaker": speaker,
                "text": text,
            }
        )

    if not turns:
        raise ValueError("Transcript payload contains no usable text segments.")
    return turns


class TranscriptStore:
    """Small SQLite store with an atomic pointer to the currently active version."""

    def __init__(self, database: Path):
        self.database = Path(database)
        self.database.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self):
        connection = sqlite3.connect(self.database)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    @contextmanager
    def _connection(self):
        connection = self._connect()
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def _initialize(self) -> None:
        with self._connection() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS meetings (
                    recording_id TEXT PRIMARY KEY,
                    processing_status TEXT NOT NULL DEFAULT 'pending',
                    active_version_id INTEGER,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS transcript_versions (
                    version_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    recording_id TEXT NOT NULL REFERENCES meetings(recording_id),
                    kind TEXT NOT NULL CHECK (kind IN ('provisional', 'final')),
                    source TEXT NOT NULL,
                    payload_sha256 TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS transcript_turns (
                    version_id INTEGER NOT NULL REFERENCES transcript_versions(version_id)
                        ON DELETE CASCADE,
                    ordinal INTEGER NOT NULL,
                    start_seconds REAL,
                    end_seconds REAL,
                    speaker TEXT,
                    text TEXT NOT NULL,
                    CHECK (start_seconds IS NULL OR end_seconds IS NULL
                           OR end_seconds >= start_seconds),
                    PRIMARY KEY (version_id, ordinal)
                );
                """
            )

    def start_processing(self, recording_id: str) -> None:
        now = _utc_now()
        with self._connection() as connection:
            connection.execute(
                """
                INSERT INTO meetings (recording_id, processing_status, updated_at)
                VALUES (?, 'processing', ?)
                ON CONFLICT(recording_id) DO UPDATE SET
                    processing_status = 'processing', updated_at = excluded.updated_at
                """,
                (recording_id, now),
            )

    def publish(
        self,
        recording_id: str,
        kind: str,
        source: str,
        turns: list[dict],
        payload: bytes | str,
    ) -> int:
        if kind not in {"provisional", "final"}:
            raise ValueError("Transcript kind must be 'provisional' or 'final'.")
        if not recording_id.strip():
            raise ValueError("Recording ID cannot be empty.")
        if not turns:
            raise ValueError("Cannot publish an empty transcript.")
        payload_bytes = payload.encode("utf-8") if isinstance(payload, str) else payload
        digest = hashlib.sha256(payload_bytes).hexdigest()
        now = _utc_now()

        with self._connection() as connection:
            connection.execute(
                """
                INSERT INTO meetings (recording_id, processing_status, updated_at)
                VALUES (?, 'pending', ?)
                ON CONFLICT(recording_id) DO NOTHING
                """,
                (recording_id, now),
            )
            cursor = connection.execute(
                """
                INSERT INTO transcript_versions
                    (recording_id, kind, source, payload_sha256, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (recording_id, kind, source, digest, now),
            )
            version_id = cursor.lastrowid
            connection.executemany(
                """
                INSERT INTO transcript_turns
                    (version_id, ordinal, start_seconds, end_seconds, speaker, text)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        version_id,
                        ordinal,
                        turn["start_seconds"],
                        turn["end_seconds"],
                        turn["speaker"],
                        turn["text"],
                    )
                    for ordinal, turn in enumerate(turns)
                ],
            )
            if kind == "final":
                status_sql = "processing_status = 'completed', "
            else:
                status_sql = ""
            connection.execute(
                f"""
                UPDATE meetings
                SET {status_sql}active_version_id = ?, updated_at = ?
                WHERE recording_id = ?
                """,
                (version_id, now, recording_id),
            )
        return version_id

    def active_transcript(self, recording_id: str) -> dict | None:
        with self._connection() as connection:
            meeting = connection.execute(
                """
                SELECT m.processing_status, v.version_id, v.kind, v.source,
                       v.payload_sha256, v.created_at
                FROM meetings AS m
                LEFT JOIN transcript_versions AS v
                    ON v.version_id = m.active_version_id
                WHERE m.recording_id = ?
                """,
                (recording_id,),
            ).fetchone()
            if meeting is None:
                return None
            turns = []
            if meeting["version_id"] is not None:
                rows = connection.execute(
                    """
                    SELECT start_seconds, end_seconds, speaker, text
                    FROM transcript_turns
                    WHERE version_id = ?
                    ORDER BY ordinal
                    """,
                    (meeting["version_id"],),
                ).fetchall()
                turns = [dict(row) for row in rows]
            return {
                "recording_id": recording_id,
                "processing_status": meeting["processing_status"],
                "version_id": meeting["version_id"],
                "kind": meeting["kind"],
                "source": meeting["source"],
                "payload_sha256": meeting["payload_sha256"],
                "created_at": meeting["created_at"],
                "turns": turns,
            }

    def search(self, recording_id: str, query: str, limit: int = 5) -> list[dict]:
        transcript = self.active_transcript(recording_id)
        if transcript is None or not transcript["turns"]:
            return []
        terms = {term.casefold() for term in query.split() if term.strip()}
        matches = [
            turn for turn in transcript["turns"]
            if not terms or any(term in turn["text"].casefold() for term in terms)
        ]
        return matches[: max(0, limit)]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _format_relative_time(seconds: float | None) -> str:
    if seconds is None:
        return "time unknown"
    whole_seconds = int(seconds)
    hours, remainder = divmod(whole_seconds, 3600)
    minutes, seconds_value = divmod(remainder, 60)
    if hours:
        return f"{hours:02d}:{minutes:02d}:{seconds_value:02d}"
    return f"{minutes:02d}:{seconds_value:02d}"


def render_context(transcript: dict, query: str, limit: int = 5) -> str:
    """Format retrieved evidence; timestamps are recording-relative, never timezone claims."""
    rows = []
    terms = {term.casefold() for term in query.split() if term.strip()}
    for turn in transcript["turns"]:
        if terms and not any(term in turn["text"].casefold() for term in terms):
            continue
        speaker = turn["speaker"] or "Speaker not identified"
        rows.append(
            f"[{_format_relative_time(turn['start_seconds'])}] {speaker}: {turn['text']}"
        )
        if len(rows) >= limit:
            break
    if not rows:
        return "No matching transcript evidence is available."
    return "\n".join(rows)


def _zoho_transcript_api():
    """Load the existing Zoho inventory and transcript-only helpers on demand."""
    project_root = ROOT.parent
    project_root_string = str(project_root)
    if project_root_string not in sys.path:
        sys.path.insert(0, project_root_string)

    from dotenv import load_dotenv

    load_dotenv(project_root / ".env", override=False)
    load_dotenv(project_root / "env", override=False)

    from fetch_meetings import get_access_token, get_recordings
    from scripts.download_zoho_recording import (
        _download_transcript,
        _safe_recording_id,
    )

    token = get_access_token()
    _, recordings = get_recordings(token)
    return token, recordings, _download_transcript, _safe_recording_id


def _read_zoho_transcript(
    recording: dict,
    token: str,
    download_transcript,
    safe_recording_id,
) -> tuple[str, bytes, list[dict]]:
    recording_id = safe_recording_id(recording)
    import tempfile

    with tempfile.TemporaryDirectory(prefix="transcript-fetch-") as directory:
        result = download_transcript(
            recording,
            recording_id,
            token,
            Path(directory),
        )
        if result.get("status") != "success":
            status = result.get("status", "unknown")
            reason = result.get("reason", "No further details were provided.")
            raise RuntimeError(f"Zoho transcript fetch {status}: {reason}")
        payload = Path(result["path"]).read_bytes()

    return recording_id, payload, normalize_payload(payload)


def _fetch_available_zoho_transcripts(
    store: TranscriptStore,
    recording_id: str | None = None,
) -> dict:
    """Fetch only inventory entries Zoho marks as transcript-generated."""
    token, recordings, download_transcript, safe_recording_id = _zoho_transcript_api()
    available = [
        recording
        for recording in recordings
        if recording.get("isTranscriptGenerated") is True
    ]
    if recording_id is not None:
        selected = [
            recording
            for recording in available
            if str(recording.get("erecordingId") or recording.get("id") or "")
            == recording_id
        ]
        if len(selected) != 1:
            raise RuntimeError(
                "The selected recording ID is not uniquely available with a generated transcript."
            )
        targets = selected
        selection_message = f"Retrying selected recording {recording_id} only."
    else:
        targets = available
        selection_message = (
            "Fetching generated transcripts only; video downloads are disabled."
        )
    print(
        f"[ZOHO] Inventory has {len(recordings)} recording(s); "
        f"{len(available)} transcript(s) are already generated."
    )
    print(f"[ZOHO] {selection_message} Video downloads are disabled.")

    stored = 0
    failures = []
    for recording in targets:
        candidate_id = str(
            recording.get("erecordingId") or recording.get("id") or "<unknown>"
        )
        try:
            recording_id, payload, turns = _read_zoho_transcript(
                recording,
                token,
                download_transcript,
                safe_recording_id,
            )
        except (OSError, RuntimeError, UnicodeError, ValueError) as error:
            failures.append((candidate_id, str(error)))
            print(f"[ZOHO FAILED] {candidate_id}: {error}")
            continue

        store.publish(
            recording_id,
            "provisional",
            "Zoho transcript endpoint",
            turns,
            payload,
        )
        stored += 1
        print(f"[ZOHO STORED] {recording_id}: {len(turns)} transcript turn(s).")

    print(
        f"[ZOHO] Stored {stored}/{len(targets)} attempted transcript(s); "
        f"{len(available)} generated in inventory; "
        f"{len(failures)} failed."
    )
    return {
        "inventory_count": len(recordings),
        "available_count": len(available),
        "stored_count": stored,
        "attempted_count": len(targets),
        "failures": failures,
    }


def _demo() -> None:
    import tempfile

    with tempfile.TemporaryDirectory(prefix="transcript-prototype-") as directory:
        store = TranscriptStore(Path(directory) / "demo.sqlite3")
        store.start_processing("synthetic-meeting-1")
        provisional = json.dumps(
            {
                "segments": [
                    {
                        "start": 10.2,
                        "end": 13.0,
                        "text": "We should review the launch budget.",
                    },
                    {"start": 13.1, "end": 15.0, "text": "I will send the draft."},
                ]
            }
        )
        store.publish(
            "synthetic-meeting-1",
            "provisional",
            "synthetic fixture",
            normalize_payload(provisional),
            provisional,
        )
        first = store.active_transcript("synthetic-meeting-1")
        print("Before final diarization:")
        print(f"  processing={first['processing_status']} active={first['kind']}")
        print(render_context(first, "budget"))

        final = json.dumps(
            {
                "utterances": [
                    {
                        "startTime": 10.2,
                        "endTime": 13.0,
                        "speakerName": "Speaker 1",
                        "text": "We should review the launch budget.",
                    },
                    {
                        "startTime": 13.1,
                        "endTime": 15.0,
                        "speakerName": "Speaker 2",
                        "text": "I will send the draft.",
                    },
                ]
            }
        )
        store.publish(
            "synthetic-meeting-1",
            "final",
            "synthetic fixture",
            normalize_payload(final),
            final,
        )
        current = store.active_transcript("synthetic-meeting-1")
        print("\nAfter final diarization:")
        print(f"  processing={current['processing_status']} active={current['kind']}")
        print(render_context(current, "budget"))


def _cli() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("demo", help="Run the synthetic provisional-to-final flow.")
    ingest = commands.add_parser(
        "ingest",
        help="Normalize a supplied JSON/plain-text transcript into the local prototype DB.",
    )
    ingest.add_argument("--recording-id", required=True)
    ingest.add_argument("--kind", choices=("provisional", "final"), required=True)
    ingest.add_argument("--input", type=Path, required=True)
    ingest.add_argument("--source", default="user-supplied payload")
    ingest.add_argument("--db", type=Path, default=DEFAULT_DATABASE)
    fetch = commands.add_parser(
        "fetch-zoho",
        help="Fetch and store already-generated Zoho transcripts, not videos.",
    )
    fetch_selection = fetch.add_mutually_exclusive_group(required=True)
    fetch_selection.add_argument(
        "--all-generated",
        action="store_true",
        help="Explicitly fetch every inventory transcript marked already generated.",
    )
    fetch_selection.add_argument(
        "--recording-id",
        help="Fetch or retry one transcript that Zoho marks as already generated.",
    )
    fetch.add_argument("--db", type=Path, default=DEFAULT_DATABASE)
    args = parser.parse_args()

    try:
        if args.command == "demo":
            _demo()
            return 0
        if args.command == "fetch-zoho":
            store = TranscriptStore(args.db)
            result = _fetch_available_zoho_transcripts(
                store,
                recording_id=args.recording_id,
            )
            if result["failures"]:
                return 1
            return 0
        else:
            payload = args.input.read_bytes()
            turns = normalize_payload(payload)
            source = args.source
            kind = args.kind
        store = TranscriptStore(args.db)
        version_id = store.publish(args.recording_id, kind, source, turns, payload)
        active = store.active_transcript(args.recording_id)
        print(f"Published {kind} transcript version {version_id}; "
              f"turns={len(turns)} processing={active['processing_status']}.")
        return 0
    except (OSError, RuntimeError, sqlite3.Error, UnicodeError, ValueError) as error:
        print(f"Transcript prototype error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(_cli())
