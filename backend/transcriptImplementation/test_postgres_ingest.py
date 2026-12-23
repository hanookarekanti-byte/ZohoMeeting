import hashlib
import json
import sys
from types import ModuleType

import numpy as np
import psycopg

import postgresql_store
from transcriptImplementation.postgres_ingest import (
    ingest_generated_zoho_transcripts,
)


def test_ingestion_publishes_only_missing_generated_transcripts(
    tmp_path,
    monkeypatch,
):
    payload = json.dumps(
        {
            "segments": [
                {"text": "The release review is scheduled for Friday."},
            ]
        }
    ).encode("utf-8")
    downloader = ModuleType("scripts.download_zoho_recording")
    downloader._safe_recording_id = lambda recording: recording["id"]
    downloaded_ids = []

    def download_transcript(recording, recording_id, token, output_dir):
        assert token == "access-token"
        downloaded_ids.append(recording_id)
        if downloaded_ids.count(recording_id) == 1:
            return {
                "status": "failed",
                "reason": "Transcript endpoint returned HTTP 502.",
            }
        destination = output_dir / "transcript.json"
        destination.write_bytes(payload)
        return {"status": "success", "path": str(destination)}

    downloader._download_transcript = download_transcript
    scripts_package = ModuleType("scripts")
    scripts_package.__path__ = []
    monkeypatch.setitem(sys.modules, "scripts", scripts_package)
    monkeypatch.setitem(
        sys.modules,
        "scripts.download_zoho_recording",
        downloader,
    )
    monkeypatch.setattr(
        "transcriptImplementation.postgres_ingest.time.sleep",
        lambda _seconds: None,
    )

    embedder = ModuleType("auto_main")
    embedder.MODEL_NAME = "test-embedding-model"
    embedder.vectorize_texts = lambda texts: np.ones((len(texts), 2), dtype=np.float32)
    monkeypatch.setitem(sys.modules, "auto_main", embedder)

    state_by_id = {
        "meeting-a": None,
        "meeting-b": {
            "status": "processed",
            "transcript_stage": "final",
            "source_hash": "final-hash",
            "segment_count": 1,
        },
    }
    monkeypatch.setattr(postgresql_store, "ensure_schema", lambda _url="": None)
    monkeypatch.setattr(
        postgresql_store,
        "get_meeting_transcript_state",
        lambda recording_id, _url="": state_by_id[recording_id],
    )
    publications = []

    def record_publication(*args, **kwargs):
        publications.append((args, kwargs))
        return len(args[1])

    monkeypatch.setattr(
        postgresql_store,
        "replace_transcript_segments",
        record_publication,
    )

    result = ingest_generated_zoho_transcripts(
        [
            {
                "id": "meeting-a",
                "title": "Release review",
                "isTranscriptGenerated": True,
            },
            {
                "id": "meeting-b",
                "title": "Completed meeting",
                "isTranscriptGenerated": True,
            },
            {"id": "meeting-c", "isTranscriptGenerated": False},
        ],
        "access-token",
    )

    assert downloaded_ids == ["meeting-a", "meeting-a"]
    assert result == {
        "generated_count": 2,
        "skipped_count": 1,
        "published_count": 1,
        "failures": [],
    }
    args, kwargs = publications[0]
    assert args[0] == "meeting-a"
    assert args[1][0]["text"] == "The release review is scheduled for Friday."
    assert kwargs["transcript_stage"] == "provisional"
    assert kwargs["source_hash"] == hashlib.sha256(payload).hexdigest()
    assert kwargs["meeting_title"] == "Release review"
    assert kwargs["model_name"] == "test-embedding-model"
    assert kwargs["embeddings"].shape == (1, 2)


def test_one_database_publish_failure_does_not_skip_other_transcripts(
    tmp_path,
    monkeypatch,
):
    payload = json.dumps(
        {"segments": [{"text": "Release planning is underway."}]}
    ).encode("utf-8")
    downloader = ModuleType("scripts.download_zoho_recording")
    downloader._safe_recording_id = lambda recording: recording["id"]

    def download_transcript(recording, recording_id, token, output_dir):
        destination = output_dir / "{}.json".format(recording_id)
        destination.write_bytes(payload)
        return {"status": "success", "path": str(destination)}

    downloader._download_transcript = download_transcript
    scripts_package = ModuleType("scripts")
    scripts_package.__path__ = []
    monkeypatch.setitem(sys.modules, "scripts", scripts_package)
    monkeypatch.setitem(
        sys.modules,
        "scripts.download_zoho_recording",
        downloader,
    )

    embedder = ModuleType("auto_main")
    embedder.MODEL_NAME = "test-embedding-model"
    embedder.vectorize_texts = lambda texts: np.ones(
        (len(texts), 2),
        dtype=np.float32,
    )
    monkeypatch.setitem(sys.modules, "auto_main", embedder)
    monkeypatch.setattr(postgresql_store, "ensure_schema", lambda _url="": None)
    monkeypatch.setattr(
        postgresql_store,
        "get_meeting_transcript_state",
        lambda *_args, **_kwargs: None,
    )

    published_ids = []

    def publish(meeting_id, passages, **kwargs):
        published_ids.append(meeting_id)
        if meeting_id == "meeting-a":
            raise psycopg.OperationalError("temporary database failure")
        return len(passages)

    monkeypatch.setattr(postgresql_store, "replace_transcript_segments", publish)

    result = ingest_generated_zoho_transcripts(
        [
            {"id": "meeting-a", "isTranscriptGenerated": True},
            {"id": "meeting-b", "isTranscriptGenerated": True},
        ],
        "access-token",
    )

    assert published_ids == ["meeting-a", "meeting-b"]
    assert result["published_count"] == 1
    assert result["failures"] == [
        ("meeting-a", "temporary database failure")
    ]
