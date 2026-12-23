import json
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np

import pipeline_persistence
import r2_store


def _create_recording_files(recording_dir):
    video_path = recording_dir / "original.mp4"
    video_path.write_bytes(b"zoho mp4 data")

    embedding_metadata_path = recording_dir / "embedding_metadata.json"
    embedding_metadata_path.write_text(
        json.dumps({"model": "test-model", "dimensions": 2}),
        encoding="utf-8",
    )
    passages_path = recording_dir / "searchable_passages.json"
    passages_path.write_text(
        json.dumps({"passages": [{"text": "meeting passage"}]}),
        encoding="utf-8",
    )
    embeddings_path = recording_dir / "embeddings.npy"
    np.save(embeddings_path, np.array([[0.1, 0.2]], dtype=np.float32))
    final_json_path = recording_dir / "final_transcript.json"
    final_json_path.write_text(json.dumps({"turns": []}), encoding="utf-8")
    (recording_dir / "manifest.json").write_text("{}", encoding="utf-8")

    return video_path, {
        "video_path": str(video_path),
        "embedding_metadata_path": str(embedding_metadata_path),
        "searchable_passages_path": str(passages_path),
        "embeddings_path": str(embeddings_path),
        "final_json_path": str(final_json_path),
    }


def _stub_persistence_dependencies(monkeypatch, upsert_call):
    connection = MagicMock()
    connection.__enter__.return_value = connection
    monkeypatch.setattr(pipeline_persistence, "ensure_schema", lambda: None)
    monkeypatch.setattr(
        pipeline_persistence,
        "upsert_meeting",
        upsert_call,
    )
    monkeypatch.setattr(
        pipeline_persistence,
        "replace_transcript_segments",
        lambda *args, **kwargs: 1,
    )
    monkeypatch.setattr(pipeline_persistence, "connection", lambda: connection)
    monkeypatch.setattr(pipeline_persistence, "log_event", lambda *args, **kwargs: None)
    monkeypatch.setattr(r2_store, "get_meeting_video_metadata", lambda _id: None)
    monkeypatch.setattr(
        r2_store,
        "upload_meeting_video",
        lambda path, meeting_id: {
            "bucket": "test-bucket",
            "key": "meetings/{}/original.mp4".format(meeting_id),
            "bytes": Path(path).stat().st_size,
        },
    )
    monkeypatch.setattr(
        r2_store,
        "upload_meeting_artifacts",
        lambda _meeting_id, artifacts: {
            name: {
                "bucket": "test-bucket",
                "key": "meetings/test/artifacts/{}".format(name),
                "bytes": Path(path).stat().st_size,
            }
            for name, path in artifacts.items()
        },
    )


def test_zoho_video_is_stored_in_r2_while_processing_files_are_cleaned(
    tmp_path,
    monkeypatch,
):
    recording_dir = tmp_path / "recording-a"
    recording_dir.mkdir()
    video_path, manifest = _create_recording_files(recording_dir)
    upsert_calls = []
    _stub_persistence_dependencies(
        monkeypatch,
        lambda *args, **kwargs: upsert_calls.append(kwargs),
    )
    result = pipeline_persistence.persist_processed_recording(
        "zoho-recording-a",
        "Meeting A",
        recording_dir,
        manifest,
    )

    assert result["video_storage"] == "r2"
    assert result["r2_bucket"] == "test-bucket"
    assert result["r2_object_key"] == "meetings/zoho-recording-a/original.mp4"
    assert result["video_path"] is None
    assert upsert_calls[-1]["status"] == "processed"
    assert upsert_calls[-1]["metadata"]["status"] == "processed"
    assert upsert_calls[-1]["r2_bucket"] == "test-bucket"
    assert "final_transcript.json" in upsert_calls[-1]["metadata"]["r2_artifacts"]
    assert upsert_calls[-1]["metadata"]["stages"]["database_cloud_sync"] == {
        "status": "completed",
        "segment_count": 1,
    }
    assert not video_path.exists()
    assert not recording_dir.exists()


def test_manual_upload_video_is_stored_in_r2_and_not_retained_locally(
    tmp_path,
    monkeypatch,
):
    recording_dir = tmp_path / "recording-upload"
    recording_dir.mkdir()
    video_path, manifest = _create_recording_files(recording_dir)
    manifest["source_mode"] = "local_test"
    upsert_calls = []
    _stub_persistence_dependencies(
        monkeypatch,
        lambda *args, **kwargs: upsert_calls.append(kwargs),
    )
    result = pipeline_persistence.persist_processed_recording(
        "local-upload-a",
        "Manual upload",
        recording_dir,
        manifest,
    )

    assert result["video_storage"] == "r2"
    assert result["video_path"] is None
    assert upsert_calls[-1]["metadata"]["video_storage"] == "r2"
    assert upsert_calls[-1]["r2_bucket"] == "test-bucket"
    assert upsert_calls[-1]["metadata"]["status"] == "processed"
    assert not video_path.exists()
    assert not recording_dir.exists()
