import json
import sqlite3
import sys
from types import ModuleType

import pytest

from transcriptImplementation.prototype import (
    TranscriptStore,
    _fetch_available_zoho_transcripts,
    normalize_payload,
    render_context,
)


def test_normalizes_common_zoho_style_json_and_relative_times():
    turns = normalize_payload(
        json.dumps(
            {
                "data": {
                    "transcription": [
                        {
                            "startTime": "00:01:02.5",
                            "endTime": 65,
                            "speakerName": "Speaker 3",
                            "content": "Project deadline is Friday.",
                        }
                    ]
                }
            }
        )
    )

    assert turns == [
        {
            "start_seconds": 62.5,
            "end_seconds": 65.0,
            "speaker": "Speaker 3",
            "text": "Project deadline is Friday.",
        }
    ]


def test_provisional_is_chat_available_then_final_switch_is_atomic(tmp_path):
    store = TranscriptStore(tmp_path / "prototype.sqlite3")
    store.start_processing("meeting-a")
    provisional_payload = '{"segments":[{"text":"Budget review begins."}]}'
    store.publish(
        "meeting-a",
        "provisional",
        "fixture",
        normalize_payload(provisional_payload),
        provisional_payload,
    )

    before = store.active_transcript("meeting-a")
    assert before["processing_status"] == "processing"
    assert before["kind"] == "provisional"
    assert "Budget review" in render_context(before, "budget")

    invalid_final = [{"start_seconds": 8, "end_seconds": 3, "speaker": "S1", "text": "bad"}]
    with pytest.raises(sqlite3.IntegrityError):
        store.publish("meeting-a", "final", "fixture", invalid_final, "invalid")

    after_failure = store.active_transcript("meeting-a")
    assert after_failure["kind"] == "provisional"
    assert after_failure["processing_status"] == "processing"

    final_payload = (
        '{"segments":[{"start":1,"end":2,"speaker":"S1","text":"Budget review begins."}]}'
    )
    store.publish(
        "meeting-a",
        "final",
        "fixture",
        normalize_payload(final_payload),
        final_payload,
    )
    after_success = store.active_transcript("meeting-a")
    assert after_success["kind"] == "final"
    assert after_success["processing_status"] == "completed"
    assert after_success["turns"][0]["speaker"] == "S1"


def test_rejects_bad_timestamps_and_empty_transcript():
    with pytest.raises(ValueError, match="ends before it starts"):
        normalize_payload(
            {"segments": [{"start": 9, "end": 4, "text": "invalid order"}]}
        )
    with pytest.raises(ValueError, match="no usable text"):
        normalize_payload({"segments": [{"start": 1, "text": "  "}]})
    with pytest.raises(ValueError, match="XML transcript payloads"):
        normalize_payload("<transcript><turn>not normalized</turn></transcript>")


def test_context_does_not_invent_speaker_or_timezone_for_plain_text():
    turns = normalize_payload("The meeting will resume after lunch.")
    assert turns[0]["speaker"] is None
    assert turns[0]["start_seconds"] is None

    rendered = render_context({"turns": turns}, "resume")
    assert rendered == (
        "[time unknown] Speaker not identified: The meeting will resume after lunch."
    )


def test_zoho_fetches_only_generated_transcripts_and_reports_failures(
    tmp_path,
    monkeypatch,
):
    payload = b'{"segments":[{"text":"Selected meeting transcript."}]}'
    fetch_meetings = ModuleType("fetch_meetings")
    fetch_meetings.get_access_token = lambda: "test-token"
    fetch_meetings.get_recordings = lambda _token: (
        None,
        [
            {"erecordingId": "meeting-a", "isTranscriptGenerated": True},
            {"erecordingId": "meeting-b", "isTranscriptGenerated": True},
            {"erecordingId": "meeting-c", "isTranscriptGenerated": False},
        ],
    )
    downloader = ModuleType("scripts.download_zoho_recording")
    downloader._safe_recording_id = lambda recording: recording["erecordingId"]
    downloaded_ids = []

    def download_transcript(recording, recording_id, token, output_dir):
        assert token == "test-token"
        downloaded_ids.append(recording_id)
        if recording_id == "meeting-b":
            return {"status": "failed", "reason": "synthetic endpoint failure"}
        destination = output_dir / "zoho-payload.json"
        destination.write_bytes(payload)
        return {"status": "success", "path": str(destination)}

    downloader._download_transcript = download_transcript
    scripts_package = ModuleType("scripts")
    scripts_package.__path__ = []
    dotenv = ModuleType("dotenv")
    dotenv.load_dotenv = lambda *args, **kwargs: False

    monkeypatch.setitem(sys.modules, "dotenv", dotenv)
    monkeypatch.setitem(sys.modules, "fetch_meetings", fetch_meetings)
    monkeypatch.setitem(sys.modules, "scripts", scripts_package)
    monkeypatch.setitem(
        sys.modules, "scripts.download_zoho_recording", downloader
    )

    store = TranscriptStore(tmp_path / "zoho.sqlite3")
    result = _fetch_available_zoho_transcripts(store)

    assert downloaded_ids == ["meeting-a", "meeting-b"]
    assert result["inventory_count"] == 3
    assert result["available_count"] == 2
    assert result["stored_count"] == 1
    assert result["failures"][0][0] == "meeting-b"
    assert store.active_transcript("meeting-a")["turns"][0]["text"] == (
        "Selected meeting transcript."
    )
    assert store.active_transcript("meeting-c") is None

    retry = _fetch_available_zoho_transcripts(store, recording_id="meeting-b")
    assert retry["attempted_count"] == 1
    assert retry["failures"][0][0] == "meeting-b"
    assert downloaded_ids == ["meeting-a", "meeting-b", "meeting-b"]
