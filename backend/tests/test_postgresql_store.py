import numpy as np
import psycopg
import pytest
from unittest.mock import MagicMock, patch

from postgresql_store import (
    _validate_required_schema_columns,
    _run_with_schema_repair,
    claim_processing_job,
    enqueue_processing_job,
    get_database_meeting_data,
    get_next_active_processing_job,
    get_processing_job,
    ingestion_worker_lock,
    list_database_meetings,
    list_meetings_requiring_source_video_cleanup,
    clear_meeting_source_video,
    mark_meeting_source_video_cleanup_pending,
    mark_meeting_failed,
    mark_meetings_pending,
    replace_manual_recording_segments,
    replace_transcript_segments,
    upsert_meeting,
)


def test_processing_job_is_persisted_with_owner_and_cloud_pointer_payload():
    database_connection = MagicMock()
    database_connection.__enter__.return_value = database_connection
    cursor = database_connection.cursor.return_value.__enter__.return_value

    with patch(
        "postgresql_store.connection",
        return_value=database_connection,
    ):
        enqueue_processing_job(
            "job-1",
            "auth0|user-1",
            "upload",
            {
                "meeting_id": "local-1",
                "r2_video": {
                    "bucket": "meeting-videos",
                    "key": "meetings/local-1/original.mp4",
                },
            },
        )

    statement, parameters = cursor.execute.call_args.args
    assert "INSERT INTO processing_jobs" in statement
    assert parameters[0:3] == ("job-1", "auth0|user-1", "upload")
    assert parameters[3].obj["r2_video"]["key"] == "meetings/local-1/original.mp4"


def test_processing_job_claim_uses_row_lock_and_expiring_lease():
    database_connection = MagicMock()
    database_connection.__enter__.return_value = database_connection
    cursor = database_connection.cursor.return_value.__enter__.return_value
    cursor.fetchone.return_value = {"id": "job-1", "attempts": 1}

    with patch(
        "postgresql_store.connection",
        return_value=database_connection,
    ):
        job = claim_processing_job("gpu-worker")

    assert job == {"id": "job-1", "attempts": 1}
    statement, parameters = cursor.execute.call_args.args
    assert "FOR UPDATE SKIP LOCKED" in statement
    assert "lease_expires_at" in statement
    assert parameters == ("gpu-worker", 300)


def test_processing_job_status_is_scoped_to_submitting_auth0_subject():
    database_connection = MagicMock()
    database_connection.__enter__.return_value = database_connection
    cursor = database_connection.cursor.return_value.__enter__.return_value
    cursor.fetchone.return_value = None

    with patch(
        "postgresql_store.connection",
        return_value=database_connection,
    ):
        job = get_processing_job("job-1", "auth0|other-user")

    assert job is None
    statement, parameters = cursor.execute.call_args.args
    assert "WHERE id = %s AND owner_id = %s" in statement
    assert parameters == ("job-1", "auth0|other-user")


def test_next_active_processing_job_is_scoped_to_owner_and_ordered_oldest_first():
    database_connection = MagicMock()
    database_connection.__enter__.return_value = database_connection
    cursor = database_connection.cursor.return_value.__enter__.return_value
    cursor.fetchone.return_value = None

    with patch(
        "postgresql_store.connection",
        return_value=database_connection,
    ):
        job = get_next_active_processing_job("auth0|user-1")

    assert job is None
    statement, parameters = cursor.execute.call_args.args
    assert "owner_id = %s AND status IN ('queued', 'processing')" in statement
    assert "ORDER BY created_at, id" in statement
    assert parameters == ("auth0|user-1",)


def test_clear_meeting_source_video_removes_r2_pointer_and_marks_deleted():
    database_connection = MagicMock()
    database_connection.__enter__.return_value = database_connection
    cursor = database_connection.cursor.return_value.__enter__.return_value
    cursor.rowcount = 1

    with patch(
        "postgresql_store.connection",
        return_value=database_connection,
    ):
        cleared = clear_meeting_source_video("meeting-1", database_url="unused")

    assert cleared is True
    statement, parameters = cursor.execute.call_args.args
    assert "r2_bucket = NULL" in statement
    assert "r2_object_key = NULL" in statement
    assert "'source_video_retained', FALSE" in statement
    assert parameters == ("meeting-1",)


def test_source_video_cleanup_failure_is_recorded_for_retry():
    database_connection = MagicMock()
    database_connection.__enter__.return_value = database_connection
    cursor = database_connection.cursor.return_value.__enter__.return_value
    cursor.rowcount = 1

    with patch(
        "postgresql_store.connection",
        return_value=database_connection,
    ):
        pending = mark_meeting_source_video_cleanup_pending(
            "meeting-1",
            "temporary failure",
            database_url="unused",
        )

    assert pending is True
    statement, parameters = cursor.execute.call_args.args
    assert "'source_video_cleanup_pending', TRUE" in statement
    assert parameters == ("temporary failure", "meeting-1")


def test_source_cleanup_query_includes_legacy_terminal_meetings():
    database_connection = MagicMock()
    database_connection.__enter__.return_value = database_connection
    cursor = database_connection.cursor.return_value.__enter__.return_value
    cursor.fetchall.return_value = [{"id": "local-manual-1"}]

    with patch(
        "postgresql_store.connection",
        return_value=database_connection,
    ):
        pending = list_meetings_requiring_source_video_cleanup(
            database_url="unused",
        )

    assert pending == ["local-manual-1"]
    statement = " ".join(cursor.execute.call_args.args[0].split())
    assert "metadata ->> 'source_video_cleanup_pending' = 'true'" in statement
    assert "'skipped_no_speakers'" in statement
    assert "metadata ->> 'source_video_retained'" in statement


def test_ingestion_worker_lock_holds_a_session_connection_until_exit():
    database_connection = MagicMock()
    cursor = database_connection.cursor.return_value.__enter__.return_value
    cursor.fetchone.return_value = (True,)

    with patch(
        "postgresql_store.psycopg.connect",
        return_value=database_connection,
    ) as connect:
        with ingestion_worker_lock("postgresql://worker-db") as acquired:
            assert acquired is True
            database_connection.close.assert_not_called()

    connect.assert_called_once_with(
        "postgresql://worker-db",
        autocommit=True,
    )
    assert cursor.execute.call_args.args[0] == (
        "SELECT pg_try_advisory_lock(%s)"
    )
    database_connection.close.assert_called_once_with()


def test_ingestion_worker_lock_reports_existing_worker():
    database_connection = MagicMock()
    cursor = database_connection.cursor.return_value.__enter__.return_value
    cursor.fetchone.return_value = (False,)

    with patch(
        "postgresql_store.psycopg.connect",
        return_value=database_connection,
    ):
        with ingestion_worker_lock("postgresql://worker-db") as acquired:
            assert acquired is False

    database_connection.close.assert_called_once_with()


def test_ingestion_worker_lock_prefers_direct_lock_database_url():
    database_connection = MagicMock()
    cursor = database_connection.cursor.return_value.__enter__.return_value
    cursor.fetchone.return_value = (True,)

    with (
        patch.dict(
            "os.environ",
            {"INGESTION_LOCK_DATABASE_URL": "postgresql://direct-worker-db"},
        ),
        patch(
            "postgresql_store.psycopg.connect",
            return_value=database_connection,
        ) as connect,
    ):
        with ingestion_worker_lock() as acquired:
            assert acquired is True

    connect.assert_called_once_with(
        "postgresql://direct-worker-db",
        autocommit=True,
    )


def test_database_schema_repair_retries_once_after_undefined_column():
    attempts = 0

    def operation():
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise psycopg.errors.UndefinedColumn("cloudinary_url does not exist")
        return "loaded"

    with patch("postgresql_store.ensure_schema") as ensure_schema:
        result = _run_with_schema_repair(operation, "unused")

    assert result == "loaded"
    assert attempts == 2
    ensure_schema.assert_called_once_with("unused")


def test_database_schema_repair_surfaces_persistent_column_error():
    def operation():
        raise psycopg.errors.UndefinedColumn("cloudinary_url does not exist")

    with patch("postgresql_store.ensure_schema") as ensure_schema:
        with pytest.raises(psycopg.errors.UndefinedColumn):
            _run_with_schema_repair(operation, "unused")

    ensure_schema.assert_called_once_with("unused")


def test_schema_validation_fails_if_cloudinary_columns_are_missing():
    database_connection = MagicMock()
    cursor = database_connection.cursor.return_value.__enter__.return_value
    cursor.fetchall.return_value = [
        {"table_name": "meetings", "column_name": "id"},
        {"table_name": "meetings", "column_name": "title"},
        {"table_name": "meetings", "column_name": "status"},
    ]

    with pytest.raises(
        RuntimeError,
        match="meetings.cloudinary_public_id",
    ):
        _validate_required_schema_columns(database_connection)


def test_mark_meeting_failed_persists_error_stage_without_replacing_metadata():
    database_connection = MagicMock()
    database_connection.__enter__.return_value = database_connection
    cursor = database_connection.cursor.return_value.__enter__.return_value
    cursor.rowcount = 1

    with patch(
        "postgresql_store.connection",
        return_value=database_connection,
    ):
        updated = mark_meeting_failed(
            "meeting-1",
            "hybrid stage failed",
            stage="diarization",
            database_url="unused",
        )

    assert updated is True
    statement, parameters = cursor.execute.call_args.args
    assert "metadata = COALESCE(metadata, '{}'::jsonb) || %s" in statement
    assert parameters[0].obj == {
        "processing_error": "hybrid stage failed",
        "failure_stage": "diarization",
    }
    assert parameters[1] == "meeting-1"


def test_mark_meetings_pending_resets_only_requested_meeting_rows():
    database_connection = MagicMock()
    database_connection.__enter__.return_value = database_connection
    cursor = database_connection.cursor.return_value.__enter__.return_value
    cursor.rowcount = 2

    with patch(
        "postgresql_store.connection",
        return_value=database_connection,
    ):
        updated_count = mark_meetings_pending(
            ["zoho-1", "zoho-2", "zoho-1"],
            database_url="unused",
        )

    assert updated_count == 2
    statement, parameters = cursor.execute.call_args.args
    assert "UPDATE meetings" in statement
    assert "SET status = 'pending'" in statement
    assert parameters == (["zoho-1", "zoho-2"],)


def test_upsert_meeting_preserves_cloudinary_video_when_not_reprovided():
    database_connection = MagicMock()
    database_connection.__enter__.return_value = database_connection
    cursor = database_connection.cursor.return_value.__enter__.return_value

    with patch(
        "postgresql_store.connection",
        return_value=database_connection,
    ):
        upsert_meeting(
            "meeting-1",
            "Meeting",
            status="processed",
            database_url="unused",
        )

    statement = " ".join(cursor.execute.call_args.args[0].split())
    assert "EXCLUDED.cloudinary_url" in statement
    assert "meetings.cloudinary_url" in statement
    assert "FROM manual_recording_segments AS segment" in statement
    assert "EXCLUDED.cloudinary_public_id" in statement
    assert "meetings.cloudinary_public_id" in statement
    assert "COALESCE(EXCLUDED.r2_bucket, meetings.r2_bucket)" in statement
    assert "EXCLUDED.r2_object_key" in statement
    assert "meetings.r2_object_key" in statement
    assert "EXCLUDED.r2_public_url" in statement
    assert "meetings.r2_public_url" in statement
    assert (
        "embedding_model = COALESCE( EXCLUDED.embedding_model, "
        "meetings.embedding_model )"
    ) in statement


def test_database_meeting_data_selects_cloudinary_video_fields():
    database_connection = MagicMock()
    database_connection.__enter__.return_value = database_connection
    cursor = database_connection.cursor.return_value.__enter__.return_value
    cursor.fetchone.return_value = {
        "id": "meeting-1",
        "title": "Meeting",
        "status": "processed",
        "cloudinary_public_id": None,
        "cloudinary_url": None,
        "embedding_model": "test-model",
        "metadata": {},
    }
    cursor.fetchall.side_effect = [
        [],
        [{
            "segment_index": 0,
            "segment_start_seconds": 0.0,
            "segment_end_seconds": 12.0,
            "cloudinary_public_id": "meetingiq/manual/video_part_0001",
            "cloudinary_url": "https://res.cloudinary.com/demo/part-1.mp4",
            "source_duration_seconds": 12.0,
            "metadata": {},
        }],
    ]

    with patch(
        "postgresql_store.connection",
        return_value=database_connection,
    ):
        data = get_database_meeting_data("meeting-1", database_url="unused")

    meeting_query = cursor.execute.call_args_list[0].args[0]
    assert "cloudinary_public_id" in meeting_query
    assert "cloudinary_url" in meeting_query
    assert data["meeting"]["cloudinary_public_id"] == (
        "meetingiq/manual/video_part_0001"
    )
    assert data["meeting"]["cloudinary_url"].startswith(
        "https://res.cloudinary.com/"
    )
    assert data["meeting"]["video_segments"][0]["segment_index"] == 0


def test_database_meeting_data_preserves_turn_ids_for_chat_context():
    database_connection = MagicMock()
    database_connection.__enter__.return_value = database_connection
    cursor = database_connection.cursor.return_value.__enter__.return_value
    cursor.fetchone.return_value = {
        "id": "meeting-1",
        "title": "Meeting",
        "status": "transcript_ready",
        "embedding_model": "test-model",
        "metadata": {},
    }
    cursor.fetchall.side_effect = [
        [{
            "segment_index": 0,
            "passage_id": "passage-1",
            "speaker_id": "UNKNOWN",
            "start_seconds": None,
            "end_seconds": None,
            "text": "Release planning is underway.",
            "metadata": {
                "turns": [{
                    "turn_id": "PROVISIONAL_0001",
                    "speaker_id": "UNKNOWN",
                    "speaker_name": None,
                    "start": None,
                    "end": None,
                    "text": "Release planning is underway.",
                }],
            },
            "model_name": "test-model",
            "dimensions": 2,
            "embedding": np.array([1.0, 0.0], dtype=np.float32).tobytes(),
        }],
        [],
    ]

    with patch(
        "postgresql_store.connection",
        return_value=database_connection,
    ):
        data = get_database_meeting_data("meeting-1", database_url="unused")

    assert data["conversation"][0]["turn_id"] == "PROVISIONAL_0001"


def test_replace_manual_recording_segments_validates_and_writes_rows():
    database_connection = MagicMock()
    database_connection.__enter__.return_value = database_connection
    cursor = database_connection.cursor.return_value.__enter__.return_value

    with patch(
        "postgresql_store.connection",
        return_value=database_connection,
    ):
        replace_manual_recording_segments(
            "meeting-1",
            [{
                "segment_index": 0,
                "segment_start_seconds": 0,
                "segment_end_seconds": 10,
                "cloudinary_public_id": "meetingiq/manual/part-1",
                "cloudinary_url": "https://res.cloudinary.com/demo/part-1.mp4",
            }],
            database_url="unused",
        )

    assert cursor.execute.call_args_list[0].args[0].startswith(
        "DELETE FROM manual_recording_segments"
    )
    assert cursor.executemany.call_count == 1
    update_statement, update_parameters = cursor.execute.call_args_list[-1].args
    assert "UPDATE meetings" in update_statement
    assert update_parameters == (
        "meetingiq/manual/part-1",
        "https://res.cloudinary.com/demo/part-1.mp4",
        "meeting-1",
    )


def test_list_database_meetings_includes_ordered_video_segments():
    meetings_connection = MagicMock()
    meetings_connection.__enter__.return_value = meetings_connection
    meetings_cursor = (
        meetings_connection.cursor.return_value.__enter__.return_value
    )
    meetings_cursor.fetchall.return_value = [{
        "id": "meeting-1",
        "title": "Meeting",
        "status": "processed",
        "r2_bucket": None,
        "r2_object_key": None,
        "r2_public_url": None,
        "cloudinary_public_id": None,
        "cloudinary_url": None,
        "embedding_model": "test-model",
        "metadata": {},
        "created_at": None,
        "transcript_stage": None,
    }]

    detail_connection = MagicMock()
    detail_connection.__enter__.return_value = detail_connection
    detail_cursor = detail_connection.cursor.return_value.__enter__.return_value
    detail_cursor.fetchall.side_effect = [
        [{"meeting_id": "meeting-1", "segment_count": 1}],
        [{
            "meeting_id": "meeting-1",
            "segment_index": 0,
            "segment_start_seconds": 0.0,
            "segment_end_seconds": 10.0,
            "cloudinary_public_id": "meetingiq/manual/part-1",
            "cloudinary_url": "https://res.cloudinary.com/demo/part-1.mp4",
            "source_duration_seconds": 10.0,
            "metadata": {},
        }],
    ]

    with patch(
        "postgresql_store.connection",
        side_effect=[meetings_connection, detail_connection],
    ):
        meetings = list_database_meetings(database_url="unused")

    assert meetings[0]["video_segments"][0]["cloudinary_url"].endswith(
        "part-1.mp4"
    )
    assert meetings[0]["cloudinary_public_id"] == "meetingiq/manual/part-1"
    assert meetings[0]["cloudinary_url"].endswith("part-1.mp4")


def test_list_database_meetings_includes_chat_ready_provisional_transcript():
    meetings_connection = MagicMock()
    meetings_connection.__enter__.return_value = meetings_connection
    meetings_cursor = (
        meetings_connection.cursor.return_value.__enter__.return_value
    )
    meetings_cursor.fetchall.return_value = [{
        "id": "meeting-provisional",
        "title": "Meeting",
        "status": "processing",
        "r2_bucket": None,
        "r2_object_key": None,
        "r2_public_url": None,
        "cloudinary_public_id": None,
        "cloudinary_url": None,
        "embedding_model": "test-model",
        "metadata": {},
        "created_at": None,
        "transcript_stage": "provisional",
    }]

    details_connection = MagicMock()
    details_connection.__enter__.return_value = details_connection
    details_cursor = details_connection.cursor.return_value.__enter__.return_value
    details_cursor.fetchall.side_effect = [
        [{"meeting_id": "meeting-provisional", "segment_count": 4}],
        [],
    ]

    with patch(
        "postgresql_store.connection",
        side_effect=[meetings_connection, details_connection],
    ):
        meetings = list_database_meetings(database_url="unused")

    assert meetings[0]["chat_available"] is True
    assert meetings[0]["global_chat_available"] is True
    assert meetings[0]["passage_count"] == 4
    assert meetings[0]["transcript_stage"] == "provisional"
    assert meetings[0]["status_label"] == (
        "Transcript ready; video processing"
    )


def test_r2_video_is_primary_over_stale_cloudinary_segment_metadata():
    meetings_connection = MagicMock()
    meetings_connection.__enter__.return_value = meetings_connection
    meetings_cursor = (
        meetings_connection.cursor.return_value.__enter__.return_value
    )
    meetings_cursor.fetchall.return_value = [{
        "id": "meeting-r2",
        "title": "Meeting",
        "status": "processed",
        "r2_bucket": "meeting-videos",
        "r2_object_key": "meetings/meeting-r2/original.mp4",
        "r2_public_url": None,
        "cloudinary_public_id": "old-cloudinary-id",
        "cloudinary_url": "https://res.cloudinary.com/demo/old.mp4",
        "embedding_model": "test-model",
        "metadata": {},
        "created_at": None,
        "transcript_stage": None,
    }]

    detail_connection = MagicMock()
    detail_connection.__enter__.return_value = detail_connection
    detail_cursor = detail_connection.cursor.return_value.__enter__.return_value
    detail_cursor.fetchall.side_effect = [
        [{"meeting_id": "meeting-r2", "segment_count": 1}],
        [{
            "meeting_id": "meeting-r2",
            "segment_index": 0,
            "segment_start_seconds": 0,
            "segment_end_seconds": 10,
            "cloudinary_public_id": "old-cloudinary-id",
            "cloudinary_url": "https://res.cloudinary.com/demo/old.mp4",
            "source_duration_seconds": 10,
            "metadata": {},
        }],
    ]

    with patch(
        "postgresql_store.connection",
        side_effect=[meetings_connection, detail_connection],
    ):
        meetings = list_database_meetings(database_url="unused")

    assert meetings[0]["r2_bucket"] == "meeting-videos"
    assert meetings[0]["cloudinary_url"] is None
    assert meetings[0]["video_segments"] == []


def test_replace_transcript_segments_requires_matching_embedding_counts():
    with pytest.raises(ValueError, match="Passage count"):
        replace_transcript_segments(
            "meeting-1",
            [{"text": "hello"}],
            embeddings=np.zeros((2, 3), dtype=np.float32),
            model_name="test-model",
            database_url="invalid://unused",
        )


def test_replace_transcript_segments_requires_model_for_embeddings():
    with pytest.raises(ValueError, match="model_name"):
        replace_transcript_segments(
            "meeting-1",
            [{"text": "hello"}],
            embeddings=np.zeros((1, 3), dtype=np.float32),
            database_url="invalid://unused",
        )


def test_replace_transcript_segments_publishes_provisional_state_atomically():
    database_connection = MagicMock()
    database_connection.__enter__.return_value = database_connection
    cursor = database_connection.cursor.return_value.__enter__.return_value
    cursor.fetchone.side_effect = [
        {"status": "transcript_ready"},
        None,
        {"id": 41},
    ]

    with patch(
        "postgresql_store.connection",
        return_value=database_connection,
    ):
        inserted = replace_transcript_segments(
            "meeting-provisional",
            [{
                "passage_id": "PROVISIONAL_000001",
                "text": "Early transcript evidence.",
                "turns": [{
                    "turn_id": "TURN_000001",
                    "start": None,
                    "end": None,
                    "text": "Early transcript evidence.",
                }],
            }],
            embeddings=np.array([[0.1, 0.2]], dtype=np.float32),
            model_name="test-model",
            transcript_stage="provisional",
            source_hash="a" * 64,
            meeting_title="Meeting",
        )

    assert inserted == 1
    statements = [
        call.args[0]
        for call in cursor.execute.call_args_list
    ]
    assert "INSERT INTO meetings" in statements[0]
    assert "FOR UPDATE" in statements[1]
    assert any("DELETE FROM transcript_segments" in statement for statement in statements)
    state_call = next(
        call
        for call in cursor.execute.call_args_list
        if "INSERT INTO meeting_transcript_state" in call.args[0]
    )
    assert state_call.args[1][1:3] == ("provisional", "a" * 64)


def test_provisional_replacement_does_not_overwrite_final_transcript():
    database_connection = MagicMock()
    database_connection.__enter__.return_value = database_connection
    cursor = database_connection.cursor.return_value.__enter__.return_value
    cursor.fetchone.side_effect = [
        {"status": "processed"},
        {"transcript_stage": "final", "source_hash": None},
        {"segment_count": 3},
    ]

    with patch(
        "postgresql_store.connection",
        return_value=database_connection,
    ):
        current_count = replace_transcript_segments(
            "meeting-final",
            [{"text": "old provisional content"}],
            embeddings=np.array([[0.1, 0.2]], dtype=np.float32),
            model_name="test-model",
            transcript_stage="provisional",
            source_hash="b" * 64,
            meeting_title="Meeting",
        )

    assert current_count == 3
    assert not any(
        "DELETE FROM transcript_segments" in call.args[0]
        for call in cursor.execute.call_args_list
    )
