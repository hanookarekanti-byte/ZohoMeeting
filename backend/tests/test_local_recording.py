import io
import json
import os
import tempfile
import types
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from fastapi import HTTPException, UploadFile
from starlette.requests import Request

import app
import local_recording


class LocalRecordingTests(unittest.TestCase):
    @staticmethod
    def _authenticated_request(owner_id="auth0|test-user"):
        request = Request({
            "type": "http",
            "method": "POST",
            "path": "/api/local-recordings",
            "headers": [],
            "query_string": b"",
            "server": ("testserver", 80),
            "client": ("127.0.0.1", 12345),
            "scheme": "http",
        })
        request.state.authenticated_user = {"sub": owner_id}
        return request

    @staticmethod
    def _mock_r2_upload_result():
        return {
            "bucket": "meeting-videos",
            "key": "meetings/local_video/original.mp4",
            "bytes": 12,
            "content_type": "video/mp4",
        }

    def test_uploaded_mp4_is_staged_without_loading_it_into_memory(self):
        source = io.BytesIO(b"small mp4 payload")
        path = local_recording.save_uploaded_video(source, "team-meeting.mp4")
        try:
            self.assertEqual(path.suffix, ".mp4")
            self.assertEqual(path.read_bytes(), b"small mp4 payload")
        finally:
            path.unlink(missing_ok=True)

    def test_upload_rejects_non_mp4_files(self):
        with self.assertRaisesRegex(local_recording.InvalidLocalVideo, "MP4"):
            local_recording.save_uploaded_video(io.BytesIO(b"payload"), "meeting.mov")

    def test_mp4_validation_requires_video_and_audio_streams(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            directory = Path(temp_dir)
            video = directory / "meeting.mp4"
            video.write_bytes(b"mp4")
            (directory / "ffprobe.exe").write_bytes(b"")

            completed = types.SimpleNamespace(
                returncode=0,
                stdout=json.dumps({
                    "streams": [
                        {"codec_type": "video"},
                        {"codec_type": "audio"},
                    ],
                }),
            )
            with (
                patch("local_recording.get_ffmpeg_bin", return_value=directory),
                patch("local_recording.subprocess.run", return_value=completed),
            ):
                local_recording.validate_video_file(video)

            completed.stdout = json.dumps({"streams": [{"codec_type": "video"}]})
            with (
                patch("local_recording.get_ffmpeg_bin", return_value=directory),
                patch("local_recording.subprocess.run", return_value=completed),
                self.assertRaisesRegex(local_recording.InvalidLocalVideo, "audio stream"),
            ):
                local_recording.validate_video_file(video)

    def test_invalid_upload_falls_back_only_to_an_explicit_zoho_id(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            staged_video = Path(temp_dir) / "invalid.mp4"
            staged_video.write_bytes(b"not an mp4")
            upload = UploadFile(
                filename="invalid.mp4",
                file=io.BytesIO(b"not an mp4"),
            )
            with (
                patch.object(app, "save_uploaded_video", return_value=staged_video),
                patch.object(
                    app,
                    "validate_video_file",
                    side_effect=local_recording.InvalidLocalVideo("bad MP4"),
                ),
                patch.object(app, "create_processing_job", return_value="job-123") as create_job,
            ):
                result = app.create_local_recording_job(
                    self._authenticated_request(),
                    upload,
                    "zoho-recording-123",
                )

            self.assertTrue(result["fallback_used"])
            self.assertEqual(result["source"], "zoho")
            self.assertFalse(staged_video.exists())
            create_job.assert_called_once_with(
                owner_id="auth0|test-user",
                source="zoho",
                payload={
                    "source": "zoho",
                    "fallback_recording_id": "zoho-recording-123",
                },
                fallback_used=True,
                fallback_reason="bad MP4",
            )

    def test_invalid_upload_does_not_fall_back_to_a_local_recording(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            staged_video = Path(temp_dir) / "invalid.mp4"
            staged_video.write_bytes(b"not an mp4")
            upload = UploadFile(
                filename="invalid.mp4",
                file=io.BytesIO(b"not an mp4"),
            )

            with (
                patch.object(app, "save_uploaded_video", return_value=staged_video),
                patch.object(
                    app,
                    "validate_video_file",
                    side_effect=local_recording.InvalidLocalVideo("bad MP4"),
                ),
                self.assertRaisesRegex(HTTPException, "selected Zoho recording"),
            ):
                app.create_local_recording_job(
                    self._authenticated_request(),
                    upload,
                    "local_abc123",
                )

            self.assertFalse(staged_video.exists())

    def test_valid_upload_is_queued_as_an_independent_local_recording(self):
        upload = UploadFile(
            filename="team-update.mp4",
            file=io.BytesIO(b"validated mp4"),
        )
        staged_paths = []
        save_upload = app.save_uploaded_video

        def capture_staged_upload(*args):
            staged_path = save_upload(*args)
            staged_paths.append(staged_path)
            return staged_path

        with (
            patch.object(
                app,
                "save_uploaded_video",
                side_effect=capture_staged_upload,
            ),
            patch.object(app, "validate_video_file"),
            patch.object(
                app,
                "upload_meeting_video",
                return_value=self._mock_r2_upload_result(),
            ),
            patch.object(app, "upsert_meeting"),
            patch.object(app, "log_event"),
            patch.object(app, "create_processing_job", return_value="job-123") as create_job,
        ):
            result = app.create_local_recording_job(
                self._authenticated_request(),
                upload,
                "zoho-recording-123",
            )

        self.assertEqual(result["source"], "upload")
        self.assertEqual(result["video_storage"], "r2")
        self.assertTrue(result["meeting_id"].startswith("local_"))
        self.assertFalse(result["fallback_used"])
        self.assertEqual(len(staged_paths), 1)
        self.assertFalse(staged_paths[0].exists())
        create_job.assert_called_once_with(
            owner_id="auth0|test-user",
            source="upload",
            payload={
                "source": "upload",
                "meeting_id": result["meeting_id"],
                "recording_title": "team-update",
                "r2_video": {
                    "bucket": "meeting-videos",
                    "key": "meetings/local_video/original.mp4",
                },
            },
        )

    def test_configured_local_path_is_queued_without_cleanup(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            video_path = Path(temp_dir) / "configured-test.mp4"
            video_path.write_bytes(b"configured MP4")
            with (
                patch.object(app, "configured_local_video_path", return_value=video_path),
                patch.object(app, "validate_video_file"),
                patch.object(
                    app,
                    "upload_meeting_video",
                    return_value=self._mock_r2_upload_result(),
                ),
                patch.object(app, "upsert_meeting"),
                patch.object(app, "log_event"),
                patch.object(app, "create_processing_job", return_value="job-123") as create_job,
            ):
                result = app.create_local_recording_job(
                    self._authenticated_request(),
                    None,
                    "zoho-recording-123",
                )

            self.assertEqual(result["source"], "configured_path")
            self.assertEqual(
                create_job.call_args.kwargs["payload"]["recording_title"],
                "configured-test",
            )
            self.assertTrue(video_path.is_file())

    def test_local_video_uses_the_hybrid_pipeline_without_zoho_download(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            source = Path(temp_dir) / "team-update.mp4"
            source.write_bytes(b"validated local MP4")
            from zoho_hybrid_pipeline import pipeline

            with patch.object(
                local_recording,
                "validate_video_file",
            ), patch.object(
                pipeline,
                "process_recording",
                return_value={
                    "recording_id": "local_test",
                    "title": "team-update",
                    "status": "processed",
                },
            ) as process:
                result = local_recording._process_local_video(
                    source,
                    recording_title="Friendly title",
                )

            self.assertEqual(process.call_args.kwargs["source_video"], source)
            self.assertEqual(process.call_args.kwargs["token"], "")
            self.assertTrue(process.call_args.kwargs["force_reprocess"])
            self.assertTrue(process.call_args.args[0]["id"].startswith("local_"))
            self.assertEqual(process.call_args.args[0]["topic"], "Friendly title")
            self.assertEqual(result["source"], "local")
            self.assertEqual(result["processing_status"], "processed")

    def test_terminal_skip_is_a_completed_manual_processing_result(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            source = Path(temp_dir) / "quiet-meeting.mp4"
            source.write_bytes(b"validated mp4")
            from zoho_hybrid_pipeline import pipeline

            with (
                patch.object(local_recording, "validate_video_file"),
                patch.object(
                    pipeline,
                    "process_recording",
                    return_value={
                        "recording_id": "local_quiet",
                        "title": "quiet meeting",
                        "status": "skipped_no_speech",
                    },
                ),
            ):
                result = local_recording._process_local_video(source)

        self.assertEqual(result["processing_status"], "skipped_no_speech")

    def test_local_video_can_preserve_cloudinary_meeting_id(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            source = Path(temp_dir) / "reassembled.mp4"
            source.write_bytes(b"reassembled MP4")
            from zoho_hybrid_pipeline import pipeline

            with patch.object(
                local_recording,
                "validate_video_file",
            ), patch.object(
                pipeline,
                "process_recording",
                return_value={
                    "recording_id": "local_original_hash",
                    "title": "Original upload",
                    "status": "processed",
                },
            ) as process:
                local_recording._process_local_video(
                    source,
                    recording_title="Original upload",
                    recording_id="local_original_hash",
                )

            self.assertEqual(
                process.call_args.args[0]["id"],
                "local_original_hash",
            )

    def test_processing_job_uses_r2_and_persists_progress(self):
        job = {
            "id": "job-123",
            "attempts": 1,
            "max_attempts": 3,
            "fallback_used": False,
            "payload": {
                "source": "upload",
                "meeting_id": "local_abc123",
                "recording_title": "R2 video",
                "r2_video": {
                    "bucket": "meeting-videos",
                    "key": "meetings/local_abc123/original.mp4",
                },
            },
        }
        video_path = Path("r2-materialized.mp4")

        @contextmanager
        def materialize(bucket, key):
            self.assertEqual(bucket, "meeting-videos")
            self.assertEqual(key, "meetings/local_abc123/original.mp4")
            yield video_path

        def process_video(_path, progress_callback, **kwargs):
            progress_callback({
                "stage": "diarization",
                "status": "running",
                "progress_percent": 45,
            })
            self.assertTrue(kwargs["preserve_source_on_failure"])
            return {
                "recording_id": "local_abc123",
                "title": "R2 video",
                "processing_status": "processed",
                "source": "local",
            }

        with (
            patch(
                "postgresql_store.get_meeting_processing_status",
                return_value={"id": "local_abc123", "title": "R2 video", "status": "pending"},
            ),
            patch("postgresql_store.mark_meeting_processing"),
            patch("postgresql_store.update_processing_job_progress") as progress,
            patch("postgresql_store.complete_processing_job", return_value=True) as complete,
            patch(
                "r2_store.materialize_meeting_video",
                side_effect=materialize,
            ),
            patch.object(
                local_recording,
                "_process_local_video",
                side_effect=process_video,
            ),
        ):
            local_recording.run_processing_job(job, "gpu-worker")

        progress.assert_called_once()
        complete.assert_called_once()
        self.assertEqual(
            complete.call_args.args[2]["source"],
            "r2",
        )

    def test_processing_job_retries_transient_failures_without_deleting_source(self):
        job = {
            "id": "job-123",
            "attempts": 1,
            "max_attempts": 3,
            "fallback_used": False,
            "payload": {
                "meeting_id": "local_abc123",
                "recording_title": "R2 video",
                "r2_video": {
                    "bucket": "meeting-videos",
                    "key": "meetings/local_abc123/original.mp4",
                },
            },
        }

        @contextmanager
        def materialize(_bucket, _key):
            yield Path("r2-materialized.mp4")

        with (
            patch(
                "postgresql_store.get_meeting_processing_status",
                return_value={"id": "local_abc123", "title": "R2 video", "status": "processing"},
            ),
            patch("postgresql_store.mark_meeting_processing"),
            patch(
                "postgresql_store.retry_or_fail_processing_job",
                return_value={"status": "queued", "payload": job["payload"]},
            ) as retry,
            patch("postgresql_store.mark_meeting_failed") as mark_failed,
            patch("r2_store.materialize_meeting_video", side_effect=materialize),
            patch.object(
                local_recording,
                "_process_local_video",
                side_effect=RuntimeError("temporary model error"),
            ),
            patch("r2_store.delete_meeting_video") as delete_video,
        ):
            local_recording.run_processing_job(job, "gpu-worker")

        retry.assert_called_once()
        mark_failed.assert_not_called()
        delete_video.assert_not_called()

    def test_processing_job_claims_durable_database_job(self):
        job = {
            "id": "job-123",
            "attempts": 1,
            "max_attempts": 3,
            "payload": {},
        }
        with (
            patch("postgresql_store.fail_exhausted_processing_jobs", return_value=[]),
            patch("postgresql_store.claim_processing_job", return_value=job) as claim,
            patch.object(local_recording, "run_processing_job") as run,
        ):
            self.assertTrue(local_recording.process_next_processing_job())

        claim.assert_called_once()
        self.assertEqual(claim.call_args.args[0].split("-")[-1], str(os.getpid()))
        run.assert_called_once_with(job, claim.call_args.args[0])

    def test_processing_job_records_selected_zoho_fallback_result(self):
        progress_callback = lambda event: None
        selected_result = {
            "recording_id": "zoho-recording-123",
            "title": "Selected meeting",
            "processing_status": "processed",
            "source": "zoho",
        }
        with (
            patch.object(
                local_recording,
                "_process_selected_zoho_recording",
                return_value=selected_result,
            ) as process_zoho,
            patch("postgresql_store.get_meeting_processing_status", return_value=None),
            patch("postgresql_store.complete_processing_job", return_value=True) as complete,
        ):
            local_recording.run_processing_job(
                {
                    "id": "job-zoho",
                    "attempts": 1,
                    "max_attempts": 3,
                    "fallback_used": True,
                    "fallback_reason": "Invalid local MP4",
                    "payload": {
                        "fallback_recording_id": "zoho-recording-123",
                    },
                },
                "gpu-worker",
            )

        process_zoho.assert_called_once()
        self.assertTrue(complete.call_args.args[2]["fallback_used"])
        self.assertEqual(
            complete.call_args.args[2]["fallback_reason"],
            "Invalid local MP4",
        )

    def test_selected_zoho_recording_uses_complete_hybrid_pipeline(self):
        from zoho_hybrid_pipeline import pipeline

        selected = {"id": "zoho-recording-123", "topic": "Selected meeting"}
        progress_callback = lambda event: None
        with (
            patch.object(pipeline, "get_access_token", return_value="token"),
            patch.object(
                pipeline,
                "get_recordings",
                return_value=({}, [selected]),
            ),
            patch.object(
                pipeline,
                "process_recording",
                return_value={
                    "recording_id": "zoho-recording-123",
                    "title": "Selected meeting",
                    "status": "processed",
                },
            ) as process,
        ):
            result = local_recording._process_selected_zoho_recording(
                "zoho-recording-123",
                progress_callback,
            )

        process.assert_called_once_with(
            selected,
            token="token",
            progress_callback=progress_callback,
        )
        self.assertEqual(result["processing_status"], "processed")
        self.assertEqual(result["source"], "zoho")


if __name__ == "__main__":
    unittest.main()
