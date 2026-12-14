import io
import json
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi import BackgroundTasks, HTTPException, UploadFile

import app
import local_recording


class LocalRecordingTests(unittest.TestCase):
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
            background_tasks = BackgroundTasks()

            with (
                patch.object(app, "save_uploaded_video", return_value=staged_video),
                patch.object(
                    app,
                    "validate_video_file",
                    side_effect=local_recording.InvalidLocalVideo("bad MP4"),
                ),
            ):
                result = app.create_local_recording_job(
                    background_tasks,
                    upload,
                    "zoho-recording-123",
                )

            self.assertTrue(result["fallback_used"])
            self.assertEqual(result["source"], "zoho")
            self.assertFalse(staged_video.exists())
            self.assertEqual(len(background_tasks.tasks), 1)
            self.assertEqual(background_tasks.tasks[0].args[3], "zoho-recording-123")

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
                    BackgroundTasks(),
                    upload,
                    "local_abc123",
                )

            self.assertFalse(staged_video.exists())

    def test_valid_upload_is_queued_as_an_independent_local_recording(self):
        upload = UploadFile(
            filename="team-update.mp4",
            file=io.BytesIO(b"validated mp4"),
        )
        background_tasks = BackgroundTasks()

        with patch.object(app, "validate_video_file"):
            result = app.create_local_recording_job(
                background_tasks,
                upload,
                "zoho-recording-123",
            )

        staged_path = Path(background_tasks.tasks[0].args[1])
        try:
            self.assertEqual(result["source"], "upload")
            self.assertFalse(result["fallback_used"])
            self.assertTrue(staged_path.is_file())
            self.assertTrue(background_tasks.tasks[0].args[3] == "zoho-recording-123")
        finally:
            staged_path.unlink(missing_ok=True)

    def test_configured_local_path_is_queued_without_cleanup(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            video_path = Path(temp_dir) / "configured-test.mp4"
            video_path.write_bytes(b"configured MP4")
            background_tasks = BackgroundTasks()

            with (
                patch.object(app, "configured_local_video_path", return_value=video_path),
                patch.object(app, "validate_video_file"),
            ):
                result = app.create_local_recording_job(
                    background_tasks,
                    None,
                    "zoho-recording-123",
                )

            self.assertEqual(result["source"], "configured_path")
            self.assertEqual(background_tasks.tasks[0].args[1], video_path)
            self.assertFalse(background_tasks.tasks[0].args[2])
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
                result = local_recording._process_local_video(source)

            self.assertEqual(process.call_args.kwargs["source_video"], source)
            self.assertEqual(process.call_args.kwargs["token"], "")
            self.assertTrue(process.call_args.args[0]["id"].startswith("local_"))
            self.assertEqual(result["source"], "local")
            self.assertEqual(result["processing_status"], "processed")

    def test_processing_job_reports_stage_progress(self):
        job_id = local_recording.create_processing_job(source="upload")

        def process_video(_path, progress_callback):
            progress_callback({
                "stage": "diarization",
                "status": "running",
                "progress_percent": 45,
            })
            progress_callback({
                "stage": "clean_transcript",
                "status": "completed",
                "progress_percent": 84,
            })
            return {
                "recording_id": "local_test",
                "title": "Local test",
                "processing_status": "processed",
                "source": "local",
            }

        with patch.object(local_recording, "_process_local_video", side_effect=process_video):
            local_recording.run_processing_job(
                job_id,
                Path("upload.mp4"),
                False,
                None,
                None,
            )

        job = local_recording.get_processing_job(job_id)
        self.assertEqual(job["status"], "completed")
        self.assertEqual(job["progress_percent"], 100)
        self.assertEqual(job["current_stage"], "complete")
        self.assertEqual(job["stages"]["diarization"], "completed")

    def test_processing_job_records_selected_zoho_fallback_result(self):
        job_id = local_recording.create_processing_job(
            source="zoho",
            fallback_used=True,
            fallback_reason="Invalid local MP4",
        )
        def process_zoho(_recording_id, progress_callback):
            progress_callback({
                "stage": "diarization",
                "status": "completed",
                "progress_percent": 76,
            })
            return {
                "recording_id": "zoho-recording-123",
                "title": "Selected meeting",
                "processing_status": "processed",
                "source": "zoho",
            }

        with patch.object(
            local_recording,
            "_process_selected_zoho_recording",
            side_effect=process_zoho,
        ) as process_zoho_mock:
            local_recording.run_processing_job(
                job_id,
                None,
                False,
                "zoho-recording-123",
                "Invalid local MP4",
            )

        process_zoho_mock.assert_called_once()
        self.assertEqual(
            process_zoho_mock.call_args.args[0],
            "zoho-recording-123",
        )
        self.assertTrue(callable(process_zoho_mock.call_args.kwargs["progress_callback"]))
        job = local_recording.get_processing_job(job_id)
        self.assertEqual(job["status"], "completed")
        self.assertTrue(job["result"]["fallback_used"])
        self.assertEqual(job["result"]["fallback_reason"], "Invalid local MP4")
        self.assertEqual(job["progress_percent"], 100)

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
