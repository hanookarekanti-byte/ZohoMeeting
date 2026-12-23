import contextlib
import io
import json
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from zoho_hybrid_pipeline import pipeline, urllib_downloader
from zoho_hybrid_pipeline.pipeline import (
    NoSpeechDetected,
    _aligned_named_turns,
    _duration_seconds,
    _recording_id,
    _select_speech_window,
    _write_window_transcript,
    process_recording,
    write_searchable_passages,
)


class PipelineSchemaTests(unittest.TestCase):
    def setUp(self):
        for name in (
            "_meeting_state",
            "_persist_meeting_status",
            "_persist_pipeline_event",
            "_persist_source_video_status",
            "_retry_pending_source_video_cleanups",
        ):
            default_return = (None, {}) if name == "_meeting_state" else None
            patcher = patch.object(
                pipeline,
                name,
                return_value=default_return,
            )
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_full_refresh_prepares_clean_state_then_starts_watch(self):
        with (
            patch.object(
                pipeline,
                "_prepare_full_zoho_refresh",
            ) as prepare_refresh,
            patch.object(
                pipeline,
                "_run_watch_loop",
                return_value=0,
            ) as watch_loop,
        ):
            result = pipeline._main(["--full-refresh"])

        self.assertEqual(result, 0)
        prepare_refresh.assert_called_once_with()
        self.assertTrue(callable(watch_loop.call_args.args[0]))

    def test_pipeline_log_captures_python_and_subprocess_output(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            log_path = Path(temporary_directory) / "logs" / "pipeline.log"
            terminal = io.StringIO()
            command = [
                sys.executable,
                "-c",
                "import sys; print('child stdout'); "
                "print('child stderr', file=sys.stderr); sys.exit(7)",
            ]
            with contextlib.redirect_stdout(terminal):
                with pipeline._tee_output(log_path):
                    print("pipeline message")
                    print(
                        r"Runtime issue at "
                        r"D:\BlockTxm_MultiMeeting\.venv\Lib\site-packages"
                        r"\torchcodec\decoder.py"
                    )
                    with self.assertRaisesRegex(
                        subprocess.CalledProcessError,
                        "returned non-zero exit status 7",
                    ):
                        pipeline._run_logged_process(command, Path.cwd())

            self.assertIn("pipeline message", terminal.getvalue())
            self.assertIn("[worker-local-path]", terminal.getvalue())
            self.assertNotIn(r"D:\BlockTxm_MultiMeeting", terminal.getvalue())
            self.assertIn("child stdout", terminal.getvalue())
            self.assertIn("child stderr", terminal.getvalue())
            log = log_path.read_text(encoding="utf-8")
            self.assertIn("pipeline message", log)
            self.assertIn("[worker-local-path]", log)
            self.assertNotIn(r"D:\BlockTxm_MultiMeeting", log)
            self.assertIn("child stdout", log)
            self.assertIn("child stderr", log)

    def test_main_removes_verbose_log_after_run_without_showing_worker_path(self):
        run_log = {}

        def finish_run(arguments):
            run_log["path"] = pipeline._ACTIVE_LOG_PATH
            self.assertTrue(run_log["path"].is_file())
            return 0

        output = io.StringIO()
        with (
            patch.object(pipeline, "_main", side_effect=finish_run),
            patch(
                "postgresql_store.ingestion_worker_lock",
                return_value=contextlib.nullcontext(True),
            ),
            contextlib.redirect_stdout(output),
        ):
            result = pipeline.main(["--limit", "1"])

        self.assertEqual(result, 0)
        self.assertFalse(run_log["path"].exists())
        self.assertIn("PostgreSQL application_logs", output.getvalue())
        self.assertIn("Acquired the PostgreSQL single-worker lock", output.getvalue())
        self.assertNotIn(str(run_log["path"].parent), output.getvalue())

    def test_main_does_not_run_when_another_worker_owns_the_lock(self):
        output = io.StringIO()
        with (
            patch.object(pipeline, "_main") as run_pipeline,
            patch(
                "postgresql_store.ingestion_worker_lock",
                return_value=contextlib.nullcontext(False),
            ),
            contextlib.redirect_stdout(output),
        ):
            result = pipeline.main(["--watch"])

        self.assertEqual(result, 2)
        run_pipeline.assert_not_called()
        self.assertIn("[WORKER LOCKED]", output.getvalue())

    def test_main_shows_help_without_acquiring_worker_lock(self):
        output = io.StringIO()
        with (
            patch("postgresql_store.ingestion_worker_lock") as worker_lock,
            contextlib.redirect_stdout(output),
            self.assertRaises(SystemExit) as exit_context,
        ):
            pipeline.main(["--help"])

        self.assertEqual(exit_context.exception.code, 0)
        worker_lock.assert_not_called()
        self.assertIn("usage:", output.getvalue())

    def test_normalizes_zoho_recording_id_and_duration(self):
        self.assertEqual(_recording_id({"erecordingId": "meeting/42"}), "meeting_42")
        self.assertEqual(_duration_seconds({"duration": 120000}), 120.0)
        self.assertEqual(_duration_seconds({"durationInMins": "3"}), 180.0)

    def test_publishes_ready_transcripts_before_video_processing(self):
        recordings = [{
            "id": "meeting-a",
            "duration": 60,
            "isTranscriptGenerated": True,
        }]
        call_order = []

        with (
            patch.object(pipeline, "get_access_token", return_value="token"),
            patch.object(
                pipeline,
                "get_recordings",
                return_value=({}, recordings),
            ),
            patch.object(
                pipeline,
                "_publish_available_transcripts",
                side_effect=lambda _recordings, _token: call_order.append(
                    "transcript"
                ),
            ),
            patch.object(pipeline, "_load_manifest", return_value={}),
            patch.object(pipeline, "_meeting_state", return_value=(None, {})),
            patch.object(
                pipeline,
                "process_recording",
                side_effect=lambda *_args, **_kwargs: (
                    call_order.append("video") or {
                        "recording_id": "meeting-a",
                        "status": "processed",
                    }
                ),
            ),
        ):
            result = pipeline.process_pending_recordings(1)

        self.assertEqual(call_order, ["transcript", "video"])
        self.assertEqual(result[0]["status"], "processed")

    def test_transcript_publication_failure_does_not_stop_video_pipeline(self):
        output = io.StringIO()
        with (
            patch(
                "transcriptImplementation.postgres_ingest."
                "ingest_generated_zoho_transcripts",
                side_effect=RuntimeError("database unavailable"),
            ),
            contextlib.redirect_stdout(output),
        ):
            pipeline._publish_available_transcripts(
                [{"isTranscriptGenerated": True}],
                "token",
            )

        self.assertIn("database unavailable", output.getvalue())
        self.assertIn("video processing will continue", output.getvalue())

    def test_pending_selection_can_exclude_a_retryable_recording(self):
        recordings = [
            {"id": "unavailable", "duration": 60},
            {"id": "available", "duration": 120},
        ]
        process_queue = Mock()
        with (
            patch.object(pipeline, "get_access_token", return_value="token"),
            patch.object(pipeline, "get_recordings", return_value=({}, recordings)),
            patch.object(pipeline, "_meeting_state", return_value=(None, {})),
            patch.object(
                pipeline,
                "process_recording",
                return_value={"recording_id": "available", "status": "diarization_ready"},
            ) as process,
        ):
            result = pipeline.process_pending_recordings(
                1,
                diarization_only=True,
                exclude_recording_ids={"unavailable"},
                between_recordings=process_queue,
            )

        self.assertEqual(result[0]["recording_id"], "available")
        self.assertEqual(process.call_args.args[0]["id"], "available")
        self.assertTrue(process.call_args.kwargs["diarization_only"])
        process_queue.assert_called_once_with()

    def test_download_failures_defer_to_the_next_watch_cycle(self):
        recordings = [
            {"id": "blocked", "duration": 60},
            {"id": "available", "duration": 120},
        ]
        call_order = []
        attempt_counts = {}
        manifests = {}

        def process(recording, token, **kwargs):
            recording_id = recording["id"]
            call_order.append(recording_id)
            attempt_counts[recording_id] = attempt_counts.get(recording_id, 0) + 1
            if recording_id == "blocked" and attempt_counts[recording_id] == 1:
                manifests[recording_id] = {
                    "stages": {"download": {"status": "failed"}},
                }
                return {
                    "recording_id": recording_id,
                    "status": "failed",
                    "stage": "download",
                    "error": "HTTP 502",
                }
            return {"recording_id": recording_id, "status": "processed"}

        with (
            patch.object(pipeline, "get_access_token", return_value="token"),
            patch.object(pipeline, "get_recordings", return_value=({}, recordings)),
            patch.object(
                pipeline,
                "_load_manifest",
                side_effect=lambda recording_id: manifests.get(recording_id, {}),
            ),
            patch.object(pipeline, "_meeting_state", return_value=(None, {})),
            patch.object(pipeline, "process_recording", side_effect=process),
        ):
            with contextlib.redirect_stdout(io.StringIO()):
                results = pipeline.process_pending_recordings(5)

        self.assertEqual(call_order, ["blocked", "available"])
        self.assertEqual(
            [result["status"] for result in results],
            ["failed", "processed"],
        )

    def test_download_failure_reports_deferment_and_retry_time(self):
        recordings = [
            {"id": "blocked", "duration": 60},
            {"id": "available", "duration": 120},
        ]
        call_order = []
        manifests = {}

        def process(recording, token, **kwargs):
            recording_id = recording["id"]
            call_order.append(recording_id)
            if recording_id == "blocked":
                manifests[recording_id] = {
                    "status": "failed",
                    "stages": {"download": {"status": "failed"}},
                    "pipeline_log_path": "pipeline.log",
                }
                return {
                    "recording_id": recording_id,
                    "status": "failed",
                    "stage": "download",
                    "error": "RuntimeError: HTTP 502",
                    "output_dir": "recordings/blocked",
                }
            return {"recording_id": recording_id, "status": "processed"}

        output = io.StringIO()
        with (
            patch.object(pipeline, "get_access_token", return_value="token"),
            patch.object(pipeline, "get_recordings", return_value=({}, recordings)),
            patch.object(
                pipeline,
                "_load_manifest",
                side_effect=lambda recording_id: manifests.get(recording_id, {}),
            ),
            patch.object(pipeline, "_meeting_state", return_value=(None, {})),
            patch.object(pipeline, "process_recording", side_effect=process),
        ):
            with contextlib.redirect_stdout(output):
                results = pipeline.process_pending_recordings(5)

        self.assertEqual(call_order, ["blocked", "available"])
        self.assertEqual(
            [result["status"] for result in results],
            ["failed", "processed"],
        )
        self.assertIn("[DOWNLOAD DEFERRED] blocked", output.getvalue())

    def test_test_window_batch_skips_silent_until_success_target_is_met(self):
        recordings = [
            {"id": "already-tested", "duration": 30},
            {"id": "silent", "duration": 60},
            {"id": "speaking-1", "duration": 90},
            {"id": "speaking-2", "duration": 120},
            {"id": "later", "duration": 150},
        ]
        manifest_status = {
            "already-tested": "window_tested",
            "silent": "pending",
            "speaking-1": "pending",
            "speaking-2": "pending",
            "later": "pending",
        }

        def process(recording, token, **kwargs):
            status = (
                "skipped_no_audio"
                if recording["id"] == "silent"
                else "window_tested"
            )
            return {"recording_id": recording["id"], "status": status}

        with (
            patch.object(pipeline, "get_access_token", return_value="token"),
            patch.object(pipeline, "get_recordings", return_value=({}, recordings)),
            patch.object(
                pipeline,
                "_load_manifest",
                side_effect=lambda recording_id: {
                    "status": manifest_status[recording_id],
                },
            ),
            patch.object(
                pipeline,
                "_meeting_state",
                side_effect=lambda recording_id: (
                    manifest_status[recording_id],
                    {},
                ),
            ),
            patch.object(
                pipeline,
                "_is_window_test_complete",
                side_effect=lambda manifest: manifest.get("status") == "window_tested",
            ),
            patch.object(pipeline, "process_recording", side_effect=process) as run,
        ):
            results = pipeline.process_pending_recordings(
                "all",
                test_window_seconds=120,
                target_successes=2,
            )

        self.assertEqual(
            [result["recording_id"] for result in results],
            ["already-tested", "silent", "speaking-1"],
        )
        self.assertEqual(run.call_count, 2)

    def test_fresh_start_clears_all_local_pipeline_caches(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            pipeline_root = root / "pipeline"
            recordings_root = pipeline_root / "recordings"
            valid_recording = recordings_root / "valid-recording"
            invalid_recording = recordings_root / "invalid-recording"
            local_recording = recordings_root / "local_old_test"
            valid_recording.mkdir(parents=True)
            invalid_recording.mkdir(parents=True)
            local_recording.mkdir(parents=True)
            valid_video = valid_recording / "original.mp4"
            valid_video.write_bytes(b"\x00\x00\x00\x18ftypisom")
            (valid_recording / "audio.wav").touch()
            (valid_recording / "transcripts").mkdir()
            (valid_recording / "transcripts" / "named.json").touch()
            (invalid_recording / "original.mp4").write_bytes(b"not an mp4")
            (invalid_recording / "manifest.json").touch()
            (local_recording / "original.mp4").write_bytes(b"\x00\x00\x00\x18ftypisom")
            (pipeline_root / "catalog.json").write_text("{}", encoding="utf-8")
            videos_root = pipeline_root / "videos"
            videos_root.mkdir()
            (videos_root / "cached.mp4").write_bytes(b"old video")
            logs_dir = pipeline_root / "logs"
            logs_dir.mkdir()
            (logs_dir / "previous.log").write_text("keep", encoding="utf-8")

            with (
                patch.object(pipeline, "PIPELINE_ROOT", pipeline_root),
                patch.object(pipeline, "RECORDINGS_ROOT", recordings_root),
                patch.object(pipeline, "ZOHO_VIDEO_DIR", videos_root),
                patch.object(pipeline, "CATALOG_PATH", pipeline_root / "catalog.json"),
            ):
                result = pipeline._fresh_start_clearing_local_cache()

            self.assertFalse(valid_recording.exists())
            self.assertFalse(invalid_recording.exists())
            self.assertFalse(local_recording.exists())
            self.assertFalse(videos_root.exists())
            self.assertFalse((pipeline_root / "catalog.json").exists())
            self.assertFalse(logs_dir.exists())

        self.assertEqual(result["removed_items"], 6)

    def test_full_refresh_clears_only_current_zoho_caches(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            pipeline_root = root / "pipeline"
            recordings_root = pipeline_root / "recordings"
            videos_root = pipeline_root / "videos"
            catalog_path = pipeline_root / "catalog.json"
            video_paths = {
                "zoho-1": videos_root / "zoho-1.mp4",
                "zoho-2": videos_root / "zoho-2.mp4",
            }
            for recording_id in ("zoho-1", "zoho-2", "local_manual"):
                directory = recordings_root / recording_id
                directory.mkdir(parents=True)
                (directory / "manifest.json").write_text(
                    "{}",
                    encoding="utf-8",
                )
            videos_root.mkdir(parents=True)
            for path in video_paths.values():
                path.write_bytes(b"old video")
            local_video = videos_root / "unrelated.mp4"
            local_video.write_bytes(b"keep")
            catalog_path.parent.mkdir(parents=True, exist_ok=True)
            catalog_path.write_text(
                json.dumps({
                    "recordings": {
                        "zoho-1": {"status": "processed"},
                        "zoho-2": {"status": "processed"},
                        "local_manual": {"status": "processed"},
                    },
                }),
                encoding="utf-8",
            )

            with (
                patch.object(pipeline, "PIPELINE_ROOT", pipeline_root),
                patch.object(pipeline, "RECORDINGS_ROOT", recordings_root),
                patch.object(pipeline, "ZOHO_VIDEO_DIR", videos_root),
                patch.object(pipeline, "CATALOG_PATH", catalog_path),
                patch.object(
                    pipeline,
                    "zoho_video_path",
                    side_effect=lambda recording_id: video_paths[recording_id],
                ),
                patch(
                    "postgresql_store.mark_meetings_pending",
                    return_value=2,
                ) as mark_pending,
            ):
                result = pipeline._reset_zoho_recording_artifacts(
                    ["zoho-1", "zoho-2"],
                )

            self.assertFalse((recordings_root / "zoho-1").exists())
            self.assertFalse((recordings_root / "zoho-2").exists())
            self.assertTrue((recordings_root / "local_manual").is_dir())
            self.assertFalse(video_paths["zoho-1"].exists())
            self.assertFalse(video_paths["zoho-2"].exists())
            self.assertEqual(local_video.read_bytes(), b"keep")
            catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
            self.assertEqual(list(catalog["recordings"]), ["local_manual"])
            mark_pending.assert_called_once_with(["zoho-1", "zoho-2"])

        self.assertEqual(result["recording_directories"], 2)
        self.assertEqual(result["source_videos"], 2)
        self.assertEqual(result["database_rows_reset"], 2)

    def test_clear_recording_workspace_removes_only_selected_cache(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            recordings_root = Path(temporary_directory) / "recordings"
            target = recordings_root / "local_upload"
            unrelated = recordings_root / "another_upload"
            target.mkdir(parents=True)
            unrelated.mkdir()
            (target / "manifest.json").write_text("{}", encoding="utf-8")
            (unrelated / "manifest.json").write_text("keep", encoding="utf-8")

            with patch.object(pipeline, "RECORDINGS_ROOT", recordings_root):
                pipeline._clear_recording_workspace("local_upload")

            self.assertFalse(target.exists())
            self.assertTrue(unrelated.is_dir())
            self.assertEqual(
                (unrelated / "manifest.json").read_text(encoding="utf-8"),
                "keep",
            )

    def test_whisperx_access_violation_retries_without_diarization(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            script = root / "run_pipeline.py"
            audio = root / "audio.wav"
            output_dir = root / "recording"
            script.touch()
            audio.touch()
            output_dir.mkdir()
            calls = []

            def run_process(command, cwd, environment):
                calls.append(command)
                if len(calls) == 1:
                    raise subprocess.CalledProcessError(
                        3221225477,
                        command,
                    )
                transcript = (
                    output_dir
                    / "_whisperx"
                    / "final_transcript.json"
                )
                transcript.parent.mkdir(parents=True, exist_ok=True)
                transcript.write_text(
                    json.dumps({
                        "speaker_ids": [],
                        "conversation": [{
                            "speaker_id": "SPEAKER_UNKNOWN",
                            "start": 0.0,
                            "end": 1.0,
                            "text": "Saved ASR words.",
                        }],
                        "processing": {"diarization": "disabled"},
                    }),
                    encoding="utf-8",
                )

            with (
                patch.object(pipeline, "WHISPERX_SCRIPT", script),
                patch.object(
                    pipeline,
                    "_run_logged_process",
                    side_effect=run_process,
                ),
                contextlib.redirect_stdout(io.StringIO()) as output,
            ):
                transcript_path = pipeline._run_whisperx(audio, output_dir)

            self.assertEqual(len(calls), 2)
            self.assertIn("--no-diarize", calls[1])
            self.assertTrue(pipeline._transcript_has_turns(transcript_path))
            self.assertIn("without speaker attribution", output.getvalue())

    def test_transcript_only_inputs_do_not_assign_speaker_names(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source = root / "final_transcript.json"
            output_dir = root / "fallback"
            source.write_text(
                json.dumps({
                    "processing": {"diarization": "disabled"},
                    "conversation": [{
                        "turn_id": "TURN_0001",
                        "speaker_id": "SPEAKER_UNKNOWN",
                        "start": 0.0,
                        "end": 1.0,
                        "text": "First sentence.",
                    }, {
                        "turn_id": "TURN_0002",
                        "speaker_id": "SPEAKER_UNKNOWN",
                        "start": 2.0,
                        "end": 3.0,
                        "text": "Second sentence.",
                    }],
                }),
                encoding="utf-8",
            )

            named_path = pipeline._write_transcript_only_hybrid_inputs(
                source,
                output_dir,
            )
            diarization = json.loads(
                (output_dir / "diarization.json").read_text(encoding="utf-8")
            )
            named = json.loads(named_path.read_text(encoding="utf-8"))
            aligned = pipeline._aligned_named_turns(diarization, named)

        self.assertEqual(len(aligned), 2)
        self.assertNotEqual(aligned[0]["speaker_id"], aligned[1]["speaker_id"])
        self.assertEqual([turn["speaker_name"] for turn in aligned], [[], []])

    def test_hybrid_runner_receives_requested_source_window(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            script = root / "run_pipeline.py"
            python = root / "python.exe"
            video = root / "meeting.mp4"
            transcript = root / "diarization.json"
            output_dir = root / "hybrid_output"
            for path in (script, python, video, transcript):
                path.touch()

            def run_process(command, cwd):
                output_dir.mkdir()
                (output_dir / "diarization_named.json").touch()

            with (
                patch.object(pipeline, "HYBRID_SCRIPT", script),
                patch.object(pipeline, "HYBRID_PYTHON", python),
                patch.object(pipeline, "_run_logged_process", side_effect=run_process) as run,
            ):
                pipeline._run_hybrid(
                    video,
                    transcript,
                    output_dir,
                    start_seconds=45.5,
                    duration_seconds=120,
                )

        command = run.call_args.args[0]
        self.assertIn("--start-seconds", command)
        self.assertEqual(command[command.index("--start-seconds") + 1], "45.500")
        self.assertIn("--duration-seconds", command)
        self.assertEqual(
            command[command.index("--duration-seconds") + 1],
            "120.000",
        )

    def test_selects_speech_dense_window_with_multiple_speakers(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            transcript = Path(temporary_directory) / "whisperx.json"
            transcript.write_text(
                json.dumps({
                    "conversation": [{
                        "speaker_id": "SPEAKER_00",
                        "start": 200,
                        "end": 230,
                        "text": "one two three four five six seven eight nine ten",
                    }, {
                        "speaker_id": "SPEAKER_01",
                        "start": 240,
                        "end": 260,
                        "text": "one two three four five six",
                    }],
                }),
                encoding="utf-8",
            )

            selected = _select_speech_window(transcript, 300, 120)

        self.assertEqual(selected["start_seconds"], 140)
        self.assertEqual(selected["duration_seconds"], 120)
        self.assertEqual(selected["estimated_word_count"], 16)
        self.assertEqual(selected["speaker_count"], 2)

    def test_window_transcript_keeps_timed_words_and_drops_unattributed_turns(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source = root / "whisperx.json"
            output = root / "window.json"
            source.write_text(
                json.dumps({
                    "speaker_ids": ["SPEAKER_00", "SPEAKER_01"],
                    "conversation": [{
                        "speaker_id": "SPEAKER_00",
                        "start": 8,
                        "end": 12,
                        "text": "before inside",
                        "words": [
                            {"text": "before", "start": 8, "end": 9},
                            {"text": "inside", "start": 10.2, "end": 10.6},
                        ],
                    }, {
                        "start": 12,
                        "end": 15,
                        "text": "unattributed speech",
                    }, {
                        "speaker_id": "SPEAKER_01",
                        "start": 11,
                        "end": 13,
                        "text": "contained turn",
                    }, {
                        "speaker_id": "SPEAKER_00",
                        "start": 14,
                        "end": 16,
                        "text": "turn without word timings",
                        "words": [],
                    }],
                }),
                encoding="utf-8",
            )

            result = _write_window_transcript(source, output, 10, 10)
            data = json.loads(output.read_text(encoding="utf-8"))

        self.assertEqual(result["dropped_unattributed_turns"], 1)
        self.assertEqual(data["speaker_ids"], ["SPEAKER_00", "SPEAKER_01"])
        self.assertEqual(data["conversation"][0]["text"], "inside")
        self.assertEqual(data["conversation"][0]["start"], 10.2)
        self.assertEqual(len(data["conversation"]), 3)

    def test_local_video_is_used_without_a_second_pipeline_copy(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source = root / "short.mp4"
            source.write_bytes(b"fresh video input")
            output_dir = root / "recordings" / "local_short"

            with patch.object(
                pipeline,
                "_store_source_video_in_r2",
                return_value={"bucket": "test", "key": "video"},
            ) as store_source:
                result = pipeline._ensure_video(
                    {"id": "local_short"},
                    "local_short",
                    output_dir,
                    "",
                    source_video=source,
                )
            self.assertEqual(result, source)
            self.assertEqual(result.read_bytes(), b"fresh video input")
            self.assertFalse((output_dir / "original.mp4").exists())
            store_source.assert_called_once()

    def test_completed_terminal_recording_deletes_its_r2_source_video(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            video = root / "temporary-source.mp4"
            video.write_bytes(b"source")
            with (
                patch.object(pipeline, "RECORDINGS_ROOT", root / "recordings"),
                patch.object(pipeline, "PIPELINE_ROOT", root / "pipeline"),
                patch.object(pipeline, "CATALOG_PATH", root / "pipeline" / "catalog.json"),
                patch.object(pipeline, "_ensure_video", return_value=video),
                patch.object(pipeline, "_meeting_state", side_effect=[
                    (None, {}),
                    ("skipped_no_audio", {}),
                ]),
                patch.object(
                    pipeline,
                    "_delete_completed_source_video",
                    return_value=True,
                ) as delete_source,
                patch.object(pipeline, "get_ffmpeg_bin", return_value=root),
                patch.object(pipeline, "_video_has_audio_stream", return_value=False),
            ):
                result = process_recording({"id": "silent-cleanup"}, "token")

        self.assertEqual(result["status"], "skipped_no_audio")
        delete_source.assert_called_once_with("silent-cleanup")

    def test_manual_job_preserves_failed_source_for_durable_retry(self):
        self.assertFalse(
            pipeline._should_cleanup_attempt_source_video(
                "failed",
                preserve_source_on_failure=True,
            )
        )
        self.assertTrue(
            pipeline._should_cleanup_attempt_source_video(
                "processed",
                preserve_source_on_failure=True,
            )
        )
        self.assertTrue(
            pipeline._should_cleanup_attempt_source_video(
                "failed",
                preserve_source_on_failure=False,
            )
        )

    def test_terminal_zoho_inventory_retries_pending_r2_source_cleanup(self):
        recordings = [{"id": "processed-1", "duration": 120}]
        with (
            patch.object(pipeline, "get_access_token", return_value="token"),
            patch.object(pipeline, "get_recordings", return_value=({}, recordings)),
            patch.object(
                pipeline,
                "_meeting_state",
                return_value=(
                    "processed",
                    {"_r2_object_key": "meetings/processed-1/original.mp4"},
                ),
            ),
            patch.object(
                pipeline,
                "_delete_completed_source_video",
                return_value=True,
            ) as delete_source,
            patch.object(pipeline, "process_recording") as process,
        ):
            result = pipeline.process_pending_recordings("all")

        self.assertEqual(result, [])
        delete_source.assert_called_once_with("processed-1")
        process.assert_not_called()

    def test_r2_source_cleanup_failure_is_reported_for_retry(self):
        output = io.StringIO()
        with (
            patch(
                "r2_store.delete_meeting_video",
                side_effect=RuntimeError("R2 unavailable"),
            ),
            patch("postgresql_store.mark_meeting_source_video_cleanup_pending") as mark_pending,
            patch.object(pipeline, "_persist_pipeline_event") as persist_event,
            contextlib.redirect_stdout(output),
        ):
            deleted = pipeline._delete_completed_source_video("meeting-1")

        self.assertFalse(deleted)
        mark_pending.assert_called_once()
        persist_event.assert_called_once()
        self.assertIn("will be retried during the next inventory cycle", output.getvalue())

    def test_r2_source_cleanup_clears_the_database_pointer(self):
        output = io.StringIO()
        with (
            patch("r2_store.delete_meeting_video") as delete_video,
            patch("postgresql_store.clear_meeting_source_video") as clear_source,
            contextlib.redirect_stdout(output),
        ):
            deleted = pipeline._delete_completed_source_video("meeting-1")

        self.assertTrue(deleted)
        delete_video.assert_called_once_with("meeting-1")
        clear_source.assert_called_once_with("meeting-1")
        self.assertIn("Deleted temporary source video", output.getvalue())
        self.assertNotIn("generated artifacts remain", output.getvalue())

    def test_existing_r2_video_is_used_before_zoho_download(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory) / "recordings" / "recording-r2"

            def restore(_recording_id, destination):
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(b"stored in r2")
                return {
                    "bucket": "test-bucket",
                    "key": "meetings/recording-r2/original.mp4",
                    "bytes": len(b"stored in r2"),
                }

            with (
                patch.object(
                    pipeline,
                    "_restore_source_video_from_r2",
                    side_effect=restore,
                ),
                patch.object(
                    urllib_downloader,
                    "download_recording",
                ) as zoho_download,
            ):
                result = pipeline._ensure_video(
                    {"id": "recording-r2"},
                    "recording-r2",
                    output_dir,
                    "token",
                    reuse_r2=True,
                )

            self.assertEqual(result.read_bytes(), b"stored in r2")
            zoho_download.assert_not_called()

    def test_zoho_download_uses_urllib_transport_first(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory) / "recordings" / "recording-1"
            video_path = output_dir / "original.mp4"
            source_order = []

            def download(recording, token, destination):
                source_order.append("zoho")
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(b"downloaded mp4")
                return {
                    "bytes": destination.stat().st_size,
                    "ranges": 1,
                    "transport": "urllib",
                }

            def read_back_from_r2(_recording_id, destination):
                source_order.append("r2")
                destination.write_bytes(b"downloaded mp4")
                return {
                    "bucket": "test",
                    "key": "meetings/recording-1/original.mp4",
                    "bytes": len(b"downloaded mp4"),
                }

            with (
                patch.object(
                    urllib_downloader,
                    "download_recording",
                    side_effect=download,
                ) as urllib_download,
                patch.object(
                    pipeline,
                    "_restore_source_video_from_r2",
                    side_effect=read_back_from_r2,
                ) as read_back,
                patch.object(
                    pipeline,
                    "_store_source_video_in_r2",
                    return_value={"bucket": "test", "key": "video"},
                ),
                patch(
                    "scripts.download_zoho_recording.download_one_recording"
                ) as save_metadata,
            ):
                result = pipeline._ensure_video(
                    {"id": "recording-1"},
                    "recording-1",
                    output_dir,
                    "token",
                )

            self.assertEqual(result, video_path)
            self.assertEqual(video_path.read_bytes(), b"downloaded mp4")
            urllib_download.assert_called_once()
            read_back.assert_called_once()
            self.assertEqual(source_order, ["zoho", "r2"])
            self.assertEqual(
                save_metadata.call_args.kwargs["video_result"]["size_bytes"],
                len(b"downloaded mp4"),
            )

    def test_zoho_download_failure_is_deferred_instead_of_waiting_forever(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory) / "recordings" / "recording-2"

            with (
                patch.object(
                    urllib_downloader,
                    "download_recording",
                    side_effect=RuntimeError("gateway range failed"),
                ),
                patch.object(
                    pipeline,
                    "_restore_source_video_from_r2",
                    return_value=None,
                ),
                self.assertRaisesRegex(
                    pipeline.VideoDownloadError,
                    "gateway range failed",
                ),
            ):
                pipeline._ensure_video(
                    {"id": "recording-2"},
                    "recording-2",
                    output_dir,
                    "token",
                )

    def test_retryable_urllib_http_failure_skips_full_stream_fallback(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory) / "recordings" / "recording-3"

            with (
                patch.object(
                    urllib_downloader,
                    "download_recording",
                    side_effect=urllib_downloader.RetryableDownloadError(502, 0),
                ),
                patch.object(
                    pipeline,
                    "_restore_source_video_from_r2",
                    return_value=None,
                ),
                patch(
                    "scripts.download_zoho_recording.download_one_recording"
                ) as full_stream_fallback,
                self.assertRaisesRegex(
                    pipeline.VideoDownloadError,
                    "HTTP 502",
                ),
            ):
                pipeline._ensure_video(
                    {"id": "recording-3"},
                    "recording-3",
                    output_dir,
                    "token",
                )

            full_stream_fallback.assert_not_called()


    def test_rejects_named_turns_that_do_not_match_diarization(self):
        diarization = {"turns": [{
            "speaker_id": "SPEAKER_00",
            "start": 1.0,
            "end": 2.0,
            "text": "hello",
        }]}
        named = [{
            "start": 1.0,
            "end": 2.0,
            "speaker_name": ["Alice"],
            "text": "different words",
        }]

        with self.assertRaisesRegex(ValueError, "does not match"):
            _aligned_named_turns(diarization, named)

    def test_search_passages_use_names_without_speaker_ids(self):
        turns = [{
            "turn_id": "TURN_1",
            "speaker_id": "SPEAKER_00",
            "speaker_name": "Alice Example",
            "start": 0.0,
            "end": 2.0,
            "text": "A searchable sentence.",
            "overlap": False,
        }, {
            "turn_id": "TURN_2",
            "speaker_id": "SPEAKER_01",
            "speaker_name": "Unknown",
            "start": 3.0,
            "end": 4.0,
            "text": "Another searchable sentence.",
            "overlap": False,
        }, {
            "turn_id": "TURN_3",
            "speaker_id": "SPEAKER_02",
            "speaker_name": ["Alice Example", "Bob Jones"],
            "start": 5.0,
            "end": 6.0,
            "text": "A turn with candidate speakers.",
            "overlap": False,
        }, {
            "turn_id": "TURN_4",
            "speaker_id": "SPEAKER_03",
            "speaker_name": "Speaker 2",
            "start": 7.0,
            "end": 8.0,
            "text": "A fallback speaker's sentence.",
            "overlap": False,
        }, {
            "turn_id": "TURN_5",
            "speaker_id": "SPEAKER_04",
            "speaker_name": "A",
            "start": 9.0,
            "end": 10.0,
            "text": "Another placeholder speaker's sentence.",
            "overlap": False,
        }]
        with tempfile.TemporaryDirectory() as temporary_directory:
            source = Path(temporary_directory) / "named.json"
            output = Path(temporary_directory) / "passages.json"
            source.write_text("[]", encoding="utf-8")
            write_searchable_passages(
                turns,
                output,
                "recording-1",
                "Example meeting",
                source,
            )
            data = json.loads(output.read_text(encoding="utf-8"))

        self.assertEqual(data["total_source_turns"], 5)
        self.assertEqual(
            data["passages"][0]["speaker_names"],
            ["Alice Example", "Bob Jones"],
        )
        self.assertIn("Alice Example: A searchable sentence.", data["passages"][0]["text"])
        self.assertIn("Another searchable sentence.", data["passages"][0]["text"])
        self.assertNotIn("Unknown:", data["passages"][0]["text"])
        self.assertIn(
            "Possible speakers (Alice Example, Bob Jones): "
            "A turn with candidate speakers.",
            data["passages"][0]["text"],
        )
        self.assertIn("A fallback speaker's sentence.", data["passages"][0]["text"])
        self.assertNotIn("Speaker 2:", data["passages"][0]["text"])
        self.assertIn("Another placeholder speaker's sentence.", data["passages"][0]["text"])
        self.assertNotIn("A:", data["passages"][0]["text"])
        serialized = json.dumps(data)
        self.assertNotIn("speaker_id", serialized)
        self.assertNotIn("SPEAKER_00", serialized)
        self.assertNotIn("SPEAKER_01", serialized)
        self.assertNotIn("SPEAKER_02", serialized)

    def test_aligned_named_turns_keep_names_and_leave_unknown_speakers_unlabeled(self):
        diarization = {
            "turns": [{
                "turn_id": "TURN_1",
                "speaker_id": "SPEAKER_00",
                "start": 0.0,
                "end": 2.0,
                "text": "ambiguous",
            }, {
                "turn_id": "TURN_2",
                "speaker_id": "SPEAKER_01",
                "start": 3.0,
                "end": 4.0,
                "text": "no active mic",
            }, {
                "turn_id": "TURN_3",
                "speaker_id": "SPEAKER_01",
                "start": 4.0,
                "end": 4.5,
                "text": "still no active mic",
            }, {
                "turn_id": "TURN_4",
                "speaker_id": "SPEAKER_02",
                "start": 5.0,
                "end": 6.0,
                "text": "single name",
            }, {
                "turn_id": "TURN_5",
                "speaker_id": "SPEAKER_02",
                "start": 7.0,
                "end": 8.0,
                "text": "known speaker again",
            }]
        }
        named = [{
            "start": 0.0,
            "end": 2.0,
            "speaker_name": ["Alice Example", "Bob Jones"],
            "text": "ambiguous",
        }, {
            "start": 3.0,
            "end": 4.0,
            "speaker_name": [],
            "text": "no active mic",
        }, {
            "start": 4.0,
            "end": 4.5,
            "speaker_name": [],
            "text": "still no active mic",
        }, {
            "start": 5.0,
            "end": 6.0,
            "speaker_name": ["Carol White"],
            "text": "single name",
        }, {
            "start": 7.0,
            "end": 8.0,
            "speaker_name": [],
            "text": "known speaker again",
        }]

        aligned = _aligned_named_turns(diarization, named)

        self.assertEqual(
            [turn["speaker_name"] for turn in aligned],
            [
                ["Alice Example", "Bob Jones"],
                [],
                [],
                "Carol White",
                "Carol White",
            ],
        )

    def test_video_without_audio_stream_skips_whisperx_and_hybrid(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            video = root / "original.mp4"
            video.touch()
            with (
                patch.object(pipeline, "RECORDINGS_ROOT", root / "recordings"),
                patch.object(pipeline, "PIPELINE_ROOT", root / "pipeline"),
                patch.object(pipeline, "CATALOG_PATH", root / "pipeline" / "catalog.json"),
                patch.object(pipeline, "_ensure_video", return_value=video),
                patch.object(pipeline, "get_ffmpeg_bin", return_value=root),
                patch.object(pipeline, "_video_has_audio_stream", return_value=False),
                patch.object(pipeline, "_extract_audio") as extract_audio,
                patch.object(pipeline, "_run_whisperx") as run_whisperx,
                patch.object(pipeline, "_run_hybrid") as run_hybrid,
            ):
                result = process_recording({"id": "silent-1"}, "token")

        self.assertEqual(result["status"], "skipped_no_audio")
        extract_audio.assert_not_called()
        run_whisperx.assert_not_called()
        run_hybrid.assert_not_called()

    def test_quiet_audio_skips_whisperx_and_hybrid(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            video = root / "original.mp4"
            audio = root / "audio.wav"
            video.touch()
            with (
                patch.object(pipeline, "RECORDINGS_ROOT", root / "recordings"),
                patch.object(pipeline, "PIPELINE_ROOT", root / "pipeline"),
                patch.object(pipeline, "CATALOG_PATH", root / "pipeline" / "catalog.json"),
                patch.object(pipeline, "_ensure_video", return_value=video),
                patch.object(pipeline, "get_ffmpeg_bin", return_value=root),
                patch.object(pipeline, "_video_has_audio_stream", return_value=True),
                patch.object(pipeline, "_extract_audio", return_value=audio),
                patch.object(pipeline, "_audio_contains_signal", return_value=False),
                patch.object(pipeline, "_run_whisperx") as run_whisperx,
                patch.object(pipeline, "_run_hybrid") as run_hybrid,
            ):
                result = process_recording({"id": "quiet-1"}, "token")

        self.assertEqual(result["status"], "skipped_no_audio")
        run_whisperx.assert_not_called()
        run_hybrid.assert_not_called()

    def test_whisperx_no_speech_skips_hybrid(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            video = root / "original.mp4"
            audio = root / "audio.wav"
            video.touch()
            with (
                patch.object(pipeline, "RECORDINGS_ROOT", root / "recordings"),
                patch.object(pipeline, "PIPELINE_ROOT", root / "pipeline"),
                patch.object(pipeline, "CATALOG_PATH", root / "pipeline" / "catalog.json"),
                patch.object(pipeline, "_ensure_video", return_value=video),
                patch.object(pipeline, "get_ffmpeg_bin", return_value=root),
                patch.object(pipeline, "_video_has_audio_stream", return_value=True),
                patch.object(pipeline, "_extract_audio", return_value=audio),
                patch.object(pipeline, "_audio_contains_signal", return_value=True),
                patch.object(
                    pipeline,
                    "_run_whisperx",
                    side_effect=NoSpeechDetected("No speech found."),
                ),
                patch.object(pipeline, "_run_hybrid") as run_hybrid,
            ):
                result = process_recording({"id": "no-speech-1"}, "token")

        self.assertEqual(result["status"], "skipped_no_speech")
        run_hybrid.assert_not_called()

    def test_transcript_without_diarized_speakers_skips_hybrid_and_indexing(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            video = root / "original.mp4"
            audio = root / "audio.wav"
            transcript = root / "final_transcript.json"
            video.touch()
            audio.touch()
            transcript.write_text(
                json.dumps({
                    "speaker_ids": [],
                    "conversation": [{"text": "one uncertain word"}],
                    "validation": {"speaker_count": 0},
                }),
                encoding="utf-8",
            )

            with (
                patch.object(pipeline, "RECORDINGS_ROOT", root / "recordings"),
                patch.object(pipeline, "PIPELINE_ROOT", root / "pipeline"),
                patch.object(pipeline, "CATALOG_PATH", root / "pipeline" / "catalog.json"),
                patch.object(pipeline, "_ensure_video", return_value=video),
                patch.object(pipeline, "get_ffmpeg_bin", return_value=root),
                patch.object(pipeline, "_video_has_audio_stream", return_value=True),
                patch.object(pipeline, "_extract_audio", return_value=audio),
                patch.object(pipeline, "_audio_contains_signal", return_value=True),
                patch.object(pipeline, "_run_whisperx", return_value=transcript),
                patch.object(pipeline, "_run_hybrid") as run_hybrid,
                patch("auto_main.vectorize_searchable_passages") as vectorizer,
                patch.object(
                    pipeline,
                    "_save_manifest",
                    wraps=pipeline._save_manifest,
                ) as save_manifest,
            ):
                result = process_recording({"id": "no-speakers-1"}, "token")

            manifest = save_manifest.call_args.args[1]

        self.assertEqual(result["status"], "skipped_no_speakers")
        self.assertEqual(manifest["stages"]["whisperx"]["status"], "completed")
        self.assertEqual(manifest["stages"]["hybrid"]["status"], "skipped")
        self.assertEqual(
            manifest["stages"]["index_and_embeddings"]["status"],
            "skipped",
        )
        run_hybrid.assert_not_called()
        vectorizer.assert_not_called()

    def test_transcript_only_fallback_indexes_without_running_identity_stage(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            video = root / "original.mp4"
            audio = root / "audio.wav"
            transcript = root / "final_transcript.json"
            video.write_bytes(b"mp4-test-data")
            audio.touch()
            transcript.write_text(
                json.dumps({
                    "speaker_ids": [],
                    "conversation": [{
                        "turn_id": "TURN_0001",
                        "speaker_id": "SPEAKER_UNKNOWN",
                        "start": 0.0,
                        "end": 2.0,
                        "text": "A transcript without attribution.",
                    }],
                    "processing": {"diarization": "disabled"},
                }),
                encoding="utf-8",
            )
            indexed = {}

            def vectorize(searchable_path, embeddings_dir, recording_id):
                passages = json.loads(
                    searchable_path.read_text(encoding="utf-8")
                )
                indexed["passage_text"] = passages["passages"][0]["text"]
                clean_transcript = json.loads(
                    Path(passages["source_transcript"]).read_text(
                        encoding="utf-8"
                    )
                )
                indexed["clean_transcript"] = clean_transcript
                embeddings_dir.mkdir(parents=True, exist_ok=True)
                metadata = embeddings_dir / "embedding_metadata.json"
                metadata.write_text('{"passages": []}', encoding="utf-8")
                (embeddings_dir / "embeddings.npy").write_bytes(b"test")
                return metadata

            persistence_result = {
                "video_storage": "r2",
                "r2_bucket": "meeting-videos",
                "r2_object_key": "meetings/transcript-only/original.mp4",
                "r2_artifacts": {},
                "segment_count": 1,
            }
            with (
                patch.object(pipeline, "RECORDINGS_ROOT", root / "recordings"),
                patch.object(pipeline, "PIPELINE_ROOT", root / "pipeline"),
                patch.object(
                    pipeline,
                    "CATALOG_PATH",
                    root / "pipeline" / "catalog.json",
                ),
                patch.object(pipeline, "HYBRID_OUTPUT_ROOT", root / "hybrid"),
                patch.object(pipeline, "_ensure_video", return_value=video),
                patch.object(pipeline, "get_ffmpeg_bin", return_value=root),
                patch.object(pipeline, "_video_has_audio_stream", return_value=True),
                patch.object(pipeline, "_extract_audio", return_value=audio),
                patch.object(pipeline, "_audio_contains_signal", return_value=True),
                patch.object(pipeline, "_run_whisperx", return_value=transcript),
                patch.object(pipeline, "_run_hybrid") as run_hybrid,
                patch(
                    "auto_main.vectorize_searchable_passages",
                    side_effect=vectorize,
                ) as vectorizer,
                patch(
                    "pipeline_persistence.persist_processed_recording",
                    return_value=persistence_result,
                ),
                patch.object(
                    pipeline,
                    "_save_manifest",
                    wraps=pipeline._save_manifest,
                ) as save_manifest,
                contextlib.redirect_stdout(io.StringIO()),
            ):
                result = process_recording(
                    {"id": "transcript-only"},
                    "token",
                )

            manifest = save_manifest.call_args.args[1]

        self.assertEqual(result["status"], "processed")
        self.assertEqual(manifest["stages"]["hybrid"]["status"], "skipped")
        self.assertEqual(indexed["passage_text"], "A transcript without attribution.")
        self.assertNotIn("speaker_id", indexed["clean_transcript"][0])
        self.assertEqual(indexed["clean_transcript"][0]["speaker_name"], [])
        run_hybrid.assert_not_called()
        vectorizer.assert_called_once()

    def test_diarization_only_stops_before_hybrid_and_embeddings(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            video = root / "original.mp4"
            audio = root / "audio.wav"
            transcript = root / "final_transcript.json"
            video.touch()
            audio.touch()
            transcript.write_text(
                json.dumps({
                    "speaker_ids": ["SPEAKER_00"],
                    "conversation": [{
                        "speaker_id": "SPEAKER_00",
                        "text": "A searchable sentence.",
                    }],
                    "validation": {"speaker_count": 1},
                }),
                encoding="utf-8",
            )

            with (
                patch.object(pipeline, "RECORDINGS_ROOT", root / "recordings"),
                patch.object(pipeline, "PIPELINE_ROOT", root / "pipeline"),
                patch.object(pipeline, "CATALOG_PATH", root / "pipeline" / "catalog.json"),
                patch.object(pipeline, "_ensure_video", return_value=video),
                patch.object(pipeline, "get_ffmpeg_bin", return_value=root),
                patch.object(pipeline, "_video_has_audio_stream", return_value=True),
                patch.object(pipeline, "_extract_audio", return_value=audio),
                patch.object(pipeline, "_audio_contains_signal", return_value=True),
                patch.object(pipeline, "_run_whisperx", return_value=transcript),
                patch.object(pipeline, "_run_hybrid") as run_hybrid,
                patch("auto_main.vectorize_searchable_passages") as vectorizer,
                patch.object(
                    pipeline,
                    "_save_manifest",
                    wraps=pipeline._save_manifest,
                ) as save_manifest,
            ):
                result = process_recording(
                    {"id": "diarization-only-1"},
                    "token",
                    diarization_only=True,
                )

            manifest = save_manifest.call_args.args[1]

        self.assertEqual(result["status"], "diarization_ready")
        self.assertEqual(manifest["stages"]["hybrid"]["status"], "not_run")
        self.assertEqual(
            manifest["stages"]["index_and_embeddings"]["status"],
            "not_run",
        )
        run_hybrid.assert_not_called()
        vectorizer.assert_not_called()

    def test_speech_recording_runs_hybrid_then_indexes_named_json(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            video = root / "original.mp4"
            audio = root / "audio.wav"
            whisperx_json = root / "final_transcript.json"
            video.write_bytes(b"mp4-test-data")
            audio.touch()
            whisperx_json.write_text(
                json.dumps({
                    "speaker_ids": ["SPEAKER_00"],
                    "conversation": [{
                        "speaker_id": "SPEAKER_00",
                        "text": "A searchable sentence.",
                    }],
                    "validation": {"speaker_count": 1},
                }),
                encoding="utf-8",
            )

            def run_hybrid(video_path, diarization_path, output_dir):
                output_dir.mkdir(parents=True)
                turns = [{
                    "turn_id": "TURN_1",
                    "speaker_id": "SPEAKER_00",
                    "start": 0.0,
                    "end": 2.0,
                    "text": "A searchable sentence.",
                }]
                pipeline._write_json(
                    output_dir / "diarization.json",
                    {"turns": turns},
                )
                named_path = output_dir / "diarization_named.json"
                pipeline._write_json(named_path, [{
                    "speaker_id": "SPEAKER_00",
                    "start": 0.0,
                    "end": 2.0,
                    "speaker_name": ["Alice Example", "Bob Jones"],
                    "text": "A searchable sentence.",
                }])
                return named_path

            def vectorize(searchable_path, embeddings_dir, recording_id):
                data = json.loads(searchable_path.read_text(encoding="utf-8"))
                self.assertIn(
                    "Possible speakers (Alice Example, Bob Jones)",
                    data["passages"][0]["text"],
                )
                embeddings_dir.mkdir(parents=True, exist_ok=True)
                metadata = embeddings_dir / "embedding_metadata.json"
                metadata.write_text('{"passages": []}', encoding="utf-8")
                (embeddings_dir / "embeddings.npy").write_bytes(b"test")
                return metadata

            indexed_outputs = {}
            persistence_result = {
                "video_storage": "r2",
                "r2_bucket": "meeting-videos",
                "r2_object_key": "meetings/speech-1/original.mp4",
                "r2_artifacts": {},
                "segment_count": 1,
            }
            original_index_result = pipeline._index_result

            def index_result(*args, **kwargs):
                paths = original_index_result(*args, **kwargs)
                indexed_outputs["final_json"] = Path(
                    paths["final_json_path"]
                ).read_text(encoding="utf-8")
                indexed_outputs["embedding_exists"] = Path(
                    paths["embeddings_path"]
                ).is_file()
                return paths

            with (
                patch.object(pipeline, "RECORDINGS_ROOT", root / "recordings"),
                patch.object(pipeline, "PIPELINE_ROOT", root / "pipeline"),
                patch.object(pipeline, "CATALOG_PATH", root / "pipeline" / "catalog.json"),
                patch.object(pipeline, "HYBRID_OUTPUT_ROOT", root / "hybrid"),
                patch.object(pipeline, "_ensure_video", return_value=video),
                patch.object(pipeline, "get_ffmpeg_bin", return_value=root),
                patch.object(pipeline, "_video_has_audio_stream", return_value=True),
                patch.object(pipeline, "_extract_audio", return_value=audio),
                patch.object(pipeline, "_audio_contains_signal", return_value=True),
                patch.object(pipeline, "_run_whisperx", return_value=whisperx_json),
                patch.object(
                    pipeline,
                    "_run_hybrid",
                    side_effect=run_hybrid,
                ) as hybrid_runner,
                patch(
                    "auto_main.vectorize_searchable_passages",
                    side_effect=vectorize,
                ) as vectorizer,
                patch(
                    "pipeline_persistence.persist_processed_recording",
                    return_value=persistence_result,
                ),
                patch.object(
                    pipeline,
                    "_index_result",
                    side_effect=index_result,
                ) as indexer,
                contextlib.redirect_stdout(io.StringIO()) as output,
            ):
                result = process_recording({"id": "speech-1"}, "token")

            self.assertEqual(result["status"], "processed")
            self.assertEqual(result["r2_object_key"], "meetings/speech-1/original.mp4")
            self.assertEqual(hybrid_runner.call_count, 1)
            self.assertEqual(vectorizer.call_count, 1)
            self.assertEqual(indexer.call_count, 1)
            self.assertFalse((root / "recordings" / "speech-1").exists())
            self.assertEqual(result.get("output_dir"), None)
            final_json = indexed_outputs["final_json"]
            self.assertNotIn("speaker_id", final_json)
            self.assertNotIn("SPEAKER_00", final_json)
            self.assertEqual(
                json.loads(final_json)[0]["speaker_name"],
                ["Alice Example", "Bob Jones"],
            )
            self.assertTrue(indexed_outputs["embedding_exists"])
            self.assertFalse((root / "pipeline" / "catalog.json").exists())
            self.assertIn("[READY FOR CHAT]", output.getvalue())

    def test_two_minute_window_runs_identity_and_can_continue_to_full_video(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            video = root / "original.mp4"
            audio = root / "audio.wav"
            whisperx_json = root / "final_transcript.json"
            video.touch()
            audio.touch()
            whisperx_json.write_text(
                json.dumps({
                    "speaker_ids": ["SPEAKER_00", "SPEAKER_01"],
                    "conversation": [{
                        "speaker_id": "SPEAKER_00",
                        "start": 20,
                        "end": 30,
                        "text": "A searchable sentence.",
                    }, {
                        "speaker_id": "SPEAKER_01",
                        "start": 40,
                        "end": 50,
                        "text": "A second searchable sentence.",
                    }],
                    "validation": {"speaker_count": 2},
                }),
                encoding="utf-8",
            )

            hybrid_windows = []

            def run_hybrid(
                video_path,
                diarization_path,
                output_dir,
                start_seconds=None,
                duration_seconds=None,
            ):
                hybrid_windows.append((start_seconds, duration_seconds))
                output_dir.mkdir(parents=True)
                turns = [{
                    "turn_id": "TURN_1",
                    "speaker_id": "SPEAKER_00",
                    "start": 0.0,
                    "end": 2.0,
                    "text": "A searchable sentence.",
                }]
                pipeline._write_json(
                    output_dir / "diarization.json",
                    {"turns": turns},
                )
                named_path = output_dir / "diarization_named.json"
                pipeline._write_json(named_path, [{
                    "speaker_id": "SPEAKER_00",
                    "start": 0.0,
                    "end": 2.0,
                    "speaker_name": ["Alice Example"],
                    "text": "A searchable sentence.",
                }])
                return named_path

            def vectorize(searchable_path, embeddings_dir, recording_id):
                embeddings_dir.mkdir(parents=True, exist_ok=True)
                metadata = embeddings_dir / "embedding_metadata.json"
                metadata.write_text('{"passages": []}', encoding="utf-8")
                (embeddings_dir / "embeddings.npy").write_bytes(b"test")
                return metadata

            with (
                patch.object(pipeline, "RECORDINGS_ROOT", root / "recordings"),
                patch.object(pipeline, "PIPELINE_ROOT", root / "pipeline"),
                patch.object(pipeline, "CATALOG_PATH", root / "pipeline" / "catalog.json"),
                patch.object(pipeline, "HYBRID_OUTPUT_ROOT", root / "hybrid"),
                patch.object(pipeline, "_ensure_video", return_value=video),
                patch.object(pipeline, "get_ffmpeg_bin", return_value=root),
                patch.object(pipeline, "_video_has_audio_stream", return_value=True),
                patch.object(pipeline, "_extract_audio", return_value=audio),
                patch.object(pipeline, "_audio_contains_signal", return_value=True),
                patch.object(pipeline, "_audio_duration_seconds", return_value=120),
                patch.object(pipeline, "_run_whisperx", return_value=whisperx_json),
                patch.object(pipeline, "_run_hybrid", side_effect=run_hybrid),
                patch(
                    "auto_main.vectorize_searchable_passages",
                    side_effect=vectorize,
                ),
                patch.object(
                    pipeline,
                    "_save_manifest",
                    wraps=pipeline._save_manifest,
                ) as save_manifest,
            ):
                window_result = process_recording(
                    {
                        "id": "window-test-1",
                        "topic": "Validation Meeting",
                        "duration": 120000,
                    },
                    "token",
                    test_window_seconds=60,
                )
                full_result = process_recording(
                    {
                        "id": "window-test-1",
                        "topic": "Validation Meeting",
                        "duration": 120000,
                    },
                    "token",
                )
                manifests = [
                    call.args[1]
                    for call in save_manifest.call_args_list
                ]
                window_manifest = next(
                    manifest
                    for manifest in manifests
                    if manifest.get("status") == "window_tested"
                )
                full_manifest = next(
                    manifest
                    for manifest in manifests
                    if manifest.get("status") == "processed"
                )

            self.assertEqual(window_result["status"], "window_tested")
            self.assertEqual(hybrid_windows[0], (0.0, 60.0))
            self.assertEqual(full_result["status"], "processed")
            self.assertIsNone(hybrid_windows[1][0])
            self.assertIsNone(hybrid_windows[1][1])
            self.assertEqual(window_manifest["status"], "window_tested")
            self.assertEqual(window_manifest["window_test"]["start_seconds"], 0)
            self.assertEqual(full_manifest["status"], "processed")
            self.assertFalse((root / "recordings" / "window-test-1").exists())


class WatchModeTests(unittest.TestCase):
    def test_watch_processes_all_pending_zoho_recordings(self):
        with (
            patch.object(pipeline, "_run_watch_loop", return_value=0) as watch,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            result = pipeline._main(["--watch"])

        self.assertEqual(result, 0)
        run_cycle = watch.call_args.args[0]
        with (
            patch.object(
                pipeline,
                "process_pending_recordings",
                return_value=[],
            ) as process,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(run_cycle(), 0)
        self.assertEqual(process.call_args.args[0], "all")

    def test_watch_rejects_limited_or_single_recording_selection(self):
        for arguments in (
            ["--watch", "--limit", "3"],
            ["--watch", "--recording-id", "recording-1"],
        ):
            with self.subTest(arguments=arguments):
                with (
                    patch.object(pipeline, "_run_watch_loop") as watch,
                    contextlib.redirect_stderr(io.StringIO()),
                    self.assertRaises(SystemExit),
                ):
                    pipeline._main(arguments)
                watch.assert_not_called()

    def test_watch_waits_three_hours_after_each_completed_cycle(self):
        run_cycle = Mock(return_value=0)
        with (
            patch.object(
                pipeline.time,
                "sleep",
                side_effect=KeyboardInterrupt,
            ) as sleep,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            result = pipeline._run_watch_loop(run_cycle)

        self.assertEqual(result, 130)
        run_cycle.assert_called_once_with()
        sleep.assert_called_once_with(3 * 60 * 60)

    def test_parallel_inventory_monitor_runs_during_processing(self):
        inventory_checked = threading.Event()
        inventory_calls = []

        def check_inventory():
            inventory_calls.append(True)
            if len(inventory_calls) == 1:
                return {"existing-recording"}
            inventory_checked.set()
            return {"existing-recording", "new-recording"}

        def run_cycle():
            self.assertTrue(inventory_checked.wait(timeout=3))
            return 130

        with (
            patch.object(pipeline, "_persist_pipeline_event"),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            result = pipeline._run_watch_loop(
                run_cycle,
                poll_interval_seconds=1,
                inventory_checker=check_inventory,
            )

        self.assertEqual(result, 130)
        self.assertGreaterEqual(len(inventory_calls), 2)

    def test_watch_continues_after_inventory_cycle_error(self):
        run_cycle = Mock(
            side_effect=[RuntimeError("inventory unavailable"), 0]
        )
        with (
            patch.object(
                pipeline.time,
                "sleep",
                side_effect=[None, KeyboardInterrupt],
            ) as sleep,
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            result = pipeline._run_watch_loop(run_cycle)

        self.assertEqual(result, 130)
        self.assertEqual(run_cycle.call_count, 2)
        self.assertEqual(sleep.call_count, 2)


if __name__ == "__main__":
    unittest.main()
