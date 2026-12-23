import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from webcamONOFF import merge_evidence, run_pipeline, talknet_evidence


class HybridPipelineLauncherTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)
        self.project_root = self.root / "Zoho_ASD_Test"
        self.script_dir = self.project_root / "webcamONOFF"
        self.output_root = self.script_dir / "output"
        self.video_path = self.root / "sample meeting.mp4"
        self.video_path.write_bytes(b"test video")
        self.python_path = self.project_root / ".venv-talknet" / "Scripts" / "python.exe"
        self.python_path.parent.mkdir(parents=True)
        self.python_path.write_bytes(b"python")
        self.webcamoff_python = (
            self.project_root / "webcamoff" / ".venv" / "Scripts" / "python.exe"
        )
        self.webcamoff_python.parent.mkdir(parents=True)
        self.webcamoff_python.write_bytes(b"python")
        self.webcamoff_script = (
            self.project_root / "webcamoff" / "run_webcamoff_optimized.py"
        )
        self.webcamoff_script.parent.mkdir(parents=True, exist_ok=True)
        self.webcamoff_script.write_text("", encoding="utf-8")

        self.patches = [
            patch.object(run_pipeline, "PROJECT_ROOT", self.project_root),
            patch.object(run_pipeline, "PIPELINE_PYTHON", self.python_path),
            patch.object(run_pipeline, "WEBCAMOFF_DIR", self.webcamoff_script.parent),
            patch.object(run_pipeline, "WEBCAMOFF_PYTHON", self.webcamoff_python),
            patch.object(run_pipeline, "WEBCAMOFF_SCRIPT", self.webcamoff_script),
            patch.object(run_pipeline, "OUTPUT_ROOT", self.output_root),
        ]
        for item in self.patches:
            item.start()
            self.addCleanup(item.stop)

    def tearDown(self):
        self.temporary_directory.cleanup()

    def test_talknet_participant_ocr_uses_dedicated_paddle_interpreter(self):
        talknetuse_dir = self.root / "TalkNetUse"
        talknetuse_dir.mkdir()
        script_path = talknetuse_dir / "extract_participant_names.py"
        script_path.write_text("", encoding="utf-8")
        interpreter = Path(sys.executable)
        video_path = self.root / "meeting.mp4"
        video_path.write_bytes(b"video")
        report_path = self.root / "talknet_report.json"
        report_path.write_text("{}", encoding="utf-8")
        output_file = talknetuse_dir / "participant_names.json"
        cache_home = self.root / "shared-paddlex"
        request_payloads = []

        def finish_ocr(command, **_kwargs):
            request_path = Path(command[command.index("--request-json") + 1])
            request = json.loads(request_path.read_text(encoding="utf-8"))
            request_payloads.append(request)
            Path(request["output_file"]).write_text("[]", encoding="utf-8")

        with (
            patch.object(
                talknet_evidence,
                "SHARED_MODEL_CACHE_DIR",
                cache_home,
            ),
            patch.dict(
                "os.environ",
                {
                    "ZOHOMEETINGIQ_WEBCAMOFF_PYTHON": os.path.relpath(
                        interpreter,
                        Path.cwd(),
                    )
                },
            ),
            patch.object(
                talknet_evidence.subprocess,
                "run",
                side_effect=finish_ocr,
            ) as run_ocr,
        ):
            result = talknet_evidence._run_participant_ocr(
                talknetuse_dir,
                video_path,
                0.0,
                10.0,
                output_file,
                report_path,
                {"track_1"},
                [1.0],
                {1.0: {"track_1"}},
            )

        self.assertEqual(result, output_file)
        command = run_ocr.call_args.args[0]
        self.assertEqual(command[0], str(interpreter.resolve()))
        request = request_payloads[0]
        self.assertEqual(request["track_ids_by_time"], {"1.0": ["track_1"]})
        self.assertFalse(
            (talknetuse_dir / "participant_names_request.json").exists()
        )
        self.assertEqual(
            run_ocr.call_args.kwargs["env"]["PADDLE_PDX_CACHE_HOME"],
            str(cache_home),
        )

    def test_participant_ocr_crash_degrades_only_known_native_access_violation(self):
        talknetuse_dir = self.root / "TalkNetUse"
        talknetuse_dir.mkdir()
        (talknetuse_dir / "extract_participant_names.py").write_text(
            "",
            encoding="utf-8",
        )
        output_file = talknetuse_dir / "participant_names.json"
        interpreter = self.python_path

        with (
            patch.dict(
                "os.environ",
                {"ZOHOMEETINGIQ_WEBCAMOFF_PYTHON": str(interpreter)},
            ),
            patch.object(
                talknet_evidence.subprocess,
                "run",
                side_effect=subprocess.CalledProcessError(
                    3221225477,
                    ["paddleocr"],
                ),
            ),
        ):
            result = talknet_evidence._run_participant_ocr(
                talknetuse_dir,
                self.video_path,
                0.0,
                10.0,
                output_file,
                self.root / "talknet_report.json",
                set(),
                [],
                {},
            )

        self.assertEqual(json.loads(result.read_text(encoding="utf-8")), [])
        self.assertFalse(
            (talknetuse_dir / "participant_names_request.json").exists()
        )

    def test_four_field_transcript_becomes_timed_turns_clipped_to_duration(self):
        transcript_path = self.root / "transcript.json"
        transcript_path.write_text(
            '[{"start": 110, "end": 130, "speaker_id": "SPEAKER_00", '
            '"text": "hello"}]',
            encoding="utf-8",
        )

        diarization = run_pipeline._load_transcript_diarization(
            transcript_path,
            self.video_path,
            120,
        )

        self.assertEqual(len(diarization["turns"]), 1)
        turn = diarization["turns"][0]
        self.assertEqual((turn["start"], turn["end"]), (110.0, 120))
        self.assertEqual(
            turn["words"],
            [{
                "text": "hello",
                "start": 110.0,
                "end": 120,
                "speaker_id": "SPEAKER_00",
            }],
        )

    def test_full_transcript_preserves_word_times(self):
        transcript_path = self.root / "final_transcript.json"
        transcript_path.write_text(
            '{"conversation":[{"start":1,"end":3,"speaker_id":"SPEAKER_01",'
            '"text":"hello world","words":[{"text":"hello","start":1,'
            '"end":1.5},{"text":"world","start":2,"end":3}]}]}',
            encoding="utf-8",
        )

        diarization = run_pipeline._load_transcript_diarization(
            transcript_path,
            self.video_path,
            120,
        )

        self.assertEqual(
            [(word["start"], word["end"]) for word in diarization["turns"][0]["words"]],
            [(1.0, 1.5), (2.0, 3.0)],
        )

    def test_run_log_captures_child_stdout_and_stderr(self):
        log_path = self.root / "run.log"
        run_log = run_pipeline._RunLog(log_path)
        try:
            run_log.run_command(
                [
                    sys.executable,
                    "-c",
                    (
                        "import sys; print('captured stdout'); "
                        "print('captured stderr', file=sys.stderr)"
                    ),
                ],
                self.root,
                "test_child",
            )
        finally:
            run_log.close()

        log_text = log_path.read_text(encoding="utf-8")
        self.assertIn("captured stdout", log_text)
        self.assertIn("captured stderr", log_text)
        self.assertIn("subprocess completed in", log_text)

    def test_transcript_window_shifts_times_to_extracted_clip(self):
        transcript_path = self.root / "full_transcript.json"
        transcript_path.write_text(
            '{"turns":['
            '{"start":56,"end":57,"speaker_id":"S1","text":"before"},'
            '{"start":59,"end":62,"speaker_id":"S2","text":"window",'
            '"words":[{"start":59,"end":60,"text":"window"}]},'
            '{"start":70,"end":71,"speaker_id":"S1","text":"after"}]}',
            encoding="utf-8",
        )

        diarization = run_pipeline._load_transcript_diarization(
            transcript_path,
            self.video_path,
            5,
            source_start_seconds=57,
        )

        self.assertEqual(len(diarization["turns"]), 1)
        self.assertEqual(
            (
                diarization["turns"][0]["start"],
                diarization["turns"][0]["end"],
            ),
            (2.0, 5.0),
        )
        self.assertEqual(
            [
                (word["start"], word["end"])
                for word in diarization["turns"][0]["words"]
            ],
            [(2.0, 3.0)],
        )

    def test_transcript_rejects_non_chronological_turns(self):
        transcript_path = self.root / "out_of_order.json"
        transcript_path.write_text(
            '[{"start":2,"end":3,"speaker_id":"S1","text":"later"},'
            '{"start":1,"end":2,"speaker_id":"S1","text":"earlier"}]',
            encoding="utf-8",
        )

        with self.assertRaisesRegex(ValueError, "chronological"):
            run_pipeline._load_transcript_diarization(
                transcript_path,
                self.video_path,
                120,
            )

    def test_transcript_requires_speaker_ids(self):
        transcript_path = self.root / "no_speaker_ids.json"
        transcript_path.write_text(
            '[{"start":1,"end":2,"text":"hello"}]',
            encoding="utf-8",
        )

        with self.assertRaisesRegex(ValueError, "speaker_id"):
            run_pipeline._load_transcript_diarization(
                transcript_path,
                self.video_path,
                120,
            )

    def test_runs_hybrid_pipeline_and_keeps_outputs_under_webcamonoff(
        self,
    ):
        diarization = {
            "turns": [
                {
                    "start": 1.0,
                    "end": 2.0,
                    "speaker_id": "SPEAKER_00",
                    "text": "hello",
                }
            ]
        }
        def create_initial_names(_video, output_dir, *_args, **_kwargs):
            named_path = output_dir / "diarization_named.json"
            named_path.write_text(
                json.dumps([{
                    "start": 1.0,
                    "end": 2.0,
                    "speaker_name": ["Unknown"],
                    "text": "hello",
                }]),
                encoding="utf-8",
            )
            return named_path

        def create_fallback_files(_video, _diarization, output_dir, *_args):
            evidence_dir = output_dir / "webcamoff_evidence"
            evidence_dir.mkdir(parents=True, exist_ok=True)
            result_path = evidence_dir / "segments_with_speaker_names.json"
            result_path.write_text(
                json.dumps([{
                    "start": 1.0,
                    "end": 2.0,
                    "speaker_name": ["Alice Smith"],
                    "text": "hello",
                }]),
                encoding="utf-8",
            )
            (evidence_dir / "speaker_identification_diagnostics.json").write_text(
                json.dumps({"resolution": {"turns": [{
                    "start": 1.0,
                    "end": 2.0,
                    "speaker_id": "SPEAKER_00",
                    "unmuted_candidates": ["Alice Smith"],
                    "candidate_observation_counts": {"Alice Smith": 2},
                    "conflicting_mic_state_names": [],
                    "confidently_muted_names": [],
                    "observation_times": [1.0, 1.5],
                }]}}),
                encoding="utf-8",
            )
            return result_path

        with (
            patch.object(
                run_pipeline,
                "_prepare_video",
                return_value=(self.video_path.resolve(), 30.0),
            ),
            patch.object(
                run_pipeline,
                "_create_audio_diarization",
                return_value=(diarization, self.output_root / "diarization.json"),
            ) as create_diarization,
            patch.object(
                run_pipeline,
                "_run_webcamoff",
                side_effect=create_fallback_files,
            ) as run_webcamoff,
            patch.object(
                run_pipeline,
                "finalize_names",
                side_effect=create_initial_names,
            ) as finalize,
            patch.object(
                run_pipeline,
                "finalize_from_evidence",
                side_effect=lambda output_dir, **_kwargs: (
                    output_dir / "diarization_named.json"
                ),
            ) as finalize_fallback,
        ):
            diarization_json = self.root / "diarization.json"
            diarization_json.write_text("[]", encoding="utf-8")
            run_pipeline.main([
                "--video",
                str(self.video_path),
                "--duration-seconds",
                "30",
                "--diarization-json",
                str(diarization_json),
            ])

        create_diarization.assert_called_once()
        run_webcamoff.assert_called_once()
        self.assertEqual(run_webcamoff.call_args.args[4], [0])
        finalize_fallback.assert_called_once()
        self.assertEqual(
            finalize_fallback.call_args.kwargs["webcamoff_turn_indices"],
            [0],
        )
        output_dir = create_diarization.call_args.args[1]
        self.assertEqual(output_dir.parent, self.output_root.resolve())
        self.assertEqual(
            create_diarization.call_args.args[0],
            self.video_path.resolve(),
        )
        self.assertEqual(create_diarization.call_args.args[2], 30.0)
        self.assertEqual(
            create_diarization.call_args.args[3],
            diarization_json.resolve(),
        )
        finalize.assert_called_once()
        self.assertEqual(
            finalize.call_args.args,
            (self.video_path.resolve(), output_dir, 30.0),
        )
        self.assertTrue(callable(finalize.call_args.kwargs["output_callback"]))
        self.assertTrue((output_dir / "run.log").is_file())
        summary = json.loads(
            (output_dir / "run_summary.json").read_text(encoding="utf-8")
        )
        self.assertEqual(summary["status"], "completed")
        self.assertEqual(
            set(summary["stages"]),
            {
                "prepare_video",
                "audio_diarization",
                "talknet_identity_and_merge",
                "webcamoff_evidence",
                "final_identity_merge",
            },
        )
        self.assertEqual(summary["unresolved_turn_count"], 1)

    def test_pipeline_skips_webcamoff_when_talknet_resolves_every_turn(self):
        diarization = {
            "turns": [{
                "start": 1.0,
                "end": 2.0,
                "speaker_id": "SPEAKER_00",
                "text": "hello",
            }]
        }

        def write_named_output(_video, output_dir, *_args, **_kwargs):
            named_path = output_dir / "diarization_named.json"
            named_path.write_text(
                json.dumps([{
                    "start": 1.0,
                    "end": 2.0,
                    "speaker_name": ["Alice Smith"],
                    "text": "hello",
                }]),
                encoding="utf-8",
            )
            return named_path

        with (
            patch.object(
                run_pipeline,
                "_prepare_video",
                return_value=(self.video_path.resolve(), 30.0),
            ),
            patch.object(
                run_pipeline,
                "_create_audio_diarization",
                return_value=(diarization, self.output_root / "diarization.json"),
            ),
            patch.object(
                run_pipeline,
                "finalize_names",
                side_effect=write_named_output,
            ),
            patch.object(run_pipeline, "_run_webcamoff") as run_webcamoff,
        ):
            result = run_pipeline.run_pipeline(
                self.video_path,
                self.output_root / "resolved_run",
            )

        run_webcamoff.assert_not_called()
        self.assertEqual(
            result["stages"]["webcamoff_evidence"]["status"],
            "skipped",
        )
        self.assertEqual(result["unresolved_turn_count"], 0)

    def test_talknet_access_violation_keeps_whisperx_transcript_indexable(self):
        diarization = {
            "turns": [{
                "start": 1.0,
                "end": 2.0,
                "speaker_id": "SPEAKER_00",
                "text": "hello",
            }]
        }
        diarization_json = self.root / "diarization.json"
        diarization_json.write_text("[]", encoding="utf-8")

        with (
            patch.object(
                run_pipeline,
                "_prepare_video",
                return_value=(self.video_path.resolve(), 30.0),
            ),
            patch.object(
                run_pipeline,
                "_create_audio_diarization",
                return_value=(diarization, self.output_root / "diarization.json"),
            ),
            patch.object(
                run_pipeline,
                "finalize_names",
                side_effect=subprocess.CalledProcessError(
                    0xC0000005, ["talknet"]
                ),
            ),
        ):
            run_pipeline.run_pipeline(
                self.video_path,
                self.output_root / "talknet_crash",
                duration_seconds=30.0,
                diarization_json_path=diarization_json,
            )

        output_dir = self.output_root / "talknet_crash"
        summary = json.loads(
            (output_dir / "run_summary.json").read_text(encoding="utf-8")
        )
        named_segments = json.loads(
            (output_dir / "diarization_named.json").read_text(encoding="utf-8")
        )
        self.assertEqual(summary["status"], "completed")
        self.assertEqual(
            summary["stages"]["talknet_identity_and_merge"]["status"],
            "degraded",
        )
        self.assertEqual(
            summary["stages"]["webcamoff_evidence"]["status"],
            "skipped",
        )
        self.assertEqual(summary["unresolved_turn_count"], 1)
        self.assertEqual(named_segments[0]["speaker_name"], ["Unknown"])
        self.assertEqual(named_segments[0]["text"], "hello")

    def test_webcamoff_access_violation_keeps_talknet_transcript_processing(self):
        diarization = {
            "turns": [{
                "start": 1.0,
                "end": 2.0,
                "speaker_id": "SPEAKER_00",
                "text": "hello",
            }]
        }

        def write_initial_names(_video, output_dir, *_args, **_kwargs):
            named_path = output_dir / "diarization_named.json"
            named_path.write_text(
                json.dumps([{
                    "start": 1.0,
                    "end": 2.0,
                    "speaker_name": ["Unknown"],
                    "text": "hello",
                }]),
                encoding="utf-8",
            )
            return named_path

        diarization_json = self.root / "diarization.json"
        diarization_json.write_text("[]", encoding="utf-8")
        with (
            patch.object(
                run_pipeline,
                "_prepare_video",
                return_value=(self.video_path.resolve(), 30.0),
            ),
            patch.object(
                run_pipeline,
                "_create_audio_diarization",
                return_value=(diarization, self.output_root / "diarization.json"),
            ),
            patch.object(
                run_pipeline,
                "finalize_names",
                side_effect=write_initial_names,
            ),
            patch.object(
                run_pipeline,
                "_run_webcamoff",
                side_effect=subprocess.CalledProcessError(
                    0xC0000005, ["webcamoff"]
                ),
            ),
            patch.object(
                run_pipeline,
                "finalize_from_evidence",
                side_effect=lambda output_dir: (
                    output_dir / "diarization_named.json"
                ),
            ) as finalize_without_webcamoff,
        ):
            run_pipeline.main([
                "--video",
                str(self.video_path),
                "--duration-seconds",
                "30",
                "--diarization-json",
                str(diarization_json),
            ])

        finalize_without_webcamoff.assert_called_once()
        output_dir = next(self.output_root.iterdir())
        summary = json.loads(
            (output_dir / "run_summary.json").read_text(encoding="utf-8")
        )
        self.assertEqual(summary["status"], "completed")
        self.assertEqual(
            summary["stages"]["webcamoff_evidence"]["status"],
            "degraded",
        )
        self.assertEqual(
            summary["stages"]["final_identity_merge"]["status"],
            "completed",
        )
        self.assertEqual(summary["unresolved_turn_count"], 1)
        self.assertIn("access violation", summary["warnings"][0])

    @patch("webcamONOFF.run_pipeline.subprocess.run")
    def test_webcamoff_runner_receives_only_targeted_turns(self, run):
        output_dir = self.output_root / "hybrid_run"
        output_dir.mkdir(parents=True)
        diarization = {
            "turns": [
                {
                    "start": 1.0,
                    "end": 2.0,
                    "speaker_id": "SPEAKER_00",
                    "text": "hello",
                },
                {
                    "start": 4.0,
                    "end": 5.0,
                    "speaker_id": "SPEAKER_01",
                    "text": "fallback",
                },
            ]
        }

        def create_result(command, **kwargs):
            self.assertTrue(kwargs["check"])
            result_dir = Path(command[command.index("--output-dir") + 1])
            result_dir.mkdir(parents=True)
            (result_dir / "segments_with_speaker_names.json").write_text(
                "[]",
                encoding="utf-8",
            )

        run.side_effect = create_result
        result_path = run_pipeline._run_webcamoff(
            self.video_path,
            diarization,
            output_dir,
            target_turn_indices=[1],
        )

        command = run.call_args.args[0]
        self.assertEqual(command[0], str(self.webcamoff_python))
        self.assertEqual(command[1], str(self.webcamoff_script))
        self.assertEqual(
            Path(command[command.index("--diarization") + 1]),
            output_dir / "webcamoff_diarization.json",
        )
        self.assertEqual(command[command.index("--start") + 1], "4.0")
        self.assertNotIn("--end", command)
        self.assertEqual(
            result_path,
            output_dir / "webcamoff_evidence" / "segments_with_speaker_names.json",
        )
        projected = json.loads(
            (output_dir / "webcamoff_diarization.json").read_text(
                encoding="utf-8"
            )
        )
        self.assertEqual(
            projected,
            [{
                "start": 4.0,
                "end": 5.0,
                "speaker_id": "SPEAKER_01",
                "text": "fallback",
            }],
        )

    def test_talknet_evidence_skips_unused_face_detection_and_tracking(self):
        talknetuse_dir = self.root / "TalkNetUse"
        talknetuse_dir.mkdir()
        (talknetuse_dir / "extract_participant_names.py").write_text(
            "",
            encoding="utf-8",
        )
        video_path = self.root / "meeting.mp4"
        video_path.write_bytes(b"test video")
        diarization_path = self.root / "diarization.json"
        segments = [{
            "start": 1.0,
            "end": 2.0,
            "speaker_id": "SPEAKER_00",
            "text": "hello",
        }]
        diarization_path.write_text(json.dumps(segments), encoding="utf-8")
        config = SimpleNamespace()
        stage6 = SimpleNamespace(
            segment_track_ocr_targets=lambda *_: {},
            _associate_names=lambda *_: {},
            _segment_ocr_name=lambda *_: (None, None),
            _speaker_name_consensus=lambda *_: {},
            segment_track_evidence=lambda *_: [{
                "selected_track_id": None,
                "best_mean_score": None,
                "best_observation_count": 0,
            }],
            speaker_track_mapping=lambda *_: {},
            normalize_name_text=lambda value: " ".join(
                str(value).split()
            ),
        )

        def select_segments(**_):
            selected_path = (
                config.OUTPUT_DIR / "working" / "selected_segments.json"
            )
            selected_path.parent.mkdir(parents=True, exist_ok=True)
            selected_path.write_text(json.dumps(segments), encoding="utf-8")
            return {}

        def run_talknet(*_args, **_kwargs):
            report_path = config.OUTPUT_DIR / "reports" / "talknet.json"
            report_path.parent.mkdir(parents=True, exist_ok=True)
            report_path.write_text('{"frames":[]}', encoding="utf-8")
            return report_path

        def finish_participant_ocr(command, **_kwargs):
            request_path = Path(command[command.index("--request-json") + 1])
            request = json.loads(request_path.read_text(encoding="utf-8"))
            Path(request["output_file"]).write_text("[]", encoding="utf-8")

        modules = {
            "config": config,
            "stages.stage1_validate_input": SimpleNamespace(
                validate_inputs=lambda: {
                    "status": "PASSED",
                    "video_metadata": {"duration_seconds": 10.0},
                }
            ),
            "stages.stage2_select_segments": SimpleNamespace(
                select_segments=select_segments
            ),
            "stages.stage5_talknet_inference": SimpleNamespace(
                run_talknet=run_talknet
            ),
            "stages.stage6_build_final_transcript": stage6,
        }
        imported_modules = []

        def import_module(name):
            imported_modules.append(name)
            if name in {
                "stages.stage3_face_detection",
                "stages.stage4_face_tracking",
            }:
                raise AssertionError(
                    "Redundant face detection/tracking stage was imported."
                )
            return modules[name]

        with (
            patch.object(
                talknet_evidence.importlib,
                "import_module",
                side_effect=import_module,
            ),
            patch.object(
                talknet_evidence.subprocess,
                "run",
                side_effect=finish_participant_ocr,
            ),
        ):
            result_path = talknet_evidence.run_evidence(
                talknetuse_dir,
                video_path,
                diarization_path,
                self.root / "evidence",
                0.0,
                10.0,
            )

        result = json.loads(result_path.read_text(encoding="utf-8"))
        self.assertEqual(result["turns"][0]["speaker_name"], "Unknown")
        self.assertEqual(
            config.PADDLE_PDX_CACHE_HOME,
            talknet_evidence.SHARED_MODEL_CACHE_DIR,
        )
        self.assertNotIn("stages.stage3_face_detection", imported_modules)
        self.assertNotIn("stages.stage4_face_tracking", imported_modules)

    @patch("webcamONOFF.run_pipeline.subprocess.run")
    def test_extracts_only_the_requested_video_window(self, run):
        output_dir = self.output_root / "windowed"
        def create_clip(command, **kwargs):
            self.assertTrue(kwargs["check"])
            Path(command[-1]).write_bytes(b"clip")

        run.side_effect = create_clip
        with (
            patch.object(
                run_pipeline,
                "_video_duration_seconds",
                side_effect=[600.0, 120.0],
            ),
            patch.object(run_pipeline.shutil, "which", return_value="ffmpeg"),
        ):
            clip_path, duration = run_pipeline._prepare_video(
                self.video_path,
                output_dir,
                170.0,
                120.0,
            )

        self.assertEqual(
            clip_path,
            self.output_root / "clips" / "windowed_window.mp4",
        )
        self.assertEqual(duration, 120.0)
        command = run.call_args.args[0]
        self.assertEqual(command[command.index("-ss") + 1], "170.0")
        self.assertEqual(command[command.index("-t") + 1], "120.0")
        self.assertEqual(command[command.index("-vf") + 1], "fps=25")

    def test_merges_video_identity_evidence_into_primary_diarization(self):
        diarization = {
            "turns": [
                {
                    "start": 1.0,
                    "end": 2.0,
                    "speaker_id": "SPEAKER_00",
                    "text": "camera on",
                },
                {
                    "start": 3.0,
                    "end": 4.0,
                    "speaker_id": "SPEAKER_01",
                    "text": "camera off",
                },
            ]
        }
        talknet_evidence = {
            "speaker_name_mapping": {"SPEAKER_00": "Alice Smith"},
            "turns": [
                {
                    "start": 1.0,
                    "end": 2.0,
                    "speaker_id": "SPEAKER_00",
                    "speaker_name": "Alice Smith",
                },
                {
                    "start": 3.0,
                    "end": 4.0,
                    "speaker_id": "SPEAKER_01",
                    "speaker_name": "Unknown",
                },
            ],
        }
        hybrid_mapping_evidence = {
            "speakers": {
                "SPEAKER_01": {
                    "speaker_name": "Bob Jones",
                    "status": "REPEATED_TURN_EVIDENCE",
                    "supporting_turn_count": 2,
                }
            },
            "turns": [
                {"speaker_id": "SPEAKER_00", "mic_candidate_evidence": []},
                {
                    "speaker_id": "SPEAKER_01",
                    "mic_candidate_evidence": [
                        {
                            "name": "Bob Jones",
                            "validated": True,
                            "speech_coverage": 0.9,
                            "overlap_seconds": 1.4,
                        }
                    ],
                },
            ]
        }

        result = merge_evidence.merge_identity_evidence(
            diarization,
            talknet_evidence,
            hybrid_mapping_evidence,
        )

        self.assertEqual(
            result,
            [
                {
                    "start": 1.0,
                    "end": 2.0,
                    "speaker_name": ["Alice Smith"],
                    "text": "camera on",
                },
                {
                    "start": 3.0,
                    "end": 4.0,
                    "speaker_name": ["Bob Jones"],
                    "text": "camera off",
                },
            ],
        )

    def test_merges_webcamoff_name_when_talknet_has_no_visual_match(self):
        diarization = {
            "turns": [
                {
                    "start": 1.0,
                    "end": 2.0,
                    "speaker_id": "SPEAKER_00",
                    "text": "camera on",
                },
                {
                    "start": 3.0,
                    "end": 4.0,
                    "speaker_id": "SPEAKER_01",
                    "text": "camera off",
                },
            ]
        }
        talknet_evidence = {
            "speaker_name_mapping": {"SPEAKER_00": "Alice Smith"},
            "turns": [
                {
                    "start": 1.0,
                    "end": 2.0,
                    "speaker_id": "SPEAKER_00",
                    "speaker_name": "Alice Smith",
                },
                {
                    "start": 3.0,
                    "end": 4.0,
                    "speaker_id": "SPEAKER_01",
                    "speaker_name": "Unknown",
                },
            ],
        }
        webcamoff_segments = [
            {
                "start": 1.0,
                "end": 2.0,
                "speaker_name": ["Unknown"],
                "text": "camera on",
            },
            {
                "start": 3.0,
                "end": 4.0,
                "speaker_name": ["Bob Jones"],
                "text": "camera off",
            },
        ]
        mapping_evidence = merge_evidence._webcamoff_mapping_evidence(
            diarization,
            webcamoff_segments,
        )

        result = merge_evidence.merge_identity_evidence(
            diarization,
            talknet_evidence,
            mapping_evidence,
        )

        self.assertEqual(
            [segment["speaker_name"] for segment in result],
            [["Alice Smith"], ["Bob Jones"]],
        )

    def test_webcamoff_fallback_rejects_one_brief_unmuted_observation(self):
        diarization = {
            "turns": [{
                "start": 1.0,
                "end": 2.0,
                "speaker_id": "SPEAKER_00",
                "text": "hello",
            }]
        }
        fallback_segments = [{
            "start": 1.0,
            "end": 2.0,
            "speaker_name": ["Alice Smith"],
            "text": "hello",
        }]
        diagnostics = {
            "resolution": {
                "turns": [{
                    "start": 1.0,
                    "end": 2.0,
                    "speaker_id": "SPEAKER_00",
                    "unmuted_candidates": ["Alice Smith"],
                    "candidate_observation_counts": {"Alice Smith": 1},
                    "conflicting_mic_state_names": [],
                    "confidently_muted_names": [],
                    "observation_times": [1.0, 1.5, 2.0],
                }]
            }
        }

        mapping = merge_evidence._webcamoff_mapping_evidence(
            diarization,
            fallback_segments,
            reliability_diagnostics=diagnostics,
        )

        self.assertIsNone(mapping["turns"][0]["candidate_name"])
        self.assertEqual(mapping["turns"][0]["candidate_names"], [])

    def test_webcamoff_fallback_accepts_repeated_unmuted_observations(self):
        diarization = {
            "turns": [
                {
                    "start": 1.0,
                    "end": 2.0,
                    "speaker_id": "SPEAKER_00",
                    "text": "known",
                },
                {
                    "start": 3.0,
                    "end": 4.0,
                    "speaker_id": "SPEAKER_01",
                    "text": "fallback",
                },
            ]
        }
        fallback_segments = [{
            "start": 3.0,
            "end": 4.0,
            "speaker_name": ["Alice Smith"],
            "text": "fallback",
        }]
        diagnostics = {
            "resolution": {
                "turns": [{
                    "start": 3.0,
                    "end": 4.0,
                    "speaker_id": "SPEAKER_01",
                    "unmuted_candidates": ["Alice Smith"],
                    "candidate_observation_counts": {"Alice Smith": 2},
                    "conflicting_mic_state_names": [],
                    "confidently_muted_names": [],
                    "observation_times": [3.0, 3.5, 4.0],
                }]
            }
        }

        mapping = merge_evidence._webcamoff_mapping_evidence(
            diarization,
            fallback_segments,
            turn_indices=[1],
            reliability_diagnostics=diagnostics,
        )

        self.assertEqual(
            mapping["turns"][0]["candidate_name"],
            None,
        )
        self.assertEqual(
            mapping["turns"][1]["candidate_name"],
            "Alice Smith",
        )
        self.assertEqual(
            mapping["turns"][1]["candidate_names"],
            ["Alice Smith"],
        )

    def test_multi_name_webcamoff_fallback_and_empty_result_are_preserved(self):
        diarization = {
            "turns": [
                {
                    "start": 1.0,
                    "end": 2.0,
                    "speaker_id": "SPEAKER_00",
                    "text": "ambiguous",
                },
                {
                    "start": 3.0,
                    "end": 4.0,
                    "speaker_id": "SPEAKER_01",
                    "text": "no active mic",
                },
            ]
        }
        webcamoff_segments = [
            {
                "start": 1.0,
                "end": 2.0,
                "speaker_id": "SPEAKER_00",
                "speaker_name": [
                    "Alice Smith",
                    "Bob Jones",
                    "Weak Candidate",
                ],
                "text": "ambiguous",
            },
            {
                "start": 3.0,
                "end": 4.0,
                "speaker_id": "SPEAKER_01",
                "speaker_name": [],
                "text": "no active mic",
            },
        ]
        diagnostics = {
            "resolution": {
                "turns": [
                    {
                        "start": 1.0,
                        "end": 2.0,
                        "speaker_id": "SPEAKER_00",
                        "unmuted_candidates": [
                            "Alice Smith",
                            "Bob Jones",
                            "Weak Candidate",
                        ],
                        "candidate_observation_counts": {
                            "Alice Smith": 3,
                            "Bob Jones": 2,
                            "Weak Candidate": 1,
                        },
                        "conflicting_mic_state_names": ["Weak Candidate"],
                        "confidently_muted_names": [],
                        "observation_times": [1.0, 1.5, 2.0, 2.5],
                    },
                    {
                        "start": 3.0,
                        "end": 4.0,
                        "speaker_id": "SPEAKER_01",
                        "unmuted_candidates": [],
                        "candidate_observation_counts": {},
                        "conflicting_mic_state_names": [],
                        "confidently_muted_names": ["Alice Smith"],
                        "observation_times": [3.0, 3.5, 4.0],
                    },
                ]
            }
        }
        mapping = merge_evidence._webcamoff_mapping_evidence(
            diarization,
            webcamoff_segments,
            reliability_diagnostics=diagnostics,
        )
        talknet_evidence = {
            "speaker_name_mapping": {},
            "turns": [
                {
                    "start": 1.0,
                    "end": 2.0,
                    "speaker_id": "SPEAKER_00",
                    "speaker_name": "Unknown",
                },
                {
                    "start": 3.0,
                    "end": 4.0,
                    "speaker_id": "SPEAKER_01",
                    "speaker_name": "Unknown",
                },
            ],
        }

        result = merge_evidence.merge_identity_evidence(
            diarization,
            talknet_evidence,
            mapping,
        )

        self.assertEqual(
            mapping["turns"][0]["candidate_names"],
            ["Alice Smith", "Bob Jones"],
        )
        self.assertEqual(
            [segment["speaker_name"] for segment in result],
            [["Alice Smith", "Bob Jones"], []],
        )

    def test_repeated_high_confidence_track_name_resolves_truncated_consensus(self):
        diarization = {
            "turns": [
                {
                    "start": 1.0,
                    "end": 2.0,
                    "speaker_id": "SPEAKER_06",
                    "text": "first turn",
                },
                {
                    "start": 3.0,
                    "end": 4.0,
                    "speaker_id": "SPEAKER_06",
                    "text": "second turn",
                },
            ]
        }
        talknet_evidence = {
            "speaker_name_mapping": {"SPEAKER_06": "Sid Sijbrandij - CEO…"},
            "track_name_mapping": {
                "23": "Sid Sijbrandij - CEO",
                "34": "Sid Sijbrandij - C…",
            },
            "track_name_confidence_mapping": {
                "23": {
                    "name": "Sid Sijbrandij - CEO",
                    "best_confidence": 0.97,
                },
                "34": {
                    "name": "Sid Sijbrandij - C…",
                    "best_confidence": 0.96,
                },
            },
            "turns": [
                {
                    "start": 1.0,
                    "end": 2.0,
                    "speaker_id": "SPEAKER_06",
                    "speaker_name": "Sid Sijbrandij - CEO…",
                    "selected_track_id": "23",
                    "name_track_id": "23",
                },
                {
                    "start": 3.0,
                    "end": 4.0,
                    "speaker_id": "SPEAKER_06",
                    "speaker_name": "Sid Sijbrandij - CEO…",
                    "selected_track_id": "34",
                    "name_track_id": "34",
                },
            ],
        }
        mapping = {
            "speakers": {},
            "turns": [
                {"speaker_id": "SPEAKER_06", "start": 1.0, "end": 2.0},
                {"speaker_id": "SPEAKER_06", "start": 3.0, "end": 4.0},
            ],
        }

        result = merge_evidence.merge_identity_evidence(
            diarization,
            talknet_evidence,
            mapping,
        )

        self.assertEqual(
            [turn["speaker_name"] for turn in result],
            [
                ["Sid Sijbrandij - CEO"],
                ["Sid Sijbrandij - CEO"],
            ],
        )

    def test_low_confidence_track_name_does_not_resolve_unknown(self):
        diarization = {
            "turns": [{
                "start": 1.0,
                "end": 2.0,
                "speaker_id": "SPEAKER_06",
                "text": "hello",
            }]
        }
        talknet_evidence = {
            "speaker_name_mapping": {"SPEAKER_06": "Sid Sijbrandij - CEO…"},
            "track_name_mapping": {"23": "Sid Sijbrandij - CEO"},
            "track_name_confidence_mapping": {
                "23": {
                    "name": "Sid Sijbrandij - CEO",
                    "best_confidence": 0.89,
                }
            },
            "turns": [{
                "start": 1.0,
                "end": 2.0,
                "speaker_id": "SPEAKER_06",
                "speaker_name": "Sid Sijbrandij - CEO…",
                "selected_track_id": "23",
                "name_track_id": "23",
            }],
        }

        result = merge_evidence.merge_identity_evidence(
            diarization,
            talknet_evidence,
            {
                "speakers": {},
                "turns": [{
                    "speaker_id": "SPEAKER_06",
                    "start": 1.0,
                    "end": 2.0,
                }],
            },
        )

        self.assertEqual(result[0]["speaker_name"], ["Unknown"])

    def test_conflicting_track_names_do_not_resolve_same_speaker(self):
        diarization = {
            "turns": [
                {
                    "start": 1.0,
                    "end": 2.0,
                    "speaker_id": "SPEAKER_06",
                    "text": "first",
                },
                {
                    "start": 3.0,
                    "end": 4.0,
                    "speaker_id": "SPEAKER_06",
                    "text": "second",
                },
            ]
        }
        talknet_evidence = {
            "speaker_name_mapping": {"SPEAKER_06": "Unresolved…"},
            "track_name_mapping": {
                "23": "Alice Smith",
                "34": "Bob Jones",
            },
            "track_name_confidence_mapping": {
                "23": {"name": "Alice Smith", "best_confidence": 0.98},
                "34": {"name": "Bob Jones", "best_confidence": 0.98},
            },
            "turns": [
                {
                    "start": 1.0,
                    "end": 2.0,
                    "speaker_id": "SPEAKER_06",
                    "speaker_name": "Unresolved…",
                    "selected_track_id": "23",
                    "name_track_id": "23",
                },
                {
                    "start": 3.0,
                    "end": 4.0,
                    "speaker_id": "SPEAKER_06",
                    "speaker_name": "Unresolved…",
                    "selected_track_id": "34",
                    "name_track_id": "34",
                },
            ],
        }

        result = merge_evidence.merge_identity_evidence(
            diarization,
            talknet_evidence,
            {
                "speakers": {},
                "turns": [
                    {"speaker_id": "SPEAKER_06"},
                    {"speaker_id": "SPEAKER_06"},
                ],
            },
        )

        self.assertEqual(
            [turn["speaker_name"] for turn in result],
            [["Unknown"], ["Unknown"]],
        )

    def test_talknet_name_wins_when_webcamoff_disagrees(self):
        diarization = {
            "turns": [{
                "start": 1.0,
                "end": 2.0,
                "speaker_id": "SPEAKER_00",
                "text": "hello",
            }]
        }
        talknet_evidence = {
            "speaker_name_mapping": {"SPEAKER_00": "Alice Smith"},
            "turns": [{
                "start": 1.0,
                "end": 2.0,
                "speaker_id": "SPEAKER_00",
                "speaker_name": "Alice Smith",
            }],
        }
        webcamoff_segments = [{
            "start": 1.0,
            "end": 2.0,
            "speaker_name": ["Bob Jones", "Carol White"],
            "text": "hello",
        }]
        mapping_evidence = merge_evidence._webcamoff_mapping_evidence(
            diarization,
            webcamoff_segments,
        )

        result = merge_evidence.merge_identity_evidence(
            diarization,
            talknet_evidence,
            mapping_evidence,
        )

        self.assertEqual(result[0]["speaker_name"], ["Alice Smith"])

    def test_talknet_speaker_name_wins_over_webcamoff_repeat_mapping(self):
        diarization = {
            "turns": [
                {
                    "start": 1.0,
                    "end": 2.0,
                    "speaker_id": "SPEAKER_00",
                    "text": "hello",
                }
            ]
        }
        talknet_evidence = {
            "speaker_name_mapping": {"SPEAKER_00": "Alice Smith"},
            "turns": [
                {
                    "start": 1.0,
                    "end": 2.0,
                    "speaker_id": "SPEAKER_00",
                    "speaker_name": "Alice Smith",
                }
            ],
        }
        hybrid_mapping_evidence = {
            "speakers": {
                "SPEAKER_00": {
                    "speaker_name": "Bob Jones",
                    "status": "REPEATED_TURN_EVIDENCE",
                    "supporting_turn_count": 2,
                }
            },
            "turns": [
                {
                    "speaker_id": "SPEAKER_00",
                    "candidate_name": None,
                    "method": None,
                    "mic_candidate_evidence": [],
                }
            ]
        }

        result = merge_evidence.merge_identity_evidence(
            diarization,
            talknet_evidence,
            hybrid_mapping_evidence,
        )

        self.assertEqual(result[0]["speaker_name"], ["Alice Smith"])

    def test_unmapped_mic_candidate_is_not_treated_as_speaker_identity(self):
        diarization = {
            "turns": [
                {
                    "start": 1.0,
                    "end": 2.0,
                    "speaker_id": "SPEAKER_00",
                    "text": "hello",
                }
            ]
        }
        talknet_evidence = {
            "speaker_name_mapping": {},
            "turns": [
                {
                    "start": 1.0,
                    "end": 2.0,
                    "speaker_id": "SPEAKER_00",
                    "speaker_name": "Unknown",
                }
            ],
        }
        hybrid_mapping_evidence = {
            "speakers": {
                "SPEAKER_00": {
                    "speaker_name": "Bob Jones",
                    "status": "SINGLE_TURN_EVIDENCE",
                    "supporting_turn_count": 1,
                }
            },
            "turns": [
                {
                    "speaker_id": "SPEAKER_00",
                    "mic_candidate_evidence": [
                        {
                            "name": "Bob Jones",
                            "validated": True,
                            "speech_coverage": 0.8,
                            "overlap_seconds": 1.2,
                        }
                    ],
                }
            ]
        }

        result = merge_evidence.merge_identity_evidence(
            diarization,
            talknet_evidence,
            hybrid_mapping_evidence,
        )

        self.assertEqual(result[0]["speaker_name"], ["Unknown"])

    @patch("webcamONOFF.run_pipeline.subprocess.run")
    def test_rejects_output_directory_outside_webcamonoff(self, run):
        with self.assertRaises(SystemExit):
            run_pipeline.main([
                "--video",
                str(self.video_path),
                "--output-dir",
                str(self.root / "outside"),
            ])

        run.assert_not_called()

    @patch("webcamONOFF.run_pipeline.subprocess.run")
    def test_rejects_nonempty_output_directory(self, run):
        output_dir = self.output_root / "existing"
        output_dir.mkdir(parents=True)
        (output_dir / "keep.json").write_text("{}", encoding="utf-8")

        with self.assertRaises(SystemExit):
            run_pipeline.main([
                "--video",
                str(self.video_path),
                "--output-dir",
                str(output_dir),
            ])

        run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
