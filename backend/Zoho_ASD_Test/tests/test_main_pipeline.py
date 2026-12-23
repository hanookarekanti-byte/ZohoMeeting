import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from main import (
    _resolve_run_directory,
    main as run_cli,
    project_named_segments,
    project_named_segments_file,
)


class MainPipelineTests(unittest.TestCase):
    def test_verified_voice_match_is_projected(self):
        projected = project_named_segments([{
            "start": 2.0,
            "end": 3.5,
            "speaker_id": "SPEAKER_00",
            "speaker_name": "Alice Example",
            "identity_status": "matched_persistent_voice_profile",
            "speaker_name_source": "voice_profile_match",
            "candidate_evidence": [{
                "name": "Off-camera candidate",
                "mic_on": True,
                "camera_on": False,
                "validated": True,
            }],
            "text": "Verified voice.",
        }])

        self.assertEqual(projected[0]["speaker_name"], ["Alice Example"])

    def test_talknet_source_projects_only_the_selected_face_name(self):
        projected = project_named_segments([{
            "start": 2.0004,
            "end": 3.5008,
            "speaker_id": "SPEAKER_00",
            "speaker_name": "Alice Example",
            "speaker_name_source": "camera_on_talknet_ranked",
            "talknet_candidate_names": [
                "Alice Example",
                "Bob Example",
            ],
            "text": "TalkNet winner.",
        }])

        self.assertEqual(projected[0]["speaker_name"], ["Alice Example"])

    def test_webcam_off_candidates_never_become_final_names(self):
        projected = project_named_segments([{
            "start": 2.0,
            "end": 3.5,
            "speaker_name": "Unknown",
            "candidate_source": "webcam_off_unmuted_mic_during_speech",
            "candidate_evidence": [
                {
                    "name": "Alice Example",
                    "mic_on": True,
                    "camera_on": False,
                    "validated": True,
                },
                {
                    "name": "Bob Example",
                    "mic_on": True,
                    "camera_on": False,
                    "validated": True,
                },
            ],
            "text": "Candidate evidence only.",
        }])

        self.assertEqual(projected[0]["speaker_name"], ["Unknown"])

    def test_eight_synthetic_identity_cases_match_expected_final_json(self):
        def candidate(name):
            return {
                "name": name,
                "mic_on": True,
                "camera_on": False,
                "validated": True,
            }

        cases = [
            (
                "Voice Person",
                "matched_persistent_voice_profile",
                None,
                None,
                [],
                "Verified voice.",
            ),
            (
                "Visual Person",
                None,
                "camera_on_talknet_ranked",
                None,
                [],
                "Reliable TalkNet.",
            ),
            ("Weak Visual", None, "unresolved", None, [], "Weak visual evidence."),
            (
                "Unknown",
                None,
                "webcam_off_turn_evidence",
                "webcam_off_unmuted_mic_during_speech",
                [candidate("One Candidate")],
                "One webcam-off candidate.",
            ),
            (
                "Unknown",
                None,
                "webcam_off_turn_evidence",
                "webcam_off_unmuted_mic_during_speech",
                [candidate("Candidate A"), candidate("Candidate B")],
                "Multiple webcam-off candidates.",
            ),
            (
                "Visual Person",
                None,
                "camera_on_talknet_ranked",
                "webcam_off_unmuted_mic_during_speech",
                [candidate("Off Candidate")],
                "Mixed meeting with confirmed visual.",
            ),
            (
                "Unknown",
                None,
                "unresolved",
                "webcam_off_unmuted_mic_during_speech",
                [candidate("Off Candidate")],
                "Failed visual and webcam-off candidate.",
            ),
            ("Unknown", None, "unresolved", None, [], "No identity evidence."),
        ]
        segments = [
            {
                "start": float(index),
                "end": float(index) + 0.5,
                "speaker_id": f"SPEAKER_{index:02d}",
                "speaker_name": name,
                "identity_status": identity_status,
                "speaker_name_source": source,
                "candidate_source": candidate_source,
                "candidate_evidence": candidates,
                "text": text,
            }
            for index, (
                name,
                identity_status,
                source,
                candidate_source,
                candidates,
                text,
            ) in enumerate(cases)
        ]

        projected = project_named_segments(segments)
        expected_names = [
            "Voice Person",
            "Visual Person",
            "Unknown",
            "Unknown",
            "Unknown",
            "Visual Person",
            "Unknown",
            "Unknown",
        ]

        self.assertEqual(
            projected,
            [{
                "start": float(index),
                "end": float(index) + 0.5,
                "speaker_name": [expected_names[index]],
                "text": case[-1],
            } for index, case in enumerate(cases)],
        )

    def test_legacy_interval_visual_match_does_not_confirm_identity(self):
        projected = project_named_segments([{
            "start": 2.0,
            "end": 3.5,
            "speaker_name": "Unverified Visual",
            "speaker_name_source": "camera_on_visual_track",
            "identity_status": "verified_visual_match",
            "text": "No TalkNet evidence.",
        }])

        self.assertEqual(projected[0]["speaker_name"], ["Unknown"])

    def test_unknown_is_a_nonempty_list_and_final_schema_is_exact(self):
        projected = project_named_segments([{
            "start": 2.0,
            "end": 3.0,
            "speaker_name": "Unknown",
            "candidate_evidence": [{"name": "Ignored candidate"}],
            "diagnostic": {"raw_score": 4.2},
            "text": "Unresolved.",
        }])

        self.assertEqual(projected, [{
            "start": 2.0,
            "end": 3.0,
            "speaker_name": ["Unknown"],
            "text": "Unresolved.",
        }])

    def test_preserves_numeric_timestamps_and_original_text(self):
        text = "  Original  text\nwith spacing.  "
        projected = project_named_segments([{
            "start": 1.234567,
            "end": 2.345678,
            "speaker_name": "Unknown",
            "text": text,
        }])

        self.assertEqual(projected[0]["start"], 1.234567)
        self.assertEqual(projected[0]["end"], 2.345678)
        self.assertIsInstance(projected[0]["start"], float)
        self.assertEqual(projected[0]["text"], text)

    def test_rejects_nonfinite_and_invalid_time_ranges(self):
        invalid_ranges = [
            (float("nan"), 1.0),
            (0.0, float("inf")),
            (True, 1.0),
            (1.0, 1.0),
            (2.0, 1.0),
        ]
        for start, end in invalid_ranges:
            with self.subTest(start=start, end=end):
                with self.assertRaisesRegex(ValueError, "invalid time range"):
                    project_named_segments([{
                        "start": start,
                        "end": end,
                        "text": "Invalid time.",
                    }])

    def test_rejects_out_of_order_segments(self):
        with self.assertRaisesRegex(ValueError, "chronological order"):
            project_named_segments([
                {"start": 2.0, "end": 3.0, "text": "First."},
                {"start": 1.0, "end": 2.0, "text": "Second."},
            ])

    def test_conflicting_verified_voice_names_remain_unresolved(self):
        projected = project_named_segments([
            {
                "start": 1.0,
                "end": 2.0,
                "speaker_id": "SPEAKER_00",
                "speaker_name": "Alice Example",
                "identity_status": "matched_persistent_voice_profile",
                "text": "First claim.",
            },
            {
                "start": 3.0,
                "end": 4.0,
                "speaker_id": "SPEAKER_00",
                "speaker_name": "Bob Example",
                "identity_status": "matched_persistent_voice_profile",
                "text": "Conflicting claim.",
            },
        ])

        self.assertEqual(
            [segment["speaker_name"] for segment in projected],
            [["Unknown"], ["Unknown"]],
        )

    def test_visual_name_does_not_propagate_to_another_timestamp(self):
        projected = project_named_segments([
            {
                "start": 0.0,
                "end": 1.0,
                "speaker_id": "SPEAKER_00",
                "speaker_name": "Alice Example",
                "speaker_name_source": "camera_on_talknet_ranked",
                "text": "Supported timestamp.",
            },
            {
                "start": 2.0,
                "end": 3.0,
                "speaker_id": "SPEAKER_00",
                "speaker_name": "Unknown",
                "speaker_name_source": "webcam_off_turn_evidence",
                "text": "No visual evidence here.",
            },
        ])

        self.assertEqual(
            [segment["speaker_name"] for segment in projected],
            [["Alice Example"], ["Unknown"]],
        )

    def test_equal_duration_recordings_get_separate_default_run_directories(self):
        first = _resolve_run_directory(
            Path("recording-one.mp4"),
            600.0,
            None,
        )
        second = _resolve_run_directory(
            Path("recording-two.mp4"),
            600.0,
            None,
        )

        self.assertNotEqual(first, second)
        self.assertIn("run_0_600s_", first.name)
        self.assertIn("run_0_600s_", second.name)

    def test_project_named_segments_file_writes_only_final_fields(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            input_path = Path(temporary_directory) / "internal.json"
            output_path = Path(temporary_directory) / "final.json"
            input_path.write_text(
                json.dumps([{
                    "start": 2.25,
                    "end": 3.5,
                    "speaker_name": "Unknown",
                    "candidate_evidence": [{
                        "name": "Candidate",
                        "mic_on": True,
                        "camera_on": False,
                        "validated": True,
                    }],
                    "text": "Original words.",
                }]),
                encoding="utf-8",
            )

            project_named_segments_file(input_path, output_path)
            final = json.loads(output_path.read_text(encoding="utf-8"))

        self.assertEqual(final, [{
            "start": 2.25,
            "end": 3.5,
            "speaker_name": ["Unknown"],
            "text": "Original words.",
        }])

    def test_pipeline_cli_forwards_optional_easyocr_backend(self):
        arguments = [
            "main.py",
            "--video",
            "recording.mp4",
            "--ocr-engine",
            "easyocr",
        ]
        with (
            patch("sys.argv", arguments),
            patch("main.run_pipeline") as run_pipeline,
        ):
            run_cli()

        self.assertEqual(
            run_pipeline.call_args.kwargs["ocr_engine"],
            "easyocr",
        )
        self.assertIsNone(
            run_pipeline.call_args.kwargs["easyocr_min_confidence"],
        )

    def test_project_cli_does_not_require_video_or_run_pipeline(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            input_path = Path(temporary_directory) / "internal.json"
            output_path = Path(temporary_directory) / "final.json"
            input_path.write_text(
                json.dumps([{
                    "start": 2.25,
                    "end": 3.5,
                    "speaker_name": "Unknown",
                    "text": "Cached words.",
                }]),
                encoding="utf-8",
            )

            arguments = [
                "main.py",
                "--project-named-segments-json",
                str(input_path),
                "--output-json",
                str(output_path),
            ]
            with patch("sys.argv", arguments):
                run_cli()

            final = json.loads(output_path.read_text(encoding="utf-8"))

        self.assertEqual(final[0]["speaker_name"], ["Unknown"])
        self.assertEqual(final[0]["text"], "Cached words.")


if __name__ == "__main__":
    unittest.main()
