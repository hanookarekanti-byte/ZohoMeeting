import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import run_webcamoff
from run_webcamoff import (
    DEFAULT_DIARIZATION,
    _load_segments,
    _create_ocr,
    _detect_layout_prominence,
    _mic_icon_bounds,
    _normalise_ocr_result,
    parse_args,
    _valid_participant_label,
)
from stages.speaker_resolution import reconcile_names, resolve_segments


class SpeakerResolutionTests(unittest.TestCase):
    def test_screen_share_banner_excludes_shared_page_text_from_participants(self):
        image = SimpleNamespace(shape=(1080, 1920, 3))
        lines = [
            {
                "text": "Jump to...",
                "confidence": 0.99,
                "bounds": [158, 261, 201, 272],
            },
            {
                "text": "Preetha Sivanandam",
                "confidence": 0.99,
                "bounds": [1446, 423, 1586, 439],
            },
            {
                "text": "meeting.zoho.com is sharing your screen",
                "confidence": 0.99,
                "bounds": [450, 870, 790, 886],
            },
            {
                "text": "Stop sharing",
                "confidence": 0.99,
                "bounds": [815, 870, 880, 886],
            },
        ]
        cue = {"mode": "screen_share", "candidate_name": "Preetha Sivanandam"}

        with patch.object(
            run_webcamoff, "_run_ocr", return_value=lines
        ), patch.object(
            run_webcamoff, "_mic_icon_bounds", return_value=[0, 0, 1, 1]
        ), patch.object(
            run_webcamoff, "_classify_mic_icon",
            return_value=("unmuted", 0.9, "test"),
        ), patch.object(
            run_webcamoff, "_detect_layout_prominence", return_value=cue
        ) as detect_layout:
            observation = run_webcamoff._observe_frame(
                SimpleNamespace(), image, 828.576, object()
            )

        self.assertEqual(
            [participant["name"] for participant in observation["participants"]],
            ["Preetha Sivanandam"],
        )
        self.assertEqual(
            [line["text"] for line in observation["ocr_lines"]],
            [line["text"] for line in lines],
        )
        self.assertEqual(
            [participant["name"] for participant in detect_layout.call_args.args[2]],
            ["Preetha Sivanandam"],
        )

    def test_sidebar_layout_excludes_shared_page_text_without_banner(self):
        image = SimpleNamespace(shape=(1080, 1920, 3))
        sidebar_names = [
            ("Preetha Sivanandam", [1446, 100, 1586, 120]),
            ("Hanook Arekanti", [1446, 300, 1540, 320]),
            ("Benjamin Piscoya", [1446, 500, 1580, 520]),
            ("Suman Gummudala", [1446, 700, 1580, 720]),
        ]
        lines = [
            {
                "text": "Project item {}".format(index),
                "confidence": 0.99,
                "bounds": [100, 50 + index * 30, 300, 68 + index * 30],
            }
            for index in range(8)
        ]
        lines.extend(
            {"text": name, "confidence": 0.99, "bounds": bounds}
            for name, bounds in sidebar_names
        )
        cue = {"mode": "screen_share", "candidate_name": "Preetha Sivanandam"}

        with patch.object(
            run_webcamoff, "_run_ocr", return_value=lines
        ), patch.object(
            run_webcamoff, "_mic_icon_bounds", return_value=[0, 0, 1, 1]
        ), patch.object(
            run_webcamoff, "_classify_mic_icon",
            return_value=("unmuted", 0.9, "test"),
        ), patch.object(
            run_webcamoff, "_detect_layout_prominence", return_value=cue
        ) as detect_layout:
            observation = run_webcamoff._observe_frame(
                SimpleNamespace(), image, 970.293, object()
            )

        self.assertEqual(
            [participant["name"] for participant in observation["participants"]],
            [name for name, _ in sidebar_names],
        )
        self.assertEqual(
            [participant["name"] for participant in detect_layout.call_args.args[2]],
            [name for name, _ in sidebar_names],
        )

    def test_screen_share_without_banner_or_unique_tile_filters_page_text(self):
        image = SimpleNamespace(shape=(1080, 1920, 3))
        lines = [
            {
                "text": "Shared slide text {}".format(index),
                "confidence": 0.99,
                "bounds": [100, 50 + index * 30, 400, 68 + index * 30],
            }
            for index in range(8)
        ]
        lines.append({
            "text": "Preetha Sivanandam",
            "confidence": 0.99,
            "bounds": [1446, 423, 1586, 439],
        })
        cue = {
            "mode": "screen_share",
            "candidate_name": None,
            "reason": "no_unique_prominent_participant_tile",
        }

        with patch.object(
            run_webcamoff, "_run_ocr", return_value=lines
        ), patch.object(
            run_webcamoff, "_mic_icon_bounds", return_value=[0, 0, 1, 1]
        ), patch.object(
            run_webcamoff, "_classify_mic_icon",
            return_value=("unmuted", 0.9, "test"),
        ), patch.object(
            run_webcamoff, "_detect_layout_prominence", return_value=cue
        ) as detect_layout:
            observation = run_webcamoff._observe_frame(
                SimpleNamespace(), image, 970.293, object()
            )

        self.assertEqual(
            [participant["name"] for participant in observation["participants"]],
            ["Preetha Sivanandam"],
        )
        self.assertEqual(
            [participant["name"] for participant in detect_layout.call_args.args[2]],
            ["Preetha Sivanandam"],
        )

    def test_non_share_frames_keep_ocr_participant_candidates(self):
        image = SimpleNamespace(shape=(1080, 1920, 3))
        lines = [
            {
                "text": "Jump to...",
                "confidence": 0.99,
                "bounds": [158, 261, 201, 272],
            },
            {
                "text": "Preetha Sivanandam",
                "confidence": 0.99,
                "bounds": [1446, 423, 1586, 439],
            },
        ]

        with patch.object(
            run_webcamoff, "_run_ocr", return_value=lines
        ), patch.object(
            run_webcamoff, "_mic_icon_bounds", return_value=[0, 0, 1, 1]
        ), patch.object(
            run_webcamoff, "_classify_mic_icon",
            return_value=("unmuted", 0.9, "test"),
        ), patch.object(
            run_webcamoff, "_detect_layout_prominence",
            return_value={"mode": "participant_layout"},
        ) as detect_layout:
            observation = run_webcamoff._observe_frame(
                SimpleNamespace(), image, 1.0, object()
            )

        self.assertEqual(
            [participant["name"] for participant in observation["participants"]],
            ["Jump to...", "Preetha Sivanandam"],
        )
        self.assertEqual(
            [participant["name"] for participant in detect_layout.call_args.args[2]],
            ["Jump to...", "Preetha Sivanandam"],
        )

    def test_time_arguments_default_to_the_full_video(self):
        args = parse_args([])

        self.assertEqual(args.start, 0.0)
        self.assertIsNone(args.end)

        partial_args = parse_args(["--start", "179", "--end", "299"])
        self.assertEqual(partial_args.start, 179.0)
        self.assertEqual(partial_args.end, 299.0)

    def test_unique_mic_turn_anchors_same_speaker_id_across_turns(self):
        segments = [
            {"start": 0.0, "end": 1.0, "speaker_id": "SPEAKER_00", "text": "Hi"},
            {"start": 2.0, "end": 3.0, "speaker_id": "SPEAKER_00", "text": "Again"},
        ]
        observations = [
            {"timestamp": 0.5, "participants": [
                {"name": "Alex", "mic_state": "unmuted"},
            ]},
            {"timestamp": 2.5, "participants": [
                {"name": "Alex", "mic_state": "unmuted"},
                {"name": "Blair", "mic_state": "unknown"},
            ]},
        ]

        output, diagnostics = resolve_segments(segments, observations)

        self.assertEqual([item["speaker_name"] for item in output], [["Alex"], ["Alex"]])
        self.assertEqual(diagnostics["speaker_anchors"]["SPEAKER_00"], "Alex")

    def test_ambiguous_turn_returns_only_exact_turn_unmuted_names(self):
        segments = [
            {"start": 0.0, "end": 1.0, "speaker_id": "SPEAKER_01", "text": "Hi"},
        ]
        observations = [
            {"timestamp": 0.5, "participants": [
                {"name": "Alex", "mic_state": "unmuted"},
                {"name": "Blair", "mic_state": "unmuted"},
                {"name": "Casey", "mic_state": "muted"},
            ]},
        ]

        output, diagnostics = resolve_segments(segments, observations)

        self.assertEqual(output[0]["speaker_name"], ["Alex", "Blair"])
        self.assertEqual(
            diagnostics["turns"][0]["fallback_reason"], "unmuted_fallback"
        )

    def test_layout_prominence_breaks_only_a_repeated_unmuted_tie(self):
        segments = [
            {"start": 0.0, "end": 1.0, "speaker_id": "SPEAKER_05", "text": "Hi"},
        ]
        observations = [
            {"timestamp": timestamp, "layout_cue": {
                "candidate_name": "Alex", "confidence": 0.55,
            }, "participants": [
                {"name": "Alex", "mic_state": "unmuted"},
                {"name": "Blair", "mic_state": "unmuted"},
            ]}
            for timestamp in (0.2, 0.8)
        ]

        output, diagnostics = resolve_segments(segments, observations)

        self.assertEqual(output[0]["speaker_name"], ["Alex"])
        self.assertEqual(
            diagnostics["turns"][0]["fallback_reason"],
            "layout_prominence_tiebreaker",
        )
        self.assertEqual(
            diagnostics["turns"][0]["layout_prominence_votes"], {"Alex": 2}
        )

    def test_layout_prominence_cannot_override_anchor_or_muted_state(self):
        anchored_segments = [
            {"start": 0.0, "end": 1.0, "speaker_id": "SPEAKER_06", "text": "A"},
            {"start": 2.0, "end": 3.0, "speaker_id": "SPEAKER_06", "text": "B"},
        ]
        anchored_observations = [
            {"timestamp": 0.5, "participants": [
                {"name": "Alex", "mic_state": "unmuted"},
            ]},
            *[
                {"timestamp": timestamp, "layout_cue": {
                    "candidate_name": "Blair", "confidence": 0.55,
                }, "participants": [
                    {"name": "Alex", "mic_state": "unmuted"},
                    {"name": "Blair", "mic_state": "unmuted"},
                ]}
                for timestamp in (2.2, 2.8)
            ],
        ]
        anchored_output, _ = resolve_segments(
            anchored_segments, anchored_observations
        )
        self.assertEqual(
            [item["speaker_name"] for item in anchored_output],
            [["Alex"], ["Alex"]],
        )

        muted_observations = [
            {"timestamp": 0.2, "layout_cue": {
                "candidate_name": "Alex", "confidence": 0.55,
            }, "participants": [
                {"name": "Alex", "mic_state": "unmuted"},
                {"name": "Blair", "mic_state": "unmuted"},
            ]},
            {"timestamp": 0.8, "layout_cue": {
                "candidate_name": "Alex", "confidence": 0.55,
            }, "participants": [
                {"name": "Alex", "mic_state": "muted"},
                {"name": "Blair", "mic_state": "unmuted"},
            ]},
        ]
        muted_output, muted_diagnostics = resolve_segments(
            [anchored_segments[0]], muted_observations
        )
        self.assertEqual(muted_output[0]["speaker_name"], ["Blair"])
        self.assertIsNone(muted_diagnostics["turns"][0]["layout_resolution"])
        self.assertEqual(
            muted_diagnostics["turns"][0]["conflicting_mic_state_names"],
            ["Alex"],
        )

    def test_conflicting_mic_states_are_excluded_from_fallback(self):
        segments = [
            {"start": 0.0, "end": 1.0, "speaker_id": "SPEAKER_07", "text": "Hi"},
        ]
        observations = [
            {"timestamp": 0.2, "participants": [
                {"name": "Alex", "mic_state": "muted"},
                {"name": "Blair", "mic_state": "unmuted"},
            ]},
            {"timestamp": 0.8, "participants": [
                {"name": "Alex", "mic_state": "unmuted"},
                {"name": "Blair", "mic_state": "unmuted"},
            ]},
        ]

        output, diagnostics = resolve_segments(segments, observations)

        self.assertEqual(output[0]["speaker_name"], ["Blair"])
        self.assertEqual(
            diagnostics["turns"][0]["conflicting_mic_state_names"], ["Alex"]
        )
        self.assertEqual(
            diagnostics["turns"][0]["unmuted_candidates"], ["Blair"]
        )

    def test_muted_and_low_confidence_states_are_not_candidates(self):
        segments = [
            {"start": 4.0, "end": 5.0, "speaker_id": "SPEAKER_02", "text": "Hello"},
        ]
        observations = [
            {"timestamp": 4.5, "participants": [
                {"name": "Alex", "mic_state": "muted"},
                {"name": "Blair", "mic_state": "unmuted", "mic_confidence": 0.4},
            ]},
        ]

        output, _ = resolve_segments(segments, observations)

        self.assertEqual(output[0]["speaker_name"], [])

    def test_nonparticipant_labels_are_excluded(self):
        self.assertIsNone(_valid_participant_label("SPEAKER_00"))
        self.assertIsNone(_valid_participant_label("Unknown"))
        self.assertIsNone(_valid_participant_label("Shared screen"))
        self.assertEqual(
            _valid_participant_label("Preetha Sivanandam"),
            "Preetha Sivanandam",
        )
        self.assertIsNone(_valid_participant_label("e"))

    def test_mic_crop_uses_name_width_when_ocr_box_contains_controls(self):
        class FakeCV:
            FONT_HERSHEY_SIMPLEX = 0

            @staticmethod
            def getTextSize(text, font, scale, thickness):
                return (147, 10), 0

        image = SimpleNamespace(shape=(1080, 1920, 3))

        icon_bounds = _mic_icon_bounds(
            FakeCV, image, (965, 872, 1164, 891), "Preetha Sivanandam"
        )

        self.assertEqual(icon_bounds, (1120, 870, 1142, 895))

    def test_slash_mic_glyph_is_detected_with_horizontal_icon_padding(self):
        try:
            import cv2
            import numpy as np
        except ImportError as error:
            self.skipTest("OpenCV/NumPy is unavailable: {}".format(error))

        image = np.zeros((25, 22, 3), dtype=np.uint8)
        white = (255, 255, 255)
        cv2.ellipse(image, (10, 10), (3, 4), 0, 0, 180, white, 2)
        cv2.line(image, (10, 14), (10, 18), white, 2)
        cv2.line(image, (7, 18), (13, 18), white, 2)
        cv2.line(image, (7, 4), (18, 21), white, 2)

        with patch.object(
            run_webcamoff, "_mic_icon_bounds", return_value=(0, 0, 22, 25)
        ):
            state, confidence, reason = run_webcamoff._classify_mic_icon(
                cv2, image, (0, 0, 22, 25), "Nina"
            )

        self.assertEqual(state, "muted")
        self.assertEqual(confidence, 0.9)
        self.assertEqual(reason, "mic_symbol_with_mute_slash")

    def test_video_mic_icon_with_visible_slash_is_never_unmuted(self):
        try:
            import cv2
        except ImportError as error:
            self.skipTest("OpenCV is unavailable: {}".format(error))

        video = run_webcamoff.ROOT / "input" / "meeting.mp4"
        if not video.is_file():
            self.skipTest("Meeting video is unavailable")

        capture = cv2.VideoCapture(str(video))
        try:
            self.assertTrue(capture.isOpened())
            capture.set(cv2.CAP_PROP_POS_MSEC, 222.761 * 1000)
            success, frame = capture.read()
            self.assertTrue(success)
            state, confidence, reason = run_webcamoff._classify_mic_icon(
                cv2,
                frame,
                (6, 1055, 150, 1069),
                "Victor Rezende Dutra",
            )
        finally:
            capture.release()

        self.assertEqual(state, "muted")
        self.assertEqual(confidence, 0.9)
        self.assertEqual(reason, "mic_symbol_with_mute_slash")

    def test_video_camera_off_icon_is_not_mistaken_for_a_muted_mic(self):
        try:
            import cv2
        except ImportError as error:
            self.skipTest("OpenCV is unavailable: {}".format(error))

        video = run_webcamoff.ROOT / "input" / "meeting.mp4"
        if not video.is_file():
            self.skipTest("Meeting video is unavailable")

        capture = cv2.VideoCapture(str(video))
        try:
            self.assertTrue(capture.isOpened())
            for timestamp, bounds, name in (
                (179.32, (5, 873, 126, 892), "Benjamin Piscoya"),
                (219.761, (482, 871, 529, 893), "Jo"),
                (247.692, (486, 872, 606, 892), "Benjamin Piscoya"),
            ):
                capture.set(cv2.CAP_PROP_POS_MSEC, timestamp * 1000)
                success, frame = capture.read()
                self.assertTrue(success)
                state, confidence, reason = run_webcamoff._classify_mic_icon(
                    cv2, frame, bounds, name
                )
                self.assertEqual(state, "unmuted", timestamp)
                self.assertEqual(confidence, 0.9, timestamp)
                self.assertEqual(
                    reason, "camera_icon_without_mic_icon", timestamp
                )
        finally:
            capture.release()

    def test_center_participant_tile_is_detected_as_weak_layout_evidence(self):
        try:
            import cv2
        except ImportError as error:
            self.skipTest("OpenCV is unavailable: {}".format(error))

        video = run_webcamoff.ROOT / "input" / "meeting.mp4"
        if not video.is_file():
            self.skipTest("Meeting video is unavailable")

        participants = [
            {"name": "Rohan Thite", "label_bounds": [6, 333, 90, 349]},
            {"name": "Preetha Sivanandam", "label_bounds": [1445, 332, 1588, 348]},
            {"name": "Jo", "label_bounds": [4, 695, 22, 712]},
            {"name": "Serena Mirazon", "label_bounds": [1446, 695, 1553, 709]},
            {"name": "Benjamin Piscoya", "label_bounds": [486, 872, 606, 892]},
            {"name": "Victor Rezende Dutra", "label_bounds": [6, 1055, 150, 1069]},
            {"name": "Emmanual Valenciano", "label_bounds": [1447, 1054, 1598, 1068]},
        ]
        ocr_lines = [
            {"text": p["name"], "confidence": 1.0, "bounds": p["label_bounds"]}
            for p in participants
        ]

        capture = cv2.VideoCapture(str(video))
        try:
            self.assertTrue(capture.isOpened())
            capture.set(cv2.CAP_PROP_POS_MSEC, 267 * 1000)
            success, frame = capture.read()
            self.assertTrue(success)
            cue = _detect_layout_prominence(
                cv2, frame, participants, ocr_lines
            )
        finally:
            capture.release()

        self.assertEqual(cue["candidate_name"], "Benjamin Piscoya")
        self.assertEqual(cue["reason"], "large_center_participant_tile")
        self.assertEqual(cue["mode"], "participant_layout")

    def test_shared_screen_top_sidebar_tile_is_detected(self):
        try:
            import cv2
        except ImportError as error:
            self.skipTest("OpenCV is unavailable: {}".format(error))

        video = run_webcamoff.ROOT / "input" / "meeting.mp4"
        if not video.is_file():
            self.skipTest("Meeting video is unavailable")

        participants = [
            {"name": "Rohan Thite", "label_bounds": [1445, 423, 1529, 440]},
            {"name": "Hanook Arekanti", "label_bounds": [1446, 691, 1549, 708]},
            {"name": "Preetha Sivanandam", "label_bounds": [1686, 691, 1776, 708]},
            {"name": "Benjamin Piscoya", "label_bounds": [1446, 871, 1566, 890]},
            {"name": "Malavika R", "label_bounds": [1687, 873, 1767, 886]},
            {"name": "Emmanual Valenciano", "label_bounds": [1685, 1044, 1835, 1065]},
        ]
        ocr_lines = [
            {"text": p["name"], "confidence": 1.0, "bounds": p["label_bounds"]}
            for p in participants
        ]
        ocr_lines.extend(
            {
                "text": "Shared application text {}".format(index),
                "confidence": 0.99,
                "bounds": [100, 100 + index * 30, 300, 118 + index * 30],
            }
            for index in range(10)
        )

        capture = cv2.VideoCapture(str(video))
        try:
            self.assertTrue(capture.isOpened())
            capture.set(cv2.CAP_PROP_POS_MSEC, 2269 * 1000)
            success, frame = capture.read()
            self.assertTrue(success)
            cue = _detect_layout_prominence(
                cv2, frame, participants, ocr_lines
            )
        finally:
            capture.release()

        self.assertEqual(cue["candidate_name"], "Rohan Thite")
        self.assertEqual(cue["reason"], "screen_share_top_sidebar_tile")
        self.assertEqual(cue["mode"], "screen_share")

    def test_shared_screen_top_tile_is_detected_at_both_hanook_examples(self):
        try:
            import cv2
        except ImportError as error:
            self.skipTest("OpenCV is unavailable: {}".format(error))

        video = run_webcamoff.ROOT / "input" / "meeting.mp4"
        if not video.is_file():
            self.skipTest("Meeting video is unavailable")

        participants = [
            {"name": "Hanook Arekanti", "label_bounds": [1445, 423, 1558, 440]},
            {"name": "Rohan Thite", "label_bounds": [1446, 691, 1532, 708]},
            {"name": "Benjamin Piscoya", "label_bounds": [1686, 688, 1807, 708]},
            {"name": "Serena Mirazon", "label_bounds": [1685, 869, 1774, 888]},
            {"name": "Victor Rezende Dutra", "label_bounds": [1445, 1047, 1538, 1064]},
            {"name": "Emmanual Valenciano", "label_bounds": [1685, 1045, 1835, 1065]},
        ]
        ocr_lines = [
            {"text": p["name"], "confidence": 1.0, "bounds": p["label_bounds"]}
            for p in participants
        ]
        ocr_lines.extend(
            {
                "text": "Shared application text {}".format(index),
                "confidence": 0.99,
                "bounds": [100, 100 + index * 30, 300, 118 + index * 30],
            }
            for index in range(10)
        )

        capture = cv2.VideoCapture(str(video))
        try:
            self.assertTrue(capture.isOpened())
            for timestamp in (616, 640):
                capture.set(cv2.CAP_PROP_POS_MSEC, timestamp * 1000)
                success, frame = capture.read()
                self.assertTrue(success)
                cue = _detect_layout_prominence(
                    cv2, frame, participants, ocr_lines
                )
                self.assertEqual(cue["candidate_name"], "Hanook Arekanti")
                self.assertEqual(cue["reason"], "screen_share_top_sidebar_tile")
        finally:
            capture.release()

    @unittest.skipUnless(
        DEFAULT_DIARIZATION.is_file(),
        "Local diarization sample is not included in the source release.",
    )
    def test_default_diarization_is_the_in_folder_final_file(self):
        self.assertEqual(
            DEFAULT_DIARIZATION,
            run_webcamoff.ROOT / "final" / "final_diarization.json",
        )
        self.assertTrue(DEFAULT_DIARIZATION.is_file())

        with self.assertRaisesRegex(ValueError, "covers 179.320-2532.815s"):
            _load_segments(DEFAULT_DIARIZATION, 0, 120)

        selected = _load_segments(DEFAULT_DIARIZATION, 180, 300)
        self.assertTrue(selected)
        self.assertTrue(
            all(
                float(segment["start"]) < 300
                and float(segment["end"]) > 180
                for segment in selected
            )
        )

    def test_paddleocr_3_prediction_format_is_normalised(self):
        prediction = {
            "res": {
                "rec_texts": ["Nina"],
                "rec_scores": [0.98],
                "rec_polys": [[[1, 2], [8, 2], [8, 6], [1, 6]]],
            }
        }

        result = _normalise_ocr_result(iter([prediction]))

        self.assertEqual(result[0]["text"], "Nina")
        self.assertEqual(result[0]["confidence"], 0.98)
        self.assertEqual(result[0]["bounds"], (1.0, 2.0, 8.0, 6.0))

    def test_paddleocr_constructor_uses_current_api_when_available(self):
        class CurrentPaddleOCR:
            def __init__(
                self, use_textline_orientation, lang,
                use_doc_orientation_classify, use_doc_unwarping,
            ):
                self.options = {
                    "use_textline_orientation": use_textline_orientation,
                    "lang": lang,
                    "use_doc_orientation_classify": use_doc_orientation_classify,
                    "use_doc_unwarping": use_doc_unwarping,
                }

        engine = _create_ocr(CurrentPaddleOCR, Path("local-models"))

        self.assertTrue(engine.options["use_textline_orientation"])
        self.assertEqual(engine.options["lang"], "en")
        self.assertFalse(engine.options["use_doc_orientation_classify"])
        self.assertFalse(engine.options["use_doc_unwarping"])

    def test_stale_observation_checkpoint_is_reprocessed(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as temp_dir:
            temp_path = Path(temp_dir)
            video = temp_path / "meeting.mp4"
            video.write_bytes(b"test")
            stat = video.stat()
            checkpoint_path = temp_path / "observations.json"
            checkpoint_path.write_text(json.dumps({
                "video": str(video.resolve()),
                "video_size": stat.st_size,
                "video_mtime_ns": stat.st_mtime_ns,
                "analysis_version": (
                    run_webcamoff.OBSERVATION_ANALYSIS_VERSION - 1
                ),
                "observations": [{
                    "timestamp": 1.0,
                    "participants": [{"name": "stale slide text"}],
                }],
            }), encoding="utf-8")
            capture = SimpleNamespace(
                isOpened=lambda: True,
                set=lambda *args: None,
                read=lambda: (True, object()),
                release=lambda: None,
            )
            cv2 = SimpleNamespace(
                CAP_PROP_POS_MSEC=0,
                VideoCapture=lambda _: capture,
            )
            fresh_observation = {
                "timestamp": 1.0,
                "participants": [{"name": "Preetha Sivanandam"}],
                "ocr_lines": [],
            }

            with patch.dict(
                "sys.modules",
                {
                    "cv2": cv2,
                    "paddleocr": SimpleNamespace(PaddleOCR=object),
                },
            ), patch.object(
                run_webcamoff, "_create_ocr", return_value=object()
            ), patch.object(
                run_webcamoff, "_observe_frame",
                return_value=fresh_observation,
            ) as observe_frame:
                observations = run_webcamoff._collect_observations(
                    video, [1.0], checkpoint_path
                )

        self.assertEqual(observations, [fresh_observation])
        observe_frame.assert_called_once()

    def test_pipeline_writes_contract_and_audit_json(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as temp_dir:
            temp_path = Path(temp_dir)
            video = temp_path / "meeting.mp4"
            diarization = temp_path / "segments.json"
            output_dir = temp_path / "output"
            video.write_bytes(b"test")
            diarization.write_text(json.dumps([
                {
                    "start": 10.1,
                    "end": 11.2,
                    "speaker_id": "SPEAKER_00",
                    "text": "Good morning",
                }
            ]), encoding="utf-8")
            observations = [
                {"timestamp": 10.1, "frame_size": {"width": 10, "height": 10},
                 "participants": [{
                     "name": "Nina", "ocr_confidence": 0.99,
                     "mic_state": "unmuted", "mic_confidence": 0.9,
                     "label_bounds": [0, 0, 5, 5],
                 }], "ocr_lines": []},
                {"timestamp": 11.2, "frame_size": {"width": 10, "height": 10},
                 "participants": [{
                     "name": "Nina", "ocr_confidence": 0.99,
                     "mic_state": "unmuted", "mic_confidence": 0.9,
                     "label_bounds": [0, 0, 5, 5],
                 }], "ocr_lines": []},
            ]
            args = SimpleNamespace(
                start=0.0,
                end=None,
                video=video,
                diarization=diarization,
                output_dir=output_dir,
            )

            with patch.object(
                run_webcamoff, "_collect_observations",
                return_value=observations,
            ), patch.object(
                run_webcamoff, "_video_last_frame_timestamp",
                return_value=12.0,
            ):
                output_path, diagnostics_path = run_webcamoff.run(args)

            result = json.loads(output_path.read_text(encoding="utf-8"))
            self.assertEqual(result, [{
                "start": 10.1,
                "end": 11.2,
                "speaker_name": ["Nina"],
                "text": "Good morning",
            }])
            self.assertTrue(diagnostics_path.is_file())
            diagnostics = json.loads(
                diagnostics_path.read_text(encoding="utf-8")
            )
            self.assertEqual(
                diagnostics["window"], {"start": 0.0, "end": 12.0}
            )

    def test_unique_truncated_name_only_resolves_to_specific_unique_match(self):
        observations = [
            {"timestamp": 1.0, "participants": [
                {"name": "Alexandra", "ocr_confidence": 0.98, "mic_state": "muted"},
                {"name": "Alexan", "ocr_confidence": 0.95, "mic_state": "muted"},
            ]},
        ]

        diagnostics = reconcile_names(observations)

        self.assertEqual(observations[0]["participants"][1]["name"], "Alexandra")
        self.assertEqual(diagnostics[0]["reason"], "unique_prefix_match")

    def test_ambiguous_truncated_name_is_preserved(self):
        observations = [
            {"timestamp": 1.0, "participants": [
                {"name": "Alexandra", "ocr_confidence": 0.98},
                {"name": "Alexandria", "ocr_confidence": 0.98},
                {"name": "Alexan", "ocr_confidence": 0.8},
            ]},
        ]

        diagnostics = reconcile_names(observations)

        self.assertEqual(observations[0]["participants"][2]["name"], "Alexan")
        self.assertEqual(diagnostics, [{
            "timestamp": 1.0,
            "ocr_name": "Alexan",
            "resolution": None,
            "reason": "ambiguous_prefix_match",
        }])

    def test_distinct_non_overlapping_speaker_ids_narrow_tied_candidates(self):
        segments = [
            {"start": 0.0, "end": 1.0, "speaker_id": "SPEAKER_00", "text": "A"},
            {"start": 2.0, "end": 3.0, "speaker_id": "SPEAKER_01", "text": "B"},
        ]
        observations = [
            {"timestamp": 0.5, "participants": [
                {"name": "Alex", "mic_state": "unmuted"},
            ]},
            {"timestamp": 2.5, "participants": [
                {"name": "Alex", "mic_state": "unmuted"},
                {"name": "Blair", "mic_state": "unmuted"},
            ]},
        ]

        output, diagnostics = resolve_segments(segments, observations)

        self.assertEqual(
            [item["speaker_name"] for item in output], [["Alex"], ["Blair"]]
        )
        self.assertEqual(
            diagnostics["narrowing_steps"][0]["reason"],
            "distinct_non_overlapping_speaker_id",
        )

    def test_conflicting_unique_anchors_use_turn_local_fallback(self):
        segments = [
            {"start": 0.0, "end": 1.0, "speaker_id": "SPEAKER_03", "text": "A"},
            {"start": 2.0, "end": 3.0, "speaker_id": "SPEAKER_03", "text": "B"},
        ]
        observations = [
            {"timestamp": 0.5, "participants": [
                {"name": "Alex", "mic_state": "unmuted"},
            ]},
            {"timestamp": 2.5, "participants": [
                {"name": "Blair", "mic_state": "unmuted"},
            ]},
        ]

        output, diagnostics = resolve_segments(segments, observations)

        self.assertEqual(
            [item["speaker_name"] for item in output], [["Alex"], ["Blair"]]
        )
        self.assertEqual(
            diagnostics["speaker_conflicts"]["SPEAKER_03"],
            "conflicting_unique_mic_anchors",
        )

    def test_muted_observation_excludes_name_and_prevents_anchor_conflict(self):
        segments = [
            {"start": 0.0, "end": 1.0, "speaker_id": "SPEAKER_04", "text": "A"},
            {"start": 2.0, "end": 3.0, "speaker_id": "SPEAKER_04", "text": "B"},
        ]
        observations = [
            {"timestamp": 0.5, "participants": [
                {"name": "Alex", "mic_state": "unmuted"},
            ]},
            {"timestamp": 2.2, "participants": [
                {"name": "Alex", "mic_state": "unmuted"},
                {"name": "Blair", "mic_state": "unmuted"},
            ]},
            {"timestamp": 2.8, "participants": [
                {"name": "Alex", "mic_state": "muted"},
                {"name": "Blair", "mic_state": "unmuted"},
            ]},
        ]

        output, diagnostics = resolve_segments(segments, observations)

        self.assertEqual(
            diagnostics["speaker_conflicts"]["SPEAKER_04"],
            "conflicting_unique_mic_anchors",
        )
        self.assertEqual(
            [item["speaker_name"] for item in output],
            [["Alex"], ["Blair"]],
        )
        self.assertEqual(
            diagnostics["turns"][1]["conflicting_mic_state_names"], ["Alex"]
        )
        self.assertEqual(
            diagnostics["turns"][1]["confidently_muted_names"], ["Alex"]
        )


if __name__ == "__main__":
    unittest.main()
